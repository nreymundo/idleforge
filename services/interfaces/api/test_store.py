import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import store


class StoreTest(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        self.enterContext(patch.object(store, "ROOT", self.root))
        self.enterContext(patch.object(store, "_handlers", {}))
        self.enterContext(patch.object(store, "principal", lambda request: request.headers["x-owner"]))
        store.register("generate", lambda owner, payload: payload)
        store.startup()
        store.shutdown()
        app = FastAPI()
        app.include_router(store.router)
        self.client = self.enterContext(TestClient(app, headers={"X-Owner": "alice"}))

    def enqueue(self, payload, key, owner="alice"):
        return self.client.post(
            "/idleforge/v1/jobs", json={"kind": "generate", "payload": payload},
            headers={"Idempotency-Key": key, "X-Owner": owner},
        )

    def test_owner_scoped_idempotency_even_when_queue_is_full(self):
        first = self.enqueue({"a": 1, "b": 2}, "key")
        second = self.enqueue({"a": 1, "b": 2}, "key", owner="bob")
        self.assertEqual((first.status_code, second.status_code), (202, 202))
        job_id = first.json()["id"]
        self.assertNotEqual(job_id, second.json()["id"])
        with patch.object(store, "QUEUE_CAPACITY", 2):
            self.assertEqual(self.enqueue({}, "new").status_code, 429)
            self.assertEqual(self.enqueue({"b": 2, "a": 1}, "key").json()["id"], job_id)
            self.assertEqual(self.enqueue({"b": 2}, "key").status_code, 409)
        path = f"/idleforge/v1/jobs/{job_id}"
        bob = {"X-Owner": "bob"}
        self.assertEqual(self.client.get(path, headers=bob).status_code, 404)
        self.assertEqual(self.client.delete(path, headers=bob).status_code, 404)
        self.assertEqual(self.client.get(path + "/events", headers=bob).status_code, 404)
        self.assertEqual(self.client.get("/idleforge/v1/queue").json()["queued"], 1)

    def test_cancel_is_idempotent_and_records_one_transition(self):
        job_id = self.enqueue({}, "cancel").json()["id"]
        path = f"/idleforge/v1/jobs/{job_id}"
        for _ in range(2):
            response = self.client.delete(path)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["status"], "cancelled")
        self.assertIsNone(store._claim())
        events = self.client.get(path + "/events", params={"after": 1}).json()["events"]
        self.assertEqual([(event["id"], event["status"]) for event in events], [(2, "cancelled")])

    def test_recovery_fails_interrupted_work_without_losing_queued_work(self):
        interrupted = self.enqueue({}, "first").json()["id"]
        self.assertEqual(store._claim()["id"], interrupted)
        queued = self.enqueue({}, "second").json()["id"]
        store._recover()
        path = f"/idleforge/v1/jobs/{interrupted}"
        self.assertEqual(self.client.get(path).json()["status"], "failed")
        events = self.client.get(path + "/events").json()["events"]
        self.assertEqual([event["status"] for event in events], ["queued", "running", "failed"])
        self.assertEqual(self.enqueue({}, "first").json()["id"], interrupted)
        self.assertEqual(store._claim()["id"], queued)

    def test_artifact_download_enforces_ownership_and_rejects_replaced_path(self):
        output = self.root / "outputs" / "sample.wav"
        output.write_bytes(b"output bytes")
        outside = self.root / "other.wav"
        outside.write_bytes(b"secret")
        with patch.dict("os.environ", {"IDLEFORGE_PUBLIC_URL": "https://example.test/"}):
            info = store.artifact("alice", output)
        path = f"/idleforge/v1/artifacts/{info['id']}"
        self.assertEqual(info["url"], "https://example.test" + path + "/content")
        self.assertEqual(self.client.get(path + "/content").content, b"output bytes")
        bob = {"X-Owner": "bob"}
        self.assertEqual(self.client.get("/idleforge/v1/artifacts", headers=bob).json(), {"artifacts": []})
        self.assertEqual(self.client.get(path + "/content", headers=bob).status_code, 404)
        output.unlink()
        output.symlink_to(outside)
        with self.assertRaises(ValueError):
            store.artifact("alice", output)
        self.assertEqual(self.client.get(path + "/content").status_code, 404)
