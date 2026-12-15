import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import registry


class RegistryTests(unittest.TestCase):
    def test_inventory_rejects_truncated_file_but_allows_unlisted_weight(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models").mkdir()
            (root / "models/weight.gguf").write_bytes(b"abc")
            args = ("test", {}, "speech", "audiocpp-cpu", ["weight.gguf"], {})
            with patch.object(registry, "ROOT", root):
                self.assertFalse(registry._entry(*args, {"weight.gguf": 4})["installed"])
                self.assertTrue(registry._entry(*args, {})["installed"])

    def test_catalog_includes_hidden_comfy_route_models_but_not_lease_ids(self):
        images = {"test-image": {"description": "Test image", "files": ["test.safetensors"], "defaults": {}}}
        with patch.dict(sys.modules, {"images": SimpleNamespace(models=lambda: images)}):
            entries = {entry["id"]: entry for entry in registry.catalog()}
        self.assertNotIn("comfyui_auto", entries)
        self.assertNotIn("audiocpp_auto", entries)
        self.assertEqual(entries["test-image"]["backend"], "comfyui")
        self.assertEqual(entries["kokoro"]["files"], ["audio/tts/Kokoro/kokoro-82m-multilingual-q8_0.gguf"])
        self.assertEqual(entries["qwen4"]["aliases"], ["fast"])
        for profile in ("qwen4-balanced", "qwen4-full"):
            self.assertEqual(entries[profile]["files"], entries["qwen4"]["files"])
            self.assertEqual(entries[profile]["aliases"], [])

    def test_slash_id_load_is_dispatched_and_blocked_while_gaming(self):
        app = FastAPI()
        app.include_router(registry.router)
        entry = {"id": "org/model", "aliases": [], "installed": True, "latency": "leased", "backend": "router"}
        blocked = {"cpu": {"available": True}, "gpu": {"available": False, "reason": "gaming_active"}}
        with patch.object(registry, "catalog", return_value=[entry]), \
             patch.object(registry, "_gateway_status", return_value=blocked), \
             patch.object(registry, "_request") as upstream:
            result = TestClient(app).post("/idleforge/v1/models/org/model/load")
        self.assertEqual(result.status_code, 503)
        self.assertEqual(result.headers["retry-after"], "30")
        upstream.assert_not_called()

    def test_live_router_model_cannot_be_force_unloaded_even_by_alias(self):
        entry = {"id": "qwen4", "aliases": ["fast"], "backend": "router"}
        with patch.object(registry, "catalog", return_value=[entry]), \
             patch.object(registry, "_running", return_value={"qwen4": "ready"}), \
             patch.object(registry, "_request") as upstream:
            result = registry.unload_model("fast")
        self.assertEqual(result["state"], "draining")
        upstream.assert_called_once_with("POST", "/idleforge/release/qwen4")

    def test_parked_unload_does_not_release_active_media(self):
        entry = {"id": "qwen4", "aliases": ["fast"], "backend": "router"}
        with patch.object(registry, "catalog", return_value=[entry]), \
             patch.object(registry, "_running", return_value={"comfyui_auto": "ready"}), \
             patch.object(registry, "_gateway_status", return_value={"gpu": {"parked": "qwen4"}}), \
             patch.object(registry, "_request") as upstream:
            self.assertEqual(registry.unload_model("fast")["state"], "draining")
        upstream.assert_called_once_with("POST", "/idleforge/release/qwen4")

    def test_gpu_audio_unload_does_not_start_an_inactive_backend(self):
        entry = {"id": "fish-s2", "aliases": [], "backend": "audiocpp-gpu"}
        with patch.object(registry, "catalog", return_value=[entry]), \
             patch.object(registry, "_running", return_value={"qwen4": "ready"}), \
             patch.object(registry, "_request") as upstream:
            result = registry.unload_model("fish-s2")
        self.assertEqual(result["state"], "unloaded")
        upstream.assert_not_called()

    def test_stale_audio_registration_is_not_reported_as_unloaded(self):
        entry = {"id": "kokoro", "aliases": [], "backend": "audiocpp-cpu"}
        response = httpx.Response(200, json={"unloaded": [], "not_found": ["kokoro"]})
        with patch.object(registry, "catalog", return_value=[entry]), \
             patch.object(registry, "_request", return_value=response):
            with self.assertRaises(HTTPException) as error:
                registry.unload_model("kokoro")
        self.assertEqual(error.exception.status_code, 404)
