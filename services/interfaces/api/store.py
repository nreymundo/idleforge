import fcntl
import json
import logging
import mimetypes
import os
import shutil
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Callable
from uuid import uuid4

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from common import ROOT, principal

router = APIRouter(prefix="/idleforge/v1")
log = logging.getLogger(__name__)

QUEUE_CAPACITY = 64
_handlers: dict[str, Callable[[str, dict], dict]] = {}
_wake = threading.Event()
_stop = threading.Event()
_worker: threading.Thread | None = None
_worker_lock = None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    idempotency_key TEXT,
    status TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','failed','cancelled')),
    result TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(owner, idempotency_key)
);
CREATE INDEX IF NOT EXISTS jobs_owner_created ON jobs(owner, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS jobs_active ON jobs(status, created_at, id)
    WHERE status IN ('queued', 'running');
CREATE TABLE IF NOT EXISTS events (
    job_id TEXT NOT NULL REFERENCES jobs(id),
    id INTEGER NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (job_id, id)
);
CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    path TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(owner, path)
);
CREATE INDEX IF NOT EXISTS artifacts_owner_created ON artifacts(owner, created_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS image_metadata (artifact_id TEXT PRIMARY KEY REFERENCES artifacts(id), plan TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS workflow_snapshots (job_id TEXT PRIMARY KEY REFERENCES jobs(id), definition TEXT NOT NULL);
"""


def _data_dir() -> Path:
    return ROOT / "data" / "api"


@contextmanager
def _connect(*, write: bool = False):
    db = sqlite3.connect(_data_dir() / "store.sqlite3", isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        if write:
            db.execute("BEGIN IMMEDIATE")
        with db:
            yield db
    finally:
        db.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def register(kind: str, handler: Callable[[str, dict], dict]) -> None:
    if kind in _handlers:
        raise ValueError(f"job handler already registered: {kind}")
    _handlers[kind] = handler


def _event(db, job_id: str, status: str, stamp: str) -> None:
    db.execute(
        "INSERT INTO events(job_id, id, status, created_at) "
        "SELECT ?, COALESCE(MAX(id), 0) + 1, ?, ? FROM events WHERE job_id=?",
        (job_id, status, stamp, job_id),
    )


def _transition(db, job_id: str, status: str, *, result: str | None = None, error: str | None = None) -> None:
    stamp = _now()
    db.execute(
        "UPDATE jobs SET status=?, result=?, error=?, updated_at=? WHERE id=?",
        (status, result, error, stamp, job_id),
    )
    _event(db, job_id, status, stamp)


def _recover() -> None:
    with _connect(write=True) as db:
        for row in db.execute("SELECT id FROM jobs WHERE status='running'").fetchall():
            _transition(db, row["id"], "failed", error="Worker stopped before recording the job outcome")


def _claim():
    with _connect(write=True) as db:
        row = db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created_at, id LIMIT 1").fetchone()
        if row is not None:
            _transition(db, row["id"], "running")
        return row


def _run() -> None:
    while True:
        _wake.clear()
        if _stop.is_set():
            return
        job = _claim()
        if job is None:
            _wake.wait()
            continue
        result = error = None
        try:
            handler = _handlers[job["kind"]]
            payload = json.loads(job["payload"])
            if job['kind'] == 'workflow':
                with _connect() as db:
                    snapshot = db.execute('SELECT definition FROM workflow_snapshots WHERE job_id=?', (job['id'],)).fetchone()
            else:
                snapshot = None
            if snapshot:
                import engine
                result = _json(engine.run(job['owner'], payload.pop('workflow'), {'wait': 'queue', **payload},
                                          snapshot=json.loads(snapshot['definition'])))
            else:
                result = _json(handler(job['owner'], payload))
        except HTTPException as exc:
            error = exc.detail if isinstance(exc.detail, str) else "Job handler rejected the request"
        except Exception:
            log.exception("Job %s failed", job["id"])
            error = "Job handler failed"
        with _connect(write=True) as db:
            _transition(db, job["id"], "failed" if error is not None else "succeeded", result=result, error=error)


def startup() -> None:
    global _worker, _worker_lock
    if _worker is not None:
        return
    _data_dir().mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs").mkdir(parents=True, exist_ok=True)
    lock = (_data_dir() / "worker.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with _connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)
        _recover()
        _stop.clear()
        worker = threading.Thread(target=_run, name="idleforge-jobs", daemon=True)
        worker.start()
    except BaseException:
        lock.close()
        raise
    _worker_lock = lock
    _worker = worker


def shutdown() -> None:
    global _worker, _worker_lock
    if _worker is None:
        return
    _stop.set()
    _wake.set()
    _worker.join()
    _worker = None
    _worker_lock.close()
    _worker_lock = None


class JobRequest(BaseModel):
    kind: str = Field(min_length=1, max_length=128)
    payload: dict = Field(default_factory=dict)


def _job(row) -> dict:
    data = dict(row)
    del data["owner"], data["idempotency_key"]
    data["payload"] = json.loads(data["payload"])
    if data["result"] is not None:
        data["result"] = json.loads(data["result"])
    return data


def _owned_job(db, owner: str, job_id: str):
    row = db.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
    if row is None:
        raise HTTPException(404, "Job not found")
    return row


def _enqueue(owner: str, body: JobRequest, key: str | None) -> dict:
    try:
        payload = _json(body.payload)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(422, "Payload must be valid JSON") from exc
    with _connect(write=True) as db:
        if key is not None:
            existing = db.execute("SELECT * FROM jobs WHERE owner=? AND idempotency_key=?", (owner, key)).fetchone()
            if existing is not None:
                if existing["kind"] != body.kind or existing["payload"] != payload:
                    raise HTTPException(409, "Idempotency key already used for a different request")
                return _job(existing)
        active = db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running')").fetchone()[0]
        if active >= QUEUE_CAPACITY:
            raise HTTPException(429, "Job queue is full", headers={"Retry-After": "1"})
        job_id, stamp = uuid4().hex, _now()
        db.execute(
            "INSERT INTO jobs(id, owner, kind, payload, idempotency_key, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)",
            (job_id, owner, body.kind, payload, key, stamp, stamp),
        )
        if body.kind == 'workflow':
            import engine
            slug = body.payload.get('workflow')
            if not isinstance(slug, str):
                raise HTTPException(422, 'Missing workflow ID')
            try:
                spec = engine.get(slug, owner)
            except HTTPException as exc:
                if exc.status_code != 404:
                    raise
                engine.images._load_workflow(slug)
            else:
                db.execute('INSERT INTO workflow_snapshots VALUES (?,?)', (job_id, _json(spec)))
        _event(db, job_id, "queued", stamp)
        result = _job(_owned_job(db, owner, job_id))
    _wake.set()
    return result


@router.post("/jobs", status_code=202)
def create_job(
    body: JobRequest,
    request: Request,
    idempotency_key: Annotated[str | None, Header(min_length=1, max_length=255)] = None,
):
    if body.kind not in _handlers:
        raise HTTPException(422, "Unknown job kind")
    if body.kind == 'workflow' and ('image' in body.payload or
                                    isinstance(body.payload.get('overrides'), dict) and 'controlnet' in body.payload['overrides']):
        from common import require
        require(request, 'artifacts')
    return _enqueue(principal(request), body, idempotency_key)


PageSize = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0, le=2**63 - 1)]


@router.get("/jobs")
def list_jobs(request: Request, limit: PageSize = 50, offset: Offset = 0):
    with _connect() as db:
        rows = db.execute(
            "SELECT * FROM jobs WHERE owner=? ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
            (principal(request), limit, offset),
        )
        return {"jobs": [_job(row) for row in rows]}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, request: Request):
    with _connect() as db:
        return _job(_owned_job(db, principal(request), job_id))


@router.delete("/jobs/{job_id}")
def cancel_job(job_id: str, request: Request):
    owner = principal(request)
    with _connect(write=True) as db:
        row = _owned_job(db, owner, job_id)
        if row["status"] == "cancelled":
            return _job(row)
        if row["status"] != "queued":
            raise HTTPException(409, "Only queued jobs can be cancelled")
        _transition(db, job_id, "cancelled")
        return _job(_owned_job(db, owner, job_id))


@router.get("/jobs/{job_id}/events")
def list_events(job_id: str, request: Request, after: Offset = 0, limit: PageSize = 50):
    with _connect() as db:
        _owned_job(db, principal(request), job_id)
        rows = db.execute(
            "SELECT id, status, created_at FROM events WHERE job_id=? AND id>? ORDER BY id LIMIT ?",
            (job_id, after, limit),
        )
        return {"events": [dict(row) for row in rows]}


@router.get("/queue")
def queue_stats(request: Request):
    with _connect() as db:
        counts = dict(db.execute("SELECT status, COUNT(*) FROM jobs WHERE owner=? GROUP BY status", (principal(request),)))
        return {
            "capacity": QUEUE_CAPACITY,
            **{status: counts.get(status, 0) for status in ("queued", "running", "succeeded", "failed", "cancelled")},
        }


def _artifact_path(path: Path) -> tuple[Path, Path]:
    output = (ROOT / "outputs").resolve()
    resolved = path.resolve(strict=True)
    relative = resolved.relative_to(output)
    if not resolved.is_file():
        raise ValueError("Artifact is not a regular file")
    return resolved, relative


def _artifact_view(row) -> dict:
    base = os.environ.get("IDLEFORGE_PUBLIC_URL", "http://127.0.0.1:8080").rstrip("/")
    return {
        "id": row["id"],
        "path": row["path"],
        "url": f"{base}/idleforge/v1/artifacts/{row['id']}/content",
        "mime_type": row["mime_type"],
    }


def artifact(owner: str, path: Path, *, metadata=None) -> dict:
    _, relative = _artifact_path(path)
    return _register_artifact(owner, relative.as_posix(), metadata)


def uploaded_image(owner: str, source, extension: str) -> dict:
    directory = ROOT / 'inputs' / 'images'
    if directory.resolve(strict=True) != directory:
        raise HTTPException(500, 'Invalid image input directory')
    path = directory / f'{uuid4().hex}.{extension}'
    output = path.open('xb')
    try:
        with output:
            shutil.copyfileobj(source, output)
        return _register_artifact(owner, path.relative_to(ROOT).as_posix())
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _register_artifact(owner, name, metadata=None):
    mime_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
    with _connect(write=True) as db:
        db.execute(
            "INSERT INTO artifacts(id, owner, path, mime_type, created_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(owner, path) DO NOTHING",
            (uuid4().hex, owner, name, mime_type, _now()),
        )
        record = _artifact_view(db.execute("SELECT * FROM artifacts WHERE owner=? AND path=?", (owner, name)).fetchone())
        if metadata is not None:
            db.execute('INSERT INTO image_metadata VALUES (?,?)', (record['id'], _json(metadata)))
        return record


def _owned_artifact(owner: str, artifact_id: str):
    with _connect() as db:
        row = db.execute("SELECT * FROM artifacts WHERE id=? AND owner=?", (artifact_id, owner)).fetchone()
    if row is None:
        raise HTTPException(404, "Artifact not found")
    return row


@router.get("/artifacts")
def list_artifacts(request: Request, limit: PageSize = 50, offset: Offset = 0):
    with _connect() as db:
        rows = db.execute(
            "SELECT * FROM artifacts WHERE owner=? ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
            (principal(request), limit, offset),
        )
        return {"artifacts": [_artifact_view(row) for row in rows]}


@router.get("/artifacts/{artifact_id}")
def get_artifact(artifact_id: str, request: Request):
    result = _artifact_view(_owned_artifact(principal(request), artifact_id))
    with _connect() as db:
        row = db.execute('SELECT plan FROM image_metadata WHERE artifact_id=?', (artifact_id,)).fetchone()
    if row:
        result['plan'] = json.loads(row['plan'])
    return result


def artifact_file(row):
    name = row['path']
    try:
        if name.startswith('inputs/images/'):
            path = ROOT / name
            if path.parent != ROOT / 'inputs' / 'images' or path.resolve(strict=True) != path or not path.is_file():
                raise ValueError('Invalid image upload path')
            return path
        path, relative = _artifact_path(ROOT / 'outputs' / name)
        if relative.as_posix() != name:
            raise ValueError('Artifact path changed')
        return path
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(404, 'Artifact content not found') from exc


@router.get("/artifacts/{artifact_id}/content")
def artifact_content(artifact_id: str, request: Request):
    row = _owned_artifact(principal(request), artifact_id)
    path = artifact_file(row)
    return FileResponse(path, media_type=row["mime_type"], filename=path.name, headers={"X-Content-Type-Options": "nosniff"})
