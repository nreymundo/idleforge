"""Owner-scoped snapshots of resolved native workflows."""
import json
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

import store
from common import require

router = APIRouter(prefix='/idleforge/v1/workflows')
Slug = Annotated[str, Field(pattern=r'^[a-z0-9][a-z0-9_-]{0,63}$')]


class Update(BaseModel, extra='forbid'):
    description: str | None = Field(default=None, max_length=4096)
    overrides: dict = Field(default_factory=dict)


class Create(Update):
    id: Slug
    extends: Slug


@contextmanager
def _write():
    with store._connect(write=True) as db:
        db.execute('''CREATE TABLE IF NOT EXISTS workflows (
            id TEXT PRIMARY KEY, owner TEXT NOT NULL, descriptor TEXT NOT NULL
        )''')
        yield db


def entries(owner: str | None = None) -> dict[str, dict]:
    if not (store._data_dir() / 'store.sqlite3').is_file():
        return {}
    with store._connect() as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='workflows'").fetchone():
            return {}
        rows = db.execute("SELECT id, descriptor FROM workflows WHERE owner=? OR json_extract(descriptor, '$.published') ORDER BY id", (owner,))
        return {row['id']: json.loads(row['descriptor']) for row in rows}


def _owned(db, slug, owner):
    row = db.execute('SELECT descriptor FROM workflows WHERE id=? AND owner=?', (slug, owner)).fetchone()
    if not row:
        raise HTTPException(404, 'Workflow not found')
    return json.loads(row['descriptor'])


def _derive(parent, body):
    import engine

    try:
        descriptor = engine.derive(parent, body.overrides)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if body.description is not None:
        descriptor['description'] = body.description
    return descriptor


def _save(db, descriptor):
    db.execute('UPDATE workflows SET descriptor=? WHERE id=?', (store._json(descriptor), descriptor['id']))
    return descriptor


@router.post('', status_code=201)
def create(request: Request, body: Create):
    owner = require(request, 'admin')
    import engine
    import registry

    try:
        existing = engine.get(body.id, owner)
    except HTTPException as exc:
        if exc.status_code != 404:
            raise
        existing = None
    import images
    reviewed = {item['id'] for item in images.list_workflows()['workflows']}
    if existing or body.id in reviewed or any(body.id == item['id'] or body.id in item.get('aliases', []) for item in registry.catalog()):
        raise HTTPException(409, 'Workflow name is reserved')
    with _write() as db:
        if db.execute('SELECT 1 FROM workflows WHERE id=?', (body.id,)).fetchone():
            raise HTTPException(409, 'Workflow name is reserved')
        parent = engine.get(body.extends, owner)
        descriptor = _derive(parent, body)
        descriptor.update(id=body.id, extends=body.extends, version=1, published=False)
        db.execute('INSERT INTO workflows VALUES (?, ?, ?)', (body.id, owner, store._json(descriptor)))
        return descriptor


@router.patch('/{slug}')
def update(request: Request, slug: str, body: Update):
    owner = require(request, 'admin')
    with _write() as db:
        current = _owned(db, slug, owner)
        if current['published']:
            raise HTTPException(409, 'Unpublish before editing')
        descriptor = _derive(current, body)
        descriptor['version'] = current['version'] + 1
        return _save(db, descriptor)


def _publish(request, slug, published):
    owner = require(request, 'admin')
    import engine

    with _write() as db:
        descriptor = _owned(db, slug, owner)
        if published and not engine.ready(descriptor):
            raise HTTPException(409, 'Workflow dependencies are not installed')
        descriptor['published'] = published
        return _save(db, descriptor)


@router.post('/{slug}/publish')
def publish(request: Request, slug: str):
    return _publish(request, slug, True)


@router.post('/{slug}/unpublish')
def unpublish(request: Request, slug: str):
    return _publish(request, slug, False)


@router.delete('/{slug}')
def delete(request: Request, slug: str):
    owner = require(request, 'admin')
    with _write() as db:
        _owned(db, slug, owner)
        db.execute('DELETE FROM workflows WHERE id=?', (slug,))
        return {'id': slug, 'deleted': True}
