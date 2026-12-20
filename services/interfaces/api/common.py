"""Shared trust boundary for public routes. Never forward a client key upstream."""
import hashlib
import json
import os
from pathlib import Path

from fastapi import HTTPException, Request

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = 'http://127.0.0.1:18079'
RETRIEVAL = 'http://127.0.0.1:18192'
SCOPES = {'admin', 'read', 'inference', 'artifacts', 'jobs', 'models:manage'}


def load_keys():
    value = os.getenv('IDLEFORGE_API_KEYS', '')
    if not value:
        return {}
    entries = json.loads(value)
    if not isinstance(entries, dict) or not entries:
        raise ValueError('Expected a nonempty bearer-key map')
    keys = {}
    for key, scopes in entries.items():
        if (len(key) < 24 or not key.isascii() or not key.isprintable() or ' ' in key or
                not isinstance(scopes, list) or not scopes or not set(scopes) <= SCOPES):
            raise ValueError('Invalid API key or scope list')
        keys[hashlib.sha256(key.encode()).hexdigest()] = frozenset(scopes)
    return keys


def principal(request: Request) -> str:
    return request.state.owner


def require(request: Request, *scopes: str) -> str:
    granted = request.state.scopes
    if 'admin' not in granted and not set(scopes) <= granted:
        raise HTTPException(403, 'Insufficient API key permissions')
    return principal(request)


def authorize(request: Request, keys: dict):
    if keys:
        scheme, _, token = request.headers.get('authorization', '').partition(' ')
        owner = hashlib.sha256(token.encode()).hexdigest()
        if scheme.lower() != 'bearer' or owner not in keys:
            raise HTTPException(401, 'Invalid API key', headers={'WWW-Authenticate': 'Bearer'})
        request.state.owner, request.state.scopes = owner, keys[owner]
    else:
        request.state.owner, request.state.scopes = 'local', {'admin'}

    path = request.scope['path'].rstrip('/')
    if path.startswith('/idleforge/v1/artifacts'):
        require(request, 'artifacts')
        if request.method == 'POST':
            require(request, 'inference')
    elif path.startswith('/idleforge/v1/jobs') or path == '/idleforge/v1/queue':
        require(request, 'jobs')
        if request.method == 'POST':
            require(request, 'inference')
    elif request.method in ('GET', 'HEAD'):
        require(request, 'read')
    elif path.startswith('/idleforge/v1/models/'):
        require(request, 'models:manage')
    else:
        require(request, 'inference')
