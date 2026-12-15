import io
import json
import os
import secrets
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import common
import openai_routes
import server
import store


class ApiTest(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(store, 'ROOT', Path(temp)))
        self.key = secrets.token_hex(24)
        scopes = json.dumps({self.key: ['read', 'jobs']})
        with patch.dict(os.environ, IDLEFORGE_API_KEYS=scopes):
            self.enterContext(patch.object(server.app.state, 'keys', common.load_keys()))
        self.client = self.enterContext(TestClient(server.app))

    def test_scoped_key_cannot_indirectly_generate_or_unload(self):
        base = '/idleforge/v1/'
        self.assertEqual(self.client.get(base + 'models').status_code, 401)
        self.client.headers['Authorization'] = 'Bearer ' + self.key
        self.assertEqual(self.client.post(base + 'models/fast/unload').status_code, 403)
        response = self.client.post(base + 'jobs', json={'kind': 'image', 'payload': {'prompt': 'test'}})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.client.get(base + 'queue').json()['queued'], 0)
        self.assertEqual(self.client.get(base + 'artifacts').status_code, 403)

    def test_offline_discovery_is_consistent_across_namespaces(self):
        self.client.headers['Authorization'] = 'Bearer ' + self.key
        with patch('httpx.request', side_effect=AssertionError('unexpected backend probe')):
            entries = self.client.get('/v1/models').json()['data']
            images = self.client.get('/idleforge/v1/models?kind=image').json()['models']
            self.assertEqual({m['id'] for m in entries if m['kind'] == 'image'}, {m['id'] for m in images})
            self.assertIn('flux2-klein-9b', {m['id'] for m in images})
            self.assertEqual(self.client.get('/idleforge/v1/models/qwen-edit/capabilities').json()['requires_reference'], True)
            schema = self.client.get('/openapi.json').json()
            self.assertIn('security', schema['paths']['/v1/images/generations']['post'])

    def test_hermes_compressed_formats_are_not_mislabeled_wav(self):
        data = io.BytesIO()
        with wave.open(data, 'wb') as wav:
            wav.setparams((1, 2, 24000, 0, 'NONE', ''))
            wav.writeframes(bytes(4800))
        for fmt, signature in [('mp3', b'ID3'), ('opus', b'OggS'), ('flac', b'fLaC'), ('aac', b'\xff')]:
            self.assertTrue(openai_routes._encode(data.getvalue(), fmt).body.startswith(signature))
