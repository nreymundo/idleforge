import importlib.util
import json
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import patch

import httpx
from fastapi import FastAPI

import openai_routes


class BackendBody(httpx.AsyncByteStream):
    def __init__(self, *chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


class OpenAIRoutesTest(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app = FastAPI()
        app.include_router(openai_routes.router)
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            base_url="http://local/v1/", transport=httpx.ASGITransport(app=app),
        ))

    def backend(self, handler):
        return patch.object(openai_routes, "AsyncClient", lambda **kwargs: httpx.AsyncClient(
            transport=httpx.MockTransport(handler), **kwargs,
        ))

    async def test_multipart_and_rate_limit_error_are_preserved(self):
        boundary = "testboundary"
        media = b"RIFF\x00\xffWAVE"
        payload = (b"--testboundary\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nparakeet\r\n"
                   b"--testboundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"voice.wav\"\r\n"
                   b"Content-Type: audio/wav\r\n\r\n" + media + b"\r\n--testboundary--\r\n")
        content_type = f"multipart/form-data; boundary={boundary}"
        error = b'{"error":{"code":"busy","message":"retry shortly"}}'
        for action in ("transcriptions", "translations"):
            with self.subTest(action=action):
                body = BackendBody(error)

                async def upstream(request):
                    self.assertEqual(request.url.path, f"/v1/audio/{action}")
                    self.assertEqual(request.url.query, b"a=%2F&a=2")
                    self.assertEqual(request.headers["content-type"], content_type)
                    self.assertNotIn("authorization", request.headers)
                    self.assertEqual(await request.aread(), payload)
                    return httpx.Response(429, stream=body, headers={
                        "Content-Type": "application/json", "Retry-After": "30",
                        "Connection": "X-Upstream-Only", "X-Upstream-Only": "drop",
                    })

                with self.backend(upstream):
                    response = await self.client.post(f"audio/{action}?a=%2F&a=2", content=payload, headers={
                        "Content-Type": content_type, "Authorization": "Bearer sensitive",
                    })
                self.assertEqual(response.status_code, 429)
                self.assertEqual(response.content, error)
                self.assertEqual(response.headers["Retry-After"], "30")
                self.assertNotIn("X-Upstream-Only", response.headers)
                self.assertTrue(body.closed)

    async def test_rejects_audio_backend_path_inputs(self):
        async def upstream(request):
            self.fail(f"Unsafe request reached {request.url.path}")

        with self.backend(upstream):
            for params in ({"voice_ref": "/voices/private.wav"},
                           {"voice_ref": {"type": "path", "path": "/voices/private.wav"}},
                           {"voice_ref": {"type": "base64", "data": "AA==", "path": "/voices/private.wav"}},
                           {"voice": ".."}):
                with self.subTest(params=params):
                    speech = await self.client.post("audio/speech", json={"model": "kokoro", **params})
                    self.assertEqual(speech.status_code, 422)
            result = await self.client.post("audio/transcriptions", json={"model": "parakeet", "audio": "/private.wav"})
            self.assertEqual(result.status_code, 415)

    async def test_speech_resolves_owned_voice_before_streaming(self):
        wav = b"RIFF\x00\x00\x00\x00WAVE"
        response_body = BackendBody(wav[:6], wav[6:])
        ref = {"type": "path", "path": "/voices/owner/demo/reference.wav"}

        async def upstream(request):
            self.assertEqual(request.url.path, "/v1/audio/speech")
            self.assertEqual(json.loads(await request.aread()), {
                "model": "fish-s2", "input": "Hello", "voice_ref": ref, "stream": True,
            })
            return httpx.Response(200, stream=response_body, headers={"Content-Type": "audio/wav"})

        with (self.backend(upstream), patch.object(openai_routes, "principal", return_value="owner"),
              patch.object(openai_routes.audio, "resolve_speech_voice", return_value={
                  "model": "fish-s2", "input": "Hello", "voice_ref": ref, "stream": True,
              }) as resolve):
            payload = {"model": "fish-s2", "input": "Hello", "voice": "demo", "stream": True}
            response = await self.client.post("audio/speech", json=payload)
        resolve.assert_called_once_with("owner", payload)
        self.assertEqual(response.content, wav)
        self.assertEqual(response.headers["Content-Type"], "audio/wav")
        self.assertTrue(response_body.closed)

    async def test_catalog_filter_and_missing_model(self):
        with patch.object(openai_routes.registry, "catalog", return_value=[
            {"id": "missing", "kind": "text", "installed": False},
            {"id": "kokoro", "kind": "speech", "installed": True},
        ]):
            models = await self.client.get("models", params={"kind": "speech"})
            self.assertEqual([model["id"] for model in models.json()["data"]], ["kokoro"])
            known = await self.client.get("models/missing")
            self.assertEqual(known.json(), {"id": "missing", "kind": "text", "installed": False,
                                           "object": "model", "created": 0, "owned_by": "idleforge"})
            unknown = await self.client.get("models/unknown")
            self.assertEqual(unknown.status_code, 404)

    @skipUnless(importlib.util.find_spec("openai"), "optional OpenAI SDK not installed")
    async def test_sdk_consumes_stream(self):
        from openai import AsyncOpenAI

        chunk = {
            "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "qwen4",
            "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}],
        }
        event = f"data: {json.dumps(chunk)}\n\n".encode()
        body = BackendBody(event[:23], event[23:], b"data: [DONE]\n\n")

        async def upstream(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertTrue(json.loads(await request.aread())["stream"])
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=body)

        with self.backend(upstream):
            async with AsyncOpenAI(api_key="test-key", base_url="http://local/v1/", http_client=self.client) as sdk:
                stream = await sdk.chat.completions.create(
                    model="qwen4", messages=[{"role": "user", "content": "Hi"}], stream=True,
                )
                async with stream:
                    self.assertEqual([part.choices[0].delta.content async for part in stream], ["Hello"])
        self.assertTrue(body.closed)
