"""OpenAI-compatible requests routed through the inference policy gateway."""

import subprocess
from uuid import uuid4

import anyio
import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse, Response
from httpx import AsyncClient

import audio
import engine
import registry
from common import RETRIEVAL, ROOT, UPSTREAM, principal
from store import artifact

router = APIRouter()

_HOP_HEADERS = {
    b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization",
    b"proxy-connection", b"te", b"trailer", b"transfer-encoding", b"upgrade",
}
_REQUEST_HEADERS = {b"accept", b"accept-encoding", b"content-encoding", b"content-length", b"content-type"}
_TIMEOUT = httpx.Timeout(connect=5, read=None, write=60, pool=5)


def _end_to_end(raw):
    nominated = {token.strip().lower() for name, value in raw if name.lower() == b"connection"
                 for token in value.split(b",")}
    return [(name.lower(), value) for name, value in raw if name.lower() not in _HOP_HEADERS | nominated]


async def _close(client, upstream=None):
    with anyio.CancelScope(shield=True):
        try:
            if upstream is not None:
                await upstream.aclose()
        finally:
            await client.aclose()


class _UpstreamBody(StreamingResponse):
    def __init__(self, client, upstream):
        super().__init__(upstream.aiter_raw(), status_code=upstream.status_code)
        self.raw_headers = _end_to_end(upstream.headers.raw)
        self.client = client
        self.upstream = upstream

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await _close(self.client, self.upstream)


_FORMATS = {"mp3": ("mp3", "audio/mpeg"), "opus": ("opus", "audio/ogg"),
            "aac": ("adts", "audio/aac"), "flac": ("flac", "audio/flac")}


def _encode(wav, fmt):
    muxer, mime = _FORMATS[fmt]
    try:
        result = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-protocol_whitelist", "pipe",
                                 "-f", "wav", "-i", "pipe:0", "-map", "0:a:0", "-f", muxer, "pipe:1"],
                                input=wav, capture_output=True, check=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(502, "Could not encode speech") from exc
    return Response(result.stdout, media_type=mime)


async def _forward(request, *, base=UPSTREAM, payload=None, save_owner=None, as_json=False, encode=None):
    headers = [(name, value) for name, value in _end_to_end(request.headers.raw) if name in _REQUEST_HEADERS]
    content = request.stream()
    if payload is not None:
        headers = [(name, value) for name, value in headers if not name.startswith(b"content-")]
        content = None
    if save_owner is not None:
        headers = [(name, value) for name, value in headers if name != b"accept-encoding"]
        headers.append((b"accept-encoding", b"identity"))
    url = httpx.URL(base + request.url.path).copy_with(query=request.scope["query_string"])
    client = AsyncClient(timeout=_TIMEOUT, trust_env=False)
    try:
        try:
            outbound = client.build_request(request.method, url, headers=headers, content=content, json=payload)
        except ValueError as exc:
            raise HTTPException(422, "Invalid inference request") from exc
        upstream = await client.send(outbound, stream=True)
    except BaseException as exc:
        await _close(client)
        if isinstance(exc, httpx.RequestError):
            raise HTTPException(502, "Inference gateway unavailable") from exc
        raise
    if (save_owner is None and not encode) or not upstream.is_success:
        return _UpstreamBody(client, upstream)
    try:
        if encode:
            return await anyio.to_thread.run_sync(_encode, await upstream.aread(), encode)
        return await _save_wav(save_owner, upstream, as_json)
    except httpx.RequestError as exc:
        raise HTTPException(502, "Speech response was interrupted") from exc
    finally:
        await _close(client, upstream)


async def _save_wav(owner, upstream, as_json):
    mime = upstream.headers.get("content-type", "").split(";", 1)[0].lower()
    if mime not in {"audio/wav", "audio/x-wav", "audio/wave"}:
        raise HTTPException(502, "Speech backend did not return WAV audio")
    path = ROOT / "outputs" / "audio" / f"speech-{uuid4().hex}.wav"
    await anyio.Path(path.parent).mkdir(parents=True, exist_ok=True)
    try:
        async with await anyio.open_file(path, "xb") as output:
            async for chunk in upstream.aiter_bytes():
                await output.write(chunk)
        saved = await anyio.to_thread.run_sync(artifact, owner, path)
    except BaseException:
        with anyio.CancelScope(shield=True):
            await anyio.Path(path).unlink(missing_ok=True)
        raise
    if as_json:
        return JSONResponse({"artifact": saved})
    return FileResponse(path, media_type=mime, headers={"X-Idleforge-Artifact": saved["url"]})


@router.post("/v1/chat/completions")
@router.post("/v1/responses")
@router.post("/v1/completions")
async def inference(request: Request):
    return await _forward(request)


@router.post("/v1/embeddings")
@router.post("/v1/rerank")
async def retrieval(request: Request):
    return await _forward(request, base=RETRIEVAL)


@router.post("/v1/audio/transcriptions")
@router.post("/v1/audio/translations")
async def speech_recognition(request: Request):
    # The backend's alternate JSON form accepts server-local filenames.
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "multipart/form-data":
        raise HTTPException(415, "Upload audio as multipart/form-data")
    return await _forward(request)


@router.post("/v1/audio/speech")
async def speech(request: Request):
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(422, "Expected a JSON object") from exc
    if not isinstance(payload, dict):
        raise HTTPException(422, "Expected a JSON object")
    ref = payload.get("voice_ref")
    if ref is not None and (not isinstance(ref, dict) or ref.keys() != {"type", "data"}
                            or ref["type"] != "base64" or not isinstance(ref["data"], str)):
        raise HTTPException(422, "Use an owned voice name or an inline base64 voice reference")
    if ref is None:
        payload.pop("voice_ref", None)
    voice = payload.get("voice")
    if voice in (".", "..") or (voice is not None and not isinstance(voice, str)):
        raise HTTPException(422, "Voice must be a name, not a path")
    save = payload.pop("save", False)
    if not isinstance(save, bool):
        raise HTTPException(422, "save must be a boolean")
    output_format = payload.get("response_format", "wav" if save or payload.get("stream") else "mp3")
    if not isinstance(output_format, str):
        raise HTTPException(400, "Invalid response_format")
    encode = output_format if output_format in _FORMATS else None
    if encode and payload.get("stream"):
        raise HTTPException(400, "Streaming requires WAV or PCM")
    if save and (payload.get("stream") or output_format not in ("wav", "json")):
        raise HTTPException(422, "Saving speech requires non-streaming WAV or JSON output")
    if save or encode:
        payload["response_format"] = "wav"
    owner = principal(request)
    payload = await anyio.to_thread.run_sync(audio.resolve_speech_voice, owner, payload)
    return await _forward(request, payload=payload, save_owner=owner if save else None,
                          as_json=output_format == "json", encode=encode)


def _public_models(kind):
    if kind != "image":
        for model in registry.catalog():
            if model["kind"] != "image" and (kind == "all" or model["kind"] == kind):
                yield model
    if kind in ("all", "image"):
        for slug in engine.published():
            yield {"id": slug}


def _openai_model(model):
    return {**model, "object": "model", "created": 0, "owned_by": "idleforge"}


@router.get("/v1/models")
def list_models(kind: str = "all"):
    return {"object": "list", "data": [_openai_model(model) for model in _public_models(kind)]}


@router.get("/v1/models/{model_id:path}")
def retrieve_model(model_id: str):
    for model in _public_models("all"):
        if model["id"] == model_id:
            return _openai_model(model)
    raise HTTPException(404, "Model not found")
