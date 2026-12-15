import base64
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Literal
from uuid import uuid4

import httpx
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from common import ROOT, UPSTREAM, principal
from store import artifact, register

router = APIRouter(prefix="/idleforge/v1")
_publish_lock = Lock()
CPU = "http://127.0.0.1:18190"
GPU_SPEECH = {"breeze-tts", "fish-s2", "index-tts"}
REFERENCE_LIMIT = 5 * 1024 * 1024
ALIGNMENT_LIMIT = 24 * 1024 * 1024
DEFAULT_PREVIEW = "This is a preview of the voice you designed."
VOICE_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$"
VoiceName = Annotated[str, StringConstraints(pattern=VOICE_PATTERN)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16000)]
Seed = Annotated[int, Field(ge=0, le=2**32 - 1)]
BusyTimeout = Annotated[int, Field(ge=0, le=300000)]


class AudioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Design(AudioRequest):
    name: VoiceName
    description: Text
    preview_text: Text = DEFAULT_PREVIEW
    seed: Seed | None = None
    busy_timeout_ms: BusyTimeout | None = None


class Clone(AudioRequest):
    name: VoiceName
    reference: Annotated[str, StringConstraints(min_length=1, max_length=512)]
    transcript: Text
    text: Text | None = None
    model: Literal["fish-s2", "index-tts", "breeze-tts"] = "fish-s2"
    seed: Seed | None = None
    busy_timeout_ms: BusyTimeout | None = None


class Generation(AudioRequest):
    prompt: Text
    duration_seconds: Annotated[float, Field(gt=0, le=300)] = 10
    seed: Seed = 42
    busy_timeout_ms: BusyTimeout | None = None


class Music(Generation):
    model: Literal["ace-step"] = "ace-step"
    lyrics: Text = "[Instrumental]"


class Effects(Generation):
    model: Literal["stable-sfx"] = "stable-sfx"


class RecipeInput(AudioRequest):
    text: Text | None = None
    language: Text | None = None
    instruct: Text | None = None
    voice_id: VoiceName | None = None
    reference_text: Text | None = None
    voice_ref: dict[Literal["type", "data"], str] | None = None


class Recipe(AudioRequest):
    recipe: VoiceName
    models: Annotated[dict[VoiceName, VoiceName], Field(min_length=1)]
    request: RecipeInput
    busy_timeout_ms: BusyTimeout | None = None


class AlignmentFields(AudioRequest):
    model: Literal["qwen3-align"] = "qwen3-align"
    text: Text
    language: Text | None = None
    busy_timeout_ms: BusyTimeout | None = None


class AlignmentJob(AlignmentFields):
    audio_base64: Annotated[str, StringConstraints(max_length=((ALIGNMENT_LIMIT + 2) // 3) * 4)]


def _call(method, route, *, base=UPSTREAM, **kwargs):
    try:
        response = httpx.request(method, base + route, timeout=httpx.Timeout(900, connect=5), **kwargs)
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Audio backend timed out") from exc
    except httpx.RequestError as exc:
        raise HTTPException(502, "Audio backend is unavailable") from exc
    if not response.is_success:
        try:
            detail = response.json()
        except ValueError:
            detail = "Audio backend rejected the request"
        headers = {"Retry-After": response.headers["retry-after"]} if "retry-after" in response.headers else None
        raise HTTPException(response.status_code, detail, headers)
    return response


def _json(response):
    try:
        data = response.json()
    except ValueError as exc:
        raise HTTPException(502, "Audio backend returned invalid JSON") from exc
    if not isinstance(data, dict):
        raise HTTPException(502, "Audio backend returned an unexpected result")
    return data


def _wav(data, status):
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise HTTPException(status, "Expected WAV audio")
    return data


def _decode(value, limit, status):
    if not isinstance(value, str) or len(value) > ((limit + 2) // 3) * 4:
        raise HTTPException(status, "Invalid or oversized base64 audio")
    try:
        data = base64.b64decode(value, validate=True)
    except ValueError as exc:
        raise HTTPException(status, "Invalid base64 audio") from exc
    if len(data) > limit:
        raise HTTPException(status, "Oversized audio")
    return _wav(data, status)


def _save(owner, data, prefix):
    path = ROOT / "outputs" / "audio" / f"{prefix}-{uuid4().hex}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return artifact(owner, path)


def _owner_key(owner):
    return hashlib.sha256(owner.encode()).hexdigest()


def _library(owner):
    return ROOT / "data" / "audio" / "voices" / _owner_key(owner)


def _voice(owner, name):
    folder = _library(owner) / name
    try:
        return json.loads((folder / "voice.json").read_text())
    except FileNotFoundError:
        raise HTTPException(404, "Voice not found") from None


def resolve_speech_voice(owner: str, payload: dict) -> dict:
    """Resolve an owned library name before forwarding OpenAI-compatible speech."""
    name = payload.get("voice")
    if not isinstance(name, str) or not name:
        return payload
    if "/" in name or "\\" in name:
        raise HTTPException(422, "Voice must be a name, not a path")
    # Model-native voice IDs may use syntax other than the library's simple names.
    if not re.fullmatch(VOICE_PATTERN, name) or not (_library(owner) / name / "voice.json").is_file():
        return payload
    if payload.get("model") not in GPU_SPEECH:
        raise HTTPException(422, "Library voices require a GPU speech model")
    if "voice_ref" in payload:
        raise HTTPException(422, "Use either a library voice or an explicit voice reference")
    voice = _voice(owner, name)
    result = payload.copy()
    del result["voice"]
    result["voice_ref"] = {"type": "path", "path": f"/voices/{_owner_key(owner)}/{name}/reference.wav"}
    result.setdefault("reference_text", voice["transcript"])
    return result


def _publish_voice(owner, name, reference, preview, *, model, transcript, **fields):
    library = _library(owner)
    library.mkdir(parents=True, exist_ok=True)
    destination = library / name
    with TemporaryDirectory(prefix=".voice-", dir=library) as temp:
        staging = Path(temp) / name
        staging.mkdir()
        (staging / "reference.wav").write_bytes(reference)
        with _publish_lock:
            _ensure_new(owner, name)
            details = {
                "voice": name, "model": model, "transcript": transcript,
                "created_at": datetime.now(timezone.utc).isoformat(), **fields,
                "preview": _save(owner, preview, name),
            }
            (staging / "voice.json").write_text(json.dumps(details), encoding="utf-8")
            staging.rename(destination)
    return details


def _ensure_new(owner, name):
    if (_library(owner) / name).exists():
        raise HTTPException(409, "Voice already exists")


def _speech(model, text, body):
    response = _call("POST", "/v1/audio/speech", json={
        "model": model, "input": text, "response_format": "wav", **body,
    })
    return _wav(response.content, 502)


def _request(value_type, payload):
    try:
        return value_type.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False, include_input=False)) from exc


def design_voice(owner, payload):
    request = _request(Design, payload)
    _ensure_new(owner, request.name)
    body = request.model_dump(include={"seed", "busy_timeout_ms"}, exclude_none=True)
    wav = _speech("breeze-tts", request.preview_text, {**body, "instruct": request.description})
    return _publish_voice(owner, request.name, wav, wav, model="breeze-tts",
                          transcript=request.preview_text, description=request.description, seed=request.seed)


def _reference(value):
    root = (ROOT / "inputs").resolve()
    ref = Path(value)
    if ref.is_absolute() or "\0" in value:
        raise HTTPException(422, "Reference must be a relative path under inputs")
    if ref.parts and ref.parts[0] == "inputs":
        ref = Path(*ref.parts[1:])
    path = (root / ref).resolve()
    if not path.is_relative_to(root):
        raise HTTPException(422, "Reference must stay under inputs")
    if not path.is_file():
        raise HTTPException(404, "Reference audio not found")
    with path.open("rb") as file:
        wav = file.read(REFERENCE_LIMIT + 1)
    if len(wav) > REFERENCE_LIMIT:
        raise HTTPException(413, "Reference WAV exceeds 5 MiB")
    return _wav(wav, 422)


def clone_voice(owner, payload):
    request = _request(Clone, payload)
    _ensure_new(owner, request.name)
    wav = _reference(request.reference)
    body = request.model_dump(include={"seed", "busy_timeout_ms"}, exclude_none=True)
    body["voice_ref"] = {"type": "base64", "data": base64.b64encode(wav).decode("ascii")}
    body["reference_text"] = request.transcript
    preview = _speech(request.model, request.text or request.transcript, body)
    return _publish_voice(owner, request.name, wav, preview, model=request.model,
                          transcript=request.transcript, seed=request.seed)


def _generate(owner, request):
    parameters = {"text": request.prompt, "duration_seconds": request.duration_seconds, "seed": request.seed}
    if isinstance(request, Music):
        parameters.update(task_route="text2music", lyrics=request.lyrics)
    body = request.model_dump(include={"model", "busy_timeout_ms"}, exclude_none=True)
    data = _json(_call("POST", "/audioapi/v1/tasks/run", json={**body, "request": parameters}))
    wav = _decode(data.pop("audio", None), 256 * 1024 * 1024, 502)
    return {**data, "model": request.model, "audio": _save(owner, wav, request.model)}


def generate_music(owner, payload):
    return _generate(owner, _request(Music, payload))


def generate_effects(owner, payload):
    return _generate(owner, _request(Effects, payload))


def run_recipe(owner, payload):
    request = _request(Recipe, payload)
    body = request.model_dump(exclude_none=True)
    reference = body["request"].get("voice_ref")
    if reference is not None:
        if reference.get("type") != "base64":
            raise HTTPException(422, "Recipe voice_ref must be inline base64 WAV")
        _decode(reference.get("data"), REFERENCE_LIMIT, 422)
    data = _json(_call("POST", "/audiocpp/v1/recipes/run", json=body))
    if audio := data.get("audio"):
        data["audio"] = _save(owner, _decode(audio, 256 * 1024 * 1024, 502), request.recipe)
    return data


def _align(wav, fields):
    if len(wav) > ALIGNMENT_LIMIT:
        raise HTTPException(413, "Alignment WAV exceeds 24 MiB")
    return _json(_call("POST", "/v1/audio/alignments", base=CPU,
                       files={"file": ("input.wav", _wav(wav, 422), "audio/wav")},
                       data=fields.model_dump(exclude_none=True)))


def align_job(owner, payload):
    request = _request(AlignmentJob, payload)
    fields = AlignmentFields.model_validate(request.model_dump(exclude={"audio_base64"}))
    return _align(_decode(request.audio_base64, ALIGNMENT_LIMIT, 422), fields)


@router.get("/voices")
@router.get("/audio/voices")
def list_voices(request: Request):
    owner = principal(request)
    voices = [_voice(owner, entry.name) for entry in sorted(_library(owner).glob("*"))
              if not entry.name.startswith(".") and (entry / "voice.json").is_file()]
    return {"voices": voices}


@router.get("/voices/{name}")
@router.get("/audio/voices/{name}")
def get_voice(name: VoiceName, request: Request):
    return _voice(principal(request), name)


@router.post("/voices/design", status_code=201)
@router.post("/audio/voices", status_code=201)
def create_voice(body: Design, request: Request):
    return design_voice(principal(request), body.model_dump())


@router.post("/voices/clone", status_code=201)
@router.post("/audio/voices/clone", status_code=201)
def create_clone(body: Clone, request: Request):
    return clone_voice(principal(request), body.model_dump())


@router.post("/audio/music")
def music(body: Music, request: Request):
    return _generate(principal(request), body)


@router.post("/audio/sfx")
def effects(body: Effects, request: Request):
    return _generate(principal(request), body)


@router.get("/recipes")
def recipes():
    return _json(_call("GET", "/v1/recipes", base=CPU))


@router.post("/recipes/run")
def recipe(body: Recipe, request: Request):
    return run_recipe(principal(request), body.model_dump())


@router.post("/audio/alignments")
def align(file: Annotated[UploadFile, File()], text: Annotated[Text, Form()],
          model: Annotated[Literal["qwen3-align"], Form()] = "qwen3-align",
          language: Annotated[Text | None, Form()] = None,
          busy_timeout_ms: Annotated[BusyTimeout | None, Form()] = None):
    fields = AlignmentFields(model=model, text=text, language=language, busy_timeout_ms=busy_timeout_ms)
    return _align(file.file.read(ALIGNMENT_LIMIT + 1), fields)


register("voice.design", design_voice)
register("voice.clone", clone_voice)
register("audio.music", generate_music)
register("audio.sfx", generate_effects)
register("audio.align", align_job)
register("recipe.run", run_recipe)
