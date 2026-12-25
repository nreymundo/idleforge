"""Model inventory and non-forcing controls for the configured inference stack."""

import json
import os
import shutil
import stat
from pathlib import Path
from urllib.parse import quote

import httpx
import yaml
from fastapi import APIRouter, HTTPException

from common import RETRIEVAL, ROOT, UPSTREAM

router = APIRouter(prefix="/idleforge/v1")
CPU_AUDIO = "http://127.0.0.1:18190"
AUDIO_CONFIG = "services/audio/audiocpp"
AUDIO_KINDS = {"tts": "speech", "asr": "transcription", "align": "alignment"}
AUDIO_GENERATION = {"ace_step": "music", "stable_audio": "sfx"}
BASALT_FILES = {"qwen4": "config.json"}
TYPED = {"d3-nano": ("decisions", "llm/transformers/d3-nano/"),
         "qwen25-coder-fim": ("fim", "llm/gguf/Qwen/Qwen2.5-Coder-1.5B")}
RETRIEVAL_MODELS = {
    "embed": ("embedding", "Multilingual E5 Small", {"dimensions": 384, "input_type": "query"}),
    "rerank": ("rerank", "Multilingual MiniLM L12", {"return_documents": False}),
}


def _json(path: Path):
    with path.open() as stream:
        return json.load(stream)


def _router_models():
    path = ROOT / os.environ.get("ROUTER_CONFIG", "services/inference/config.yaml")
    with path.open() as stream:
        return yaml.safe_load(stream)["models"]


def _audio_models():
    audio = {}
    for name, backend, mounts in (
        ("asr", "audiocpp-cpu", {"models": "audio/stt", "kokoro": "audio/tts/Kokoro"}),
        ("tts", "audiocpp-gpu", {"models": "audio/tts", "music": "audio/music", "effects": "audio/effects"}),
    ):
        for model in _json(ROOT / AUDIO_CONFIG / f"{name}.json")["models"]:
            task = model["task"]
            kind = AUDIO_GENERATION[model["family"]] if task == "gen" else AUDIO_KINDS[task]
            _, mount, relative = model["path"].split("/", 2)
            defaults = dict(model.get("default_request_options", {}))
            if "default_voice_preset" in model:
                defaults["voice"] = model["default_voice_preset"]["voice_id"]
            model_id = model["id"]
            audio[model_id] = (kind, backend, mounts[mount] + "/" + relative, defaults)
    return audio


def _entry(model_id, config, kind, backend, files, defaults, inventory):
    def available(name):
        try:
            info = (ROOT / "models" / name).stat()
        except (FileNotFoundError, NotADirectoryError):
            return False
        expected = inventory.get(name)
        return stat.S_ISREG(info.st_mode) and (expected is None or info.st_size == expected)

    return {
        "id": model_id,
        "kind": kind,
        "backend": backend,
        "latency": "warm" if backend in {"audiocpp-cpu", "retrieval"} else "leased",
        "description": config.get("description", config.get("name", model_id)),
        "aliases": config.get("aliases", []),
        "defaults": defaults,
        "requires_reference": False,
        "files": files,
        "installed": bool(files) and all(available(name) for name in files),
        "modalities": config.get("capabilities", {}),
    }


def catalog() -> list[dict]:
    """List configured models without probing or waking any backend."""
    from images import models

    routes = _router_models()
    inventory = {item["path"]: item.get("bytes") for item in _json(ROOT / "manifests/models.json")["files"]}
    image_route = routes.get("comfyui_auto", {})
    entries = {}
    if "comfyui_auto" in routes:
        for model_id, metadata in models().items():
            entry = _entry(model_id, image_route, "image", "comfyui", metadata["files"], metadata["defaults"], inventory)
            entries[model_id] = {**entry, **metadata, "installed": entry["installed"]}
    for model_id, (kind, description, defaults) in RETRIEVAL_MODELS.items():
        files = [f"llm/retrieval/{model_id}/{name}" for name in ("model.onnx", "tokenizer.json")]
        entries[model_id] = _entry(model_id, {"description": description}, kind, "retrieval",
                                   files, defaults, inventory)
    audio = _audio_models()
    basalt = ROOT / os.environ.get("BASALT_CONFIG_DIR", "services/llm/basalt")
    for model_id, config in routes.items():
        if config.get("unlisted"):
            continue
        if model_id in audio:
            kind, backend, filename, defaults = audio[model_id]
            files = [filename]
        elif model_id in TYPED:
            kind, prefix = TYPED[model_id]
            backend, defaults = "router", {}
            files = [p for p in inventory if p.startswith(prefix)]
        else:
            kind, backend, defaults = "llm", "router", {}
            settings = basalt / BASALT_FILES.get(model_id, f"{model_id}.json")
            files = (["llm/basalt/" + model["model"].removeprefix("/models/")
                      for model in _json(settings)["models"]] if settings.is_file() else [])
        entries[model_id] = _entry(model_id, config, kind, backend, files, defaults, inventory)
    return sorted(entries.values(), key=lambda entry: entry["id"])


def _model(model_id):
    for entry in catalog():
        if model_id == entry["id"] or model_id in entry["aliases"]:
            return entry
    raise HTTPException(404, "Unknown model")


def _request(method, path, *, base=UPSTREAM, timeout=5.0, **kwargs):
    try:
        response = httpx.request(method, base + path, timeout=timeout, trust_env=False, **kwargs)
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Inference backend timed out") from exc
    except httpx.RequestError as exc:
        raise HTTPException(502, "Inference backend is unreachable") from exc
    if not response.is_success:
        status = response.status_code
        retry_after = response.headers.get("Retry-After")
        raise HTTPException(status if status in {404, 409, 429, 503, 504} else 502,
                            f"Inference backend returned HTTP {status}",
                            headers={"Retry-After": retry_after} if retry_after else None)
    return response


def _response_json(response):
    try:
        data = response.json()
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    raise HTTPException(502, "Invalid inference backend response")


def _running():
    data = _response_json(_request("GET", "/running"))
    try:
        return {entry["model"]: entry["state"] for entry in data["running"]}
    except (KeyError, TypeError) as exc:
        raise HTTPException(502, "Invalid router running-model response") from exc


def _route(entry):
    return "comfyui_auto" if entry["backend"] == "comfyui" else entry["id"]


def _can_unload(entry):
    return entry["backend"].startswith("audiocpp-")


def _loaded_retrieval():
    try:
        data = _response_json(_request("GET", "/health", base=RETRIEVAL, timeout=2))
    except HTTPException:
        return []
    loaded = data.get("models")
    return [name for name in RETRIEVAL_MODELS if name in loaded] if isinstance(loaded, list) else []


def _gate_gpu():
    gpu = _gateway_status()["gpu"]
    if not gpu["available"]:
        raise HTTPException(503, gpu.get("reason", "GPU unavailable"), headers={"Retry-After": "30"})


@router.get("/models")
def list_models(kind: str = "all", installed: bool | None = None):
    return {"models": [entry for entry in catalog()
                       if (kind == "all" or entry["kind"] == kind)
                       and (installed is None or entry["installed"] == installed)]}


@router.get("/models/{model_id:path}/capabilities")
def model_capabilities(model_id: str):
    entry = _model(model_id)
    return {"id": entry["id"], "kind": entry["kind"], "modalities": entry["modalities"],
            "defaults": entry["defaults"], "requires_reference": entry["requires_reference"],
            "supports_reference": entry.get("supports_reference", False),
            "preload": "model" if entry["backend"] == "router" else "backend",
            "unload": "unsupported" if entry["backend"] == "retrieval" else (
                "weights" if _can_unload(entry) else "backend")}

@router.get("/models/{model_id:path}")
def model_details(model_id: str):
    return _model(model_id)


@router.post("/models/{model_id:path}/load")
def load_model(model_id: str):
    entry = _model(model_id)
    if not entry["installed"]:
        raise HTTPException(409, "Model files are not installed")
    if entry["backend"] == "retrieval":
        if entry["id"] not in _loaded_retrieval():
            raise HTTPException(503, "Retrieval model is not loaded")
        return {"id": entry["id"], "state": "ready", "level": "backend"}
    if entry["latency"] == "leased":
        _gate_gpu()
    route = quote(_route(entry), safe="/")
    endpoint = "system_stats" if entry["backend"] == "comfyui" else "health"
    _request("GET", f"/upstream/{route}/{endpoint}", timeout=210.0)
    return {"id": entry["id"], "state": "ready", "level": "model" if entry["backend"] == "router" else "backend"}


@router.post("/models/{model_id:path}/unload")
def unload_model(model_id: str):
    entry = _model(model_id)
    canonical = entry["id"]
    backend = entry["backend"]
    if backend == "retrieval":
        raise HTTPException(409, "Retrieval models stay loaded in the CPU worker")
    task_path = "/v1/tasks/unload_models"
    kwargs = {"json": {"model_ids": [canonical]}, "timeout": 210.0}
    if backend == "audiocpp-cpu":
        response = _request("POST", task_path, base=CPU_AUDIO, **kwargs)
    else:
        running = _running()
        if not _can_unload(entry):
            # Drain the lease proxy, never call llama-swap's destructive unload.
            route = _route(entry)
            gpu = _gateway_status()["gpu"]
            parked = set(gpu.get("parked_models") or [])
            if gpu.get("parked"):
                parked.add(gpu["parked"])
            if route not in running:
                if route not in parked:
                    return {"id": canonical, "state": "unloaded"}
            elif running[route] != "ready":
                raise HTTPException(409, "Backend is not ready to drain")
            _request("POST", "/idleforge/release/" + quote(route, safe=""))
            return {"id": canonical, "state": "draining", "level": "backend"}
        siblings = (entry for entry in catalog() if entry["backend"] == backend)
        audio_routes = {"audiocpp_auto", *(_route(sibling) for sibling in siblings)}
        active = audio_routes.intersection(running)
        if not active:
            return {"id": canonical, "state": "unloaded"}
        ready = sorted(route for route in active if running[route] == "ready")
        if not ready:
            raise HTTPException(409, "Audio backend is not ready")
        _gate_gpu()
        route = quote(ready[0], safe="/")
        response = _request("POST", f"/upstream/{route}{task_path}", **kwargs)
    result = _response_json(response)
    not_found = result.get("not_found")
    if not isinstance(not_found, list) or not isinstance(result.get("unloaded"), list):
        raise HTTPException(502, "Invalid audio unload response")
    if canonical in not_found:
        raise HTTPException(404, "Model is not registered in the audio backend")
    return {"id": canonical, "state": "unloaded"}


def _gateway_status():
    data = _response_json(_request("GET", "/idleforge/status"))
    try:
        if isinstance(data["cpu"]["available"], bool) and isinstance(data["gpu"]["available"], bool):
            return data
    except (KeyError, TypeError):
        pass
    raise HTTPException(502, "Invalid gateway status response")


@router.get("/status")
def status():
    data = _gateway_status()
    return {**data, "running": _running()}


@router.get("/backends")
def backends():
    data = _gateway_status()
    groups = {}
    for entry in catalog():
        groups.setdefault(entry["backend"], []).append(entry["id"])
    result = []
    for backend, model_ids in sorted(groups.items()):
        if backend == "retrieval":
            loaded = _loaded_retrieval()
            result.append({"id": backend, "models": model_ids, "loaded": loaded, "available": bool(loaded)})
        else:
            device = "cpu" if backend == "audiocpp-cpu" else "gpu"
            result.append({"id": backend, "models": model_ids, "available": data[device]["available"]})
    return {"backends": result}


@router.get("/capabilities")
def capabilities():
    entries = catalog()
    return {"model_kinds": sorted({entry["kind"] for entry in entries}),
            "model_lifecycle": {"load": "router readiness probe; lazy weights load on inference",
                                "unload": "audio weights or graceful backend drain for shared image and LLM leases"}}


@router.get("/resources")
def resources():
    from images import list_workflows
    from engine import BUNDLED
    from workflow_store import entries
    data = _gateway_status()
    disk = {}
    for directory in ("models", "outputs"):
        path = ROOT / directory
        if path.is_dir():
            total, used, free = shutil.disk_usage(path)
            disk[directory] = {"total_bytes": total, "used_bytes": used, "free_bytes": free}
    return {"cpu": data["cpu"], "gpu": data["gpu"], "disk": disk,
            "workflows": sorted(set(BUNDLED) | set(entries()) | {entry["id"] for entry in list_workflows()["workflows"]})}
