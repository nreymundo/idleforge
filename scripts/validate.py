#!/usr/bin/env python3
"""Check repository metadata or normalized Compose JSON without starting services."""

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import models


SERVICES = models.ROOT / "services"
# Existing artifacts whose upstream terms have yet to be established.
UNKNOWN_LICENSES = {
    "audio/diarization/embedding.onnx",
    "audio/diarization/segmentation.onnx",
    "audio/stt/Whisper/whisper-large-v3-turbo-q8_0.gguf",
    "visual/checkpoints/Illustrious-XL-v0.1.safetensors",
    "visual/frame_interpolation/rife_v4.26.safetensors",
    "visual/loras/Flux_2-Turbo-LoRA_comfyui.safetensors",
    "visual/loras/add-detail-xl.safetensors",
    "visual/text_encoders/qwen_3_8b_fp8mixed.safetensors",
    "visual/vae/flux2-vae.safetensors",
}


def inventory():
    entries = models.load_inventory()
    ids = {e["id"] for e in entries if e["path"].startswith("visual/")}
    for entry in entries:
        path = entry["path"]
        if not path.startswith(("audio/", "visual/", "llm/")):
            raise ValueError(f"{path}: unknown model category")
        if set(entry.get("compatible_models", [])) - ids:
            raise ValueError(f"{path}: unknown compatible model ID")
        label = entry.get("license")
        if label is None and path in UNKNOWN_LICENSES:
            print(f"warning: {path}: license unknown", file=sys.stderr)
        elif not isinstance(label, str) or not label.strip():
            raise ValueError(f"{path}: missing license")
        if "source" in entry:
            models.https_url(entry["source"])
        if "backup" in entry:
            if (
                "source" not in entry
                and path != "visual/loras/add-detail-xl.safetensors"
            ):
                raise ValueError(f"{path}: missing backup source")
            if not isinstance(entry["backup"], str) or not entry["backup"].strip():
                raise ValueError(f"{path}: missing backup explanation")
            if "url" in entry:
                raise ValueError(f"{path}: use source for backup-only entries")
            continue
        url = urlsplit(entry["url"])
        if url.query or not (
            url.hostname == "huggingface.co"
            and re.fullmatch(r"/[^/]+/[^/]+/resolve/[a-f0-9]{40}/.+", url.path)
            or url.hostname == "github.com"
            and re.fullmatch(r"/[^/]+/[^/]+/releases/download/[^/]+/.+", url.path)
        ):
            raise ValueError(f"{path}: expected a pinned model URL")
    return {entry["path"] for entry in entries}


def manager_configs():
    # Inspect the literal without importing the Docker-backed service.
    path = SERVICES / "inference/manager.py"
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "CONFIGS" for t in node.targets
        ):
            configs = ast.literal_eval(node.value)
            if isinstance(node.value, ast.Dict) and len(configs) == len(
                node.value.keys
            ):
                return configs
    raise ValueError("manager.py: expected one CONFIGS mapping with unique keys")


def manifests():
    try:
        import yaml
    except ImportError:
        sys.exit("manifests: install python3-yaml to check inference routing")

    paths = inventory()
    provenance = json.loads((models.ROOT / "manifests/provenance.json").read_text())
    if provenance["schema_version"] != 1 or not provenance["applications"]:
        raise ValueError("invalid provenance inventory")
    for app in provenance["applications"]:
        models.https_url(app["evidence"])
        source = Path(app["used_by"])
        if (
            not source.is_relative_to("services")
            or ".." in source.parts
            or not (models.ROOT / source).is_file()
            or not all(app[key].strip() for key in ("name", "license", "reference"))
        ):
            raise ValueError(f"invalid provenance entry for {source}")
    configs = manager_configs()
    presets = SERVICES / "llm/basalt"
    if not configs or set(configs.values()) != {p.name for p in presets.glob("*.json")}:
        raise ValueError("manager CONFIGS and Basalt preset filenames disagree")
    for name, filename in configs.items():
        preset = json.loads((presets / filename).read_text())
        (model,) = preset["models"]
        if model["alias"] != name:
            raise ValueError(f"{filename}: expected alias {name}")
        path = model["model"]
        if (
            not path.startswith("/models/")
            or "llm/basalt/" + path.removeprefix("/models/") not in paths
        ):
            raise ValueError(f"{filename}: model missing from inventory")

    try:
        config = yaml.safe_load((SERVICES / "inference/config.yaml").read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"inference/config.yaml: {exc}") from exc
    router = config["routing"]["router"]
    groups = router["settings"]["groups"]
    routes = config["models"]
    gpu = groups["gpu"]["members"]
    cpu = groups["cpu"]["members"]
    if (
        router["use"] != "group"
        or groups["gpu"]["swap"] is not True
        or groups["cpu"]["swap"] is not False
    ):
        raise ValueError("routing must swap GPU leases and keep CPU models available")
    if set(gpu + cpu) != set(routes) or len(gpu + cpu) != len(routes):
        raise ValueError("each route must belong to exactly one CPU or GPU group")
    if not (
        configs.keys()
        | {"comfyui_auto", "audiocpp_auto", "d3-nano", "qwen25-coder-fim"}
    ) <= set(gpu):
        raise ValueError("all manager backends must have GPU routes")
    names = set(routes)
    for name, route in routes.items():
        aliases = route.get("aliases", [])
        if not isinstance(aliases, list):
            raise ValueError(f"{name}: expected an alias list")
        for alias in aliases:
            if not isinstance(alias, str) or not alias.strip() or alias in names:
                raise ValueError(f"{name}: invalid or duplicate alias {alias}")
            names.add(alias)
        cmd = route["cmd"].split()
        if name in gpu:
            backend = (
                name
                if name in configs
                or name in {"comfyui_auto", "d3-nano", "qwen25-coder-fim"}
                else "audiocpp_auto"
            )
            if cmd != ["python", "/lease.py", backend, "${PORT}"]:
                raise ValueError(f"{name}: expected a GPU lease for {backend}")
        elif "/lease.py" in cmd:
            raise ValueError(f"{name}: CPU routes cannot request GPU leases")


def compose(services):
    loopback = {"127.0.0.1", "::1"}
    for name, key in [("open-webui", "HOST"), ("heiss", "HOST"), ("caddy", "LAN_BIND")]:
        if (
            name in services
            and services[name].get("environment", {}).get(key) not in loopback
        ):
            raise ValueError(f"{name}: {key} must default to loopback")
    if services["manager"].get("network_mode") != "none":
        raise ValueError("manager must remain isolated from the network")
    for name, service in services.items():
        if service.get("privileged"):
            raise ValueError(f"{name}: privileged containers are forbidden")
        for port in service.get("ports", []):
            if port.get("host_ip") not in loopback:
                raise ValueError(f"{name}: published ports must bind to loopback")
        for mount in service.get("volumes", []):
            source = Path(mount.get("source", ""))
            target = Path(mount["target"])
            if name != "manager" and (
                source.name == "docker.sock"
                or target.name == "docker.sock"
                or str(source) in {"/", "/var", "/var/run", "/run"}
            ):
                raise ValueError(f"{name}: only manager may mount the Docker socket")
            weights = source.is_relative_to(models.MODELS) or str(target) in {
                "/weights",
                "/models",
                "/app/models",
                "/kokoro",
            }
            installer = (
                name == "audio-align-models"
                and str(target) == "/models"
                and source.name == "audio"
            )
            if weights and not installer and mount.get("read_only") is not True:
                raise ValueError(f"{name}: model mount {target} must be read-only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["manifests", "compose"])
    check = parser.parse_args().check
    try:
        if check == "manifests":
            manifests()
        else:
            compose(json.load(sys.stdin)["services"])
    except (
        OSError,
        ValueError,
        TypeError,
        LookupError,
        AttributeError,
        SyntaxError,
    ) as exc:
        sys.exit(f"{check}: {exc}")
    print(f"{check}: OK")
