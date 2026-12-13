#!/usr/bin/env python3
"""Benchmark local ComfyUI; run with an idle queue, GPU, and host."""

import argparse
import json
from pathlib import Path
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


PROMPT = (
    "A still life photograph of three pears and a blue ceramic pitcher on an oak table, "
    "with an ivory linen cloth, a dark neutral background, and soft side light from a window."
)
SIZE = 1024
SEEDS = (42001, 42002)


def api(base, path, payload=None, *, decode=True, timeout=15):
    request = Request(base + path)
    if payload is not None:
        request.data = json.dumps(payload).encode()
        request.add_header("Content-Type", "application/json")
    try:
        with urlopen(request, timeout=timeout) as response:
            if decode:
                return json.load(response)
    except HTTPError as exc:
        with exc:
            detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"{request.get_method()} {path}: HTTP {exc.code}: {detail}") from exc


def workflow(klein, seed, prefix):
    graph = {}

    def add(kind, **inputs):
        node_id = str(len(graph) + 1)
        graph[node_id] = {"class_type": kind, "inputs": inputs}
        return [node_id, 0]

    model = add(
        "UNETLoader",
        unet_name="flux-2-klein-4b.safetensors" if klein else "z_image_turbo_bf16.safetensors",
        weight_dtype="default",
    )
    clip = add("CLIPLoader", clip_name="qwen_3_4b.safetensors", type="flux2" if klein else "lumina2")
    positive = add("CLIPTextEncode", clip=clip, text=PROMPT)
    vae = add("VAELoader", vae_name="flux2-vae.safetensors" if klein else "ae.safetensors")
    dimensions = {"width": SIZE, "height": SIZE}
    if klein:
        latent = add("EmptyFlux2LatentImage", **dimensions, batch_size=1)
        sigmas = add("Flux2Scheduler", **dimensions, steps=4)
        noise = add("RandomNoise", noise_seed=seed)
        guider = add("BasicGuider", model=model, conditioning=positive)
        sampler = add("KSamplerSelect", sampler_name="euler")
        samples = add("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler,
                      sigmas=sigmas, latent_image=latent)
    else:
        latent = add("EmptySD3LatentImage", **dimensions, batch_size=1)
        model = add("ModelSamplingAuraFlow", model=model, shift=3.0)
        negative = add("ConditioningZeroOut", conditioning=positive)
        samples = add("KSampler", model=model, positive=positive, negative=negative,
                      latent_image=latent, seed=seed, steps=9, cfg=1.0,
                      sampler_name="euler", scheduler="simple", denoise=1.0)
    images = add("VAEDecode", samples=samples, vae=vae)
    add("SaveImage", images=images, filename_prefix=prefix)
    return graph


def memory(gpu):
    vram = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    )
    with Path("/proc/meminfo").open() as meminfo:
        mem = {key: int(value.split()[0]) for line in meminfo
               for key, value in [line.split(":", 1)] if key in {"MemTotal", "MemAvailable"}}
    return int(vram), (mem["MemTotal"] - mem["MemAvailable"]) / 1024


def idle(base):
    queue = api(base, "/queue")
    if queue["queue_running"] or queue["queue_pending"]:
        raise RuntimeError("ComfyUI is busy; use an idle queue for the benchmark")


def benchmark(base, gpu, graph, timeout):
    idle(base)
    baseline = memory(gpu)
    vram_peak, ram_peak = baseline
    start = time.monotonic()
    prompt_id = api(base, "/prompt", {"prompt": graph})["prompt_id"]
    while True:
        vram, ram = memory(gpu)
        vram_peak, ram_peak = max(vram_peak, vram), max(ram_peak, ram)
        result = api(base, f"/history/{prompt_id}").get(prompt_id)
        elapsed = time.monotonic() - start
        if result is not None:
            status = result["status"]
            if status["status_str"] != "success" or not status["completed"]:
                raise RuntimeError(f"Prompt {prompt_id} failed: {status['messages']}")
            images = [image for output in result["outputs"].values() for image in output.get("images", ())]
            if len(images) != 1:
                raise RuntimeError(f"Prompt {prompt_id} returned {len(images)} images; expected one")
            return elapsed, baseline, (vram_peak, ram_peak), images[0]
        if elapsed >= timeout:
            raise RuntimeError(f"Prompt {prompt_id} timed out after {timeout:g}s; it may still be running")
        time.sleep(min(0.2, timeout - elapsed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/comfyui",
                        help="ComfyUI API base URL (direct server: http://localhost:8188)")
    parser.add_argument("--gpu", default="0", help="local nvidia-smi GPU index or UUID (default: 0)")
    parser.add_argument("--timeout", type=float, default=600, help="timeout in seconds per image")
    args = parser.parse_args()
    if not 0 < args.timeout < float("inf"):
        parser.error("--timeout must be positive and finite")
    base = args.url.rstrip("/")
    api(base, "/system_stats", timeout=120)  # Start the managed service outside the timing window.
    print("Latency: submission to observed completion. Memory: sampled GPU-wide VRAM and host-wide RAM.")
    print("Cold runs clear ComfyUI's model and execution caches, not the OS disk cache.", flush=True)
    for klein, name, slug in (
        (False, "Z-Image Turbo BF16", "z-image-turbo"),
        (True, "FLUX.2 Klein 4B distilled", "flux2-klein-4b"),
    ):
        idle(base)
        api(base, "/free", {"unload_models": True, "free_memory": True}, decode=False)
        # /free queues worker-side cleanup and returns before that cleanup finishes.
        time.sleep(2)
        for phase, seed in zip(("cold", "warm"), SEEDS):
            graph = workflow(klein, seed, f"benchmark/{slug}-{phase}")
            print(f"{name} | {phase} | 1024x1024 | seed {seed}", flush=True)
            elapsed, baseline, peaks, image = benchmark(base, args.gpu, graph, args.timeout)
            location = Path(image["subfolder"], image["filename"])
            print(f"  {elapsed:.3f}s | VRAM {baseline[0]:.0f} -> {peaks[0]:.0f} MiB peak"
                  f" | RAM {baseline[1]:.0f} -> {peaks[1]:.0f} MiB peak | {location}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Benchmark failed: {exc}") from exc
