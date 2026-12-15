#!/usr/bin/env python3
"""One-shot text-to-image with model selection; run from the workspace root.

Reuses the comparison harness: bench-visual for the gateway client and the
FLUX.2 Klein 4B / Z-Image graphs, and the compare_* modules for the rest of
the model menu. Wake, submit and polling all go through the 8080 gateway,
which holds the comfyui_auto lease for the duration.
"""
import argparse
import json
import random
import runpy
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = runpy.run_path(str(HERE / 'bench-visual.py'))
import compare_flux
import compare_qwen
import compare_sdxl

BASE = 'http://127.0.0.1:8080/comfyui'

LOCAL = {
    'flux2-klein-4b': 'FLUX.2 Klein 4B (distilled)',
    'z-image-turbo': 'Z-Image Turbo',
    'z-image-base': 'Z-Image Base',
}
EXTERNAL = {key: module for module in (compare_flux, compare_qwen, compare_sdxl) for key in module.MODELS}
NAMES = LOCAL | {key: module.MODELS[key] for key, module in EXTERNAL.items()}


def graph(key, prompt, seed, prefix, reference=None):
    if key in EXTERNAL:
        return EXTERNAL[key].graph(key, prompt, seed, prefix, reference)
    nodes = BENCH['workflow'](key == 'flux2-klein-4b', seed, prefix)
    inputs = {n['class_type']: n['inputs'] for n in nodes.values()}
    inputs['CLIPTextEncode']['text'] = prompt
    if key == 'z-image-base':
        inputs['UNETLoader']['unet_name'] = 'z_image_bf16.safetensors'
        inputs['KSampler'].update(steps=25, cfg=4.0, sampler_name='res_multistep')
        negative = next(n for n in nodes.values() if n['class_type'] == 'ConditioningZeroOut')
        negative.update(class_type='CLIPTextEncode',
                        inputs={'clip': inputs['CLIPTextEncode']['clip'], 'text': ''})
    return nodes


def generate(base, key, prompt, seed, prefix, reference, timeout):
    BENCH['api'](base, '/system_stats', timeout=240)  # wake the managed backend
    nodes = graph(key, prompt, seed, prefix, reference)
    start = time.monotonic()
    prompt_id = BENCH['api'](base, '/prompt', {'prompt': nodes}, timeout=120)['prompt_id']
    deadline = time.monotonic() + timeout
    images = []
    while True:
        result = BENCH['api'](base, f'/history/{prompt_id}', timeout=30).get(prompt_id)
        if result is not None:
            status = result['status']
            if status['status_str'] != 'success' or not status['completed']:
                raise RuntimeError(f"prompt {prompt_id} failed: {status['messages']}")
            images = [image for output in result['outputs'].values() for image in output.get('images', ())]
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"prompt {prompt_id} timed out after {timeout:g}s; it may still be running")
        time.sleep(1)
    if len(images) != 1:
        raise RuntimeError(f"prompt {prompt_id} returned {len(images)} images; expected one")
    return time.monotonic() - start, images[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=sorted(NAMES),
                        help='model slug; the menu is the union of the comparison harnesses')
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--seed', type=int, help='reproducible seed (default: random)')
    parser.add_argument('--reference', help='image filename inside inputs/images, for qwen-edit')
    parser.add_argument('--out', help='also copy the PNG here (default: outputs/images/generate)')
    parser.add_argument('--timeout', type=float, default=900, help='seconds to wait per image')
    args = parser.parse_args()
    if not 0 < args.timeout < float('inf'):
        parser.error('--timeout must be positive and finite')
    seed = args.seed if args.seed is not None else random.randrange(1, 2 ** 31)
    out = Path(args.out) if args.out else Path('outputs/images/generate')
    elapsed, image = generate(BASE, args.model, args.prompt, seed,
                              f"generate/{args.model}-{seed}", args.reference, args.timeout)
    src = Path('outputs/images', image.get('subfolder', ''), image['filename'])
    dest = out / src.name
    out.mkdir(parents=True, exist_ok=True)
    if src != dest:
        shutil.copyfile(src, dest)
    print(json.dumps({'model': NAMES[args.model], 'seed': seed, 'seconds': round(elapsed, 2),
                      'path': str(dest),
                      'comfyui_output': str(Path(image.get('subfolder', ''), image['filename']))},
                     indent=2))


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Generation failed: {exc}") from exc