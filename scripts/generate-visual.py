#!/usr/bin/env python3
"""One-shot text-to-image with model selection; run from the workspace root.

Uses the same model menu, graph builders, and gateway client as the API.
Wake, submit and polling all go through the leased ComfyUI gateway.
"""
import argparse
import json
import random
import shutil
from pathlib import Path

from visual import BASE, NAMES, graph, run_graph


def generate(base, key, prompt, seed, prefix, reference, timeout):
    elapsed, images = run_graph(base, graph(key, prompt, seed, prefix, reference), timeout)
    if len(images) != 1:
        raise RuntimeError(f"ComfyUI returned {len(images)} images; expected one")
    return elapsed, images[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=sorted(NAMES),
                        help='model slug; the menu is the union of the comparison harnesses')
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--seed', type=int, help='reproducible seed (default: random)')
    parser.add_argument('--reference', help='image filename inside inputs/images, for qwen-edit or flux2-klein-4b')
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
