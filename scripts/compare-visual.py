#!/usr/bin/env python3
"""Run the visual comparison from the workspace root; resume from results.json."""
import argparse
import json
from pathlib import Path
import runpy
import shutil

import compare_flux
import compare_qwen
import compare_sdxl

HERE = Path(__file__).resolve().parent
BENCH = runpy.run_path(str(HERE / 'bench-visual.py'))
BASE = 'http://127.0.0.1:8080/comfyui'
PERSON = ('Mara, a 42-year-old woman with olive skin, freckles, hazel eyes, a short curly copper bob, '
          'round teal glasses, and a mustard yellow jacket')
CASES = {
    'Portrait': f'Natural color portrait photograph of {PERSON}. Head and shoulders, soft skylight, visible pores, neutral grey background.',
    'Hands': 'Full length studio photograph of an adult male ballet dancer, head to toe, both open palms facing the camera at shoulder height, fingers spread, blue jumpsuit, plain warm backdrop.',
    'Interaction': 'Candid street photograph of two adult florists. The woman on the left in a green coat passes a bouquet of yellow tulips to the older man on the right in a blue apron. Both look at each other.',
    'Architecture': 'Wide architectural photograph of a fantasy library built into a basalt cliff above the sea, three copper domes, arch bridge on the left, waterfalls below, dawn mist.',
    'Cinematic light': 'Cinematic film still of an empty train station at midnight, a single yellow bicycle under a warm sodium lamp, cool blue light through rain, deep shadows, reflected light in puddles.',
    'Spatial layout': 'Front view on a plain white table: a red wooden cube on the left, a blue sphere on the right, one small green cone centered on top of the red cube. Exactly three objects.',
    'Typography': 'Straight-on graphic poster. Top line reads "NORTH PIER". Below is a simple orange lighthouse. Bottom line reads "OPEN 9-5". Navy background, bold ivory type, no other writing.',
    'Illustration': 'Handprinted woodcut illustration of a fox asleep inside a tiny sailboat among reeds, visible ink grain, flat shapes, limited palette of indigo, rust and cream, no text.',
    'Continuity': f'Environmental photograph of {PERSON} reading a book in a sunny greenhouse, waist up, looking toward camera.',
}
EDITS = {
    'Object edit': 'Change only the blue pitcher to glossy red. Keep all fruit, linen, shadows, framing and lighting unchanged.',
    'Identity edit': 'Place this same person reading a book in a sunny greenhouse, waist up, looking toward camera. Preserve face, hair, glasses and clothing.',
}
LOCAL = {'klein4': 'FLUX.2 Klein 4B', 'turbo': 'Z-Image Turbo', 'z-base': 'Z-Image Base'}
EXTERNAL = {key: module for module in (compare_flux, compare_qwen, compare_sdxl) for key in module.MODELS}
NAMES = LOCAL | {key: mod.MODELS[key] for key, mod in EXTERNAL.items()}


def graph(key, prompt, seed, prefix, reference):
    if key in EXTERNAL:
        return EXTERNAL[key].graph(key, prompt, seed, prefix, reference)
    nodes = BENCH['workflow'](key == 'klein4', seed, prefix)
    inputs = {n['class_type']: n['inputs'] for n in nodes.values()}
    inputs['CLIPTextEncode']['text'] = prompt
    if key == 'z-base':
        inputs['UNETLoader']['unet_name'] = 'z_image_bf16.safetensors'
        inputs['KSampler'].update(steps=25, cfg=4.0, sampler_name='res_multistep')
        negative = next(n for n in nodes.values() if n['class_type'] == 'ConditioningZeroOut')
        negative.update(class_type='CLIPTextEncode', inputs={'clip': inputs['CLIPTextEncode']['clip'], 'text': ''})
    if reference:
        def add(kind, **values):
            idx = str(len(nodes) + 1)
            nodes[idx] = {'class_type': kind, 'inputs': values}
            return [idx, 0]
        latent = add('VAEEncode', pixels=add('LoadImage', image=reference), vae=inputs['VAEDecode']['vae'])
        guide = inputs['BasicGuider']
        guide['conditioning'] = add('ReferenceLatent', conditioning=guide['conditioning'], latent=latent)
    return nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='visual-study')
    args = parser.parse_args()
    if not args.run.isidentifier() and not args.run.replace('-', '_').isidentifier():
        parser.error('Use a folder name with letters, digits, hyphens or underscores')
    root = Path('outputs/images') / args.run
    log = root / 'results.json'
    results = json.loads(log.read_text()) if log.exists() else []
    still_life = Path('inputs/images/still-life.png')
    completed = {(row['model'], row['case']) for row in results}
    if not still_life.is_file() and any((NAMES[key], 'Object edit') not in completed
                                        for key in ('klein4', 'qwen-edit')):
        parser.error(f'Object edit requires a reference image at {still_life}')
    root.mkdir(parents=True, exist_ok=True)
    template = (HERE / 'visual-gallery.html').read_text()
    for key, model in NAMES.items():
        tasks = {} if key == 'qwen-edit' else CASES.copy()
        if key in ('klein4', 'qwen-edit'):
            tasks.update(EDITS)
        for i, (case, text) in enumerate(tasks.items()):
            if (model, case) in completed:
                continue
            seed = 75281 + list(CASES | EDITS).index(case)
            reference = None
            if case in EDITS:
                source = still_life if case == 'Object edit' else root / next(
                    r['image'] for r in results if r['model'] == LOCAL['klein4'] and r['case'] == 'Portrait')
                reference = args.run + '-' + case.split()[0] + '.png'
                for target in [Path('inputs/images') / reference, root / reference]:
                    if not target.exists():
                        shutil.copyfile(source, target)
            BENCH['api'](BASE, '/system_stats', timeout=200)
            nodes = graph(key, text, seed, f'{args.run}/{key}/{i:02}', reference)
            seconds, _, (vram, ram), image = BENCH['benchmark'](BASE, '0', nodes, 900)
            path = Path('outputs/images', image['subfolder'], image['filename']).relative_to(root)
            results.append(dict(model=model, case=case, prompt=text, seed=seed, seconds=round(seconds, 3),
                                vram=vram, ram=round(ram), image=str(path), reference=reference))
            temp = log.with_suffix('.tmp')
            temp.write_text(json.dumps(results, indent=2) + '\n')
            temp.replace(log)
            print(model, case, round(seconds, 2), 's', flush=True)
    data = json.dumps(results).replace('</', '<\\/')
    (root / 'index.html').write_text(template.replace('__RESULTS__', data))


if __name__ == '__main__':
    main()
