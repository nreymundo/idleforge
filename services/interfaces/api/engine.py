"""Purpose-based workflows. Resolve against the manifest before contacting ComfyUI."""
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from pathlib import Path
import secrets
import time
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field, ValidationError

import assets
import images
import store
import workflow_store
from common import principal, require
from control_maps import REQUIRED, UNION_TYPES, add_map

router = APIRouter(prefix='/idleforge/v1/workflows')
QUALITY = ('low', 'medium', 'high', 'auto')
SDXL = ('juggernaut-xl', 'illustrious-xl')
ControlMode = Literal['canny', 'depth', 'openpose', 'lineart', 'softedge', 'scribble']
ArtifactImage = Annotated[str, Field(pattern=r'^artifact:[a-f0-9]{32}$')]


def template(slug, model, steps, operation='generate', lora=None, **extra):
    graph = images._sample_graph(model)
    defaults = dict(model=model, steps=steps[1], loras=[], controlnet=[])
    for node in graph.values():
        inputs = node['inputs']
        if node['class_type'] in ('KSampler', 'KSamplerSelect'):
            defaults['sampler'] = inputs['sampler_name']
        if node['class_type'] == 'KSampler':
            defaults.update(cfg=inputs['cfg'], scheduler=inputs['scheduler'])
            if model != 'z-image-turbo':
                defaults['negative_prompt'] = ''
    if lora:
        defaults['loras'] = [{'id': lora, 'strength': 0.7 if lora == 'add-detail-xl' else 1.0}]
    defaults.update(extra)
    profiles = {key: {'steps': count} for key, count in zip(QUALITY, (*steps, steps[1]))}
    return dict(id=slug, description=slug.replace('-', ' ').capitalize(), version=1,
                operation=operation, published=True, defaults=defaults, profiles=profiles,
                models=list(SDXL) if model in SDXL else [model])


BUNDLED = {item['id']: item for item in (
    template('general-generation', 'flux2-klein-9b', (3, 4, 6)),
    template('fast-generation', 'flux2-klein-4b', (3, 4, 6)),
    template('fast-photography', 'z-image-turbo', (6, 9, 12)),
    template('natural-photography', 'z-image-base', (16, 25, 35)),
    template('high-detail-generation', 'flux2-dev', (12, 20, 30)),
    template('accelerated-detail', 'flux2-dev', (8, 8, 8), lora='flux2-turbo'),
    template('photorealistic-photography', 'juggernaut-xl', (18, 30, 40)),
    template('photorealistic-portrait', 'juggernaut-xl', (18, 30, 40), lora='add-detail-xl'),
    template('anime-illustration', 'illustrious-xl', (18, 30, 40)),
    template('text-and-typography', 'qwen-image', (20, 50, 60)),
    template('fast-typography', 'qwen-image', (4, 4, 4), lora='qwen-lightning', cfg=1.0),
    template('image-editing', 'qwen-edit', (20, 40, 50), 'edit'),
    template('reference-generation', 'flux2-klein-4b', (3, 4, 6), 'edit'),
)}


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


class Adapter(Strict):
    id: str
    strength: float = Field(default=1, ge=-2, le=2)


class Control(Strict):
    id: str | None = Field(default=None, min_length=1, max_length=128,
                           description='Omit to select compatible installed ControlNet weights automatically.')
    type: ControlMode
    image: ArtifactImage
    preprocessor: bool = True
    strength: float = Field(default=1, gt=0, le=2)
    start: float = Field(default=0, ge=0, lt=1)
    end: float = Field(default=1, gt=0, le=1)


class Settings(Strict):
    model: str
    steps: images.Steps
    cfg: float | None = Field(default=None, ge=0, le=20)
    negative_prompt: str | None = Field(default=None, max_length=16000)
    sampler: Literal['euler', 'euler_ancestral', 'dpmpp_2m', 'res_multistep']
    scheduler: Literal['simple', 'normal', 'karras'] | None = None
    loras: list[Adapter] = Field(max_length=8)
    controlnet: list[Control] = Field(max_length=3)
    vae: str | None = None
    upscaler: str | None = None
    seed: images.Seed | None = None


class Run(Strict):
    prompt: images.Prompt
    size: str = 'auto'
    quality: Literal['low', 'medium', 'high', 'auto'] = 'auto'
    n: int = Field(default=1, ge=1, le=4)
    overrides: dict = Field(default_factory=dict)
    image: ArtifactImage | None = None
    response_format: images.ResponseFormat = 'url'
    wait: images.Wait = 'fail'


class ControlPreview(Strict):
    image: ArtifactImage
    type: ControlMode
    size: str = 'auto'
    wait: images.Wait = 'fail'


def check(condition, message):
    if not condition:
        raise HTTPException(422, message)


def get(slug, owner=None):
    definition = BUNDLED.get(slug) or workflow_store.entries(owner).get(slug)
    if not definition:
        raise HTTPException(404, 'Workflow not found')
    return definition


def collection(current, changes, key_field):
    check(isinstance(changes, dict) and changes and not changes.keys() - {'add', 'remove', 'update', 'replace'},
          'Expected add, remove, update or replace')
    check(all(isinstance(v, list) for v in changes.values()), 'Collection operations require arrays')
    if 'replace' in changes:
        check(len(changes) == 1, 'replace cannot be combined with incremental changes')
        return changes['replace']
    result = {item[key_field]: item for item in current}
    touched = set()
    for op, items in changes.items():
        for item in items:
            key = item if op == 'remove' else item.get(key_field) if isinstance(item, dict) else None
            check(isinstance(key, str) and key not in touched and (key in result) == (op != 'add'),
                  'Duplicate or conflicting adapter change')
            touched.add(key)
            if op == 'remove':
                del result[key]
            else:
                result[key] = {**result.get(key, {}), **item}
    return list(result.values())


def settings(spec, overrides, quality):
    values = {**spec['defaults'], **spec['profiles'][quality]}
    for key, value in overrides.items():
        check(key in values or key in ('seed', 'vae', 'upscaler'), f'Unsupported override: {key}')
        check(value is not None, f'Null override: {key}')
        values[key] = collection(values[key], value, 'type' if key == 'controlnet' else 'id') if key in ('loras', 'controlnet') else value
    try:
        validated = Settings.model_validate(values)
    except ValidationError as exc:
        raise HTTPException(422, 'Invalid workflow setting: ' + '.'.join(map(str, exc.errors()[0]['loc']))) from exc
    check(validated.model in spec['models'], 'Incompatible base model')
    check(len({item.id for item in validated.loras}) == len(validated.loras), 'Duplicate adapter')
    check(len({item.type for item in validated.controlnet}) == len(validated.controlnet), 'Duplicate ControlNet type')
    check(not validated.controlnet or validated.model in SDXL, 'ControlNet requires SDXL')
    check(all(item.start < item.end for item in validated.controlnet), 'Invalid conditioning interval')
    return validated.model_dump(exclude_none=True)


def _preprocessor_dependencies(modes, inventory):
    paths = {f'visual/{path}' for mode in modes for path in REQUIRED.get(mode, ())}
    if not paths:
        return {}
    required = {key: entry for key, entry in inventory.items() if entry['path'] in paths}
    check(paths == {entry['path'] for entry in required.values()}, 'Unregistered ControlNet preprocessor dependency')
    return required


def _control_id(item, model, inventory):
    candidates = [key for key, entry in inventory.items()
                  if entry['type'] == 'controlnet' and model in entry['compatible_models']
                  and item['type'] in entry.get('controlnet_modes', ())]
    if 'id' in item:
        check(item['id'] in candidates, f"Unknown or incompatible controlnet: {item['id']}")
        return item['id']
    check(candidates, f"No compatible ControlNet for {model} and {item['type']}")
    # Keep a known missing ID in /resolve so clients can request installation.
    return min(candidates, key=lambda key: (not inventory[key]['installed'], key))


def dependencies(values, inventory):
    model = values['model']
    paths = set(images._assets(images._sample_graph(model)))
    if 'vae' in values:
        paths = {path for path in paths if not path.startswith('visual/vae/')}
    required = {key: entry for key, entry in inventory.items() if entry['path'] in paths}
    check(paths == {entry['path'] for entry in required.values()}, 'Unregistered model dependency')
    for field, directory in [('loras', 'loras'), ('vae', 'vae'), ('upscaler', 'upscale_models')]:
        ids = [row['id'] for row in values[field]] if field == 'loras' else [values[field]] if field in values else []
        for key in ids:
            entry = inventory.get(key)
            check(entry and Path(entry['path']).parent.as_posix() == 'visual/' + directory
                  and model in entry['compatible_models'], f'Unknown or incompatible {field}: {key}')
            required[key] = entry
    if controls := values['controlnet']:
        for item in controls:
            key = item['id']
            required[key] = inventory[key]
        required.update(_preprocessor_dependencies((item['type'] for item in controls if item['preprocessor']), inventory))
    return required


def derive(parent, overrides):
    result = deepcopy(parent)
    check('controlnet' not in overrides, 'Private conditioning images cannot be saved in templates')
    result['defaults'] = settings(parent, overrides, 'auto')
    for tier in QUALITY:
        resolved = settings(parent, overrides, tier)
        dependencies(resolved, assets.catalog())
        result['profiles'][tier] = {k: resolved[k] for k in parent['profiles'][tier]}
    return result


def ready(descriptor, inventory=None):
    inventory = assets.catalog() if inventory is None else inventory
    try:
        return all(item['installed'] for item in dependencies(descriptor['defaults'], inventory).values())
    except HTTPException:
        return False


def published():
    inventory = assets.catalog()
    return [slug for slug, spec in {**BUNDLED, **workflow_store.entries()}.items()
            if spec['published'] and ready(spec, inventory)]


def _dimensions(size):
    try:
        return images._dimensions(size)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _missing_assets(required):
    return [key for key, entry in required.items() if not entry['installed']]


def _require_assets(missing):
    if missing:
        raise HTTPException(409, 'Missing assets: ' + ', '.join(missing))


def resolve(spec, body, inventory):
    _dimensions(body.size)
    values = settings(spec, body.overrides, body.quality)
    for item in values['controlnet']:
        item['id'] = _control_id(item, values['model'], inventory)
    values.setdefault('seed', secrets.randbits(64))
    required = dependencies(values, inventory)
    missing = _missing_assets(required)
    warnings = []
    if values['steps'] < 10 and values['model'] in ('flux2-dev', 'qwen-image') and not values['loras']:
        warnings.append('Few steps without an acceleration LoRA')
    return dict(workflow=spec['id'], version=spec['version'], quality=body.quality, size=body.size,
                resolved=values, valid=not missing, missing_assets=missing, warnings=warnings,
                assets={key: entry.get('sha256') for key, entry in required.items()})


def _add_node(nodes, kind, **inputs):
    key = str(len(nodes) + 1)
    nodes[key] = {'class_type': kind, 'inputs': inputs}
    return [key, 0]


def _control_pixels(add, image, mode, width, height, preprocessor=True):
    pixels = add('ImageScale', image=add('LoadImage', image=image), upscale_method='lanczos',
                 width=width, height=height, crop='center')
    if preprocessor:
        pixels = add_map(add, pixels, mode, min(width, height))
        if mode != 'canny':
            pixels = add('ImageScale', image=pixels, upscale_method='lanczos',
                         width=width, height=height, crop='disabled')
    return pixels


def graph(plan, prompt, prefix, inventory, reference=None, controls=()):
    cfg = plan['resolved']
    width, height = images._dimensions(plan['size'])
    nodes = images.visual.graph(cfg['model'], prompt, cfg['seed'], prefix, reference,
                                width=width, height=height, steps=cfg['steps'])

    add = partial(_add_node, nodes)

    def filename(key):
        return Path(inventory[key]['path']).name

    def inputs(kind):
        return next(node['inputs'] for node in nodes.values() if node['class_type'] == kind)

    def replace(port, link):
        for node in nodes.values():
            if port in node['inputs']:
                node['inputs'][port] = link

    if 'vae' in cfg:
        replace('vae', add('VAELoader', vae_name=filename(cfg['vae'])))
    if 'cfg' in cfg:
        sampler = inputs('KSampler')
        sampler.update(cfg=cfg['cfg'], sampler_name=cfg['sampler'], scheduler=cfg['scheduler'])
        if 'negative_prompt' in cfg:
            negative = nodes[sampler['negative'][0]]['inputs']
            negative['prompt' if 'prompt' in negative else 'text'] = cfg['negative_prompt']
    else:
        inputs('KSamplerSelect')['sampler_name'] = cfg['sampler']
    if cfg['loras']:
        # Insert adapters immediately after the loader, before any sampling patches.
        targets = [node['inputs'] for node in nodes.values() if 'model' in node['inputs']
                   and nodes[node['inputs']['model'][0]]['class_type'] in ('UNETLoader', 'CheckpointLoaderSimple')]
        model = targets[0]['model']
        texts = [node['inputs'] for node in nodes.values() if 'clip' in node['inputs']]
        clip = texts[0]['clip']
        for item in cfg['loras']:
            args = dict(model=model, lora_name=filename(item['id']), strength_model=item['strength'])
            if cfg['model'] in SDXL:
                model = add('LoraLoader', **args, clip=clip, strength_clip=item['strength'])
                clip = [model[0], 1]
            else:
                model = add('LoraLoaderModelOnly', **args)
        for target in targets:
            target['model'] = model
        for text in texts:
            text['clip'] = clip
    if cfg['controlnet']:
        loaders = {}
        for item, image in zip(cfg['controlnet'], controls, strict=True):
            key, mode = item['id'], item['type']
            if key not in loaders:
                loaders[key] = add('ControlNetLoader', control_net_name=filename(key))
            control = add('SetUnionControlNetType', control_net=loaders[key], type=UNION_TYPES[mode])
            pixels = _control_pixels(add, image, mode, width, height, item['preprocessor'])
            applied = add('ControlNetApplyAdvanced', positive=sampler['positive'], negative=sampler['negative'],
                          control_net=control, image=pixels, strength=item['strength'],
                          start_percent=item['start'], end_percent=item['end'])
            sampler.update(positive=applied, negative=[applied[0], 1])
    if 'upscaler' in cfg:
        save = inputs('SaveImage')
        up = add('UpscaleModelLoader', model_name=filename(cfg['upscaler']))
        pixels = add('ImageUpscaleWithModel', upscale_model=up, image=save['images'])
        save['images'] = add('ImageScale', image=pixels, upscale_method='lanczos', width=width, height=height, crop='disabled')
    return nodes


def artifact_path(owner, key):
    row = store._owned_artifact(owner, key.split(':')[1])
    check(row['mime_type'] in ('image/png', 'image/jpeg', 'image/webp'), 'Expected image artifact')
    return store.artifact_file(row)


def prepare(owner, spec, body, inventory, upload=None):
    check((spec['operation'] == 'edit') == bool(upload or body.image), 'Wrong workflow for image input')
    plan = resolve(spec, body, inventory)
    keys = ([body.image] if body.image else []) + [item['image'] for item in plan['resolved']['controlnet']]
    return plan, [artifact_path(owner, key) for key in keys]


@contextmanager
def _staged_inputs(paths, upload=None):
    names = []
    staged = {}
    try:
        if upload:
            names.append(images._upload_reference(upload))
        for path in paths:
            if path not in staged:
                with path.open('rb') as file:
                    staged[path] = images._upload_reference(UploadFile(file))
            names.append(staged[path])
        yield names
    except HTTPException as exc:
        if exc.status_code in (502, 503, 504):
            names.clear()  # LoadImage may still be queued upstream.
        raise
    finally:
        for name in dict.fromkeys(names):
            images._remove_reference(name)


def run(owner, slug, body, upload=None, public=False, snapshot=None):
    spec = snapshot or get(slug, owner)
    if public and not spec['published']:
        raise HTTPException(404, 'Unknown model')
    try:
        options = Run.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(422, 'Invalid image options') from exc
    inventory = assets.catalog()
    plan, paths = prepare(owner, spec, options, inventory, upload)
    _require_assets(plan['missing_assets'])
    created = int(time.time())
    data = []
    with _staged_inputs(paths, upload) as staged:
        edit = int(spec['operation'] == 'edit')
        for i in range(options.n):
            seed = (plan['resolved']['seed'] + i) % 2**64
            current = {**plan, 'resolved': {**plan['resolved'], 'seed': seed}, 'prompt': options.prompt, 'image': options.image}
            directory = images._directory(slug, seed)
            nodes = graph(current, options.prompt, directory + '/image', inventory,
                          staged[0] if edit else None, staged[edit:])
            data.extend(images._execute(owner, nodes, directory, options.wait, options.response_format, current))
    return {'created': created, 'data': data, 'plan': plan}


def describe(spec, inventory):
    fields = Settings.model_json_schema()['properties']
    allowed = set(spec['defaults']) | {'seed', 'vae', 'upscaler'}
    if spec['defaults']['model'] not in SDXL:
        allowed.discard('controlnet')
    return {**spec, 'installed': ready(spec, inventory), 'overrides': sorted(allowed & fields.keys()),
            **({'controlnet_modes': list(UNION_TYPES)} if 'controlnet' in allowed else {})}


@router.get('')
def workflows(request: Request):
    inventory = assets.catalog()
    definitions = {**BUNDLED, **workflow_store.entries(principal(request))}
    result = [describe(spec, inventory) for spec in definitions.values()]
    result.extend(item for item in images.list_workflows()['workflows'] if item['id'] not in definitions)
    return {'workflows': result}


@router.get('/{slug}')
@router.get('/{slug}/schema')
def schema(slug: str, request: Request):
    try:
        spec = get(slug, principal(request))
    except HTTPException as exc:
        if exc.status_code != 404:
            raise
        return images.workflow_schema(slug)
    return {**describe(spec, assets.catalog()), 'settings_schema': Settings.model_json_schema(),
            'collection_operations': ['add', 'remove', 'update', 'replace']}


@router.get('/{slug}/assets')
def compatible(slug: str, request: Request):
    spec = get(slug, principal(request))
    return {'assets': [entry for entry in assets.catalog().values()
                       if spec['defaults']['model'] in entry['compatible_models']]}


def authorize_inputs(request, body):
    if body.image or 'controlnet' in body.overrides:
        require(request, 'artifacts')


@router.post('/controlnet/preview')
def preview_controlnet(request: Request, body: ControlPreview):
    owner = require(request, 'artifacts')
    width, height = _dimensions(body.size)
    path = artifact_path(owner, body.image)
    if REQUIRED.get(body.type):
        _require_assets(_missing_assets(_preprocessor_dependencies((body.type,), assets.catalog())))
    created = int(time.time())
    directory = images._directory('controlnet-' + body.type, 0)
    nodes = {}
    add = partial(_add_node, nodes)
    with _staged_inputs((path,)) as staged:
        pixels = _control_pixels(add, staged[0], body.type, width, height)
        add('SaveImage', images=pixels, filename_prefix=directory + '/map')
        data = images._execute(owner, nodes, directory, body.wait, 'url', body.model_dump(exclude={'wait'}))
    return {'created': created, 'data': data}


@router.post('/{slug}/resolve')
def preview(slug: str, request: Request, body: Run):
    authorize_inputs(request, body)
    owner = principal(request)
    return prepare(owner, get(slug, owner), body, assets.catalog())[0]


@router.post('/{slug}/run')
def execute(slug: str, request: Request, body: Run | images.WorkflowOptions | None = None):
    owner = principal(request)
    if slug not in BUNDLED and slug not in workflow_store.entries(owner):
        if isinstance(body, Run):
            try:
                body = images.WorkflowOptions.model_validate(body.model_dump(exclude_unset=True))
            except ValidationError as exc:
                raise HTTPException(422, 'Invalid legacy workflow parameters') from exc
        return images.run_workflow(slug, request, body)
    if isinstance(body, images.WorkflowOptions) and body.prompt and not body.params and body.seed is None:
        body = Run(prompt=body.prompt, size=body.size or 'auto', wait=body.wait, response_format=body.response_format)
    if not isinstance(body, Run):
        raise HTTPException(422, 'A prompt and valid workflow options are required')
    authorize_inputs(request, body)
    return run(owner, slug, body.model_dump())
