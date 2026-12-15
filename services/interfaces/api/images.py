"""Image inference through the leased ComfyUI gateway."""
import base64
import logging
import math
import re
import secrets
import sys
import time
from graphlib import TopologicalSorter
from typing import Annotated, Literal
from uuid import uuid4

import httpx
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from common import ROOT, UPSTREAM, principal
from store import artifact, register

# The CLI and the API use the same graph builders from the workspace scripts.
sys.path.insert(0, str(ROOT / 'scripts'))
import visual

router = APIRouter()
log = logging.getLogger(__name__)
BASE = UPSTREAM.rstrip('/') + '/comfyui'
SLUG = re.compile(r'[a-z0-9][a-z0-9_-]{0,63}')
ASSET = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]*\.safetensors')
WORKFLOW_LIMIT = 1024 * 1024
UPLOAD_LIMIT = 20 * 1024 * 1024
RUN_TIMEOUT = 900
LOADERS = {'UNETLoader': ('unet_name', 'diffusion_models'),
           'CLIPLoader': ('clip_name', 'text_encoders'),
           'VAELoader': ('vae_name', 'vae'),
           'CheckpointLoaderSimple': ('ckpt_name', 'checkpoints')}
DEFAULT_MODEL = 'flux2-klein-4b'
Prompt = Annotated[str, Field(strict=True, min_length=1, max_length=16000, pattern=r'\S')]
Seed = Annotated[int, Field(strict=True, ge=0, le=2**64 - 1)]
Steps = Annotated[int, Field(strict=True, ge=1, le=100)]
Wait = Literal['fail', 'queue']
ResponseFormat = Literal['url', 'b64_json']


def _assets(nodes):
    files = set()
    for node in nodes.values():
        if node['class_type'] in LOADERS:
            key, directory = LOADERS[node['class_type']]
            filename = node['inputs'].get(key)
            if not isinstance(filename, str) or not ASSET.fullmatch(filename):
                raise ValueError(f'Invalid model filename in {node["class_type"]}')
            files.add(f'visual/{directory}/{filename}')
    return sorted(files)


def _sample_graph(slug):
    reference = 'reference.png' if slug in visual.REQUIRES_REFERENCE else None
    return visual.graph(slug, 'prompt', 0, 'image', reference)


def models() -> dict:
    result = {}
    for slug, description in visual.NAMES.items():
        nodes = _sample_graph(slug)
        files = _assets(nodes)
        steps = next(node['inputs']['steps'] for node in nodes.values()
                     if node['class_type'] in {'KSampler', 'Flux2Scheduler'})
        result[slug] = {'id': slug, 'kind': 'image', 'backend': 'comfyui', 'latency': 'leased',
                        'description': description, 'defaults': {'steps': steps, 'size': '1024x1024'},
                        'requires_reference': slug in visual.REQUIRES_REFERENCE,
                        'supports_reference': slug in visual.SUPPORTS_REFERENCE,
                        'files': files, 'installed': all((ROOT / 'models' / path).is_file() for path in files)}
    return result


def _dimensions(size: str) -> tuple[int, int]:
    if size == 'auto':
        return 1024, 1024
    match = re.fullmatch(r'([1-9][0-9]{2,3})x([1-9][0-9]{2,3})', size)
    if match is None:
        raise ValueError('size must be WIDTHxHEIGHT or auto')
    width, height = map(int, match.groups())
    if any(v < 256 or v > 1536 or v % 32 for v in (width, height)) or width * height > 1536 * 1024:
        raise ValueError('Dimensions must be multiples of 32 from 256 to 1536, up to 1572864 pixels')
    return width, height


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid')


class ModelParams(StrictModel):
    steps: Steps | None = None


class Generation(StrictModel):
    model: str | None = None
    workflow: str | None = None
    prompt: Prompt
    seed: Seed | None = None
    size: str | None = None
    n: int = Field(default=1, strict=True, ge=1, le=4)
    params: dict = Field(default_factory=dict)
    response_format: ResponseFormat = 'b64_json'
    wait: Wait = 'fail'
    user: Annotated[str, Field(max_length=128)] | None = None

    @model_validator(mode='after')
    def valid_selection(self):
        if self.model is not None and self.workflow is not None:
            raise ValueError('Select either model or workflow, not both')
        if self.size is not None:
            _dimensions(self.size)
        if self.workflow is None:
            ModelParams.model_validate(self.params)
        return self


class WorkflowOptions(StrictModel):
    prompt: Prompt | None = None
    seed: Seed | None = None
    size: str | None = None
    params: dict = Field(default_factory=dict)
    response_format: ResponseFormat = 'url'
    wait: Wait = 'fail'


class WorkflowRun(WorkflowOptions):
    workflow: str


class WorkflowTarget(StrictModel):
    kind: Literal['prompt', 'seed', 'width', 'height', 'steps']
    node: Annotated[str, Field(pattern=r'^[0-9]{1,10}$')]
    input: str


class ReviewedWorkflow(StrictModel):
    reviewed: Literal[True]
    description: Annotated[str, Field(max_length=2048)] = ''
    graph: dict[str, dict]
    parameters: dict[str, WorkflowTarget] = Field(default_factory=dict)


_INPUT_KINDS = {
    'prompt': {('CLIPTextEncode', 'text'), ('TextEncodeQwenImageEditPlus', 'prompt')},
    'seed': {('KSampler', 'seed'), ('RandomNoise', 'noise_seed')},
    'steps': {('KSampler', 'steps'), ('Flux2Scheduler', 'steps')},
    **{axis: {(kind, axis) for kind in ('EmptyLatentImage', 'EmptySD3LatentImage',
                                        'EmptyFlux2LatentImage', 'Flux2Scheduler', 'ImageScale')}
       for axis in ('width', 'height')},
}
# Do not run saved custom nodes or nodes that read arbitrary local files.
_ALLOWED_NODES = {node['class_type'] for slug in visual.NAMES for node in _sample_graph(slug).values()}
_ALLOWED_NODES.remove('LoadImage')


def _parameter_value(kind, value):
    if kind == 'prompt':
        return isinstance(value, str) and 0 < len(value) <= 16000 and bool(value.strip())
    if type(value) is not int:
        return False
    if kind == 'seed':
        return 0 <= value < 2**64
    if kind == 'steps':
        return 1 <= value <= 100
    return 256 <= value <= 1536 and value % 32 == 0


def _validate_workflow(spec: ReviewedWorkflow) -> None:
    nodes = spec.graph
    if not 1 <= len(nodes) <= 128:
        raise ValueError('Expected 1 to 128 graph nodes')
    outputs = 0
    edges = TopologicalSorter()
    for node_id, node in nodes.items():
        if (not re.fullmatch(r'[0-9]{1,10}', node_id) or set(node) != {'class_type', 'inputs'}
                or not isinstance(node['class_type'], str) or node['class_type'] not in _ALLOWED_NODES
                or not isinstance(node['inputs'], dict)):
            raise ValueError('Invalid or unsupported workflow node')
        inputs = node['inputs']
        outputs += node['class_type'] == 'SaveImage'
        batch = inputs.get('batch_size', 1)
        if type(batch) is not int or batch != 1:
            raise ValueError('Saved workflows must use single-image batches')
        edges.add(node_id)
        for key, field in inputs.items():
            if isinstance(field, list):
                if (len(field) != 2 or not isinstance(field[0], str) or field[0] not in nodes
                        or type(field[1]) is not int or not 0 <= field[1] <= 2 or field[0] == node_id):
                    raise ValueError('Invalid workflow edge')
                edges.add(node_id, field[0])
            elif (type(field) not in {str, int, float, bool}
                  or type(field) is float and not math.isfinite(field)):
                raise ValueError('Invalid workflow input')
            elif key in {'width', 'height', 'steps', 'seed', 'noise_seed'} and not _parameter_value(
                    'seed' if key == 'noise_seed' else key, field):
                raise ValueError('Saved workflow has an out-of-range numeric input')
    edges.prepare()
    if not 1 <= outputs <= 4:
        raise ValueError('Saved workflows require 1 to 4 SaveImage nodes')
    _assets(nodes)
    exposed = set()
    for name, target in spec.parameters.items():
        node = nodes.get(target.node)
        pair = (target.node, target.input)
        if (not SLUG.fullmatch(name) or pair in exposed or node is None
                or (node['class_type'], target.input) not in _INPUT_KINDS[target.kind]
                or not _parameter_value(target.kind, node['inputs'].get(target.input))):
            raise ValueError('Invalid or duplicate exposed workflow parameter')
        exposed.add(pair)


def _load_workflow(slug: str) -> ReviewedWorkflow:
    if not SLUG.fullmatch(slug):
        raise HTTPException(404, 'Workflow not found')
    root = ROOT / 'workflows' / 'comfyui'
    path = root / f'{slug}.json'
    if path.is_symlink() or not path.is_file():
        raise HTTPException(404, 'Workflow not found')
    try:
        with path.open('rb') as stream:
            data = stream.read(WORKFLOW_LIMIT + 1)
        if len(data) > WORKFLOW_LIMIT:
            raise ValueError('Workflow is too large')
        spec = ReviewedWorkflow.model_validate_json(data)
        _validate_workflow(spec)
        return spec
    except (OSError, ValueError, RecursionError) as exc:
        raise HTTPException(404, 'Workflow is not a valid reviewed workflow') from exc


def _workflow_view(slug, spec):
    return {'id': slug, 'description': spec.description,
            'parameters': {name: {'type': 'string' if target.kind == 'prompt' else 'integer',
                                  'kind': target.kind,
                                  'default': spec.graph[target.node]['inputs'][target.input]}
                           for name, target in spec.parameters.items()}}


@router.get('/idleforge/v1/workflows')
def list_workflows():
    workflows = []
    for path in sorted((ROOT / 'workflows' / 'comfyui').glob('*.json')):
        try:
            spec = _load_workflow(path.stem)
        except HTTPException:
            continue
        workflows.append(_workflow_view(path.stem, spec))
    return {'workflows': workflows}


@router.get('/idleforge/v1/workflows/{slug}')
@router.get('/idleforge/v1/workflows/{slug}/schema')
def workflow_schema(slug: str):
    return _workflow_view(slug, _load_workflow(slug))


def _workflow_overrides(spec, body):
    supplied = dict(body.params)
    unknown = supplied.keys() - spec.parameters.keys()
    if unknown:
        raise HTTPException(422, 'Unknown workflow parameter: ' + ', '.join(sorted(unknown)))
    try:
        values = dict(zip(('width', 'height'), _dimensions(body.size))) if body.size is not None else {}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    values.update((kind, value) for kind, value in (('prompt', body.prompt), ('seed', body.seed)) if value is not None)
    if values.keys() - {target.kind for target in spec.parameters.values()}:
        raise HTTPException(422, 'Workflow does not expose all requested overrides')
    for name, target in spec.parameters.items():
        if name in supplied and target.kind in values:
            raise HTTPException(422, f'Parameter {name} was supplied twice')
        if name in supplied or target.kind in values:
            value = supplied[name] if name in supplied else values[target.kind]
            if not _parameter_value(target.kind, value):
                raise HTTPException(422, f'Invalid value for workflow parameter {name}')
            spec.graph[target.node]['inputs'][target.input] = value
    for node in spec.graph.values():
        inputs = node['inputs']
        width, height = inputs.get('width'), inputs.get('height')
        if type(width) is int and type(height) is int and width * height > 1536 * 1024:
            raise HTTPException(422, 'Workflow dimensions exceed 1572864 pixels')


def _output_path(image, directory):
    filename = image['filename']
    if (image.get('type') != 'output' or image.get('subfolder') != directory
            or not isinstance(filename, str) or not re.fullmatch(r'[A-Za-z0-9_-]+\.png', filename)):
        raise ValueError('Invalid ComfyUI image output')
    root = (ROOT / 'outputs' / 'images').resolve()
    folder = root / directory
    path = folder / filename
    if path.resolve() != path or not path.is_file():
        raise ValueError('ComfyUI image output is missing or unsafe')
    return path


def _execute(owner, nodes, directory, wait, response_format):
    try:
        elapsed, images = visual.run_graph(BASE, nodes, RUN_TIMEOUT, wait=wait)
        if not 1 <= len(images) <= 4:
            raise ValueError('Unexpected number of ComfyUI images')
        paths = [_output_path(image, directory) for image in images]
        if len(set(paths)) != len(paths):
            raise ValueError('ComfyUI returned duplicate outputs')
    except visual.GatewayError as exc:
        status = exc.status if exc.status in {409, 429, 503, 504} else 502
        headers = {'Retry-After': exc.retry_after} if exc.retry_after else None
        detail = ('ComfyUI inference is temporarily unavailable' if status == 503
                  else 'ComfyUI is busy' if status in {409, 429}
                  else 'ComfyUI image generation timed out' if status == 504
                  else 'ComfyUI rejected image generation')
        raise HTTPException(status, detail, headers=headers) from exc
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        log.warning('ComfyUI run %s failed: %s', directory, exc)
        raise HTTPException(502, 'ComfyUI image generation failed') from exc
    data = []
    for path in paths:
        record = artifact(owner, path)
        image = {'artifact_id': record['id'], 'seconds': round(elapsed, 3)}
        if response_format == 'b64_json':
            image['b64_json'] = base64.b64encode(path.read_bytes()).decode('ascii')
        else:
            image['url'] = record['url']
        data.append(image)
    return data


def _directory(slug, seed):
    return f'{slug}-{seed}-{uuid4().hex}'


def _run_workflow(owner: str, body: WorkflowRun, n=None) -> dict:
    spec = _load_workflow(body.workflow)
    if n is not None and sum(node['class_type'] == 'SaveImage' for node in spec.graph.values()) != 1:
        raise HTTPException(422, 'OpenAI image generation requires a workflow with a single SaveImage node')
    _workflow_overrides(spec, body)
    if not all((ROOT / 'models' / path).is_file() for path in _assets(spec.graph)):
        raise HTTPException(409, 'Workflow models are not installed')
    created = int(time.time())
    data = []
    for i in range(n if n is not None else 1):
        batch = body
        if body.seed is not None and i:
            batch = body.model_copy(update={'seed': (body.seed + i) % (2**64)})
            _workflow_overrides(spec, batch)
        directory = _directory(body.workflow, batch.seed if batch.seed is not None else 0)
        save = (node for node in spec.graph.values() if node['class_type'] == 'SaveImage')
        for index, node in enumerate(save):
            node['inputs']['filename_prefix'] = f'{directory}/image_{index}'
        data.extend(_execute(owner, spec.graph, directory, body.wait, body.response_format))
    return {'created': created, 'data': data}


def _model_slug(body, reference=None):
    slug = body.model if body.model is not None else ('qwen-edit' if reference else DEFAULT_MODEL)
    if slug not in visual.NAMES:
        raise HTTPException(404, 'Unknown image model')
    if not reference and slug in visual.REQUIRES_REFERENCE:
        raise HTTPException(422, f'{slug} requires a reference image; use /v1/images/edits')
    if reference and slug not in visual.SUPPORTS_REFERENCE:
        raise HTTPException(422, f'{slug} does not accept a reference image')
    if not all((ROOT / 'models' / path).is_file() for path in _assets(_sample_graph(slug))):
        raise HTTPException(409, f'Image model {slug} is not installed')
    return slug


def _run_image(owner, body, reference=None):
    if body.workflow is not None:
        return _run_workflow(owner, WorkflowRun.model_validate(body.model_dump(
            include=set(WorkflowRun.model_fields))), body.n)
    slug = _model_slug(body, reference)
    width, height = _dimensions(body.size or 'auto')
    steps = ModelParams.model_validate(body.params).steps
    created = int(time.time())
    seed = body.seed if body.seed is not None else secrets.randbits(64)
    directory = _directory(slug, seed)
    data = []
    for index in range(body.n):
        nodes = visual.graph(slug, body.prompt, (seed + index) % (2**64),
                             f'{directory}/image_{index}', reference, width=width, height=height, steps=steps)
        data.extend(_execute(owner, nodes, directory, body.wait, body.response_format))
    return {'created': created, 'data': data}


@router.post('/v1/images/generations')
def generate_images(body: Generation, request: Request):
    return _run_image(principal(request), body)


def _upload_reference(image: UploadFile) -> str:
    size = image.size if image.size is not None else image.file.seek(0, 2)
    image.file.seek(0)
    if size > UPLOAD_LIMIT:
        raise HTTPException(413, 'Image exceeds the 20 MiB limit')
    header = image.file.read(12)
    image.file.seek(0)
    if header.startswith(b'\x89PNG\r\n\x1a\n'):
        ext, mime = 'png', 'image/png'
    elif header.startswith(b'\xff\xd8\xff'):
        ext, mime = 'jpg', 'image/jpeg'
    elif header.startswith(b'RIFF') and header[8:12] == b'WEBP':
        ext, mime = 'webp', 'image/webp'
    else:
        raise HTTPException(415, 'Reference must be PNG, JPEG or WebP')
    filename = f'{uuid4().hex}.{ext}'
    try:
        response = httpx.post(BASE + '/upload/image', files={'image': (filename, image.file, mime)},
                              data={'subfolder': 'idleforge-api', 'type': 'input'}, timeout=240,
                              trust_env=False)
        if response.status_code in {409, 429, 503, 504}:
            retry = response.headers.get('Retry-After')
            raise HTTPException(response.status_code, 'ComfyUI is temporarily unavailable',
                                headers={'Retry-After': retry} if retry else None)
        response.raise_for_status()
        uploaded = response.json()
        if (uploaded.get('name') != filename or uploaded.get('subfolder') != 'idleforge-api'
                or uploaded.get('type') != 'input'):
            raise ValueError('Invalid ComfyUI upload result')
    except (httpx.HTTPError, AttributeError, ValueError) as exc:
        raise HTTPException(502, 'ComfyUI reference upload failed') from exc
    return f'idleforge-api/{filename}'


@router.post('/v1/images/edits')
def edit_images(request: Request, image: Annotated[UploadFile, File()], prompt: Annotated[str, Form()],
                model: Annotated[str | None, Form()] = None, size: Annotated[str | None, Form()] = None,
                n: Annotated[int, Form()] = 1, seed: Annotated[int | None, Form()] = None,
                steps: Annotated[int | None, Form()] = None, wait: Annotated[Wait, Form()] = 'fail',
                response_format: Annotated[ResponseFormat, Form()] = 'b64_json',
                user: Annotated[str | None, Form()] = None,
                mask: Annotated[UploadFile | None, File()] = None):
    if mask is not None:
        raise HTTPException(422, 'Masked image edits are not supported by the configured models')
    try:
        body = Generation(model=model, prompt=prompt, size=size, n=n, seed=seed, wait=wait,
                          response_format=response_format, user=user, params={'steps': steps})
    except ValidationError as exc:
        raise HTTPException(422, 'Invalid image edit options') from exc
    _model_slug(body, reference=True)
    reference = _upload_reference(image)
    try:
        result = _run_image(principal(request), body, reference)
    except HTTPException as exc:
        # A gateway failure may have happened after submission, with LoadImage still pending.
        if exc.status_code not in {502, 503, 504}:
            _remove_reference(reference)
        raise
    _remove_reference(reference)
    return result


def _remove_reference(reference):
    try:
        (ROOT / 'inputs' / 'images' / reference).unlink(missing_ok=True)
    except OSError:
        log.warning('Could not remove temporary ComfyUI reference %s', reference, exc_info=True)


@router.post('/idleforge/v1/workflows/{slug}/run')
def run_workflow(slug: str, request: Request, body: WorkflowOptions | None = None):
    options = body.model_dump() if body is not None else {}
    return _run_workflow(principal(request), WorkflowRun(workflow=slug, **options))


def image_job(owner: str, payload: dict) -> dict:
    try:
        body = Generation.model_validate({'response_format': 'url', **payload})
    except ValidationError as exc:
        raise HTTPException(422, 'Invalid image generation request') from exc
    return _run_image(owner, body.model_copy(update={'wait': payload.get('wait', 'queue')}))


def workflow_job(owner: str, payload: dict) -> dict:
    try:
        body = WorkflowRun.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(422, 'Invalid workflow run request') from exc
    return _run_workflow(owner, body.model_copy(update={'wait': payload.get('wait', 'queue')}))


register('image', image_job)
register('workflow', workflow_job)
