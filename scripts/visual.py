"""Shared model menu, ComfyUI graph builders, and gateway client."""
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import UUID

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
REQUIRES_REFERENCE = frozenset({'qwen-edit'})
SUPPORTS_REFERENCE = REQUIRES_REFERENCE | {'flux2-klein-4b'}


def graph(key, prompt, seed, prefix, reference=None, *, width=1024, height=1024, steps=None):
    if key in REQUIRES_REFERENCE and not reference:
        raise ValueError(f'{key} requires a reference image')
    if reference and key not in SUPPORTS_REFERENCE:
        raise ValueError(f'{key} does not accept a reference image')
    if key in EXTERNAL:
        return EXTERNAL[key].graph(key, prompt, seed, prefix, reference,
                                   width=width, height=height, steps=steps)
    if key not in LOCAL:
        raise ValueError(f'Unknown image model: {key}')
    nodes = {}

    def add(kind, **inputs):
        node = str(len(nodes) + 1)
        nodes[node] = {'class_type': kind, 'inputs': inputs}
        return [node, 0]

    klein = key == 'flux2-klein-4b'
    base = key == 'z-image-base'
    checkpoint = {'flux2-klein-4b': 'flux-2-klein-4b.safetensors',
                  'z-image-base': 'z_image_bf16.safetensors',
                  'z-image-turbo': 'z_image_turbo_bf16.safetensors'}[key]
    model = add('UNETLoader', unet_name=checkpoint, weight_dtype='default')
    clip = add('CLIPLoader', clip_name='qwen_3_4b.safetensors', type='flux2' if klein else 'lumina2')
    positive = add('CLIPTextEncode', clip=clip, text=prompt)
    vae = add('VAELoader', vae_name='flux2-vae.safetensors' if klein else 'ae.safetensors')
    dimensions = {'width': width, 'height': height}
    if klein:
        if reference:
            pixels = add('LoadImage', image=reference)
            pixels = add('ImageScale', image=pixels, upscale_method='lanczos', crop='center', **dimensions)
            encoded = add('VAEEncode', pixels=pixels, vae=vae)
            positive = add('ReferenceLatent', conditioning=positive, latent=encoded)
        latent = add('EmptyFlux2LatentImage', **dimensions, batch_size=1)
        sigmas = add('Flux2Scheduler', **dimensions, steps=steps if steps is not None else 4)
        noise = add('RandomNoise', noise_seed=seed)
        guider = add('BasicGuider', model=model, conditioning=positive)
        sampler = add('KSamplerSelect', sampler_name='euler')
        samples = add('SamplerCustomAdvanced', noise=noise, guider=guider, sampler=sampler,
                      sigmas=sigmas, latent_image=latent)
    else:
        latent = add('EmptySD3LatentImage', **dimensions, batch_size=1)
        model = add('ModelSamplingAuraFlow', model=model, shift=3.0)
        negative = (add('CLIPTextEncode', clip=clip, text='') if base
                    else add('ConditioningZeroOut', conditioning=positive))
        samples = add('KSampler', model=model, positive=positive, negative=negative,
                      latent_image=latent, seed=seed, steps=steps if steps is not None else (25 if base else 9),
                      cfg=4.0 if base else 1.0, sampler_name='res_multistep' if base else 'euler',
                      scheduler='simple', denoise=1.0)
    images = add('VAEDecode', samples=samples, vae=vae)
    add('SaveImage', images=images, filename_prefix=prefix)
    return nodes


class GatewayError(RuntimeError):
    def __init__(self, status, detail, retry_after=None):
        super().__init__(detail)
        self.status = status
        self.retry_after = retry_after


def api(base, path, payload=None, *, decode=True, timeout=15):
    request = Request(base + path)
    if payload is not None:
        request.data = json.dumps(payload).encode()
        request.add_header('Content-Type', 'application/json')
    try:
        with urlopen(request, timeout=timeout) as response:
            if decode:
                return json.load(response)
    except HTTPError as exc:
        with exc:
            detail = exc.read(65536).decode(errors='replace')
        raise GatewayError(exc.code, f'{request.get_method()} {path}: HTTP {exc.code}: {detail}',
                           exc.headers.get('Retry-After')) from exc


def run_graph(base, nodes, timeout, *, wait='queue'):
    api(base, '/system_stats', timeout=240)
    if wait == 'fail':
        queue = api(base, '/queue')
        if queue['queue_running'] or queue['queue_pending']:
            raise GatewayError(409, 'ComfyUI is busy')
    start = time.monotonic()
    prompt_id = str(UUID(api(base, '/prompt', {'prompt': nodes}, timeout=120)['prompt_id']))
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        result = api(base, f'/history/{prompt_id}', timeout=min(remaining, 30)).get(prompt_id)
        if result is not None:
            status = result['status']
            if status['status_str'] != 'success' or not status['completed']:
                raise RuntimeError(f"prompt {prompt_id} failed: {status['messages']}")
            images = [image for output in result['outputs'].values() for image in output.get('images', ())]
            return time.monotonic() - start, images
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    raise GatewayError(504, f'ComfyUI prompt timed out after {timeout:g}s; it may still be running')
