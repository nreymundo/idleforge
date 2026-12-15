MODELS = {
    "flux2-klein-9b": "FLUX.2 Klein 9B (distilled)",
    "flux2-dev": "FLUX.2 Dev (FP8 mixed)",
}

_CONFIG = {
    "flux2-klein-9b": ("flux-2-klein-9b.safetensors", "qwen_3_8b_fp8mixed.safetensors", 4, None),
    "flux2-dev": ("flux2_dev_fp8mixed.safetensors", "mistral_3_small_flux2_fp8.safetensors", 20, 4.0),
}


def graph(slug, prompt, seed, prefix, reference=None, *, width=1024, height=1024, steps=None):
    if reference is not None:
        raise ValueError(f"{slug} is configured for text-to-image only")
    unet_name, clip_name, default_steps, guidance = _CONFIG[slug]
    nodes = {}

    def add(kind, **inputs):
        node_id = str(len(nodes) + 1)
        nodes[node_id] = {"class_type": kind, "inputs": inputs}
        return [node_id, 0]

    dimensions = {"width": width, "height": height}
    model = add("UNETLoader", unet_name=unet_name, weight_dtype="default")
    clip = add("CLIPLoader", clip_name=clip_name, type="flux2")
    positive = add("CLIPTextEncode", clip=clip, text=prompt)
    if guidance is not None:
        positive = add("FluxGuidance", conditioning=positive, guidance=guidance)
    latent = add("EmptyFlux2LatentImage", **dimensions, batch_size=1)
    sigmas = add("Flux2Scheduler", **dimensions, steps=default_steps if steps is None else steps)
    samples = add(
        "SamplerCustomAdvanced",
        noise=add("RandomNoise", noise_seed=seed),
        guider=add("BasicGuider", model=model, conditioning=positive),
        sampler=add("KSamplerSelect", sampler_name="euler"),
        sigmas=sigmas,
        latent_image=latent,
    )
    vae = add("VAELoader", vae_name="flux2-vae.safetensors")
    images = add("VAEDecode", samples=samples, vae=vae)
    add("SaveImage", images=images, filename_prefix=prefix)
    return nodes
