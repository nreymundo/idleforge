"""ComfyUI API workflows for the SDXL comparison checkpoints."""

_CHECKPOINTS = {
    "juggernaut-xl": (
        "Juggernaut XL v9",
        "Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors",
    ),
    "illustrious-xl": ("Illustrious XL v0.1", "Illustrious-XL-v0.1.safetensors"),
}
MODELS = {slug: name for slug, (name, _) in _CHECKPOINTS.items()}


def graph(slug, prompt, seed, prefix, reference=None, *, width=1024, height=1024, steps=None):
    if reference is not None:
        raise ValueError(f"{slug} is configured for text-to-image only")
    _, checkpoint = _CHECKPOINTS[slug]
    nodes = {}

    def add(kind, **inputs):
        node_id = str(len(nodes) + 1)
        nodes[node_id] = {"class_type": kind, "inputs": inputs}
        return [node_id, 0]

    model = add("CheckpointLoaderSimple", ckpt_name=checkpoint)
    clip = [model[0], 1]
    vae = [model[0], 2]
    positive = add("CLIPTextEncode", clip=clip, text=prompt)
    negative = add("CLIPTextEncode", clip=clip, text="")
    latent = add("EmptyLatentImage", width=width, height=height, batch_size=1)
    samples = add(
        "KSampler", model=model, positive=positive, negative=negative,
        latent_image=latent, seed=seed, steps=30 if steps is None else steps, cfg=6.0,
        sampler_name="dpmpp_2m", scheduler="karras", denoise=1.0,
    )
    images = add("VAEDecode", samples=samples, vae=vae)
    add("SaveImage", images=images, filename_prefix=prefix)
    return nodes
