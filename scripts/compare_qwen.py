"""Native ComfyUI graphs for the Qwen image comparison."""

MODELS = {
    "qwen-image": "Qwen-Image-2512 FP8",
    "qwen-edit": "Qwen-Image-Edit-2511 FP8 Mixed",
}

_CHECKPOINTS = {
    "qwen-image": "qwen_image_2512_fp8_e4m3fn.safetensors",
    "qwen-edit": "qwen_image_edit_2511_fp8mixed.safetensors",
}


def graph(slug, prompt, seed, prefix, reference=None, *, width=1024, height=1024, steps=None):
    checkpoint = _CHECKPOINTS[slug]
    editing = slug == "qwen-edit"
    if editing and not reference:
        raise ValueError("qwen-edit requires a reference image filename in ComfyUI's input directory")
    if not editing and reference is not None:
        raise ValueError(f"{slug} is configured for text-to-image only")

    nodes = {}

    def add(class_type, **inputs):
        node_id = str(len(nodes) + 1)
        nodes[node_id] = {"class_type": class_type, "inputs": inputs}
        return [node_id, 0]

    model = add("UNETLoader", unet_name=checkpoint, weight_dtype="default")
    model = add("ModelSamplingAuraFlow", model=model, shift=3.1)
    clip = add("CLIPLoader", clip_name="qwen_2.5_vl_7b_fp8_scaled.safetensors",
               type="qwen_image", device="default")
    vae = add("VAELoader", vae_name="qwen_image_vae.safetensors")

    if editing:
        image = add("LoadImage", image=reference)
        image = add("ImageScale", image=image, upscale_method="lanczos",
                    width=width, height=height, crop="center")
        condition = {"clip": clip, "vae": vae, "image1": image}
        positive = add("TextEncodeQwenImageEditPlus", prompt=prompt, **condition)
        negative = add("TextEncodeQwenImageEditPlus", prompt="", **condition)
        latent = add("VAEEncode", pixels=image, vae=vae)
    else:
        positive = add("CLIPTextEncode", clip=clip, text=prompt)
        negative = add("CLIPTextEncode", clip=clip, text="")
        latent = add("EmptySD3LatentImage", width=width, height=height, batch_size=1)

    samples = add("KSampler", model=model, positive=positive, negative=negative,
                  latent_image=latent, seed=seed, steps=(40 if editing else 50) if steps is None else steps,
                  cfg=4.0, sampler_name="euler", scheduler="simple", denoise=1.0)
    image = add("VAEDecode", samples=samples, vae=vae)
    add("SaveImage", images=image, filename_prefix=prefix)
    return nodes
