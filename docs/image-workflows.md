# Image workflows

## Client migration

Rebuild the API during an approved maintenance window. No model downloads are part of migration. The old physical IDs are still native model and lifecycle IDs, not public image IDs. List public choices with `./idleforge api '/v1/models?kind=image'`. Use `./idleforge api workflows` to distinguish `generate` from `edit` and inspect missing dependencies. Older `/v1` requests containing `seed`, `workflow`, `params`, `wait` or requesting artifact URLs must move to native workflows. See [field support](media-api-spec.md).

```python
import base64, os
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url='http://127.0.0.1:8080/v1', api_key=os.environ['IDLEFORGE_KEY'])
result = client.images.generate(model='fast-generation', prompt='A mountain lake at dawn', quality='medium')
with Path('lake.png').open('xb') as f:
    f.write(base64.b64decode(result.data[0].b64_json))
```

```sh
curl -fsS http://127.0.0.1:8080/v1/images/edits -H "Authorization: Bearer $IDLEFORGE_KEY" \
  -F model=image-editing -F 'prompt=Change the sky to sunset' -F image=@lake.png > edit.json
```

## Compose and publish

Use one identity throughout. Discovery requires read, execution inference, owned images artifacts, durable work jobs and inference. Creation and publication are admin-only. With no keys, every client is the same local admin. Never publish sensitive descriptions or negative prompts. API records including prompts and seeds are stored under `data/api`; keep backups private.

```sh
./idleforge api workflows/photorealistic-photography/schema
./idleforge api 'assets?type=lora&compatible_with=juggernaut-xl&installed=true'
./idleforge api assets/add-detail-xl/compatible-models
./idleforge api workflows --json '{"id":"studio-portrait","extends":"photorealistic-photography","overrides":{"loras":{"add":[{"id":"add-detail-xl","strength":0.6}]}}}'
./idleforge api workflows/studio-portrait/resolve --json '{"prompt":"Studio portrait","quality":"high","overrides":{"seed":42}}'
./idleforge api workflows/studio-portrait/run --json '{"prompt":"Studio portrait","quality":"high","overrides":{"seed":42}}'
./idleforge api jobs --json '{"kind":"workflow","payload":{"workflow":"studio-portrait","prompt":"Studio portrait","overrides":{"seed":42}}}'
```

Inspect results and repeat at each quality before `./idleforge api workflows/studio-portrait/publish --json '{}'`. Confirm the public model by ID. To revise, POST `/unpublish`, PATCH the private workflow with `description` or `overrides`, retest and republish. DELETE removes the definition, not the underlying weights. Derived workflows snapshot defaults, not live links. Explicit steps on creation replace all profile step counts. One-off execution overrides never mutate the definition.

Use the schema's `models` and `overrides` lists, then `settings_schema` for ranges. Priority: defaults, quality, request overrides. `loras` and `controlnet` accept `add` and `update` arrays of objects, `remove` arrays of keys, or `replace` alone; an empty replacement clears the stack. Keys are LoRA IDs or control types. Don't change one key twice. `vae` and `upscaler` select compatible asset IDs; learned upscaling is resampled to the requested dimensions. Check `/resolve` for missing files and warnings. Resolve doesn't reserve a seed: reuse `resolved.seed` explicitly. Inspect `GET /idleforge/v1/artifacts/{id}` for the final per-image plan. Retain original multipart inputs separately. Backend differences can affect reproducibility.

## SDXL ControlNet

Use `canny` for contours, `depth` for perspective, `openpose` for body position, `lineart` for drawn outlines, `softedge` for softer boundaries or `scribble` for a sparse sketch. Match the reference aspect ratio to the requested size to avoid losing content in the center crop.

Upload a still PNG, JPEG or WebP (up to 20 MiB and 32 megapixels) or reuse an existing artifact. Use the same key with `artifacts` and `inference` throughout. Uploads retain the original file and metadata. This example uses `curl` and `jq`:

```sh
api=http://127.0.0.1:8080/idleforge/v1
auth="Authorization: Bearer $IDLEFORGE_KEY"
id=$(curl -fsS -H "$auth" -F image=@reference.jpg "$api/artifacts/images" | jq -er .id) || exit 1
control=$(jq -n --arg image "artifact:$id" '{image:$image,type:"depth"}')
curl -fsS -H "$auth" --json "$control" "$api/workflows/controlnet/preview"
body=$(jq -n --argjson c "$control" '{prompt:"A violinist on stage",overrides:{controlnet:{add:[$c]}}}')
workflow="$api/workflows/photorealistic-photography"
curl -fsS -H "$auth" --json "$body" "$workflow/resolve" | jq -e 'select(.valid) | .resolved.controlnet' || exit 1
curl -fsS -H "$auth" --json "$body" "$workflow/run"
```

Omit `id` inside each control for automatic selection. To reproduce a run, pin the ID shown in `resolved.controlnet` alongside `type` and `image`. An explicit incompatible ID is rejected rather than substituted. If compatible weights are missing, check `missing_assets` before running.

Preview runs preprocessing without diffusion. To reuse its output, replace the original image with the preview artifact and set `"preprocessor":false` inside the control. Use up to three distinct types, each with its own image. Control references cannot be saved in workflow definitions.

For installation rebuild ComfyUI and the API. Review the manifest terms first, particularly the unspecified HED and lineart terms. With permission, install only the assets you need via `./idleforge models download --missing --asset ID`. Generation requires `xinsir-union-sdxl`. Canny and prepared maps require no additional weights. Depth needs `depth-anything-v2-small`, pose needs `dwpose-384` and `dwpose-yolox-l`, lineart needs `controlnet-lineart` and `controlnet-lineart-coarse`, and both softedge and scribble need `controlnet-hed`.

To generate the optional editable ComfyUI variants, run `python3 scripts/generate-controlnet-workflows.py` with the original private `10 - Juggernaut XL v9.json` and `11 - Illustrious XL v0.1.json` templates in `workflows/comfyui/`. The generator relies on their original node IDs. It skips existing variants unless given `--overwrite`. The native API does not require these private files.

## Maintainer: register assets and templates

1. Inspect `./idleforge models list --category visual`. Confirm rights, revision, format, available disk/VRAM, ComfyUI loader and architecture. Add one entry per file in `manifests/models.json` following the existing examples: stable unique `id`, `type`, `architecture`, explicit `compatible_models`, `path`, exact bytes, license, credential-free immutable HTTPS source and trusted SHA-256. For unrecoverable files document source and `backup` instead. Include trigger words and recommended strength for adapters where known. Never commit weights or invent hashes.
2. Use `visual/checkpoints`, `diffusion_models`, `text_encoders`, `vae`, `loras`, `controlnet` or `upscale_models` under the visual root as appropriate. Create missing directories through setup. Use `./idleforge models download --missing --asset ID` only with permission. Verify with `./idleforge models verify --category visual`; size-only checks are not verification of contents.
3. For an existing architecture add the model to the relevant graph builder in `scripts/compare_sdxl.py`, `compare_flux.py`, `compare_qwen.py` or `visual.py`. Register all required file dependencies. Add a purpose-based `template` in `services/interfaces/api/engine.py` and explicitly allow compatible substitutions. A new loader needs dependency detection in `images.py`, safe graph construction and tests. Embeddings and preprocessors are not generic executable assets: review code, licenses, node inputs, bounds and output paths before adding support. Never enable arbitrary graph submission.
4. For a LoRA on an existing model, no graph change is needed for supported loaders. Use the private derivation example. Test adapter strength zero vs enabled with the same seed. For acceleration adapters validate the combined sampler, guidance and steps. For ControlNet test a known prepared map and confirm structure is preserved. Validate model/encoder/decoder pairings; compatibility is not inferred from filenames.
5. Keep UI exports private. To port one, export in ComfyUI API format, review every loader, link, output and input, remove private metadata, and translate into a reviewed builder. Legacy native-only descriptors in `workflows/comfyui/<slug>.json` require `reviewed:true`, `graph` and `parameters` such as `{"caption":{"kind":"prompt","node":"3","input":"text"}}`; run with `params`. Comparison, video and custom-node editor graphs are not public image models.
6. Calibrate low/medium/high independently, with auto defaulting to medium. Fixed-step acceleration recipes may share settings. Run `./idleforge audit`. With GPU approval, exercise each workflow at all four quality levels through the normal gateway. Check generated files, timing, peak VRAM, lease release and visual quality before rollout. Graph validation alone does not verify inference.
