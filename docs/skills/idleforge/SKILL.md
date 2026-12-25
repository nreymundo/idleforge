---
name: idleforge
description: Use Idleforge for local chat, image generation and editing, speech, transcription, voice design, music, sound effects, and ComfyUI workflows. Discover installed models, check GPU availability, manage leases, submit jobs, and deliver artifacts through the unified API.
---

# Idleforge

Idleforge runs inference on a single Linux workstation. Open WebUI and HEISS are clients, not prerequisites. Basalt runs language models, ComfyUI runs image graphs, and audio.cpp handles speech and sound. CPU speech and transcription can stay available while one GPU backend at a time holds a lease. Switching GPU workloads can evict a warm model, including the agent's own chat model. Group similar work rather than switching for every step.

## CPU retrieval

Use `read` access for `GET /v1/models?kind=embedding` and `GET /v1/models?kind=rerank`. Select entries with `installed: true`. Both POST routes require `inference` access and run without a GPU lease. Do not unload these models.

- POST `/v1/embeddings` with the discovered `model`, `input` (text or a list), and `input_type` set to `passage` for documents or `query` for searches. Use the same model for both. Match normalized 384-dimensional vectors from `data[].embedding` by dot product. The caller stores and searches the index.
- Optionally POST `/v1/rerank` with its discovered `model`, `query`, a `documents` list of candidate strings and optional `top_n`. Map `results[].index` back to the original candidates in descending `relevance_score` order.
- Send at most 64 items per request, each nonblank and at most 8,192 characters including the query. Chunk documents to fit the 512-token input limit, including query and special tokens for reranking. A 503 can indicate missing weights.

## Connect and discover

Refresh `GET /v1/models` before reusing a saved preset ID. For long prompts, check the selected preset's context limit and reserve room for output. Presets sharing weights can have different limits.

Use the user's configured Idleforge origin. On the workstation it defaults to `http://127.0.0.1:8080`. In another container or on another host, loopback may be the wrong machine. Never send local prompts, recordings or credentials to a cloud fallback without permission.

- Use `/v1` for OpenAI-compatible clients and `/idleforge/v1` for native operations. Send `Authorization: Bearer` with the configured Idleforge key when enabled. Never display keys. Keep the same identity for jobs, voices and downloads.
- Examples use `./idleforge api` from the checkout. Relative paths target the native namespace; `/v1/...` is absolute. Without the CLI, use HTTP GET, POST for `--json`, DELETE for `--delete`. Use multipart for uploads. Serialize user text as JSON, not shell interpolation. Send JSON bodies with `Content-Type: application/json` (or `curl --json`); form encoding can cause a 400 even with valid JSON.
- Check the running server's `/openapi.json` for paths and request schemas, or `/docs` for interactive help. Do not assume every OpenAI feature exists. If native routes are missing, report the deployment mismatch rather than changing the stack.

```sh
./idleforge api status
./idleforge api capabilities
./idleforge api 'models?installed=true'
./idleforge api models/flux2-klein-9b/capabilities
```

These reads do not request GPU leases. `installed` means files are present, not that weights fit in memory. `gpu.available` means admission is allowed, not that a model is loaded. Select an installed ID of the right kind; respect `requires_reference`. Examples below are illustrative, not guaranteed installed. If a requested model is missing, offer installed alternatives instead of downloading weights.

## Choose the operation

Prefer the agent's configured Idleforge provider for ordinary chat, image or speech requests. Use direct API calls for precise controls, workflows, saved voices and durable jobs. Do not trigger both for the same request.

- **Chat:** `POST /v1/chat/completions` with `model` and `messages`; use `stream:true` for SSE. `/v1/responses` depends on the backend. Stock deployments lack embeddings and audio translation.
- **Typed decisions:** `POST /v1/decisions` with `state` and `questions` (`choice`/`noul`/`score`). Returns per-question probabilities and confidence. GPU-first with CPU fallback (`X-Idleforge-Fallback: cpu`).
- **Fill-in-the-middle:** `POST /v1/fim` with `input_prefix` and `input_suffix`. Defaults `stream:true`, `n_predict:128` (1-4096). `prompt` aliases `input_prefix`; `max_tokens` maps to `n_predict`. GPU-first with CPU fallback.
- **Images:** Discover `GET /v1/models?kind=image`. Select by purpose, never send a checkpoint ID. POST `/v1/images/generations` JSON or `/v1/images/edits` multipart with one `image`, `model` and `prompt`. Quality: auto/low/medium/high. Decode `data[].b64_json` to a file; never print it. Use native workflows for seed, steps, adapters, artifact URLs or queueing.
- **Speech:** `POST /v1/audio/speech` returns audio bytes. Use `kokoro` for CPU speech when available. Choose WAV or PCM for streaming. For a persistent result use `save:true` and `response_format:json`, then read `artifact.id`.
- **Transcription:** send multipart `file` and `model` to `/v1/audio/transcriptions`. For timestamp alignment with known text use native `POST audio/alignments` with WAV `file` and `text`.

```sh
./idleforge api workflows/general-generation/resolve --json '{"prompt":"An alpine lake at dawn","quality":"high","overrides":{"seed":42}}'
./idleforge api /v1/audio/speech --json '{"model":"kokoro","voice":"af_heart","input":"Good morning.","save":true,"response_format":"json"}'
```

## Customize images

1. GET `workflows`, then `workflows/{slug}/schema`. Check operation, installed state, profiles, allowed models and overrides. Legacy `parameters` graphs only support named `params` on `/run`; never submit a graph.
2. GET `workflows/{slug}/assets` or `assets?compatible_with=MODEL&type=lora&installed=true` after a model change. Inspect `assets/{id}` for trigger words and recommended strengths. If weights are missing, offer alternatives. Only with explicit permission on the workstation use `./idleforge models download --missing --asset ID`; backup-only files require the owner. Never install nodes or fetch arbitrary URLs.
3. POST `workflows/{slug}/resolve` with `prompt`, `quality` and `overrides`. Example: `{"prompt":"Studio portrait","overrides":{"model":"juggernaut-xl","loras":{"add":[{"id":"add-detail-xl","strength":0.6}]},"seed":42}}`. Choose installed compatible IDs, not filenames. Use `update` for existing adapters, `remove` by key — LoRA IDs for `loras`, control types for `controlnet` — `replace:[]` to clear. `controlnet` takes control references via `image:"artifact:ID"` per adapter, raw or prepared; edits use a top-level `image` artifact. Use only owned inputs. Check `valid`, warnings and missing assets. Correct errors before running.
4. POST the same body to `/run`, or submit a `workflow` job with `workflow` added. To preserve the preview seed, copy `resolved.seed` into `overrides.seed`. For repeats inspect `artifacts/{id}` plan, match workflow version and asset hashes, reuse prompt, seed and settings, converting resolved adapter arrays to `replace`. Ask for the original upload if needed.
5. Only when requested and authorized as admin, POST `workflows` with `{"id":"studio-portrait","extends":"photorealistic-photography","overrides":{"steps":32}}`. Use a descriptive purpose, not a checkpoint. Test the private workflow at every quality before explicit POST `workflows/studio-portrait/publish`. Publishing exposes settings to other users; never save private prompts or references. Unpublish before PATCH. Unregistered checkpoints and loaders require maintainer review, not an API graph upload.

### References and ControlNet

Reuse a known owned image with the same key. Artifact details lack creation timestamps; don't guess which image the user means. With permission to store a local reference, POST `artifacts/images` with one multipart `image` file (still PNG/JPEG/WebP, up to 20 MiB and 32 MP; `inference` + `artifacts`). The original and metadata persist. Use `artifact:<id>` from the returned `id`, never a local path.

Choose a workflow advertising the requested `controlnet_modes` in its schema. Use `openpose` for body position, `depth` for perspective and layout, `canny` for precise edges, `lineart` for drawn outlines, `softedge` for looser contours or `scribble` for rough shapes. These guide structure, not identity.

1. Optionally POST `workflows/controlnet/preview` with `{"image":"artifact:ID","type":"openpose"}` to inspect the skeleton without sampling. Keep `size` consistent with generation. Check for missing or doubled limbs. If the pose needs to change, use another reference or edit the skeleton and upload it again. Even moderate strength can preserve the original pose despite prompt changes.
2. For a raw reference, send this body to `workflows/{slug}/resolve`, replacing `ID` with the upload's `id`. For a preview, use its `data[0].artifact_id` instead and add `"preprocessor":false` inside the control. Use the same flag for any prepared map.

```json
{"prompt":"A violinist on stage","overrides":{"controlnet":{"add":[{"type":"openpose","image":"artifact:ID","strength":0.8}]}}}
```

3. Omit the control `id` for automatic selection. Inspect `resolved.controlnet[].id` and `missing_assets` before `/run`. Pin a compatible ID only when needed. Use up to three distinct types, each with optional `strength`, `start` and `end` (`0 <= start < end <= 1`). Update/remove by type, not ID. Never save controls in templates.

## Native media

- **Legacy workflows:** GET `workflows`, then `workflows/{slug}/schema`. Only for schemas listing `parameters`, POST `workflows/{slug}/run` with `params` using the listed names and types. Never submit arbitrary graphs or expose private prompts or workflow files.
- **Voices:** GET `voices` before creating a persistent name. POST `voices/design` with `name`, `description` and optional `preview_text`. For `voices/clone`, confirm permission and use `name`, `transcript` and `reference` such as `audio/sample.wav` staged under the server's `inputs/audio`. A client-local path is not a server upload. Use the resulting name with a compatible GPU speech model, not Kokoro.
- **Music and effects:** POST `audio/music` or `audio/sfx` with `prompt`, optional `duration_seconds` and `seed`. Retrieve `audio.id`. GET `recipes` before using `POST recipes/run`.

## Long work and delivery

Use a job for slow generations or when the client may time out. Submit once. Over HTTP, send a unique `Idempotency-Key` and reuse it only for retries of that exact submission. The CLI does not add this header.

```sh
./idleforge api jobs --json '{"kind":"workflow","payload":{"workflow":"general-generation","prompt":"An alpine lake at dawn","overrides":{"seed":42}}}'
```

1. Record the returned `id`. Other kinds: `workflow` (include `workflow` slug in payload), `voice.design`, `voice.clone`, `audio.music`, `audio.sfx`, `audio.align` (inline `audio_base64`) and `recipe.run`.
2. Check `GET jobs/{id}` with bounded backoff or use the agent's scheduled follow-up. `queued` and `running` are not completion. If unable to wait, return the ID and retrieval command. `DELETE jobs/{id}` cancels queued jobs only, on request.
3. On `succeeded`, read `result`. For images use `result.data[].artifact_id`; for music use `result.audio.id`; for voices use `result.preview.id`. On `failed` or `cancelled`, report the reason. Inspect `jobs/{id}/events` and `artifacts` before retrying interrupted work.
4. GET `artifacts/{id}` for MIME type, then GET `artifacts/{id}/content` with the same key. Write bytes to a new file, verify the response and attach the file using the agent's delivery tool. Don't send an inaccessible localhost URL, raw base64, or a server-only path as the finished result.

## Resource and error policy

Inference starts backends on demand. Only warm or release one when requested: POST `models/{id}/load` or `models/{id}/unload` with `{}`. Image and audio warmup may only start the backend. Image unload drains shared ComfyUI; `draining` is not yet unloaded. Never force unload, restart services, bypass the manager or disable gaming protection as a retry strategy.

`GET status` lists idle models in `gpu.parked_models` outside `running` and retains `gpu.parked` for Qwen4. They consume VRAM until unloaded and must reacquire the lease to execute. `gpu.available` reflects policy only (false during gaming/draining); `gpu.busy` is true during active requests and ComfyUI leases.

- `401/403`: check the configured identity and required scopes. Submission needs `jobs` and `inference`; downloads need `artifacts`; lifecycle needs `models:manage`.
- `409/429`: inspect the error and queue; distinguish conflicting names or missing weights from temporary contention. Respect `Retry-After`.
- `503 gaming_active`: defer GPU work. Offer CPU speech or transcription when applicable. Do not spin on retries.
- Timeout or disconnect: completion is unknown. Check jobs and artifacts before resubmitting. Never claim successful inference from a healthy service or a model listing alone.
