# Idleforge API

Use `http://127.0.0.1:8080/v1` as the OpenAI base URL. Use `/idleforge/v1` on the same origin for local operations. The live schema is at `/openapi.json`, interactive reference at `/docs`. The existing `/health` checks the router; the API container has its own loopback health probe. The router and API use internal loopback ports 18079 and 18191 respectively. Do not publish those ports. Discovery does not load models.

## Upgrade and access

Run `./idleforge setup` to create `data/api`. When the stack is idle, rebuild the changed services (`docker compose build api llama-swap` and any enabled audio tools), then `./idleforge start`. Only run one checkout. Back up `data` and `outputs` together with writers stopped.

The default is a trusted single-user workstation. **Without `IDLEFORGE_API_KEYS` all API clients are the same administrator.** Before enabling LAN, set this variable in the private root `.env` to a single-quoted JSON object mapping distinct random bearer keys (at least 24 printable non-space ASCII characters each) to arrays of scopes. Generate keys with `openssl rand -hex 32`. Set `IDLEFORGE_CLIENT_KEY` to a key with `read` and `inference` for Open WebUI and the CLI. Keep rendered Compose and credentials private. API keys do not secure separate application hosts, local users or internal listeners. Restrict all LAN hosts to trusted clients. Set `IDLEFORGE_PUBLIC_URL` to the reachable API origin, without `/v1`, for remote artifact URLs.

- `read`: discovery, status and own voices. `inference`: synchronous generation including voice creation and access to staged reference recordings. Use only recordings you have permission to use.
- `jobs`: own job status, queue, events and cancellation. Submission also requires `inference`.
- `artifacts`: list, inspect and download own results. Uploading or using a reference in a workflow also requires `inference`. Include the bearer key on downloads. Use inline images for clients that cannot send it.
- `models:manage`: warm and release models. `admin`: all scopes. Ownership follows the key, so rotating keys changes access to existing data. The voice library, job payloads and results are private persistent data. No automatic deletion.

## Hermes

`qwen4` (`fast`) is the low-VRAM preset with a 524,288-token window. `qwen4-long` uses the same weights with a larger GPU expert cache and a 1,048,576-token window. Both presets support up to two concurrent requests and have a 30-minute idle timeout. With enough VRAM, `qwen4`, `d3-nano` and `qwen25-coder-fim` can stay loaded between leases. `GET /idleforge/v1/status` lists them in `gpu.parked_models` and retains `gpu.parked` for Qwen4. Explicit unload releases parked weights. `gpu.available` reflects policy only (false during gaming/draining); `gpu.busy` is true during active requests and ComfyUI leases.

Set a custom OpenAI endpoint for chat with model `qwen4` or its alias `fast`. For the installed Hermes OpenAI image and speech providers, merge these fields into the corresponding private configuration sections. Set `IDLEFORGE_CLIENT_KEY` and `VOICE_TOOLS_OPENAI_KEY` in Hermes' environment; SDK clients need a nonempty value even in unkeyed mode. Do not reuse a cloud key. Set the image model selector to the custom slug `general-generation` rather than a GPT Image quality tier.

```yaml
image_gen:
  provider: openai
  openai:
    base_url: http://127.0.0.1:8080/v1
    key_env: IDLEFORGE_CLIENT_KEY
tts:
  provider: openai
  openai:
    base_url: http://127.0.0.1:8080/v1
    model: kokoro
    voice: af_heart
```

Use a client timeout long enough for cold starts. Standard providers don't automatically discover native tools. Give a trusted agent access to the following CLI commands from the Idleforge checkout, or use the same paths via HTTP with `Authorization: Bearer ...`. Never grant unrestricted shell access just for inference.

```sh
./idleforge api status
./idleforge api 'models?kind=image&installed=true'
./idleforge api models/qwen4/load --json '{}'
./idleforge api models/qwen4/unload --json '{}'
./idleforge api /v1/audio/speech --json '{"model":"kokoro","voice":"af_heart","input":"Hello","response_format":"wav"}' > hello.wav
./idleforge api workflows/general-generation/run --json '{"prompt":"Snow in a pine forest","quality":"medium","overrides":{"seed":42}}'
./idleforge api jobs --json '{"kind":"image","payload":{"model":"z-image-base","prompt":"Snow in a pine forest"}}'
./idleforge api jobs/JOB_ID
./idleforge api artifacts/ARTIFACT_ID/content > result.png
```

## OpenAI routes

- `GET /v1/models` and `/v1/models/{id}` expose only installed, published workflows for images. Filter with `kind=image`. Physical image models and installation status remain in the native catalog. Other model kinds retain their existing metadata.
- `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`: forwarded to the configured router, including streaming and backend-supported tool calls. Responses support depends on the selected backend; no server-side conversation store. `/v1/audio/translations` is a passthrough route not supported by the stock backend.
- `POST /v1/embeddings`: send `{"model":"embed","input":"where is Madrid?"}`. `input` accepts a string or a list. Set `input_type` to `passage` when indexing documents, or `query` (default) for searches. Existing `query:` and `passage:` prefixes take precedence. `data` contains indexed normalized 384-dimensional vectors. `encoding_format` accepts `float` (default) or `base64` (little-endian float32). `usage` counts non-padding tokens.
- `POST /v1/rerank`: send `{"model":"rerank","query":"capital of Spain","documents":["Rome","Madrid"],"top_n":1,"return_documents":true}`. `results` contains original zero-based `index` and `relevance_score` in descending score order. Set `return_documents` for `document.text`. Omit `top_n` to return all candidates.

Both retrieval routes require `inference` access and use a persistent CPU worker even during gaming. Discovery requires `read` access and includes uninstalled entries, so filter for `installed: true`. Each accepts 1-64 nonblank texts of up to 8,192 characters each. The same character limit applies to the query. The worker truncates each embedding input or query-document pair to 512 tokens. Chunk longer documents before indexing. Model kinds are `embedding` and `rerank`. Native load probes readiness, missing weights prevent inference (503), and unload returns 409. The retrieval backend reports loaded model IDs separately from GPU leases.
- `POST /v1/audio/transcriptions`: multipart `file` and `model`. `/v1/audio/speech`: JSON; MP3 by default for ordinary requests, plus Opus, FLAC, AAC, WAV and PCM. Use WAV or PCM for native streaming. `save:true` persists WAV; add `response_format:json` for artifact metadata. Custom saved voices require a GPU speech model.
- `POST /v1/decisions`: typed decisions (model `d3-nano`, alias `decide`). Body: `{"state": ..., "questions": {...}}`. Question types: `choice` (criteria maps keys to descriptions), `noul` (boolean), `score` (2-10 ordered levels). Question schema is validated by the D3 server. Media: up to 4 inline base64 data URLs per field, 8MB each; never file paths or links. Non-media JSON capped at 1M characters. Returns per-question probabilities and confidence.
- `POST /v1/fim`: fill-in-the-middle completion (model `qwen25-coder-fim`, alias `autocomplete`). Body: `{"input_prefix": "...", "input_suffix": "..."}`. `prompt` maps to `input_prefix` when absent; preserved as generation prefix when both supplied. `max_tokens` maps to `n_predict`. Defaults: `stream:true`, `n_predict:128` (1-4096), `input_suffix:""`. Also accepts `input_extra` (`[{filename, text}]`), `stop`, `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`. Combined text capped at 1M characters. Native `/infill` with SSE streaming.

Both routes are GPU-first with CPU fallback. `gpu.available` reflects policy only (gaming/draining); `gpu.busy` is true while another lease holder has active requests. GPU is used only when `gpu.available` and not `gpu.busy`; otherwise, or on GPU failure before first byte, the CPU instance serves the request with `X-Idleforge-Fallback: cpu`. GPU 4xx errors (except 409/429) are returned directly. Media requests never fall back to CPU. Both models share the single GPU lease, 1800s idle unload.
- `POST /v1/images/generations` (JSON) and `/v1/images/edits` (multipart with one `image`): `prompt`, purpose-based `model`, `quality` (auto/low/medium/high), `size` (auto/1024x1024/1536x1024/1024x1536), `n` (1-4), `user`, `output_format` (png/jpeg/webp), `output_compression` (0-100 for JPEG/WebP), `background:auto`. Completed `data[].b64_json` only. No masks, moderation controls, streaming or native fields. See [migration and authoring](image-workflows.md).

## Native operations

Paths below are relative to `/idleforge/v1`.

- `GET status`, `resources`, `backends`, `capabilities`, `models`, `models/{id}`, `models/{id}/capabilities`. File presence is not a hash check. GPU admission and router readiness do not imply a specific checkpoint is resident.
- `POST models/{id}/load` warms the route, not lazy image/audio weights. `POST models/{id}/unload` releases audio weights or requests graceful lease drain. Releasing a ComfyUI model affects the **shared** backend; queued backend work finishes before shutdown. New work can bring the backend back. No forced unload API. CPU speech remains independent of the gaming guard.
- `GET assets` filters by `type`, `workflow`, `architecture`, `compatible_with`, `installed`. `GET assets/{id}`, `assets/{id}/compatible-models`. Installation checks file size, not hashes.
- `GET workflows`, `workflows/{slug}`, `workflows/{slug}/schema`, `workflows/{slug}/assets`. `POST workflows/{slug}/resolve` validates the same body as `/run` without inference. Send `prompt`, optional `quality`, `size`, `n`, `overrides`, `image` (owned `artifact:ID` for edits), `wait`, `response_format`. Check `valid` and `missing_assets`; invalid overrides return 422. Legacy reviewed graphs use `params` and `/run` only.
- `POST artifacts/images` (multipart, exactly one file named `image`, still PNG/JPEG/WebP, up to 20 MiB and 32 megapixels). Returns 201 with `{id,path,mime_type,url}`. The original, including metadata, persists without inference. Use `artifact:<id>` with the same key for previews, workflow edits and controls. Treat `path` as opaque; download via `url`.
- SDXL: inspect `controlnet_modes`. `POST workflows/controlnet/preview` with `image` (owned `artifact:ID`), `type`, optional `size` and `wait` returns an image artifact without sampling. In `overrides.controlnet.add` supply up to three distinct modes with `type`, `image`, optional `id`, `strength`, `start`, `end` and `preprocessor` (default true; false for a prepared map). Omit `id` for automatic selection by model and mode. `/resolve` reports the concrete `resolved.controlnet[].id` and missing assets; `/run` returns 409 for missing weights. Explicit IDs never fall back. Update/remove by type. See [ControlNet examples](image-workflows.md#sdxl-controlnet).
- Admin: `POST workflows` with `id`, `extends`, optional `description`, `overrides`; `PATCH workflows/{slug}` while private; `POST workflows/{slug}/publish` or `/unpublish`; `DELETE workflows/{slug}`. New definitions are private snapshots. See [examples](image-workflows.md).
- `GET voices`, `voices/{name}`, `POST voices/design` with `name, description, preview_text?`, `POST voices/clone` with `name, reference, transcript, model?`. Stage WAV references under `inputs/audio` and pass e.g. `audio/sample.wav`. Names cannot overwrite existing voices. For speech, use the resulting name as `voice`.
- `POST audio/music`, `audio/sfx` with `prompt, duration_seconds?, seed?`; `audio/alignments` with multipart WAV and text; `GET recipes`, `POST recipes/run` with `recipe, models, request`.
- `POST jobs` accepts `{kind,payload}` and optional `Idempotency-Key`. Kinds: `image`, `workflow`, `voice.design`, `voice.clone`, `audio.music`, `audio.sfx`, `audio.align`, `recipe.run`. Workflow payloads include `workflow`; alignment jobs use `audio_base64`. `GET jobs`, `jobs/{id}`, `jobs/{id}/events`, `queue`; `DELETE jobs/{id}` cancels queued jobs only. Queued work survives restarts; interrupted running jobs fail without replay. Check outputs before retrying. `GET artifacts`, `artifacts/{id}`, `artifacts/{id}/content` retrieve saved results.
