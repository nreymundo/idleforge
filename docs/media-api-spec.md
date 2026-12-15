# Idleforge API

Use `http://127.0.0.1:8080/v1` as the OpenAI base URL. Use `/idleforge/v1` on the same origin for local operations. The live schema is at `/openapi.json`, interactive reference at `/docs`. The existing `/health` checks the router; the API container has its own loopback health probe. The router and API use internal loopback ports 18079 and 18191 respectively. Do not publish those ports. Discovery does not load models.

## Upgrade and access

Run `./idleforge setup` to create `data/api`. When the stack is idle, rebuild the changed services (`docker compose build api llama-swap` and any enabled audio tools), then `./idleforge start`. Only run one checkout. Back up `data` and `outputs` together with writers stopped.

The default is a trusted single-user workstation. **Without `IDLEFORGE_API_KEYS` all API clients are the same administrator.** Before enabling LAN, set this variable in the private root `.env` to a single-quoted JSON object mapping distinct random bearer keys (at least 24 printable non-space ASCII characters each) to arrays of scopes. Generate keys with `openssl rand -hex 32`. Set `IDLEFORGE_CLIENT_KEY` to a key with `read` and `inference` for Open WebUI and the CLI. Keep rendered Compose and credentials private. API keys do not secure separate application hosts, local users or internal listeners. Restrict all LAN hosts to trusted clients. Set `IDLEFORGE_PUBLIC_URL` to the reachable API origin, without `/v1`, for remote artifact URLs.

- `read`: discovery, status and own voices. `inference`: synchronous generation including voice creation and access to staged reference recordings. Use only recordings you have permission to use.
- `jobs`: own job status, queue, events and cancellation. Submission also requires `inference`.
- `artifacts`: list, inspect and download own results. Include the bearer key on downloads. Use inline images for clients that cannot send it.
- `models:manage`: warm and release models. `admin`: all scopes. Ownership follows the key, so rotating keys changes access to existing data. The voice library, job payloads and results are private persistent data. No automatic deletion.

## Hermes

`qwen4` (`fast`) is the low-VRAM preset. `qwen4-balanced` and `qwen4-full` use the same weights with larger GPU expert caches. Only `qwen4` can stay loaded without a lease during media jobs. `GET /idleforge/v1/status` reports it in `gpu.parked`, not `running`; explicit unload also releases a parked model.

Set a custom OpenAI endpoint for chat with model `qwen4` or its alias `fast`. For the installed Hermes OpenAI image and speech providers, merge these fields into the corresponding private configuration sections. Set `IDLEFORGE_CLIENT_KEY` and `VOICE_TOOLS_OPENAI_KEY` in Hermes' environment; SDK clients need a nonempty value even in unkeyed mode. Do not reuse a cloud key. Set the image model selector to the custom slug `flux2-klein-9b` rather than a GPT Image quality tier.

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
./idleforge api /v1/images/generations --json '{"model":"flux2-klein-9b","prompt":"Snow in a pine forest","seed":42,"response_format":"url"}'
./idleforge api jobs --json '{"kind":"image","payload":{"model":"z-image-base","prompt":"Snow in a pine forest"}}'
./idleforge api jobs/JOB_ID
./idleforge api artifacts/ARTIFACT_ID/content > result.png
```

## OpenAI routes

- `GET /v1/models` and `/v1/models/{id}` return model objects, including configured but missing weights. Optional `kind` filter. Check `installed` before selecting a model.
- `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`: forwarded to the configured router, including streaming and backend-supported tool calls. Responses support depends on the selected backend; no server-side conversation store. `/v1/embeddings` and `/v1/audio/translations` are passthrough routes, not supported by the stock backends.
- `POST /v1/audio/transcriptions`: multipart `file` and `model`. `/v1/audio/speech`: JSON; MP3 by default for ordinary requests, plus Opus, FLAC, AAC, WAV and PCM. Use WAV or PCM for native streaming. `save:true` persists WAV; add `response_format:json` for artifact metadata. Custom saved voices require a GPU speech model.
- `POST /v1/images/generations`: prompt, model, optional seed, size, `n` (1-4), `params.steps`. Returns completed `data` with inline `b64_json` by default, or explicit `response_format:url`. `/v1/images/edits` accepts one multipart `image` and prompt; use a reference-capable model. No masks or variations. Unsupported OpenAI products are not emulated.

## Native operations

Paths below are relative to `/idleforge/v1`.

- `GET status`, `resources`, `backends`, `capabilities`, `models`, `models/{id}`, `models/{id}/capabilities`. File presence is not a hash check. GPU admission and router readiness do not imply a specific checkpoint is resident.
- `POST models/{id}/load` warms the route, not lazy image/audio weights. `POST models/{id}/unload` releases audio weights or requests graceful lease drain. Releasing a ComfyUI model affects the **shared** backend; queued backend work finishes before shutdown. New work can bring the backend back. No forced unload API. CPU speech remains independent of the gaming guard.
- `GET workflows`, `workflows/{slug}/schema`, `POST workflows/{slug}/run`. Save reviewed API-format descriptors in `workflows/comfyui/<slug>.json` with `reviewed: true`, a `graph` object and `parameters` mapping names to e.g. `{"kind":"prompt","node":"3","input":"text"}`. Supported kinds: prompt, seed, width, height, steps. Use `params` for named overrides. Raw UI exports and arbitrary client graphs are not executable.
- `GET voices`, `voices/{name}`, `POST voices/design` with `name, description, preview_text?`, `POST voices/clone` with `name, reference, transcript, model?`. Stage WAV references under `inputs/audio` and pass e.g. `audio/sample.wav`. Names cannot overwrite existing voices. For speech, use the resulting name as `voice`.
- `POST audio/music`, `audio/sfx` with `prompt, duration_seconds?, seed?`; `audio/alignments` with multipart WAV and text; `GET recipes`, `POST recipes/run` with `recipe, models, request`.
- `POST jobs` accepts `{kind,payload}` and optional `Idempotency-Key`. Kinds: `image`, `workflow`, `voice.design`, `voice.clone`, `audio.music`, `audio.sfx`, `audio.align`, `recipe.run`. Workflow payloads include `workflow`; alignment jobs use `audio_base64`. `GET jobs`, `jobs/{id}`, `jobs/{id}/events`, `queue`; `DELETE jobs/{id}` cancels queued jobs only. Queued work survives restarts; interrupted running jobs fail without replay. Check outputs before retrying. `GET artifacts`, `artifacts/{id}`, `artifacts/{id}/content` retrieve saved results.
