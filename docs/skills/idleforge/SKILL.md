---
name: idleforge
description: Use Idleforge for local chat, image generation and editing, speech, transcription, voice design, music, sound effects, and ComfyUI workflows. Discover installed models, check GPU availability, manage leases, submit jobs, and deliver artifacts through the unified API.
---

# Idleforge

Idleforge runs inference on a single Linux workstation. Open WebUI and HEISS are clients, not prerequisites. Basalt runs language models, ComfyUI runs image graphs, and audio.cpp handles speech and sound. CPU speech and transcription can stay available while one GPU backend at a time holds a lease. Switching GPU workloads can evict a warm model, including the agent's own chat model. Group similar work rather than switching for every step.

## Connect and discover

Use the user's configured Idleforge origin. On the workstation it defaults to `http://127.0.0.1:8080`. In another container or on another host, loopback may be the wrong machine. Never send local prompts, recordings or credentials to a cloud fallback without permission.

- Use `/v1` for OpenAI-compatible clients and `/idleforge/v1` for native operations. Send `Authorization: Bearer` with the configured Idleforge key when enabled. Never display keys. Keep the same identity for jobs, voices and downloads.
- Examples use `./idleforge api` from the checkout. Relative paths target the native namespace; `/v1/...` is absolute. Without the CLI, use HTTP GET, POST for `--json`, DELETE for `--delete`. Use a multipart client for uploads. Pass user text through a JSON serializer, not shell interpolation.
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
- **Images:** `POST /v1/images/generations` returns completed images. Default `data[].b64_json` must be decoded to a file, not printed in chat. Request `response_format:url` for artifact retrieval. For edits, send multipart `image`, `model` and `prompt` to `/v1/images/edits` with a reference-capable model. One image, no mask.
- **Speech:** `POST /v1/audio/speech` returns audio bytes. Use `kokoro` for CPU speech when available. Choose WAV or PCM for streaming. For a persistent result use `save:true` and `response_format:json`, then read `artifact.id`.
- **Transcription:** send multipart `file` and `model` to `/v1/audio/transcriptions`. For timestamp alignment with known text use native `POST audio/alignments` with WAV `file` and `text`.

```sh
./idleforge api /v1/images/generations --json '{"model":"flux2-klein-9b","prompt":"An alpine lake at dawn","seed":42,"response_format":"url"}'
./idleforge api /v1/audio/speech --json '{"model":"kokoro","voice":"af_heart","input":"Good morning.","save":true,"response_format":"json"}'
```

## Native media

- **Workflows:** GET `workflows`, then `workflows/{slug}/schema`. POST `workflows/{slug}/run` with `params` using only the listed names and types. Use reviewed workflows, never submit arbitrary graphs. Do not expose private prompts or workflow files.
- **Voices:** GET `voices` before creating a persistent name. POST `voices/design` with `name`, `description` and optional `preview_text`. For `voices/clone`, confirm permission and use `name`, `transcript` and `reference` such as `audio/sample.wav` staged under the server's `inputs/audio`. A client-local path is not a server upload. Use the resulting name with a compatible GPU speech model, not Kokoro.
- **Music and effects:** POST `audio/music` or `audio/sfx` with `prompt`, optional `duration_seconds` and `seed`. Retrieve `audio.id`. GET `recipes` before using `POST recipes/run`.

## Long work and delivery

Use a job for slow generations or when the client may time out. Submit once. Over HTTP, send a unique `Idempotency-Key` and reuse it only for retries of that exact submission. The CLI does not add this header.

```sh
./idleforge api jobs --json '{"kind":"image","payload":{"model":"z-image-base","prompt":"An alpine lake at dawn","seed":42}}'
```

1. Record the returned `id`. Other kinds: `workflow` (include `workflow` slug in payload), `voice.design`, `voice.clone`, `audio.music`, `audio.sfx`, `audio.align` (inline `audio_base64`) and `recipe.run`.
2. Check `GET jobs/{id}` with bounded backoff or use the agent's scheduled follow-up. `queued` and `running` are not completion. If unable to wait, return the ID and retrieval command. `DELETE jobs/{id}` cancels queued jobs only, on request.
3. On `succeeded`, read `result`. For images use `result.data[].artifact_id`; for music use `result.audio.id`; for voices use `result.preview.id`. On `failed` or `cancelled`, report the reason. Inspect `jobs/{id}/events` and `artifacts` before retrying interrupted work.
4. GET `artifacts/{id}` for MIME type, then GET `artifacts/{id}/content` with the same key. Write bytes to a new file, verify the response and attach the file using the agent's delivery tool. Don't send an inaccessible localhost URL, raw base64, or a server-only path as the finished result.

## Resource and error policy

Inference starts backends on demand. Only warm or release one when requested: POST `models/{id}/load` or `models/{id}/unload` with `{}`. Image and audio warmup may only start the backend. Image unload drains shared ComfyUI; `draining` is not yet unloaded. Never force unload, restart services, bypass the manager or disable gaming protection as a retry strategy.

`GET status` may report an idle model in `gpu.parked` outside `running`. It consumes VRAM but cannot execute until it reacquires the lease. Explicit unload by that ID also releases parked weights.

- `401/403`: check the configured identity and required scopes. Submission needs `jobs` and `inference`; downloads need `artifacts`; lifecycle needs `models:manage`.
- `409/429`: inspect the error and queue; distinguish conflicting names or missing weights from temporary contention. Respect `Retry-After`.
- `503 gaming_active`: defer GPU work. Offer CPU speech or transcription when applicable. Do not spin on retries.
- Timeout or disconnect: completion is unknown. Check jobs and artifacts before resubmitting. Never claim successful inference from a healthy service or a model listing alone.
