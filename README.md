# Idleforge

Run text, image, video and audio applications on one Linux workstation. llama-swap routes requests to a persistent CPU speech service or leases the GPU to one on-demand backend: Basalt, ComfyUI or audio.cpp. HEISS provides a local UI. A running Wine/Proton session blocks new GPU leases by default.

## Reference hardware

Idleforge was designed on and runs on a single Linux workstation with the following hardware:

- **CPU:** AMD Ryzen 9 9950X3D (16 cores, 32 threads)
- **GPU:** NVIDIA GeForce RTX 5090 (32 GB VRAM, CUDA compute capability 12.0)
- **System memory:** 128 GB RAM
- **Model storage:** 2 TB NVMe SSD (ext4)

These are reference specs, not minimum requirements. The default audio.cpp build targets the RTX 5090 (`120-real`). If you use a different GPU, check its compute capability and [configure the build](#configuration) before installing. VRAM needs depend on the model and workload.

## First installation

Use an x86-64 Linux host with Python 3.11+, Docker Engine, a recent Compose plugin supporting `include` and `--wait`, an NVIDIA driver compatible with CUDA 13.2, and NVIDIA Container Toolkit. Use a local Docker daemon. Read [the security boundaries](SECURITY.md) before granting the manager Docker access. Run only one checkout per host: image tags, ports and backend names are shared.

For recovery, [restore before setup](#recovery). Otherwise run from the project root:

```sh
./idleforge setup
nvidia-smi --query-gpu=name,compute_cap --format=csv
# Edit .env to match your hardware and storage before building.
./idleforge doctor
./idleforge models list
./idleforge build
./idleforge start
./idleforge status
./idleforge gaming
curl -fsS http://127.0.0.1:8080/v1/models
```

Open HEISS at http://127.0.0.1:7803 or the router at http://127.0.0.1:8080. A model listing confirms routing, not that weights are installed or fit in VRAM. Check `./idleforge logs manager llama-swap` if a request stalls.

Open WebUI runs alongside HEISS at http://127.0.0.1:3000 in single-user mode without a login. Chat and microphone transcription use llama-swap on demand. The slim image skips local embedding models and uses full context instead of vector retrieval. Run `./idleforge setup` before upgrading an existing installation to create writable data and cache directories.

Set `SEARXNG_QUERY_URL` in the private root `.env` to the cluster HTTPS endpoint ending in `/search` (JSON results required), then run `./idleforge start`. Leaving it blank disables web search. Environment settings take precedence over saved admin configuration. Keep rendered Compose output and search logs private.

## Unified API

For Hermes and other agents, use the [Idleforge skill](docs/skills/idleforge/SKILL.md). Add the absolute path to this checkout's `docs/skills` directory to Hermes' `skills.external_dirs` list. Use a stable checkout visible inside Hermes so updates travel with the repository. Other skill loaders can use the `idleforge` directory directly.

Run `./idleforge setup` before upgrading to create the API database directory. Rebuild and restart only after active jobs finish. The existing loopback address serves `/v1` for OpenAI clients and `/idleforge/v1` for model lifecycle, workflows, voices, jobs and artifacts. See [API usage and Hermes configuration](docs/media-api-spec.md) and `/docs` for the live schema. `./idleforge api models` lists the catalog without requesting a GPU lease.

Set `IDLEFORGE_API_KEYS` before enabling LAN access: an empty setting gives every reachable API client the same local administrator permissions. Keys do not secure separate UI hosts or internal loopback ports.

Image clients select a purpose such as `fast-generation`, not a checkpoint. Discover installed public workflows via `GET /v1/models?kind=image`. For LoRAs, quality tuning, new checkpoints, publishing and migrating older requests see [image workflow authoring](docs/image-workflows.md).

## Configuration

`qwen4` (`fast`) offloads nearly all experts to RAM. `qwen4-balanced` caches 3,072 experts on GPU; `qwen4-full` uses the original automatic allocation. All three share one checkpoint. Run `./idleforge setup` before upgrading; refresh custom router and Basalt copies as well.

Only one GPU backend serves requests. After its route closes, `qwen4` waits up to ten seconds for a switch. If a compatible media backend starts, Qwen can stay warm for ten minutes without a relay. The manager reuses it on return, or evicts it for another LLM, gaming, explicit unload or insufficient free GPU memory. `./idleforge api status` distinguishes `gpu.parked` from active routes. CPU speech stays independent.

`QWEN_AUDIO_FREE_MIB` and `QWEN_COMFY_FREE_MIB` set minimum free VRAM before starting GPU audio or ComfyUI alongside parked Qwen (defaults 16384 and 24576 MiB). Set either to 0 to require eviction. These are admission thresholds, not limits on later allocations. Budget for peak usage plus headroom: all ComfyUI graphs share one route, so disable sharing for workloads that may need the whole card. Media backends still drain and unload on switch.

Setup creates directories and a private `.env` from [.env.example](.env.example) without replacing existing settings. Keep local overrides under `local/`.

- Set `CUDA_ARCHITECTURES` for the audio.cpp build (compute capability 8.6 becomes `86-real`; default `120-real`). This does not guarantee every backend supports your GPU. Set `PAUSE_FOR_GAMES=0` to disable game detection.
- To customize model paths and context limits, copy `services/llm/basalt/*.json` to `local/basalt/` and set `BASALT_CONFIG_DIR=local/basalt`. Retain the supplied aliases and filenames. Set `ROUTER_CONFIG=./local/router.yaml` for a private copy of [the routing table](services/inference/config.yaml).
- For a dedicated model disk, mount it at `models/` and set `REQUIRE_MODEL_MOUNT=1` before downloads. Ordinary directories use `0`.
- For LAN access configure wildcard DNS, `AI_DOMAIN`, site labels, `LAN_BIND` and the trusted `LAN_NETWORKS`. Copy `services/common/caddy/.env.example` to its sibling `.env`, set a zone-scoped Cloudflare DNS token, restrict permissions to the service account and enable `COMPOSE_PROFILES=lan`. See [network risks](SECURITY.md).
- Anyone who can reach Open WebUI has administrator access and shares the same chat history. Only allow trusted clients. With the LAN profile, `./idleforge start` sets `WEBUI_URL` to `https://<CHAT_SITE>.<AI_DOMAIN>` (default label `chat`).
- Dictation requires a desktop PulseAudio socket and a private `ai-dictation` runtime directory. Link the supplied [user unit](services/audio/dictation/ai-dictation.service) from the checkout with `systemctl --user link "$PWD/services/audio/dictation/ai-dictation.service"`, then `systemctl --user start ai-dictation`. Stop that unit before maintenance. Do not copy the unit away from the checkout.

## Models

Review [sources and terms](manifests/models.json) before downloading. Setup does not install weights. Building every image does fetch the restoration service's bundled models. The shared inventory is optional and can occupy hundreds of GB. The following downloads **all missing audio entries**, not just one voice:

```sh
./idleforge models list --category audio
./idleforge models download --missing --category audio
./idleforge models verify --category audio
```

Other categories: `visual`, `llm`. Existing files are not replaced. Restore entries marked `BACKUP REQUIRED` separately; size-only checks cannot detect corruption. Keep private graphs under `workflows/comfyui/`.

`./idleforge gaming` shows host matches, configured policy, running GPU backend, gaming drain duration and ComfyUI queue counts. Host predictions can differ from the manager's settings or process visibility. Wine/Proton blocks new GPU leases (HTTP 503 `gaming_active`). Admitted responses and queued ComfyUI jobs finish before unload. CPU speech stays available. After game exit the next GPU request loads on demand. Use the router or provided UIs; GPU backends no longer listen directly on the host.

Clients can call `GET /idleforge/status` on port 8080 or the optional LAN API host. `gpu.state` is `available`, `draining`, `blocked`, or `unknown` (manager unreachable). `gpu.available` describes admission, not model readiness. `cpu.available` checks CPU speech health independently. During gaming and drain, GPU requests return HTTP 503 with `error.code: gaming_active` and `Retry-After: 30` (seconds). Model discovery stays available.

There is no automatic drain timeout. If work is stuck, `./idleforge unload --force` immediately cancels **all running and queued GPU work** and releases the backend. Unsaved results are lost.

## Maintenance

`./idleforge update --check` fetches Git refs and lists incoming commits on the tracked branch. Review changes, back up state, then run `git pull --ff-only` on a clean tracking branch. `./idleforge update` rebuilds the checkout, **not** the latest upstream releases. After active jobs finish, run `./idleforge restart` and test actual inference. Stop optional services before disabling their profiles. To roll back, stop the stack, use the known-good revision, rebuild and restore compatible state if necessary.

## Recovery

Stop writers, including desktop services, then `./idleforge stop`. Use `./idleforge backup /mnt/backup/idleforge.tar.gz` with a new filename on encrypted storage outside the checkout. The archive includes secrets, application data, local configuration, workflows, projects, datasets, inputs and outputs. Add `--include-models` to retain weights, including those without download sources. Caches and logs are excluded. Check the command succeeded before restarting.

In a fresh checkout of the matching revision, mount any dedicated storage first. Allow space for unpacking. Run `./idleforge restore /mnt/backup/idleforge.tar.gz` **before** `./idleforge setup`; restore refuses existing state. Review restored user IDs, networking and mount settings, then run setup, diagnostics, model verification, build and start as above.

## License

Original project code is licensed under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY.md) for exceptions and [publication checks](docs/publication.md) for maintainer instructions.
