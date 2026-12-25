# Idleforge

Run chat, image, video and audio models on one Linux workstation. GPU backends take turns. CPU speech stays available while you play.

[Chat](http://127.0.0.1:3000) · [HEISS](http://127.0.0.1:7803) · [Router](http://127.0.0.1:8080) · [API](docs/media-api-spec.md) · [Agent skill](docs/skills/idleforge/SKILL.md) · [Image workflows](docs/image-workflows.md)

## Reference hardware

- **CPU:** AMD Ryzen 9 9950X3D (16 cores, 32 threads)
- **GPU:** NVIDIA GeForce RTX 5090 (32 GB VRAM, compute capability 12.0)
- **RAM:** 128 GB
- **Storage:** 2 TB NVMe SSD (ext4)

## Quick start

- x86-64 Linux, Python 3.11+, local Docker Engine and Compose with `include` and `--wait`.
- NVIDIA Container Toolkit and a CUDA 13.2-compatible driver.
- One checkout per host. The manager controls Docker. Read [Security](SECURITY.md).

```sh
./idleforge setup
nvidia-smi --query-gpu=name,compute_cap --format=csv
# Edit .env for your GPU and storage. Compute capability 8.6 means CUDA_ARCHITECTURES=86-real.
./idleforge doctor
./idleforge build
./idleforge start
./idleforge status
```

## Models

The CPU retrieval service keeps multilingual embeddings and reranking available without a GPU lease. The `llm` inventory includes both INT8 models and their tokenizers. After installing those files, restart `retrieval` if it was already running. A healthy service can have missing weights. Check `GET /idleforge/v1/backends` for loaded models. Set `RETRIEVAL_THREADS` in `.env` to change the four-thread default. The worker processes one request at a time.

Two assist models share the GPU lease with Qwen4: `d3-nano` (typed decisions, alias `decide`) and `qwen25-coder-fim` (code fill-in-middle, alias `autocomplete`). Both fall back to CPU-only llama-swap instances on ports 18085/18086 when the GPU is busy, gaming, or low on VRAM. The CPU workers (`d3-cpu`, `fim-cpu`) start by default and lazy-load models on first request.

Setup doesn't download weights. Check [licenses and file sizes](manifests/models.json) first. For a dedicated `models/` disk, set `REQUIRE_MODEL_MOUNT=1` before downloading.

```sh
./idleforge models list --category audio
./idleforge models download --missing --category audio
./idleforge models verify --category audio
```

`--missing` downloads **every missing downloadable file** in the category (`audio`, `visual` or `llm`). Restore `BACKUP REQUIRED` files separately.

## Configuration

Open WebUI defaults to `qwen4` for new chats unless a personal selection overrides it. It indexes new documents in embedded Chroma under `data/open-webui/vector_db` and uses Idleforge's `embed` and `rerank` models for hybrid retrieval, including web search results. Install both models before indexing. Reindex files added while retrieval was disabled.

- Edit [`.env`](.env.example). Keep custom [routing](services/inference/config.yaml) and [Basalt presets](services/llm/basalt) in `local/`. Set `ROUTER_CONFIG` and `BASALT_CONFIG_DIR` accordingly.
- `./idleforge gaming` shows why GPU requests are blocked. Wine/Proton lets queued work finish. `./idleforge unload --force` **discards active and queued GPU work**.
- Keep Open WebUI on trusted networks only. It has no login. Set `IDLEFORGE_API_KEYS` before enabling LAN access. API keys don't protect the UIs.

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY.md) · [Publication checks](docs/publication.md)
