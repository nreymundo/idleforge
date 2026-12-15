# Idleforge

Read `README.md` for setup and `SECURITY.md` before changing networking, mounts or host access. Use the root `./idleforge` CLI and Docker Compose. Keep host tooling in Python's standard library. Bind-mount persistent state from the checkout and share compatible models read-only.

## Operating boundaries

- Treat the checkout as a live workstation. Other checkouts share Docker image tags, ports and backend names. Do not rebuild, restart, deploy or interrupt active jobs unless requested.
- Keep CPU speech available independently. Route GPU work through llama-swap and the inference manager; preserve one GPU lease at a time, queue draining and the configurable Wine/Proton guard. Do not start competing GPU backends manually.
- Keep localhost the default. LAN exposure and desktop dictation are opt-in. The manager's Docker socket grants host-level control; never expose it to other services or untrusted CI jobs.
- Use relative paths and configurable hardware settings. Put safe defaults in `.env.example`, machine overrides in `local/` or private `.env` files. Never print secrets or commit real hostnames, tokens or personal paths.

## Workspace layout

- `services/`: Dockerfiles, Compose definitions and configuration by category and application.
- `models/`: Shared weights for LLMs, image/video, audio, embeddings and rerankers.
- `data/`: Persistent state per application, including databases, chat history and native model stores.
- `cache/`: Files that tools can download or regenerate.
- `inputs/`: Original images, videos, audio and documents. Preserve originals.
- `outputs/`: Generated images, videos, audio and text.
- `workflows/`: Private ComfyUI graphs, prompts and pipelines. Review metadata, input selections and rights before publishing sanitized copies.
- `datasets/`: Training and evaluation data. Keep raw originals separate from processed copies.
- `projects/`: One folder per custom project or experiment.
- `scripts/`: Shared setup, maintenance and automation scripts.
- `manifests/`: Model recovery metadata and third-party provenance, not model files.
- `tmp/`: Scratch space. Do not assume existing files or nested repositories are disposable.

## Adding a model

1. Run `./idleforge models list` to check for existing weights and shared dependencies. Confirm the upstream license, access requirements, backend support, quantization, disk space and VRAM needs before selecting files.
2. Add one entry per required file (including shards, encoders and adapters) to `manifests/models.json`. Use a unique `path` relative to `models/` under `llm/`, `visual/` or `audio/`. Record exact `bytes`, `license`, a credential-free HTTPS `url` pinned to a revision and a trusted `sha256`. If recovery is not reproducible, record the source and a `backup` reason instead of guessing. For conversions, preserve the recipe and source revision.
3. Wire the model into its backend. For Basalt, align the JSON preset, `CONFIGS` in `services/inference/manager.py`, and the alias and GPU group in `services/inference/config.yaml`. For audio.cpp, check the ASR or TTS configuration and CPU/GPU routing. For ComfyUI, match the loader's subdirectory and filename; keep live graphs private. Reuse read-only mounts and update `./idleforge setup` if new directories are required.
4. Validate with `./idleforge models list --category <category>` and `./idleforge audit`. Only download with authorization: `./idleforge models download --missing --category <category>` fetches **every** missing downloadable file in that category, not just the new model. Never use it for a single-file request unless the scope matches.
5. Check the installed files against their sizes and hashes with `./idleforge models verify --category <category>`. Report unrelated missing entries separately and distinguish size-only checks from verified hashes. When authorized, run a small inference through the normal route, check the output and GPU release or switching, and report any untested steps. Commit only reviewed metadata, configuration and recipes, never weights or generated samples.

## Updates and recovery

- Follow the Renovate annotations in service Dockerfiles. Use one version argument per GitHub application, consumed directly by its download or build. Keep model checksums separate. Update `manifests/provenance.json` and notices when dependencies change.
- `./idleforge update --check` checks the tracked Git branch. `./idleforge update` rebuilds checked-out versions; it does not pull or deploy. Review changes before rebuilding.
- Use `./idleforge models list` to inspect recovery sources. Never download weights implicitly. Respect mount guards, preserve existing files and back up entries marked `BACKUP REQUIRED` separately or with `--include-models`.
- Stop all writers before backup. Archives contain unencrypted secrets. Restore only into a fresh checkout, before `./idleforge setup`. Never delete volumes, inputs or state as a troubleshooting shortcut.

## Verification and publication

- NEVER commit test code. Use temporary checks to validate changes, then delete any generated test files, fixtures and validation scripts before handing off or committing.

- When changing client-facing API behavior, update `docs/media-api-spec.md` and the agent skill at `docs/skills/idleforge/SKILL.md` together. Keep the skill self-contained and use discovery instead of a fixed model inventory.

- Run `./idleforge audit` before publication and review the staged files against `docs/publication.md`. Never force-add ignored runtime data. Preserve upstream licenses and distinguish project code from models and built images.
- For Compose changes run `docker compose --profile '*' config -q`. CI runs static checks and Trivy, not builds or runtime tests. Test setup and restore in a fresh directory, not against live data.
- Distinguish configuration validation, image builds, service health and actual inference in reports. When authorized, test affected modalities and GPU switching; a model listing alone does not verify inference.
