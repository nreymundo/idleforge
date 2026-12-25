# Third-party terms

The API uses the Debian FFmpeg executable for compressed audio. Preserve its packaging notices and comply with the [FFmpeg licensing terms](https://ffmpeg.org/legal.html) for the actual build if redistributing the image.

The API image installs FastAPI and PyYAML (MIT), Uvicorn and HTTPX (BSD-3-Clause), Pillow (MIT-CMU), and python-multipart (Apache-2.0). See the [dependency inventory](manifests/provenance.json); preserve package notices when redistributing images.

The CPU retrieval image uses FastAPI, Pydantic and ONNX Runtime (MIT), Uvicorn and NumPy (BSD-3-Clause), and Hugging Face Tokenizers (Apache-2.0). The [model inventory](manifests/models.json) pins Multilingual E5 Small (MIT) and the multilingual mMARCO cross-encoder (Apache-2.0) separately from the image.

The GPU lease proxy includes the Go runtime and standard library under the [Go BSD license](https://go.dev/LICENSE). The router image includes the license at `/usr/share/licenses/gpu-proxy/LICENSE`.

The [MIT License](LICENSE) covers original project code, not third-party code, models, graphs or assets. The [provenance inventory](manifests/provenance.json) links to the licenses of the upstream versions reviewed. Recheck it when upgrading.

The [HEISS integration patch](services/visual/heiss/lease.patch) modifies upstream routing and lease handling. Retain the [upstream MIT notice](services/visual/heiss/LICENSE.upstream) with copied portions.

The ComfyUI image includes [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux/blob/c2655d2970d810d8a3d71deed204cdf416b66132/LICENSE.txt) under Apache-2.0, with separate notices for bundled components. Idleforge limits the available detector wrappers, disables checkpoint downloads, and runs DWPose with CPU ONNX Runtime. Preserve the upstream license and component notices in the image's `custom_nodes/comfyui_controlnet_aux` directory. Annotator weights are installed separately and have their own terms.

The unmodified Open WebUI image is subject to the [Open WebUI License](https://github.com/open-webui/open-webui/blob/v0.14.3/LICENSE), including its branding requirements.

The assist images bundle PyTorch (BSD-3-Clause), transformers and flash-linear-attention (Apache-2.0), and llama.cpp (MIT). The d3-nano and Qwen2.5-Coder model weights are Apache-2.0; see the [model inventory](manifests/models.json).

The recipes build software locally. Before distributing images, review all included layers, bundled workflows, binaries and weights. In particular, comply with ComfyUI's GPL notice and corresponding-source requirements. Model references in the [inventory](manifests/models.json) do not grant rights to use or redistribute weights. Private workflow exports are excluded.
