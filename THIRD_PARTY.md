# Third-party terms

The GPU lease proxy includes the Go runtime and standard library under the [Go BSD license](https://go.dev/LICENSE). The router image includes the license at `/usr/share/licenses/gpu-proxy/LICENSE`.

The [MIT License](LICENSE) covers original project code, not third-party code, models, graphs or assets. The [provenance inventory](manifests/provenance.json) links to the licenses of the upstream versions reviewed. Recheck it when upgrading.

The [HEISS integration patch](services/visual/heiss/lease.patch) modifies upstream routing and lease handling. Retain the [upstream MIT notice](services/visual/heiss/LICENSE.upstream) with copied portions.

The unmodified Open WebUI image is subject to the [Open WebUI License](https://github.com/open-webui/open-webui/blob/v0.14.0/LICENSE), including its branding requirements.

The recipes build software locally. Before distributing images, review all included layers, bundled workflows, binaries and weights. In particular, comply with ComfyUI's GPL notice and corresponding-source requirements. Model references in the [inventory](manifests/models.json) do not grant rights to use or redistribute weights. Private workflow exports are excluded.
