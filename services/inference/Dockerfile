FROM python:3.13-slim AS base

FROM base AS manager
RUN pip install --no-cache-dir docker==7.2.0
COPY manager.py gaming.py /
ENTRYPOINT ["python", "-u", "/manager.py"]

FROM golang:1.26-alpine AS proxy
WORKDIR /src
COPY proxy.go gateway.go ./
RUN CGO_ENABLED=0 go build -o /gpu-proxy proxy.go gateway.go

FROM base AS router
RUN apt-get update && apt-get install -y --no-install-recommends socat && rm -rf /var/lib/apt/lists/*
# renovate: datasource=github-tags depName=mostlygeek/llama-swap
ARG LLAMA_SWAP_VERSION=285
ADD --checksum=sha256:2706b7be93cc235a2e78a166cef401bc019b1f8fd41d231e41fbd013acf2a38f https://github.com/mostlygeek/llama-swap/releases/download/v${LLAMA_SWAP_VERSION}/llama-swap_${LLAMA_SWAP_VERSION}_linux_amd64.tar.gz /tmp/swap.tar.gz
RUN tar -C /usr/local/bin -xzf /tmp/swap.tar.gz llama-swap && rm /tmp/swap.tar.gz
COPY lease.py /lease.py
COPY --from=proxy /gpu-proxy /gpu-proxy
COPY --from=proxy /usr/local/go/LICENSE /usr/share/licenses/gpu-proxy/LICENSE
USER 1000:1000
ENTRYPOINT ["/gpu-proxy", "gateway"]
