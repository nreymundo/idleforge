# syntax=docker/dockerfile:1
# renovate: datasource=github-tags depName=ggml-org/llama.cpp
ARG LLAMA_CPP_BUILD=b10103

FROM ghcr.io/ggml-org/llama.cpp:server-${LLAMA_CPP_BUILD} AS cpu
USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
# renovate: datasource=github-tags depName=mostlygeek/llama-swap
ARG LLAMA_SWAP_VERSION=285
ADD --checksum=sha256:2706b7be93cc235a2e78a166cef401bc019b1f8fd41d231e41fbd013acf2a38f https://github.com/mostlygeek/llama-swap/releases/download/v${LLAMA_SWAP_VERSION}/llama-swap_${LLAMA_SWAP_VERSION}_linux_amd64.tar.gz /tmp/swap.tar.gz
RUN tar -C /usr/local/bin -xzf /tmp/swap.tar.gz llama-swap && rm /tmp/swap.tar.gz
USER 1000:1000
ENV LLAMA_ARG_HOST=127.0.0.1
ENTRYPOINT ["llama-swap", "-config", "/swap.yaml", "-listen", "127.0.0.1:18086"]

FROM ghcr.io/ggml-org/llama.cpp:server-cuda13-${LLAMA_CPP_BUILD} AS gpu
USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
USER 1000:1000
ENV LLAMA_ARG_HOST=127.0.0.1
