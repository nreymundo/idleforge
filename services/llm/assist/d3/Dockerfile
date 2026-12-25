# syntax=docker/dockerfile:1
FROM python:3.13-slim AS cpu
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
# renovate: datasource=github-tags depName=mostlygeek/llama-swap
ARG LLAMA_SWAP_VERSION=285
ADD --checksum=sha256:2706b7be93cc235a2e78a166cef401bc019b1f8fd41d231e41fbd013acf2a38f https://github.com/mostlygeek/llama-swap/releases/download/v${LLAMA_SWAP_VERSION}/llama-swap_${LLAMA_SWAP_VERSION}_linux_amd64.tar.gz /tmp/swap.tar.gz
RUN tar -C /usr/local/bin -xzf /tmp/swap.tar.gz llama-swap && rm /tmp/swap.tar.gz
RUN pip install --no-cache-dir torch==2.9.1 torchvision==0.24.1 && \
    pip install --no-cache-dir transformers==5.17.0 accelerate einops opencv-python-headless pillow
USER 1000:1000
ENTRYPOINT ["llama-swap", "-config", "/swap.yaml", "-listen", "127.0.0.1:18085"]

FROM nvidia/cuda:13.2.1-devel-ubuntu24.04 AS gpu
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv gcc python3-dev curl libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir torch==2.9.1 torchvision==0.24.1 && \
    pip install --no-cache-dir transformers==5.17.0 accelerate einops opencv-python-headless pillow flash-linear-attention==0.5.2
ENV TRITON_CACHE_DIR=/tmp/triton TMPDIR=/tmp
USER 1000:1000
ENTRYPOINT ["python", "/models/d3_server.py"]
