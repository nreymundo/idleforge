FROM python:3.13.18-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3 AS python-base

FROM python-base AS source
# renovate: datasource=github-tags depName=Comfy-Org/ComfyUI
ARG COMFYUI_VERSION=0.48.0
ADD https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/refs/tags/v${COMFYUI_VERSION} /tmp/comfyui.tar.gz
WORKDIR /opt/comfyui
RUN tar -xzf /tmp/comfyui.tar.gz --strip-components=1

FROM python-base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/comfyui \
    XDG_CACHE_HOME=/cache

WORKDIR /opt/comfyui

# The cu130 wheels supply the CUDA runtime, including Blackwell kernels.
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu130 \
        torch==2.11.0+cu130 torchvision==0.26.0+cu130 torchaudio==2.11.0+cu130

COPY --from=source /opt/comfyui/ /opt/comfyui/
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check

RUN groupadd --gid 1000 comfyui && \
    useradd --uid 1000 --gid 1000 --create-home comfyui && \
    install -d -o 1000 -g 1000 /models /user /input /output /cache /cache/temp

USER 1000:1000
EXPOSE 18188
CMD ["python", "main.py", "--listen", "127.0.0.1", "--port", "18188", "--disable-auto-launch", "--models-directory", "/models", "--user-directory", "/user", "--input-directory", "/input", "--output-directory", "/output", "--temp-directory", "/cache/temp"]
