FROM python:3.13.18-slim-bookworm@sha256:e7eb637a371cde6969075753238611dfda78dc9eeea4b5790708ebf4f1addee7 AS python-base

FROM python-base AS source
# renovate: datasource=github-tags depName=Comfy-Org/ComfyUI
ARG COMFYUI_VERSION=0.49.3
ADD https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/refs/tags/v${COMFYUI_VERSION} /tmp/comfyui.tar.gz
WORKDIR /opt/comfyui
RUN tar -xzf /tmp/comfyui.tar.gz --strip-components=1

ADD --checksum=sha256:7b1e2baed0fb258393b1edd622c9cf3bd30f4dcccd88d283fcaafca552c0e256 https://codeload.github.com/Fannovel16/comfyui_controlnet_aux/tar.gz/c2655d2970d810d8a3d71deed204cdf416b66132 /tmp/controlnet-aux.tar.gz
WORKDIR /opt/comfyui/custom_nodes/comfyui_controlnet_aux
RUN tar -xzf /tmp/controlnet-aux.tar.gz --strip-components=1 && \
    rm -rf examples tests && \
    find node_wrappers -maxdepth 1 -type f -name '*.py' ! -name '__init__.py' \
        ! -name depth_anything_v2.py ! -name dwpose.py ! -name lineart.py ! -name hed.py -delete

# Idleforge provisions checkpoints before startup; never try to write to the model mount.
# Allow DWPose to select CPU ONNX Runtime instead of OpenCV's ONNX importer.
RUN sed -i \
        -e '/^def custom_hf_download(/,/^    return model_path$/ {' \
        -e '/^    if not os.path.exists(model_path):$/,/^    print(f"model_path is/ c\    if not os.path.isfile(model_path):\n        raise FileNotFoundError(f"Missing ControlNet annotator weights: {model_path}")' \
        -e '}' src/custom_controlnet_aux/util.py && \
    sed -i 's/ort_providers = list(filter(lambda x : x != "CPUExecutionProvider", get_ort_providers()))/ort_providers = get_ort_providers()/' src/custom_controlnet_aux/dwpose/util.py

FROM python-base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/comfyui \
    XDG_CACHE_HOME=/cache \
    HF_HUB_OFFLINE=1 \
    AUX_ANNOTATOR_CKPTS_PATH=/models/annotators \
    AUX_ORT_PROVIDERS=CPUExecutionProvider

WORKDIR /opt/comfyui

# The cu130 wheels supply the CUDA runtime, including Blackwell kernels.
# ComfyUI no longer imports torchaudio (audio moved to PyAV), so it is not installed.
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu130 \
        torch==2.14.1+cu130 torchvision==0.29.1+cu130

COPY --from=source /opt/comfyui/ /opt/comfyui/
# DWPose uses CPU ONNX Runtime independently of ComfyUI's CUDA stack.
RUN python -m pip install --no-cache-dir -r requirements.txt \
        opencv-python-headless==4.14.0.94 onnxruntime==1.32.0 \
        scikit-image==0.26.0 matplotlib==3.11.2 && python -m pip check

# Triton (used by torch 2.14 eager kernels) JIT-compiles its driver stub on first use.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && \
    rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 1000 comfyui && \
    useradd --uid 1000 --gid 1000 --create-home comfyui && \
    install -d -o 1000 -g 1000 /models /user /input /output /cache /cache/temp

USER 1000:1000
EXPOSE 18188
CMD ["python", "main.py", "--listen", "127.0.0.1", "--port", "18188", "--disable-auto-launch", "--models-directory", "/models", "--user-directory", "/user", "--input-directory", "/input", "--output-directory", "/output", "--temp-directory", "/cache/temp"]
