# syntax=docker/dockerfile:1
FROM alpine:3.22 AS models
ADD https://raw.githubusercontent.com/Rikorose/DeepFilterNet/v0.5.6/models/DeepFilterNet3.zip /tmp/DeepFilterNet3.zip
RUN echo '49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2  /tmp/DeepFilterNet3.zip' | sha256sum -c -
ADD https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th /models/demucs/955717e8-8726e21a.th
RUN echo '8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4  /models/demucs/955717e8-8726e21a.th' | sha256sum -c -
RUN unzip -q /tmp/DeepFilterNet3.zip -d /models \
    && chmod -R a+rX /models

FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        'torch==2.5.1+cpu' 'torchaudio==2.5.1+cpu' \
    && python -m pip install --no-cache-dir 'numpy==1.26.4' 'demucs==4.1.0' 'deepfilternet==0.5.6' \
    && python -m pip install --no-cache-dir --no-deps \
        'silero-vad==5.1.2'
COPY --from=models /models /opt/models
COPY restore.py /opt/restore.py
USER 1000:1000
WORKDIR /inputs
ENTRYPOINT ["python", "/opt/restore.py"]
CMD ["--help"]
