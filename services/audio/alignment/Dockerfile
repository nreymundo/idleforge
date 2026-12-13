FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir --only-binary=:all: numpy==2.2.6 sherpa-onnx==1.12.28
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY align.py download_models.py /app/
USER 1000:1000
ENTRYPOINT ["python", "/app/align.py"]
