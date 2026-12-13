FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg sox libsox-fmt-all curl ca-certificates jq procps && rm -rf /var/lib/apt/lists/*
COPY generate-audio /usr/local/bin/generate-audio
RUN chmod 755 /usr/local/bin/generate-audio
USER 1000:1000
WORKDIR /inputs
CMD ["ffmpeg", "-version"]
