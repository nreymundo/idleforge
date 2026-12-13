FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl pulseaudio-utils python3 && rm -rf /var/lib/apt/lists/*
COPY dictation.py /app/dictation.py
USER 1000:1000
ENTRYPOINT ["python3", "-u", "/app/dictation.py"]
