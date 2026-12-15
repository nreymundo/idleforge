FROM python:3.14-slim
WORKDIR /app/services/interfaces/api
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py ./
USER 1000:1000
ENTRYPOINT ["uvicorn", "server:app", "--host", "127.0.0.1", "--port", "18191", "--no-proxy-headers", "--no-access-log"]
