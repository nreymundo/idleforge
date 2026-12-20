FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 RETRIEVAL_THREADS=4
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py .
USER 1000:1000
CMD ["uvicorn", "server:app", "--host", "127.0.0.1", "--port", "18192", "--no-proxy-headers", "--no-access-log"]
