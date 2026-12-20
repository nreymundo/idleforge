import base64
import logging
import os
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer

Text = Annotated[str, Field(max_length=8192, pattern=r"\S")]
Texts = Annotated[list[Text], Field(min_length=1, max_length=64)]
BATCH_SIZE = 8


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    model: Literal["embed"]
    input: Text | Texts
    input_type: Literal["query", "passage"] = "query"
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: Literal[384] = 384


class RerankRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    model: Literal["rerank"]
    query: Text
    documents: Texts
    top_n: int | None = Field(default=None, ge=1, le=64)
    return_documents: bool = False


app = FastAPI()
models: dict[str, tuple[Tokenizer, ort.InferenceSession]] = {}
inference_lock = Lock()


def load_models():
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, int(os.getenv("RETRIEVAL_THREADS", "4")))
    options.inter_op_num_threads = 1
    for pool in ("intra_op", "inter_op"):
        options.add_session_config_entry(f"session.{pool}.allow_spinning", "0")

    for name in ("embed", "rerank"):
        folder = Path("/models") / name
        weights = folder / "model.onnx"
        vocab = folder / "tokenizer.json"
        if not weights.is_file() or not vocab.is_file():
            continue
        try:
            tokenizer = Tokenizer.from_file(str(vocab))
            tokenizer.enable_truncation(max_length=512)
            tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
            session = ort.InferenceSession(
                str(weights), options, providers=["CPUExecutionProvider"]
            )
            models[name] = tokenizer, session
        except Exception:
            logging.exception("Failed to load %s", name)


load_models()


@app.get("/health")
async def health():
    return {"models": list(models)}


def infer(model: str, inputs: list[str] | list[tuple[str, str]]):
    if model not in models:
        raise HTTPException(503, f"Model {model} is not loaded")
    tokenizer, session = models[model]
    outputs = []
    tokens = 0
    with inference_lock:
        for start in range(0, len(inputs), BATCH_SIZE):
            batch = tokenizer.encode_batch(inputs[start:start + BATCH_SIZE])
            mask = np.asarray([item.attention_mask for item in batch], dtype=np.int64)
            tokens += int(mask.sum())
            arrays = {
                "input_ids": np.asarray([item.ids for item in batch], dtype=np.int64),
                "attention_mask": mask,
                "token_type_ids": np.asarray([item.type_ids for item in batch], dtype=np.int64),
            }
            feed = {node.name: arrays[node.name] for node in session.get_inputs()}
            output = session.run([session.get_outputs()[0].name], feed)[0]
            if model == "embed":
                weights = mask.astype(np.float32)[..., None]
                pooled = (output * weights).sum(axis=1) / weights.sum(axis=1)
                norm = np.linalg.norm(pooled, axis=1, keepdims=True)
                outputs.append(pooled / np.maximum(norm, 1e-12))
            else:
                logits = output.reshape(len(batch)).astype(np.float64)
                outputs.append(np.exp(-np.logaddexp(0, -logits)))
    return np.concatenate(outputs), tokens


@app.post("/v1/embeddings")
def embeddings(request: EmbeddingRequest):
    texts = [request.input] if isinstance(request.input, str) else request.input
    inputs = [
        text if text.startswith(("query:", "passage:")) else f"{request.input_type}: {text}"
        for text in texts
    ]
    vectors, tokens = infer(request.model, inputs)
    data = []
    for index, vector in enumerate(vectors):
        if request.encoding_format == "base64":
            value = base64.b64encode(vector.astype("<f4").tobytes()).decode("ascii")
        else:
            value = vector.tolist()
        data.append({"object": "embedding", "index": index, "embedding": value})
    return {
        "object": "list",
        "model": request.model,
        "data": data,
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }


@app.post("/v1/rerank")
def rerank(request: RerankRequest):
    pairs = [(request.query, doc) for doc in request.documents]
    scores, _ = infer(request.model, pairs)
    indices = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    results = []
    for index in indices[:request.top_n]:
        result = {"index": index, "relevance_score": float(scores[index])}
        if request.return_documents:
            result["document"] = {"text": request.documents[index]}
        results.append(result)
    return {"results": results}
