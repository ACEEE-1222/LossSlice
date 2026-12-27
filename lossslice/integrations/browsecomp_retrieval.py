"""Serve the frozen BrowseComp-Plus Qwen3-Embedding flat inner-product index."""

import argparse
import pickle
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)


class PlainEmbeddingIndex(pickle.Unpickler):
    """Read the released format, which contains NumPy arrays and primitive document IDs."""

    def find_class(self, module, name):
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return getattr(np, name)
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {
            "_reconstruct",
            "scalar",
        }:
            return getattr(np._core.multiarray, name)
        if module in {"numpy.core.numeric", "numpy._core.numeric"} and name == "_frombuffer":
            return np._core.numeric._frombuffer
        raise pickle.UnpicklingError(f"unexpected embedding index type {module}.{name}")


def load_index(directory, device):
    files = sorted(directory.glob("corpus.shard*_of_4.pkl"))
    if len(files) != 4:
        raise ValueError("expected four official index shards")
    parts, docids = [], []
    for path in files:
        with path.open("rb") as source:
            vectors, ids = PlainEmbeddingIndex(source).load()
        if (
            not isinstance(vectors, np.ndarray)
            or vectors.dtype not in (np.float16, np.float32)
            or vectors.shape != (len(ids), 4096)
            or not np.isfinite(vectors).all()
            or any(not isinstance(ident, str | int | np.integer) for ident in ids)
        ):
            raise ValueError(f"invalid embedding index shard {path.name}")
        parts.append(torch.as_tensor(vectors, device=device, dtype=torch.float32))
        docids.extend(str(ident) for ident in ids)
    if len(docids) != 100195 or len(set(docids)) != len(docids):
        raise ValueError("official index requires 100195 unique corpus IDs")
    return torch.cat(parts), docids


def serve(index, checkpoint, port):
    import uvicorn
    from fastapi import FastAPI
    from pydantic import BaseModel, Field
    from transformers import AutoModel, AutoTokenizer

    class SearchQuery(BaseModel):
        query: str = Field(min_length=1)
        top_k: int = Field(default=8, ge=1, le=100)

    torch.set_float32_matmul_precision("highest")
    matrix, ids = load_index(index, "cuda")
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, padding_side="left", local_files_only=True
    )
    model = AutoModel.from_pretrained(
        checkpoint, dtype=torch.float16, device_map={"": 0}, local_files_only=True
    ).eval()
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ready": True, "unique_indexed_docs": len(ids)}

    @app.post("/search")
    def search(query: SearchQuery):
        start = perf_counter()
        batch = tokenizer(
            QUERY_PREFIX + query.query, max_length=8192, truncation=True, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            hidden = model(**batch, use_cache=False).last_hidden_state[:, -1]
            vector = torch.nn.functional.normalize(hidden, dim=-1).float()
            scores, positions = torch.topk((vector @ matrix.T)[0], query.top_k)
        pairs = [
            {"docid": ids[position], "score": score}
            for position, score in zip(positions.tolist(), scores.tolist(), strict=True)
        ]
        return {"results": pairs, "elapsed_s": perf_counter() - start}

    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--port", default=31433, type=int)
    args = parser.parse_args()
    serve(args.index, args.checkpoint, args.port)


if __name__ == "__main__":
    main()
