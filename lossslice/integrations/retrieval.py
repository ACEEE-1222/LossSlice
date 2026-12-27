"""GPU shortlisting and exact reranking of an OpenResearcher FlatIP release."""

import argparse
import json
import re
import struct
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import torch

QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)
FRONT_MATTER = re.compile(
    r"---\s*(?:title:\s*(?P<title>.+?)\s*)?(?:author:\s*.*?)?(?:date:\s*.*?)?"
    r"---\s*(?P<content>.*?)(?=---|$)",
    re.DOTALL,
)


def flat_vectors(path: Path) -> np.memmap:
    """Map a flat inner-product index without allocating a second host copy."""
    with path.open("rb") as stream:
        marker, dim, rows = struct.unpack("<4siq", stream.read(16))
        stream.seek(37)
        (elements,) = struct.unpack("<Q", stream.read(8))
    if (
        marker != b"IxFI"
        or min(dim, rows) <= 0
        or elements != dim * rows
        or path.stat().st_size != 45 + 4 * elements
    ):
        raise ValueError("expected a Faiss IndexFlatIP with contiguous float32 vectors")
    return np.memmap(path, dtype="<f4", mode="r", offset=45, shape=(rows, dim))


class Reranker:
    """Use a prefix embedding for candidates and the complete vector for final scoring."""

    def __init__(
        self,
        vectors: np.ndarray,
        dimension: int,
        shortlist: int,
        device: torch.device,
    ) -> None:
        self.vectors = vectors
        self.shortlist = min(shortlist, len(vectors))
        self.device = device
        self.preview = torch.empty((len(vectors), dimension), device=device, dtype=torch.float16)
        for pos in range(0, len(vectors), 32768):
            stop = min(pos + 32768, len(vectors))
            part = np.array(vectors[pos:stop, :dimension], copy=True, order="C")
            unit = torch.nn.functional.normalize(torch.from_numpy(part).to(device), dim=-1)
            self.preview[pos:stop].copy_(unit)

    @torch.inference_mode()
    def search(self, query: np.ndarray, count: int) -> tuple[np.ndarray, float, float]:
        start = perf_counter()
        vector = torch.from_numpy(query[: self.preview.shape[1]].copy()).to(self.device).half()
        similarity = self.preview @ vector
        positions = torch.topk(similarity, self.shortlist, sorted=False).indices.cpu().numpy()
        short_s = perf_counter() - start
        start = perf_counter()
        # Sort physical offsets before reading mmap to improve page locality.
        positions.sort()
        scores = self.vectors[positions] @ query
        order = np.lexsort((positions, -scores))[:count]
        return positions[order], short_s, perf_counter() - start


def parse_document(docid: str, text: str) -> tuple[str, str]:
    match = FRONT_MATTER.search(text)
    if match:
        return (match["title"] or f"Doc {docid}").strip(), match["content"].strip()
    return f"Doc {docid}", text.strip()


def excerpt(query: str, body: str) -> str:
    terms = set(re.findall(r"\w+", query.casefold())) - {"and", "the", "what", "who", "where"}
    relevant = next(
        (word.start() for word in re.finditer(r"\w+", body.casefold()) if word[0] in terms), 0
    )
    start = max(0, relevant - 192)
    return body[start : start + 1200]


def serve(args: argparse.Namespace) -> None:
    import duckdb
    import uvicorn
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
    from transformers import AutoModel, AutoTokenizer

    class Search(BaseModel):
        query: str = Field(min_length=1)
        topn: int = Field(default=10, ge=1, le=100)

    class Fetch(BaseModel):
        url: str = Field(min_length=1)

    vectors = flat_vectors(args.index)
    with args.ids.open() as source:
        ids = [json.loads(line) for line in source]
    if len(vectors) != len(ids):
        raise ValueError("index and document list disagree")
    if not 0 < args.dimensions <= vectors.shape[1] or args.shortlist < 100:
        raise ValueError("invalid shortlist configuration")
    begin = perf_counter()
    device = torch.device("cuda")
    index = Reranker(vectors, args.dimensions, args.shortlist, device)
    tokenizer = AutoTokenizer.from_pretrained(
        args.encoder, padding_side="left", local_files_only=True
    )
    model = AutoModel.from_pretrained(
        args.encoder, dtype=torch.bfloat16, device_map={"": device}, local_files_only=True
    ).eval()
    print(
        json.dumps(
            {
                "index_load_s": perf_counter() - begin,
                "vectors": len(vectors),
                "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
        ),
        flush=True,
    )
    lock = Lock()
    app = FastAPI()

    @app.get("/")
    def ready() -> dict:
        return {
            "ready": True,
            "vectors": len(vectors),
            "shortlist": args.shortlist,
            "preview_dimensions": args.dimensions,
        }

    @app.post("/search")
    def search(req: Search) -> dict:
        tick = perf_counter()
        with lock, torch.inference_mode():
            inputs = tokenizer(
                QUERY_PREFIX + req.query, return_tensors="pt", truncation=True, max_length=8192
            ).to(device)
            last = model(**inputs, use_cache=False).last_hidden_state[0, -1]
            query = torch.nn.functional.normalize(last, dim=-1).float().cpu().numpy()
            encode = perf_counter() - tick
            positions, shortlist_s, rerank_s = index.search(query, req.topn)
        retrieved = [ids[i] for i in positions]
        with duckdb.connect(str(args.corpus), read_only=True) as con:
            rows = con.execute(
                "SELECT docid,url,text FROM documents WHERE docid IN (SELECT unnest(?))",
                [retrieved],
            ).fetchall()
        documents = {id_: (url, text) for id_, url, text in rows}
        results = []
        for id_ in retrieved:
            url, raw = documents.get(id_, ("", ""))
            if url and raw:
                title, body = parse_document(id_, raw)
                results.append({"url": url, "title": title, "summary": excerpt(req.query, body)})
        return {
            "results": results,
            "timing": {
                "encode_s": encode,
                "shortlist_s": shortlist_s,
                "rerank_s": rerank_s,
                "wall_s": perf_counter() - tick,
            },
        }

    @app.post("/get_content")
    def fetch(req: Fetch) -> dict:
        with duckdb.connect(str(args.corpus), read_only=True) as con:
            row = con.execute(
                "SELECT docid,text FROM documents WHERE url=? ORDER BY docid LIMIT 1", [req.url]
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="URL absent from frozen corpus")
        title, body = parse_document(*row)
        return {"title": title, "content": body}

    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("index", "ids", "corpus", "encoder"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--port", type=int, default=31438)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--dimensions", type=int, default=1024)
    parser.add_argument("--shortlist", type=int, default=4096)
    serve(parser.parse_args())


if __name__ == "__main__":
    main()
