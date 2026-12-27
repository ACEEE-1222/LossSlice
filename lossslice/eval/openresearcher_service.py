"""Batch browser requests and serve OpenResearcher documents over HTTP."""

import asyncio
import re
from contextlib import asynccontextmanager
from pathlib import Path

import duckdb
import torch
from anyio import CapacityLimiter, create_task_group
from anyio.to_thread import current_default_thread_limiter, run_sync
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

FRONT_MATTER = re.compile(
    r"---\s*(?:title:\s*(?P<title>.+?)\s*)?(?:author:\s*.*?\s*)?(?:date:\s*.*?\s*)?"
    r"---\s*(?P<content>.*?)(?=---|$)",
    re.DOTALL,
)
UNINFORMATIVE_WORDS = {"and", "the", "what", "who", "where"}


class Search(BaseModel):
    query: str = Field(min_length=1)
    topn: int = Field(default=10, ge=1, le=100)
    audit: bool = False


class Fetch(BaseModel):
    url: str = Field(min_length=1)


def _parse(docid: str, text: str) -> tuple[str, str]:
    match = FRONT_MATTER.search(text)
    if match:
        return (match["title"] or f"Doc {docid}").strip(), (match["content"] or "").strip()
    return f"Doc {docid}", text.strip()


def _excerpt(query: str, body: str) -> str:
    words = set(re.findall(r"\w+", query.casefold())) - UNINFORMATIVE_WORDS
    for match in re.finditer(r"\w+", body.casefold()):
        if match[0] in words:
            start = max(0, match.start() - 192)
            return body[start : start + 1200]
    return body[:1200]


class Documents:
    def __init__(self, path: Path):
        self.path = path

    def search_results(self, indexed_hits, queries):
        docids = sorted({docid for hits in indexed_hits for docid in hits})
        placeholders = ",".join("?" for _ in docids)
        with duckdb.connect(str(self.path), read_only=True, config={"threads": 4}) as connection:
            records = connection.execute(
                f"SELECT docid,url,text FROM documents WHERE docid IN ({placeholders})",
                docids,
            ).fetchall()
        by_id = {docid: (url, text) for docid, url, text in records}
        outputs = []
        for request, hits in zip(queries, indexed_hits, strict=True):
            snippets, included = [], []
            for docid in hits:
                url, text = by_id.get(docid, (None, None))
                if not url or not text:
                    continue
                title, body = _parse(docid, text)
                snippets.append(
                    {
                        "url": url,
                        "title": title,
                        "summary": _excerpt(request.query, body),
                    }
                )
                included.append(docid)
            response = {"results": snippets}
            if request.audit:
                response["docids"] = included
            outputs.append(response)
        return outputs

    def fetch(self, url: str):
        with duckdb.connect(str(self.path), read_only=True, config={"threads": 4}) as connection:
            row = connection.execute(
                "SELECT docid,text FROM documents WHERE url = ? ORDER BY docid LIMIT 1",
                [url],
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="URL not found in the frozen corpus")
        title, content = _parse(*row)
        return {"title": title, "content": content}


class SearchBatches:
    def __init__(self, encoder, index, docids, documents, width, delay, verifier=None):
        self.encoder = encoder
        self.index = index
        self.docids = docids
        self.documents = documents
        self.verifier = verifier
        self.width = width
        self.delay = delay
        self.pending = asyncio.Queue()
        self.limiter = CapacityLimiter(1)
        self.document_limiter = CapacityLimiter(3)

    async def search(self, request):
        response = asyncio.get_running_loop().create_future()
        self.pending.put_nowait((request, response))
        return await response

    def find_hits(self, requests):
        queries = [request.query for request in requests]
        count = max(request.topn for request in requests)
        if self.verifier is None:
            ranks = self.index.search(self.encoder.encode(queries), count)
        else:
            ranks = self.verifier.search(queries, count)
        return [
            [self.docids[i] for i in positions[: request.topn] if i >= 0]
            for request, positions in zip(requests, ranks, strict=True)
        ]

    @staticmethod
    def fail(group, error):
        for _, future in group:
            if not future.done():
                future.set_exception(error)

    async def render(self, hits, group):
        try:
            results = await run_sync(
                self.documents.search_results,
                hits,
                [request for request, _ in group],
                limiter=self.document_limiter,
            )
        except Exception as error:
            self.fail(group, error)
            return
        for result, (_, future) in zip(results, group, strict=True):
            if not future.done():
                future.set_result(result)

    async def run(self, tasks):
        loop = asyncio.get_running_loop()
        while True:
            group = [await self.pending.get()]
            deadline = loop.time() + self.delay
            while len(group) < self.width:
                try:
                    group.append(self.pending.get_nowait())
                except asyncio.QueueEmpty:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        break
                    try:
                        group.append(await asyncio.wait_for(self.pending.get(), remaining))
                    except TimeoutError:
                        break
            group = [(request, fut) for request, fut in group if not fut.cancelled()]
            if not group:
                continue
            try:
                hits = await run_sync(
                    self.find_hits, [request for request, _ in group], limiter=self.limiter
                )
            except Exception as error:
                self.fail(group, error)
                continue
            tasks.start_soon(self.render, hits, group)


def create_service(args, ids, index, encoder, verifier):
    documents = Documents(args.corpus)
    batcher = SearchBatches(encoder, index, ids, documents, args.batch, args.window, verifier)

    @asynccontextmanager
    async def lifespan(app):
        limiter = current_default_thread_limiter()
        previous = limiter.total_tokens
        limiter.total_tokens = 8
        try:
            async with create_task_group() as tasks:
                tasks.start_soon(batcher.run, tasks)
                try:
                    yield
                finally:
                    tasks.cancel_scope.cancel()
        finally:
            limiter.total_tokens = previous
            if verifier is not None:
                verifier.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/")
    async def health():
        return {
            "ready": True,
            "vectors": index.ntotal,
            "encoder_dtype": str(torch.bfloat16),
            "exact_search_batch_width": args.batch,
            "retrieval_backend": "cpu-faiss" if args.cpu_index else "cuda-fp32",
            "reference_checked": verifier is not None,
        }

    @app.post("/search")
    async def search(request: Search):
        return await batcher.search(request)

    @app.post("/get_content")
    def fetch(request: Fetch):
        return documents.fetch(request.url)

    return app
