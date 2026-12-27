"""Exhaustive GPU search over the pinned float32 Faiss IndexFlatIP release."""

import struct
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

FLAT_IP_HEADER = struct.Struct("<4siqqq?iQ")
LOAD_ROWS = 16384


def flat_ip_vectors(path: Path) -> np.memmap:
    """Map the official IndexFlatIP payload without copying the whole index into host RAM."""
    with path.open("rb") as stream:
        header = stream.read(FLAT_IP_HEADER.size)
    if len(header) != FLAT_IP_HEADER.size:
        raise ValueError("truncated Faiss IndexFlatIP header")
    magic, dims, rows, _, _, trained, metric, elements = FLAT_IP_HEADER.unpack(header)
    if (
        magic != b"IxFI"
        or not trained
        or metric != 0
        or rows <= 0
        or dims <= 0
        or elements != rows * dims
        or path.stat().st_size != FLAT_IP_HEADER.size + elements * 4
    ):
        raise ValueError("expected a trained, untransformed Faiss IndexFlatIP file")
    return np.memmap(path, dtype="<f4", mode="c", offset=FLAT_IP_HEADER.size, shape=(rows, dims))


def _shard_topk(scores: Tensor, count: int, start: int) -> tuple[Tensor, Tensor]:
    """Keep all scores above the cutoff and the first row IDs at the cutoff."""
    count = min(count, scores.shape[1])
    values, positions = scores.topk(count, dim=1)
    threshold = values[:, -1:]
    width = scores.shape[1]
    columns = torch.arange(width, dtype=torch.int32, device=scores.device)
    tied = torch.where(scores == threshold, columns, width)
    first_ties = tied.topk(count, dim=1, largest=False).values
    positions = torch.where(values > threshold, positions + start, -1)
    first_ties = torch.where(first_ties < width, first_ties + start, -1)
    return torch.cat((values, threshold.expand_as(values)), dim=1), torch.cat(
        (positions, first_ties), dim=1
    )


def _merge_scores(
    shards: list[tuple[np.ndarray, np.ndarray]], count: int
) -> tuple[np.ndarray, np.ndarray]:
    scores = np.concatenate([values for values, _ in shards], axis=1)
    positions = np.concatenate([ids for _, ids in shards], axis=1)
    result = np.empty((len(scores), count), dtype=np.int64)
    ranked = np.empty((len(scores), count), dtype=np.float32)
    for row, (values, ids) in enumerate(zip(scores, positions, strict=True)):
        valid = ids >= 0
        values, ids = values[valid], ids[valid]
        # Faiss keeps the lowest IDs at the cutoff, then emits tied scores in reverse ID order.
        chosen = np.lexsort((ids, -values))[:count]
        ids, values = ids[chosen], values[chosen]
        order = np.lexsort((-ids, -values))
        result[row] = ids[order]
        ranked[row] = values[order]
    return ranked, result


def _merge_topk(shards: list[tuple[np.ndarray, np.ndarray]], count: int) -> np.ndarray:
    return _merge_scores(shards, count)[1]


class GpuFlatIP:
    """Retain one disjoint row range per GPU and merge its exhaustive top-k."""

    def __init__(self, path: Path, devices: list[int]):
        vectors = self.vectors = flat_ip_vectors(path)
        self.ntotal, self.dimension = vectors.shape
        if not devices or len(set(devices)) != len(devices) or len(devices) > self.ntotal:
            raise ValueError("choose distinct GPU devices with at least one vector per device")
        torch.set_float32_matmul_precision("highest")
        self.shards = []
        self.max_vector_norm = 0.0
        for rank, device in enumerate(devices):
            start = self.ntotal * rank // len(devices)
            end = self.ntotal * (rank + 1) // len(devices)
            matrix = torch.empty(
                (end - start, self.dimension), dtype=torch.float32, device=f"cuda:{device}"
            )
            for lo in range(start, end, LOAD_ROWS):
                hi = min(lo + LOAD_ROWS, end)
                target = matrix[lo - start : hi - start]
                target.copy_(torch.from_numpy(vectors[lo:hi]))
                self.max_vector_norm = max(
                    self.max_vector_norm, torch.linalg.vector_norm(target, dim=1).max().item()
                )
            self.shards.append((start, matrix))

    def search(self, queries: Tensor, topn: int) -> np.ndarray:
        return self.search_scored(queries, topn)[1]

    @torch.inference_mode()
    def search_scored(self, queries: Tensor, topn: int) -> tuple[np.ndarray, np.ndarray]:
        if queries.ndim != 2 or queries.shape[1] != self.dimension:
            raise ValueError("query dimension differs from the frozen index")
        topn = min(topn, self.ntotal)
        batches = []
        for start, matrix in self.shards:
            queries_on_device = queries.to(device=matrix.device, dtype=torch.float32)
            scores = queries_on_device @ matrix.T
            batches.append(_shard_topk(scores, topn, start))
        return _merge_scores(
            [(values.cpu().numpy(), ids.cpu().numpy()) for values, ids in batches], topn
        )
