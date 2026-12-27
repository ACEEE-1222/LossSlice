"""Verify the GPU-query shortlist against canonical CPU Qwen embeddings."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np
import torch

from .openresearcher_flat_gpu import GpuFlatIP


class VerifiedRank:
    """Use an inner-product bound to certify that the shortlist contains the exact result."""

    def __init__(self, path: Path, index: GpuFlatIP, gpu_encoder, reference_encoder):
        self.path = path
        self.index = index
        self.gpu_encoder = gpu_encoder
        self.reference_encoder = reference_encoder
        self.reference_workers = ThreadPoolExecutor(max_workers=8)
        self.exhaustive_cpu = None

    def close(self) -> None:
        self.reference_workers.shutdown()

    def _rescore(self, vectors, candidates, cutoff, bounds, count, destination):
        missing = []
        for i, (query, shortlist, edge, error) in enumerate(
            zip(vectors, candidates, cutoff, bounds, strict=True)
        ):
            ids = np.sort(shortlist)
            reference = faiss.IndexFlatIP(self.index.dimension)
            reference.add(self.index.vectors[ids])
            exact_scores, locs = reference.search(query[None], count)
            if edge + error < exact_scores[0, -1]:
                destination[i] = ids[locs[0]]
            else:
                missing.append(i)
        return missing

    def search(self, queries: list[str], count: int) -> np.ndarray:
        count = min(count, self.index.ntotal)
        faiss.omp_set_num_threads(12)
        jobs = [self.reference_workers.submit(self.reference_encoder.encode, [q]) for q in queries]
        vectors_gpu = self.gpu_encoder.encode(queries)
        shortlist_size = min(self.index.ntotal, max(128, count + 1))
        scores, ids = self.index.search_scored(vectors_gpu, shortlist_size)
        vectors_cpu = torch.cat([job.result() for job in jobs])

        v_gpu = vectors_gpu.cpu().double()
        v_cpu = vectors_cpu.double()
        # Cauchy–Schwarz bounds the embedding perturbation. Pad the FP32 dot
        # products and the measured maximum vector norm for summation roundoff.
        eps = np.finfo(np.float32).eps
        norm_bound = self.index.max_vector_norm * (1 + self.index.dimension * eps)
        math_error = (
            2
            * self.index.dimension
            * eps
            * norm_bound
            * (v_gpu.norm(dim=1) + v_cpu.norm(dim=1)).numpy()
        )
        total_error = (v_gpu - v_cpu).norm(dim=1).numpy() * norm_bound + math_error
        candidates = ids if shortlist_size == self.index.ntotal else ids[:, :-1]
        cutoff = (
            scores[:, -1] if shortlist_size < self.index.ntotal else np.full(len(queries), -np.inf)
        )
        destination = np.empty((len(queries), count), dtype=np.int64)
        missing = self._rescore(
            vectors_cpu.numpy(), candidates, cutoff, total_error, count, destination
        )
        if missing:
            scores, ids = self.index.search_scored(vectors_cpu[missing], shortlist_size)
            subset = destination[missing].copy()
            retry = self._rescore(
                vectors_cpu[missing].numpy(),
                ids[:, :-1],
                scores[:, -1],
                math_error[missing],
                count,
                subset,
            )
            destination[missing] = subset
            if retry:
                if self.exhaustive_cpu is None:
                    faiss.cvar.distance_compute_blas_threshold = 2
                    self.exhaustive_cpu = faiss.read_index(str(self.path))
                unresolved = [missing[index] for index in retry]
                destination[unresolved] = self.exhaustive_cpu.search(
                    vectors_cpu[unresolved].numpy(), count
                )[1]
        return destination
