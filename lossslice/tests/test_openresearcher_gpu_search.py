import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lossslice.eval.openresearcher_flat_gpu import (
    FLAT_IP_HEADER,
    _merge_topk,
    _shard_topk,
    flat_ip_vectors,
)


def test_flat_ip_maps_the_exact_rows(tmp_path):
    vectors = np.arange(24, dtype="<f4").reshape(6, 4)
    header = FLAT_IP_HEADER.pack(b"IxFI", 4, 6, 1048576, 1048576, True, 0, vectors.size)
    path = tmp_path / "shard.faiss"
    path.write_bytes(header + vectors.tobytes())
    np.testing.assert_array_equal(flat_ip_vectors(path), vectors)
    path.write_bytes(header + vectors.tobytes()[:-4])
    with pytest.raises(ValueError, match="IndexFlatIP"):
        flat_ip_vectors(path)


def test_gpu_ranking_merge_matches_faiss_cutoff_ties():
    scores = torch.tensor([[1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 1.0]])
    a = _shard_topk(scores[:, :4], 5, 0)
    b = _shard_topk(scores[:, 4:], 5, 4)
    positions = _merge_topk([(v.numpy(), i.numpy()) for v, i in (a, b)], 5)
    np.testing.assert_array_equal(positions, [[5, 3, 2, 1, 0]])


def test_verified_rank_recovers_a_cpu_hit_missing_from_the_gpu_shortlist(tmp_path):
    if sys.platform == "darwin":
        # torch and Faiss wheels each bundle libomp. Load a single copy in this worker.
        libs = Path(torch.__file__).parent / "lib"
        env = {**os.environ, "DYLD_LIBRARY_PATH": str(libs)}
        subprocess.run([sys.executable, __file__, str(tmp_path)], env=env, check=True)
    else:
        check_shortlist(tmp_path)


def check_shortlist(tmp_path):
    from lossslice.eval.openresearcher_verified_rank import VerifiedRank

    vectors = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (129, 1))
    vectors[-1] = [0.0, 2.0]

    def rank(queries, count):
        scores = queries.numpy() @ vectors.T
        ids = np.argsort(-scores, axis=1, kind="stable")[:, :count]
        return np.take_along_axis(scores, ids, axis=1), ids

    index = SimpleNamespace(
        vectors=vectors,
        ntotal=129,
        dimension=2,
        max_vector_norm=2.0,
        search_scored=rank,
    )
    gpu = SimpleNamespace(encode=lambda _: torch.tensor([[1.0, 0.0]]))
    cpu = SimpleNamespace(encode=lambda _: torch.tensor([[0.0, 1.0]]))
    checked = VerifiedRank(tmp_path / "unused.faiss", index, gpu, cpu)
    try:
        np.testing.assert_array_equal(checked.search(["query"], 1), [[128]])
    finally:
        checked.close()


if __name__ == "__main__":
    check_shortlist(Path(sys.argv[1]))
