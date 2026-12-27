"""Launch the OpenResearcher browser with an exhaustive GPU or CPU index."""

import argparse
import json
from pathlib import Path

import torch

from .openresearcher_flat_gpu import GpuFlatIP


class CpuFlatIP:
    """Run the production CPU path when collecting reference document IDs."""

    def __init__(self, path: Path, threads: int):
        import faiss

        self.faiss = faiss
        self.threads = threads
        self.index = faiss.read_index(str(path))
        self.ntotal = self.index.ntotal
        faiss.cvar.distance_compute_blas_threshold = 2

    def search(self, queries, topn):
        self.faiss.omp_set_num_threads(self.threads)
        return self.index.search(queries.cpu().numpy(), topn)[1]


def create_app(args):
    from .openresearcher_query_encoder import QueryEncoder
    from .openresearcher_service import create_service

    torch.set_num_threads(args.threads)
    with args.ids.open() as stream:
        ids = [json.loads(line) for line in stream]
    encoder = QueryEncoder(args.encoder, args.encoder_device)
    index = (
        CpuFlatIP(args.index, args.threads)
        if args.cpu_index
        else GpuFlatIP(args.index, args.devices)
    )
    if len(ids) != index.ntotal:
        raise ValueError("index and immutable document IDs differ")
    verifier = None
    if args.verify_cpu_encoder:
        from .openresearcher_verified_rank import VerifiedRank

        verifier = VerifiedRank(args.index, index, encoder, QueryEncoder(args.encoder, "cpu"))
    return create_service(args, ids, index, encoder, verifier)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "ids", "corpus", "encoder"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--devices", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--encoder-device", default="cuda:0")
    parser.add_argument("--cpu-index", action="store_true")
    parser.add_argument("--verify-cpu-encoder", action="store_true")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--window", type=float, default=0.03)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=31462)
    args = parser.parse_args()
    if args.batch < 1 or args.threads < 1 or args.window < 0:
        parser.error("batch and threads must be positive and batching window nonnegative")
    if args.verify_cpu_encoder and (args.cpu_index or args.threads != 12):
        parser.error("checked GPU search requires the 12-thread canonical query reference")
    import uvicorn

    uvicorn.run(create_app(args), host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
