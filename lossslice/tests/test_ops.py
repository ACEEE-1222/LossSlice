"""Block and varlen visibility, compiled buckets, and CPU Gloo row VJPs."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lossslice.models.adapter import causal_mask
from lossslice.ops import masks
from lossslice.ops.masks import Runs, block_table, flex_mask, layout_positions, sparse_attention
from lossslice.ops.relocate import relocate
from lossslice.planner.layout import balanced, by_owner


@pytest.mark.parametrize("explicit_gqa", [False, True])
def test_packed_varlen_only_passes_gqa_to_supporting_kernel(monkeypatch, explicit_gqa):
    def kernel(q, k, v, *args, **kwargs):
        expected = {"scale": 0.5, "window_size": (-1, 0)}
        if explicit_gqa:
            expected["enable_gqa"] = q.size(1) != k.size(1)
        assert kwargs == expected
        return q

    monkeypatch.setattr(masks, "_varlen_kernel", lambda: (kernel, explicit_gqa))
    q = torch.zeros(6, 4, 8)
    cuts = torch.tensor([0, 2, 6], dtype=torch.int32)
    for kv_heads in (4, 2):
        k, v = (torch.zeros(6, kv_heads, 8) for _ in range(2))
        out = masks.packed_varlen_attention(
            q, k, v, cuts, cuts, 4, 4, scale=0.5, window_size=(-1, 0)
        )
        assert out is q


@pytest.mark.parametrize("radius", [None, 0, 4])
@pytest.mark.parametrize("key_alignment", [1, 4])
def test_block_table_and_run_attention(radius, key_alignment):
    torch.manual_seed(41)
    offsets = (0, 5, 13)
    seg = torch.tensor([0] * 5 + [1] * 8)
    rows = (0, 2, 3, 5, 8, 9, 12)
    qr = layout_positions(balanced(rows, 3), "cpu", capacity=12)
    kr = torch.arange(13)
    ref = causal_mask(qr.clamp_min(0), kr, seg, radius) & (qr[:, None] >= 0)
    ref[:, 0] |= qr < 0
    b = torch.tensor(-1 if radius is None else radius)
    mask = flex_mask(qr, kr, seg, b, block=4)
    pos = torch.arange(len(qr))
    assert torch.equal(mask.mask_mod(0, 0, pos[:, None], kr), ref)
    expected = torch.nn.functional.pad(ref, (0, 3)).view(3, 4, 4, 4).any(1).any(-1)
    assert torch.equal(mask.to_dense()[0, 0].bool(), expected)
    plan = Runs.build(qr.tolist(), offsets, radius, key_alignment=key_alignment)
    q = torch.randn(1, 4, len(qr), 8, requires_grad=True)
    k, v = (torch.randn(1, 2, len(kr), 8, requires_grad=True) for _ in range(2))
    dense = sparse_attention(q, k, v, qr, kr, seg, radius)
    runs = sparse_attention(q, k, v, qr, kr, seg, radius, runs=plan)
    assert torch.isfinite(dense).all() and dense[:, :, qr < 0].count_nonzero() == 0
    torch.testing.assert_close(runs, dense, rtol=0, atol=9e-7)
    g = torch.randn_like(dense)
    for a, c in zip(
        torch.autograd.grad(dense, (q, k, v), g),
        torch.autograd.grad(runs, (q, k, v), g),
        strict=True,
    ):
        torch.testing.assert_close(a, c, rtol=0, atol=9e-7)


def test_fixed_bucket_compiles_once_for_changed_indices_segments_and_window():
    compilations = []

    def backend(graph, example_inputs):
        compilations.append(1)
        return graph.forward

    compiled = torch.compile(block_table, fullgraph=True, dynamic=False, backend=backend)
    keys = torch.arange(12)
    for rows, split, radius in [((2, 7), 4, 0), ((0, 3, 9), 8, 7), ((11,), 5, -1)]:
        q = layout_positions(balanced(rows, 2), "cpu", capacity=8)
        args = (q, keys, (keys >= split).long(), torch.tensor(radius), 4)
        for a, b in zip(compiled(*args), block_table(*args), strict=True):
            assert torch.equal(a, b)
    assert len(compilations) == 1


def _exchange_rank(rank, world, url):
    torch.set_num_threads(1)
    torch.cuda._lazy_init = lambda *a, **k: pytest.fail("Gloo worker requested CUDA")
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=world, timeout=timedelta(seconds=30)
    )
    try:
        rows = (0, 3, 9, 10, 11)
        owner = by_owner(rows, 4, world)
        even = balanced(rows, world)
        for src, dst in [(owner, even), (even, owner), (owner, balanced((3, 11), world))]:
            ids = torch.tensor(src.parts[rank], dtype=torch.float32)
            x = torch.stack((ids, ids + 1), dim=-1).requires_grad_()
            y = relocate(x, src, dst, rank)
            ids2 = torch.tensor(dst.parts[rank], dtype=x.dtype)
            want = torch.stack((ids2, ids2 + 1), dim=-1)
            torch.testing.assert_close(y, want, rtol=0, atol=0)
            (y.square().sum() * (rank + 1)).backward()
            owners = {r: i + 1 for i, part in enumerate(dst.parts) for r in part}
            scale = torch.tensor([owners.get(r, 0) for r in src.parts[rank]])
            torch.testing.assert_close(x.grad, 2 * x.detach() * scale[:, None], rtol=0, atol=0)
        assert not torch.cuda.is_initialized()
    finally:
        dist.destroy_process_group()


def test_gloo_four_ranks_including_empty_shards(tmp_path):
    mp.spawn(_exchange_rank, args=(4, (tmp_path / "rendezvous").as_uri()), nprocs=4, join=True)


def test_block_intervals_with_all_pad_internal_shards_and_packed_gaps():
    from lossslice.ops.masks import block_table, visible

    q = torch.tensor([0, 3, -1, -1, 16, 21, -1])
    k = torch.tensor([0, 2, -1, -1, -1, -1, 14, 18, -1, 21])
    seg = (torch.arange(23) >= 12).long()
    for rad in (-1, 0, 1, 4, 127):
        b = torch.tensor(rad)
        cnt, idx = block_table(q, k, seg, b, 2)
        ref = visible(q[:, None], k, seg, b)
        ref[:, 0] |= q < 0
        gold = torch.nn.functional.pad(ref, (0, 0, 0, 1)).view(4, 2, 5, 2).any(1).any(-1)
        for i, count in enumerate(cnt.flatten()):
            assert set(idx[0, 0, i, :count].tolist()) == set(torch.where(gold[i])[0].tolist())
