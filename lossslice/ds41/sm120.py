"""Run NeMo's V4 sparse operator with smaller launch tiles on SM120."""

import os

import torch
from nemo_automodel.components.models.deepseek_v4.kernels import (
    tilelang_sparse_mla_bwd as bw,
)
from nemo_automodel.components.models.deepseek_v4.kernels import (
    tilelang_sparse_mla_fwd as fw,
)


class Attention120(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, kv, sink, slots, scale):
        q = query.contiguous()
        kv = kv.contiguous()
        slots = slots.to(dtype=torch.int32).contiguous()
        sink = sink.float().contiguous()
        h = int(os.environ.get("LS_TILE_H", "32"))
        b = int(os.environ.get("LS_TILE_K", "32"))
        assert q.shape[2] % h == 0
        parts = []
        ls = []
        for i in range(0, q.shape[2], h):
            o, lse = fw.sparse_mqa_fwd_interface(
                q[:, :, i : i + h].contiguous(),
                kv,
                sink[i : i + h],
                slots,
                sm_scale=scale,
                block_I=b,
                num_stages=0,
                threads=128,
                reference_rounding=True,
            )
            ls.append(lse)
            parts.append(o)
        out = torch.cat(parts, 2)
        ctx.save_for_backward(q, kv, sink, slots, out, torch.cat(ls, 2))
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout):
        q, kv, sink, slots, out, lse = ctx.saved_tensors
        _, _, heads, dim = q.shape
        width = kv.shape[1]
        h = 16
        b = int(os.environ.get("LS_TILE_DK", "32"))
        mask = ((slots >= 0) & (slots < width)).to(torch.int32).contiguous()
        safe = slots.clamp(0, width - 1)
        dkv = torch.zeros_like(kv, dtype=torch.float32)
        ds = torch.zeros_like(sink)
        parts = []
        # Each head group adds its remote-key contribution to the same FP32 buffer.
        prep = bw.preprocess(None, None, h, dim)
        op = bw.bwd(None, None, None, h, dim, slots.size(-1), ctx.scale, block_size=b, threads=128)
        for i in range(0, heads, h):
            grad = dout[:, :, i : i + h].contiguous()
            delta = prep(out[:, :, i : i + h].contiguous(), grad)
            parts.append(
                op(
                    q[:, :, i : i + h].contiguous(),
                    kv,
                    grad,
                    sink[i : i + h],
                    safe,
                    mask,
                    lse[:, :, i : i + h].contiguous(),
                    delta,
                    dkv,
                    ds[i : i + h],
                )
            )
        return torch.cat(parts, 2), dkv.to(kv.dtype), ds, None, None


def sparse120(q, kv, sinks, topk_idxs, sm_scale, *, plan=None, **kwargs):
    slots = plan.indices if plan is not None else topk_idxs
    return Attention120.apply(q, kv, sinks, slots, sm_scale)


def install():
    from nemo_automodel.components.models.deepseek_v41 import attention

    attention.dsv4_sparse_attention = sparse120
