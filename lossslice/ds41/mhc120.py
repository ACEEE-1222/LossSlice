"""Use the released mHC kernels with smaller backward tiles on SM120."""

import sys

import torch
from tilelang.backend import target

sys.modules.setdefault("tilelang.utils.target", target)


def enable():
    from nemo_automodel.components.models.common import sinkhorn
    from tile_kernels.mhc.sinkhorn_kernel import _mhc_sinkhorn_bwd, _mhc_sinkhorn_fwd

    def small(hc, block, repeat, eps):
        return _mhc_sinkhorn_bwd(hc, min(block, 16), repeat, eps)

    sinkhorn._tile_kernels_sinkhorn_bwd = small
    sinkhorn._tile_kernels_sinkhorn_fwd = _mhc_sinkhorn_fwd
    sinkhorn._HAS_TILE_KERNELS_SINKHORN_BWD = True
    sinkhorn._HAS_TILE_KERNELS_SINKHORN_FWD = True
    sinkhorn._HAS_TILE_KERNELS_SINKHORN = True


def test():
    from nemo_automodel.components.models.common import sinkhorn

    enable()
    torch.manual_seed(848)
    for n in (73, 1024, 3311):
        x = torch.randn(n, 4, 4, device="cuda", requires_grad=True)
        dy = torch.randn_like(x)
        y = sinkhorn.sinkhorn_normalize_tile_kernels(x, repeat=20, eps=1e-6)
        ref = sinkhorn.sinkhorn_normalize_torch(x, repeat=20, eps=1e-6)
        grad = torch.autograd.grad(y, x, dy)[0]
        rg = torch.autograd.grad(ref, x, dy)[0]
        errors = [(y - ref).abs().max().item(), ((grad - rg).norm() / rg.norm()).item()]
        print("mHC", n, errors, flush=True)
        if max(errors) > 2e-5 or not torch.isfinite(grad).all():
            raise ValueError("mHC parity failure")


if __name__ == "__main__":
    test()
