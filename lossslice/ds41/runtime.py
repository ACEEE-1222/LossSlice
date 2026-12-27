"""Create the context and expert groups and report per-node memory."""

import json
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from .experts import build_groups


def setup(cp, ep):
    from .sm120 import install

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl",
        device_id=torch.device("cuda", torch.cuda.current_device()),
        timeout=timedelta(minutes=12),
    )
    torch.manual_seed(41_214)
    install()
    return build_groups(cp, ep)


def report(**fields):
    if not dist.is_initialized() or dist.get_rank() % 8 == 0:
        print(json.dumps(fields, allow_nan=False), flush=True)


def check_params(model, ep):
    counts = [0, 0]
    for name, p in model.named_parameters():
        if p.requires_grad:
            counts[int(".ffn.experts." in name)] += p.numel()
    report(
        trainable=counts[0] + ep * counts[1],
        local=sum(counts),
        alloc_gib=torch.cuda.memory_allocated() / 2**30,
        reserve_gib=torch.cuda.memory_reserved() / 2**30,
    )
    dist.barrier(device_ids=[torch.cuda.current_device()])
