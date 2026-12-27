"""Phase timing, source provenance and rank-safe experiment output."""

import json
import subprocess
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch import Tensor


class _BackwardMarker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, trace, label, *values):
        ctx.trace = trace
        ctx.label = label
        return values

    @staticmethod
    def backward(ctx, *gradients):
        ctx.trace.mark(ctx.label)
        return (None, None, *gradients)


class PhaseTrace:
    """Timestamp the current CUDA stream, with a wall clock for CPU phases."""

    def __init__(self, device: torch.device):
        self.device = device
        self.times: dict[str, float] = {}
        self.events: dict[str, torch.cuda.Event] = {}

    def mark(self, label: str) -> None:
        if label in self.times:
            raise ValueError(f"phase recorded twice: {label}")
        self.times[label] = perf_counter()
        if self.device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(self.device))
            self.events[label] = event

    def anchor(self, label: str, *values: Tensor) -> tuple[Tensor, ...]:
        return _BackwardMarker.apply(self, label, *values)

    def elapsed(self, start: str, stop: str, *, device_time: bool = True) -> float:
        if device_time and self.events:
            self.events[stop].synchronize()
            seconds = self.events[start].elapsed_time(self.events[stop]) / 1000.0
            return max(0.0, seconds)
        return self.times[stop] - self.times[start]

    def decoder_metrics(self) -> dict[str, float]:
        bounds = {
            "producer_fwd": ("forward", "producer_fwd_end"),
            "relocate_fwd": ("producer_fwd_end", "relocate_fwd_end"),
            "consumer_fwd": ("relocate_fwd_end", "consumer_fwd_end"),
            "loss": ("consumer_fwd_end", "consumer_bwd_start"),
            "consumer_bwd": ("consumer_bwd_start", "relocate_bwd_start"),
            "relocate_bwd": ("relocate_bwd_start", "relocate_bwd_end"),
            "producer_bwd": ("producer_bwd_start", "backward_end"),
            "shared_kv_grad_bwd": ("relocate_bwd_end", "producer_bwd_start"),
        }
        return {f"t_{name}_s": self.elapsed(*span) for name, span in bounds.items()}


def git_identity(root: Path | None = None) -> dict:
    root = root or Path(__file__).resolve().parents[2]
    command = ["git", "-C", str(root)]
    head = subprocess.run(
        [*command, "rev-parse", "HEAD"], text=True, capture_output=True, check=False
    )
    if head.returncode == 0:
        changes = subprocess.check_output(
            [*command, "status", "--porcelain"], text=True
        ).splitlines()
        return {"git_sha": head.stdout.strip(), "git_dirty": bool(changes)}
    snapshot = root / "source_revision.json"
    if snapshot.is_file():
        identity = json.loads(snapshot.read_text())
        if isinstance(identity.get("git_dirty"), bool) and len(identity.get("git_sha", "")) == 40:
            return identity
    raise RuntimeError("source checkout or exported revision metadata is required")


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def append_jsonl(path: Path, value: object) -> None:
    with path.open("a", buffering=1) as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def prepare_output(path: Path, files: dict[str, object]) -> None:
    """Only rank zero creates the canonical directory and writes shared metadata."""
    distributed = dist.is_initialized()
    status: list[str | None] = [None]
    if not distributed or dist.get_rank() == 0:
        try:
            path.mkdir(parents=True, exist_ok=False)
            for name, value in files.items():
                write_json(path / name, value)
        except (OSError, ValueError, TypeError) as exc:
            status[0] = str(exc)
    if distributed:
        dist.broadcast_object_list(status, src=0)
    if status[0] is not None:
        raise RuntimeError(status[0])
    # Worker metrics may be written to a separate node-local volume.
    path.mkdir(parents=True, exist_ok=True)
