"""Validate committed veRL checkpoints and keep their iteration clock across restarts."""

import argparse
import json
from math import isfinite
from pathlib import Path
from shutil import copy2, rmtree
from tempfile import NamedTemporaryFile, mkdtemp
from time import perf_counter, time

CHECKPOINT_STEPS = (16, 32, 48, 64)
NATIVE_INTERVALS = (4, 8, 16)
METRICS_FILE = "rl_iter_metrics.jsonl"


def committed_rows(path: Path) -> tuple[list[dict], list[bytes]]:
    lines = path.read_bytes().splitlines(keepends=True)
    if lines and not lines[-1].endswith(b"\n"):
        lines.pop()
    rows = [json.loads(line) for line in lines]
    if [row["step"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("training metrics is not contiguous")
    clocks = [row["cumulative_wall_s"] for row in rows]
    if any(not isfinite(t) or t <= 0 for t in clocks) or any(
        later <= earlier for earlier, later in zip(clocks, clocks[1:], strict=False)
    ):
        raise ValueError("training metrics has an invalid cumulative clock")
    return rows, lines


def available_checkpoint(checkpoint: Path, world_size: int, *, require_hf: bool = True) -> bool:
    actor = checkpoint / "actor"
    hf_index = actor / "huggingface" / "model.safetensors.index.json"
    shards: set[str] = set()
    if require_hf:
        if not hf_index.is_file():
            return False
        try:
            shards = set(json.loads(hf_index.read_text())["weight_map"].values())
        except (json.JSONDecodeError, KeyError):
            return False
        if not shards or any(Path(name).name != name for name in shards):
            return False
    required = [
        checkpoint / "data.pt",
        actor / "huggingface" / "config.json",
    ]
    required.extend(hf_index.parent / name for name in shards)
    required.extend(
        actor / f"{stem}_world_size_{world_size}_rank_{rank}.pt"
        for stem in ("model", "optim", "extra_state")
        for rank in range(world_size)
    )
    queue = checkpoint / "transfer_queue"
    return all(path.is_file() and path.stat().st_size for path in required) and (
        queue.is_dir() and any(path.is_file() and path.stat().st_size for path in queue.rglob("*"))
    )


def select_resume_step(run: Path, world_size: int) -> int:
    rows, _ = committed_rows(run / METRICS_FILE)
    checkpoints = run / "checkpoints"
    interval = json.loads((run / "run_manifest.json").read_text())["save_interval"]
    if interval not in NATIVE_INTERVALS:
        raise ValueError("unsupported GRPO checkpoint interval")
    latest = int((checkpoints / "latest_checkpointed_iteration.txt").read_text())
    for step in range(CHECKPOINT_STEPS[-1], 0, -interval):
        if (
            step <= min(latest, len(rows))
            and rows[step - 1]["t_checkpoint_save_s"] > 0
            and available_checkpoint(
                checkpoints / f"global_step_{step}", world_size, require_hf=step in CHECKPOINT_STEPS
            )
        ):
            if step == CHECKPOINT_STEPS[-1]:
                raise ValueError("the training run already completed all scheduled steps")
            return step
    raise ValueError("no committed checkpoint with actor, optimizer, data and replay state")


def rotate_native_checkpoint(
    checkpoints: Path, step: int, world_size: int, *, interval: int = 8
) -> None:
    """Keep the newest native-only checkpoint and every scheduled HF export."""
    if step % interval or step in CHECKPOINT_STEPS:
        return
    latest = int((checkpoints / "latest_checkpointed_iteration.txt").read_text())
    if latest != step or not available_checkpoint(
        checkpoints / f"global_step_{step}", world_size, require_hf=False
    ):
        raise ValueError("native checkpoint was not complete at commit")
    for old_step in range(interval, step, interval):
        if old_step in CHECKPOINT_STEPS:
            continue
        old = checkpoints / f"global_step_{old_step}"
        if old.is_dir() and not old.is_symlink():
            rmtree(old)


def atomic_write(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def reconcile_metrics(run: Path, step: int) -> float:
    metrics = run / METRICS_FILE
    rows, lines = committed_rows(metrics)
    if step <= 0 or len(rows) < step or rows[step - 1]["t_checkpoint_save_s"] <= 0:
        raise ValueError("cannot resume without matching committed checkpoint metrics")
    retained = b"".join(lines[:step])
    preserved = mkdtemp(prefix=f"resume-from-{step}-", dir=run)
    copy2(metrics, Path(preserved) / METRICS_FILE)
    for directory in ("rollouts", "validation"):
        for file in (run / directory).glob("*.jsonl"):
            if file.stem.isdecimal() and int(file.stem) > step:
                backup = Path(preserved) / directory
                backup.mkdir(exist_ok=True)
                file.rename(backup / file.name)
    atomic_write(metrics, retained)
    return rows[step - 1]["cumulative_wall_s"]


def restore_clock(run: Path, resumed_from: int | None) -> float:
    """Return the same elapsed origin, including downtime and replayed work."""
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    clock = run / "fit_clock.json"
    if resumed_from is None:
        if clock.exists():
            raise ValueError("refusing to overwrite the clock of an existing resumable run")
        now = perf_counter()
        data = {"boot_id": boot_id, "wall_start_s": time(), "monotonic_start_s": now}
        atomic_write(clock, json.dumps(data, allow_nan=False).encode() + b"\n")
        return now

    data = json.loads(clock.read_text())
    if data["boot_id"] == boot_id:
        origin = data["monotonic_start_s"]
    else:
        origin = perf_counter() - (time() - data["wall_start_s"])
    rows, _ = committed_rows(run / METRICS_FILE)
    elapsed = perf_counter() - origin
    if len(rows) < resumed_from or elapsed <= rows[resumed_from - 1]["cumulative_wall_s"]:
        raise ValueError("resume clock does not follow the committed checkpoint")
    reconcile_metrics(run, resumed_from)
    return origin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    args = parser.parse_args()
    if args.world_size <= 0:
        parser.error("world size must be positive")
    print(select_resume_step(args.run, args.world_size))


if __name__ == "__main__":
    main()
