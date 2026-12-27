"""Optional veRL reward callback using the frozen browsing rubric."""

import asyncio
import os
from functools import lru_cache
from math import isfinite
from pathlib import Path

from lossslice.eval.grading import judge_answer, rubric_template


@lru_cache(maxsize=1)
def _rubric() -> str:
    return rubric_template(Path(os.environ["OPENRESEARCHER_GRADER"]))


async def reward(data_source, solution_str, ground_truth: str, extra_info: dict | None = None):
    fields = extra_info or {}
    request_timeout_s = float(os.environ.get("OPENRESEARCHER_JUDGE_TIMEOUT_S", "120"))
    if not isfinite(request_timeout_s) or request_timeout_s <= 0:
        raise ValueError("OPENRESEARCHER_JUDGE_TIMEOUT_S must be finite and positive")
    valid, elapsed = await asyncio.to_thread(
        judge_answer,
        os.environ["OPENRESEARCHER_JUDGE"],
        _rubric(),
        fields["question"],
        ground_truth,
        fields["browser_final_answer"],
        request_timeout_s=request_timeout_s,
    )
    return {"score": float(valid), "acc": float(valid), "judge_elapsed_s": elapsed}
