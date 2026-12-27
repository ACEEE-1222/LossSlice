"""Load labeled trajectories or derive supervision from plain text chat turns."""

import gzip
import json
from pathlib import Path
from typing import TYPE_CHECKING

from ..config import Experiment

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def tokenize_messages(
    messages: list[dict], tokenizer: "PreTrainedTokenizerBase", limit: int
) -> dict:
    """Use native chat formatting and absolute content offsets for plain-text turns."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True,
        max_length=limit,
    )
    spans = []
    cursor = 0
    for msg in messages:
        content = msg["content"]
        if not isinstance(content, str):
            raise ValueError("expected plain-text messages")
        if not content:
            continue
        pos = text.find(content, cursor)
        if pos < 0:
            raise ValueError("template rewrote a turn; supply native tokenized labels")
        cursor = pos + len(content)
        if msg["role"] == "assistant":
            spans.append((pos, cursor))
    labels = []
    j = 0
    for token, (a, b) in zip(encoded.input_ids, encoded.offset_mapping, strict=True):
        while j < len(spans) and spans[j][1] <= a:
            j += 1
        keep = j < len(spans) and spans[j][0] <= a < b <= spans[j][1]
        labels.append(token if keep else -100)
    return {"input_ids": encoded.input_ids, "labels": labels}


def records(path: str, cfg: Experiment | None = None) -> list[dict]:
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as stream:
        if ".jsonl" in p.suffixes:
            result = [json.loads(line) for line in stream if line.strip()]
        else:
            result = json.load(stream)
    if not isinstance(result, list):
        raise ValueError("expected an array of tokenized trajectories")
    if result and "input_ids" not in result[0]:
        from transformers import AutoTokenizer

        if cfg is None:
            raise ValueError("raw transcripts require a model tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(cfg.checkpoint, local_files_only=True)
        result = [
            dict(row, **tokenize_messages(row["messages"], tokenizer, cfg.max_tokens))
            for row in result
        ]
    return result
