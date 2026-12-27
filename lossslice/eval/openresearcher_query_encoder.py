"""Encode queries with the pinned OpenResearcher embedding prompt."""

from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)


class QueryEncoder:
    def __init__(self, path: Path, device: str):
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, padding_side="left", local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": device}, local_files_only=True
        ).eval()

    @torch.inference_mode()
    def encode(self, queries: list[str]) -> torch.Tensor:
        inputs = self.tokenizer(
            [QUERY_PREFIX + query for query in queries],
            padding=False,
            truncation=True,
            max_length=8192,
        )
        groups = []
        batch = []
        largest = 0
        # The CPU reference encodes each query independently.
        limit = 8192 if self.device.type == "cuda" else 1
        for ids in inputs["input_ids"]:
            new_largest = max(largest, len(ids))
            if batch and new_largest * (len(batch) + 1) > limit:
                groups.append(batch)
                batch, largest = [], 0
            batch.append({"input_ids": ids})
            largest = max(largest, len(ids))
        groups.append(batch)
        vectors = []
        for group in groups:
            encoded = self.tokenizer.pad(group, return_tensors="pt").to(self.device)
            positions = (encoded["attention_mask"].long().cumsum(dim=1) - 1).clamp_min_(0)
            output = self.model(**encoded, position_ids=positions, use_cache=False)
            vectors.append(torch.nn.functional.normalize(output.last_hidden_state[:, -1], dim=-1))
        return torch.cat(vectors).float()
