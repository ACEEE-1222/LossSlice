"""Export only the trained text weights into the original Gemma serving checkpoint."""

import argparse
import json
import shutil
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

from ..trainers.pack_plan import file_sha

TEXT = "model.language_model."
ROOT = "adapter.core."
TIED = {"adapter.lm_head.projection.weight", "adapter.lm_head.weight"}
TOKEN_FILES = (
    "config.json",
    "configuration.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)


def read_text_weights(checkpoint: Path) -> dict[str, torch.Tensor]:
    metadata = dcp.FileSystemReader(checkpoint).read_metadata()
    storage = metadata.state_dict_metadata
    state = {
        key.removeprefix("model."): torch.empty(
            meta.size, dtype=meta.properties.dtype, device="cpu"
        )
        for key, meta in storage.items()
        if key.startswith("model.") and isinstance(meta, TensorStorageMetadata)
    }
    if not state:
        raise ValueError("distributed checkpoint has no model tensors")
    dcp.load({"model": state}, checkpoint_id=checkpoint, no_dist=True)
    return state


def export_weights(
    base_path: Path, out: Path, learned: dict[str, torch.Tensor], *, source: dict
) -> None:
    temp = out.with_suffix(".partial")
    if out.exists() or temp.exists():
        raise FileExistsError(out)
    weight_file = base_path / "model.safetensors"
    base = {}
    matched = set()
    with safe_open(weight_file, framework="pt", device="cpu") as handle:
        for name in handle.keys():
            original = handle.get_tensor(name)
            if name.startswith(TEXT):
                key = ROOT + name.removeprefix(TEXT)
                if key in learned:
                    update = learned[key]
                    if update.shape != original.shape:
                        raise ValueError(f"unexpected trained shape: {name}")
                    base[name] = update.to(original.dtype).contiguous()
                    matched.add(key)
                    continue
            base[name] = original
    if not matched:
        raise ValueError("trained text state did not map to the base checkpoint")
    head_keys = set(learned) & TIED
    embedding = learned[ROOT + "embed_tokens.weight"]
    for key in head_keys:
        if not torch.equal(embedding, learned[key]):
            raise ValueError("the trained output head and input embeddings became untied")
    if set(learned) - matched - head_keys:
        raise ValueError(
            f"unmatched trained state fields: {sorted(set(learned) - matched - head_keys)[:15]}"
        )
    temp.mkdir(parents=True)
    for name in TOKEN_FILES:
        f = base_path / name
        if f.is_file():
            shutil.copy2(f, temp / name)
    save_file(base, temp / "model.safetensors", metadata={"format": "pt"})
    manifest = {
        **source,
        "base_model": str(base_path.resolve()),
        "text_tensors": len(matched),
        "tied_head_aliases": sorted(head_keys),
        "frozen_base_tensors": len(base) - len(matched),
        "export_sha256": file_sha(temp / "model.safetensors"),
    }
    (temp / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    temp.rename(out)
    print(json.dumps(manifest), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--epoch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = args.epoch.resolve()
    if not (checkpoint / ".metadata").is_file():
        raise ValueError("epoch checkpoint is incomplete")
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        raise FileExistsError(args.out)
    export_weights(
        args.base,
        args.out,
        read_text_weights(checkpoint),
        source={
            "source_epoch": str(checkpoint),
            "source_metadata_sha256": file_sha(checkpoint / ".metadata"),
        },
    )


if __name__ == "__main__":
    main()
