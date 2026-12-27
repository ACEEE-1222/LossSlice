"""Prepare a BrowseComp-Plus panel from the official decoded export and its local document store."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sqlite3
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path


def json_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def normalize(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def trigrams(text):
    words = text.split()
    return set(zip(words, words[1:], words[2:], strict=False))


def overlap(questions, train):
    exact, inverted = defaultdict(list), defaultdict(set)
    query_grams = {}
    for row in questions:
        normalized = normalize(row["query"])
        qid = row["query_id"]
        exact[normalized].append(qid)
        query_grams[qid] = trigrams(normalized)
        for gram in query_grams[qid]:
            inverted[gram].add(qid)
    exact_hits, near_hits = [], []
    for row in train:
        normalized = normalize(row["question"])
        exact_hits.extend((row["qid"], qid) for qid in exact.get(normalized, ()))
        grams = trigrams(normalized)
        candidates = set().union(*(inverted[g] for g in grams if g in inverted))
        for qid in sorted(candidates):
            other = query_grams[qid]
            jaccard = len(grams & other) / max(1, len(grams | other))
            if 0.8 <= jaccard < 1:
                near_hits.append((row["qid"], qid, jaccard))
    return exact_hits, near_hits


def index_documents(path, corpus, parquet):
    count = 0
    with sqlite3.connect(path) as db:
        db.executescript(
            "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; "
            "CREATE TABLE docs (docid TEXT NOT NULL PRIMARY KEY, text TEXT NOT NULL) WITHOUT ROWID;"
        )
        for file in corpus:
            for batch in parquet.ParquetFile(file).iter_batches(batch_size=128):
                pairs = []
                for row in batch.to_pylist():
                    ident = row.get("docid", row.get("doc_id", row.get("id")))
                    text = row.get("text", row.get("contents", row.get("content")))
                    if ident is None or not isinstance(text, str):
                        raise ValueError(f"unknown corpus shape in {file.name}")
                    pairs.append((str(ident), text))
                db.executemany("INSERT INTO docs VALUES (?,?)", pairs)
                count += len(pairs)
            print(f"indexed {count} documents", flush=True)
    if count != 100195:
        raise ValueError(f"expected 100195 unique documents, found {count}")
    return count


def prepare(questions, train_file, corpus, output):
    import pyarrow.parquet as parquet

    docs = sorted(corpus.glob("*.parquet"))
    if not docs:
        raise ValueError("the document corpus must contain Parquet shards")
    train = json_lines(train_file)
    plain = json_lines(questions)
    if len(plain) != 830 or len({r["query_id"] for r in plain}) != 830:
        raise ValueError("expected 830 distinct BrowseComp-Plus questions")
    output.parent.mkdir(parents=True, exist_ok=True)
    order = sorted(
        plain, key=lambda r: hashlib.sha256(f"20261205:{r['query_id']}".encode()).digest()
    )
    exact, near = overlap(order, train)
    if exact:
        raise ValueError(f"found {len(exact)} exact train/test question overlaps")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / output.name
        staging.mkdir(mode=0o700)
        gold = staging / "local_only_gold.jsonl"
        gold.touch(mode=0o600)
        with gold.open("w", encoding="utf-8") as handle:
            for row in order:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        count = index_documents(staging / "documents.sqlite", docs, parquet)
        stats = {
            "train_qids": len(train),
            "eval_qids": len(order),
            "eval_indexed_docs": count,
            "exact_overlap": exact,
            "near_overlap": near,
            "smoke_ids": [row["query_id"] for row in order[:50]],
            "query_order_sha256": hashlib.sha256(
                json.dumps([row["query_id"] for row in order]).encode()
            ).hexdigest(),
        }
        (staging / "dataset_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        staging.rename(output)
    print(
        f"prepared {len(order)} questions, {count} documents, {len(near)} near overlaps", flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True, help="Decoded JSONL.gz")
    parser.add_argument("--train", type=Path, required=True, help="Training questions in JSONL.gz")
    parser.add_argument("--corpus", type=Path, required=True, help="Parquet directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("select a new output directory")
    prepare(args.questions, args.train, args.corpus, args.output)


if __name__ == "__main__":
    main()
