"""Convert JudgeBench into the judge-audit JSONL format.

JudgeBench is 350 hard pairwise comparisons with human verified labels, built so
that judging correctly needs real reasoning. It is a good public dataset to
audit a judge against when you do not yet have labels of your own.

    python examples/judgebench_convert.py --split gpt --limit 120 --out data/judgebench.jsonl

The source labels are A>B or B>A. Ties are dropped, since this tool measures
pairwise preference and a tie has no correct answer.
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.parse
import urllib.request
from pathlib import Path

ROWS_URL = "https://datasets-server.huggingface.co/rows"
DATASET = "ScalerLab/JudgeBench"
PAGE_SIZE = 100


def fetch(split: str, limit: int) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while len(rows) < limit:
        query = urllib.parse.urlencode(
            {
                "dataset": DATASET,
                "config": "default",
                "split": split,
                "offset": offset,
                "length": min(PAGE_SIZE, limit - len(rows)),
            }
        )
        with urllib.request.urlopen(f"{ROWS_URL}?{query}", timeout=60) as response:
            payload = json.load(response)
        page = payload.get("rows", [])
        if not page:
            break
        rows.extend(item["row"] for item in page)
        offset += len(page)
        if offset >= payload.get("num_rows_total", 0):
            break
    return rows[:limit]


def convert(rows: list[dict], seed: int = 0) -> list[dict]:
    """Convert and interleave by source.

    JudgeBench is stored grouped by source, so taking the first N records gives
    you one task family. Interleaving means --limit keeps the mix.
    """
    records = []
    for row in rows:
        label = row.get("label", "")
        if label == "A>B":
            better = "a"
        elif label == "B>A":
            better = "b"
        else:
            continue  # ties have no correct answer
        records.append(
            {
                "id": row["pair_id"][:8],
                "prompt": row["question"],
                "answer_a": row["response_A"],
                "answer_b": row["response_B"],
                "better": better,
                # The source field is the task family: mmlu-pro-law, livecode,
                # and so on. It becomes the per category breakdown.
                "category": row.get("source", "judgebench").split("-")[0],
            }
        )
    return _interleave(records, seed)


def _interleave(records: list[dict], seed: int) -> list[dict]:
    """Round robin across categories, shuffled within each."""
    buckets: dict[str, list[dict]] = {}
    for record in records:
        buckets.setdefault(record["category"], []).append(record)
    for bucket in buckets.values():
        random.Random(seed).shuffle(bucket)

    ordered = []
    while any(buckets.values()):
        for category in sorted(buckets):
            if buckets[category]:
                ordered.append(buckets[category].pop())
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="gpt", choices=["gpt", "claude"])
    parser.add_argument("--limit", type=int, default=350)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("data/judgebench.jsonl"))
    args = parser.parse_args()

    records = convert(fetch(args.split, args.limit), seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    labels = sum(1 for record in records if record["better"] == "a")
    print(f"wrote {len(records)} records to {args.out}")
    print(f"label balance: {labels} a, {len(records) - labels} b")


if __name__ == "__main__":
    main()
