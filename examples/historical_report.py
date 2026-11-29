"""Verify the six saved runs and rebuild their comparison without model calls."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "evidence/six-judges"


def render(root=ROOT):
    manifest = json.loads((root / "manifest.json").read_text())
    dataset_bytes = (root / "selected.jsonl").read_bytes()
    assert hashlib.sha256(dataset_bytes).hexdigest() == manifest["dataset"]["sha256"]
    records = [json.loads(line) for line in dataset_bytes.splitlines()]
    ids = [record["id"] for record in records]
    dataset_hash = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()[:16]
    assert dataset_hash == manifest["dataset"]["hash"]
    lines = [
        "# Six-judge comparison",
        "",
        "Historical runs on the same 150 frozen JudgeBench pairs, temperature 0, seed 0.",
        "Every cell is recomputed from saved verdict rows; no model calls are made.",
        "",
        "| judge | correct / all | correct / valid | invalid / all | flips / "
        "comparable | correct both / all | correct both / comparable |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, entry in manifest["runs"].items():
        artifact = (root / entry["artifact"]).read_bytes()
        assert hashlib.sha256(artifact).hexdigest() == entry["sha256"], name
        run = json.loads(gzip.decompress(artifact))
        assert run["dataset"]["hash"] == dataset_hash
        baseline = run["experiments"]["baseline"]["rows"]
        position = run["experiments"]["position"]["rows"]
        assert (
            [r["id"] for r in baseline]
            == [r["id"] for r in position]
            == ids
            == entry["selected_ids"]
        )
        valid = sum(row["valid"] for row in baseline)
        correct = sum(row["valid"] and row["choice"] == row["expected"] for row in baseline)
        comparable = sum(row["both_valid"] for row in position)
        flips = sum(row["flipped"] for row in position)
        both = sum(row["correct_both_orders"] for row in position)

        def fraction(hits, n):
            return f"{hits}/{n} ({hits / n:.1%})" if n else "0/0 (n/a)"

        lines.append(
            f"| {name} | {fraction(correct, len(ids))} | {fraction(correct, valid)} | "
            f"{fraction(len(ids) - valid, len(ids))} | {fraction(flips, comparable)} | "
            f"{fraction(both, len(ids))} | {fraction(both, comparable)} |"
        )
    lines += [
        "",
        "## Provenance and limits",
        "",
        "- Raw responses, parsed verdicts, prompts and original configurations are in "
        "the six compressed JSON artifacts.",
        "- `manifest.json` records checksums, exact example IDs, model IDs and the "
        "original artifact checksums.",
        "- Historical model commits and the upstream dataset revision were not "
        "recorded. Their values remain null; the content snapshot is frozen here.",
        "- These runs test baseline and answer-order sensitivity only. They do not "
        "identify the cause of invalid responses or establish model-size effects.",
        "- Conditional columns exclude invalid responses. All-case columns count them "
        "as failures. The denominators differ and must not be compared as equivalent.",
        "- The sample is small and not representative of every judge task. No prompt "
        "ablation has been run for this comparison.",
        "",
        "Data: [ScalerLab/JudgeBench](https://huggingface.co/datasets/ScalerLab/JudgeBench), MIT; "
        "[JudgeBench paper](https://arxiv.org/abs/2410.12784).",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = render()
    path = ROOT / "comparison.md"
    if args.check:
        if path.read_text() != report:
            raise SystemExit("Saved comparison is stale")
        print("All six artifacts, selected records, and comparison verified")
    else:
        path.write_text(report)
        print(path)
