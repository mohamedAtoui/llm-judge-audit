"""Compare prompt templates. Defaults to a cost-free plan; --run makes model calls."""

import argparse
import json
from pathlib import Path

from judge_audit import JudgeConfig, load_dataset
from judge_audit.ablation import run_prompt_ablation
from judge_audit.audit import estimate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--prompt", type=Path, action="append", required=True)
    parser.add_argument("--model-revision")
    parser.add_argument("--dataset-revision")
    parser.add_argument("--max-cost", type=float, default=5)
    parser.add_argument("--out", type=Path, default=Path("out/prompt-ablation.json"))
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    records = load_dataset(args.dataset)
    prompts = {str(path): path.read_text() for path in args.prompt}
    if len(prompts) < 2:
        parser.error("Provide two distinct --prompt files")
    config = JudgeConfig(
        judge_model=args.judge_model,
        model_revision=args.model_revision,
        dataset_revision=args.dataset_revision,
        max_cost=args.max_cost,
    )
    plans = [
        estimate(
            records,
            JudgeConfig(judge_model=args.judge_model, prompt_template=template),
            ["baseline", "position"],
        )
        for template in prompts.values()
    ]
    print(
        json.dumps(
            {
                "variants": len(prompts),
                "records_per_variant": len(records),
                "calls": sum(p["total_calls"] for p in plans),
                "estimated_cost": sum(p["estimated_cost"] for p in plans),
            },
            indent=2,
        )
    )
    if args.run:
        if sum(plan["estimated_cost"] for plan in plans) > args.max_cost:
            parser.error("Estimated combined cost exceeds --max-cost")
        result = run_prompt_ablation(records, config, prompts)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
