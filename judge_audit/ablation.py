"""Paired prompt comparisons on one frozen dataset; no automatic attribution."""

from dataclasses import replace

from judge_audit.audit import run_audit
from judge_audit.config import JudgeConfig


def run_prompt_ablation(
    records, config: JudgeConfig, prompts: dict[str, str], complete=None
) -> dict:
    if len(prompts) < 2:
        raise ValueError("Provide at least two named prompt templates")
    runs = {}
    spent = 0.0
    for name, template in prompts.items():
        variant = replace(
            config,
            prompt_template=template,
            prompt_path=None,
            max_cost=max(0.0, config.max_cost - spent),
        )
        result = run_audit(records, variant, ["baseline", "position"], complete=complete)
        spent += result.usage.get("cost", 0.0)
        runs[name] = result.to_dict()
    return {
        "design": "paired prompts; frozen records, model, seed and temperature",
        "interpretation": (
            "Compare validity and accuracy jointly; "
            "differences do not establish why a model failed."
        ),
        "runs": runs,
    }
