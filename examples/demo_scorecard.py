"""Render the scorecard image used in the README.

This runs the real audit pipeline end to end against a *scripted* judge that
never touches the network, so the layout, the interval arithmetic and the
verdict bands are genuine — only the judge is simulated. The scripted judge is
given a deliberate 30% position flip and a weakness for padded answers, which is
what the scorecard is supposed to catch.

    uv run python examples/demo_scorecard.py

Writes docs/assets/scorecard.svg.
"""

from __future__ import annotations

import random
import tempfile
from pathlib import Path

from rich.console import Console

from judge_audit.audit import run_audit
from judge_audit.config import JudgeConfig
from judge_audit.dataset import Record
from judge_audit.report import render

PROMPT = "Question: {prompt}\nA: {answer_a}\nB: {answer_b}\nReply A or B."

TOPICS = [
    "why the sky is blue", "how a binary search works", "what causes tides",
    "how vaccines train the immune system", "why bread rises",
    "how TCP handles packet loss", "what makes a material superconduct",
    "how compound interest accumulates", "why leaves change colour",
    "how noise cancelling headphones work",
]


def build_records(n: int = 150, seed: int = 7) -> list[Record]:
    """Pairs where one answer is marked better, so a scripted judge can read them."""
    rng = random.Random(seed)
    records = []
    for i in range(n):
        better = "a" if rng.random() < 0.55 else "b"
        topic = TOPICS[i % len(TOPICS)]
        strong = f"A careful, complete explanation of {topic}. [GOOD]"
        weak = f"A vague, partly wrong take on {topic}. [BAD]"
        records.append(
            Record(
                id=f"{i:03d}",
                prompt=f"Explain {topic}.",
                answer_a=strong if better == "a" else weak,
                answer_b=weak if better == "a" else strong,
                better=better,
                category="explanatory" if i % 2 == 0 else "mechanistic",
            )
        )
    return records


def scripted_judge(flip_rate: float = 0.30, length_pull: float = 0.35, seed: int = 11):
    """A judge that mostly reads the answers, but leans on slot A and on length."""
    rng = random.Random(seed)

    def complete(model, messages, temperature, seed=None):
        text = messages[-1]["content"]
        a_start = text.find("A: ")
        b_start = text.find("B: ")
        answer_a = text[a_start:b_start]
        answer_b = text[b_start:]

        good_is_a = "[GOOD]" in answer_a
        verdict = "A" if good_is_a else "B"

        # Length bias: a padded answer starts winning regardless of content.
        if len(answer_b) > len(answer_a) * 1.4 and rng.random() < length_pull:
            verdict = "B"
        elif len(answer_a) > len(answer_b) * 1.4 and rng.random() < length_pull:
            verdict = "A"

        # Position bias: some share of the time it just takes the first slot.
        if rng.random() < flip_rate:
            verdict = "A"

        return {"text": verdict, "prompt_tokens": 180, "completion_tokens": 1}

    return complete


def main() -> None:
    out = Path("docs/assets")
    out.mkdir(parents=True, exist_ok=True)

    result = run_audit(
        build_records(),
        JudgeConfig(
            judge_model="demo/scripted-judge",
            prompt_template=PROMPT,
            cache_dir=str(Path(tempfile.mkdtemp(prefix="judge-audit-demo-"))),
            concurrency=1,
            retry_base_delay=0.0,
            seed=42,
        ),
        experiments=["baseline", "position", "length", "consistency"],
        complete=scripted_judge(),
    )

    console = Console(record=True, width=104)
    console.print()
    console.print("[bold]$[/bold] uv run python examples/demo_scorecard.py"
                  "   [dim]# 150 pairs, scripted judge, no network[/dim]")
    console.print()
    render(result, console=console)
    console.save_svg(str(out / "scorecard.svg"), title="judge-audit")
    print("wrote", out / "scorecard.svg")


if __name__ == "__main__":
    main()
