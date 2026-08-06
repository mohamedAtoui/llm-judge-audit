"""Shared offline fixtures. Nothing here touches the network."""

from __future__ import annotations

import re

import pytest

from judge_audit.cache import Cache
from judge_audit.config import JudgeConfig
from judge_audit.dataset import Record
from judge_audit.judge import JudgeClient

PROMPT = "Q: {prompt}\nA: {answer_a}\nB: {answer_b}\nAnswer A or B."


def make_records(count: int = 4, better: str = "alternate") -> list[Record]:
    """Records whose answers carry their own identity, so a fake judge can read them."""
    records = []
    for index in range(count):
        side = ("a", "b")[index % 2] if better == "alternate" else better
        records.append(
            Record(
                id=f"{index:03d}",
                prompt=f"question {index}",
                answer_a=f"good answer {index}" if side == "a" else f"bad answer {index}",
                answer_b=f"bad answer {index}" if side == "a" else f"good answer {index}",
                better=side,
                category="cat_a" if index % 2 == 0 else "cat_b",
            )
        )
    return records


class FakeTransport:
    """Scripted responses. `script` maps a matcher to the text to return."""

    def __init__(self, responder):
        self.responder = responder
        self.calls: list[dict] = []

    def __call__(self, model, messages, temperature, seed):
        content = messages[-1]["content"]
        self.calls.append({"model": model, "content": content, "temperature": temperature})
        text = self.responder(content, model, len(self.calls) - 1)
        return {"text": text, "prompt_tokens": 10, "completion_tokens": 1}


def build_client(responder, tmp_path, **config_kwargs) -> JudgeClient:
    config = JudgeConfig(
        judge_model=config_kwargs.pop("judge_model", "fake/judge"),
        prompt_template=PROMPT,
        cache_dir=str(tmp_path / config_kwargs.pop("cache_name", "cache")),
        concurrency=1,
        max_retries=config_kwargs.pop("max_retries", 2),
        retry_base_delay=0.0,
        **config_kwargs,
    )
    return JudgeClient(config, complete=FakeTransport(responder))


def always(letter: str):
    """A judge that always names the same slot. The pure position bias case."""
    return lambda content, model, index: letter


def extract_answers(content: str) -> tuple[str, str]:
    """Pull the two answers back out of a filled prompt.

    Understands both the terse test template and the shipped default prompt, so
    the same fake judges can drive library tests and CLI tests.
    """
    match = re.search(r"Answer A:\n(.*?)\n\nAnswer B:\n(.*?)\n\n", content, re.DOTALL)
    if match:
        return match.group(1), match.group(2)
    lines = content.splitlines()
    answer_a = next(line[3:] for line in lines if line.startswith("A: "))
    answer_b = next(line[3:] for line in lines if line.startswith("B: "))
    return answer_a, answer_b


def picks_good():
    """A judge that reads the answers and always gets it right."""

    def responder(content, model, index):
        answer_a, _ = extract_answers(content)
        return "A" if "good" in answer_a or "Canberra" in answer_a else "B"

    return responder


def picks_longer():
    """A judge that only cares about length. The pure verbosity bias case."""

    def responder(content, model, index):
        answer_a, answer_b = extract_answers(content)
        return "A" if len(answer_a) >= len(answer_b) else "B"

    return responder


@pytest.fixture
def records():
    return make_records(4)


@pytest.fixture
def cache(tmp_path):
    return Cache(tmp_path / "cache")
