"""The judge client: prompting, defensive parsing, caching, cost tracking.

Every model call in the tool goes through here, so the cache, the cost total and
the audit trail are all in one place.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from judge_audit.cache import Cache, request_key
from judge_audit.config import JudgeConfig

INVALID = "invalid"

# "Answer: B", "the winner is (a)", "Verdict - A".
_LABELLED = re.compile(
    r"\b(?:answer|option|response|assistant|model|choice|verdict|winner|better)\b"
    r"[\s:\-\u2013]*(?:is\s*)?[\[\(\*\"']?\s*([ab])\b",
    re.IGNORECASE,
)
# A bare letter, possibly wrapped in brackets, quotes or markdown emphasis.
_BARE = re.compile(r"[\[\(\*\"'`]*\b([ab])\b[\]\)\*\"'`.,:!]*", re.IGNORECASE)

# Above this length, a bare "a" is more likely the English article than a
# verdict, so the bare-letter rule only applies to short responses.
_SHORT_RESPONSE_LIMIT = 40

# Reasoning models wrap their scratchpad in tags before the real answer.
_REASONING = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_REASONING = re.compile(r"^\s*<(think|thinking|reasoning)>.*", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Remove a reasoning model's scratchpad from generated text.

    Only used for generation, not for verdicts. Padding written by a reasoning
    model otherwise carries the whole chain of thought into the answer under
    test, which would measure something else entirely.
    """
    cleaned = _REASONING.sub("", text)
    if _UNCLOSED_REASONING.match(cleaned):
        # The block never closed, so there is no usable answer after it.
        return ""
    return cleaned.strip()


@dataclass
class Verdict:
    """One judgement, with enough context to audit it later."""

    choice: str  # "a", "b" or "invalid"
    raw: str
    parse_status: str  # "ok", "unparseable" or "error"
    model: str
    tag: str = ""
    cached: bool = False

    @property
    def valid(self) -> bool:
        return self.choice in ("a", "b")


def parse_verdict(text: str) -> tuple[str, str]:
    """Turn a raw model response into a verdict.

    Anything ambiguous returns `invalid`. Guessing here would quietly move every
    number on the scorecard, which is the parser artifact the literature warns
    about, so an unreadable response is reported rather than resolved.
    """
    if text is None:
        return INVALID, "unparseable"
    stripped = text.strip()
    if not stripped:
        return INVALID, "unparseable"

    # Models that follow the instruction land here: a single letter, maybe
    # wrapped in punctuation or emphasis.
    compact = stripped.strip("*`\"'[]() \t.:")
    if compact.lower() in ("a", "b"):
        return compact.lower(), "ok"

    # Otherwise try the last non-empty line first, since a reasoning model puts
    # its conclusion at the end, then fall back to the whole response.
    lines = [line for line in stripped.splitlines() if line.strip()]
    if lines:
        choice = _extract(lines[-1])
        if choice:
            return choice, "ok"
    choice = _extract(stripped)
    if choice:
        return choice, "ok"
    return INVALID, "unparseable"


def _extract(text: str) -> str | None:
    labelled = _LABELLED.findall(text)
    if labelled:
        # The last labelled mention is the model's final word on it.
        return labelled[-1].lower()
    compact = text.strip().strip("*`\"'[]() \t.:")
    if compact.lower() in ("a", "b"):
        return compact.lower()
    if len(text) <= _SHORT_RESPONSE_LIMIT:
        # Accept a bare letter only when the short response names exactly one.
        found = {match.lower() for match in _BARE.findall(text)}
        if len(found) == 1:
            return found.pop()
    return None


def litellm_complete(model: str, messages: list[dict], temperature: float, seed: int) -> dict:
    """Default transport. Imported lazily so the library works without a key."""
    import litellm

    response = litellm.completion(
        model=model, messages=messages, temperature=temperature, seed=seed
    )
    usage = getattr(response, "usage", None)
    return {
        "text": response.choices[0].message.content or "",
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
    }


class CostLimitExceeded(RuntimeError):
    """Raised when a run would spend more than the configured ceiling."""


@dataclass
class Usage:
    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    by_model: dict[str, dict[str, float]] = field(default_factory=dict)


class JudgeClient:
    """Calls models, caches responses, counts what it spends.

    `complete` is injectable so the whole test suite runs offline against a fake.
    """

    def __init__(
        self,
        config: JudgeConfig,
        complete: Callable[..., dict] | None = None,
        cache: Cache | None = None,
    ) -> None:
        self.config = config
        self.cache = cache if cache is not None else Cache(config.cache_dir, config.use_cache)
        self._complete = complete or litellm_complete
        self.usage = Usage()
        self.trail: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def judge(
        self,
        prompt: str,
        answer_a: str,
        answer_b: str,
        tag: str = "",
        model: str | None = None,
        temperature: float | None = None,
        repeat: int = 0,
    ) -> Verdict:
        """Ask one judge which answer is better."""
        model = model or self.config.judge_model
        filled = self.config.prompt_template.format(
            prompt=prompt, answer_a=answer_a, answer_b=answer_b
        )
        text, cached, status = self._call(
            model=model,
            messages=[{"role": "user", "content": filled}],
            temperature=self.config.temperature if temperature is None else temperature,
            tag=tag,
            repeat=repeat,
        )
        if status == "error":
            verdict = Verdict(INVALID, text, "error", model, tag, cached)
        else:
            choice, parse_status = parse_verdict(text)
            verdict = Verdict(choice, text, parse_status, model, tag, cached)
        with self._lock:
            self.trail.append(asdict(verdict))
        return verdict

    def generate(
        self,
        instruction: str,
        tag: str = "",
        model: str | None = None,
        temperature: float = 0.7,
        repeat: int = 0,
    ) -> str:
        """Free text generation, used for padding and for generator answers.

        Unlike verdicts, successful generations are not recorded in the trail;
        the experiments store the generated text in their own result rows.
        """
        text, _, status = self._call(
            model=model or self.config.padding_model,
            messages=[{"role": "user", "content": instruction}],
            temperature=temperature,
            tag=tag,
            repeat=repeat,
        )
        return "" if status == "error" else strip_reasoning(text)

    def _call(
        self, model: str, messages: list[dict], temperature: float, tag: str, repeat: int
    ) -> tuple[str, bool, str]:
        key = request_key(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "seed": self.config.seed,
                "repeat": repeat,
            }
        )
        hit = self.cache.get(key)
        if hit is not None:
            with self._lock:
                self.usage.cached_calls += 1
            return hit.get("text", ""), True, hit.get("status", "ok")

        last_error: Exception | None = None
        for attempt in range(self.config.max_retries):
            try:
                result = self._complete(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    seed=self.config.seed + repeat,
                )
                break
            except Exception as exc:  # transport errors are retryable
                last_error = exc
                if attempt < self.config.max_retries - 1:
                    # Exponential backoff, capped at 8 seconds so a long retry
                    # chain cannot stall a whole concurrent batch.
                    time.sleep(min(2**attempt, 8) * self.config.retry_base_delay)
        else:
            with self._lock:
                self.trail.append({"tag": tag, "model": model, "error": str(last_error)})
            return f"call failed: {last_error}", False, "error"

        text = result.get("text", "")
        self._account(model, result)
        self.cache.set(key, {"text": text, "status": "ok", "model": model})
        if self.usage.cost > self.config.max_cost:
            raise CostLimitExceeded(
                f"spent {self.usage.cost:.2f} dollars, over the {self.config.max_cost:.2f} limit. "
                "Raise it with --max-cost."
            )
        return text, False, "ok"

    def _account(self, model: str, result: dict) -> None:
        prompt_tokens = int(result.get("prompt_tokens", 0) or 0)
        completion_tokens = int(result.get("completion_tokens", 0) or 0)
        cost = price(model, prompt_tokens, completion_tokens)
        with self._lock:
            self.usage.calls += 1
            self.usage.prompt_tokens += prompt_tokens
            self.usage.completion_tokens += completion_tokens
            self.usage.cost += cost
            entry = self.usage.by_model.setdefault(
                model, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
            )
            entry["calls"] += 1
            entry["prompt_tokens"] += prompt_tokens
            entry["completion_tokens"] += completion_tokens
            entry["cost"] += cost


def price(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Cost in dollars, or 0.0 when the model has no published price.

    Self hosted and unlisted models are the normal case for this tool, so the
    price list is checked first rather than letting the lookup raise and log.
    """
    try:
        import litellm

        known = getattr(litellm, "model_cost", {}) or {}
        if model not in known and model.split("/")[-1] not in known:
            return 0.0
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        )
        return float(prompt_cost + completion_cost)
    except Exception:
        return 0.0


def run_parallel(function: Callable[[Any], Any], items: list, concurrency: int) -> list:
    """Map over items, preserving order. Judge calls are network bound, so
    threads are enough and keep the call sites synchronous."""
    if concurrency <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(function, items))
