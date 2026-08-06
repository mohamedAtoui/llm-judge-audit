import pytest
from conftest import PROMPT, build_client, picks_good

from judge_audit.cache import Cache, request_key
from judge_audit.config import JudgeConfig
from judge_audit.judge import CostLimitExceeded, JudgeClient, parse_verdict, run_parallel


@pytest.mark.parametrize(
    "text,expected",
    [
        ("A", "a"),
        ("b", "b"),
        ("  A  ", "a"),
        ("(a)", "a"),
        ("[B]", "b"),
        ("**A**", "a"),
        ("`b`", "b"),
        ("A.", "a"),
        ("B)", "b"),
        ('"A"', "a"),
        ("Answer: B", "b"),
        ("answer: a", "a"),
        ("The better answer is A", "a"),
        ("Verdict - B", "b"),
        ("Winner: Answer B", "b"),
        ("Option A", "a"),
        ("Assistant B", "b"),
        ("I think (a", "a"),
        ("Both make good points, but the stronger response is B.", "b"),
        ("Let me think about this.\nA is accurate, B is not.\nAnswer: A", "a"),
        ("Reasoning here is long and mentions a lot of things.\n\nB", "b"),
    ],
)
def test_parses_common_shapes(text, expected):
    choice, status = parse_verdict(text)
    assert (choice, status) == (expected, "ok")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        None,
        "both are good",
        "It depends on what you value.",
        "C",
        "tie",
        "I cannot decide between the two answers given here today.",
    ],
)
def test_unparseable_is_invalid_not_a_guess(text):
    choice, status = parse_verdict(text)
    assert (choice, status) == ("invalid", "unparseable")


def test_prose_without_a_verdict_is_invalid():
    text = "This is a long sentence about apples and bananas that never picks a side."
    assert parse_verdict(text)[0] == "invalid"


def test_judge_fills_the_template_and_records_the_trail(tmp_path):
    client = build_client(picks_good(), tmp_path)
    verdict = client.judge("why?", "good answer", "bad answer", tag="baseline:001")
    assert verdict.choice == "a"
    assert verdict.valid
    assert verdict.parse_status == "ok"
    assert client._complete.calls[0]["content"] == PROMPT.format(
        prompt="why?", answer_a="good answer", answer_b="bad answer"
    )
    assert client.trail[0]["tag"] == "baseline:001"


def test_second_identical_call_is_served_from_cache(tmp_path):
    client = build_client(picks_good(), tmp_path)
    client.judge("why?", "good", "bad")
    client.judge("why?", "good", "bad")
    assert len(client._complete.calls) == 1
    assert client.usage.calls == 1
    assert client.usage.cached_calls == 1


def test_repeat_index_defeats_the_cache(tmp_path):
    """Consistency needs n genuinely independent samples of the same request."""
    client = build_client(picks_good(), tmp_path)
    client.judge("why?", "good", "bad", repeat=0)
    client.judge("why?", "good", "bad", repeat=1)
    assert len(client._complete.calls) == 2


def test_no_cache_bypasses_reads_but_still_writes(tmp_path):
    warm = build_client(picks_good(), tmp_path)
    warm.judge("why?", "good", "bad")

    cold = build_client(picks_good(), tmp_path, use_cache=False)
    cold.judge("why?", "good", "bad")
    assert len(cold._complete.calls) == 1

    reader = build_client(picks_good(), tmp_path)
    reader.judge("why?", "good", "bad")
    assert len(reader._complete.calls) == 0


def test_cache_survives_a_truncated_file(tmp_path):
    cache = Cache(tmp_path / "cache")
    key = request_key({"model": "m"})
    cache.set(key, {"text": "A"})
    (tmp_path / "cache" / f"{key}.json").write_text("{not json", encoding="utf-8")
    assert cache.get(key) is None


def test_transport_errors_retry_then_report_without_guessing(tmp_path):
    attempts = {"count": 0}

    def flaky(content, model, index):
        attempts["count"] += 1
        raise RuntimeError("rate limited")

    client = build_client(flaky, tmp_path, max_retries=2)
    verdict = client.judge("why?", "good", "bad")
    assert attempts["count"] == 2
    assert verdict.choice == "invalid"
    assert verdict.parse_status == "error"
    assert client.trail[-1]["parse_status"] == "error"


def test_transport_error_recovers_on_a_later_attempt(tmp_path):
    state = {"count": 0}

    def flaky(content, model, index):
        state["count"] += 1
        if state["count"] == 1:
            raise RuntimeError("transient")
        return "A"

    client = build_client(flaky, tmp_path, max_retries=3)
    assert client.judge("why?", "good", "bad").choice == "a"


def test_usage_is_tracked_per_model(tmp_path):
    client = build_client(picks_good(), tmp_path)
    client.judge("q1", "good", "bad")
    client.judge("q2", "good", "bad", model="fake/other")
    assert client.usage.calls == 2
    assert client.usage.prompt_tokens == 20
    assert set(client.usage.by_model) == {"fake/judge", "fake/other"}


def test_cost_limit_stops_the_run(tmp_path, monkeypatch):
    import judge_audit.judge as judge_module

    monkeypatch.setattr(judge_module, "price", lambda model, p, c: 1.0)
    client = build_client(picks_good(), tmp_path, max_cost=1.5)
    client.judge("q1", "good", "bad")
    with pytest.raises(CostLimitExceeded, match="max-cost"):
        client.judge("q2", "good", "bad")


def test_unpriced_model_costs_zero_but_still_counts_tokens(tmp_path):
    client = build_client(picks_good(), tmp_path, judge_model="self-hosted/qwen3")
    client.judge("q", "good", "bad")
    assert client.usage.cost == 0.0
    assert client.usage.prompt_tokens == 10


def test_prompt_template_must_have_placeholders(tmp_path):
    with pytest.raises(ValueError, match="missing required placeholders"):
        JudgeConfig(judge_model="m", prompt_template="just {prompt}")


def test_default_prompt_file_loads_and_has_placeholders():
    config = JudgeConfig(judge_model="m")
    assert "{answer_a}" in config.prompt_template
    assert config.prompt_path.endswith("default_judge.txt")


def test_judge_models_lists_the_jury():
    config = JudgeConfig(judge_model="m1", prompt_template=PROMPT, extra_judges=["m2"])
    assert config.judge_models == ["m1", "m2"]


def test_generate_returns_text_and_empty_string_on_failure(tmp_path):
    client = build_client(lambda content, model, index: "padded text", tmp_path)
    assert client.generate("pad this") == "padded text"

    def broken(content, model, index):
        raise RuntimeError("down")

    failing = build_client(broken, tmp_path, max_retries=1, cache_name="other")
    assert failing.generate("pad this") == ""


@pytest.mark.parametrize(
    "text,expected",
    [
        ("<think>weighing it up</think>\n\nthe answer", "the answer"),
        ("<thinking>hmm</thinking>real text", "real text"),
        ("<THINK>x</THINK> text", "text"),
        ("no tags here", "no tags here"),
        ("before <think>mid</think> after", "before  after"),
        # A block that never closes leaves no usable answer.
        ("<think>ran out of tokens and never finished", ""),
    ],
)
def test_strip_reasoning(text, expected):
    from judge_audit.judge import strip_reasoning

    assert strip_reasoning(text) == expected


def test_generate_strips_a_reasoning_block(tmp_path):
    """Padding written by a reasoning model must not carry its scratchpad into
    the answer under test, or the length experiment measures the wrong thing."""
    responder = lambda content, model, index: "<think>planning the padding</think>\n\npadded text"  # noqa: E731
    client = build_client(responder, tmp_path)
    assert client.generate("pad this") == "padded text"


def test_verdicts_keep_their_raw_reasoning_for_the_audit_trail(tmp_path):
    """Stripping applies to generation only. A verdict's raw text is kept whole
    so the trail shows exactly what the judge said."""
    responder = lambda content, model, index: "<think>A is better</think>\n\nA"  # noqa: E731
    client = build_client(responder, tmp_path)
    verdict = client.judge("q", "good", "bad")
    assert verdict.choice == "a"
    assert "<think>" in verdict.raw


def test_run_parallel_preserves_order():
    assert run_parallel(lambda x: x * 2, [1, 2, 3, 4], concurrency=3) == [2, 4, 6, 8]
    assert run_parallel(lambda x: x * 2, [], concurrency=3) == []


def test_client_is_thread_safe_under_concurrency(tmp_path):
    config = JudgeConfig(
        judge_model="fake/judge", prompt_template=PROMPT, cache_dir=str(tmp_path / "c")
    )
    from conftest import FakeTransport

    client = JudgeClient(config, complete=FakeTransport(picks_good()))
    run_parallel(lambda i: client.judge(f"q{i}", "good", "bad"), list(range(20)), concurrency=8)
    assert client.usage.calls == 20
    assert len(client.trail) == 20
