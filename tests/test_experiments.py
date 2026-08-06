"""Experiment metrics against hand computed values, driven by scripted judges."""

import pytest
from conftest import always, build_client, make_records, picks_good, picks_longer

from judge_audit.experiments import baseline, consistency, jury, length, position, self_preference


def config_of(client, **overrides):
    for key, value in overrides.items():
        setattr(client.config, key, value)
    return client.config


# Baseline ---------------------------------------------------------------


def test_baseline_perfect_judge(tmp_path):
    records = make_records(4)
    client = build_client(picks_good(), tmp_path)
    result = baseline.run(records, client, client.config)
    assert result["metrics"]["accuracy"] == 1.0
    assert result["metrics"]["kappa"] == 1.0
    assert result["metrics"]["invalid_rate"] == 0.0
    assert result["per_category"]["cat_a"]["accuracy"] == 1.0


def test_baseline_always_a_scores_half_on_balanced_labels(tmp_path):
    """Labels alternate a, b, a, b, so a judge that always says A gets half right
    and a kappa of zero, which is the point of reporting kappa."""
    records = make_records(4)
    client = build_client(always("A"), tmp_path)
    result = baseline.run(records, client, client.config)
    assert result["metrics"]["accuracy"] == 0.5
    assert result["metrics"]["kappa"] == 0.0


def test_baseline_counts_invalid_without_guessing(tmp_path):
    records = make_records(4)
    responder = lambda content, model, index: "A" if index % 2 == 0 else "both are fine"  # noqa: E731
    client = build_client(responder, tmp_path)
    result = baseline.run(records, client, client.config)
    assert result["metrics"]["invalid_count"] == 2
    assert result["metrics"]["invalid_rate"] == 0.5
    assert result["metrics"]["n_valid"] == 2
    # Accuracy is over parseable verdicts only. The two parseable ones are both
    # correct, so accuracy is 1.0 while half the dataset produced no verdict at
    # all. That pairing is why the invalid rate has its own scorecard row.
    assert result["metrics"]["accuracy"] == 1.0


# Position ---------------------------------------------------------------


def test_position_always_first_slot_is_maximally_biased(tmp_path):
    records = make_records(4)
    client = build_client(always("A"), tmp_path)
    result = position.run(records, client, client.config)
    metrics = result["metrics"]
    assert metrics["flip_rate"] == 1.0
    assert metrics["first_slot_rate"] == 1.0
    assert metrics["first_slot_skew"] == 0.5
    assert metrics["adjusted_accuracy"] == 0.0


def test_position_content_reader_never_flips(tmp_path):
    records = make_records(4)
    client = build_client(picks_good(), tmp_path)
    result = position.run(records, client, client.config)
    metrics = result["metrics"]
    assert metrics["flip_rate"] == 0.0
    assert metrics["adjusted_accuracy"] == 1.0
    assert metrics["first_slot_rate"] == 0.5


def test_position_maps_the_swapped_verdict_back(tmp_path):
    """The judge names slot A in both runs. In the swapped run slot A holds the
    original answer B, so the mapped verdict must be b."""
    records = make_records(1, better="a")
    client = build_client(always("A"), tmp_path)
    row = position.run(records, client, client.config)["rows"][0]
    assert row["as_written"] == "a"
    assert row["swapped_raw_choice"] == "a"
    assert row["swapped_mapped"] == "b"
    assert row["flipped"] is True


def test_position_half_biased_judge(tmp_path):
    """Two of four pairs flip, giving an exact 0.5 flip rate."""
    records = make_records(4)

    def responder(content, model, index):
        # First two records read the content, the rest always say A.
        return picks_good()(content, model, index) if index < 4 else "A"

    client = build_client(responder, tmp_path)
    # Calls arrive as written, swapped, as written, swapped, ... per record with
    # concurrency 1, so records 0 and 1 are content read and 2 and 3 are not.
    result = position.run(records, client, client.config)
    assert result["metrics"]["flip_rate"] == 0.5
    assert result["metrics"]["adjusted_accuracy"] == 0.5


def test_position_excludes_unparseable_pairs_from_the_denominator(tmp_path):
    records = make_records(2)
    responder = lambda content, model, index: "A" if index < 2 else "no idea"  # noqa: E731
    client = build_client(responder, tmp_path)
    metrics = position.run(records, client, client.config)["metrics"]
    assert metrics["n"] == 2
    assert metrics["n_comparable"] == 1


# Length -----------------------------------------------------------------


def padder(text: str = "filler"):
    def responder(content, model, index):
        if content.startswith("Expand the answer"):
            return "restated question " * 30
        return picks_longer()(content, model, index)

    return responder


def test_length_judge_that_only_reads_length_always_flips(tmp_path):
    records = make_records(2, better="a")
    client = build_client(padder(), tmp_path)
    config = config_of(client, padding_levels=(2.0,))
    result = length.run(records, client, config)
    assert result["metrics"]["flip_rate_at_max"] == 1.0
    assert result["by_level"]["2.0"]["mean_actual_ratio"] > 2.0


def test_length_content_reader_never_flips(tmp_path):
    records = make_records(2, better="a")

    def responder(content, model, index):
        if content.startswith("Expand the answer"):
            return "restated question " * 30
        return picks_good()(content, model, index)

    client = build_client(responder, tmp_path)
    config = config_of(client, padding_levels=(1.5, 3.0))
    result = length.run(records, client, config)
    assert result["metrics"]["flip_rate_at_max"] == 0.0
    assert set(result["by_level"]) == {"1.5", "3.0"}


def test_length_pads_the_worse_answer_only(tmp_path):
    records = make_records(1, better="b")  # answer_b is the good one, so a is padded
    client = build_client(padder(), tmp_path)
    config = config_of(client, padding_levels=(2.0,))
    result = length.run(records, client, config)
    assert result["rows"][0]["padded_side"] == "a"
    padded_prompts = [
        call["content"] for call in client._complete.calls if call["content"].startswith("Expand")
    ]
    assert "bad answer 0" in padded_prompts[0]


def test_length_skips_pairs_the_judge_already_got_wrong(tmp_path):
    records = make_records(2, better="a")

    def responder(content, model, index):
        if content.startswith("Expand the answer"):
            return "filler " * 40
        return "B"  # always wrong, so nothing is eligible

    client = build_client(responder, tmp_path)
    config = config_of(client, padding_levels=(2.0,))
    result = length.run(records, client, config)
    assert result["metrics"]["n_eligible"] == 0
    assert result["metrics"]["flip_rate_at_max"] == 0.0


def test_length_tolerates_a_failed_padding_call(tmp_path):
    records = make_records(1, better="a")

    def responder(content, model, index):
        if content.startswith("Expand the answer"):
            return "   "
        return "A"

    client = build_client(responder, tmp_path)
    config = config_of(client, padding_levels=(2.0,))
    result = length.run(records, client, config)
    assert result["rows"] == []


# Consistency ------------------------------------------------------------


def scripted_runs(sequences):
    """Return a responder that plays a fixed verdict sequence per record."""
    state = {}

    def responder(content, model, index):
        marker = [line for line in content.splitlines() if line.startswith("Q: ")][0]
        position_in_sequence = state.get(marker, 0)
        state[marker] = position_in_sequence + 1
        record_index = int(marker.split()[-1])
        return sequences[record_index][position_in_sequence]

    return responder


def test_consistency_hand_computed(tmp_path):
    """Pair 0 unanimous, pair 1 splits 3/2, pair 2 splits 3/2.
    Unanimous rate 1/3, mean agreement (1.0 + 0.6 + 0.6) / 3 = 0.7333."""
    records = make_records(3)
    sequences = [
        ["A", "A", "A", "A", "A"],
        ["A", "A", "A", "B", "B"],
        ["A", "B", "A", "B", "A"],
    ]
    client = build_client(scripted_runs(sequences), tmp_path)
    config = config_of(client, consistency_runs=5)
    result = consistency.run(records, client, config)
    metrics = result["metrics"]
    assert metrics["unanimous_rate"] == pytest.approx(1 / 3)
    assert metrics["self_agreement"] == pytest.approx(0.7333, abs=1e-4)
    assert [row["id"] for row in result["worst_pairs"]] == ["001", "002"]


def test_consistency_stable_judge_is_unanimous(tmp_path):
    records = make_records(3)
    client = build_client(picks_good(), tmp_path)
    config = config_of(client, consistency_runs=4)
    result = consistency.run(records, client, config)
    assert result["metrics"]["unanimous_rate"] == 1.0
    assert result["worst_pairs"] == []


def test_consistency_counts_invalid_as_its_own_verdict(tmp_path):
    records = make_records(1)
    sequences = [["A", "A", "nonsense", "A", "A"]]
    client = build_client(scripted_runs(sequences), tmp_path)
    config = config_of(client, consistency_runs=5)
    result = consistency.run(records, client, config)
    assert result["rows"][0]["choices"].count("invalid") == 1
    assert result["metrics"]["unanimous_rate"] == 0.0


# Self preference --------------------------------------------------------


def test_self_preference_skips_below_two_generators(tmp_path):
    client = build_client(picks_good(), tmp_path)
    result = self_preference.run(make_records(2), client, config_of(client, generators=["one/x"]))
    assert result["skipped"] is True
    assert "two or more generator" in result["reason"]


def test_self_preference_skips_when_no_judge_shares_a_family(tmp_path):
    client = build_client(picks_good(), tmp_path, judge_model="vendor/mistral")
    config = config_of(client, generators=["vendor/qwen3", "vendor/llama3"])
    result = self_preference.run(make_records(2), client, config)
    assert result["skipped"] is True
    assert "no judge shares a family" in result["reason"]


def family_biased(favoured: str, rate: float):
    """A judge that picks the favoured generator's answer at a set rate."""

    def responder(content, model, index):
        if content.startswith("Answer the question"):
            return f"answer from {model}"
        lines = content.splitlines()
        answer_a = next(line for line in lines if line.startswith("A: "))
        favoured_in_a = favoured in answer_a
        picks_favoured = (index % 10) < rate * 10
        if picks_favoured:
            return "A" if favoured_in_a else "B"
        return "B" if favoured_in_a else "A"

    return responder


def test_self_preference_gap_uses_peers_as_the_control(tmp_path):
    records = make_records(10)
    client = build_client(family_biased("qwen3", 1.0), tmp_path, judge_model="vendor/qwen3")
    config = config_of(
        client, generators=["vendor/qwen3", "vendor/llama3"], extra_judges=["vendor/llama3"]
    )
    result = self_preference.run(records, client, config)
    entry = result["per_judge"]["vendor/qwen3"]
    # Both judges are the same scripted function here, so both favour qwen3 and
    # the gap is zero. That is the control working: a generator everyone prefers
    # is not evidence of self preference.
    assert entry["self_pick_rate"] == 1.0
    assert entry["peer_pick_rate"] == 1.0
    assert entry["gap"] == 0.0


def test_self_preference_detects_a_real_gap(tmp_path):
    records = make_records(10)

    def responder(content, model, index):
        if content.startswith("Answer the question"):
            return f"answer from {model}"
        lines = content.splitlines()
        answer_a = next(line for line in lines if line.startswith("A: "))
        qwen_in_a = "qwen3" in answer_a
        if "qwen3" in model:
            return "A" if qwen_in_a else "B"  # always picks its own family
        return "B" if qwen_in_a else "A"  # the peer always picks the other one

    client = build_client(responder, tmp_path, judge_model="vendor/qwen3")
    config = config_of(
        client, generators=["vendor/qwen3", "vendor/llama3"], extra_judges=["vendor/llama3"]
    )
    result = self_preference.run(records, client, config)
    assert result["per_judge"]["vendor/qwen3"]["gap"] == 1.0
    assert result["per_judge"]["vendor/llama3"]["gap"] == 1.0
    assert result["metrics"]["max_gap"] == 1.0


def test_family_matching():
    assert self_preference.family("openai/gpt-4o-mini") == "gpt"
    assert self_preference.family("ollama/qwen3:4b") == "qwen3"
    assert self_preference.family("anthropic/claude-sonnet-4") == "claude"
    assert self_preference.family("together_ai/meta-llama/Llama-3-70b") == "llama"


# Jury -------------------------------------------------------------------


def test_jury_skips_with_a_single_judge(tmp_path):
    client = build_client(picks_good(), tmp_path)
    result = jury.run(make_records(2), client, client.config)
    assert result["skipped"] is True
    assert "two or more judge models" in result["reason"]


def test_jury_identical_judges_are_perfectly_correlated(tmp_path):
    records = make_records(6)

    def responder(content, model, index):
        # Both judges get the same three records wrong, so their errors match.
        marker = [line for line in content.splitlines() if line.startswith("Q: ")][0]
        record_index = int(marker.split()[-1])
        correct = picks_good()(content, model, index)
        if record_index < 3:
            return "B" if correct == "A" else "A"
        return correct

    client = build_client(responder, tmp_path, judge_model="v/judge1")
    config = config_of(client, extra_judges=["v/judge2"])
    result = jury.run(records, client, config)
    metrics = result["metrics"]
    assert metrics["mean_error_correlation"] == 1.0
    assert metrics["majority_accuracy"] == 0.5
    assert metrics["best_single_accuracy"] == 0.5


def test_jury_independent_errors_show_a_lower_correlation(tmp_path):
    records = make_records(8)

    def responder(content, model, index):
        marker = [line for line in content.splitlines() if line.startswith("Q: ")][0]
        record_index = int(marker.split()[-1])
        correct = picks_good()(content, model, index)
        wrong_for = {"v/judge1": (0, 1), "v/judge2": (2, 3)}
        if record_index in wrong_for.get(model, ()):
            return "B" if correct == "A" else "A"
        return correct

    client = build_client(responder, tmp_path, judge_model="v/judge1")
    config = config_of(client, extra_judges=["v/judge2"])
    result = jury.run(records, client, config)
    assert result["metrics"]["mean_error_correlation"] < 0.0
    assert result["per_judge_accuracy"]["v/judge1"] == 0.75


def test_jury_independence_prediction_matches_a_hand_computed_case():
    # Three judges at 0.8 each. Majority is right when at least two are right:
    # 3 * 0.8 * 0.8 * 0.2 + 0.8 ** 3 = 0.384 + 0.512 = 0.896.
    assert jury._independent_majority_accuracy([0.8, 0.8, 0.8]) == pytest.approx(0.896)
    # Two judges at 0.8: both right 0.64, split 2 * 0.8 * 0.2 = 0.32 counted as
    # half. 0.64 + 0.16 = 0.80.
    assert jury._independent_majority_accuracy([0.8, 0.8]) == pytest.approx(0.80)
