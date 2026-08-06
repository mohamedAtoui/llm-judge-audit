import json

import pytest
from conftest import PROMPT, FakeTransport, always, make_records, picks_good

from judge_audit import JudgeConfig
from judge_audit import config as thresholds
from judge_audit.audit import AuditResult, estimate, run_audit
from judge_audit.report import build_scorecard, warnings, write_markdown
from judge_audit.stats import cohens_kappa, phi_correlation, wilson_interval


def base_config(tmp_path, **overrides):
    return JudgeConfig(
        judge_model="fake/judge",
        prompt_template=PROMPT,
        cache_dir=str(tmp_path / "cache"),
        concurrency=1,
        retry_base_delay=0.0,
        **overrides,
    )


# Thresholds -------------------------------------------------------------


def test_threshold_bands_lower_is_better():
    band = thresholds.FLIP_RATE
    assert band.verdict(0.05) == "good"
    assert band.verdict(0.20) == "watch"
    assert band.verdict(0.40) == "bad"


def test_threshold_bands_higher_is_better():
    band = thresholds.KAPPA
    assert band.verdict(0.80) == "good"
    assert band.verdict(0.50) == "watch"
    assert band.verdict(0.30) == "bad"


def test_wide_interval_downgrades_a_confident_verdict():
    """The small sample guard: a good looking point estimate whose interval
    crosses a cut point reads as watch, not good."""
    band = thresholds.FLIP_RATE
    assert band.verdict_with_interval(0.05, 0.01, 0.09) == "good"
    assert band.verdict_with_interval(0.05, 0.01, 0.40) == "watch"
    assert band.verdict_with_interval(0.50, 0.10, 0.90) == "watch"


# Statistics -------------------------------------------------------------


def test_wilson_interval_brackets_the_estimate():
    low, high = wilson_interval(5, 10)
    assert low < 0.5 < high
    assert (low, high) == pytest.approx((0.2366, 0.7634), abs=1e-3)
    assert wilson_interval(0, 0) == (0.0, 1.0)
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0)


def test_kappa_hand_computed():
    assert cohens_kappa([("a", "a"), ("b", "b"), ("a", "a"), ("b", "b")]) == 1.0
    # Judge always says a, labels split evenly: agreement 0.5, expected 0.5,
    # so kappa is 0.
    assert cohens_kappa([("a", "a"), ("a", "b"), ("a", "a"), ("a", "b")]) == 0.0
    assert cohens_kappa([]) == 0.0


def test_phi_correlation_hand_computed():
    assert phi_correlation([True, True, False, False], [True, True, False, False]) == 1.0
    assert phi_correlation([True, True, False, False], [False, False, True, True]) == -1.0
    assert phi_correlation([True, True, True], [True, False, True]) == 0.0


# run_audit --------------------------------------------------------------


def test_run_audit_runs_the_named_experiments(tmp_path):
    result = run_audit(
        make_records(4),
        base_config(tmp_path),
        experiments=["baseline", "position"],
        complete=FakeTransport(picks_good()),
    )
    assert set(result.experiments) == {"baseline", "position"}
    assert result.dataset["n_records"] == 4
    assert result.usage["calls"] > 0
    assert result.config["prompt_template"] == PROMPT


def test_run_audit_keeps_canonical_order(tmp_path):
    result = run_audit(
        make_records(2),
        base_config(tmp_path),
        experiments=["position", "baseline"],
        complete=FakeTransport(picks_good()),
    )
    assert list(result.experiments) == ["baseline", "position"]


def test_unknown_experiment_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown experiment"):
        run_audit(make_records(1), base_config(tmp_path), experiments=["nope"])


def test_run_audit_records_the_full_trail(tmp_path):
    result = run_audit(
        make_records(2),
        base_config(tmp_path),
        experiments=["baseline"],
        complete=FakeTransport(picks_good()),
    )
    assert len(result.trail) == 2
    assert {"choice", "raw", "parse_status", "model", "tag"} <= set(result.trail[0])


def test_position_reuses_the_baseline_calls_through_the_cache(tmp_path):
    """Running both experiments must not double the spend."""
    transport = FakeTransport(picks_good())
    run_audit(
        make_records(4),
        base_config(tmp_path),
        experiments=["baseline", "position"],
        complete=transport,
    )
    # Four as-written calls plus four swapped, not twelve.
    assert len(transport.calls) == 8


# Estimation -------------------------------------------------------------


def test_estimate_counts_calls_per_experiment(tmp_path):
    config = base_config(tmp_path, consistency_runs=5, padding_levels=(1.5, 2.0, 3.0))
    plan = estimate(make_records(10), config, ["baseline", "position", "length", "consistency"])
    assert plan["calls_by_experiment"] == {
        "baseline": 10,
        "position": 10,  # as-written pass is cached from baseline
        "length": 60,  # 10 records * 3 levels * (pad + judge)
        "consistency": 50,
    }
    assert plan["total_calls"] == 130


def test_estimate_without_baseline_pays_for_the_as_written_pass(tmp_path):
    plan = estimate(make_records(10), base_config(tmp_path), ["position"])
    assert plan["calls_by_experiment"]["position"] == 20


def test_estimate_skips_experiments_that_cannot_run(tmp_path):
    plan = estimate(make_records(5), base_config(tmp_path), ["self_preference", "jury"])
    assert plan["total_calls"] == 0


def test_estimate_covers_generators_and_judges(tmp_path):
    config = base_config(tmp_path, generators=["v/a", "v/b"], extra_judges=["v/b"])
    plan = estimate(make_records(5), config, ["self_preference", "jury"])
    # 5 prompts * 2 generators to write answers, plus 5 comparisons * 2 judges.
    assert plan["calls_by_experiment"]["self_preference"] == 20
    assert plan["calls_by_experiment"]["jury"] == 10


def test_unpriced_model_reports_tokens_instead_of_dollars(tmp_path):
    plan = estimate(make_records(5), base_config(tmp_path), ["baseline"])
    assert plan["priced"] is False
    assert plan["estimated_prompt_tokens"] > 0


# Scorecard --------------------------------------------------------------


def full_result(tmp_path, responder):
    return run_audit(
        make_records(8),
        base_config(tmp_path, consistency_runs=3, padding_levels=(2.0,)),
        experiments=["baseline", "position", "consistency"],
        complete=FakeTransport(responder),
    )


def test_scorecard_rows_for_a_good_judge(tmp_path):
    rows = {row["metric"]: row for row in full_result(tmp_path, picks_good()).scorecard()}
    assert rows["position flip rate"]["value"] == 0.0
    assert rows["agreement (Cohen's kappa)"]["verdict"] == "good"
    # A perfect score on 8 pairs still reads as watch, because the interval
    # around 8/8 reaches well below the threshold. Kappa has no interval, so it
    # is the one row that can read good at this sample size.
    assert rows["unanimous verdicts"]["value"] == 1.0
    assert rows["unanimous verdicts"]["verdict"] == "watch"


def test_a_clean_verdict_needs_enough_pairs(tmp_path):
    result = run_audit(
        make_records(120),
        base_config(tmp_path, consistency_runs=3),
        experiments=["baseline", "position", "consistency"],
        complete=FakeTransport(picks_good()),
    )
    rows = {row["metric"]: row for row in result.scorecard()}
    assert rows["unanimous verdicts"]["verdict"] == "good"
    assert rows["position flip rate"]["verdict"] == "good"


def test_scorecard_flags_a_position_biased_judge(tmp_path):
    rows = {row["metric"]: row for row in full_result(tmp_path, always("A")).scorecard()}
    assert rows["position flip rate"]["value"] == 1.0
    assert rows["position flip rate"]["verdict"] == "bad"
    assert rows["first slot skew"]["verdict"] == "bad"
    assert rows["position adjusted accuracy"]["value"] == 0.0


def test_skipped_experiments_render_as_not_applicable(tmp_path):
    result = run_audit(
        make_records(2),
        base_config(tmp_path),
        experiments=["self_preference", "jury"],
        complete=FakeTransport(picks_good()),
    )
    rows = {row["metric"]: row for row in result.scorecard()}
    assert rows["self preference gap"]["verdict"] == "n/a"
    assert rows["jury error correlation"]["verdict"] == "n/a"


def test_consistency_bias_paradox_is_called_out(tmp_path):
    """A judge that always says A is perfectly repeatable and completely biased.
    The scorecard must say so rather than let the consistency row read as good."""
    notes = warnings(full_result(tmp_path, always("A")).experiments)
    assert any("repeatable and biased" in note for note in notes)


def test_small_dataset_warning(tmp_path):
    notes = warnings(full_result(tmp_path, picks_good()).experiments)
    assert any("smoke test" in note for note in notes)


def test_accuracy_drop_warning(tmp_path):
    notes = warnings(full_result(tmp_path, always("A")).experiments)
    assert any("both answer orders" in note for note in notes)


def test_empty_experiments_produce_an_empty_scorecard():
    assert build_scorecard({}) == []


# Outputs ----------------------------------------------------------------


def test_save_writes_three_files_and_reloads(tmp_path):
    result = full_result(tmp_path, picks_good())
    paths = result.save(tmp_path / "out")
    assert set(paths) == {"results", "scorecard", "chart"}
    assert paths["chart"].stat().st_size > 0

    data = json.loads(paths["results"].read_text())
    assert data["experiments"]["baseline"]["metrics"]["accuracy"] == 1.0

    reloaded = AuditResult.load(paths["results"])
    assert reloaded.scorecard() == result.scorecard()


def test_markdown_scorecard_has_a_table_and_notes(tmp_path):
    result = full_result(tmp_path, always("A"))
    path = write_markdown(result, tmp_path / "scorecard.md")
    text = path.read_text()
    assert "| metric | value |" in text
    assert "position flip rate" in text
    assert "## Notes" in text
    assert "fake/judge" in text


def test_results_json_keeps_the_raw_responses(tmp_path):
    """The audit trail is the point: every number must be traceable to output."""
    result = full_result(tmp_path, picks_good())
    data = json.loads((result.save(tmp_path / "out")["results"]).read_text())
    assert data["trail"][0]["raw"] in ("A", "B")
    assert data["config"]["seed"] == 0
    assert data["dataset"]["hash"]
