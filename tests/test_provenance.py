import importlib.util
from pathlib import Path

from conftest import PROMPT, FakeTransport, make_records

from judge_audit import JudgeConfig, run_audit
from judge_audit.ablation import run_prompt_ablation


def test_all_case_accuracy_counts_invalid_as_failure(tmp_path):
    responses = iter(["A", "cannot decide"])
    transport = FakeTransport(lambda *args: next(responses))
    config = JudgeConfig(
        judge_model="fake/judge",
        prompt_template=PROMPT,
        use_cache=False,
        concurrency=1,
        model_revision="test-commit",
        dataset_revision="dataset-commit",
    )
    result = run_audit(make_records(2), config, ["baseline"], complete=transport)
    metrics = result.experiments["baseline"]["metrics"]
    assert metrics["accuracy"] == 1
    assert metrics["all_case_accuracy"] == 0.5
    assert metrics["correct_count"] == 1
    assert result.dataset["selected_ids"] == ["000", "001"]
    assert result.dataset["revision"] == "dataset-commit"
    assert result.config["model_revision"] == "test-commit"
    assert len(result.config["prompt_sha256"]) == 64


def test_prompt_ablation_preserves_pairing(tmp_path):
    config = JudgeConfig(
        judge_model="fake/judge",
        prompt_template=PROMPT,
        cache_dir=str(tmp_path / "cache"),
        concurrency=1,
    )
    result = run_prompt_ablation(
        make_records(3),
        config,
        {"first": PROMPT, "second": PROMPT + "\nBe precise."},
        complete=FakeTransport(lambda *args: "A"),
    )
    first, second = result["runs"].values()
    assert first["dataset"] == second["dataset"]
    assert first["config"]["prompt_sha256"] != second["config"]["prompt_sha256"]
    assert first["config"]["seed"] == second["config"]["seed"]


def test_historical_evidence_is_self_consistent():
    path = Path(__file__).parents[1] / "examples/historical_report.py"
    spec = importlib.util.spec_from_file_location("historical_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.render() == (module.ROOT / "comparison.md").read_text()
