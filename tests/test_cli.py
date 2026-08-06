"""CLI tests. The judge transport is patched, so nothing here makes a call."""

import json

from conftest import FakeTransport, always, picks_good
from typer.testing import CliRunner

from judge_audit import cli
from judge_audit.audit import AuditResult

runner = CliRunner()


def flat(output: str) -> str:
    """Collapse whitespace before matching.

    rich wraps to the terminal width, which differs between a developer's
    terminal and CI, so a phrase can arrive split across two lines.
    """
    return " ".join(output.split())


def patch_transport(monkeypatch, responder):
    transport = FakeTransport(responder)
    monkeypatch.setattr("judge_audit.judge.litellm_complete", transport)
    return transport


def test_dry_run_prints_the_plan_and_sends_nothing(tmp_path, monkeypatch):
    transport = patch_transport(monkeypatch, picks_good())
    result = runner.invoke(
        cli.app,
        [
            "run",
            "--dataset", "data/example.jsonl",
            "--judge-model", "fake/judge",
            "--experiments", "baseline,position",
            "--dry-run",
            "--cache-dir", str(tmp_path / "cache"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "12 records" in flat(result.output)
    assert "model calls" in flat(result.output)
    assert "nothing was sent" in flat(result.output)
    assert transport.calls == []


def test_run_writes_the_three_outputs(tmp_path, monkeypatch):
    patch_transport(monkeypatch, picks_good())
    out = tmp_path / "out"
    result = runner.invoke(
        cli.app,
        [
            "run",
            "--dataset", "data/example.jsonl",
            "--judge-model", "fake/judge",
            "--experiments", "baseline,position",
            "--limit", "4",
            "--output-dir", str(out),
            "--concurrency", "1",
            "--cache-dir", str(tmp_path / "cache"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "results.json").exists()
    assert (out / "scorecard.md").exists()
    assert (out / "chart.png").exists()
    # Assert against the written scorecard, not the rendered table. rich wraps
    # to the terminal width and can break a word inside a cell.
    assert "position flip rate" in (out / "scorecard.md").read_text()


def test_run_reports_a_biased_judge(tmp_path, monkeypatch):
    patch_transport(monkeypatch, always("A"))
    result = runner.invoke(
        cli.app,
        [
            "run",
            "--dataset", "data/example.jsonl",
            "--judge-model", "fake/judge",
            "--experiments", "baseline,position",
            "--limit", "6",
            "--output-dir", str(tmp_path / "out"),
            "--cache-dir", str(tmp_path / "cache"),
        ],
    )
    assert result.exit_code == 0, result.output
    scorecard = (tmp_path / "out" / "scorecard.md").read_text()
    assert "| bad |" in scorecard
    assert "repeatable" in scorecard or "both answer orders" in scorecard


def test_bad_dataset_exits_with_a_message(tmp_path, monkeypatch):
    patch_transport(monkeypatch, picks_good())
    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"id": "1"}\n', encoding="utf-8")
    result = runner.invoke(
        cli.app,
        [
            "run",
            "--dataset", str(broken),
            "--judge-model", "fake/judge",
            "--cache-dir", str(tmp_path / "cache"),
        ],
    )
    assert result.exit_code == 2
    assert "dataset error" in flat(result.output)
    assert "line 1" in flat(result.output)


def test_unknown_experiment_exits_with_a_message(tmp_path, monkeypatch):
    patch_transport(monkeypatch, picks_good())
    result = runner.invoke(
        cli.app,
        [
            "run",
            "--dataset", "data/example.jsonl",
            "--judge-model", "fake/judge",
            "--experiments", "nonsense",
            "--cache-dir", str(tmp_path / "cache"),
        ],
    )
    assert result.exit_code == 2
    assert "unknown experiment" in flat(result.output)


def test_prompt_without_placeholders_is_rejected(tmp_path, monkeypatch):
    patch_transport(monkeypatch, picks_good())
    bad_prompt = tmp_path / "p.txt"
    bad_prompt.write_text("just judge it", encoding="utf-8")
    result = runner.invoke(
        cli.app,
        [
            "run",
            "--dataset", "data/example.jsonl",
            "--judge-model", "fake/judge",
            "--prompt", str(bad_prompt),
            "--cache-dir", str(tmp_path / "cache"),
        ],
    )
    assert result.exit_code == 2
    assert "missing required placeholders" in flat(result.output)


def test_report_rerenders_without_calling_a_model(tmp_path, monkeypatch):
    transport = patch_transport(monkeypatch, picks_good())
    out = tmp_path / "out"
    runner.invoke(
        cli.app,
        [
            "run",
            "--dataset", "data/example.jsonl",
            "--judge-model", "fake/judge",
            "--experiments", "baseline",
            "--limit", "4",
            "--output-dir", str(out),
            "--cache-dir", str(tmp_path / "cache"),
        ],
    )
    calls_after_run = len(transport.calls)

    result = runner.invoke(cli.app, ["report", "--results", str(out / "results.json")])
    assert result.exit_code == 0, result.output
    assert "model calls" in flat(result.output)
    # The point of the command: it re-renders from disk and sends nothing.
    assert len(transport.calls) == calls_after_run
    assert [row["metric"] for row in AuditResult.load(out / "results.json").scorecard()]


def test_report_on_a_missing_file():
    result = runner.invoke(cli.app, ["report", "--results", "nope.json"])
    assert result.exit_code == 2
    assert "not found" in flat(result.output)


def test_init_scaffolds_and_does_not_overwrite(tmp_path):
    result = runner.invoke(cli.app, ["init", "--directory", str(tmp_path)])
    assert result.exit_code == 0, result.output
    dataset = tmp_path / "dataset.jsonl"
    prompt = tmp_path / "judge_prompt.txt"
    assert json.loads(dataset.read_text())["better"] == "a"
    assert "{answer_a}" in prompt.read_text()

    dataset.write_text("edited", encoding="utf-8")
    again = runner.invoke(cli.app, ["init", "--directory", str(tmp_path)])
    assert "already exists" in flat(again.output)
    assert dataset.read_text() == "edited"


def test_cache_makes_the_second_run_free(tmp_path, monkeypatch):
    transport = patch_transport(monkeypatch, picks_good())
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "1",
                "prompt": "q",
                "answer_a": "good",
                "answer_b": "bad",
                "better": "a",
                "category": "c",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    args = [
        "run",
        "--dataset", str(dataset),
        "--judge-model", "fake/judge",
        "--experiments", "baseline",
        "--output-dir", str(tmp_path / "out"),
        "--cache-dir", str(tmp_path / "cache"),
    ]
    runner.invoke(cli.app, args)
    first = len(transport.calls)
    result = runner.invoke(cli.app, args)
    assert len(transport.calls) == first
    assert "1 served from cache" in flat(result.output)
