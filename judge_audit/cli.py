"""Command line interface. A thin wrapper over the library."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from judge_audit.audit import AuditResult, estimate, run_audit
from judge_audit.config import ALL_EXPERIMENTS, CACHE_DIR, DEFAULT_PROMPT, JudgeConfig
from judge_audit.dataset import DatasetError, load_dataset
from judge_audit.judge import CostLimitExceeded
from judge_audit.report import render

app = typer.Typer(add_completion=False, help="Measure whether an LLM judge can be trusted.")
console = Console()

EXAMPLE_DATASET = """{"id": "001", "prompt": "your question", "answer_a": "first answer", \
"answer_b": "second answer", "better": "a", "category": "example"}
"""


@app.command()
def run(
    dataset: Path = typer.Option("data/example.jsonl", help="JSONL file of labelled pairs."),
    judge_model: str = typer.Option(..., help="Model id for the judge under audit."),
    prompt: Path | None = typer.Option(None, help="Judge prompt template file."),
    model_revision: str | None = typer.Option(
        None, help="Serving model revision (metadata; pin your server separately)."
    ),
    dataset_revision: str | None = typer.Option(None, help="Source dataset revision, if known."),
    experiments: str = typer.Option(
        "", help=f"Comma separated subset of: {', '.join(ALL_EXPERIMENTS)}."
    ),
    extra_judges: str = typer.Option("", help="Comma separated extra judges for the jury test."),
    generators: str = typer.Option(
        "", help="Comma separated generator models for the self preference test."
    ),
    padding_model: str = typer.Option("", help="Cheap model that writes the length padding."),
    limit: int | None = typer.Option(None, help="Cap the number of records."),
    consistency_runs: int = typer.Option(5, help="Repeat runs per pair for the consistency test."),
    temperature: float = typer.Option(0.0, help="Judge sampling temperature."),
    seed: int = typer.Option(0, help="Seed for anything stochastic."),
    concurrency: int = typer.Option(4, help="Parallel model calls."),
    max_cost: float = typer.Option(5.0, help="Refuse to spend more than this, in dollars."),
    no_cache: bool = typer.Option(False, "--no-cache", help="Ignore cached responses."),
    cache_dir: Path = typer.Option(Path(CACHE_DIR), help="Where cached responses live."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the cost estimate and stop."),
    output_dir: Path = typer.Option(Path("."), help="Where to write the three output files."),
) -> None:
    """Audit a judge on a dataset."""
    try:
        records = load_dataset(dataset, limit=limit)
    except DatasetError as error:
        console.print(f"[red]dataset error[/red] {error}")
        raise typer.Exit(code=2) from error

    try:
        config = JudgeConfig(
            judge_model=judge_model,
            model_revision=model_revision,
            dataset_revision=dataset_revision,
            prompt_path=str(prompt) if prompt else None,
            temperature=temperature,
            seed=seed,
            concurrency=concurrency,
            consistency_runs=consistency_runs,
            padding_model=padding_model or None,
            generators=_split(generators),
            extra_judges=_split(extra_judges),
            use_cache=not no_cache,
            cache_dir=str(cache_dir),
            max_cost=max_cost,
        )
    except (ValueError, OSError) as error:
        console.print(f"[red]config error[/red] {error}")
        raise typer.Exit(code=2) from error

    names = _split(experiments) or None
    try:
        plan = estimate(records, config, names)
    except ValueError as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(code=2) from error

    _print_plan(plan, len(records))
    if dry_run:
        console.print("Dry run, nothing was sent.")
        return

    if plan["priced"] and plan["estimated_cost"] > max_cost:
        console.print(
            f"[red]estimated {plan['estimated_cost']:.2f} dollars, over the "
            f"{max_cost:.2f} limit. Raise it with --max-cost or cut records with --limit.[/red]"
        )
        raise typer.Exit(code=1)

    try:
        result = run_audit(
            records,
            config,
            names,
            on_progress=lambda name: console.print(f"running {name}"),
        )
    except CostLimitExceeded as error:
        console.print(f"[red]stopped[/red] {error}")
        raise typer.Exit(code=1) from error

    console.print()
    render(result, console=console)
    paths = result.save(output_dir)
    console.print("\nwrote " + ", ".join(str(path) for path in paths.values()))


@app.command()
def report(
    results: Path = typer.Option(Path("results.json"), help="A saved results.json."),
) -> None:
    """Re-render a scorecard from saved results. Makes no model calls."""
    if not results.exists():
        console.print(f"[red]not found[/red] {results}")
        raise typer.Exit(code=2)
    render(AuditResult.load(results), console=console)


@app.command()
def init(directory: Path = typer.Option(Path("."), help="Where to write the scaffold.")) -> None:
    """Write a starter dataset and a copy of the default judge prompt."""
    directory.mkdir(parents=True, exist_ok=True)
    dataset_path = directory / "dataset.jsonl"
    prompt_path = directory / "judge_prompt.txt"

    for path, content in (
        (dataset_path, EXAMPLE_DATASET),
        (prompt_path, DEFAULT_PROMPT.read_text(encoding="utf-8")),
    ):
        if path.exists():
            console.print(f"[yellow]kept[/yellow] {path} already exists")
            continue
        path.write_text(content, encoding="utf-8")
        console.print(f"wrote {path}")

    console.print(
        f"\nEdit {dataset_path}, then run:\n"
        f"  judge-audit run --dataset {dataset_path} --judge-model MODEL "
        f"--prompt {prompt_path} --dry-run"
    )


def _print_plan(plan: dict, record_count: int) -> None:
    breakdown = ", ".join(f"{name} {count}" for name, count in plan["calls_by_experiment"].items())
    console.print(f"{record_count} records, experiments: {', '.join(plan['experiments'])}")
    console.print(f"{plan['total_calls']} model calls ({breakdown})")
    if plan["priced"]:
        console.print(f"estimated cost if nothing is cached: {plan['estimated_cost']:.2f} dollars")
    else:
        console.print(
            f"estimated {plan['estimated_prompt_tokens']} prompt tokens. "
            "No published price for this model, so cost is not estimated."
        )


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


if __name__ == "__main__":
    app()
