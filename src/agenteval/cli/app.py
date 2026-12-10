"""``agenteval`` command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from agenteval.cli import scaffold
from agenteval.cli.eval_render import format_rate, render_experiment, render_experiment_list
from agenteval.cli.render import render_run, render_run_list
from agenteval.config import get_settings
from agenteval.store import db
from agenteval.store.repositories import (
    AmbiguousRunIdError,
    RunNotFoundError,
    open_repository,
)

if TYPE_CHECKING:
    from agenteval.evals.results import ExperimentResult, TaskResult
    from agenteval.evals.runner import Eval

app = typer.Typer(
    name="agenteval",
    help="Evaluation and observability for LLM agents.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
db_app = typer.Typer(help="Database schema management.", no_args_is_help=True)
app.add_typer(db_app, name="db")

console = Console()
err_console = Console(stderr=True)


@app.command()
def show(
    run_ref: Annotated[str, typer.Argument(help="Run id, unique id prefix, or 'latest'.")],
    io: Annotated[bool, typer.Option("--io", help="Show span inputs and outputs.")] = False,
    io_chars: Annotated[int, typer.Option(help="Truncate inputs/outputs to N chars.")] = 200,
    as_json: Annotated[bool, typer.Option("--json", help="Print the run tree as JSON.")] = False,
) -> None:
    """Render a recorded run as a span tree."""
    repo = open_repository()
    try:
        tree = repo.get_tree(repo.resolve_id(run_ref))
    except (RunNotFoundError, AmbiguousRunIdError) as exc:
        err_console.print(f"[bold red]error:[/] {exc.args[0]}")
        raise typer.Exit(1) from None
    if as_json:
        console.print_json(tree.model_dump_json())
    else:
        console.print(render_run(tree, show_io=io, io_chars=io_chars))


@app.command()
def runs(
    limit: Annotated[int, typer.Option("--limit", "-n", help="Number of runs to list.")] = 20,
) -> None:
    """List the most recent runs."""
    recent = open_repository().list_runs(limit=limit)
    if not recent:
        console.print("No runs recorded yet.")
        return
    console.print(render_run_list(recent, width=console.width))


@db_app.command("upgrade")
def db_upgrade(
    revision: Annotated[str, typer.Argument(help="Target revision.")] = "head",
) -> None:
    """Apply schema migrations."""
    engine = db.make_engine(get_settings().db_url)
    db.upgrade(engine, revision)
    console.print(f"schema at revision [bold]{db.current_revision(engine)}[/]")


@db_app.command("current")
def db_current() -> None:
    """Print the current schema revision."""
    engine = db.make_engine(get_settings().db_url)
    console.print(f"current: {db.current_revision(engine)}  head: {db.head_revision()}")


@app.command("run")
def run_evals(
    target: Annotated[
        str,
        typer.Argument(
            help="Eval file (.py), directory of eval_*.py files, or module[:name].",
            show_default=False,
        ),
    ],
    only: Annotated[
        list[str] | None,
        typer.Option("--eval", "-e", help="Run only evals with this name (repeatable)."),
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", "-l", help="Run only the first N tasks.")
    ] = None,
    repeats: Annotated[
        int | None, typer.Option("--repeats", "-r", help="Override repeats per task.")
    ] = None,
    concurrency: Annotated[
        int | None, typer.Option("--concurrency", "-j", help="Tasks to run in parallel.")
    ] = None,
    min_pass_rate: Annotated[
        float | None,
        typer.Option(help="Exit 1 if an eval's pass rate is below this (0-1)."),
    ] = None,
    store: Annotated[
        bool, typer.Option("--store/--no-store", help="Record results in the database.")
    ] = True,
    max_failures: Annotated[int, typer.Option(help="Failures to list per eval.")] = 10,
    as_json: Annotated[bool, typer.Option("--json", help="Print results as JSON.")] = False,
) -> None:
    """Run evals and print a scored summary of each."""
    from agenteval.evals.discovery import DiscoveryError, discover
    from agenteval.evals.suite import SuiteFormatError
    from agenteval.store.evals import SuiteVersionConflictError

    if min_pass_rate is not None and not 0 <= min_pass_rate <= 1:
        _fail("--min-pass-rate must be between 0 and 1", code=2)
    try:
        evals = discover(target)
    except DiscoveryError as exc:
        _fail(str(exc), code=2)
    if only:
        wanted = set(only)
        unknown = wanted - {e.name for e in evals}
        if unknown:
            names = ", ".join(sorted(e.name for e in evals))
            _fail(f"no eval named {', '.join(sorted(unknown))} (found: {names})", code=2)
        evals = [e for e in evals if e.name in wanted]

    below: list[str] = []
    payload = []
    for ev in evals:
        overrides: dict[str, object] = {"limit": limit, "store": store}
        if repeats is not None:
            overrides["repeats"] = repeats
        if concurrency is not None:
            overrides["concurrency"] = concurrency
        try:
            result = _run_with_progress(ev, overrides, quiet=as_json)
        except (SuiteFormatError, SuiteVersionConflictError, ValueError) as exc:
            _fail(f"{ev.name}: {exc}", code=2)
        threshold = min_pass_rate if min_pass_rate is not None else ev.min_pass_rate
        rate = result.pass_rate
        if threshold is not None and (rate is None or rate < threshold):
            below.append(f"{ev.name} {format_rate(rate)} < {format_rate(threshold)}")
        if as_json:
            payload.append(
                {
                    "experiment": result.experiment.model_dump(mode="json"),
                    "summary": result.summary.model_dump(mode="json"),
                    "results": [r.model_dump(mode="json") for r in result.results],
                }
            )
        else:
            console.print(render_experiment(result, max_failures=max_failures))
            console.print()
    if as_json:
        import json

        console.print_json(json.dumps(payload))
    if below:
        err_console.print("[bold red]below minimum pass rate:[/] " + "; ".join(below))
        raise typer.Exit(1)


def _run_with_progress(ev: Eval, overrides: dict[str, object], *, quiet: bool) -> ExperimentResult:
    name = ev.name
    if quiet:
        return ev.run(**overrides)
    progress = Progress(
        TextColumn(f"[bold]{name}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("{task.fields[status]}"),
        TimeElapsedColumn(),
        console=err_console,
        transient=True,
    )
    with progress:
        bar = progress.add_task(name, total=None, status="")
        counts = {"pass": 0, "fail": 0}

        def on_result(result: TaskResult) -> None:
            counts["pass" if result.passed else "fail"] += 1
            progress.update(
                bar,
                advance=1,
                status=f"[green]{counts['pass']} pass[/] [red]{counts['fail']} fail[/]",
            )

        return ev.run(**overrides, on_result=on_result)


@app.command()
def report(
    experiment: Annotated[
        str, typer.Argument(help="Experiment id, unique prefix, name, or 'latest'.")
    ] = "latest",
    max_failures: Annotated[int, typer.Option(help="Failures to list.")] = 20,
    as_json: Annotated[bool, typer.Option("--json", help="Print as JSON.")] = False,
) -> None:
    """Show the scored summary of a recorded experiment."""
    from agenteval.store.evals import open_eval_repository

    repo = open_eval_repository()
    try:
        result = repo.get_experiment(repo.resolve_experiment(experiment))
    except (RunNotFoundError, AmbiguousRunIdError) as exc:
        _fail(exc.args[0])
    if as_json:
        console.print_json(
            data={
                "experiment": result.experiment.model_dump(mode="json"),
                "summary": result.summary.model_dump(mode="json"),
                "results": [r.model_dump(mode="json") for r in result.results],
            }
        )
    else:
        console.print(render_experiment(result, max_failures=max_failures))


@app.command()
def experiments(
    limit: Annotated[int, typer.Option("--limit", "-n", help="Number to list.")] = 20,
) -> None:
    """List recent experiments with their pass rates."""
    from agenteval.store.evals import open_eval_repository

    repo = open_eval_repository()
    records = repo.list_experiments(limit=limit)
    if not records:
        console.print(
            "No experiments yet. Try [bold]agenteval init[/] then [bold]agenteval run evals/[/]."
        )
        return
    console.print(render_experiment_list([repo.get_experiment(r.experiment_id) for r in records]))


@app.command()
def init(
    directory: Annotated[Path, typer.Argument(help="Where to put the example evals.")] = Path(
        "evals"
    ),
    force: Annotated[bool, typer.Option(help="Overwrite existing files.")] = False,
) -> None:
    """Create a runnable example eval to start from."""
    try:
        written = scaffold.write_example(directory, force=force)
    except FileExistsError as exc:
        _fail(f"{exc.args[0]} already exists (use --force to overwrite)")
    for path in written:
        console.print(f"[green]created[/] {path.as_posix()}")
    console.print(
        "\nNext:\n"
        f"  1. [bold]agenteval run {directory.as_posix()}[/]  run the example eval\n"
        "  2. [bold]agenteval show latest[/]  open the trace of the last run\n"
        f"  3. edit {directory.as_posix()}/eval_example.py: point [bold]agent=[/] at your agent"
    )


def _fail(message: str, *, code: int = 1) -> NoReturn:
    err_console.print(f"[bold red]error:[/] {message}")
    raise typer.Exit(code)
