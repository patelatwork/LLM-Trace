"""``agenteval`` command-line interface."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from agenteval.cli import scaffold
from agenteval.cli.calibrate_render import render_calibration
from agenteval.cli.compare_render import comparison_markdown, render_comparison
from agenteval.cli.eval_render import (
    experiment_markdown,
    format_rate,
    render_experiment,
    render_experiment_list,
)
from agenteval.cli.render import ACCENT, render_run, render_run_list
from agenteval.cli.replay_render import render_diff, render_replay, render_steps
from agenteval.config import get_settings
from agenteval.store import db
from agenteval.store.repositories import (
    AmbiguousRunIdError,
    RunNotFoundError,
    open_repository,
)

if TYPE_CHECKING:
    from agenteval.evals.replay import ReplayPlan
    from agenteval.evals.results import ExperimentResult, TaskResult
    from agenteval.evals.runner import Eval
    from agenteval.tracing.schema import RunTree, SpanRecord

app = typer.Typer(
    name="agenteval",
    help="Evaluation and observability for LLM agents.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
db_app = typer.Typer(help="Database schema management.", no_args_is_help=True)
app.add_typer(db_app, name="db")
labels_app = typer.Typer(
    help="Human labels, to calibrate LLM judges against (see `agenteval calibrate`).",
    no_args_is_help=True,
)
app.add_typer(labels_app, name="labels")
datasets_app = typer.Typer(
    help="Stored eval datasets: import a file once, then use data='dataset:<name>' in an Eval.",
    no_args_is_help=True,
)
app.add_typer(datasets_app, name="datasets")

console = Console()
err_console = Console(stderr=True)

PREVIOUS = "previous"
AlphaOpt = Annotated[
    float, typer.Option(help="Significance level for regressions (Holm-adjusted).")
]
MaxDropOpt = Annotated[
    float,
    typer.Option(help="Allowed drop in pass rate before failing, absolute (0.02 = 2 points)."),
]
MaxLatencyOpt = Annotated[
    float | None,
    typer.Option(help="Fail if mean latency rises by more than this fraction (0.2 = 20%)."),
]
MaxCostOpt = Annotated[
    float | None,
    typer.Option(help="Fail if mean cost rises by more than this fraction (0.2 = 20%)."),
]
ReplayModeOpt = Annotated[
    str,
    typer.Option(
        "--mode",
        help="frozen-tools (tools recorded, LLMs live), frozen-all (everything recorded), "
        "or fork (recorded up to --fork-at, live after).",
    ),
]
ForkAtOpt = Annotated[
    int | None, typer.Option(help="With --mode fork: the first step that runs live.")
]
MarkdownOpt = Annotated[
    Path | None, typer.Option("--markdown", help="Also write the comparison as Markdown here.")
]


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
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write results as JSON (usable as a --baseline)."),
    ] = None,
    baseline: Annotated[
        str | None,
        typer.Option(
            "--baseline",
            "-b",
            help="Compare with, and gate on, a baseline: 'previous' (this eval's last run "
            "here), a results .json file, or an experiment id/name.",
        ),
    ] = None,
    alpha: AlphaOpt = 0.05,
    max_drop: MaxDropOpt = 0.0,
    max_latency_increase: MaxLatencyOpt = None,
    max_cost_increase: MaxCostOpt = None,
    markdown: MarkdownOpt = None,
    replay: Annotated[
        str | None,
        typer.Option(
            "--replay",
            help="Re-run each task against its recorded run in this experiment: "
            "'previous' (this eval's last run) or an experiment id/name.",
        ),
    ] = None,
    replay_mode: ReplayModeOpt = "frozen-tools",
    fork_at: ForkAtOpt = None,
) -> None:
    """Run evals and print a scored summary of each.

    With --baseline, each eval is also compared with its baseline task by task, and the
    command exits 1 if quality regressed significantly.
    """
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

    from agenteval.evals.compare import (
        ComparisonError,
        GatePolicy,
        compare,
        gate,
        to_json_payload,
    )

    policy = GatePolicy(
        alpha=alpha,
        max_drop=max_drop,
        max_latency_increase=max_latency_increase,
        max_cost_increase=max_cost_increase,
    )
    problems: list[str] = []
    payload = []
    markdown_parts: list[str] = []
    for ev in evals:
        overrides: dict[str, object] = {"limit": limit, "store": store}
        if repeats is not None:
            overrides["repeats"] = repeats
        if concurrency is not None:
            overrides["concurrency"] = concurrency
        if replay is not None:
            plan = _replay_plan(replay, ev.name, replay_mode, fork_at)
            if plan is not None:
                overrides["replay"] = plan
        try:
            result = _run_with_progress(ev, overrides, quiet=as_json)
        except (SuiteFormatError, SuiteVersionConflictError, ValueError) as exc:
            _fail(f"{ev.name}: {exc}", code=2)
        threshold = min_pass_rate if min_pass_rate is not None else ev.min_pass_rate
        rate = result.pass_rate
        if threshold is not None and (rate is None or rate < threshold):
            problems.append(
                f"{ev.name}: below minimum pass rate "
                f"({format_rate(rate)} < {format_rate(threshold)})"
            )
        payload.append(to_json_payload(result))
        if not as_json:
            console.print(render_experiment(result, max_failures=max_failures))
            console.print()

        if baseline is None:
            markdown_parts.append(experiment_markdown(result))
            continue
        base = _load_baseline(baseline, result, store=store)
        if base is None:
            markdown_parts.append(experiment_markdown(result))
            continue
        try:
            verdict = gate(compare(base, result, alpha=alpha), policy)
        except ComparisonError as exc:
            err_console.print(f"[yellow]warning:[/] {ev.name}: cannot compare: {exc}")
            continue
        if not as_json:
            console.print(render_comparison(verdict.comparison, verdict, max_tasks=max_failures))
            console.print()
        markdown_parts.append(comparison_markdown(verdict.comparison, verdict))
        problems += [f"{ev.name}: {f}" for f in verdict.failures]

    if as_json:
        console.print_json(json.dumps(payload))
    if output is not None:
        _write_text(output, json.dumps(payload, indent=2))
    _publish_markdown("\n".join(markdown_parts), markdown)
    if problems:
        err_console.print("[bold red]failed:[/]\n  " + "\n  ".join(problems))
        raise typer.Exit(1)


def _replay_plan(ref: str, name: str, mode: str, fork_at: int | None) -> ReplayPlan | None:
    from agenteval.evals.replay import replay_plan
    from agenteval.store.evals import open_eval_repository

    repo = open_eval_repository()
    try:
        exp_id = repo.resolve_experiment(name if ref == PREVIOUS else ref)
    except (RunNotFoundError, AmbiguousRunIdError) as exc:
        err_console.print(
            f"[yellow]warning:[/] {name}: nothing to replay ({exc.args[0]}); running live"
        )
        return None
    try:
        return replay_plan(repo.get_experiment(exp_id), mode=mode, fork_at=fork_at, runs=repo.runs)
    except ValueError as exc:
        _fail(str(exc), code=2)


def _load_baseline(ref: str, result: ExperimentResult, *, store: bool) -> ExperimentResult | None:
    """Resolve ``--baseline`` for one eval; None (with a warning) if there is none yet."""
    from agenteval.evals.compare import ComparisonError, load_experiment
    from agenteval.store.evals import open_eval_repository

    name = result.experiment.name
    try:
        if ref == PREVIOUS:
            repo = open_eval_repository()
            previous = repo.previous_experiment(name, before=result.experiment)
            if previous is None:
                err_console.print(
                    f"[yellow]note:[/] no previous run of {name!r} to compare with; "
                    "this run becomes the baseline" + ("" if store else " (but --no-store)")
                )
                return None
            return repo.get_experiment(previous)
        return load_experiment(ref, name=name)
    except (ComparisonError, RunNotFoundError, AmbiguousRunIdError) as exc:
        err_console.print(f"[yellow]warning:[/] {name}: no baseline: {exc.args[0]}")
        return None


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _publish_markdown(text: str, path: Path | None) -> None:
    """Write Markdown to ``path`` and, inside GitHub Actions, to the job summary."""
    if not text.strip():
        return
    if path is not None:
        _write_text(path, text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")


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
        from agenteval.evals.compare import to_json_payload

        console.print_json(json.dumps(to_json_payload(result)))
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


@datasets_app.command("list")
def datasets_list() -> None:
    """List stored datasets (newest version of each)."""
    from rich.table import Table

    from agenteval.store.evals import open_eval_repository

    records = open_eval_repository().list_datasets()
    if not records:
        console.print(
            "No datasets yet. Import one with [bold]agenteval datasets import FILE[/] or in "
            "[bold]agenteval ui[/]."
        )
        return
    table = Table(box=None, header_style="bold")
    for column in ("name", "version", "tasks", "versions", "experiments", "created"):
        table.add_column(
            column, justify="right" if column in ("tasks", "versions", "experiments") else "left"
        )
    seen: dict[str, int] = {}
    for r in records:
        seen[r.name] = seen.get(r.name, 0) + 1
    shown: set[str] = set()
    for r in records:
        if r.name in shown:
            continue
        shown.add(r.name)
        uses = sum(x.n_experiments for x in records if x.name == r.name)
        table.add_row(
            r.name,
            r.version,
            str(r.n_tasks),
            str(seen[r.name]),
            str(uses),
            r.created_at.strftime("%Y-%m-%d %H:%M"),
        )
    console.print(table)


@datasets_app.command("import")
def datasets_import(
    path: Annotated[Path, typer.Argument(help="A .jsonl, .json or .csv file of tasks.")],
    name: Annotated[
        str | None, typer.Option("--name", help="Dataset name (default: the file name).")
    ] = None,
    version: Annotated[
        str | None, typer.Option(help="Version label (default: a hash of the content).")
    ] = None,
    input_key: Annotated[str | None, typer.Option(help="Column holding the input.")] = None,
    expected_key: Annotated[
        str | None, typer.Option(help="Column holding the expected output.")
    ] = None,
    id_key: Annotated[str | None, typer.Option(help="Column holding the task id.")] = None,
) -> None:
    """Store a dataset file in the database, as a new version if its content changed."""
    from agenteval.evals.suite import Suite, SuiteFormatError
    from agenteval.store.evals import SuiteVersionConflictError, open_eval_repository

    try:
        suite = Suite.from_file(
            path,
            name=name,
            version=version,
            input_key=input_key,
            expected_key=expected_key,
            id_key=id_key,
        )
    except SuiteFormatError as exc:
        _fail(str(exc), code=2)
    if any(c in suite.name for c in "/@\\"):
        _fail("a dataset name can't contain '/', '\\' or '@' (use --name)", code=2)
    repo = open_eval_repository()
    known = {d.suite_id for d in repo.list_datasets(suite.name)}
    try:
        suite_id = repo.ensure_suite(suite)
    except SuiteVersionConflictError as exc:
        _fail(str(exc))
    what = "already stored" if suite_id in known else "imported"
    console.print(
        f"{what} [bold]{suite.name}[/] version {suite.resolved_version} ({len(suite)} tasks)\n"
        f'use it in an eval with [bold]data="dataset:{suite.name}"[/]'
    )


@datasets_app.command("export")
def datasets_export(
    name: Annotated[str, typer.Argument(help="Dataset name, optionally name@version.")],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write here (default: stdout).")
    ] = None,
) -> None:
    """Write a stored dataset as JSONL."""
    from agenteval.evals.suite import SuiteFormatError, load_dataset

    try:
        suite = load_dataset(name)
    except SuiteFormatError as exc:
        _fail(str(exc))
    lines = []
    for task in suite.tasks:
        record: dict[str, object] = {"id": task.id, "input": task.input}
        if task.expected is not None:
            record["expected"] = task.expected
        if task.metadata:
            record["metadata"] = task.metadata
        lines.append(json.dumps(record, ensure_ascii=False))
    text = "".join(line + "\n" for line in lines)
    if output is None:
        typer.echo(text, nl=False)
    else:
        _write_text(output, text)
        console.print(f"wrote {len(lines)} tasks to {output}")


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


ExperimentRefArg = Annotated[
    str,
    typer.Argument(help="Experiment id, unique prefix, name, 'latest', or a results .json file."),
]


def _load_pair(
    baseline: str, candidate: str, eval_name: str | None
) -> tuple[ExperimentResult, ExperimentResult]:
    from agenteval.evals.compare import ComparisonError, load_experiment

    try:
        cand = load_experiment(candidate, name=eval_name)
        base = load_experiment(baseline, name=eval_name or cand.experiment.name)
    except (ComparisonError, RunNotFoundError, AmbiguousRunIdError) as exc:
        _fail(exc.args[0], code=2)
    return base, cand


@app.command("compare")
def compare_cmd(
    baseline: ExperimentRefArg,
    candidate: ExperimentRefArg = "latest",
    eval_name: Annotated[
        str | None,
        typer.Option("--eval", "-e", help="Pick this eval from multi-experiment .json files."),
    ] = None,
    alpha: AlphaOpt = 0.05,
    max_tasks: Annotated[int, typer.Option(help="Regressed/fixed tasks to list.")] = 10,
    markdown: MarkdownOpt = None,
) -> None:
    """Compare two experiments task by task (paired statistics)."""
    from agenteval.evals.compare import ComparisonError, compare

    base, cand = _load_pair(baseline, candidate, eval_name)
    try:
        comp = compare(base, cand, alpha=alpha)
    except ComparisonError as exc:
        _fail(str(exc), code=2)
    console.print(render_comparison(comp, max_tasks=max_tasks))
    _publish_markdown(comparison_markdown(comp, max_tasks=max_tasks), markdown)


@app.command("gate")
def gate_cmd(
    baseline: ExperimentRefArg,
    candidate: ExperimentRefArg = "latest",
    eval_name: Annotated[
        str | None,
        typer.Option("--eval", "-e", help="Pick this eval from multi-experiment .json files."),
    ] = None,
    alpha: AlphaOpt = 0.05,
    max_drop: MaxDropOpt = 0.0,
    max_latency_increase: MaxLatencyOpt = None,
    max_cost_increase: MaxCostOpt = None,
    overall_only: Annotated[
        bool, typer.Option(help="Gate on the overall pass rate only, not each evaluator.")
    ] = False,
    max_tasks: Annotated[int, typer.Option(help="Regressed/fixed tasks to list.")] = 10,
    markdown: MarkdownOpt = None,
) -> None:
    """Exit 1 if the candidate regressed significantly against the baseline (for CI)."""
    from agenteval.evals.compare import ComparisonError, GatePolicy, compare, gate

    base, cand = _load_pair(baseline, candidate, eval_name)
    policy = GatePolicy(
        alpha=alpha,
        max_drop=max_drop,
        max_latency_increase=max_latency_increase,
        max_cost_increase=max_cost_increase,
        evaluators=not overall_only,
    )
    try:
        verdict = gate(compare(base, cand, alpha=alpha), policy)
    except ComparisonError as exc:
        _fail(str(exc), code=2)
    console.print(render_comparison(verdict.comparison, verdict, max_tasks=max_tasks))
    _publish_markdown(
        comparison_markdown(verdict.comparison, verdict, max_tasks=max_tasks), markdown
    )
    if not verdict.passed:
        raise typer.Exit(1)


@app.command()
def replay(
    run_ref: Annotated[str, typer.Argument(help="Run id, unique id prefix, or 'latest'.")],
    agent: Annotated[
        str | None,
        typer.Option(
            help="The agent to re-run: file.py:name or module:name. Found automatically "
            "for runs made by `agenteval run`."
        ),
    ] = None,
    mode: ReplayModeOpt = "frozen-tools",
    fork_at: ForkAtOpt = None,
    list_steps: Annotated[
        bool, typer.Option("--list", help="List the recorded steps and exit.")
    ] = False,
    store: Annotated[bool, typer.Option("--store/--no-store")] = True,
) -> None:
    """Re-run a recorded run with tool (and optionally LLM) results served from the recording."""
    from agenteval.evals.discovery import DiscoveryError, agent_for_experiment, load_callable
    from agenteval.evals.replay import replay_run
    from agenteval.store.evals import open_eval_repository
    from agenteval.tracing.replay import ReplayMode

    repo = open_eval_repository()
    try:
        tree = repo.runs.get_tree(repo.runs.resolve_id(run_ref))
    except (RunNotFoundError, AmbiguousRunIdError) as exc:
        _fail(exc.args[0])
    if list_steps:
        console.print(render_steps(_all_spans(tree)))
        return
    try:
        replay_mode = ReplayMode(mode)
    except ValueError:
        _fail(f"unknown mode {mode!r}; use frozen-tools, frozen-all or fork", code=2)
    try:
        if agent is not None:
            func = load_callable(agent)
        elif tree.run.experiment_id is not None:
            exp = repo.get_experiment(tree.run.experiment_id).experiment
            source = exp.config.get("source")
            if not source:
                _fail("this run's experiment did not record its eval file; pass --agent", code=2)
            func = agent_for_experiment(str(source), exp.name)
        else:
            _fail("this run was not made by `agenteval run`; pass --agent file.py:function", code=2)
        result = replay_run(tree, func, mode=replay_mode, fork_at=fork_at, store=store, repo=repo)
    except (DiscoveryError, ValueError) as exc:
        _fail(str(exc), code=2)
    console.print(render_replay(result))


@app.command()
def diff(
    run_a: Annotated[str, typer.Argument(help="First run (e.g. the original).")],
    run_b: Annotated[str, typer.Argument(help="Second run (e.g. its replay).")] = "latest",
) -> None:
    """Line up the tool/LLM calls of two runs and show where they diverge."""
    from agenteval.tracing.replay import diverge

    repo = open_repository()
    try:
        a = repo.get_spans(repo.resolve_id(run_a))
        b = repo.get_spans(repo.resolve_id(run_b))
    except (RunNotFoundError, AmbiguousRunIdError) as exc:
        _fail(exc.args[0])
    console.print(render_diff(a, b, diverge(a, b)))


def _all_spans(tree: RunTree) -> list[SpanRecord]:
    out: list[SpanRecord] = []
    stack = list(tree.roots)
    while stack:
        node = stack.pop()
        out.append(node.span)
        stack.extend(node.children)
    return out


# -- human labels and judge calibration ----------------------------------------------------

RubricOpt = Annotated[
    str | None,
    typer.Option(
        "--rubric",
        "-r",
        help="The evaluator to label/calibrate (default: the experiment's only LLM judge).",
    ),
]
LabelerOpt = Annotated[
    str | None, typer.Option(help="Your name for the labels (default: your OS user name).")
]


def _experiment_and_rubric(experiment: str, rubric: str | None) -> tuple[ExperimentResult, str]:
    from agenteval.evals.calibrate import evaluator_info, judge_rubrics
    from agenteval.store.evals import open_eval_repository

    repo = open_eval_repository()
    try:
        result = repo.get_experiment(repo.resolve_experiment(experiment))
    except (RunNotFoundError, AmbiguousRunIdError) as exc:
        _fail(exc.args[0])
    if rubric is None:
        judges = judge_rubrics(result)
        if len(judges) != 1:
            found = ", ".join(judges) or "none"
            _fail(f"pass --rubric NAME (LLM judges in this experiment: {found})", code=2)
        rubric = judges[0]
    elif evaluator_info(result, rubric) is None:
        names = ", ".join(
            str(e.get("name")) for e in result.experiment.config.get("evaluators", [])
        )
        _fail(f"experiment has no evaluator {rubric!r} (evaluators: {names})", code=2)
    return result, rubric


def _labeler(name: str | None) -> str:
    if name:
        return name
    import getpass

    try:
        return getpass.getuser()
    except Exception:
        return "human"


@labels_app.command("add")
def labels_add(
    experiment: Annotated[
        str, typer.Argument(help="Experiment id, prefix, name, or 'latest'.")
    ] = "latest",
    rubric: RubricOpt = None,
    labeler: LabelerOpt = None,
    relabel: Annotated[bool, typer.Option(help="Also show runs you already labeled.")] = False,
    limit: Annotated[int | None, typer.Option(help="Stop after N labels.")] = None,
    max_chars: Annotated[int, typer.Option(help="Truncate each field on screen.")] = 2000,
) -> None:
    """Label runs interactively, blind to the judge's verdict."""
    import random

    from agenteval.evals.calibrate import evaluator_info, parse_label, scale_of
    from agenteval.store.evals import LabelRecord, open_eval_repository

    result, rubric = _experiment_and_rubric(experiment, rubric)
    who = _labeler(labeler)
    repo = open_eval_repository()
    scale = scale_of(result, rubric)
    done = {
        lb.run_id
        for lb in repo.labels_for(result.experiment.experiment_id, rubric)
        if lb.labeler == who
    }
    todo = [r for r in result.results if relabel or r.run_id not in done]
    random.Random(0).shuffle(todo)  # spread labels across the suite if you stop early
    info = evaluator_info(result, rubric) or {}
    console.print(f"[bold]Labeling {rubric!r}[/] as [bold]{who}[/]: {len(todo)} run(s) to go")
    if info.get("rubric"):
        console.print(f"[grey62]rubric:[/] {info['rubric']}")
    answer_help = (
        f"{scale[0]}-{scale[1]}" if scale else "p(ass) / f(ail)"
    ) + ", s(kip), q(uit); add a note after the label, e.g. 'f made up a refund policy'"
    console.print(f"[grey62]answer: {answer_help}[/]\n")
    saved = 0
    for i, task_result in enumerate(todo, 1):
        if limit is not None and saved >= limit:
            break
        tree = repo.runs.get_tree(task_result.run_id)
        root = tree.roots[0].span if tree.roots else None
        console.rule(f"[bold]{i}/{len(todo)}[/]  task {task_result.task_id}")
        _show_field("input", root.input if root else None, max_chars)
        expected = repo.task_expected(tree.run.task_id) if tree.run.task_id else None
        if expected is not None:
            _show_field("reference", expected, max_chars)
        if task_result.error:
            _show_field("agent error", task_result.error, max_chars)
        _show_field("output", task_result.output, max_chars)
        while True:
            raw = typer.prompt("label", default="", show_default=False).strip()
            if not raw:
                continue
            head, _, note = raw.partition(" ")
            if head.lower() in {"q", "quit"}:
                console.print(f"saved {saved} label(s)")
                return
            if head.lower() in {"s", "skip"}:
                break
            try:
                passed, score = parse_label(head, scale)
            except ValueError as exc:
                console.print(f"[red]{exc}[/]")
                continue
            repo.save_label(
                LabelRecord(
                    run_id=task_result.run_id,
                    rubric=rubric,
                    labeler=who,
                    passed=passed,
                    score=score,
                    note=note.strip() or None,
                )
            )
            saved += 1
            break
    console.print(
        f"\nsaved {saved} label(s). "
        f"Next: [bold]agenteval calibrate {experiment} --rubric {rubric}[/]"
    )


def _show_field(label: str, value: object, max_chars: int) -> None:
    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, indent=2, default=str)
    )
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... ({len(text) - max_chars} more characters)"
    console.print(f"[bold grey62]{label}[/]")
    console.print(text, markup=False, highlight=False)


@labels_app.command("export")
def labels_export(
    experiment: Annotated[str, typer.Argument(help="Experiment id, prefix, name, or 'latest'.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="CSV file to write.")],
    rubric: RubricOpt = None,
) -> None:
    """Write a CSV of runs to label in a spreadsheet; fill the 'label' column, then import it."""
    import csv

    from agenteval.store.evals import open_eval_repository

    result, rubric = _experiment_and_rubric(experiment, rubric)
    repo = open_eval_repository()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["run_id", "task_id", "repeat", "input", "reference", "output", "label", "note"]
        )
        for task_result in result.results:
            tree = repo.runs.get_tree(task_result.run_id)
            root = tree.roots[0].span if tree.roots else None
            expected = repo.task_expected(tree.run.task_id) if tree.run.task_id else None
            writer.writerow(
                [
                    str(task_result.run_id),
                    task_result.task_id,
                    task_result.repeat,
                    _cell(root.input if root else None),
                    _cell(expected),
                    _cell(
                        task_result.output
                        if task_result.error is None
                        else f"ERROR: {task_result.error}"
                    ),
                    "",
                    "",
                ]
            )
    console.print(
        f"wrote {len(result.results)} row(s) to {output}. Fill in 'label' "
        f"(pass/fail or a scale value), then: agenteval labels import {output} --rubric {rubric}"
    )


def _cell(value: object) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


@labels_app.command("import")
def labels_import(
    path: Annotated[
        Path, typer.Argument(help="CSV with run_id and label columns (note optional).")
    ],
    rubric: Annotated[
        str, typer.Option("--rubric", "-r", help="The evaluator these labels calibrate.")
    ],
    labeler: LabelerOpt = None,
) -> None:
    """Import labels from a CSV (e.g. one made by `labels export`); blank labels are skipped."""
    import csv
    from uuid import UUID

    from agenteval.evals.calibrate import parse_label, scale_of
    from agenteval.store.evals import LabelRecord, open_eval_repository

    if not path.is_file():
        _fail(f"file not found: {path}", code=2)
    repo = open_eval_repository()
    who = _labeler(labeler)
    scales: dict[object, tuple[int, int] | None] = {}
    saved = 0
    problems: list[str] = []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or not {"run_id", "label"} <= set(reader.fieldnames):
            _fail("the CSV needs 'run_id' and 'label' columns", code=2)
        for lineno, row in enumerate(reader, 2):
            text = (row.get("label") or "").strip()
            if not text:
                continue
            try:
                run_id = UUID(row["run_id"].strip())
                exp_id = repo.experiment_of_run(run_id)
                if exp_id is None:
                    raise ValueError(f"run {run_id} is not part of an experiment")
                if exp_id not in scales:
                    scales[exp_id] = scale_of(repo.get_experiment(exp_id), rubric)
                passed, score = parse_label(text, scales[exp_id])
                repo.save_label(
                    LabelRecord(
                        run_id=run_id,
                        rubric=rubric,
                        labeler=(row.get("labeler") or "").strip() or who,
                        passed=passed,
                        score=score,
                        note=(row.get("note") or "").strip() or None,
                    )
                )
                saved += 1
            except (ValueError, RunNotFoundError) as exc:
                problems.append(f"line {lineno}: {exc}")
    console.print(f"imported {saved} label(s)")
    for problem in problems[:20]:
        err_console.print(f"[yellow]skipped[/] {problem}")
    if problems:
        raise typer.Exit(1)


@app.command()
def calibrate(
    experiment: Annotated[
        str, typer.Argument(help="Experiment id, prefix, name, or 'latest'.")
    ] = "latest",
    rubric: RubricOpt = None,
    min_kappa: Annotated[
        float | None, typer.Option(help="Exit 1 if Cohen's kappa is below this (e.g. 0.6).")
    ] = None,
    max_disagreements: Annotated[int, typer.Option(help="Disagreements to list.")] = 15,
    as_json: Annotated[bool, typer.Option("--json", help="Print as JSON.")] = False,
) -> None:
    """Measure how well an evaluator (e.g. an LLM judge) agrees with human labels."""
    from agenteval.evals.calibrate import calibrate as run_calibration
    from agenteval.store.evals import open_eval_repository

    result, rubric = _experiment_and_rubric(experiment, rubric)
    labels = open_eval_repository().labels_for(result.experiment.experiment_id, rubric)
    if not labels:
        _fail(
            f"no human labels for {rubric!r} yet: run `agenteval labels add {experiment} "
            f"--rubric {rubric}` or `agenteval labels export`",
        )
    cal = run_calibration(result, labels, rubric)
    if as_json:
        console.print_json(
            data={
                "rubric": cal.rubric,
                "scale": cal.scale,
                "n": cal.n,
                "agreement": cal.agreement,
                "kappa": cal.kappa,
                "kappa_ci": cal.kappa_ci,
                "weighted": cal.weighted,
                "interpretation": cal.interpretation,
                "human_kappa": cal.human_kappa,
                "labelers": cal.labelers,
                "confusion": [
                    {"human": h, "judge": j, "count": n} for (h, j), n in cal.confusion.items()
                ],
                "disagreements": [
                    {
                        "task_id": d.task_id,
                        "run_id": str(d.run_id),
                        "labeler": d.labeler,
                        "human": d.human,
                        "judge": d.judge,
                        "judge_reason": d.judge_reason,
                        "note": d.note,
                    }
                    for d in cal.disagreements
                ],
                "warnings": cal.warnings,
            }
        )
    else:
        console.print(render_calibration(cal, max_disagreements=max_disagreements))
    if min_kappa is not None and (cal.kappa is None or cal.kappa < min_kappa):
        err_console.print(
            f"[bold red]judge not trustworthy enough:[/] kappa "
            f"{'undefined' if cal.kappa is None else f'{cal.kappa:.3f}'} < {min_kappa}"
        )
        raise typer.Exit(1)


# -- mutation testing ------------------------------------------------------------------------


@app.command()
def mutate(
    target: Annotated[
        str,
        typer.Argument(
            help="Eval file (.py), directory of eval_*.py files, or module[:name].",
            show_default=False,
        ),
    ],
    only: Annotated[
        list[str] | None,
        typer.Option("--eval", "-e", help="Test only evals with this name (repeatable)."),
    ] = None,
    mutants: Annotated[
        list[str] | None,
        typer.Option(
            "--mutant", "-m", help="Mutants to run, by name or pattern like 'tool_*' (repeatable)."
        ),
    ] = None,
    null_runs: Annotated[
        int,
        typer.Option(help="Live re-runs of the unchanged agent, for the false-positive rate."),
    ] = 2,
    live: Annotated[
        bool,
        typer.Option(
            "--live", help="Run mutants live instead of replaying the baseline's recorded calls."
        ),
    ] = False,
    baseline: Annotated[
        str | None,
        typer.Option(
            "--baseline",
            "-b",
            help="Reuse a stored experiment of the eval ('latest', id or name) as the baseline "
            "instead of running a fresh one.",
        ),
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", "-l", help="Use only the first N tasks.")
    ] = None,
    concurrency: Annotated[
        int | None, typer.Option("--concurrency", "-j", help="Tasks to run in parallel.")
    ] = None,
    alpha: AlphaOpt = 0.05,
    max_drop: MaxDropOpt = 0.0,
    min_detection: Annotated[
        float | None,
        typer.Option(help="Exit 1 if an eval's detection rate is below this (0-1)."),
    ] = None,
    list_only: Annotated[
        bool, typer.Option("--list", help="List the built-in mutants and exit.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print reports as JSON.")] = False,
    markdown: MarkdownOpt = None,
) -> None:
    """Test the eval suite itself: break the agent on purpose and see if the suite notices.

    Reports the detection rate (mutants caught) and the false-positive rate (how often
    re-runs of the unchanged agent trip the same alarms), with the gaps in the suite.
    """
    from rich.table import Table

    from agenteval.cli.mutate_render import (
        mutation_markdown,
        mutation_payload,
        render_mutation_report,
    )
    from agenteval.evals.compare import GatePolicy
    from agenteval.evals.discovery import DiscoveryError, discover
    from agenteval.evals.mutate import OUTPUT_MUTANTS, mutation_test

    if list_only:
        table = Table(box=None, pad_edge=False, header_style=f"bold {ACCENT}")
        table.add_column("mutant")
        table.add_column("what it does")
        for m in OUTPUT_MUTANTS:
            table.add_row(m.name, m.description)
        table.add_row(
            "tool_error:<tool>", "every call to the tool fails (one per tool the agent uses)"
        )
        table.add_row("tool_empty:<tool>", "the tool returns an empty result")
        console.print(table)
        return
    if min_detection is not None and not 0 <= min_detection <= 1:
        _fail("--min-detection must be between 0 and 1", code=2)
    if null_runs < 0:
        _fail("--null-runs must be >= 0", code=2)
    try:
        evals = discover(target)
    except DiscoveryError as exc:
        _fail(str(exc), code=2)
    if only:
        unknown = set(only) - {e.name for e in evals}
        if unknown:
            names = ", ".join(sorted(e.name for e in evals))
            _fail(f"no eval named {', '.join(sorted(unknown))} (found: {names})", code=2)
        evals = [e for e in evals if e.name in set(only)]

    policy = GatePolicy(alpha=alpha, max_drop=max_drop)
    problems: list[str] = []
    payload = []
    markdown_parts = []
    for ev in evals:
        base = None
        if baseline is not None:
            base = _stored_experiment(baseline, ev.name)

        def progress(label: str, index: int, total: int, name: str = ev.name) -> None:
            if as_json:
                return
            step = f"[{index}/{total}] " if total else ""
            err_console.print(f"[grey62]{name}: {step}{label}[/]")

        try:
            report = mutation_test(
                ev,
                mutants=mutants,
                baseline=base,
                null_runs=null_runs,
                replay=not live,
                policy=policy,
                limit=limit,
                concurrency=concurrency,
                on_progress=progress,
            )
        except ValueError as exc:
            _fail(f"{ev.name}: {exc}", code=2)
        payload.append(mutation_payload(report))
        markdown_parts.append(mutation_markdown(report))
        if not as_json:
            console.print(render_mutation_report(report))
            console.print()
        rate = report.detection_rate
        if min_detection is not None and (rate is None or rate < min_detection):
            problems.append(
                f"{ev.name}: detection rate {format_rate(rate)} < {format_rate(min_detection)}"
            )
    if as_json:
        console.print_json(json.dumps(payload))
    _publish_markdown("\n".join(markdown_parts), markdown)
    if problems:
        err_console.print("[bold red]failed:[/]\n  " + "\n  ".join(problems))
        raise typer.Exit(1)


def _stored_experiment(ref: str, name: str) -> ExperimentResult:
    from agenteval.store.evals import open_eval_repository

    repo = open_eval_repository()
    try:
        exp_id = repo.resolve_experiment(name if ref in (PREVIOUS, "latest") else ref)
        result = repo.get_experiment(exp_id)
    except (RunNotFoundError, AmbiguousRunIdError) as exc:
        _fail(f"{name}: no baseline: {exc.args[0]}")
    if result.experiment.name != name:
        _fail(f"baseline {ref!r} is an experiment of {result.experiment.name!r}, not {name!r}")
    return result


# -- web UI ------------------------------------------------------------------------------------


@app.command()
def ui(
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to serve on.")] = 8765,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open the UI in your browser.")
    ] = True,
) -> None:
    """Browse experiments, traces and comparisons, and label runs, in your browser."""
    try:
        import uvicorn

        from agenteval.web.server import LOCAL_HOSTS, create_app
    except ImportError:
        _fail("the web UI needs its extra: pip install 'agenteval[ui]'", code=2)
    local = host in {"127.0.0.1", "localhost", "::1"}
    if not local:
        err_console.print(
            f"[yellow]warning:[/] serving on {host} with no authentication: anyone who can "
            "reach this port can read your traces and add labels"
        )
    application = create_app(allowed_hosts=LOCAL_HOSTS if local else ["*"])
    shown = "localhost" if local else host
    url = f"http://{shown}:{port}"
    console.print(f"agenteval UI at [bold]{url}[/]  (Ctrl+C to stop)")
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(application, host=host, port=port, log_level="warning")
