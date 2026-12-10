"""Rich rendering of experiments."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich import box
from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agenteval.cli.render import ACCENT, format_cost, format_duration, format_tokens

if TYPE_CHECKING:
    from agenteval.evals.results import ExperimentRecord, ExperimentResult, TaskResult


def format_rate(rate: float | None) -> str:
    return "-" if rate is None else f"{rate:.1%}"


def rate_style(rate: float | None) -> str:
    if rate is None:
        return "grey62"
    if rate >= 0.9:
        return "bold green"
    if rate >= 0.6:
        return "bold yellow"
    return "bold red"


def format_ci(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return ""
    return f"[{low:.0%}, {high:.0%}]"


def render_experiment(result: ExperimentResult, *, max_failures: int = 10) -> Group:
    summary = result.summary
    exp = result.experiment
    parts: list[RenderableType] = [_header(exp, result)]

    if summary.evaluators:
        table = Table(header_style=f"bold {ACCENT}", box=box.SIMPLE_HEAD, pad_edge=False)
        table.add_column("evaluator")
        table.add_column("pass rate", justify="right")
        table.add_column("95% CI", justify="right", style="grey62")
        table.add_column("pass", justify="right", style="green")
        table.add_column("fail", justify="right", style="red")
        table.add_column("error", justify="right", style="yellow")
        table.add_column("mean score", justify="right")
        for ev in summary.evaluators:
            table.add_row(
                ev.name + (f" v{ev.version}" if ev.version != "1" else ""),
                Text(format_rate(ev.pass_rate), style=rate_style(ev.pass_rate)),
                format_ci(ev.ci_low, ev.ci_high),
                str(ev.passed),
                str(ev.failed),
                str(ev.errored) if ev.errored else "",
                "-" if ev.mean_score is None else f"{ev.mean_score:.3f}",
            )
        parts.append(table)

    failures = result.failures()
    if failures:
        parts.append(_failures(failures, max_failures))
    return Group(*parts)


def _header(exp: ExperimentRecord, result: ExperimentResult) -> Panel:
    summary = result.summary
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="grey62", no_wrap=True)
    grid.add_column()
    rate = Text(format_rate(summary.pass_rate), style=rate_style(summary.pass_rate))
    rate.append(
        f"  {summary.passed}/{summary.n_runs} runs passed  "
        f"{format_ci(summary.ci_low, summary.ci_high)}",
        style="grey62",
    )
    grid.add_row("pass rate", rate)
    suite = exp.suite_name or "-"
    if exp.suite_version:
        suite += f" @ {exp.suite_version}"
    repeats = int(exp.config.get("repeats", 1))
    grid.add_row(
        "suite", f"{suite}  ({summary.n_tasks} tasks" + (f" x {repeats})" if repeats > 1 else ")")
    )
    expected = exp.config.get("expected_runs")
    if isinstance(expected, int) and expected > summary.n_runs:
        grid.add_row("incomplete", Text(f"{summary.n_runs} of {expected} runs", style="yellow"))
    if summary.n_agent_errors:
        grid.add_row("agent errors", Text(str(summary.n_agent_errors), style="red"))
    grid.add_row(
        "latency",
        f"p50 {format_duration(summary.latency_p50_ms)}   "
        f"p95 {format_duration(summary.latency_p95_ms)}",
    )
    if summary.total_input_tokens is not None or summary.total_output_tokens is not None:
        grid.add_row(
            "tokens", format_tokens(summary.total_input_tokens, summary.total_output_tokens)
        )
    if summary.total_cost_usd is not None:
        grid.add_row("cost", format_cost(summary.total_cost_usd))
    if summary.judge_cost_usd is not None:
        grid.add_row("judge cost", format_cost(summary.judge_cost_usd))
    if exp.git_sha:
        dirty = " (dirty)" if exp.config.get("git_dirty") else ""
        grid.add_row("git", exp.git_sha[:12] + dirty)
    grid.add_row("created", exp.created_at.strftime("%Y-%m-%d %H:%M:%S UTC"))
    return Panel(
        grid,
        title=Text(f"{exp.name}  {exp.experiment_id}", style=f"bold {ACCENT}"),
        title_align="left",
        border_style="grey35",
        expand=False,
    )


def _failures(failures: list[TaskResult], limit: int) -> Group:
    table = Table(
        header_style="bold red", box=box.SIMPLE_HEAD, pad_edge=False, title_justify="left"
    )
    table.add_column("task", no_wrap=True)
    table.add_column("run", no_wrap=True, style="grey62")
    table.add_column("why", overflow="fold", ratio=1)
    for result in failures[:limit]:
        table.add_row(
            result.task_id + (f" #{result.repeat}" if result.repeat else ""),
            str(result.run_id),
            _why(result),
        )
    parts: list[RenderableType] = [
        Text(f"Failures ({len(failures)})", style="bold red"),
        table,
    ]
    if len(failures) > limit:
        parts.append(Text(f"... and {len(failures) - limit} more", style="grey62"))
    parts.append(Text("inspect one with: agenteval show <run>", style="grey50"))
    return Group(*parts)


def _why(result: TaskResult) -> Text:
    text = Text()
    if result.error:
        text.append("agent error: ", style="bold red")
        text.append(result.error)
        return text
    first = True
    for score in result.scores:
        if score.passed is not False and not score.errored:
            continue
        if not first:
            text.append("; ")
        first = False
        text.append(score.evaluator, style="bold yellow" if score.errored else "bold")
        if score.reason:
            text.append(f": {score.reason}")
    return text


def render_experiment_list(results: list[ExperimentResult]) -> Table:
    table = Table(header_style=f"bold {ACCENT}", box=box.SIMPLE_HEAD, pad_edge=False)
    table.add_column("experiment id", no_wrap=True)
    table.add_column("name", ratio=1, overflow="fold")
    table.add_column("suite", overflow="fold")
    table.add_column("pass rate", justify="right", no_wrap=True)
    table.add_column("runs", justify="right", no_wrap=True)
    table.add_column("git", no_wrap=True, style="grey62")
    table.add_column("created (UTC)", no_wrap=True)
    for result in results:
        rec = result.experiment
        summary = result.summary
        expected = rec.config.get("expected_runs")
        done = summary.n_runs
        runs = (
            str(done) if not isinstance(expected, int) or done >= expected else f"{done}/{expected}"
        )
        table.add_row(
            str(rec.experiment_id),
            rec.name,
            f"{rec.suite_name}@{rec.suite_version}" if rec.suite_version else "-",
            Text(format_rate(summary.pass_rate), style=rate_style(summary.pass_rate)),
            runs,
            (rec.git_sha or "")[:8],
            rec.created_at.strftime("%m-%d %H:%M:%S"),
        )
    return table


def experiment_markdown(result: ExperimentResult, *, max_failures: int = 10) -> str:
    """A short Markdown summary (for GitHub job summaries and PR comments)."""
    summary = result.summary
    exp = result.experiment
    lines = [
        f"### agenteval: {exp.name}",
        "",
        f"**{format_rate(summary.pass_rate)}** of {summary.n_runs} runs passed "
        f"{format_ci(summary.ci_low, summary.ci_high)}"
        + (f" · {summary.n_agent_errors} agent errors" if summary.n_agent_errors else ""),
        "",
    ]
    if summary.evaluators:
        lines += ["| evaluator | pass rate | pass | fail | error |", "|---|---:|---:|---:|---:|"]
        for ev in summary.evaluators:
            lines.append(
                f"| {ev.name} | {format_rate(ev.pass_rate)} | {ev.passed} | {ev.failed} | "
                f"{ev.errored} |"
            )
    failures = result.failures()
    if failures:
        lines += [
            "",
            f"<details><summary>Failures ({len(failures)})</summary>",
            "",
            "| task | why |",
            "|---|---|",
        ]
        for r in failures[:max_failures]:
            why = _why(r).plain.replace("|", r"\|").replace("\n", " ")
            lines.append(f"| `{r.task_id}` | {why} |")
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"
