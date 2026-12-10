"""Rendering of mutation-testing reports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich import box
from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text

from agenteval.cli.eval_render import format_rate
from agenteval.cli.render import ACCENT
from agenteval.evals.mutate import MutantStatus

if TYPE_CHECKING:
    from agenteval.evals.mutate import MutantResult, MutationReport

STATUS_STYLE = {
    MutantStatus.KILLED: "bold green",
    MutantStatus.CAUGHT: "green",
    MutantStatus.SURVIVED: "bold red",
    MutantStatus.NOT_EXERCISED: "grey50",
    MutantStatus.ERRORED: "yellow",
}


def detection_style(rate: float | None) -> str:
    if rate is None:
        return "grey62"
    if rate >= 0.8:
        return "bold green"
    if rate >= 0.5:
        return "bold yellow"
    return "bold red"


def passing_tasks(report: MutationReport) -> int:
    return len({r.task_id for r in report.baseline.results if r.passed})


def _caught(result: MutantResult, passing: int) -> str:
    if result.status in (MutantStatus.NOT_EXERCISED, MutantStatus.ERRORED):
        return "-"
    return f"{len(result.caught)}/{passing}"


def render_mutation_report(report: MutationReport) -> Group:
    exercised = report.exercised
    passing = passing_tasks(report)
    detected = sum(r.detected for r in exercised)
    killed = sum(r.status is MutantStatus.KILLED for r in exercised)

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="grey62", no_wrap=True)
    grid.add_column()
    n_tasks = len({r.task_id for r in report.baseline.results})
    grid.add_row(
        "baseline",
        f"{format_rate(report.baseline.pass_rate)} pass rate, {passing}/{n_tasks} tasks passing "
        f"(experiment {str(report.baseline.experiment.experiment_id)[:8]})",
    )
    grid.add_row(
        "mutants ran",
        "replaying the baseline's recorded calls (frozen-all)"
        if report.replayed
        else "live (each mutant re-runs the agent)",
    )
    detection = Text(
        format_rate(report.detection_rate), style=detection_style(report.detection_rate)
    )
    detection.append(f"  {detected}/{len(exercised)} mutants caught", style="grey62")
    grid.add_row("detection rate", detection)
    grid.add_row(
        "kill rate",
        Text(format_rate(report.kill_rate)).append(
            f"  {killed}/{len(exercised)} would fail the regression gate", style="grey62"
        ),
    )
    if report.null_runs:
        n = len(report.null_runs)
        flagged = sum(nr.flagged for nr in report.null_runs)
        gated = sum(nr.gated for nr in report.null_runs)
        fp = Text(
            format_rate(report.false_positive_rate),
            style="bold green" if flagged == 0 else "bold yellow",
        )
        fp.append(f"  {flagged}/{n} re-runs of the unchanged agent flipped a task", style="grey62")
        grid.add_row("false positives", fp)
        grid.add_row(
            "false alarms",
            Text(
                format_rate(report.false_alarm_rate),
                style="bold green" if gated == 0 else "bold red",
            ).append(f"  {gated}/{n} re-runs failed the gate", style="grey62"),
        )
        if report.flaky_tasks:
            shown = ", ".join(report.flaky_tasks[:8])
            more = len(report.flaky_tasks) - 8
            grid.add_row("flaky tasks", shown + (f" (+{more} more)" if more > 0 else ""))

    table = Table(header_style=f"bold {ACCENT}", box=box.SIMPLE_HEAD, pad_edge=False)
    table.add_column("mutant", no_wrap=True)
    table.add_column("status", no_wrap=True)
    table.add_column("tasks caught", justify="right")
    table.add_column("p", justify="right")
    table.add_column("what it does", overflow="fold")
    for r in report.results:
        table.add_row(
            r.mutant.name,
            Text(r.status.value, style=STATUS_STYLE[r.status]),
            _caught(r, passing),
            "-" if r.p_value is None or not r.caught else f"{r.p_value:.3g}",
            r.error or r.mutant.description,
        )

    parts: list[RenderableType] = [
        Text(f"Mutation testing: {report.eval_name}", style=f"bold {ACCENT}"),
        grid,
    ]
    parts += [Text(f"warning: {w}", style="yellow") for w in report.warnings]
    parts.append(table)
    if report.survivors:
        parts.append(Text(f"Gaps in the suite ({len(report.survivors)})", style="bold red"))
        for r in report.survivors:
            line = Text(f"  {r.mutant.name}: ", style="bold")
            line.append(r.mutant.hint or r.mutant.description)
            parts.append(line)
    elif exercised:
        parts.append(Text("Every exercised mutant was caught.", style="green"))
    return Group(*parts)


def mutation_markdown(report: MutationReport) -> str:
    passing = passing_tasks(report)
    lines = [
        f"### Mutation testing: `{report.eval_name}`",
        "",
        f"**Detection rate {format_rate(report.detection_rate)}** "
        f"({sum(r.detected for r in report.exercised)}/{len(report.exercised)} mutants caught), "
        f"kill rate {format_rate(report.kill_rate)}",
    ]
    if report.null_runs:
        lines.append(
            f"False positives {format_rate(report.false_positive_rate)}, "
            f"false alarms {format_rate(report.false_alarm_rate)} "
            f"over {len(report.null_runs)} re-run(s) of the unchanged agent"
        )
    lines += ["", "| mutant | status | tasks caught |", "|---|---|---|"]
    lines += [
        f"| `{r.mutant.name}` | {r.status.value} | {_caught(r, passing)} |" for r in report.results
    ]
    if report.survivors:
        lines += ["", "**Gaps in the suite**", ""]
        lines += [f"- `{r.mutant.name}`: {r.mutant.hint}" for r in report.survivors]
    return "\n".join(lines) + "\n"


def mutation_payload(report: MutationReport) -> dict[str, object]:
    return {
        "eval": report.eval_name,
        "baseline_experiment": str(report.baseline.experiment.experiment_id),
        "replayed": report.replayed,
        "detection_rate": report.detection_rate,
        "kill_rate": report.kill_rate,
        "false_positive_rate": report.false_positive_rate,
        "false_alarm_rate": report.false_alarm_rate,
        "flaky_tasks": report.flaky_tasks,
        "mutants": [
            {
                "name": r.mutant.name,
                "category": r.mutant.category,
                "status": r.status.value,
                "hits": r.hits,
                "pass_rate": r.pass_rate,
                "caught_tasks": [c.task_id for c in r.caught],
                "p_value": r.p_value,
                "gate_failures": r.gate_failures,
                "error": r.error,
                "hint": r.mutant.hint,
            }
            for r in report.results
        ],
        "null_runs": [
            {
                "pass_rate": n.pass_rate,
                "flipped_tasks": [c.task_id for c in n.flipped],
                "gate_failures": n.gate_failures,
            }
            for n in report.null_runs
        ],
        "warnings": report.warnings,
    }
