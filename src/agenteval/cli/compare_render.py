"""Terminal (Rich) and Markdown rendering of comparisons and gate results."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich import box
from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text

from agenteval.cli.render import ACCENT, format_cost, format_duration
from agenteval.evals.compare import COST, LATENCY, Verdict

if TYPE_CHECKING:
    from agenteval.evals.compare import Comparison, GateResult, MetricComparison, TaskChange

VERDICT_STYLE = {
    Verdict.IMPROVED: ("improved", "bold green"),
    Verdict.REGRESSED: ("REGRESSED", "bold red"),
    Verdict.UNCHANGED: ("no sig. change", "grey62"),
}
VERDICT_ICON = {
    Verdict.IMPROVED: "🟢 improved",
    Verdict.REGRESSED: "🔴 regressed",
    Verdict.UNCHANGED: "⚪ —",
}


def _value(m: MetricComparison, v: float) -> str:
    if m.name == LATENCY:
        return format_duration(v)
    if m.name == COST:
        return format_cost(v)
    return f"{v:.1%}"


def _delta(m: MetricComparison) -> str:
    if m.kind == "quality":
        return f"{m.stat.diff * 100:+.1f} pts"
    rel = m.relative_change
    return "-" if rel is None else f"{rel:+.0%}"


def _ci(m: MetricComparison) -> str:
    if m.kind == "quality":
        return f"[{m.stat.ci_low * 100:+.1f}, {m.stat.ci_high * 100:+.1f}]"
    base = abs(m.stat.baseline_mean)
    if base == 0:
        return ""
    return f"[{m.stat.ci_low / base:+.0%}, {m.stat.ci_high / base:+.0%}]"


def _p(m: MetricComparison) -> str:
    return "<0.001" if m.p_adjusted < 0.001 else f"{m.p_adjusted:.3f}"


def _rate(v: float) -> str:
    return f"{v:.0%}"


def _title(comp: Comparison) -> str:
    b, c = comp.baseline.experiment, comp.candidate.experiment
    return (
        f"{c.name} ({str(c.experiment_id)[:8]}) vs baseline {b.name} ({str(b.experiment_id)[:8]})"
    )


# -- Rich ---------------------------------------------------------------------------------


def render_comparison(
    comp: Comparison, gate: GateResult | None = None, *, max_tasks: int = 10
) -> Group:
    parts: list[RenderableType] = [
        Text(_title(comp), style=f"bold {ACCENT}"),
        Text(f"{comp.n_paired} paired tasks", style="grey62"),
    ]
    for warning in comp.warnings:
        parts.append(Text(f"warning: {warning}", style="yellow"))
    table = Table(header_style=f"bold {ACCENT}", box=box.SIMPLE_HEAD, pad_edge=False)
    table.add_column("metric")
    table.add_column("baseline", justify="right")
    table.add_column("candidate", justify="right")
    table.add_column("change", justify="right")
    table.add_column("95% CI", justify="right", style="grey62")
    table.add_column("p (adj.)", justify="right", style="grey62")
    table.add_column("verdict")
    for m in comp.metrics:
        label, style = VERDICT_STYLE[m.verdict]
        table.add_row(
            Text(m.name, style="bold" if m.name == "pass rate" else ""),
            _value(m, m.stat.baseline_mean),
            _value(m, m.stat.candidate_mean),
            Text(_delta(m), style=style if m.verdict is not Verdict.UNCHANGED else ""),
            _ci(m),
            _p(m),
            Text(label, style=style),
        )
    parts.append(table)
    if comp.regressions:
        parts.append(_task_table("Regressed tasks", comp.regressions, max_tasks, "bold red"))
    if comp.fixes:
        parts.append(_task_table("Fixed tasks", comp.fixes, max_tasks, "bold green"))
    if gate is not None:
        if gate.passed:
            parts.append(Text("GATE PASSED", style="bold green"))
        else:
            parts.append(Text("GATE FAILED", style="bold red"))
            for failure in gate.failures:
                parts.append(Text(f"  - {failure}", style="red"))
    return Group(*parts)


def _task_table(title: str, changes: list[TaskChange], limit: int, style: str) -> Group:
    table = Table(box=box.SIMPLE_HEAD, pad_edge=False, header_style=style)
    table.add_column("task", no_wrap=True)
    table.add_column("before", justify="right")
    table.add_column("after", justify="right")
    table.add_column("candidate run", no_wrap=True, style="grey62")
    table.add_column("why", overflow="fold", ratio=1)
    for ch in changes[:limit]:
        table.add_row(
            ch.task_id, _rate(ch.baseline), _rate(ch.candidate), ch.candidate_run, ch.reason or ""
        )
    parts: list[RenderableType] = [Text(f"{title} ({len(changes)})", style=style), table]
    if len(changes) > limit:
        parts.append(Text(f"... and {len(changes) - limit} more", style="grey62"))
    return Group(*parts)


# -- Markdown -----------------------------------------------------------------------------


def _md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def comparison_markdown(
    comp: Comparison, gate: GateResult | None = None, *, max_tasks: int = 10
) -> str:
    lines: list[str] = []
    if gate is not None:
        lines.append(
            f"### {'✅ agenteval gate passed' if gate.passed else '❌ agenteval gate failed'}"
        )
    else:
        lines.append("### agenteval comparison")
    lines += ["", f"**{_md(_title(comp))}** · {comp.n_paired} paired tasks", ""]
    if gate is not None and not gate.passed:
        lines += [f"- {_md(f)}" for f in gate.failures] + [""]
    for warning in comp.warnings:
        lines.append(f"> ⚠️ {_md(warning)}")
    if comp.warnings:
        lines.append("")
    lines += [
        "| metric | baseline | candidate | change | 95% CI | p (adj.) | |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for m in comp.metrics:
        lines.append(
            f"| {_md(m.name)} | {_value(m, m.stat.baseline_mean)} | "
            f"{_value(m, m.stat.candidate_mean)} | {_delta(m)} | {_ci(m)} | {_p(m)} | "
            f"{VERDICT_ICON[m.verdict]} |"
        )
    for title, changes in (("Regressed tasks", comp.regressions), ("Fixed tasks", comp.fixes)):
        if not changes:
            continue
        lines += [
            "",
            f"<details{' open' if title.startswith('Regressed') else ''}>"
            f"<summary>{title} ({len(changes)})</summary>",
            "",
            "| task | before | after | why |",
            "|---|---:|---:|---|",
        ]
        for ch in changes[:max_tasks]:
            lines.append(
                f"| `{_md(ch.task_id)}` | {_rate(ch.baseline)} | {_rate(ch.candidate)} | "
                f"{_md(ch.reason or '')} |"
            )
        if len(changes) > max_tasks:
            lines.append(f"| … {len(changes) - max_tasks} more | | | |")
        lines += ["", "</details>"]
    lines += [
        "",
        "<sub>Paired by task; p-values from an exact/Monte-Carlo sign-flip test, "
        "Holm-adjusted across quality metrics.</sub>",
        "",
    ]
    return "\n".join(lines)
