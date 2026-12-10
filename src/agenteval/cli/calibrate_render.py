"""Rendering of judge calibration results."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich import box
from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text

from agenteval.cli.render import ACCENT

if TYPE_CHECKING:
    from agenteval.evals.calibrate import Calibration


def kappa_style(kappa: float | None) -> str:
    if kappa is None:
        return "grey62"
    if kappa > 0.6:
        return "bold green"
    if kappa > 0.4:
        return "bold yellow"
    return "bold red"


def render_calibration(cal: Calibration, *, max_disagreements: int = 15) -> Group:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="grey62", no_wrap=True)
    grid.add_column()
    kappa_text = Text(
        "-" if cal.kappa is None else f"{cal.kappa:.3f}", style=kappa_style(cal.kappa)
    )
    kappa_text.append(f"  {cal.interpretation}", style="grey62")
    if cal.kappa_ci is not None:
        kappa_text.append(
            f"  95% CI [{cal.kappa_ci[0]:.2f}, {cal.kappa_ci[1]:.2f}]", style="grey62"
        )
    grid.add_row("kappa" + (" (quadratic)" if cal.weighted else ""), kappa_text)
    grid.add_row(
        "agreement",
        "-" if cal.agreement is None else f"{cal.agreement:.1%} of {cal.n} labeled runs",
    )
    if cal.human_kappa is not None:
        grid.add_row(
            "human vs human",
            Text(f"{cal.human_kappa:.3f}", style=kappa_style(cal.human_kappa)).append(
                f"  on {cal.human_pairs} runs (the ceiling a judge can reach)", style="grey62"
            ),
        )
    grid.add_row("labelers", ", ".join(cal.labelers) or "-")
    if cal.unlabeled_runs:
        grid.add_row("unlabeled", f"{cal.unlabeled_runs} run(s)")
    parts: list[RenderableType] = [
        Text(f"Calibration of {cal.rubric!r} against human labels", style=f"bold {ACCENT}"),
        grid,
    ]
    for warning in cal.warnings:
        parts.append(Text(f"warning: {warning}", style="yellow"))
    if cal.n:
        parts += [Text("confusion (rows: human, columns: judge)", style="grey62"), _confusion(cal)]
    if cal.disagreements:
        table = Table(header_style="bold yellow", box=box.SIMPLE_HEAD, pad_edge=False)
        table.add_column("task", no_wrap=True)
        table.add_column("human")
        table.add_column("judge")
        table.add_column("judge's reasoning", overflow="fold", ratio=2)
        table.add_column("human note", overflow="fold", ratio=1)
        for d in cal.disagreements[:max_disagreements]:
            reason = d.judge_reason or ""
            table.add_row(
                d.task_id,
                str(d.human),
                str(d.judge),
                reason if len(reason) <= 300 else reason[:297] + "...",
                d.note or "",
            )
        parts += [Text(f"Disagreements ({len(cal.disagreements)})", style="bold yellow"), table]
        if len(cal.disagreements) > max_disagreements:
            parts.append(
                Text(f"... and {len(cal.disagreements) - max_disagreements} more", style="grey62")
            )
    return Group(*parts)


def _confusion(cal: Calibration) -> Table:
    cats = cal.categories
    table = Table(
        box=box.SIMPLE_HEAD,
        pad_edge=False,
        header_style=f"bold {ACCENT}",
    )
    table.add_column("")
    for c in cats:
        table.add_column(str(c), justify="right")
    for h in cats:
        cells = []
        for j in cats:
            count = cal.confusion.get((h, j), 0)
            style = "green" if h == j and count else ("yellow" if count else "grey50")
            cells.append(Text(str(count), style=style))
        table.add_row(Text(str(h), style="bold"), *cells)
    return table
