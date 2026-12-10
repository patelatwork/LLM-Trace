"""Rich rendering of runs and span trees."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from agenteval.tracing.schema import RunRecord, RunStatus, SpanKind, SpanStatus

if TYPE_CHECKING:
    from agenteval.tracing.schema import RunTree, SpanNode, SpanRecord

ACCENT = "#FF6C37"
KIND_STYLES: dict[SpanKind, tuple[str, str]] = {
    SpanKind.LLM: ("LLM", "bold black on #C084FC"),
    SpanKind.TOOL: ("TOOL", "bold black on #38BDF8"),
    SpanKind.AGENT_STEP: ("STEP", f"bold black on {ACCENT}"),
    SpanKind.RETRIEVER: ("RETR", "bold black on #34D399"),
    SpanKind.CHAIN: ("CHAIN", "bold black on grey62"),
}
COMPACT_WIDTH = 110
STATUS_STYLES = {
    RunStatus.OK: "bold green",
    RunStatus.ERROR: "bold red",
    RunStatus.RUNNING: "yellow",
}


def format_duration(ms: float | None) -> str:
    if ms is None:
        return "-"
    if ms < 1:
        return f"{ms * 1000:.0f}us"
    if ms < 1000:
        return f"{ms:.1f}ms"
    if ms < 60_000:
        return f"{ms / 1000:.2f}s"
    return f"{int(ms // 60_000)}m{(ms % 60_000) / 1000:04.1f}s"


def format_cost(usd: float | None) -> str:
    if usd is None:
        return "-"
    if 0 < usd < 0.0001:
        return f"${usd:.6f}"
    return f"${usd:.4f}" if usd < 1 else f"${usd:.2f}"


def format_tokens(input_tokens: int | None, output_tokens: int | None) -> str:
    if input_tokens is None and output_tokens is None:
        return "-"
    return f"{input_tokens or 0:,} in / {output_tokens or 0:,} out"


def render_run(tree: RunTree, *, show_io: bool = False, io_chars: int = 200) -> Group:
    span_count = _count(tree.roots)
    root = Tree(Text(tree.run.name or "run", style=f"bold {ACCENT}"), guide_style="grey50")
    for node in tree.roots:
        _add_node(root, node, show_io, io_chars)
    return Group(_header(tree.run, span_count), root)


def render_run_list(runs: list[RunRecord], *, width: int = 120) -> Table:
    """Recent runs; below ``COMPACT_WIDTH`` columns the less important columns are dropped."""
    compact = width < COMPACT_WIDTH
    table = Table(header_style=f"bold {ACCENT}", box=box.SIMPLE_HEAD, pad_edge=False)
    table.add_column("run id", no_wrap=True)
    table.add_column("name", overflow="fold", ratio=1)
    table.add_column("status", no_wrap=True)
    if not compact:
        table.add_column("started (UTC)", no_wrap=True)
    table.add_column("latency", justify="right", no_wrap=True)
    if not compact:
        table.add_column("tokens", justify="right", no_wrap=True)
    table.add_column("cost", justify="right", no_wrap=True)
    for run in runs:
        cells: list[str | Text] = [
            str(run.run_id),
            run.name or "",
            Text(run.status.value, style=STATUS_STYLES[run.status]),
        ]
        if not compact:
            cells.append(run.started_at.strftime("%m-%d %H:%M:%S"))
        cells.append(format_duration(run.latency_ms))
        if not compact:
            cells.append(_compact_tokens(run.input_tokens, run.output_tokens))
        cells.append(format_cost(run.cost_usd))
        table.add_row(*cells)
    return table


def _compact_tokens(input_tokens: int | None, output_tokens: int | None) -> str:
    if input_tokens is None and output_tokens is None:
        return "-"

    def short(n: int | None) -> str:
        n = n or 0
        return f"{n / 1000:.1f}k" if n >= 10_000 else str(n)

    return f"{short(input_tokens)}/{short(output_tokens)}"


def _header(run: RunRecord, span_count: int) -> Panel:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="grey62", no_wrap=True)
    grid.add_column()
    grid.add_row("status", Text(run.status.value, style=STATUS_STYLES[run.status]))
    grid.add_row("started", run.started_at.strftime("%Y-%m-%d %H:%M:%S UTC"))
    grid.add_row("latency", format_duration(run.latency_ms))
    grid.add_row("tokens", format_tokens(run.input_tokens, run.output_tokens))
    grid.add_row("cost", format_cost(run.cost_usd))
    grid.add_row("spans", str(span_count))
    optional = {
        "seed": run.seed,
        "task": run.metadata.get("task", run.task_id),
        "experiment": run.experiment_id,
        "replay of": run.replay_of,
        "replay mode": run.replay_mode,
    }
    for label, value in optional.items():
        if value is not None:
            grid.add_row(label, str(value))
    if run.error:
        grid.add_row("error", Text(run.error, style="red"))
    return Panel(
        grid,
        title=Text(f"Run {run.run_id}", style=f"bold {ACCENT}"),
        title_align="left",
        border_style="grey35",
        expand=False,
    )


def _add_node(parent: Tree, node: SpanNode, show_io: bool, io_chars: int) -> None:
    branch = parent.add(_label(node.span))
    if show_io:
        for label, value in (("in ", node.span.input), ("out", node.span.output)):
            if value is not None:
                branch.add(Text.assemble((f"{label} ", "grey50"), (_preview(value, io_chars), "")))
    for child in node.children:
        _add_node(branch, child, show_io, io_chars)


def _label(span: SpanRecord) -> Text:
    badge, badge_style = KIND_STYLES[span.kind]
    text = Text.assemble((f" {badge} ", badge_style), " ", (span.name, "bold"))
    text.append(f"  {format_duration(span.latency_ms)}", style="grey62")
    if span.model:
        text.append(f"  {span.model}", style="#C084FC")
    if span.input_tokens is not None or span.output_tokens is not None:
        text.append(f"  {format_tokens(span.input_tokens, span.output_tokens)}", style="grey62")
    if span.cost_usd is not None:
        text.append(f"  {format_cost(span.cost_usd)}", style="green")
    if span.status is SpanStatus.ERROR:
        text.append(f"  ERROR {span.error or ''}".rstrip(), style="bold red")
    return text


def _preview(value: Any, limit: int) -> str:
    rendered = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    rendered = " ".join(rendered.split())
    return rendered if len(rendered) <= limit else rendered[: limit - 3] + "..."


def _count(nodes: list[SpanNode]) -> int:
    return sum(1 + _count(n.children) for n in nodes)
