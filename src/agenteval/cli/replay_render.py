"""Rendering of replays, recorded steps and run diffs."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from rich import box
from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text

from agenteval.cli.render import ACCENT, KIND_STYLES
from agenteval.tracing.replay import replayable_steps, span_key

if TYPE_CHECKING:
    from collections.abc import Sequence

    from agenteval.evals.replay import ReplayResult
    from agenteval.tracing.replay import Divergence
    from agenteval.tracing.schema import SpanRecord


def _preview(value: Any, limit: int = 60) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _badge(span: SpanRecord) -> Text:
    label, style = KIND_STYLES[span.kind]
    return Text(f" {label} ", style=style)


def render_steps(spans: Sequence[SpanRecord]) -> Table:
    """The replayable calls of a run, numbered as ``--fork-at`` counts them."""
    table = Table(header_style=f"bold {ACCENT}", box=box.SIMPLE_HEAD, pad_edge=False)
    table.add_column("step", justify="right")
    table.add_column("kind")
    table.add_column("name")
    table.add_column("input", overflow="fold", ratio=1)
    table.add_column("output", overflow="fold", ratio=1)
    for i, step in enumerate(replayable_steps(spans)):
        table.add_row(str(i), _badge(step), step.name, _preview(step.input), _preview(step.output))
    return table


def render_replay(result: ReplayResult) -> Group:
    stats = result.stats
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="grey62", no_wrap=True)
    grid.add_column()
    grid.add_row("replay of", str(result.original.run.run_id))
    grid.add_row("new run", Text(str(result.run.run_id), style="bold"))
    mode = stats["mode"] + (f" at step {stats['fork_at']}" if "fork_at" in stats else "")
    grid.add_row("mode", mode)
    grid.add_row(
        "calls",
        f"{stats['served']} served from recording, {stats['live']} live"
        + (f", {stats['missed']} not recorded" if stats["missed"] else "")
        + (f", {stats['unfaithful']} not replayable" if stats["unfaithful"] else ""),
    )
    if result.run.error:
        grid.add_row("error", Text(result.run.error, style="red"))
    grid.add_row("output before", _preview(_root_output(result.original), 100))
    grid.add_row("output now", _preview(result.output, 100))
    parts: list[RenderableType] = [
        Text("Replay", style=f"bold {ACCENT}"),
        grid,
        render_divergence(result.divergence),
        Text(f"inspect it with: agenteval show {result.run.run_id}", style="grey50"),
    ]
    return Group(*parts)


def render_divergence(div: Divergence) -> Text:
    if div.identical:
        return Text(f"no divergence: all {div.steps_a} calls identical", style="bold green")
    text = Text()
    if div.first is not None:
        text.append(f"diverged at step {div.first.step}: ", style="bold yellow")
        text.append(div.first.description)
    else:
        text.append("same calls; ", style="bold")
    if div.output_changes:
        if div.first is not None:
            text.append("; ")
        steps = ", ".join(str(s) for s in div.output_changes[:10])
        text.append(f"different outputs at step(s) {steps}", style="yellow")
    return text


def render_diff(a: Sequence[SpanRecord], b: Sequence[SpanRecord], div: Divergence) -> Group:
    steps_a, steps_b = replayable_steps(a), replayable_steps(b)
    table = Table(header_style=f"bold {ACCENT}", box=box.SIMPLE_HEAD, pad_edge=False)
    table.add_column("step", justify="right")
    table.add_column("run A", overflow="fold", ratio=1)
    table.add_column("run B", overflow="fold", ratio=1)
    table.add_column("")
    for i in range(max(len(steps_a), len(steps_b))):
        sa = steps_a[i] if i < len(steps_a) else None
        sb = steps_b[i] if i < len(steps_b) else None
        if sa is not None and sb is not None and span_key(sa) == span_key(sb):
            status = (
                Text("same", style="green")
                if sa.output == sb.output and sa.status == sb.status
                else Text("output differs", style="yellow")
            )
        else:
            status = Text("DIVERGED", style="bold red")
        table.add_row(str(i), _call(sa), _call(sb), status)
        if div.first is not None and i >= div.first.step:
            rest = max(len(steps_a), len(steps_b)) - i - 1
            if rest:
                table.add_row(
                    "",
                    Text(f"... {rest} more step(s) after the divergence", style="grey62"),
                    "",
                    "",
                )
            break
    return Group(table, render_divergence(div))


def _call(span: SpanRecord | None) -> Text:
    if span is None:
        return Text("(none)", style="grey50")
    text = _badge(span)
    text.append(f" {span.name}({_preview(span.input, 40)})")
    text.append(
        f" -> {_preview(span.output if span.error is None else span.error, 40)}", style="grey62"
    )
    return text


def _root_output(tree: Any) -> Any:
    return tree.roots[0].span.output if tree.roots else None
