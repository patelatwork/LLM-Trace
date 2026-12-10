import { useMemo } from "react";
import type { Span, SpanNode } from "../api";
import { ms, usd } from "../format";

import { useTip } from "./Tooltip";

interface Row {
  span: Span;
  depth: number;
  start: number; // ms from the run's first span
  duration: number;
}

export const KINDS = ["chain", "llm", "tool", "retriever", "agent_step"] as const;

function flatten(nodes: SpanNode[]): Row[] {
  const rows: Row[] = [];
  const walk = (list: SpanNode[], depth: number) => {
    for (const node of list) {
      rows.push({ span: node.span, depth, start: 0, duration: 0 });
      walk(node.children, depth + 1);
    }
  };
  walk(nodes, 0);
  return rows;
}

/** Each span as a bar on the run's timeline, nested by parent, colored by kind. */
export function Waterfall({
  roots,
  selected,
  onSelect,
}: {
  roots: SpanNode[];
  selected: string | null;
  onSelect: (span: Span) => void;
}) {
  const tip = useTip();
  const { rows, total } = useMemo(() => {
    const rows = flatten(roots);
    if (!rows.length) return { rows, total: 0 };
    const t0 = Math.min(...rows.map((r) => Date.parse(r.span.started_at)));
    for (const r of rows) {
      r.start = Date.parse(r.span.started_at) - t0;
      r.duration = r.span.latency_ms ?? 0;
    }
    const total = Math.max(1, ...rows.map((r) => r.start + r.duration));
    return { rows, total };
  }, [roots]);
  const kinds = KINDS.filter((k) => rows.some((r) => r.span.kind === k));
  if (!rows.length) return <div className="empty">This run recorded no spans.</div>;
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  return (
    <div>
      <div className="legend" style={{ marginBottom: 8 }} aria-label="span kinds">
        {kinds.map((k) => (
          <span key={k}>
            <span className="swatch" style={{ background: `var(--kind-${k})` }} />
            {k.replace("_", " ")}
          </span>
        ))}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "minmax(200px, 34%) 1fr", fontSize: 13 }}>
        <div className="muted small" style={{ padding: "0 8px 4px" }}>
          span
        </div>
        <div style={{ position: "relative", height: 18, borderBottom: "1px solid var(--axis)" }}>
          {ticks.map((t) => (
            <span
              key={t}
              className="muted small"
              style={{
                position: "absolute",
                left: `${t * 100}%`,
                transform: t === 0 ? "none" : t === 1 ? "translateX(-100%)" : "translateX(-50%)",
                fontVariantNumeric: "tabular-nums",
                whiteSpace: "nowrap",
              }}
            >
              {ms(total * t)}
            </span>
          ))}
        </div>
        {rows.map((r) => {
          const isSel = r.span.span_id === selected;
          const left = (r.start / total) * 100;
          const width = Math.max((r.duration / total) * 100, 0.3);
          const err = r.span.status === "error";
          return (
            <div
              key={r.span.span_id}
              role="button"
              tabIndex={0}
              aria-pressed={isSel}
              onClick={() => onSelect(r.span)}
              onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && onSelect(r.span)}
              style={{ display: "contents", cursor: "pointer" }}
              {...tip(
                <>
                  <strong>{r.span.name}</strong>
                  {r.span.kind.replace("_", " ")} · {ms(r.duration)} · starts at {ms(r.start)}
                  {r.span.model && (
                    <>
                      <br />
                      {r.span.model}
                    </>
                  )}
                  {(r.span.input_tokens != null || r.span.cost_usd != null) && (
                    <>
                      <br />
                      {r.span.input_tokens ?? 0} in / {r.span.output_tokens ?? 0} out tokens ·{" "}
                      {usd(r.span.cost_usd)}
                    </>
                  )}
                  {err && (
                    <>
                      <br />✕ {r.span.error}
                    </>
                  )}
                </>,
              )}
            >
              <div
                style={{
                  padding: "4px 8px",
                  paddingLeft: 8 + r.depth * 14,
                  borderBottom: "1px solid var(--grid)",
                  background: isSel ? "var(--wash)" : undefined,
                  display: "flex",
                  gap: 6,
                  alignItems: "center",
                  minWidth: 0,
                }}
              >
                <span
                  aria-hidden="true"
                  style={{ width: 8, height: 8, borderRadius: 2, flex: "none", background: `var(--kind-${r.span.kind})` }}
                />
                <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {r.span.name}
                </span>
                <span className="muted small" style={{ flex: "none" }}>
                  {r.span.kind === "chain" ? "" : r.span.kind.replace("_", " ")}
                </span>
                {err && (
                  <span className="badge fail" style={{ marginLeft: "auto" }}>
                    ✕ error
                  </span>
                )}
              </div>
              <div
                style={{
                  position: "relative",
                  borderBottom: "1px solid var(--grid)",
                  background: isSel ? "var(--wash)" : undefined,
                }}
              >
                <div
                  style={{
                    position: "absolute",
                    top: 7,
                    height: 12,
                    left: `${left}%`,
                    width: `${width}%`,
                    minWidth: 2,
                    borderRadius: 4,
                    background: `var(--kind-${r.span.kind})`,
                    boxShadow: err ? "0 0 0 2px var(--surface), 0 0 0 3.5px var(--critical)" : undefined,
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}


