import { pct, when } from "../format";
import { useTip } from "./Tooltip";

export interface Point {
  value: number | null;
  label: string;
  at: string;
}

/**
 * Pass rate over an eval's experiments, oldest to newest, on a fixed 0-100% scale.
 * One series, so one hue and no legend; hover a point for its value.
 */
export function Sparkline({ points, width = 160, height = 40 }: { points: Point[]; width?: number; height?: number }) {
  const tip = useTip();
  const pad = 5;
  const usable = points.filter((p) => p.value != null);
  if (usable.length < 2) {
    return <div className="muted small spark-empty">{usable.length ? "one run so far" : "no runs"}</div>;
  }
  const x = (i: number) => pad + (i / (points.length - 1)) * (width - 2 * pad);
  const y = (v: number) => pad + (1 - v) * (height - 2 * pad);
  let d = "";
  points.forEach((p, i) => {
    if (p.value == null) return;
    d += `${d ? "L" : "M"}${x(i).toFixed(1)},${y(p.value).toFixed(1)}`;
  });
  const slot = (width - 2 * pad) / Math.max(1, points.length - 1);
  return (
    <svg width={width} height={height} role="img" aria-label={`pass rate trend over ${points.length} runs`} style={{ display: "block" }}>
      <line x1={pad} x2={width - pad} y1={y(1)} y2={y(1)} stroke="var(--grid)" strokeDasharray="2 3" />
      <line x1={pad} x2={width - pad} y1={y(0)} y2={y(0)} stroke="var(--grid)" />
      <path d={d} fill="none" stroke="var(--ci)" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
      {points.map((p, i) =>
        p.value == null ? null : (
          <g key={i}>
            <circle cx={x(i)} cy={y(p.value)} r={i === points.length - 1 ? 4 : 2.5} fill="var(--ci)" stroke="var(--surface)" strokeWidth={2} />
            <rect
              x={x(i) - slot / 2}
              y={0}
              width={slot}
              height={height}
              fill="transparent"
              {...tip(
                <>
                  <strong>{pct(p.value)}</strong>
                  {p.label} · {when(p.at)}
                </>,
              )}
            />
          </g>
        ),
      )}
    </svg>
  );
}
