import { pct } from "../format";
import { useTip } from "./Tooltip";

/**
 * A pass rate on a fixed 0-100% scale with its 95% confidence interval as a whisker.
 * One series, so one hue; the value is printed beside the bar in text ink.
 */
export function RateBar({
  rate,
  low,
  high,
  label,
  detail,
  width = 260,
}: {
  rate: number | null;
  low: number | null;
  high: number | null;
  label: string;
  detail?: string;
  width?: number;
}) {
  const tip = useTip();
  const h = 18;
  const x = (v: number) => Math.max(0, Math.min(1, v)) * width;
  const barW = rate == null ? 0 : x(rate);
  return (
    <div className="row" style={{ gap: 10, flexWrap: "nowrap" }}>
      <svg
        width={width}
        height={h}
        role="img"
        aria-label={`${label}: ${pct(rate)}, 95% CI ${pct(low)} to ${pct(high)}`}
        {...tip(
          <>
            <strong>{label}</strong>
            {pct(rate)} pass rate
            <br />
            95% CI {pct(low)} – {pct(high)}
            {detail && (
              <>
                <br />
                {detail}
              </>
            )}
          </>,
        )}
        style={{ display: "block", flex: "none" }}
      >
        <rect x={0} y={4} width={width} height={10} rx={4} fill="var(--surface-2)" />
        {[0.25, 0.5, 0.75].map((t) => (
          <line key={t} x1={x(t)} x2={x(t)} y1={3} y2={15} stroke="var(--grid)" strokeWidth={1} />
        ))}
        {barW > 0 && <path d={roundedRight(0, 4, barW, 10, 4)} fill="var(--ci)" />}
        {low != null && high != null && (
          <g stroke="var(--ink)" strokeWidth={1.5}>
            <line x1={x(low)} x2={x(high)} y1={9} y2={9} />
            <line x1={x(low)} x2={x(low)} y1={5} y2={13} />
            <line x1={x(high)} x2={x(high)} y1={5} y2={13} />
          </g>
        )}
        <rect x={0} y={0} width={width} height={h} fill="transparent" />
      </svg>
      <span style={{ fontVariantNumeric: "tabular-nums", minWidth: 52 }}>{pct(rate)}</span>
      {detail && <span className="muted small">{detail}</span>}
    </div>
  );
}

/** A bar anchored at the left baseline with a rounded data end. */
export function roundedRight(x: number, y: number, w: number, h: number, r: number): string {
  const rr = Math.min(r, w, h / 2);
  return `M${x},${y} H${x + w - rr} Q${x + w},${y} ${x + w},${y + rr} V${y + h - rr} Q${x + w},${y + h} ${x + w - rr},${y + h} H${x} Z`;
}
