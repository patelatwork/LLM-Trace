import { useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { api, type Metric, type TaskChange } from "../api";
import { ErrorView, Loading, StatusBadge, Warnings } from "../components/common";
import { useTip } from "../components/Tooltip";
import { ms, pct, pValue, shortId, signed, usd, when } from "../format";
import { useAsync } from "../hooks";

export function Compare() {
  const [params] = useSearchParams();
  const baseline = params.get("baseline");
  const candidate = params.get("candidate");
  if (!baseline || !candidate) return <Picker />;
  return <ComparisonView baseline={baseline} candidate={candidate} />;
}

function Picker() {
  const navigate = useNavigate();
  const { data, error } = useAsync(() => api.experiments(), []);
  const [a, setA] = useState("");
  const [b, setB] = useState("");
  if (error) return <ErrorView error={error} />;
  if (!data) return <Loading />;
  const option = (id: string) => {
    const e = data.find((x) => x.id === id)!;
    return `${e.name} · ${shortId(e.id)} · ${when(e.created_at)} · ${pct(e.summary.pass_rate)}`;
  };
  return (
    <>
      <div className="page-head">
        <h1>Compare experiments</h1>
        <span className="sub">paired task by task, with significance testing</span>
      </div>
      <div className="card stack" style={{ maxWidth: 720 }}>
        {(
          [
            ["Baseline (before)", a, setA],
            ["Candidate (after)", b, setB],
          ] as const
        ).map(([label, value, set]) => (
          <label key={label} className="stack" style={{ gap: 4 }}>
            <span className="muted small">{label}</span>
            <select value={value} onChange={(e) => set(e.target.value)}>
              <option value="">choose an experiment…</option>
              {data.map((e) => (
                <option key={e.id} value={e.id}>
                  {option(e.id)}
                </option>
              ))}
            </select>
          </label>
        ))}
        <div>
          <button className="primary" disabled={!a || !b || a === b} onClick={() => navigate(`/compare?baseline=${a}&candidate=${b}`)}>
            Compare
          </button>
        </div>
      </div>
    </>
  );
}

function verdictBadge(m: Metric) {
  if (m.verdict === "regressed") return <StatusBadge status="fail">regressed</StatusBadge>;
  if (m.verdict === "improved") return <StatusBadge status="pass">improved</StatusBadge>;
  return <StatusBadge status="neutral">no significant change</StatusBadge>;
}

function budgetValue(m: Metric, v: number) {
  return m.name === "cost" ? usd(v) : ms(v);
}

function ComparisonView({ baseline, candidate }: { baseline: string; candidate: string }) {
  const { data, error, loading } = useAsync(() => api.compare(baseline, candidate), [baseline, candidate]);
  if (error) return <ErrorView error={error} />;
  if (loading || !data) return <Loading what="Comparing" />;
  const quality = data.metrics.filter((m) => m.kind === "quality");
  const budget = data.metrics.filter((m) => m.kind === "budget");
  const extent = Math.max(0.05, ...quality.flatMap((m) => [Math.abs(m.ci_low), Math.abs(m.ci_high), Math.abs(m.diff)]));

  return (
    <>
      <div className="crumbs">
        <Link to="/compare">Compare</Link>
      </div>
      <div className="page-head">
        <h1>
          {data.baseline.name} → {data.candidate.name}
        </h1>
        <span className="sub small">
          <Link to={`/experiments/${data.baseline.id}`}>{shortId(data.baseline.id)}</Link> ({when(data.baseline.created_at)}) vs{" "}
          <Link to={`/experiments/${data.candidate.id}`}>{shortId(data.candidate.id)}</Link> ({when(data.candidate.created_at)}) ·{" "}
          {data.n_paired} paired tasks
        </span>
      </div>
      {data.gate.passed ? (
        <div className="notice good">✓ Gate passed: no significant regression.</div>
      ) : (
        <div className="notice bad">
          <strong>✕ Gate failed.</strong>
          <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>
            {data.gate.failures.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
        </div>
      )}
      <Warnings items={data.warnings} />

      <div className="card" style={{ marginBottom: 14 }}>
        <h2>Quality</h2>
        <p className="muted small" style={{ marginTop: -4 }}>
          Change in pass rate (candidate − baseline) with its 95% bootstrap interval. p is Holm-adjusted across these metrics.
        </p>
        <table>
          <thead>
            <tr>
              <th>metric</th>
              <th className="num">baseline</th>
              <th className="num">candidate</th>
              <th className="num">change</th>
              <th style={{ minWidth: 280 }}>
                <DiffAxis extent={extent} />
              </th>
              <th className="num">p</th>
              <th className="num">tasks changed</th>
              <th>verdict</th>
            </tr>
          </thead>
          <tbody>
            {quality.map((m) => (
              <tr key={m.name}>
                <td>
                  <strong>{m.name}</strong>
                </td>
                <td className="num">{pct(m.baseline)}</td>
                <td className="num">{pct(m.candidate)}</td>
                <td className="num">{signed(m.diff)}</td>
                <td>
                  <DiffDot m={m} extent={extent} />
                </td>
                <td className="num">{pValue(m.p_adjusted)}</td>
                <td className="num">{m.diff_count}</td>
                <td>{verdictBadge(m)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {budget.length > 0 && (
        <div className="card" style={{ marginBottom: 14 }}>
          <h2>Budget</h2>
          <table>
            <thead>
              <tr>
                <th>metric</th>
                <th className="num">baseline (mean per task)</th>
                <th className="num">candidate</th>
                <th className="num">change</th>
                <th className="num">p</th>
                <th>verdict</th>
              </tr>
            </thead>
            <tbody>
              {budget.map((m) => (
                <tr key={m.name}>
                  <td>
                    <strong>{m.name}</strong>
                  </td>
                  <td className="num">{budgetValue(m, m.baseline)}</td>
                  <td className="num">{budgetValue(m, m.candidate)}</td>
                  <td className="num">
                    {m.relative_change == null ? "–" : `${m.relative_change > 0 ? "+" : ""}${(m.relative_change * 100).toFixed(0)}%`}
                  </td>
                  <td className="num">{pValue(m.p_adjusted)}</td>
                  <td>{verdictBadge(m)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="grid cols-2">
        <ChangeTable title={`Regressed tasks (${data.regressions.length})`} rows={data.regressions} empty="No task got worse." />
        <ChangeTable title={`Fixed tasks (${data.fixes.length})`} rows={data.fixes} empty="No task got better." />
      </div>
    </>
  );
}

const DIFF_W = 260;

function DiffAxis({ extent }: { extent: number }) {
  const label = (v: number) => `${v > 0 ? "+" : ""}${Math.round(v * 100)}`;
  return (
    <div style={{ position: "relative", width: DIFF_W, height: 14, fontWeight: 400 }} className="muted small">
      <span style={{ position: "absolute", left: 0 }}>{label(-extent)}</span>
      <span style={{ position: "absolute", left: "50%", transform: "translateX(-50%)" }}>0 pts</span>
      <span style={{ position: "absolute", right: 0 }}>{label(extent)}</span>
    </div>
  );
}

function DiffDot({ m, extent }: { m: Metric; extent: number }) {
  const tip = useTip();
  const x = (v: number) => ((v + extent) / (2 * extent)) * DIFF_W;
  const h = 20;
  return (
    <svg
      width={DIFF_W}
      height={h}
      role="img"
      aria-label={`${m.name}: change ${signed(m.diff)}, 95% CI ${signed(m.ci_low)} to ${signed(m.ci_high)}`}
      {...tip(
        <>
          <strong>{m.name}</strong>
          {pct(m.baseline)} → {pct(m.candidate)} ({signed(m.diff)})
          <br />
          95% CI {signed(m.ci_low)} to {signed(m.ci_high)}
          <br />p = {pValue(m.p_adjusted)} (Holm) · {m.diff_count} tasks changed
        </>,
      )}
    >
      <line x1={0} x2={DIFF_W} y1={h / 2} y2={h / 2} stroke="var(--grid)" />
      <line x1={x(0)} x2={x(0)} y1={2} y2={h - 2} stroke="var(--axis)" strokeWidth={1.5} />
      <line x1={x(m.ci_low)} x2={x(m.ci_high)} y1={h / 2} y2={h / 2} stroke="var(--ink-2)" strokeWidth={2} strokeLinecap="round" />
      <circle cx={x(m.diff)} cy={h / 2} r={5} fill="var(--ink)" stroke="var(--surface)" strokeWidth={2} />
      <rect width={DIFF_W} height={h} fill="transparent" />
    </svg>
  );
}

function ChangeTable({ title, rows, empty }: { title: string; rows: TaskChange[]; empty: string }) {
  return (
    <div className="card">
      <h2>{title}</h2>
      {rows.length === 0 ? (
        <div className="muted">{empty}</div>
      ) : (
        <table>
          <thead>
            <tr>
              <th>task</th>
              <th className="num">before → after</th>
              <th>reason</th>
              <th>runs</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((t) => (
              <tr key={t.task_id}>
                <td>{t.task_id}</td>
                <td className="num">
                  {pct(t.baseline, 0)} → {pct(t.candidate, 0)}
                </td>
                <td className="small wrap">{t.reason}</td>
                <td className="small" style={{ whiteSpace: "nowrap" }}>
                  <Link to={`/runs/${t.baseline_run}`}>before</Link> · <Link to={`/runs/${t.candidate_run}`}>after</Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
