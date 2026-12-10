import { Link, useParams } from "react-router-dom";
import { api, type Calibration as Cal } from "../api";
import { ErrorView, Loading, StatusBadge, Tile, Warnings } from "../components/common";
import { useTip } from "../components/Tooltip";
import { pct } from "../format";
import { useAsync } from "../hooks";

// Sequential ramp (one hue, light -> dark) for confusion-matrix counts.
const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];

function trust(kappa: number | null) {
  if (kappa == null) return <StatusBadge status="neutral">undefined</StatusBadge>;
  if (kappa > 0.6) return <StatusBadge status="pass">trustworthy</StatusBadge>;
  if (kappa > 0.4) return <StatusBadge status="error">use with care</StatusBadge>;
  return <StatusBadge status="fail">not trustworthy</StatusBadge>;
}

export function Calibration() {
  const { id = "", rubric = "" } = useParams();
  const { data, error, loading } = useAsync(() => api.calibration(id, rubric), [id, rubric]);
  if (error) return <ErrorView error={error} />;
  if (loading || !data) return <Loading />;
  return (
    <>
      <div className="crumbs">
        <Link to={`/experiments/${data.experiment_id}`}>{data.experiment_name}</Link> / calibration of {rubric}
      </div>
      <div className="page-head">
        <h1>Calibration of “{rubric}”</h1>
        {trust(data.kappa)}
        <span className="spacer" />
        <Link to={`/experiments/${id}/label/${encodeURIComponent(rubric)}`}>
          <button>Label more runs</button>
        </Link>
      </div>
      {data.n === 0 ? (
        <div className="card empty">
          No labels yet. <Link to={`/experiments/${id}/label/${encodeURIComponent(rubric)}`}>Label some runs</Link> to measure how well
          the judge agrees with people.
        </div>
      ) : (
        <>
          <div className="tiles">
            <Tile
              label={`Cohen's kappa${data.weighted ? " (quadratic)" : ""}`}
              value={data.kappa == null ? "–" : data.kappa.toFixed(3)}
              note={`${data.interpretation}${data.kappa_ci ? ` · 95% CI ${data.kappa_ci[0].toFixed(2)} – ${data.kappa_ci[1].toFixed(2)}` : ""}`}
            />
            <Tile label="raw agreement" value={pct(data.agreement)} note={`${data.n} labeled runs`} />
            <Tile
              label="human vs human"
              value={data.human_kappa == null ? "–" : data.human_kappa.toFixed(3)}
              note={data.human_kappa == null ? "needs two labelers on the same runs" : `${data.human_pairs} shared runs: the ceiling for a judge`}
            />
            <Tile label="labelers" value={String(data.labelers.length)} note={data.labelers.join(", ")} />
            <Tile label="unlabeled runs" value={String(data.unlabeled_runs)} />
          </div>
          <Warnings items={data.warnings} />
          <p className="muted small">
            Kappa corrects agreement for chance: 0 is no better than guessing, above 0.6 is substantial. Gate on a judge only once it clears
            0.6 on 30+ labeled runs (aim for 50+).
          </p>
          <div className="grid cols-2">
            <div className="card">
              <h2>Confusion matrix</h2>
              <Confusion cal={data} />
            </div>
            <div className="card">
              <h2>Disagreements ({data.disagreements.length})</h2>
              {data.disagreements.length === 0 ? (
                <div className="muted">The judge agreed with every label.</div>
              ) : (
                <table>
                  <thead>
                    <tr>
                      <th>task</th>
                      <th>human</th>
                      <th>judge</th>
                      <th>judge's reasoning / human note</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.disagreements.map((d) => (
                      <tr key={`${d.run_id}-${d.labeler}`}>
                        <td>
                          <Link to={`/runs/${d.run_id}`}>{d.task_id}</Link>
                          <div className="muted small">{d.labeler}</div>
                        </td>
                        <td>{String(d.human)}</td>
                        <td>{String(d.judge)}</td>
                        <td className="small wrap">
                          {d.judge_reason && <div>{d.judge_reason}</div>}
                          {d.note && <div className="muted">note: {d.note}</div>}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </>
      )}
    </>
  );
}

function Confusion({ cal }: { cal: Cal }) {
  const tip = useTip();
  const count = (h: string | number, j: string | number) =>
    cal.confusion.find((c) => String(c.human) === String(h) && String(c.judge) === String(j))?.count ?? 0;
  const max = Math.max(1, ...cal.confusion.map((c) => c.count));
  return (
    <table style={{ width: "auto" }}>
      <thead>
        <tr>
          <th className="muted small">human ↓ / judge →</th>
          {cal.categories.map((c) => (
            <th key={String(c)} className="num">
              {String(c)}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {cal.categories.map((h) => (
          <tr key={String(h)}>
            <th>{String(h)}</th>
            {cal.categories.map((j) => {
              const n = count(h, j);
              const step = n === 0 ? -1 : Math.min(RAMP.length - 1, Math.round((n / max) * (RAMP.length - 1)));
              const dark = step >= 3;
              return (
                <td
                  key={String(j)}
                  className="num"
                  style={{
                    background: step < 0 ? "var(--surface-2)" : RAMP[step],
                    color: step < 0 ? "var(--ink-2)" : dark ? "#ffffff" : "#191919",
                    border: "2px solid var(--surface)",
                    fontWeight: String(h) === String(j) ? 700 : 400,
                    minWidth: 56,
                    textAlign: "center",
                  }}
                  {...tip(
                    <>
                      <strong>
                        human {String(h)}, judge {String(j)}
                      </strong>
                      {n} run{n === 1 ? "" : "s"}
                      {String(h) === String(j) ? " (agree)" : " (disagree)"}
                    </>,
                  )}
                >
                  {n}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
