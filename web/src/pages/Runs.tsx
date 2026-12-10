import { Link, useNavigate } from "react-router-dom";
import { api } from "../api";
import { ErrorView, Loading, StatusBadge } from "../components/common";
import { int, ms, shortId, usd, when } from "../format";
import { useAsync } from "../hooks";

export function Runs() {
  const navigate = useNavigate();
  const { data, error, loading } = useAsync(() => api.runs(), []);
  if (error) return <ErrorView error={error} />;
  if (loading || !data) return <Loading />;
  return (
    <>
      <div className="page-head">
        <h1>Runs</h1>
        <span className="sub">every traced run, newest first</span>
      </div>
      {!data.length ? (
        <div className="card empty">No runs recorded yet.</div>
      ) : (
        <div className="card" style={{ padding: 0, overflowX: "auto" }}>
          <table>
            <thead>
              <tr>
                <th>run</th>
                <th>status</th>
                <th>experiment</th>
                <th className="num">latency</th>
                <th className="num">tokens</th>
                <th className="num">cost</th>
                <th>started</th>
              </tr>
            </thead>
            <tbody>
              {data.map((r) => (
                <tr key={r.run_id} className="clickable" onClick={() => navigate(`/runs/${r.run_id}`)}>
                  <td>
                    <Link to={`/runs/${r.run_id}`} onClick={(e) => e.stopPropagation()}>
                      {r.name ?? shortId(r.run_id)}
                    </Link>
                  </td>
                  <td>
                    <StatusBadge status={r.status === "error" ? "error" : r.status === "ok" ? "pass" : "neutral"}>
                      {r.status}
                    </StatusBadge>
                  </td>
                  <td>
                    {r.experiment_id ? (
                      <Link to={`/experiments/${r.experiment_id}`} onClick={(e) => e.stopPropagation()}>
                        {shortId(r.experiment_id)}
                      </Link>
                    ) : (
                      <span className="muted">–</span>
                    )}
                  </td>
                  <td className="num">{ms(r.latency_ms)}</td>
                  <td className="num">{r.input_tokens == null ? "–" : `${int(r.input_tokens)} / ${int(r.output_tokens)}`}</td>
                  <td className="num">{usd(r.cost_usd)}</td>
                  <td className="muted small">{when(r.started_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
