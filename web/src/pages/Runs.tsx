import { Link, useNavigate } from "react-router-dom";
import { api } from "../api";
import { EmptyState, ErrorView, Loading, PageHeader, StatusBadge } from "../components/common";
import { int, ms, shortId, usd, when } from "../format";
import { useAsync } from "../hooks";

export function Runs() {
  const navigate = useNavigate();
  const { data, error, loading } = useAsync(() => api.runs(), []);
  if (error) return <ErrorView error={error} />;
  if (loading || !data) return <Loading />;
  return (
    <>
      <PageHeader
        title="Traces"
        description="Every traced run, newest first. Open one for its timeline of LLM calls, tool calls and steps."
      />
      {!data.length ? (
        <EmptyState title="No traces yet">
          Runs are recorded by <code>agenteval run</code>, or by any <code>with agenteval.run():</code> block in your code.
        </EmptyState>
      ) : (
        <div className="card flush">
          <div className="table-wrap">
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
        </div>
      )}
    </>
  );
}
