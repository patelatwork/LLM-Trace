import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api";
import { ErrorView, Loading } from "../components/common";
import { RateBar } from "../components/RateBar";
import { ms, shortId, usd, when } from "../format";
import { useAsync } from "../hooks";

export function Experiments() {
  const [filter, setFilter] = useState("");
  const [picked, setPicked] = useState<string[]>([]);
  const navigate = useNavigate();
  const { data, error, loading } = useAsync(() => api.experiments(), []);

  if (error) return <ErrorView error={error} />;
  if (loading && !data) return <Loading />;
  const rows = (data ?? []).filter((e) => e.name.toLowerCase().includes(filter.toLowerCase()));

  const toggle = (id: string) =>
    setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id].slice(-2)));
  const compare = () => {
    // Older one is the baseline.
    const [a, b] = [...picked].sort((x, y) => {
      const ex = data!.find((e) => e.id === x)!;
      const ey = data!.find((e) => e.id === y)!;
      return ex.created_at.localeCompare(ey.created_at);
    });
    navigate(`/compare?baseline=${a}&candidate=${b}`);
  };

  return (
    <>
      <div className="page-head">
        <h1>Experiments</h1>
        <span className="sub">{data?.length ?? 0} most recent</span>
        <span className="spacer" />
        <input
          type="search"
          placeholder="Filter by name"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          aria-label="Filter experiments by name"
        />
        <button className="primary" disabled={picked.length !== 2} onClick={compare}>
          Compare {picked.length}/2
        </button>
      </div>
      {!data?.length ? (
        <div className="card empty">
          No experiments yet. Run <code>agenteval init</code> then <code>agenteval run evals/</code>, and refresh.
        </div>
      ) : (
        <div className="card" style={{ padding: 0, overflowX: "auto" }}>
          <table>
            <thead>
              <tr>
                <th style={{ width: 30 }} aria-label="select" />
                <th>name</th>
                <th>pass rate (95% CI)</th>
                <th className="num">runs</th>
                <th className="num">p50 latency</th>
                <th className="num">cost</th>
                <th>suite</th>
                <th>git</th>
                <th>created</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((e) => (
                <tr key={e.id} className={picked.includes(e.id) ? "selected" : undefined}>
                  <td>
                    <input
                      type="checkbox"
                      checked={picked.includes(e.id)}
                      onChange={() => toggle(e.id)}
                      aria-label={`select ${e.name} ${shortId(e.id)} for comparison`}
                    />
                  </td>
                  <td>
                    <Link to={`/experiments/${e.id}`}>
                      <strong>{e.name}</strong>
                    </Link>{" "}
                    <span className="muted mono small">{shortId(e.id)}</span>
                    {e.config.replay != null && <span className="badge neutral" style={{ marginLeft: 6 }}>replay</span>}
                  </td>
                  <td>
                    <RateBar
                      rate={e.summary.pass_rate}
                      low={e.summary.ci_low}
                      high={e.summary.ci_high}
                      label={e.name}
                      width={140}
                      detail={`${e.summary.passed}/${e.summary.n_runs}`}
                    />
                  </td>
                  <td className="num">{e.summary.n_runs}</td>
                  <td className="num">{ms(e.summary.latency_p50_ms)}</td>
                  <td className="num">{usd(e.summary.total_cost_usd)}</td>
                  <td className="muted small">
                    {e.suite_name}
                    {e.suite_version ? `@${e.suite_version.slice(0, 10)}` : ""}
                  </td>
                  <td className="mono small muted">
                    {e.git_sha ? e.git_sha.slice(0, 7) : "–"}
                    {e.config.git_dirty === true ? "*" : ""}
                  </td>
                  <td className="muted small">{when(e.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!rows.length && <div className="empty">No experiment matches “{filter}”.</div>}
        </div>
      )}
    </>
  );
}
