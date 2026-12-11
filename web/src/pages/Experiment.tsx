import { useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, type TaskResult } from "../api";
import { ErrorView, Loading, StatusBadge, Tile } from "../components/common";
import { RateBar } from "../components/RateBar";
import { int, ms, pct, preview, shortId, usd, when } from "../format";
import { useAsync } from "../hooks";

type Filter = "all" | "failures" | "errors";

function failingReasons(r: TaskResult): string {
  if (r.error) return `agent error: ${r.error}`;
  return r.scores
    .filter((s) => s.errored || s.passed === false)
    .map((s) => `${s.evaluator}: ${s.reason ?? (s.errored ? "errored" : "failed")}`)
    .join("; ");
}

export function Experiment() {
  const { id = "" } = useParams();
  const navigate = useNavigate();
  const [filter, setFilter] = useState<Filter>("all");
  const [search, setSearch] = useState("");
  const { data, error, loading } = useAsync(() => api.experiment(id), [id]);

  const rows = useMemo(() => {
    const all = data?.results ?? [];
    return all.filter((r) => {
      if (filter === "failures" && r.passed) return false;
      if (filter === "errors" && r.status !== "error") return false;
      return !search || r.task_id.toLowerCase().includes(search.toLowerCase());
    });
  }, [data, filter, search]);

  if (error) return <ErrorView error={error} />;
  if (loading || !data) return <Loading />;
  const s = data.summary;
  const failures = data.results.filter((r) => !r.passed).length;

  return (
    <>
      <div className="crumbs">
        <Link to="/experiments">Experiments</Link> / {data.name}
      </div>
      <div className="page-head">
        <h1>{data.name}</h1>
        <span className="mono muted small">{data.id}</span>
        <span className="sub small">
          {when(data.created_at)} · dataset{" "}
          {data.suite_name ? (
            <Link to={`/datasets/${encodeURIComponent(data.suite_name)}?version=${encodeURIComponent(data.suite_version ?? "")}`}>
              {data.suite_name}
            </Link>
          ) : (
            "–"
          )}
          {data.suite_version ? `@${data.suite_version.slice(0, 12)}` : ""}
          {data.git_sha ? ` · git ${data.git_sha.slice(0, 7)}${data.config.git_dirty === true ? " (dirty)" : ""}` : ""}
        </span>
        <span className="spacer" />
        {data.previous_id && (
          <button onClick={() => navigate(`/compare?baseline=${data.previous_id}&candidate=${data.id}`)}>
            Compare with previous run
          </button>
        )}
      </div>

      <div className="tiles">
        <Tile
          label="pass rate"
          value={pct(s.pass_rate)}
          note={`95% CI ${pct(s.ci_low)} – ${pct(s.ci_high)}`}
        />
        <Tile label="runs passed" value={`${s.passed}/${s.n_runs}`} note={`${s.n_tasks} tasks`} />
        <Tile label="agent errors" value={int(s.n_agent_errors)} />
        <Tile label="latency p50 / p95" value={ms(s.latency_p50_ms)} note={`p95 ${ms(s.latency_p95_ms)}`} />
        <Tile
          label="agent cost"
          value={usd(s.total_cost_usd)}
          note={s.total_input_tokens != null ? `${int(s.total_input_tokens)} in / ${int(s.total_output_tokens)} out tokens` : undefined}
        />
        {s.judge_cost_usd != null && <Tile label="judge cost" value={usd(s.judge_cost_usd)} />}
      </div>

      <div className="grid cols-2" style={{ marginBottom: 14 }}>
        <div className="card">
          <h2>Evaluators</h2>
          {s.evaluators.length === 0 && <div className="muted">No evaluators ran.</div>}
          <table>
            <tbody>
              {s.evaluators.map((e) => (
                <tr key={e.name}>
                  <td style={{ width: "30%" }}>
                    <strong>{e.name}</strong> <span className="muted small">v{e.version}</span>
                  </td>
                  <td>
                    <RateBar
                      rate={e.pass_rate}
                      low={e.ci_low}
                      high={e.ci_high}
                      label={e.name}
                      width={200}
                      detail={`${e.passed}/${e.n}${e.errored ? `, ${e.errored} errored` : ""}`}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="card">
          <h2>LLM judges</h2>
          {data.judges.length === 0 ? (
            <div className="muted">
              This experiment has no <code>llm_judge</code> evaluators. Add one to grade open-ended answers, then label runs
              here to check it agrees with people.
            </div>
          ) : (
            <div className="stack">
              {data.judges.map((j) => (
                <div className="row" key={j}>
                  <strong>{j}</strong>
                  <span className="spacer" />
                  <Link to={`/experiments/${data.id}/label/${encodeURIComponent(j)}`}>
                    <button>Label runs</button>
                  </Link>
                  <Link to={`/experiments/${data.id}/calibration/${encodeURIComponent(j)}`}>
                    <button>Calibration</button>
                  </Link>
                </div>
              ))}
            </div>
          )}
          <dl className="kv" style={{ marginTop: 14 }}>
            <dt>agent</dt>
            <dd className="mono">{String(data.config.agent ?? "–")}</dd>
            <dt>repeats</dt>
            <dd>{String(data.config.repeats ?? 1)}</dd>
            {data.config.replay != null && (
              <>
                <dt>replay</dt>
                <dd className="mono small">{JSON.stringify(data.config.replay)}</dd>
              </>
            )}
          </dl>
        </div>
      </div>

      <div className="card" style={{ padding: 0 }}>
        <div className="row" style={{ padding: "12px 14px" }}>
          <h2 style={{ margin: 0 }}>Results</h2>
          <div className="segmented" role="group" aria-label="filter results">
            {(["all", "failures", "errors"] as Filter[]).map((f) => (
              <button key={f} className={filter === f ? "on" : undefined} onClick={() => setFilter(f)}>
                {f === "all" ? `All ${data.results.length}` : f === "failures" ? `Failures ${failures}` : `Errors ${s.n_agent_errors}`}
              </button>
            ))}
          </div>
          <span className="spacer" />
          <input type="search" placeholder="Task id" value={search} onChange={(e) => setSearch(e.target.value)} aria-label="Filter by task id" />
        </div>
        <div style={{ overflowX: "auto" }}>
          <table>
            <thead>
              <tr>
                <th>task</th>
                <th>result</th>
                <th>input</th>
                <th>output</th>
                <th>why it failed</th>
                <th className="num">latency</th>
                <th className="num">cost</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.run_id} className="clickable" onClick={() => navigate(`/runs/${r.run_id}`)}>
                  <td>
                    <Link to={`/runs/${r.run_id}`} onClick={(e) => e.stopPropagation()}>
                      {r.task_id}
                    </Link>
                    {r.repeat > 0 && <span className="muted small"> #{r.repeat}</span>}
                  </td>
                  <td>
                    <StatusBadge status={r.status === "error" ? "error" : r.passed ? "pass" : "fail"} />
                  </td>
                  <td className="clip muted small">{preview(r.input, 80)}</td>
                  <td className="clip small">{preview(r.output, 100)}</td>
                  <td className="small wrap" style={{ maxWidth: 380 }}>
                    {r.passed ? "" : failingReasons(r)}
                  </td>
                  <td className="num">{ms(r.latency_ms)}</td>
                  <td className="num">{usd(r.cost_usd)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {!rows.length && <div className="empty">No results match this filter.</div>}
        </div>
      </div>
      <p className="muted small">Run ids: click a row to open its trace. Experiment {shortId(data.id)}.</p>
    </>
  );
}
