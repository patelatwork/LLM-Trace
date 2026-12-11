import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, type Span, type SpanNode } from "../api";
import { ErrorView, JsonView, KindBadge, Loading, StatusBadge, Tile } from "../components/common";
import { Waterfall } from "../components/Waterfall";
import { int, ms, shortId, usd, when } from "../format";
import { useAsync } from "../hooks";

function findSpan(nodes: SpanNode[], id: string | null): Span | null {
  for (const n of nodes) {
    if (n.span.span_id === id) return n.span;
    const hit = findSpan(n.children, id);
    if (hit) return hit;
  }
  return null;
}

export function Run() {
  const { id = "" } = useParams();
  const { data, error, loading } = useAsync(() => api.run(id), [id]);
  const [selected, setSelected] = useState<string | null>(null);
  useEffect(() => setSelected(data?.roots[0]?.span.span_id ?? null), [data]);
  const span = useMemo(() => (data ? findSpan(data.roots, selected) : null), [data, selected]);

  if (error) return <ErrorView error={error} />;
  if (loading || !data) return <Loading />;
  const run = data.run;
  const task = typeof run.metadata.task === "string" ? run.metadata.task : null;
  const failed = data.scores.some((s) => s.errored || s.passed === false);

  return (
    <>
      <div className="crumbs">
        {run.experiment_id ? (
          <>
            <Link to={`/experiments/${run.experiment_id}`}>
              {String(run.metadata.eval ?? "experiment")} {shortId(run.experiment_id)}
            </Link>{" "}
            / task {task}
          </>
        ) : (
          <Link to="/runs">Traces</Link>
        )}
      </div>
      <div className="page-head">
        <h1>{run.name ?? shortId(run.run_id)}</h1>
        <StatusBadge status={run.status === "error" ? "error" : data.scores.length ? (failed ? "fail" : "pass") : "neutral"}>
          {run.status === "error" ? "agent error" : data.scores.length ? (failed ? "failed" : "passed") : run.status}
        </StatusBadge>
        <span className="mono muted small">{run.run_id}</span>
        <span className="sub small">{when(run.started_at)}</span>
        {run.replay_of && (
          <span className="small">
            replay ({run.replay_mode}) of <Link to={`/runs/${run.replay_of}`}>{shortId(run.replay_of)}</Link>
          </span>
        )}
      </div>
      {run.error && <div className="notice bad">✕ {run.error}</div>}

      <div className="tiles">
        <Tile label="latency" value={ms(run.latency_ms)} />
        <Tile label="tokens in / out" value={`${int(run.input_tokens)} / ${int(run.output_tokens)}`} />
        <Tile label="cost" value={usd(run.cost_usd)} />
        <Tile label="spans" value={String(countSpans(data.roots))} />
      </div>

      {data.scores.length > 0 && (
        <div className="card" style={{ marginBottom: 14 }}>
          <h2>Scores</h2>
          <table>
            <thead>
              <tr>
                <th>evaluator</th>
                <th>result</th>
                <th className="num">score</th>
                <th>reason</th>
              </tr>
            </thead>
            <tbody>
              {data.scores.map((s) => (
                <tr key={s.evaluator}>
                  <td>
                    <strong>{s.evaluator}</strong> <span className="muted small">v{s.evaluator_version}</span>
                    {s.judge_model && <div className="muted small">judge: {s.judge_model}</div>}
                  </td>
                  <td>
                    <StatusBadge status={s.errored ? "error" : s.passed === false ? "fail" : s.passed ? "pass" : "neutral"} />
                  </td>
                  <td className="num">{s.score == null ? "–" : s.score.toFixed(2)}</td>
                  <td className="wrap small">{s.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {data.expected != null && (
            <div style={{ marginTop: 10 }}>
              <h3>Reference (expected)</h3>
              <JsonView value={data.expected} />
            </div>
          )}
        </div>
      )}

      <div className="split">
        <div className="card">
          <h2>Trace</h2>
          <Waterfall roots={data.roots} selected={selected} onSelect={(s) => setSelected(s.span_id)} />
        </div>
        <div className="card sticky">{span ? <SpanDetail span={span} /> : <div className="muted">Select a span.</div>}</div>
      </div>
    </>
  );
}

function countSpans(nodes: SpanNode[]): number {
  return nodes.reduce((n, node) => n + 1 + countSpans(node.children), 0);
}

function SpanDetail({ span }: { span: Span }) {
  const attrs = Object.entries(span.attributes);
  return (
    <div className="stack">
      <div className="row">
        <h2 style={{ margin: 0 }}>{span.name}</h2>
        <KindBadge kind={span.kind} />
        {span.status === "error" && <StatusBadge status="fail">error</StatusBadge>}
      </div>
      <dl className="kv">
        <dt>latency</dt>
        <dd>{ms(span.latency_ms)}</dd>
        {span.model && (
          <>
            <dt>model</dt>
            <dd>{span.model}</dd>
          </>
        )}
        {(span.input_tokens != null || span.output_tokens != null) && (
          <>
            <dt>tokens</dt>
            <dd>
              {int(span.input_tokens)} in / {int(span.output_tokens)} out
            </dd>
          </>
        )}
        {span.cost_usd != null && (
          <>
            <dt>cost</dt>
            <dd>{usd(span.cost_usd)}</dd>
          </>
        )}
        <dt>step</dt>
        <dd>#{span.seq}</dd>
      </dl>
      {span.error && <div className="notice bad">✕ {span.error}</div>}
      <div>
        <h3>Input</h3>
        <JsonView value={span.input} />
      </div>
      <div>
        <h3>Output</h3>
        <JsonView value={span.output} />
      </div>
      {attrs.length > 0 && (
        <div>
          <h3>Attributes</h3>
          <dl className="kv mono small">
            {attrs.map(([k, v]) => (
              <div key={k} style={{ display: "contents" }}>
                <dt>{k}</dt>
                <dd>{typeof v === "string" ? v : JSON.stringify(v)}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}
      {span.events.length > 0 && (
        <div>
          <h3>Events</h3>
          {span.events.map((e, i) => (
            <div key={i} className="small">
              <strong>{e.name}</strong> <span className="muted">{JSON.stringify(e.attributes)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
