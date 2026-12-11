import { Link, useNavigate } from "react-router-dom";
import { api, type ExperimentHead } from "../api";
import { ErrorView, Loading, PageHeader, StatusBadge } from "../components/common";
import { Icon } from "../components/Icon";
import { RateBar } from "../components/RateBar";
import { Sparkline } from "../components/Sparkline";
import { int, pct, shortId, usd, when } from "../format";
import { useAsync } from "../hooks";

interface EvalTrend {
  name: string;
  latest: ExperimentHead;
  previous: ExperimentHead | null;
  history: ExperimentHead[]; // oldest first
}

function trends(experiments: ExperimentHead[]): EvalTrend[] {
  const byName = new Map<string, ExperimentHead[]>();
  for (const e of experiments) {
    if (e.config.replay != null) continue; // replays aren't the eval's own history
    byName.set(e.name, [...(byName.get(e.name) ?? []), e]);
  }
  return [...byName.entries()]
    .map(([name, list]) => {
      const sorted = [...list].sort((a, b) => a.created_at.localeCompare(b.created_at));
      const latest = sorted[sorted.length - 1];
      return { name, latest, previous: sorted.length > 1 ? sorted[sorted.length - 2] : null, history: sorted.slice(-12) };
    })
    .sort((a, b) => b.latest.created_at.localeCompare(a.latest.created_at));
}

function Delta({ now, before }: { now: number | null; before: number | null | undefined }) {
  if (now == null || before == null) return null;
  const d = (now - before) * 100;
  if (Math.abs(d) < 0.05) return <span className="delta flat">±0 pts</span>;
  return (
    <span className={d > 0 ? "delta up" : "delta down"}>
      {d > 0 ? "▲" : "▼"} {Math.abs(d).toFixed(1)} pts
    </span>
  );
}

function GettingStarted() {
  const steps = [
    {
      title: "Import a dataset",
      body: "Upload a .jsonl, .json or .csv file of test cases: an input and the expected answer.",
      action: (
        <Link to="/datasets/new" className="button primary">
          <Icon name="upload" size={14} /> Import dataset
        </Link>
      ),
    },
    {
      title: "Point an eval at it",
      body: (
        <>
          In Python: <code>agenteval.Eval(data="dataset:my-data", agent=my_agent, evaluators=[...])</code>.
          Or run <code>agenteval init</code> for a ready-made example.
        </>
      ),
    },
    {
      title: "Run it",
      body: (
        <>
          <code>agenteval run evals</code> scores every task and records a trace of each run. Results show up here.
        </>
      ),
    },
  ];
  return (
    <div className="card">
      <h2>Get started</h2>
      <ol className="steps">
        {steps.map((s, i) => (
          <li key={s.title}>
            <span className="step-n">{i + 1}</span>
            <div>
              <div className="step-title">{s.title}</div>
              <div className="muted">{s.body}</div>
              {s.action && <div style={{ marginTop: 10 }}>{s.action}</div>}
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}

export function Overview() {
  const navigate = useNavigate();
  const counts = useAsync(() => api.overview(), []);
  const exps = useAsync(() => api.experiments(), []);
  if (counts.error) return <ErrorView error={counts.error} />;
  if (exps.error) return <ErrorView error={exps.error} />;
  if (!counts.data || !exps.data) return <Loading />;
  const c = counts.data;
  const evals = trends(exps.data);
  const recent = exps.data.slice(0, 8);

  return (
    <>
      <PageHeader
        title="Overview"
        description="How each eval is doing, and the latest experiments."
        actions={
          <Link to="/datasets/new" className="button primary">
            <Icon name="upload" size={14} /> Import dataset
          </Link>
        }
      />

      <div className="tiles">
        <Link to="/experiments" className="tile link-tile">
          <div className="label">Experiments</div>
          <div className="value">{int(c.experiments)}</div>
          <div className="note">{evals.length} distinct evals</div>
        </Link>
        <Link to="/runs" className="tile link-tile">
          <div className="label">Traced runs</div>
          <div className="value">{int(c.runs)}</div>
          <div className="note">every LLM and tool call recorded</div>
        </Link>
        <Link to="/datasets" className="tile link-tile">
          <div className="label">Datasets</div>
          <div className="value">{int(c.datasets)}</div>
          <div className="note">{int(c.tasks)} tasks across all versions</div>
        </Link>
        <div className="tile">
          <div className="label">Agent spend</div>
          <div className="value">{usd(c.cost_usd)}</div>
          <div className="note">all recorded runs</div>
        </div>
      </div>

      {!evals.length ? (
        <GettingStarted />
      ) : (
        <>
          <section className="section">
            <div className="section-head">
              <h2>Evals</h2>
              <span className="muted small">latest pass rate, change since the previous run, and the trend</span>
            </div>
            <div className="eval-grid">
              {evals.map((t) => (
                <Link key={t.name} to={`/experiments/${t.latest.id}`} className="card eval-card">
                  <div className="row" style={{ justifyContent: "space-between", flexWrap: "nowrap" }}>
                    <strong className="eval-name">{t.name}</strong>
                    <span className="muted small">{when(t.latest.created_at)}</span>
                  </div>
                  <div className="row" style={{ alignItems: "baseline", gap: 10 }}>
                    <span className="big-number">{pct(t.latest.summary.pass_rate)}</span>
                    <Delta now={t.latest.summary.pass_rate} before={t.previous?.summary.pass_rate} />
                  </div>
                  <Sparkline
                    width={240}
                    points={t.history.map((e) => ({ value: e.summary.pass_rate, label: shortId(e.id), at: e.created_at }))}
                  />
                  <div className="muted small">
                    {t.latest.summary.passed}/{t.latest.summary.n_runs} runs passed · {t.latest.suite_name ?? "no dataset"}
                  </div>
                </Link>
              ))}
            </div>
          </section>

          <section className="section">
            <div className="section-head">
              <h2>Recent experiments</h2>
              <Link to="/experiments" className="small">
                View all <Icon name="arrow" size={12} />
              </Link>
            </div>
            <div className="card flush">
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>experiment</th>
                      <th>pass rate (95% CI)</th>
                      <th>result</th>
                      <th>dataset</th>
                      <th className="num">cost</th>
                      <th>created</th>
                    </tr>
                  </thead>
                  <tbody>
                    {recent.map((e) => {
                      const s = e.summary;
                      return (
                        <tr key={e.id} className="clickable" onClick={() => navigate(`/experiments/${e.id}`)}>
                          <td>
                            <Link to={`/experiments/${e.id}`} onClick={(ev) => ev.stopPropagation()}>
                              <strong>{e.name}</strong>
                            </Link>{" "}
                            <span className="muted mono small">{shortId(e.id)}</span>
                          </td>
                          <td>
                            <RateBar rate={s.pass_rate} low={s.ci_low} high={s.ci_high} label={e.name} width={120} />
                          </td>
                          <td>
                            {s.n_agent_errors > 0 ? (
                              <StatusBadge status="error">{s.n_agent_errors} errors</StatusBadge>
                            ) : s.passed === s.n_runs ? (
                              <StatusBadge status="pass">all passed</StatusBadge>
                            ) : (
                              <StatusBadge status="fail">{s.n_runs - s.passed} failing</StatusBadge>
                            )}
                          </td>
                          <td className="muted small">
                            {e.suite_name ? (
                              <Link to={`/datasets/${encodeURIComponent(e.suite_name)}`} onClick={(ev) => ev.stopPropagation()}>
                                {e.suite_name}
                              </Link>
                            ) : (
                              "–"
                            )}
                          </td>
                          <td className="num">{usd(s.total_cost_usd)}</td>
                          <td className="muted small">{when(e.created_at)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </section>
        </>
      )}
      {!evals.length && !c.datasets && (
        <p className="muted small" style={{ marginTop: 16 }}>
          Already running evals from code? Results land here automatically: this UI reads the same database as the CLI.
        </p>
      )}
    </>
  );
}

