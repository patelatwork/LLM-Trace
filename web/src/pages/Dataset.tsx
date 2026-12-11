import { useEffect, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { api, type DatasetTask } from "../api";
import { CopyButton } from "../components/CopyButton";
import { EmptyState, ErrorView, JsonView, Loading, PageHeader, Tabs } from "../components/common";
import { Icon } from "../components/Icon";
import { RateBar } from "../components/RateBar";
import { int, preview, shortId, usd, when } from "../format";
import { useAsync } from "../hooks";

const PAGE = 50;
type Tab = "items" | "experiments" | "code";

function ItemDrawer({ task, onClose }: { task: DatasetTask; onClose: () => void }) {
  useEffect(() => {
    const key = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [onClose]);
  return (
    <>
      <div className="scrim" onClick={onClose} aria-hidden="true" />
      <aside className="drawer" role="dialog" aria-label={`Task ${task.id}`}>
        <div className="drawer-head">
          <div>
            <div className="muted small">Task</div>
            <div className="mono strong">{task.id}</div>
          </div>
          <button className="ghost icon-btn" onClick={onClose} aria-label="Close">
            <Icon name="x" />
          </button>
        </div>
        <div className="drawer-body">
          <h3>Input</h3>
          <JsonView value={task.input} />
          <h3>Expected output</h3>
          <JsonView value={task.expected} empty="no reference answer" />
          <h3>Metadata</h3>
          <JsonView value={task.metadata ?? null} empty="none" />
        </div>
      </aside>
    </>
  );
}

function Items({ name, version, total }: { name: string; version: string; total: number }) {
  const [search, setSearch] = useState("");
  const [query, setQuery] = useState("");
  const [offset, setOffset] = useState(0);
  const [open, setOpen] = useState<DatasetTask | null>(null);
  useEffect(() => {
    const t = setTimeout(() => {
      setQuery(search);
      setOffset(0);
    }, 250);
    return () => clearTimeout(t);
  }, [search]);
  useEffect(() => setOffset(0), [version]);
  const { data, error } = useAsync(() => api.datasetTasks(name, version, offset, PAGE, query), [name, version, offset, query]);
  const shown = data?.total ?? total;

  return (
    <div className="card flush">
      <div className="toolbar">
        <div className="search">
          <Icon name="search" size={14} />
          <input type="search" placeholder="Search ids, inputs, answers, metadata" value={search} onChange={(e) => setSearch(e.target.value)} aria-label="Search tasks" />
        </div>
        <span className="muted small">
          {query ? `${int(shown)} of ${int(total)} match` : `${int(total)} tasks`}
        </span>
      </div>
      {error ? (
        <div className="empty error-box">{error.message}</div>
      ) : !data ? (
        <Loading />
      ) : !data.tasks.length ? (
        <div className="empty">No task matches “{query}”.</div>
      ) : (
        <div className="table-wrap">
          <table className="fixed">
            <thead>
              <tr>
                <th style={{ width: "14%" }}>id</th>
                <th style={{ width: "40%" }}>input</th>
                <th style={{ width: "26%" }}>expected</th>
                <th>metadata</th>
              </tr>
            </thead>
            <tbody>
              {data.tasks.map((t) => (
                <tr key={t.id} className="clickable" onClick={() => setOpen(t)}>
                  <td className="mono small clip">{t.id}</td>
                  <td>
                    <span className="cell-json">{preview(t.input, 160)}</span>
                  </td>
                  <td>{t.expected == null ? <span className="muted">–</span> : <span className="cell-json">{preview(t.expected, 120)}</span>}</td>
                  <td className="muted">{t.metadata ? <span className="cell-json">{preview(t.metadata, 100)}</span> : "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {data && shown > PAGE && (
        <div className="pager">
          <span className="muted small">
            {int(offset + 1)}–{int(Math.min(offset + PAGE, shown))} of {int(shown)}
          </span>
          <div className="row" style={{ gap: 6 }}>
            <button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
              Previous
            </button>
            <button disabled={offset + PAGE >= shown} onClick={() => setOffset(offset + PAGE)}>
              Next
            </button>
          </div>
        </div>
      )}
      {open && <ItemDrawer task={open} onClose={() => setOpen(null)} />}
    </div>
  );
}

export function Dataset() {
  const { name = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const version = params.get("version");
  const [tab, setTab] = useState<Tab>("items");
  const [confirming, setConfirming] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const { data, error } = useAsync(() => api.dataset(name, version), [name, version]);
  useEffect(() => {
    setConfirming(false);
    setActionError(null);
  }, [name, version]);

  if (error) {
    return (
      <>
        <PageHeader crumbs={<Link to="/datasets">Datasets</Link>} title={name} />
        <ErrorView error={error} />
      </>
    );
  }
  if (!data) return <Loading />;

  const latest = data.versions[0];
  const isLatest = data.version === latest.version;
  const usedHere = data.n_experiments;
  const ref = isLatest ? `dataset:${data.name}` : `dataset:${data.name}@${data.version}`;
  const snippet = `import agenteval
from agenteval.evals import exact_match, no_error

from my_app import my_agent  # your agent: any sync or async function

${data.name.replace(/\W+/g, "_").replace(/^(\d)/, "_$1").toLowerCase()} = agenteval.Eval(
    name="${data.name}",
    data="${ref}",${isLatest ? "  # always the newest version" : ""}
    agent=my_agent,
    evaluators=[exact_match(), no_error()],
)`;

  const remove = async () => {
    try {
      const res = await api.deleteDatasetVersion(data.name, data.version);
      if (res.remaining_versions === 0) navigate("/datasets");
      else setParams({});
    } catch (e) {
      setActionError((e as Error).message);
      setConfirming(false);
    }
  };

  return (
    <>
      <PageHeader
        crumbs={
          <>
            <Link to="/datasets">Datasets</Link> / {data.name}
          </>
        }
        title={
          <span className="row" style={{ gap: 10, flexWrap: "nowrap" }}>
            <Icon name="database" size={20} />
            {data.name}
          </span>
        }
        description={data.description ?? undefined}
        actions={
          <>
            <select
              value={data.version}
              onChange={(e) => setParams(e.target.value === latest.version ? {} : { version: e.target.value })}
              aria-label="Dataset version"
            >
              {data.versions.map((v, i) => (
                <option key={v.version} value={v.version}>
                  {v.version.slice(0, 14)} · {v.n_tasks} tasks{i === 0 ? " · latest" : ""}
                </option>
              ))}
            </select>
            <a className="button" href={api.exportUrl(data.name, data.version)} download>
              <Icon name="download" size={14} /> Export JSONL
            </a>
            <Link className="button primary" to={`/datasets/new?name=${encodeURIComponent(data.name)}`}>
              <Icon name="plus" size={14} /> New version
            </Link>
          </>
        }
      />

      {params.get("imported") && (
        <div className="notice good">
          Imported {int(data.n_tasks)} tasks as version <span className="mono">{data.version.slice(0, 12)}</span>. Use it from an
          eval with <code>data="{ref}"</code>.
        </div>
      )}
      {actionError && <div className="notice bad">{actionError}</div>}

      <div className="tiles">
        <div className="tile">
          <div className="label">Tasks</div>
          <div className="value">{int(data.n_tasks)}</div>
          <div className="note">in this version</div>
        </div>
        <div className="tile">
          <div className="label">Versions</div>
          <div className="value">{data.versions.length}</div>
          <div className="note">{isLatest ? "viewing the latest" : `viewing one from ${when(data.created_at)}`}</div>
        </div>
        <div className="tile">
          <div className="label">Experiments</div>
          <div className="value">{data.experiments.length}</div>
          <div className="note">{usedHere} on this version</div>
        </div>
        <div className="tile">
          <div className="label">Created</div>
          <div className="value small-value">{when(data.created_at)}</div>
          <div className="note mono">{data.suite_hash.slice(7, 19)}</div>
        </div>
      </div>

      <Tabs<Tab>
        value={tab}
        onChange={setTab}
        tabs={[
          { id: "items", label: "Items", count: data.n_tasks },
          { id: "experiments", label: "Experiments", count: data.experiments.length },
          { id: "code", label: "Use in code" },
        ]}
      />

      {tab === "items" && <Items name={data.name} version={data.version} total={data.n_tasks} />}

      {tab === "experiments" &&
        (data.experiments.length ? (
          <div className="card flush">
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>experiment</th>
                    <th>pass rate (95% CI)</th>
                    <th>version</th>
                    <th className="num">cost</th>
                    <th>created</th>
                  </tr>
                </thead>
                <tbody>
                  {data.experiments.map((e) => (
                    <tr key={e.id} className="clickable" onClick={() => navigate(`/experiments/${e.id}`)}>
                      <td>
                        <Link to={`/experiments/${e.id}`} onClick={(ev) => ev.stopPropagation()}>
                          <strong>{e.name}</strong>
                        </Link>{" "}
                        <span className="muted mono small">{shortId(e.id)}</span>
                      </td>
                      <td>
                        <RateBar rate={e.summary.pass_rate} low={e.summary.ci_low} high={e.summary.ci_high} label={e.name} width={120} />
                      </td>
                      <td className="mono small">
                        {e.suite_version?.slice(0, 12)}
                        {e.suite_version === data.version && <span className="badge neutral" style={{ marginLeft: 6 }}>this</span>}
                      </td>
                      <td className="num">{usd(e.summary.total_cost_usd)}</td>
                      <td className="muted small">{when(e.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <EmptyState title="No experiments on this dataset yet">
            Run an eval with <code>data="{ref}"</code> and its results appear here.
          </EmptyState>
        ))}

      {tab === "code" && (
        <div className="grid cols-2">
          <div className="card">
            <div className="card-head">
              <h2>Run an eval on this dataset</h2>
              <CopyButton text={snippet} />
            </div>
            <pre className="code-block">{snippet}</pre>
            <p className="muted small">
              Then <code>agenteval run evals</code>. <code>dataset:{data.name}</code> always loads the newest version; pin one
              with <code>dataset:{data.name}@{data.version.slice(0, 12)}</code>.
            </p>
          </div>
          <div className="card">
            <div className="card-head">
              <h2>From the command line</h2>
            </div>
            <pre className="code-block">{`# export this version
agenteval datasets export ${data.name}@${data.version} -o ${data.name}.jsonl

# import an updated file as a new version
agenteval datasets import ${data.name}.jsonl --name ${data.name}`}</pre>
            <div className="danger-zone">
              <div>
                <div className="strong">Delete this version</div>
                <div className="muted small">
                  {usedHere
                    ? `Used by ${usedHere} experiment(s), so it can't be deleted.`
                    : "Removes its tasks. Other versions are kept."}
                </div>
              </div>
              {confirming ? (
                <div className="row" style={{ gap: 6 }}>
                  <button onClick={() => setConfirming(false)}>Cancel</button>
                  <button className="danger" onClick={remove}>
                    Delete
                  </button>
                </div>
              ) : (
                <button className="danger-outline" disabled={usedHere > 0} onClick={() => setConfirming(true)}>
                  <Icon name="trash" size={14} /> Delete
                </button>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
