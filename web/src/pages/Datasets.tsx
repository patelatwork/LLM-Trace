import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api";
import { EmptyState, ErrorView, Loading, PageHeader } from "../components/common";
import { Icon } from "../components/Icon";
import { int, when } from "../format";
import { useAsync } from "../hooks";

export function Datasets() {
  const navigate = useNavigate();
  const [filter, setFilter] = useState("");
  const { data, error } = useAsync(() => api.datasets(), []);
  if (error) return <ErrorView error={error} />;
  if (!data) return <Loading />;
  const rows = data.filter((d) => d.name.toLowerCase().includes(filter.toLowerCase()));
  const importButton = (
    <Link to="/datasets/new" className="button primary">
      <Icon name="upload" size={14} /> Import dataset
    </Link>
  );

  return (
    <>
      <PageHeader
        title="Datasets"
        description={
          <>
            Versioned sets of test cases. Import a file here, then run any eval on it with{" "}
            <code>data="dataset:&lt;name&gt;"</code>.
          </>
        }
        actions={importButton}
      />
      {!data.length ? (
        <EmptyState title="No datasets yet" action={importButton}>
          Import a <code>.jsonl</code>, <code>.json</code> or <code>.csv</code> file of test cases. Datasets that evals
          load from files also show up here after their first run.
        </EmptyState>
      ) : (
        <div className="card flush">
          <div className="toolbar">
            <div className="search">
              <Icon name="search" size={14} />
              <input
                type="search"
                placeholder="Search datasets"
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
                aria-label="Search datasets"
              />
            </div>
            <span className="muted small">{data.length} datasets</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>name</th>
                  <th>latest version</th>
                  <th className="num">tasks</th>
                  <th className="num">versions</th>
                  <th className="num">experiments</th>
                  <th>last used</th>
                  <th>updated</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((d) => {
                  const href = `/datasets/${encodeURIComponent(d.name)}`;
                  return (
                    <tr key={d.name} className="clickable" onClick={() => navigate(href)}>
                      <td>
                        <Link to={href} onClick={(e) => e.stopPropagation()} className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
                          <Icon name="database" size={14} />
                          <strong>{d.name}</strong>
                        </Link>
                        {d.description && <div className="muted small clip">{d.description}</div>}
                      </td>
                      <td className="mono small">{d.version.slice(0, 16)}</td>
                      <td className="num">{int(d.n_tasks)}</td>
                      <td className="num">{d.n_versions}</td>
                      <td className="num">{d.n_experiments}</td>
                      <td className="muted small">{d.last_used_at ? when(d.last_used_at) : "never"}</td>
                      <td className="muted small">{when(d.created_at)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            {!rows.length && <div className="empty">No dataset matches “{filter}”.</div>}
          </div>
        </div>
      )}
    </>
  );
}
