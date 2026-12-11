import { useEffect, useRef, useState, type DragEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { api, type DatasetPreview, type DatasetUpload, type Json } from "../api";
import { PageHeader } from "../components/common";
import { Icon } from "../components/Icon";
import { int, preview } from "../format";

type Format = "jsonl" | "json" | "csv";

interface Source {
  filename: string;
  content: string;
  size: number;
  pasted: boolean;
}

const MAX_BYTES = 60 * 1024 * 1024;
const FORMATS: { id: Format; label: string }[] = [
  { id: "jsonl", label: "JSONL" },
  { id: "json", label: "JSON" },
  { id: "csv", label: "CSV" },
];

const EXAMPLE = `{"id": "q1", "input": "What is the capital of France?", "expected": "Paris"}
{"id": "q2", "input": {"question": "Refund window?", "plan": "pro"}, "expected": "30 days", "topic": "billing"}`;

function bytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

function guessFormat(text: string): Format {
  const t = text.trimStart();
  if (t.startsWith("[")) return "json";
  if (t.startsWith("{")) {
    const first = t.split("\n", 1)[0].trim();
    try {
      JSON.parse(first);
      return "jsonl";
    } catch {
      return "json";
    }
  }
  return "csv";
}

function Cell({ value }: { value: Json | undefined }) {
  if (value === undefined || value === null) return <span className="muted">–</span>;
  return <span className="cell-json">{preview(value, 160)}</span>;
}

function ColumnSelect({
  label,
  hint,
  value,
  columns,
  onChange,
}: {
  label: string;
  hint: string;
  value: string;
  columns: string[];
  onChange: (v: string) => void;
}) {
  const id = `col-${label.toLowerCase().replace(/\W+/g, "-")}`;
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">Auto-detect</option>
        {columns.map((c) => (
          <option key={c} value={c}>
            {c}
          </option>
        ))}
      </select>
      <div className="hint">{hint}</div>
    </div>
  );
}

export function DatasetImport() {
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const fileInput = useRef<HTMLInputElement>(null);
  const [source, setSource] = useState<Source | null>(null);
  const [mode, setMode] = useState<"file" | "paste">("file");
  const [pasted, setPasted] = useState("");
  const [pasteFormat, setPasteFormat] = useState<Format | "">("");
  const [dragging, setDragging] = useState(false);
  const [name, setName] = useState(params.get("name") ?? "");
  const [version, setVersion] = useState("");
  const [description, setDescription] = useState("");
  const [inputKey, setInputKey] = useState("");
  const [expectedKey, setExpectedKey] = useState("");
  const [idKey, setIdKey] = useState("");
  const [result, setResult] = useState<DatasetPreview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const [saving, setSaving] = useState(false);

  const upload = (): DatasetUpload | null => {
    if (!source) return null;
    const fmt = source.pasted ? pasteFormat || guessFormat(source.content) : undefined;
    return {
      content: source.content,
      filename: source.filename,
      format: fmt,
      name: name.trim() || undefined,
      version: version.trim() || undefined,
      description: description.trim() || undefined,
      input_key: inputKey || undefined,
      expected_key: expectedKey || undefined,
      id_key: idKey || undefined,
    };
  };

  // Re-check the file (server-side, same rules as `agenteval run`) whenever an option changes.
  useEffect(() => {
    const body = upload();
    if (!body) {
      setResult(null);
      setProblem(null);
      return;
    }
    let live = true;
    setChecking(true);
    const timer = setTimeout(() => {
      api.previewDataset(body).then(
        (p) => {
          if (!live) return;
          setResult(p);
          setProblem(null);
          setChecking(false);
        },
        (e: Error) => {
          if (!live) return;
          setResult(null);
          setProblem(e.message);
          setChecking(false);
        },
      );
    }, 300);
    return () => {
      live = false;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, name, version, inputKey, expectedKey, idKey, pasteFormat]);

  const readFile = async (file: File) => {
    if (file.size > MAX_BYTES) {
      setProblem(`${file.name} is ${bytes(file.size)}; the limit for an upload is ${bytes(MAX_BYTES)}. Use \`agenteval datasets import\` for larger files.`);
      return;
    }
    const ext = file.name.split(".").pop()?.toLowerCase();
    if (!ext || !["jsonl", "json", "csv"].includes(ext)) {
      setProblem(`${file.name}: choose a .jsonl, .json or .csv file.`);
      return;
    }
    setInputKey("");
    setExpectedKey("");
    setIdKey("");
    setSource({ filename: file.name, content: await file.text(), size: file.size, pasted: false });
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) void readFile(file);
  };

  const usePasted = () => {
    if (!pasted.trim()) return;
    setSource({ filename: "pasted", content: pasted, size: new Blob([pasted]).size, pasted: true });
  };

  const save = async () => {
    const body = upload();
    if (!body) return;
    setSaving(true);
    try {
      const saved = await api.importDataset(body);
      navigate(`/datasets/${encodeURIComponent(saved.name)}?version=${encodeURIComponent(saved.version)}${saved.created ? "&imported=1" : ""}`);
    } catch (e) {
      setProblem((e as Error).message);
      setSaving(false);
    }
  };

  const reset = () => {
    setSource(null);
    setResult(null);
    setProblem(null);
    if (fileInput.current) fileInput.current.value = "";
  };

  return (
    <>
      <PageHeader
        crumbs={
          <>
            <Link to="/datasets">Datasets</Link> / Import
          </>
        }
        title="Import a dataset"
        description="Upload test cases once; every eval can then run on them. Importing changed data later adds a new version and keeps the old one."
      />

      <div className="import-layout">
        <div className="stack">
          <section className="card">
            <div className="card-head">
              <h2>1. Choose your data</h2>
              {!source && (
                <div className="segmented small-seg">
                  <button className={mode === "file" ? "on" : undefined} onClick={() => setMode("file")}>
                    Upload file
                  </button>
                  <button className={mode === "paste" ? "on" : undefined} onClick={() => setMode("paste")}>
                    Paste text
                  </button>
                </div>
              )}
            </div>
            {source ? (
              <div className="file-chip">
                <Icon name="file" size={20} />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div className="strong clip">{source.pasted ? "Pasted text" : source.filename}</div>
                  <div className="muted small">
                    {bytes(source.size)}
                    {result ? ` · ${result.format.toUpperCase()} · ${int(result.n_tasks)} tasks` : ""}
                  </div>
                </div>
                <button className="ghost" onClick={reset}>
                  Change
                </button>
              </div>
            ) : mode === "file" ? (
              <div
                className={dragging ? "dropzone over" : "dropzone"}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={onDrop}
                onClick={() => fileInput.current?.click()}
                onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && fileInput.current?.click()}
                role="button"
                tabIndex={0}
                aria-label="Choose a dataset file"
              >
                <div className="drop-icon">
                  <Icon name="upload" size={22} />
                </div>
                <div className="strong">Drop a file here, or click to browse</div>
                <div className="muted small">.jsonl, .json or .csv · up to {bytes(MAX_BYTES)}</div>
                <input
                  ref={fileInput}
                  type="file"
                  accept=".jsonl,.json,.csv,application/json,text/csv"
                  hidden
                  onChange={(e) => e.target.files?.[0] && void readFile(e.target.files[0])}
                />
              </div>
            ) : (
              <div className="stack" style={{ gap: 10 }}>
                <textarea
                  className="mono paste"
                  placeholder={EXAMPLE}
                  value={pasted}
                  onChange={(e) => setPasted(e.target.value)}
                  aria-label="Dataset text"
                  spellCheck={false}
                />
                <div className="row">
                  <div className="segmented small-seg" role="radiogroup" aria-label="Format">
                    {[{ id: "" as const, label: "Auto" }, ...FORMATS].map((f) => (
                      <button key={f.id || "auto"} className={pasteFormat === f.id ? "on" : undefined} onClick={() => setPasteFormat(f.id)}>
                        {f.label}
                      </button>
                    ))}
                  </div>
                  <span className="spacer" />
                  <button className="primary" disabled={!pasted.trim()} onClick={usePasted}>
                    Use this text
                  </button>
                </div>
              </div>
            )}
            {problem && (
              <div className="notice bad" role="alert" style={{ marginTop: 12, marginBottom: 0 }}>
                {problem}
              </div>
            )}
          </section>

          <section className={source && result ? "card" : "card disabled-card"}>
            <h2>2. Map the columns</h2>
            <p className="muted small" style={{ marginTop: -4 }}>
              By default agenteval reads <code>input</code> (or question, prompt, query), <code>expected</code> (or answer,
              target, reference) and <code>id</code>. Every other column is kept as metadata.
            </p>
            <div className="field-grid">
              <ColumnSelect label="Input" hint="What the agent receives" value={inputKey} columns={result?.columns ?? []} onChange={setInputKey} />
              <ColumnSelect label="Expected output" hint="The reference answer (optional)" value={expectedKey} columns={result?.columns ?? []} onChange={setExpectedKey} />
              <ColumnSelect label="Task id" hint="Stable id; derived from the input if missing" value={idKey} columns={result?.columns ?? []} onChange={setIdKey} />
            </div>
          </section>

          <section className={source && result ? "card" : "card disabled-card"}>
            <h2>3. Name it</h2>
            <div className="field-grid">
              <div className="field">
                <label htmlFor="ds-name">Name</label>
                <input id="ds-name" type="text" value={name} placeholder={result?.name ?? "my-dataset"} onChange={(e) => setName(e.target.value)} />
                <div className="hint">
                  Evals use it as <code>data="dataset:{name.trim() || result?.name || "name"}"</code>
                </div>
              </div>
              <div className="field">
                <label htmlFor="ds-version">Version label</label>
                <input id="ds-version" type="text" value={version} placeholder={result?.version ?? "auto"} onChange={(e) => setVersion(e.target.value)} />
                <div className="hint">Optional. Leave blank to version by content.</div>
              </div>
            </div>
            <div className="field" style={{ marginTop: 12 }}>
              <label htmlFor="ds-desc">Description</label>
              <textarea id="ds-desc" value={description} placeholder="What these cases cover, where they came from" onChange={(e) => setDescription(e.target.value)} />
            </div>
          </section>
        </div>

        <aside className="card import-summary">
          <h2>Summary</h2>
          {!source ? (
            <p className="muted">Choose a file to see what will be imported.</p>
          ) : checking && !result ? (
            <p className="muted">Checking the file…</p>
          ) : result ? (
            <>
              <dl className="kv">
                <dt>Dataset</dt>
                <dd className="strong">{result.name}</dd>
                <dt>Tasks</dt>
                <dd>{int(result.n_tasks)}</dd>
                <dt>Format</dt>
                <dd>{result.format.toUpperCase()}</dd>
                <dt>Version</dt>
                <dd className="mono small">{result.version}</dd>
                <dt>Columns</dt>
                <dd>{result.columns.length ? result.columns.join(", ") : "–"}</dd>
              </dl>
              {result.identical_version ? (
                <div className="notice good" style={{ marginTop: 14 }}>
                  This exact data is already stored as version <span className="mono">{result.identical_version.slice(0, 12)}</span>. Importing
                  again changes nothing.
                </div>
              ) : result.dataset_exists ? (
                <div className="notice" style={{ marginTop: 14 }}>
                  <strong>{result.name}</strong> already exists. This will add a new version; earlier versions and their
                  experiments are kept.
                </div>
              ) : null}
              <button className="primary wide" disabled={saving || checking} onClick={save} style={{ marginTop: 14 }}>
                {saving ? "Importing…" : result.identical_version ? "Open dataset" : `Import ${int(result.n_tasks)} tasks`}
              </button>
            </>
          ) : (
            <p className="muted">Fix the problem on the left to continue.</p>
          )}
        </aside>
      </div>

      {result && (
        <section className="section">
          <div className="section-head">
            <h2>Preview</h2>
            <span className="muted small">
              {result.tasks.length < result.n_tasks
                ? `first ${result.tasks.length} of ${int(result.n_tasks)} tasks`
                : `all ${result.n_tasks} tasks`}
              {checking ? " · updating…" : ""}
            </span>
          </div>
          <div className="card flush">
            <div className="table-wrap">
              <table className="fixed">
                <thead>
                  <tr>
                    <th style={{ width: "14%" }}>id</th>
                    <th style={{ width: "38%" }}>input</th>
                    <th style={{ width: "24%" }}>expected</th>
                    <th>metadata</th>
                  </tr>
                </thead>
                <tbody>
                  {result.tasks.map((t) => (
                    <tr key={t.id}>
                      <td className="mono small clip">{t.id}</td>
                      <td>
                        <Cell value={t.input} />
                      </td>
                      <td>
                        <Cell value={t.expected} />
                      </td>
                      <td className="small">
                        <Cell value={t.metadata} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}
    </>
  );
}
