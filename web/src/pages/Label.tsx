import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { api, type Labeling } from "../api";
import { ErrorView, JsonView, Loading } from "../components/common";
import { useLocalStorage } from "../hooks";

export function Label() {
  const { id = "", rubric = "" } = useParams();
  const [stored, setLabeler] = useLocalStorage("agenteval.labeler", "");
  // ?as=NAME lets you hand each labeler a ready-made link.
  const [params, setParams] = useSearchParams();
  const labeler = params.get("as")?.trim() || stored;
  const [draft, setDraft] = useState(labeler);
  if (!labeler) {
    return (
      <div className="card stack" style={{ maxWidth: 480 }}>
        <h2>Who is labeling?</h2>
        <p className="muted" style={{ margin: 0 }}>
          Your labels are saved under this name, so several people can label the same runs and see how well they agree.
        </p>
        <form
          className="row"
          onSubmit={(e) => {
            e.preventDefault();
            if (draft.trim()) setLabeler(draft.trim());
          }}
        >
          <input type="text" value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="your name" aria-label="your name" autoFocus />
          <button className="primary" type="submit" disabled={!draft.trim()}>
            Start labeling
          </button>
        </form>
      </div>
    );
  }
  return (
    <Labeler
      id={id}
      rubric={rubric}
      labeler={labeler}
      onChangeName={() => {
        setLabeler("");
        setParams({});
      }}
    />
  );
}

function Labeler({ id, rubric, labeler, onChangeName }: { id: string; rubric: string; labeler: string; onChangeName: () => void }) {
  const [data, setData] = useState<Labeling>();
  const [error, setError] = useState<Error>();
  const [index, setIndex] = useState(0);
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string>();

  useEffect(() => {
    api.labeling(id, rubric, labeler).then(
      (d) => {
        setData(d);
        const first = d.items.findIndex((i) => i.label == null);
        setIndex(first === -1 ? 0 : first);
      },
      setError,
    );
  }, [id, rubric, labeler]);

  const item = data?.items[index];
  useEffect(() => setNote(item?.note ?? ""), [item]);
  const done = data?.items.filter((i) => i.label != null).length ?? 0;
  const choices = useMemo(() => {
    if (!data) return [];
    if (!data.scale) return ["pass", "fail"];
    const [lo, hi] = data.scale;
    return Array.from({ length: hi - lo + 1 }, (_, k) => String(lo + k));
  }, [data]);

  const save = useCallback(
    async (label: string) => {
      if (!data || !item || saving) return;
      setSaving(true);
      setSaveError(undefined);
      try {
        const res = await api.saveLabel({ run_id: item.run_id, rubric, labeler, label, note: note.trim() || null });
        const items = data.items.map((it, k) => (k === index ? { ...it, label: res.label, note: note.trim() || null } : it));
        setData({ ...data, items });
        const next = items.findIndex((it, k) => k > index && it.label == null);
        const wrap = items.findIndex((it) => it.label == null);
        setIndex(next !== -1 ? next : wrap !== -1 ? wrap : Math.min(index + 1, items.length - 1));
      } catch (e) {
        setSaveError((e as Error).message);
      } finally {
        setSaving(false);
      }
    },
    [data, item, index, labeler, note, rubric, saving],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLInputElement) return;
      if (!data) return;
      const key = e.key.toLowerCase();
      if (!data.scale && (key === "p" || key === "f")) save(key === "p" ? "pass" : "fail");
      else if (data.scale && choices.includes(key)) save(key);
      else if (key === "arrowright" || key === "j") setIndex((i) => Math.min(i + 1, data.items.length - 1));
      else if (key === "arrowleft" || key === "k") setIndex((i) => Math.max(i - 1, 0));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [data, choices, save]);

  if (error) return <ErrorView error={error} />;
  if (!data) return <Loading />;
  const total = data.items.length;

  return (
    <>
      <div className="crumbs">
        <Link to={`/experiments/${data.experiment_id}`}>{data.name}</Link> / label {rubric}
      </div>
      <div className="page-head">
        <h1>Label “{rubric}”</h1>
        <span className="sub">
          as <strong>{labeler}</strong>{" "}
          <button style={{ padding: "1px 8px", fontSize: 12 }} onClick={onChangeName}>
            change
          </button>
        </span>
        <span className="spacer" />
        <span className="muted">
          {done}/{total} labeled
        </span>
        <Link to={`/experiments/${data.experiment_id}/calibration/${encodeURIComponent(rubric)}`}>
          <button disabled={done === 0}>See calibration</button>
        </Link>
      </div>
      <div style={{ height: 4, background: "var(--surface-2)", borderRadius: 4, marginBottom: 14 }} aria-hidden="true">
        <div style={{ width: `${(done / Math.max(total, 1)) * 100}%`, height: 4, background: "var(--accent)", borderRadius: 4 }} />
      </div>
      {data.rubric_text && (
        <div className="card" style={{ marginBottom: 14 }}>
          <h3>Rubric</h3>
          <div>{data.rubric_text}</div>
          <div className="muted small" style={{ marginTop: 6 }}>
            The judge's verdict is hidden so it can't sway you.
          </div>
        </div>
      )}
      {!item ? (
        <div className="card empty">Nothing to label.</div>
      ) : (
        <div className="split">
          <div className="card stack">
            <div className="row">
              <h2 style={{ margin: 0 }}>
                Task {item.task_id}
                {item.repeat > 0 ? ` #${item.repeat}` : ""}
              </h2>
              <span className="muted small">
                {index + 1} of {total}
              </span>
              <span className="spacer" />
              <Link to={`/runs/${item.run_id}`} className="small" target="_blank" rel="noreferrer">
                open trace ↗
              </Link>
            </div>
            <div>
              <h3>Input</h3>
              <JsonView value={item.input} />
            </div>
            {item.expected != null && (
              <div>
                <h3>Reference</h3>
                <JsonView value={item.expected} />
              </div>
            )}
            <div>
              <h3>Agent output</h3>
              {item.error ? <div className="notice bad">✕ agent error: {item.error}</div> : <JsonView value={item.output} />}
            </div>
          </div>
          <div className="card stack sticky">
            <h2 style={{ margin: 0 }}>Your verdict</h2>
            <div className="row">
              {choices.map((c) => (
                <button
                  key={c}
                  className={`${c === "pass" ? "pass" : c === "fail" ? "fail" : ""} ${item.label === c ? "chosen" : ""}`}
                  disabled={saving}
                  onClick={() => save(c)}
                  style={{ minWidth: data.scale ? 44 : 96 }}
                >
                  {c === "pass" ? "✓ Pass" : c === "fail" ? "✕ Fail" : c}{" "}
                  <span className="kbd">{c === "pass" ? "P" : c === "fail" ? "F" : c}</span>
                </button>
              ))}
            </div>
            {data.scale && (
              <div className="muted small">
                {data.scale[0]} = does not meet the rubric · {data.scale[1]} = fully meets it
              </div>
            )}
            <label className="stack" style={{ gap: 4 }}>
              <span className="muted small">Note (optional): why? Shown next to disagreements.</span>
              <textarea value={note} onChange={(e) => setNote(e.target.value)} placeholder="e.g. made up a refund policy" />
            </label>
            {saveError && <div className="error-box">Not saved: {saveError}</div>}
            {item.label && <div className="muted small">Current label: {item.label}. Choose again to change it.</div>}
            <div className="row">
              <button onClick={() => setIndex((i) => Math.max(i - 1, 0))} disabled={index === 0}>
                ← Previous
              </button>
              <button onClick={() => setIndex((i) => Math.min(i + 1, total - 1))} disabled={index >= total - 1}>
                Skip →
              </button>
            </div>
            <div className="muted small">
              Keys: {data.scale ? `${data.scale[0]}–${data.scale[1]}` : "P / F"} to label, ← → to move.
            </div>
            {done === total && <div className="notice good">✓ All runs labeled. Open the calibration to see the agreement.</div>}
          </div>
        </div>
      )}
    </>
  );
}
