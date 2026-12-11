import type { ReactNode } from "react";
import type { Json } from "../api";

export function Loading({ what = "Loading" }: { what?: string }) {
  return <div className="empty">{what}…</div>;
}

export function ErrorView({ error }: { error: Error }) {
  return (
    <div className="card error-box" role="alert">
      <strong>Something went wrong.</strong> {error.message}
    </div>
  );
}

type Status = "pass" | "fail" | "error" | "neutral";
const ICON: Record<Status, string> = { pass: "✓", fail: "✕", error: "!", neutral: "–" };

/** Status is never color alone: an icon and a word ship with it. */
export function StatusBadge({ status, children }: { status: Status; children?: ReactNode }) {
  const word = children ?? { pass: "pass", fail: "fail", error: "error", neutral: "n/a" }[status];
  return (
    <span className={`badge ${status}`}>
      <span aria-hidden="true">{ICON[status]}</span>
      {word}
    </span>
  );
}

export function KindBadge({ kind }: { kind: string }) {
  return (
    <span className="badge kind">
      <span className="dot" style={{ background: `var(--kind-${kind})` }} aria-hidden="true" />
      {kind.replace("_", " ")}
    </span>
  );
}

export function JsonView({ value, empty = "nothing recorded" }: { value: Json | undefined; empty?: string }) {
  if (value === null || value === undefined || value === "") {
    return <div className="muted small">{empty}</div>;
  }
  if (typeof value === "string") {
    return <pre className="json">{value}</pre>;
  }
  return <pre className="json">{JSON.stringify(value, null, 2)}</pre>;
}

export function Tile({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="tile">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {note && <div className="note">{note}</div>}
    </div>
  );
}

export function Warnings({ items }: { items: string[] }) {
  if (!items.length) return null;
  return (
    <>
      {items.map((w) => (
        <div className="notice" key={w}>
          {w}
        </div>
      ))}
    </>
  );
}

export function PageHeader({
  title,
  description,
  crumbs,
  actions,
  meta,
}: {
  title: ReactNode;
  description?: ReactNode;
  crumbs?: ReactNode;
  actions?: ReactNode;
  meta?: ReactNode;
}) {
  return (
    <header className="page-header">
      {crumbs && <div className="crumbs">{crumbs}</div>}
      <div className="page-header-row">
        <div className="page-title">
          <h1>{title}</h1>
          {meta}
        </div>
        {actions && <div className="page-actions">{actions}</div>}
      </div>
      {description && <p className="page-description">{description}</p>}
    </header>
  );
}

export function EmptyState({
  title,
  children,
  action,
}: {
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="empty-state">
      <div className="empty-title">{title}</div>
      {children && <div className="muted">{children}</div>}
      {action && <div style={{ marginTop: 14 }}>{action}</div>}
    </div>
  );
}

export function Tabs<T extends string>({
  tabs,
  value,
  onChange,
}: {
  tabs: { id: T; label: string; count?: number }[];
  value: T;
  onChange: (id: T) => void;
}) {
  return (
    <div className="tabs" role="tablist">
      {tabs.map((t) => (
        <button
          key={t.id}
          role="tab"
          aria-selected={t.id === value}
          className={t.id === value ? "tab on" : "tab"}
          onClick={() => onChange(t.id)}
        >
          {t.label}
          {t.count != null && <span className="tab-count">{t.count}</span>}
        </button>
      ))}
    </div>
  );
}
