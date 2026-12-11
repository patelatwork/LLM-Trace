import { useEffect, useState } from "react";
import { Link, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { api } from "./api";
import { EmptyState } from "./components/common";
import { Icon, type IconName } from "./components/Icon";
import { TooltipLayer } from "./components/Tooltip";
import { useAsync, useLocalStorage } from "./hooks";
import { Calibration } from "./pages/Calibration";
import { Compare } from "./pages/Compare";
import { Dataset } from "./pages/Dataset";
import { DatasetImport } from "./pages/DatasetImport";
import { Datasets } from "./pages/Datasets";
import { Experiment } from "./pages/Experiment";
import { Experiments } from "./pages/Experiments";
import { Label } from "./pages/Label";
import { Overview } from "./pages/Overview";
import { Run } from "./pages/Run";
import { Runs } from "./pages/Runs";

const NAV: { section: string; items: { to: string; label: string; icon: IconName; end?: boolean }[] }[] = [
  { section: "", items: [{ to: "/", label: "Overview", icon: "home", end: true }] },
  {
    section: "Evaluation",
    items: [
      { to: "/datasets", label: "Datasets", icon: "database" },
      { to: "/experiments", label: "Experiments", icon: "flask" },
      { to: "/compare", label: "Compare", icon: "compare" },
    ],
  },
  { section: "Observability", items: [{ to: "/runs", label: "Traces", icon: "activity" }] },
];

const THEMES: { id: string; icon: IconName; label: string }[] = [
  { id: "light", icon: "sun", label: "Light theme" },
  { id: "system", icon: "monitor", label: "System theme" },
  { id: "dark", icon: "moon", label: "Dark theme" },
];

function ThemeSwitch() {
  const [theme, setTheme] = useLocalStorage("agenteval.theme", "system");
  useEffect(() => {
    if (theme === "system") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);
  return (
    <div className="theme-switch" role="radiogroup" aria-label="Color theme">
      {THEMES.map((t) => (
        <button
          key={t.id}
          role="radio"
          aria-checked={theme === t.id}
          aria-label={t.label}
          title={t.label}
          className={theme === t.id ? "on" : undefined}
          onClick={() => setTheme(t.id)}
        >
          <Icon name={t.icon} size={14} />
        </button>
      ))}
    </div>
  );
}

function Logo() {
  return (
    <svg width="22" height="22" viewBox="0 0 16 16" aria-hidden="true">
      <rect width="16" height="16" rx="4" fill="var(--accent)" />
      <path d="M4 8.5l2.5 2.5L12 5" stroke="white" strokeWidth="2" fill="none" strokeLinecap="round" />
    </svg>
  );
}

function Sidebar({ open, onClose }: { open: boolean; onClose: () => void }) {
  const health = useAsync(() => api.health(), []);
  return (
    <aside className={open ? "sidebar open" : "sidebar"} aria-label="Main navigation">
      <div className="sidebar-head">
        <Link to="/" className="brand" onClick={onClose}>
          <Logo />
          <span>agenteval</span>
        </Link>
        <button className="ghost icon-btn mobile-only" onClick={onClose} aria-label="Close menu">
          <Icon name="x" />
        </button>
      </div>
      <nav className="side-nav">
        {NAV.map((group) => (
          <div key={group.section || "top"} className="side-group">
            {group.section && <div className="side-label">{group.section}</div>}
            {group.items.map((item) => (
              <NavLink key={item.to} to={item.to} end={item.end} onClick={onClose}>
                <Icon name={item.icon} />
                {item.label}
              </NavLink>
            ))}
          </div>
        ))}
      </nav>
      <div className="sidebar-foot">
        <a href="/api/docs" target="_blank" rel="noreferrer" className="side-link">
          <Icon name="book" />
          API reference
        </a>
        <div className="row" style={{ justifyContent: "space-between", flexWrap: "nowrap" }}>
          <ThemeSwitch />
          <span className="muted small mono">{health.data ? `v${health.data.version}` : ""}</span>
        </div>
      </div>
    </aside>
  );
}

function NotFound() {
  return (
    <EmptyState title="Page not found" action={<Link to="/">Back to the overview</Link>}>
      There's nothing at this address.
    </EmptyState>
  );
}

export function App() {
  const [menu, setMenu] = useState(false);
  const location = useLocation();
  useEffect(() => setMenu(false), [location.pathname]);
  return (
    <TooltipLayer>
      <div className="app">
        <Sidebar open={menu} onClose={() => setMenu(false)} />
        {menu && <div className="scrim" onClick={() => setMenu(false)} aria-hidden="true" />}
        <div className="content">
          <div className="mobile-bar mobile-only">
            <button className="ghost icon-btn" onClick={() => setMenu(true)} aria-label="Open menu">
              <Icon name="menu" />
            </button>
            <Link to="/" className="brand">
              <Logo />
              <span>agenteval</span>
            </Link>
          </div>
          <main>
            <Routes>
              <Route path="/" element={<Overview />} />
              <Route path="/experiments" element={<Experiments />} />
              <Route path="/experiments/:id" element={<Experiment />} />
              <Route path="/experiments/:id/label/:rubric" element={<Label />} />
              <Route path="/experiments/:id/calibration/:rubric" element={<Calibration />} />
              <Route path="/datasets" element={<Datasets />} />
              <Route path="/datasets/new" element={<DatasetImport />} />
              <Route path="/datasets/:name" element={<Dataset />} />
              <Route path="/compare" element={<Compare />} />
              <Route path="/runs" element={<Runs />} />
              <Route path="/runs/:id" element={<Run />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </main>
        </div>
      </div>
    </TooltipLayer>
  );
}
