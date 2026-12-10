import { NavLink, Route, Routes, Link } from "react-router-dom";
import { TooltipLayer } from "./components/Tooltip";
import { useLocalStorage } from "./hooks";
import { Calibration } from "./pages/Calibration";
import { Compare } from "./pages/Compare";
import { Experiment } from "./pages/Experiment";
import { Experiments } from "./pages/Experiments";
import { Label } from "./pages/Label";
import { Run } from "./pages/Run";
import { Runs } from "./pages/Runs";
import { useEffect } from "react";

function ThemeToggle() {
  const [theme, setTheme] = useLocalStorage("agenteval.theme", "system");
  useEffect(() => {
    if (theme === "system") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);
  return (
    <select value={theme} onChange={(e) => setTheme(e.target.value)} aria-label="color theme">
      <option value="system">System theme</option>
      <option value="light">Light</option>
      <option value="dark">Dark</option>
    </select>
  );
}

function NotFound() {
  return (
    <div className="card empty">
      Page not found. <Link to="/">Back to experiments</Link>
    </div>
  );
}

export function App() {
  return (
    <TooltipLayer>
      <div className="shell">
        <header className="topbar">
          <Link to="/" className="brand">
            <svg width="18" height="18" viewBox="0 0 16 16" aria-hidden="true">
              <rect width="16" height="16" rx="4" fill="var(--accent)" />
              <path d="M4 8.5l2.5 2.5L12 5" stroke="white" strokeWidth="2" fill="none" />
            </svg>
            agenteval
          </Link>
          <nav className="nav">
            <NavLink to="/" end>
              Experiments
            </NavLink>
            <NavLink to="/compare">Compare</NavLink>
            <NavLink to="/runs">Runs</NavLink>
          </nav>
          <span className="spacer" />
          <ThemeToggle />
        </header>
        <main>
          <Routes>
            <Route path="/" element={<Experiments />} />
            <Route path="/experiments/:id" element={<Experiment />} />
            <Route path="/experiments/:id/label/:rubric" element={<Label />} />
            <Route path="/experiments/:id/calibration/:rubric" element={<Calibration />} />
            <Route path="/compare" element={<Compare />} />
            <Route path="/runs" element={<Runs />} />
            <Route path="/runs/:id" element={<Run />} />
            <Route path="*" element={<NotFound />} />
          </Routes>
        </main>
      </div>
    </TooltipLayer>
  );
}
