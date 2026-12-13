import { useState } from "react";
import {
  Activity,
  BarChart3,
  Box,
  ChevronDown,
  Command,
  Factory,
  Gauge,
  ImagePlus,
  Layers3,
  Menu,
  Settings2,
  ShieldCheck,
  X,
} from "lucide-react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { useHealth, useReady } from "../hooks/useApi";
import { SyntheticBadge } from "../components/ui";

const navItems = [
  { label: "Dashboard", path: "/", icon: Gauge },
  { label: "Inspection", path: "/inspect", icon: ImagePlus },
  { label: "Batch inspection", path: "/batch", icon: Layers3 },
  { label: "Results", path: "/results", icon: Activity },
  { label: "Models", path: "/models", icon: Box },
  { label: "Analytics", path: "/analytics", icon: BarChart3 },
  { label: "Settings", path: "/settings", icon: Settings2 },
];

const routeNames: Record<string, string> = {
  "/": "Overview",
  "/inspect": "Single inspection",
  "/batch": "Batch inspection",
  "/results": "Inspection history",
  "/models": "Model registry",
  "/analytics": "Analytics",
  "/settings": "Workspace settings",
};

export function AppLayout() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const health = useHealth();
  const ready = useReady();
  const pageLabel = location.pathname.startsWith("/results/")
    ? "Inspection detail"
    : location.pathname.startsWith("/models/")
      ? "Model detail"
    : routeNames[location.pathname] ?? "IndustrialGuard AI";

  return (
    <div className="min-h-screen bg-ink text-slate-100">
      {mobileOpen && (
        <button
          aria-label="Close navigation"
          className="fixed inset-0 z-40 bg-black/60 md:hidden"
          onClick={() => setMobileOpen(false)}
        />
      )}
      <aside
        className={
          "sidebar-shell fixed inset-y-0 left-0 z-50 flex w-[258px] flex-col transition-transform duration-200 md:translate-x-0 " +
          (mobileOpen ? "translate-x-0" : "-translate-x-full")
        }
      >
        <div className="flex h-[76px] items-center justify-between border-b border-line/80 px-5">
          <NavLink to="/" className="flex items-center gap-3" onClick={() => setMobileOpen(false)}>
            <div className="brand-mark"><Factory size={19} /></div>
            <div>
              <div className="text-[13px] font-bold tracking-wide text-white">IndustrialGuard</div>
              <div className="mt-0.5 text-[9px] font-semibold uppercase tracking-[0.23em] text-slate-500">AI inspection</div>
            </div>
          </NavLink>
          <button className="icon-button md:hidden" aria-label="Close menu" onClick={() => setMobileOpen(false)}>
            <X size={17} />
          </button>
        </div>

        <div className="px-4 pt-6">
          <p className="nav-section-label">WORKSPACE</p>
          <nav className="mt-2 space-y-1" aria-label="Main navigation">
            {navItems.slice(0, 4).map(({ label, path, icon: Icon }) => (
              <NavLink
                key={path}
                end={path === "/"}
                to={path}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) => "nav-link " + (isActive ? "nav-link-active" : "")}
              >
                <Icon size={17} strokeWidth={1.8} />
                <span>{label}</span>
                {path === "/results" && <ChevronDown size={13} className="ml-auto rotate-[-90deg] opacity-40" />}
              </NavLink>
            ))}
          </nav>
          <p className="nav-section-label mt-7">SYSTEM</p>
          <nav className="mt-2 space-y-1" aria-label="System navigation">
            {navItems.slice(4).map(({ label, path, icon: Icon }) => (
              <NavLink
                key={path}
                to={path}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) => "nav-link " + (isActive ? "nav-link-active" : "")}
              >
                <Icon size={17} strokeWidth={1.8} />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>
        </div>

        <div className="mt-auto p-4">
          <div className="rounded-xl border border-line bg-[#0a1728] p-3.5">
            <div className="flex items-center gap-2">
              <span className={"status-dot " + (ready.isSuccess ? "bg-mint" : ready.isError ? "bg-alert" : "bg-amber-300")} />
              <span className="text-xs font-semibold text-slate-200">API connection</span>
              <span className="ml-auto text-[10px] text-slate-500">
                {ready.isSuccess ? "Ready" : ready.isError ? "Offline" : "Checking"}
              </span>
            </div>
            <div className="mt-2 truncate font-mono text-[10px] text-slate-500">
              {health.data?.inference_provider ?? "provider unknown"} · v{health.data?.version ?? "—"}
            </div>
            {health.data?.inference_provider === "mock" && <div className="mt-3"><SyntheticBadge compact /></div>}
          </div>
          <div className="mt-4 flex items-center gap-2 px-1 text-[10px] text-slate-600">
            <ShieldCheck size={13} /> IndustrialGuard AI · {new Date().getFullYear()}
          </div>
        </div>
      </aside>

      <div className="min-h-screen md:pl-[258px]">
        <header className="topbar sticky top-0 z-30 flex h-[76px] items-center justify-between px-4 sm:px-7 lg:px-10">
          <div className="flex items-center gap-3">
            <button className="icon-button md:hidden" aria-label="Open navigation" onClick={() => setMobileOpen(true)}>
              <Menu size={19} />
            </button>
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <Command size={14} />
              <span className="hidden sm:inline">Workspace</span>
              <span className="text-slate-700">/</span>
              <span className="font-medium text-slate-200">{pageLabel}</span>
            </div>
          </div>
          <div className="flex items-center gap-3 sm:gap-5">
            <div className="hidden items-center gap-2 rounded-full border border-line bg-slate-950/50 px-3 py-1.5 sm:flex">
              <span className={"status-dot " + (health.isSuccess ? "bg-mint" : health.isError ? "bg-alert" : "bg-amber-300")} />
              <span className="text-[10px] font-medium text-slate-400">{health.isSuccess ? "API online" : health.isError ? "API offline" : "Connecting"}</span>
            </div>
            <div className="grid size-8 place-items-center rounded-full border border-electric/25 bg-electric/10 text-[10px] font-bold text-blue-200">IG</div>
          </div>
        </header>
        <main className="page-wrap px-4 pb-12 pt-7 sm:px-7 lg:px-10 lg:pt-9">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
