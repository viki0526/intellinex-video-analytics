"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { Icon } from "./ui";

const monitoring = [
  { name: "Camera view", href: "/live", icon: "grid" },
  { name: "Review Detections", href: "/detections", icon: "bell" },
  { name: "Snapshot Gallery", href: "/snapshots", icon: "image" },
  { name: "Event analytics", href: null, icon: "chart" },
  { name: "Footfall analytics", href: null, icon: "chart" },
  { name: "Occupancy analytics", href: null, icon: "people" },
  { name: "Camera setup", href: "/cameras", icon: "camera" },
] as const;

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [menu, setMenu] = useState<{ path: string; open: boolean } | null>(
    null,
  );
  const expanded = menu?.path === pathname ? menu.open : pathname !== "/";
  const [light, setLight] = useState(false);
  const [mobile, setMobile] = useState(false);
  useEffect(() => {
    const saved = localStorage.getItem("intellinex-theme") === "light";
    setLight(saved);
    document.documentElement.dataset.theme = saved ? "light" : "dark";
  }, []);
  function toggleTheme() {
    const next = !light;
    setLight(next);
    document.documentElement.dataset.theme = next ? "light" : "dark";
    localStorage.setItem("intellinex-theme", next ? "light" : "dark");
  }
  useEffect(() => {
    if (!mobile) return;
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setMobile(false);
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [mobile]);
  const cameraMonitor = /^\/cameras\/\d+$/.test(pathname);
  const active = (href: string) =>
    href === "/live"
      ? pathname === href || cameraMonitor
      : pathname === href ||
        (href === "/detections" && pathname.startsWith("/detections/")) ||
        (href === "/cameras" &&
          pathname.startsWith("/cameras/") &&
          !cameraMonitor);
  return (
    <div className="app-shell">
      {mobile && (
        <button
          className="mobile-scrim"
          onClick={() => setMobile(false)}
          aria-label="Close navigation"
        />
      )}
      <aside className={`sidebar ${mobile ? "mobile-open" : ""}`}>
        <Link
          href="/"
          className="brand"
          onClick={() => setMobile(false)}
          aria-label="Intellinex dashboard"
        >
          <span className="brand-mark">
            <span /> <span /> <span />
          </span>
          <span>
            INTELLINEX<small>VIDEO INTELLIGENCE</small>
          </span>
        </Link>
        <nav aria-label="Primary navigation">
          <Link
            className={`nav-item ${active("/") ? "active" : ""}`}
            href="/"
            onClick={() => setMobile(false)}
          >
            <Icon name="grid" size={15} />
            Dashboard
          </Link>
          <button
            className="nav-group"
            onClick={() => setMenu({ path: pathname, open: !expanded })}
            aria-expanded={expanded}
          >
            <Icon name="camera" size={15} />
            <span>Live monitoring</span>
            <Icon name={expanded ? "down" : "arrow"} size={12} />
          </button>
          {expanded && (
            <div className="nav-children">
              {monitoring.map((item) =>
                item.href ? (
                  <Link
                    key={item.name}
                    className={`nav-item ${active(item.href) ? "active" : ""}`}
                    href={item.href}
                    onClick={() => setMobile(false)}
                  >
                    <Icon name={item.icon} size={15} />
                    {item.name}
                  </Link>
                ) : (
                  <span
                    key={item.name}
                    className="nav-item unavailable"
                    title="Not connected in this preview"
                  >
                    <Icon name={item.icon} size={15} />
                    {item.name}
                  </span>
                ),
              )}
            </div>
          )}
          {(["Virtual patrol", "Incidents", "Administration"] as const).map(
            (name) => (
              <div
                className="nav-group unavailable"
                key={name}
                title="Module preview"
              >
                <Icon
                  name={
                    name === "Incidents"
                      ? "warning"
                      : name === "Administration"
                        ? "settings"
                        : "shield"
                  }
                  size={15}
                />
                <span>{name}</span>
                <Icon name="arrow" size={12} />
              </div>
            ),
          )}
        </nav>
      </aside>
      <div className="shell-content">
        <header className="topbar">
          <button
            className="icon-button mobile-menu"
            onClick={() => setMobile(!mobile)}
            aria-label="Toggle navigation"
          >
            <Icon name="grid" size={18} />
          </button>
          <div className="topbar-actions">
            <button
              className="icon-button"
              onClick={toggleTheme}
              aria-label={
                light ? "Switch to dark mode" : "Switch to light mode"
              }
              title={light ? "Dark mode" : "Light mode"}
            >
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
              >
                <path d="M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10Z" />
              </svg>
            </button>
            <span className="topbar-static" title="Local workspace">
              <svg
                width="15"
                height="15"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
              >
                <circle cx="12" cy="12" r="8" />
                <circle cx="12" cy="9" r="2.5" />
                <path d="M7 18v-2a5 5 0 0 1 10 0v2" />
              </svg>
            </span>
            <span className="topbar-static" title="Local session">
              <Icon name="external" size={14} />
            </span>
          </div>
        </header>
        <div className="page-content">{children}</div>
        <footer className="shell-footer">
          © {new Date().getFullYear()} Intellinex · Live monitoring
        </footer>
      </div>
    </div>
  );
}
