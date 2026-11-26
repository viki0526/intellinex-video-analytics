"use client";

import Link from "next/link";
import { Icon, Problem } from "./ui";
import { useMonitoring } from "./use-monitoring";

export default function Dashboard() {
  const { cameras, summary, updated, error, loading, refresh } =
    useMonitoring("overview");
  const running = cameras.filter(
    (camera) => camera.status === "running",
  ).length;
  const gb = (bytes: number) => (bytes / 1e9).toFixed(1);
  const metrics = [
    {
      name: "CPU",
      value: summary?.cpu_percent,
      detail: summary?.cpu_count ? `${summary.cpu_count} logical cores` : "",
    },
    {
      name: "Memory",
      value: summary?.memory_percent,
      detail: summary && `${gb(summary.memory_total)} GB`,
    },
    { name: "GPU", value: undefined, detail: "" },
    { name: "Temperature", value: undefined, detail: "" },
    {
      name: "System Disk",
      value: summary?.disk_percent,
      detail:
        summary && `${gb(summary.disk_used)}/${gb(summary.disk_total)} GB`,
    },
  ];
  const services = [
    {
      name: "Detection",
      icon: "camera" as const,
      state: updated && !error ? "Online" : "Unavailable",
      detail: `${running} camera workers running`,
    },
    {
      name: "Patrol",
      icon: "shield" as const,
      state: "Not configured",
      detail: "Virtual patrol worker",
    },
    {
      name: "Notification",
      icon: "send" as const,
      state: "Not configured",
      detail: "External notifications",
    },
    {
      name: "VLM",
      icon: "chip" as const,
      state: "Not configured",
      detail: "AI analysis service",
    },
    {
      name: "Camera Watchdog",
      icon: "network" as const,
      state: "Not configured",
      detail: "Camera health service",
    },
  ];
  return (
    <main className="workspace">
      <div className="page-heading">
        <div>
          <h1>Dashboard</h1>
          <p>System health, live detections, and incident summary</p>
        </div>
        <div className="header-actions">
          <span className="updated">
            <Icon name="clock" size={13} />{" "}
            {updated ? `Updated ${updated.toLocaleTimeString()}` : "Connecting"}
          </span>
          <button
            className="btn secondary"
            disabled={loading}
            onClick={refresh}
          >
            <Icon name="refresh" size={14} />
            Refresh
          </button>
        </div>
      </div>
      <Problem message={error} />
      <div className="dashboard-cards">
        <section className="panel summary-card">
          <div className="summary-heading">
            <span>
              <Icon name="camera" /> Live Monitoring
            </span>
            <span className={`status-pill ${running ? "running" : "idle"}`}>
              {running ? "Detection online" : "Detection standby"}
            </span>
          </div>
          <div className="summary-metrics">
            <div>
              <strong>{updated ? `${running}/${cameras.length}` : "—"}</strong>
              <span>Cameras running</span>
            </div>
            <div>
              <strong>{summary?.detections_24h ?? "—"}</strong>
              <span>Detections (24h)</span>
            </div>
          </div>
          <div className="summary-links">
            <Link href="/live">Camera view →</Link>
            <Link href="/detections">Detections →</Link>
            <Link href="/cameras">Camera setup →</Link>
          </div>
        </section>
        <section className="panel summary-card">
          <div className="summary-heading">
            <span>
              <Icon name="shield" /> Virtual Patrol
            </span>
            <span className="status-pill idle">Not configured</span>
          </div>
          <div className="summary-metrics">
            <div>
              <strong>—</strong>
              <span>Runs today</span>
            </div>
            <div>
              <strong>—</strong>
              <span>Cameras healthy</span>
            </div>
          </div>
          <div className="summary-links muted">
            <span>Patrol review →</span>
            <span>Reports →</span>
          </div>
        </section>
        <section className="panel summary-card">
          <div className="summary-heading">
            <span>
              <Icon name="warning" /> Incident Management
            </span>
            <span className="status-pill idle">Not configured</span>
          </div>
          <div className="summary-metrics">
            <div>
              <strong>—</strong>
              <span>Open incidents</span>
            </div>
            <div>
              <strong>—</strong>
              <span>Critical</span>
            </div>
          </div>
          <div className="summary-links">
            <Link href="/detections">Review detections →</Link>
            <span className="muted">All incidents →</span>
          </div>
        </section>
      </div>
      <section className="panel system-health">
        <div className="panel-heading">
          <h2>Intellinex System Health</h2>
          <span className="muted">
            {summary
              ? `Service uptime · ${Math.floor(summary.uptime_seconds / 3600)}h ${Math.floor(summary.uptime_seconds / 60) % 60}m`
              : "Local monitoring"}
          </span>
        </div>
        <div className="health-grid">
          {services.map((service) => (
            <div className="health-item" key={service.name}>
              <div>
                <strong>
                  <Icon name={service.icon} size={15} />
                  {service.name}
                </strong>
                <span
                  className={`status-pill ${service.state === "Online" ? "running" : "idle"}`}
                >
                  {service.state}
                </span>
              </div>
              <p>{service.detail}</p>
            </div>
          ))}
        </div>
        <div className="metric-bars">
          {metrics.map(({ name, value, detail }) => (
            <div key={name}>
              <div className="metric-label">
                <span>
                  <Icon name="chip" size={13} />
                  {name}
                </span>
                <span className="muted">{detail || "—"}</span>
              </div>
              <div className="metric-track">
                {value !== undefined && <span style={{ width: `${value}%` }} />}
              </div>
              <small>
                {value === undefined
                  ? "Telemetry unavailable"
                  : `${Math.round(value)}% of 100%`}
              </small>
            </div>
          ))}
        </div>
      </section>
    </main>
  );
}
