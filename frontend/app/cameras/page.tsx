"use client";

import Link from "next/link";
import { useState } from "react";
import { mediaUrl, request, RULE_NAMES, RULES, Rule } from "../lib";
import { Icon, Problem, Status } from "../ui";
import { useMonitoring } from "../use-monitoring";

function sourceLabel(source?: string) {
  if (!source) return "—";
  if (/^rtsps?:/i.test(source)) {
    try {
      return new URL(source).host;
    } catch {
      return "RTSP";
    }
  }
  return source.split(/[\\/]/).pop() || "MP4";
}

const filters = [
  "All",
  "Connected",
  "No connection",
  "Detection on",
  "Detection off",
  "Worker issue",
];

export default function CameraSetup() {
  const { cameras, error, loading, refresh } = useMonitoring("cameras");
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("All");
  const [rule, setRule] = useState<Rule | "">("");
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState("");
  const running = cameras.filter(
    (camera) => camera.status === "running",
  ).length;
  const failed = cameras.filter((camera) =>
    ["error", "disconnected"].includes(camera.status),
  ).length;
  const shown = cameras.filter((camera) => {
    const matchesText =
      `${camera.name} ${camera.location || ""} ${camera.source || ""}`
        .toLowerCase()
        .includes(query.toLowerCase().trim());
    const active =
      camera.status === "running" &&
      camera.detection_types.length > 0 &&
      camera.zone_count > 0;
    const matchesState =
      filter === "All" ||
      (filter === "Connected" && camera.status === "running") ||
      (filter === "Detection on" && active) ||
      ((filter === "No connection" || filter === "Worker issue") &&
        ["error", "disconnected"].includes(camera.status)) ||
      (filter === "Detection off" && !active);
    return (
      matchesText &&
      matchesState &&
      (!rule || camera.detection_types.includes(rule))
    );
  });
  async function restart() {
    setBusy(true);
    setActionError("");
    try {
      for (const camera of cameras.filter((item) =>
        ["running", "starting", "error", "disconnected"].includes(item.status),
      ))
        await request(`/api/cameras/${camera.id}/restart`, "POST");
      await refresh();
    } catch (reason) {
      setActionError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <main className="workspace">
      <div className="page-heading">
        <div>
          <h1>Camera setup</h1>
          <p>
            Manage live monitoring cameras, detection settings, and analytics.
          </p>
        </div>
        <div className="header-actions">
          <Link href="/cameras/new" className="btn primary">
            <Icon name="camera" size={14} />
            Add camera
          </Link>
          <button
            className="btn secondary"
            disabled={loading}
            onClick={refresh}
          >
            <Icon name="refresh" size={14} />
            Refresh
          </button>
          <button
            className="btn warning"
            disabled={
              busy ||
              !cameras.some((camera) =>
                ["running", "starting", "error", "disconnected"].includes(
                  camera.status,
                ),
              )
            }
            onClick={restart}
          >
            <Icon name="refresh" size={14} />
            Restart detection service
          </button>
        </div>
      </div>
      <Problem message={error || actionError} />
      <div className="stats-row">
        <div className="panel stats-tile">
          <strong>{cameras.length}</strong>
          <span>Total</span>
        </div>
        <div className="panel stats-tile">
          <strong className="green">{running}</strong>
          <span>Running</span>
        </div>
        <div className="panel stats-tile">
          <strong className="orange">
            {cameras.length - running - failed}
          </strong>
          <span>Stopped / Starting</span>
        </div>
        <div className="panel stats-tile">
          <strong className="red">{failed}</strong>
          <span>Failed / Disconnected</span>
        </div>
      </div>
      <div className="panel toolbar">
        <label className="search-input">
          <Icon name="search" size={15} />
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search by name, IP or location..."
            aria-label="Search cameras"
          />
        </label>
        <div className="filter-chips">
          <span className="muted">Filter:</span>
          {filters.map((value) => (
            <button
              key={value}
              className={`filter-chip ${filter === value ? "active" : ""}`}
              aria-pressed={filter === value}
              onClick={() => setFilter(value)}
            >
              {value}
            </button>
          ))}
        </div>
        <select
          value={rule}
          onChange={(event) => setRule(event.target.value as Rule | "")}
          aria-label="Detection type"
        >
          <option value="">All event types</option>
          {RULES.filter(
            (value) =>
              value !== "hardhat" ||
              cameras.some((camera) =>
                camera.detection_types.includes("hardhat"),
              ),
          ).map((value) => (
            <option key={value} value={value}>
              {RULE_NAMES[value]}
            </option>
          ))}
        </select>
        <button
          className="text-button"
          onClick={() => {
            setQuery("");
            setFilter("All");
            setRule("");
          }}
        >
          × Clear
        </button>
      </div>
      <div className="panel table-wrap">
        <table className="camera-table">
          <thead>
            <tr>
              {[
                "ID",
                "Preview",
                "Name",
                "Location",
                "Host / URI",
                "Connection",
                "Detection",
                "Worker",
                "",
              ].map((heading, index) => (
                <th key={index}>{heading}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((camera) => (
              <tr key={camera.id}>
                <td>S{camera.id}</td>
                <td>
                  <Link
                    href={`/cameras/${camera.id}`}
                    aria-label={`View ${camera.name}`}
                  >
                    <img
                      className="table-preview"
                      src={mediaUrl(
                        camera.thumbnail_url ||
                          `/api/cameras/${camera.id}/thumbnail`,
                      )}
                      alt={camera.name}
                    />
                  </Link>
                </td>
                <td>
                  <Link href={`/cameras/${camera.id}`}>{camera.name}</Link>
                </td>
                <td className="muted truncate" title={camera.location}>
                  {camera.location || "—"}
                </td>
                <td className="muted source-cell">
                  {sourceLabel(camera.source)}
                </td>
                <td>
                  <span
                    className={camera.status === "running" ? "green" : "muted"}
                  >
                    {camera.status === "running"
                      ? "Streaming"
                      : camera.status === "error" ||
                          camera.status === "disconnected"
                        ? "No connection"
                        : "Standby"}
                  </span>
                </td>
                <td>
                  <Status
                    status={
                      camera.status === "running" &&
                      (!camera.detection_types.length || !camera.zone_count)
                        ? "stream only"
                        : camera.status
                    }
                  />
                </td>
                <td className="muted">
                  {camera.status === "running" ? `worker-${camera.id}` : "—"}
                </td>
                <td>
                  <Link
                    className="btn primary"
                    href={`/cameras/${camera.id}/settings`}
                  >
                    <Icon name="settings" size={14} />
                    Configure
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {!shown.length && (
          <div className="empty">
            {loading
              ? "Loading cameras…"
              : "No cameras match the current filters."}
          </div>
        )}
      </div>
    </main>
  );
}
