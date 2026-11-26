"use client";

import { useState } from "react";
import { RULES, RULE_NAMES } from "../lib";
import { Icon, IncidentFeed, Problem } from "../ui";
import { useMonitoring } from "../use-monitoring";

export default function Detections() {
  const { cameras, incidents, error, loading, refresh } = useMonitoring();
  const [cameraId, setCameraId] = useState("");
  const [kind, setKind] = useState("");
  const shown = incidents.filter(
    (incident) =>
      (!cameraId || String(incident.camera_id) === cameraId) &&
      (!kind || incident.kind === kind),
  );
  return (
    <main className="workspace">
      <div className="page-heading">
        <div>
          <h1>Review Detections</h1>
          <p>Open an event to inspect the snapshots and label the detection.</p>
        </div>
        <button className="btn secondary" disabled={loading} onClick={refresh}>
          <Icon name="refresh" size={14} />
          Refresh
        </button>
      </div>
      <Problem message={error} />
      <div className="panel toolbar">
        <select
          aria-label="Camera"
          value={cameraId}
          onChange={(event) => setCameraId(event.target.value)}
        >
          <option value="">All cameras</option>
          {cameras.map((camera) => (
            <option key={camera.id} value={camera.id}>
              S{camera.id} · {camera.name}
            </option>
          ))}
        </select>
        <select
          aria-label="Event type"
          value={kind}
          onChange={(event) => setKind(event.target.value)}
        >
          <option value="">All event types</option>
          {RULES.map((rule) => (
            <option key={rule} value={rule}>
              {RULE_NAMES[rule]}
            </option>
          ))}
        </select>
        <span className="muted">
          Latest {incidents.length === 100 ? "100" : incidents.length} events
        </span>
      </div>
      <section className="panel">
        <IncidentFeed incidents={shown} cameras={cameras} reviewable />
      </section>
    </main>
  );
}
