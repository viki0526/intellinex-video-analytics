"use client";

import { useEffect, useRef, useState } from "react";
import { Incident, mediaUrl, RULE_NAMES, sourceTime } from "../lib";
import { Icon, Problem, SnapshotPair } from "../ui";
import { useMonitoring } from "../use-monitoring";

export default function Snapshots() {
  const { cameras, incidents, error, loading, refresh } = useMonitoring();
  const [cameraId, setCameraId] = useState("");
  const [selected, setSelected] = useState<Incident | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const shown = incidents.filter(
    (incident) =>
      incident.snapshot_url &&
      (!cameraId || String(incident.camera_id) === cameraId),
  );
  useEffect(() => {
    if (selected) dialog.current?.showModal();
  }, [selected]);
  return (
    <main className="workspace">
      <div className="page-heading">
        <div>
          <h1>Snapshot Gallery</h1>
          <p>Captured evidence from confirmed detection events.</p>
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
        <span className="muted">
          {shown.length} events with snapshots
        </span>
      </div>
      <div className="gallery-grid">
        {shown.map((incident) => (
          <button
            className="panel snapshot-card"
            key={incident.id}
            onClick={() => setSelected(incident)}
          >
            <img
              src={mediaUrl(incident.snapshot_url!)}
              alt={`${RULE_NAMES[incident.kind]} at ${incident.zone_name}`}
              loading="lazy"
            />
            <div>
              <strong>{RULE_NAMES[incident.kind]}</strong>
              <p>
                S{incident.camera_id} · {incident.zone_name}
              </p>
              <time dateTime={incident.created_at}>
                {new Date(incident.created_at).toLocaleString()}
              </time>
            </div>
          </button>
        ))}
      </div>
      {!shown.length && (
        <div className="panel empty">
          Snapshots appear here when a detection is confirmed.
        </div>
      )}
      <dialog
        ref={dialog}
        className="snapshot-dialog"
        onClose={() => setSelected(null)}
        aria-label="Detection snapshot"
      >
        {selected && (
          <>
            <div className="panel-heading">
              <div>
                <h2>{RULE_NAMES[selected.kind]}</h2>
                <p>
                  {selected.zone_name} ·{" "}
                  {new Date(selected.created_at).toLocaleString()}
                </p>
              </div>
              <button
                className="icon-button"
                aria-label="Close snapshot"
                onClick={() => dialog.current?.close()}
              >
                <Icon name="close" />
              </button>
            </div>
            <SnapshotPair incident={selected} />
            <p className="evidence-meta">
              Video {sourceTime(selected.video_seconds)}
            </p>
          </>
        )}
      </dialog>
    </main>
  );
}
