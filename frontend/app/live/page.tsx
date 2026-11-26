"use client";

import { useState } from "react";
import Link from "next/link";
import { LiveCamera } from "../live-camera";
import { Icon, Problem } from "../ui";
import { useMonitoring } from "../use-monitoring";

export default function CameraView() {
  const [perPage, setPerPage] = useState(6);
  const [page, setPage] = useState(0);
  const [fit, setFit] = useState(true);
  const [automatic, setAutomatic] = useState(true);
  const { cameras, updated, error, loading, refresh } = useMonitoring(
    "cameras",
    automatic ? 60000 : 0,
  );
  const pages = Math.max(1, Math.ceil(cameras.length / perPage));
  const current = Math.min(page, pages - 1);
  return (
    <main className="workspace">
      <div className="page-heading">
        <div>
          <h1>Camera Snapshots</h1>
          <p>
            Latest camera frames. Open a camera for continuous playback and
            detection overlays.
          </p>
        </div>
        <div className="header-actions">
          <span className="updated">
            <Icon name="clock" size={13} />
            {updated ? `Updated ${updated.toLocaleTimeString()}` : "Connecting"}
          </span>
          <button disabled={loading} className="btn primary" onClick={refresh}>
            <Icon name="refresh" size={14} />
            Refresh live
          </button>
        </div>
      </div>
      <Problem message={error} />
      <div className="panel toolbar">
        <label>
          Cameras per page{" "}
          <select
            value={perPage}
            onChange={(event) => {
              setPerPage(Number(event.target.value));
              setPage(0);
            }}
          >
            {[3, 6, 9, 12].map((count) => (
              <option key={count} value={count}>
                {count} streams
              </option>
            ))}
          </select>
        </label>
        <label className="check-row">
          <input
            type="checkbox"
            checked={fit}
            onChange={(event) => setFit(event.target.checked)}
          />
          Auto-fit
        </label>
        <label className="check-row">
          <input
            type="checkbox"
            checked={automatic}
            onChange={(event) => setAutomatic(event.target.checked)}
          />
          Auto refresh (1 min)
        </label>
      </div>
      <div className="camera-grid">
        {cameras
          .slice(current * perPage, (current + 1) * perPage)
          .map((camera) => (
            <LiveCamera
              key={camera.id}
              camera={camera}
              refreshKey={updated?.getTime()}
              fit={fit}
            />
          ))}
      </div>
      {!cameras.length && !loading && (
        <div className="panel empty">
          <p>No cameras configured.</p>
          <Link href="/cameras/new" className="btn primary">
            Add camera
          </Link>
        </div>
      )}
      {pages > 1 && (
        <div className="pagination">
          <button disabled={current === 0} onClick={() => setPage(current - 1)}>
            Previous
          </button>
          <span>
            {current + 1} / {pages}
          </span>
          <button
            disabled={current >= pages - 1}
            onClick={() => setPage(current + 1)}
          >
            Next
          </button>
        </div>
      )}
    </main>
  );
}
