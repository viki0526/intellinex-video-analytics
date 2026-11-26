"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { Camera, request } from "./lib";
import { FrameImage, Icon } from "./ui";

export function LiveCamera({
  camera,
  refreshKey,
  fit,
}: {
  camera: Camera;
  refreshKey?: number;
  fit: boolean;
}) {
  const [frame, setFrame] = useState("");
  const [error, setError] = useState("");
  const [updated, setUpdated] = useState("");
  useEffect(() => {
    let active = true;
    request<{ frame: string }>(`/api/cameras/${camera.id}/preview`)
      .then((result) => {
        if (!active) return;
        setFrame(result.frame);
        setUpdated(new Date().toLocaleTimeString());
        setError("");
      })
      .catch((reason) => {
        if (active) setError(reason.message);
      });
    return () => {
      active = false;
    };
  }, [camera.id, refreshKey]);
  const live = camera.status === "running";
  return (
    <article className={`panel camera-tile ${fit ? "auto-fit" : ""}`}>
      <Link className="camera-tile-heading" href={`/cameras/${camera.id}`}>
        <span className="tile-title">
          <strong>
            S{camera.id}-{camera.name}
          </strong>{" "}
          {camera.location && (
            <span className="muted">({camera.location})</span>
          )}
        </span>
        <span className={`tile-state ${live ? "running" : ""}`}>
          <i />
          {live
            ? camera.detection_types.length && camera.zone_count
              ? "Detection"
              : "Stream only"
            : camera.status === "idle"
              ? "Standby"
              : camera.status}
        </span>
        <small>{updated}</small>
      </Link>
      <Link
        className="camera-tile-image"
        href={`/cameras/${camera.id}`}
        aria-label={`Open ${camera.name}`}
      >
        {frame ? (
          <FrameImage frame={frame} />
        ) : (
          <div className="video-placeholder">
            <Icon name="camera" size={32} />
            <span>
              {error ? "Camera unavailable" : "Loading camera frame…"}
            </span>
          </div>
        )}
      </Link>
      {error && (
        <p className="tile-error" role="status">
          {error}
        </p>
      )}
    </article>
  );
}
