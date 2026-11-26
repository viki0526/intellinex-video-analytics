"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import {
  Camera,
  Incident,
  mediaUrl,
  REVIEW_LABEL_NAMES,
  RULE_NAMES,
  sourceTime,
} from "./lib";

const icons = {
  camera: (
    <>
      <rect x="2.5" y="6" width="13.5" height="12" rx="2" />
      <path d="m16 10 5-3v10l-5-3" />
    </>
  ),
  grid: (
    <>
      <rect x="3" y="3" width="7" height="7" rx="1" />
      <rect x="14" y="3" width="7" height="7" rx="1" />
      <rect x="3" y="14" width="7" height="7" rx="1" />
      <rect x="14" y="14" width="7" height="7" rx="1" />
    </>
  ),
  bell: (
    <>
      <path d="M18 9a6 6 0 0 0-12 0c0 6-2 7-2 9h16c0-2-2-3-2-9Z" />
      <path d="M10 21h4" />
    </>
  ),
  search: (
    <>
      <circle cx="10" cy="10" r="6" />
      <path d="m15 15 5 5" />
    </>
  ),
  plus: <path d="M12 5v14M5 12h14" />,
  arrow: <path d="m9 5 7 7-7 7" />,
  back: <path d="m14 5-7 7 7 7" />,
  close: <path d="m6 6 12 12M6 18 18 6" />,
  down: <path d="m6 9 6 6 6-6" />,
  zone: (
    <>
      <path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6" />
      <path d="M7 12h10M12 7v10" />
    </>
  ),
  play: <path d="m7 4 13 8-13 8Z" />,
  stop: <rect x="5" y="5" width="14" height="14" rx="1.5" />,
  external: (
    <>
      <path d="M14 3h7v7m0-7L10 14" />
      <path d="M11 5H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-6" />
    </>
  ),
  check: <path d="m4 12 5 5L20 6" />,
  save: (
    <>
      <path d="M4 3h13l4 4v14H3V3Z" />
      <path d="M7 3v6h9V3M7 21v-8h10v8" />
    </>
  ),
  trash: (
    <>
      <path d="M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7" />
    </>
  ),
  refresh: (
    <>
      <path d="M20 7v5h-5M4 17v-5h5" />
      <path d="M6 7a7 7 0 0 1 12-1l2 3M4 15l2 3a7 7 0 0 0 12-1" />
    </>
  ),
  settings: (
    <>
      <circle cx="12" cy="12" r="3" />
      <path d="m9 3-1 3-3 1 1 3-2 2 2 2-1 3 3 1 1 3h6l1-3 3-1-1-3 2-2-2-2 1-3-3-1-1-3Z" />
    </>
  ),
  shield: <path d="M12 3 3 7v5c0 5 9 9 9 9s9-4 9-9V7Z" />,
  warning: (
    <>
      <path d="m12 3 10 18H2Z" />
      <path d="M12 9v5m0 3v1" />
    </>
  ),
  clock: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7v5l3 2" />
    </>
  ),
  image: (
    <>
      <rect x="3" y="3" width="18" height="18" rx="2" />
      <circle cx="8" cy="8" r="1.5" />
      <path d="m3 17 5-5 4 4 4-7 5 6" />
    </>
  ),
  chart: (
    <>
      <path d="M4 3v18h17M8 16l4-5 4 2 5-7" />
    </>
  ),
  people: (
    <>
      <circle cx="9" cy="7" r="3" />
      <path d="M3 21v-4a6 6 0 0 1 12 0v4m0-17a3 3 0 0 1 0 6m3 3a6 6 0 0 1 3 5v3" />
    </>
  ),
  network: (
    <>
      <path d="M3 8a14 14 0 0 1 18 0M6 12a9 9 0 0 1 12 0m-9 4a4 4 0 0 1 6 0" />
      <circle cx="12" cy="20" r="1" />
    </>
  ),
  chip: (
    <>
      <rect x="6" y="6" width="12" height="12" rx="2" />
      <path d="M9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4" />
    </>
  ),
  send: (
    <>
      <path d="m2 10 20-8-8 20-3-9Z" />
      <path d="m11 13 11-11" />
    </>
  ),
};

export function Icon({
  name,
  size = 18,
}: {
  name: keyof typeof icons;
  size?: number;
}) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      aria-hidden="true"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      {icons[name]}
    </svg>
  );
}

export function Status({ status }: { status: string }) {
  const title =
    status === "running" ? "Running" : status === "idle" ? "Standby" : status;
  return (
    <span className={`status status-pill ${status}`}>
      <i />
      {title}
    </span>
  );
}

export function Problem({ message }: { message: string }) {
  return message ? (
    <p className="problem" role="alert">
      {message}
    </p>
  ) : null;
}

export function FrameImage({ frame }: { frame: string }) {
  return (
    <img
      alt="Camera frame"
      draggable={false}
      className="frame-image"
      src={`data:image/jpeg;base64,${frame}`}
    />
  );
}

export function SnapshotPair({ incident }: { incident: Incident }) {
  if (!incident.snapshot_url && !incident.plain_snapshot_url)
    return <p className="muted">Snapshots unavailable for this detection.</p>;

  return (
    <div className="snapshot-pair">
      {incident.snapshot_url && (
        <figure>
          <figcaption>
            {incident.plain_snapshot_url
              ? "Annotated snapshot"
              : "Original snapshot · Plain frame unavailable"}
          </figcaption>
          <img
            src={mediaUrl(incident.snapshot_url)}
            alt={`Evidence for ${RULE_NAMES[incident.kind] || incident.kind}`}
          />
        </figure>
      )}
      {incident.plain_snapshot_url && (
        <figure>
          <figcaption>Plain snapshot</figcaption>
          <img
            src={mediaUrl(incident.plain_snapshot_url)}
            alt="Plain camera frame"
          />
        </figure>
      )}
    </div>
  );
}

export function IncidentFeed({
  incidents,
  cameras,
  reviewable = false,
}: {
  incidents: Incident[];
  cameras?: Camera[];
  reviewable?: boolean;
}) {
  const [selected, setSelected] = useState<Incident | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (selected) dialog.current?.showModal();
  }, [selected]);
  return (
    <>
      {!incidents.length ? (
        <div className="empty compact">
          <Icon name="bell" />
          <strong>No alerts recorded</strong>
          <p>Confirmed events appear here with their time and zone.</p>
        </div>
      ) : (
        <ul className="feed">
          {incidents.map((incident) => {
            const camera = cameras?.find(
              (item) => item.id === incident.camera_id,
            );
            const title = RULE_NAMES[incident.kind] || incident.kind;
            return (
              <li
                key={incident.id}
                className={reviewable ? "review-incident" : undefined}
              >
                <span className={`feed-mark ${incident.kind}`}>
                  <Icon name="bell" size={16} />
                </span>
                <div className="incident-info">
                  <strong>
                    {reviewable ? (
                      <Link
                        className="incident-link"
                        href={`/detections/${incident.id}`}
                      >
                        {title}
                      </Link>
                    ) : (
                      title
                    )}
                  </strong>
                  <span>
                    {camera && (
                      <>
                        <Link
                          className="incident-camera"
                          href={`/cameras/${camera.id}`}
                        >
                          {camera.name}
                        </Link>{" "}
                        ·{" "}
                      </>
                    )}
                    {incident.zone_name}
                  </span>
                </div>
                <div className="incident-time">
                  <time dateTime={incident.created_at}>
                    {new Date(incident.created_at).toLocaleString(undefined, {
                      dateStyle: "short",
                      timeStyle: "medium",
                    })}
                  </time>
                  <span>Video {sourceTime(incident.video_seconds)}</span>
                </div>
                {reviewable ? (
                  <div className="incident-review">
                    <span className={`review-label ${incident.review_label ?? ""}`}>
                      {incident.review_label
                        ? REVIEW_LABEL_NAMES[incident.review_label]
                        : "Unreviewed"}
                    </span>
                    <Icon name="arrow" size={14} />
                  </div>
                ) : incident.snapshot_url || incident.plain_snapshot_url ? (
                  <button
                    className="text-button"
                    onClick={() => setSelected(incident)}
                  >
                    Snapshot <Icon name="external" size={13} />
                  </button>
                ) : (
                  <span className="muted">No snapshot</span>
                )}
              </li>
            );
          })}
        </ul>
      )}
      <dialog
        ref={dialog}
        onClose={() => setSelected(null)}
        className="snapshot-dialog"
        aria-label="Alert snapshot"
      >
        {selected && (
          <>
            <div className="panel-heading">
              <div>
                <h2>{RULE_NAMES[selected.kind] || selected.kind}</h2>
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
              {selected.track_id > 0 && <>Track #{selected.track_id} · </>}Video{" "}
              {sourceTime(selected.video_seconds)}
              {selected.confidence > 0 && (
                <>
                  {" "}
                  · {Math.round(selected.confidence * 100)}% detection
                  confidence
                </>
              )}
            </p>
          </>
        )}
      </dialog>
    </>
  );
}
