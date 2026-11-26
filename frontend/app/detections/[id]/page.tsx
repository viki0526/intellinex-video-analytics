"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import {
  IncidentDetail,
  request,
  ReviewLabel,
  REVIEW_LABEL_NAMES,
  RULE_NAMES,
  sourceTime,
} from "../../lib";
import { Icon, Problem, SnapshotPair } from "../../ui";

function DetectionReview({ alertId }: { alertId: number }) {
  const [incident, setIncident] = useState<IncidentDetail | null>(null);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const path = `/api/alerts/${alertId}`;

  useEffect(() => {
    let active = true;
    request<IncidentDetail>(path)
      .then((detail) => {
        if (active) setIncident(detail);
      })
      .catch((reason: Error) => {
        if (active) setError(reason.message);
      });
    return () => {
      active = false;
    };
  }, [path]);

  async function saveLabel(reviewLabel: ReviewLabel) {
    if (!incident || saving || incident.review_label === reviewLabel) return;
    setSaving(true);
    setError("");
    try {
      const updated = await request<{ review_label: ReviewLabel }>(
        `${path}/review`,
        "PUT",
        { review_label: reviewLabel },
      );
      setIncident({ ...incident, ...updated });
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <main className="workspace">
      <div className="page-heading">
        <div>
          <h1>
            {incident
              ? RULE_NAMES[incident.kind] || incident.kind
              : "Review detection"}
          </h1>
          {incident && (
            <p>
              {incident.camera_name || `Camera S${incident.camera_id}`} ·{" "}
              {incident.zone_name}
            </p>
          )}
        </div>
        <Link href="/detections" className="btn ghost back-link">
          <Icon name="back" size={15} /> Back to detections
        </Link>
      </div>
      {incident ? (
        <>
          <section className="panel" aria-label="Detection snapshots">
            <SnapshotPair incident={incident} />
            <p className="evidence-meta">
              <time dateTime={incident.created_at}>
                {new Date(incident.created_at).toLocaleString()}
              </time>
              {" · "}Video {sourceTime(incident.video_seconds)}
              {incident.track_id > 0 && <> · Track #{incident.track_id}</>}
              {incident.confidence > 0 && (
                <>
                  {" · "}
                  {Math.round(incident.confidence * 100)}% detection confidence
                </>
              )}
            </p>
          </section>
          <section className="panel" aria-labelledby="review-heading">
            <div className="review-controls">
              <div>
                <h2 id="review-heading">Is this detection correct?</h2>
                <p className="muted" role="status">
                  {saving
                    ? "Saving label…"
                    : incident.review_label
                      ? `Saved as ${incident.review_label}`
                      : "Unreviewed"}
                </p>
              </div>
              <div
                className="button-row"
                role="group"
                aria-labelledby="review-heading"
              >
                {(["valid", "invalid"] as const).map((label) => (
                  <button
                    key={label}
                    type="button"
                    className={`btn review-choice ${label}`}
                    aria-pressed={incident.review_label === label}
                    disabled={saving}
                    onClick={() => saveLabel(label)}
                  >
                    <Icon
                      name={label === "valid" ? "check" : "close"}
                      size={14}
                    />
                    {REVIEW_LABEL_NAMES[label]}
                  </button>
                ))}
              </div>
            </div>
            <Problem message={error} />
          </section>
        </>
      ) : error ? (
        <Problem message={error} />
      ) : (
        <div className="panel muted" role="status">
          Loading detection…
        </div>
      )}
    </main>
  );
}

export default function DetectionReviewPage() {
  const { id } = useParams<{ id: string }>();
  const alertId = Number(id);
  if (!Number.isSafeInteger(alertId) || alertId <= 0)
    return (
      <main className="workspace">
        <Problem message="Detection not found." />
        <Link href="/detections" className="btn ghost back-link">
          <Icon name="back" size={15} /> Back to detections
        </Link>
      </main>
    );
  return <DetectionReview key={alertId} alertId={alertId} />;
}
