"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import {
  API,
  Camera,
  Frame,
  Incident,
  request,
  sourceTime,
  Zone,
} from "../../lib";
import { FrameImage, Icon, IncidentFeed, Problem, Status } from "../../ui";
import { ZoneOverlay } from "../../zone-editor";
import { CollisionStatus } from "../../collision-status";

export default function CameraMonitor() {
  const { id } = useParams<{ id: string }>();
  return <Monitor key={id} id={id} />;
}

function Monitor({ id }: { id: string }) {
  const base = `/api/cameras/${id}`;
  const [camera, setCamera] = useState<Camera | null>(null);
  const [zones, setZones] = useState<Zone[]>([]);
  const [frame, setFrame] = useState<Frame | null>(null);
  const [preview, setPreview] = useState("");
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    let socket: WebSocket | undefined;
    let retry: ReturnType<typeof setTimeout>;
    let poll: ReturnType<typeof setTimeout>;
    function connect() {
      socket = new WebSocket(API.replace(/^http/, "ws") + base + "/stream");
      socket.onopen = () => {
        if (active) setError("");
      };
      socket.onmessage = (event) => {
        if (active) setFrame(JSON.parse(event.data));
      };
      socket.onclose = () => {
        if (active) {
          setError("Video connection interrupted. Reconnecting…");
          retry = setTimeout(connect, 2000);
        }
      };
    }
    async function loadEvents() {
      try {
        const result = await request<Incident[]>(`/api/alerts?camera_id=${id}`);
        if (active) setIncidents(result);
      } catch (reason) {
        if (active) setError((reason as Error).message);
      } finally {
        if (active) poll = setTimeout(loadEvents, 2000);
      }
    }
    async function load() {
      try {
        const [info, configured, still] = await Promise.all([
          request<Camera>(base),
          request<Zone[]>(base + "/zones"),
          request<{ frame: string }>(base + "/preview").catch(() => ({
            frame: "",
          })),
        ]);
        if (!active) return;
        setCamera(info);
        setZones(configured);
        setPreview(still.frame);
        connect();
        loadEvents();
      } catch (reason) {
        if (active) setError((reason as Error).message);
      }
    }
    load();
    return () => {
      active = false;
      socket?.close();
      clearTimeout(retry);
      clearTimeout(poll);
    };
  }, [base, id, attempt]);
  const status = frame?.status || camera?.status || "idle";
  const running = ["running", "starting", "stopping"].includes(status);
  async function toggle() {
    setBusy(true);
    setError("");
    try {
      await request(base + (running ? "/stop" : "/start"), "POST");
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }
  const image = frame?.frame || preview;
  return (
    <main className="workspace">
      <div className="page-heading">
        <div>
          <h1>{camera ? `S${camera.id} · ${camera.name}` : "Camera view"}</h1>
          <p>{camera?.location || "Live monitoring and detection evidence"}</p>
        </div>
        <div className="header-actions">
          <Link href="/live" className="text-button">
            <Icon name="back" size={13} />
            Camera view
          </Link>
          <Link className="btn primary" href={`/cameras/${id}/settings`}>
            <Icon name="settings" size={14} />
            Configure
          </Link>
          <button
            className={`btn ${running ? "danger" : "secondary"}`}
            disabled={!camera || busy || status === "stopping"}
            onClick={toggle}
          >
            <Icon name={running ? "stop" : "play"} size={14} />
            {running ? "Stop monitoring" : "Start monitoring"}
          </button>
        </div>
      </div>
      <Problem message={error || frame?.error || ""} />
      {!camera && error && (
        <button
          className="btn secondary"
          onClick={() => setAttempt((value) => value + 1)}
        >
          Retry
        </button>
      )}
      <section className="panel monitor-panel">
        <div className="panel-heading">
          <h2>Camera feed</h2>
          <Status status={status} />
        </div>
        {image ? (
          <div className="frame-stage">
            <FrameImage frame={image} />
            <svg
              className="frame-overlay"
              viewBox="0 0 1000 1000"
              preserveAspectRatio="none"
            >
              <ZoneOverlay zones={zones} />
            </svg>
            {frame?.detections.map((detection, index) => (
              <div
                key={index}
                className="object-box"
                style={{
                  left: `${detection.box[0] * 100}%`,
                  top: `${detection.box[1] * 100}%`,
                  width: `${(detection.box[2] - detection.box[0]) * 100}%`,
                  height: `${(detection.box[3] - detection.box[1]) * 100}%`,
                }}
              >
                <span>
                  {detection.label === "person"
                    ? [
                        detection.helmet_status !== "uncertain" &&
                          detection.helmet_status &&
                          `Hardhat ${detection.helmet_status}`,
                        detection.vest_status !== "uncertain" &&
                          detection.vest_status &&
                          `Vest ${detection.vest_status}`,
                      ]
                        .filter(Boolean)
                        .join(" · ") || "person"
                    : detection.label}
                  {detection.track_id ? ` #${detection.track_id}` : ""}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <div className="video-placeholder">
            <Icon name="camera" size={36} />
            <span>
              {status === "starting"
                ? "Opening camera…"
                : "Start monitoring to view the camera."}
            </span>
          </div>
        )}
        <div className="stream-foot">
          <span>{running ? "Monitoring enabled" : "Monitoring stopped"}</span>
          <span>Video {sourceTime(frame?.video_seconds || 0)}</span>
        </div>
      </section>
      {camera?.detection_types.includes("collision") && (
        <section className="panel settings-card">
          <h2>Collision risk detection · review only</h2>
          <CollisionStatus cameraId={camera.id} showPreview />
        </section>
      )}
      <section className="panel">
        <div className="panel-heading">
          <h2>Recent detections</h2>
          <Link href={`/detections`}>Review detections →</Link>
        </div>
        <IncidentFeed incidents={incidents} />
      </section>
    </main>
  );
}
