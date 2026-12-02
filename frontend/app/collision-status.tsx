"use client";

import { useEffect, useState } from "react";
import { API, request } from "./lib";

type State = {
  enabled: boolean;
  running: boolean;
  state: string;
  error?: string;
  calibration_error?: string;
  processed_fps?: number;
  recorded_events?: number;
  updated_at_utc?: string;
};

export function CollisionStatus({ cameraId, showPreview = false }: { cameraId: number; showPreview?: boolean }) {
  const [state, setState] = useState<State | null>(null);
  const [tick, setTick] = useState(0);
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const current = await request<State>(`/api/cameras/${cameraId}/collision`);
        if (active) { setState(current); setTick(Date.now()); setError(""); }
      } catch (reason) {
        if (active) setError((reason as Error).message);
      } finally {
        if (active) timer = setTimeout(poll, 2500);
      }
    }
    poll();
    return () => { active = false; clearTimeout(timer); };
  }, [cameraId]);
  const reviewer = new URL(API);
  reviewer.port = "8767";
  reviewer.pathname = "/";
  reviewer.search = `?camera_id=${cameraId}`;
  reviewer.hash = "events";
  return (
    <div className="collision-status" role="status">
      <p className="field-hint">
        Collision pipeline: {state ? `${state.running ? "Running" : "Stopped"} · ${(state.state || "starting").replaceAll("_", " ")}` : "Loading…"}
        {state?.running && state.processed_fps != null ? ` · ${state.processed_fps.toFixed(1)} fps` : ""}
        {state?.recorded_events != null ? ` · ${state.recorded_events} clips this run` : ""}
      </p>
      {(error || state?.error || state?.calibration_error) && (
        <p className="field-hint error-text">{error || state?.error || state?.calibration_error}</p>
      )}
      <p className="field-hint">Save this event and its ground ROIs, then use Enable / Start monitoring. Collision clips are recorded for review.</p>
      <a className="text-button" href={reviewer.href} target="_blank" rel="noreferrer">Review collision clips →</a>
      {showPreview && state?.running && (
        <div className="settings-preview">
          {/* The collector renders this frame and its boxes together. */}
          <img src={`${API}/api/cameras/${cameraId}/collision/preview?t=${tick}`} alt="Latest collision frame with tracked vehicles, people and ground ROIs" />
        </div>
      )}
    </div>
  );
}
