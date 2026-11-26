"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, Incident, MonitoringSummary, request } from "./lib";

export function useMonitoring(
  view: "overview" | "cameras" | "events" = "events",
  intervalMs = 10000,
) {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [summary, setSummary] = useState<MonitoringSummary | null>(null);
  const [updated, setUpdated] = useState<Date | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const version = useRef(0);
  const refresh = useCallback(async () => {
    const current = ++version.current;
    setLoading(true);
    try {
      const [cameraList, incidentList, health] = await Promise.all([
        request<Camera[]>("/api/cameras"),
        view === "events" ? request<Incident[]>("/api/alerts") : [],
        view === "overview"
          ? request<MonitoringSummary>("/api/monitoring/summary")
          : null,
      ]);
      if (current !== version.current) return;
      setCameras(cameraList);
      setIncidents(incidentList);
      setSummary(health);
      setUpdated(new Date());
      setError("");
    } catch (reason) {
      if (current === version.current) setError((reason as Error).message);
    } finally {
      if (current === version.current) setLoading(false);
    }
  }, [view]);
  useEffect(() => {
    refresh();
    return () => {
      ++version.current;
    };
  }, [refresh]);
  useEffect(() => {
    if (!intervalMs) return;
    const timer = setInterval(refresh, intervalMs);
    return () => clearInterval(timer);
  }, [refresh, intervalMs]);
  return { cameras, incidents, summary, updated, error, loading, refresh };
}
