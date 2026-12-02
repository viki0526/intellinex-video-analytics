export const API = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");
export const RULE_NAMES = {
  intrusion: "Zone Intrusion Detection",
  parking: "Unauthorized parking",
  overcrowding: "Overcrowding detection",
  loitering: "Loitering detection",
  away_from_post: "Away-From-Post detection",
  tripwire_person: "Tripwire crossing — person",
  tripwire_vehicle: "Tripwire crossing — vehicle",
  hardhat: "Missing hard hat",
  safety_vest: "Missing safety vest",
  collision: "Collision risk detection",
} as const;
export type Rule = keyof typeof RULE_NAMES;
export const RULES = Object.keys(RULE_NAMES) as Rule[];
export type Point = [number, number];
export type EventSetting = {
  enabled?: boolean;
  notify?: boolean;
  popup?: boolean;
  ai_analysis?: boolean;
  threshold?: number;
  duration_seconds?: number;
};
export type ZoneKind = "roi" | "tripwire" | "ground_roi";
export type Zone = {
  id?: number;
  name: string;
  points: Point[];
  detection_types: Rule[];
  kind?: ZoneKind;
};
export function acceptsRule(zone: Pick<Zone, "kind">, rule: string) {
  if (rule === "collision" || zone.kind === "ground_roi")
    return rule === "collision" && zone.kind === "ground_roi";
  return (zone.kind === "tripwire") === rule.startsWith("tripwire_");
}
export type Camera = {
  id: number;
  name: string;
  status: string;
  source_type: string;
  detection_types: Rule[];
  thumbnail_url?: string | null;
  zone_count: number;
  location?: string;
  remark?: string;
  source?: string;
  source_has_credentials?: boolean;
  event_settings?: Record<string, EventSetting>;
};
export const REVIEW_LABEL_NAMES = { valid: "Valid", invalid: "Invalid" } as const;
export type ReviewLabel = keyof typeof REVIEW_LABEL_NAMES;

export type Incident = {
  id: number;
  camera_id: number;
  kind: Rule;
  zone_name: string;
  track_id: number;
  confidence: number;
  video_seconds: number;
  created_at: string;
  snapshot_url: string | null;
  plain_snapshot_url: string | null;
  review_label: ReviewLabel | null;
};
export type IncidentDetail = Incident & { camera_name: string | null };
export type Detection = {
  label: string;
  box: number[];
  helmet_status?: string;
  vest_status?: string;
  track_id?: number | null;
};
export type Frame = {
  status: string;
  frame: string | null;
  detections: Detection[];
  video_seconds: number;
  error?: string;
};
export type MonitoringSummary = {
  detections_24h: number;
  uptime_seconds: number;
  cpu_percent: number;
  cpu_count: number | null;
  memory_percent: number;
  memory_total: number;
  disk_percent: number;
  disk_total: number;
  disk_used: number;
};

export async function request<T>(
  path: string,
  method = "GET",
  body?: unknown,
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(API + path, {
      method,
      cache: "no-store",
      headers:
        body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new Error(
      "Cannot reach the camera service. Check that the backend is running.",
    );
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    const detail = payload?.detail;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg).join(" · ")
      : detail;
    throw new Error(
      typeof message === "string"
        ? message
        : `Request failed (${response.status})`,
    );
  }
  return response.json();
}

export function mediaUrl(path: string) {
  return new URL(path, API).href;
}

export function sourceTime(seconds: number) {
  return [Math.floor(seconds / 60), Math.floor(seconds % 60)]
    .map((value) => String(value).padStart(2, "0"))
    .join(":");
}
