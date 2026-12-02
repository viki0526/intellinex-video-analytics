"use client";

import { memo, useEffect, useState } from "react";
import { acceptsRule, Point, Rule, Zone, ZoneKind } from "./lib";
import { FrameImage, Icon } from "./ui";

const KIND_NAMES: Record<ZoneKind, string> = { roi: "ROI", tripwire: "tripwire", ground_roi: "ground ROI" };
const FULL_FRAME_POINTS: Point[] = [
  [0, 0],
  [1, 0],
  [1, 1],
  [0, 1],
];

function isFullFrameRoi(zone: Zone) {
  return (
    (zone.kind || "roi") === "roi" &&
    zone.points.length === FULL_FRAME_POINTS.length &&
    FULL_FRAME_POINTS.every(([x, y]) =>
      zone.points.some(
        ([horizontal, vertical]) => x === horizontal && y === vertical,
      ),
    )
  );
}

function nextName(zones: Zone[], kind: ZoneKind) {
  const names = new Set(zones.map((zone) => zone.name));
  if (kind === "roi" && !names.has("roi_zone")) return "roi_zone";
  const prefix = kind === "roi" ? "roi_zone" : kind === "ground_roi" ? "ground_area" : "tripwire";
  let number = kind === "roi" ? 2 : 1;
  while (names.has(prefix + number)) number++;
  return prefix + number;
}

function polygonError(points: Point[]) {
  if (points.length < 3)
    return "Place at least three points before closing the polygon.";
  const area = points.reduce((sum, point, index) => {
    const next = points[(index + 1) % points.length];
    return sum + point[0] * next[1] - next[0] * point[1];
  }, 0);
  if (Math.abs(area) < 0.00001)
    return "The polygon needs a larger enclosed area.";
  const cross = (first: Point, second: Point, third: Point) =>
    (second[0] - first[0]) * (third[1] - first[1]) -
    (second[1] - first[1]) * (third[0] - first[0]);
  for (let first = 0; first < points.length; first++) {
    for (let second = first + 1; second < points.length; second++) {
      if (second === first + 1 || (first === 0 && second === points.length - 1))
        continue;
      const start = points[first],
        end = points[(first + 1) % points.length];
      const otherStart = points[second],
        otherEnd = points[(second + 1) % points.length];
      if (
        cross(start, end, otherStart) * cross(start, end, otherEnd) <= 0 &&
        cross(otherStart, otherEnd, start) * cross(otherStart, otherEnd, end) <=
          0 &&
        Math.max(
          Math.min(start[0], end[0]),
          Math.min(otherStart[0], otherEnd[0]),
        ) <=
          Math.min(
            Math.max(start[0], end[0]),
            Math.max(otherStart[0], otherEnd[0]),
          ) &&
        Math.max(
          Math.min(start[1], end[1]),
          Math.min(otherStart[1], otherEnd[1]),
        ) <=
          Math.min(
            Math.max(start[1], end[1]),
            Math.max(otherStart[1], otherEnd[1]),
          )
      )
        return "Polygon edges cannot cross. Undo a point and try again.";
    }
  }
  return "";
}

export function ZoneOverlay({ zones }: { zones: Zone[] }) {
  return (
    <>
      {zones.map(
        (zone, index) =>
          zone.points.length >= 3 && (
            <polygon
              key={zone.id ? `saved-${zone.id}` : `new-${index}`}
              className="zone-outline"
              points={zone.points
                .map(
                  ([horizontal, vertical]) =>
                    `${horizontal * 1000},${vertical * 1000}`,
                )
                .join(" ")}
              stroke={zone.kind === "ground_roi" ? "#21e871" : "#ff3038"}
              fill={isFullFrameRoi(zone) ? "none" : zone.kind === "ground_roi" ? "#21e8711c" : "#ff30381c"}
              strokeWidth="2"
              vectorEffect="non-scaling-stroke"
            />
          ),
      )}
    </>
  );
}

export const ZoneEditor = memo(function ZoneEditor({
  frame,
  zones,
  enabledRules,
  onChange,
  onDraftChange,
  preferredKind,
  selectionRequest,
}: {
  frame: string;
  zones: Zone[];
  enabledRules: Rule[];
  onChange: (zones: Zone[]) => void;
  onDraftChange?: (drawing: boolean) => void;
  preferredKind?: ZoneKind;
  selectionRequest?: number;
}) {
  const [mode, setMode] = useState<ZoneKind>(preferredKind || "roi");
  const [roiName, setRoiName] = useState(() => nextName(zones, "roi"));
  const [tripwireName, setTripwireName] = useState(() =>
    nextName(zones, "tripwire"),
  );
  const [groundName, setGroundName] = useState(() => nextName(zones, "ground_roi"));
  const [draft, setDraft] = useState<Point[]>([]);
  const [editing, setEditing] = useState<number | null>(null);
  const [movingPoint, setMovingPoint] = useState<number | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    if (preferredKind && !draft.length && editing === null) setMode(preferredKind);
    // A request from the event card must not discard a polygon in progress.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [preferredKind, selectionRequest]);
  const name = mode === "roi" ? roiName : mode === "ground_roi" ? groundName : tripwireName;
  function changeDraft(points: Point[]) {
    setDraft(points);
    onDraftChange?.(points.length > 0 || editing !== null);
  }
  function reset() {
    setDraft([]);
    setEditing(null);
    setMovingPoint(null);
    setError("");
    onDraftChange?.(false);
  }
  function closePolygon() {
    const message = polygonError(draft);
    if (message) {
      setError(message);
      return;
    }
    saveZone(draft);
  }
  function saveZone(points: Point[]) {
    if (editing === null && zones.length >= 20) {
      setError("This camera already has 20 zones.");
      return;
    }
    if (!name.trim()) {
      setError("Give this zone a name before completing it.");
      return;
    }
    const previous = editing === null ? undefined : zones[editing];
    const completed: Zone = {
      ...previous,
      name: name.trim(),
      kind: mode,
      points,
      detection_types:
        previous?.detection_types ??
        enabledRules.filter((rule) => acceptsRule({ kind: mode }, rule)),
    };
    const updated =
      editing === null
        ? [...zones, completed]
        : zones.map((zone, index) => (index === editing ? completed : zone));
    onChange(updated);
    if (mode === "tripwire") setTripwireName(nextName(updated, mode));
    else if (mode === "ground_roi") setGroundName(nextName(updated, mode));
    else setRoiName(nextName(updated, mode));
    reset();
  }
  function addPoint(event: React.MouseEvent<SVGSVGElement>) {
    if (event.button !== 0 || !frame) return;
    if (editing === null && zones.length >= 20) {
      setError("This camera already has 20 zones.");
      return;
    }
    const bounds = event.currentTarget.getBoundingClientRect();
    const point: Point = [
      Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)),
      Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)),
    ];
    if (movingPoint !== null) {
      changeDraft(
        draft.map((previous, index) =>
          index === movingPoint ? point : previous,
        ),
      );
      setMovingPoint(null);
      setError("");
      return;
    }
    if (
      draft.length &&
      Math.hypot(
        (point[0] - draft[0][0]) * bounds.width,
        (point[1] - draft[0][1]) * bounds.height,
      ) <= 14
    ) {
      closePolygon();
      return;
    }
    if (draft.length >= 64) {
      setError(
        "A polygon supports up to 64 points. Click the first point to close it.",
      );
      return;
    }
    if (
      draft.some(
        (previous) =>
          Math.hypot(
            (point[0] - previous[0]) * bounds.width,
            (point[1] - previous[1]) * bounds.height,
          ) < 3,
      )
    )
      return;
    setError("");
    changeDraft([...draft, point]);
  }
  function clear(kind: ZoneKind) {
    onChange(zones.filter((zone) => (zone.kind || "roi") !== kind));
    reset();
  }
  const shown = zones.filter((_, index) => index !== editing);
  return (
    <div className="polygon-editor">
      <div className="settings-grid polygon-names">
        <label className="field">
          ROI name
          <input
            value={roiName}
            maxLength={100}
            onChange={(event) => setRoiName(event.target.value)}
          />
        </label>
        <label className="field">
          Ground ROI name
          <input
            value={groundName}
            maxLength={100}
            onChange={(event) => setGroundName(event.target.value)}
          />
        </label>
        <label className="field">
          Next tripwire name
          <input
            value={tripwireName}
            maxLength={100}
            onChange={(event) => setTripwireName(event.target.value)}
          />
        </label>
      </div>
      <div className="polygon-toolbar">
        <button
          type="button"
          className={`btn small ${mode === "roi" ? "primary" : "secondary"}`}
          disabled={draft.length > 0}
          onClick={() => {
            setMode("roi");
            reset();
          }}
        >
          <Icon name="zone" size={14} /> ROI mode
        </button>
        <button
          type="button"
          className={`btn small ${mode === "tripwire" ? "primary" : "secondary"}`}
          disabled={draft.length > 0}
          onClick={() => {
            setMode("tripwire");
            reset();
          }}
        >
          ··· Tripwire mode
        </button>
        <button
          type="button"
          className={`btn small ${mode === "ground_roi" ? "primary" : "secondary"}`}
          disabled={draft.length > 0 || editing !== null}
          onClick={() => { setMode("ground_roi"); reset(); }}
        >
          <Icon name="zone" size={14} /> Ground ROI mode
        </button>
        {mode === "roi" && (
          <button
            type="button"
            className="btn small secondary"
            disabled={
              editing === null && (draft.length > 0 || zones.length >= 20)
            }
            onClick={() => saveZone(FULL_FRAME_POINTS)}
          >
            {editing === null ? "Add whole-frame ROI" : "Use whole frame"}
          </button>
        )}
        <button
          type="button"
          className="btn small ghost"
          disabled={!draft.length}
          onClick={() => {
            setMovingPoint(null);
            changeDraft(draft.slice(0, -1));
          }}
        >
          ↶ Undo point
        </button>
        <button
          type="button"
          className="btn small success"
          disabled={draft.length < 3}
          onClick={closePolygon}
        >
          Finish {KIND_NAMES[mode]}
        </button>
        <button
          type="button"
          className="btn small danger"
          onClick={() => clear("roi")}
        >
          Clear ROI
        </button>
        <button
          type="button"
          className="btn small danger"
          onClick={() => clear("tripwire")}
        >
          Clear tripwires
        </button>
        <button type="button" className="btn small danger" onClick={() => clear("ground_roi")}>
          Clear ground ROIs
        </button>
        {(draft.length > 0 || editing !== null) && (
          <button className="btn small ghost" type="button" onClick={reset}>
            Cancel drawing
          </button>
        )}
        {editing !== null && draft.length > 0 && (
          <>
            <select
              aria-label="Move a vertex"
              value={movingPoint ?? ""}
              onChange={(event) =>
                setMovingPoint(
                  event.target.value === "" ? null : Number(event.target.value),
                )
              }
            >
              <option value="">Move a vertex…</option>
              {draft.map((_, index) => (
                <option key={index} value={index}>
                  Point {index + 1}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="btn small ghost"
              onClick={() => {
                setMovingPoint(null);
                changeDraft([]);
              }}
            >
              Redraw
            </button>
          </>
        )}
      </div>
      {mode === "ground_roi" && (
        <p className="notice">
          Draw only on the road or ground surface where vehicles and workers can meet.
          Exclude roofs, raised platforms and separate walkways. No ground measurements are needed.
          Collision checks use feet and vehicle contact points inside this area.
        </p>
      )}
      <div className="polygon-layout">
        <div>
          <div className="frame-stage polygon-stage">
            <FrameImage frame={frame} />
            <svg
              viewBox="0 0 1000 1000"
              preserveAspectRatio="none"
              className="frame-overlay"
              role="img"
              aria-label="Click to draw polygon vertices; click the first vertex to close"
              onClick={addPoint}
            >
              <ZoneOverlay zones={shown} />
              {shown.map(
                (zone, zoneIndex) =>
                  !isFullFrameRoi(zone) && (
                    <g key={zone.id ? `saved-${zone.id}` : `new-${zoneIndex}`}>
                      {zone.points.map((point, index) => (
                        <g key={index}>
                          <circle
                            cx={point[0] * 1000}
                            cy={point[1] * 1000}
                            r="5"
                            fill={zone.kind === "ground_roi" ? "#21e871" : "#ff3038"}
                          />
                          <text
                            x={point[0] * 1000 + 9}
                            y={point[1] * 1000 - 10}
                            fill="white"
                            fontSize="16"
                          >
                            {index + 1}
                          </text>
                        </g>
                      ))}
                    </g>
                  ),
              )}
              <polyline
                points={draft
                  .map((point) => `${point[0] * 1000},${point[1] * 1000}`)
                  .join(" ")}
                stroke="#21e871"
                strokeWidth="2"
                vectorEffect="non-scaling-stroke"
                fill="none"
              />
              {draft.map((point, index) => (
                <g key={index}>
                  <circle
                    cx={point[0] * 1000}
                    cy={point[1] * 1000}
                    r={index === 0 ? 8 : 5}
                    fill="#21e871"
                    stroke={
                      index === 0 || index === movingPoint ? "white" : "#21e871"
                    }
                    strokeWidth="1.5"
                  />
                  <text
                    x={point[0] * 1000 + 11}
                    y={point[1] * 1000 - 11}
                    fill="white"
                    fontSize="16"
                  >
                    {index + 1}
                  </text>
                </g>
              ))}
            </svg>
          </div>
          <p
            className={`field-hint ${error ? "error-text" : ""}`}
            role="status"
          >
            {error ||
              (movingPoint !== null
                ? `Click the new position for point ${movingPoint + 1}.`
                : draft.length
                  ? `${draft.length} points. Click the first green point to close the polygon.`
                  : "Click to place vertices. Click the first point to complete a red polygon.")}
          </p>
        </div>
        <aside className="saved-polygons">
          {(["roi", "ground_roi", "tripwire"] as ZoneKind[]).map((kind) => (
            <div key={kind}>
              <p>Saved {KIND_NAMES[kind]}s</p>
              {!zones.some((zone) => (zone.kind || "roi") === kind) && (
                <p className="mono">
                  No {KIND_NAMES[kind]}s configured
                </p>
              )}
              {zones.map(
                (zone, index) =>
                  (zone.kind || "roi") === kind && (
                    <div
                      className="saved-polygon"
                      key={zone.id ? `saved-${zone.id}` : `new-${index}`}
                    >
                      <span className="mono">
                        {zone.name}
                        {!isFullFrameRoi(zone) && ` (${zone.points.length} points)`}
                      </span>
                      <small className="mono">
                        {isFullFrameRoi(zone)
                          ? "Whole frame"
                          : zone.points
                              .map(
                                (point) =>
                                  `(${point[0].toFixed(3)}, ${point[1].toFixed(3)})`,
                              )
                              .join(" → ")}
                      </small>
                      <div className="button-row">
                        <button
                          className="btn small ghost"
                          type="button"
                          disabled={draft.length > 0}
                          onClick={() => {
                            setMode(kind);
                            setEditing(index);
                            setDraft(zone.points);
                            setMovingPoint(null);
                            setError("");
                            onDraftChange?.(true);
                            if (kind === "roi") setRoiName(zone.name);
                            else if (kind === "ground_roi") setGroundName(zone.name);
                            else setTripwireName(zone.name);
                          }}
                        >
                          Edit polygon
                        </button>
                        <button
                          className="btn small ghost danger-text"
                          type="button"
                          onClick={() => {
                            onChange(zones.filter((_, item) => item !== index));
                            reset();
                          }}
                        >
                          Remove
                        </button>
                      </div>
                    </div>
                  ),
              )}
            </div>
          ))}
        </aside>
      </div>
      <p className="field-hint">
        Loaded {zones.filter((zone) => (zone.kind || "roi") === "roi").length} ROI, {" "}
        {zones.filter((zone) => zone.kind === "ground_roi").length} ground ROI and {" "}
        {zones.filter((zone) => zone.kind === "tripwire").length} tripwire(s).
        Save changes to apply.
      </p>
    </div>
  );
});
