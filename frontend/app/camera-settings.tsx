"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import {
  Camera,
  acceptsRule,
  EventSetting,
  request,
  Rule,
  RULE_NAMES,
  RULES,
  Zone,
  ZoneKind,
} from "./lib";
import { FrameImage, Icon, Problem } from "./ui";
import { ZoneEditor } from "./zone-editor";
import { CollisionStatus } from "./collision-status";

type EventSettings = Record<string, EventSetting>;
type EventDefinition = {
  key: string;
  label: string;
  icon: React.ComponentProps<typeof Icon>["name"];
  supported?: boolean;
  duration?: number;
  threshold?: number;
  hint?: string;
};
const events: EventDefinition[] = [
  {
    key: "collision",
    label: RULE_NAMES.collision,
    supported: true,
    icon: "camera",
    hint: "Check for approaching vehicle–person and vehicle–vehicle paths in selected ground ROIs. Saves 10-second clips (5 seconds before and after). Review only: image motion cannot establish true 3D depth or physical distance.",
  },
  {
    key: "hardhat",
    label: RULE_NAMES.hardhat,
    supported: true,
    icon: "shield",
    hint: "Alert on explicit missing-hardhat evidence for a tracked worker in the selected ROI. Three consecutive frames confirm an alert.",
  },
  {
    key: "overcrowding",
    label: "Overcrowding detection",
    icon: "people",
    supported: true,
    threshold: 5,
    duration: 5,
    hint: "Alert when the number of people in an ROI meets the threshold for the selected duration.",
  },
  {
    key: "loitering",
    label: "Loitering detection",
    icon: "camera",
    supported: true,
    duration: 30,
    hint: "Alert when a tracked person remains in an ROI for the selected duration.",
  },
  {
    key: "away_from_post",
    label: "Away-From-Post detection",
    icon: "camera",
    supported: true,
    duration: 30,
    hint: "Alert when an ROI has no detected person for the selected duration.",
  },
  {
    key: "parking",
    label: "Unauthorized parking",
    icon: "camera",
    supported: true,
    duration: 10,
    hint: "Alert when a vehicle stays stationary inside a no-parking ROI for the selected duration.",
  },
  {
    key: "safety_vest",
    label: "Missing safety vest",
    icon: "shield",
    supported: true,
    hint: "Alert on explicit missing-vest evidence for a tracked worker in the selected ROI. Three consecutive frames confirm an alert.",
  },
  {
    key: "safety_shoes",
    label: "Missing safety shoes",
    icon: "shield",
    hint: "Footwear alerts are unavailable with the YOLO26m construction model.",
  },
  {
    key: "abandoned_object",
    label: "Abandoned object detection",
    icon: "zone",
  },
  { key: "animal", label: "Animal detection", icon: "camera" },
  {
    key: "intrusion",
    label: "Zone Intrusion Detection",
    icon: "shield",
    supported: true,
    hint: "Alert on confirmed person presence inside an ROI.",
  },
  {
    key: "tripwire_person",
    label: "Tripwire crossing — person",
    icon: "camera",
    supported: true,
    hint: "Alert when a tracked person enters a completed tripwire polygon from outside.",
  },
  {
    key: "tripwire_vehicle",
    label: "Tripwire crossing — vehicle",
    icon: "camera",
    supported: true,
    hint: "Alert when a tracked vehicle enters a completed tripwire polygon from outside.",
  },
  {
    key: "tripwire_animal",
    label: "Tripwire crossing — animal",
    icon: "camera",
  },
  { key: "fire_smoke", label: "Fire / smoke detection", icon: "bell" },
  { key: "footfall", label: "Footfall analysis", icon: "grid" },
  { key: "occupancy", label: "Occupancy analysis", icon: "grid" },
];
const tabs = [
  { id: "camera", name: "Camera & detection", icon: "camera" },
  { id: "zones", name: "ROIs & tripwires", icon: "zone" },
  { id: "events", name: "Event detection", icon: "bell" },
  { id: "notifications", name: "Notifications", icon: "external" },
] as const;
type Tab = (typeof tabs)[number]["id"];

function eventDefaults(camera?: Camera): EventSettings {
  const defaults: EventSettings = {};
  for (const event of events)
    defaults[event.key] = {
      notify: false,
      popup: false,
      ai_analysis: false,
      ...(event.duration === undefined
        ? {}
        : { duration_seconds: event.duration }),
      ...(event.threshold === undefined ? {} : { threshold: event.threshold }),
      ...camera?.event_settings?.[event.key],
      enabled:
        !!event.supported &&
        !!camera?.detection_types.includes(event.key as Rule),
    };
  if (camera?.detection_types.includes("hardhat"))
    defaults.hardhat = { enabled: true, ...camera.event_settings?.hardhat };
  return defaults;
}

export function CameraSettings({ cameraId }: { cameraId?: number }) {
  const router = useRouter();
  const [camera, setCamera] = useState<Camera | null>(null);
  const [tab, setTab] = useState<Tab>("camera");
  const [name, setName] = useState("");
  const [location, setLocation] = useState("");
  const [source, setSource] = useState("");
  const [sourceDirty, setSourceDirty] = useState(false);
  const [remark, setRemark] = useState("");
  const [settings, setSettings] = useState<EventSettings>(() =>
    eventDefaults(),
  );
  const [zones, setZones] = useState<Zone[]>([]);
  const [frame, setFrame] = useState("");
  const [drawing, setDrawing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(!!cameraId);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [expanded, setExpanded] = useState<string[]>([]);
  const [zoneKind, setZoneKind] = useState<ZoneKind>("roi");
  const [zoneRequest, setZoneRequest] = useState(0);
  const [deleting, setDeleting] = useState(false);
  const previewVersion = useRef(0);
  const enabledRules = RULES.filter((rule) => settings[rule]?.enabled);
  useEffect(() => {
    if (window.location.hash === "#collision") {
      setTab("events");
      setExpanded(["collision"]);
    }
  }, []);
  useEffect(() => {
    if (!cameraId) return;
    let active = true;
    const version = ++previewVersion.current;
    Promise.all([
      request<Camera>(`/api/cameras/${cameraId}`),
      request<Zone[]>(`/api/cameras/${cameraId}/zones`),
    ])
      .then(([current, currentZones]) => {
        if (!active) return;
        setCamera(current);
        setName(current.name);
        setLocation(current.location || "");
        setRemark(current.remark || "");
        setSource(current.source || "");
        setSettings(eventDefaults(current));
        setZones(currentZones);
        setLoading(false);
        request<{ frame: string }>(`/api/cameras/${cameraId}/preview`)
          .then((snapshot) => {
            if (active && version === previewVersion.current)
              setFrame(snapshot.frame);
          })
          .catch((reason) => {
            if (active && version === previewVersion.current)
              setError(reason.message);
          });
      })
      .catch((reason) => {
        if (active) {
          setError(reason.message);
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, [cameraId]);
  useEffect(() => {
    if (!cameraId) return;
    let active = true;
    const timer = setInterval(async () => {
      try {
        const current = await request<Camera>(`/api/cameras/${cameraId}`);
        if (active)
          setCamera((previous) =>
            previous && previous.status !== current.status
              ? { ...previous, status: current.status }
              : previous,
          );
      } catch {
        /* A failed status poll leaves unsaved settings intact. */
      }
    }, 3500);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [cameraId]);
  async function execute(task: () => Promise<void>) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await task();
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }
  function changeSource(value: string) {
    ++previewVersion.current;
    setSource(value);
    setSourceDirty(true);
    setFrame("");
    setDrawing(false);
    setNotice("");
  }
  async function preview(advance = false) {
    await execute(async () => {
      const version = ++previewVersion.current;
      const snapshot =
        cameraId && !sourceDirty
          ? await request<{ frame: string }>(`/api/cameras/${cameraId}/preview`)
          : await request<{ frame: string }>("/api/preview", "POST", {
              source: source.trim(),
            });
      if (version !== previewVersion.current) return;
      setFrame(snapshot.frame);
      if (advance) setTab("zones");
      else setNotice("Camera connection verified. Preview refreshed.");
    });
  }
  function updateEvent(key: string, values: Partial<EventSetting>) {
    setSettings((previous) => ({
      ...previous,
      [key]: { ...previous[key], ...values },
    }));
    if (values.enabled !== undefined) {
      const rule = key as Rule;
      setZones((current) =>
        current.map((zone) => {
          if (!acceptsRule(zone, rule)) return zone;
          const rules = zone.detection_types.filter((item) => item !== rule);
          return {
            ...zone,
            detection_types: values.enabled ? [...rules, rule] : rules,
          };
        }),
      );
    }
  }
  function assignZone(index: number, rule: Rule, checked: boolean) {
    setZones((current) =>
      current.map((zone, i) =>
        i !== index
          ? zone
          : {
              ...zone,
              detection_types: checked
                ? [...zone.detection_types, rule]
                : zone.detection_types.filter((item) => item !== rule),
            },
      ),
    );
  }
  async function save() {
    await execute(async () => {
      if (!name.trim()) throw new Error("Enter a camera name.");
      if (!cameraId && !source.trim())
        throw new Error("Enter a camera URI or choose a sample.");
      if (drawing)
        throw new Error(
          "Close the polygon by clicking its first point before saving.",
        );
      const missing = enabledRules.find(
        (rule) => !zones.some((zone) => zone.detection_types.includes(rule)),
      );
      if (missing) {
        const zoneType = missing === "collision" ? "a ground ROI" : missing.startsWith("tripwire_")
          ? "a tripwire polygon"
          : "an ROI";
        if (zones.some((zone) => acceptsRule(zone, missing))) {
          setTab("events");
          setExpanded((current) => Array.from(new Set([...current, missing])));
          throw new Error(
            `Select a zone for ${RULE_NAMES[missing]} or disable the event.`,
          );
        }
        setTab("zones");
        setZoneKind(missing === "collision" ? "ground_roi" : missing.startsWith("tripwire_") ? "tripwire" : "roi");
        setZoneRequest((current) => current + 1);
        throw new Error(`Add ${zoneType} for ${RULE_NAMES[missing]}.`);
      }
      const body = {
        name: name.trim(),
        location,
        remark,
        event_settings: settings,
        detection_types: enabledRules,
        zones,
        ...(!cameraId || sourceDirty ? { source: source.trim() } : {}),
      };
      const saved = await request<Camera>(
        cameraId ? `/api/cameras/${cameraId}/configuration` : "/api/cameras",
        cameraId ? "PUT" : "POST",
        body,
      );
      if (!cameraId) {
        router.replace(`/cameras/${saved.id}/settings`);
        return;
      }
      setCamera(saved);
      setSource(saved.source || "");
      setSourceDirty(false);
      setZones(await request<Zone[]>(`/api/cameras/${cameraId}/zones`));
      setNotice("Camera settings saved.");
    });
  }
  async function control(command: "start" | "stop" | "restart") {
    await execute(async () => {
      await request(`/api/cameras/${cameraId}/${command}`, "POST");
      setCamera(await request<Camera>(`/api/cameras/${cameraId}`));
      setNotice(
        command === "stop"
          ? "Detection is stopping."
          : "Detection is starting.",
      );
    });
  }
  const running = camera?.status === "running" || camera?.status === "starting";
  const canEdit = !busy && !loading && (!cameraId || !!camera);
  const cameraEvents = events;
  return (
    <main className="workspace settings-page">
      <div className="page-heading">
        <div>
          <h1>{cameraId ? "Camera settings" : "Add camera"}</h1>
          <p>
            {cameraId
              ? `Currently editing: Camera S${cameraId}`
              : "Connect a camera and configure its monitoring areas and events."}
          </p>
        </div>
        <div className="button-row">
          <Link className="btn ghost" href="/cameras">
            <Icon name="back" size={13} /> Back
          </Link>
          {cameraId && (
            <button
              className="btn ghost danger-text"
              disabled={!canEdit}
              onClick={() => setDeleting(true)}
            >
              <Icon name="trash" size={13} />
              Delete
            </button>
          )}
          <button
            className="btn primary"
            disabled={!canEdit || drawing}
            onClick={save}
          >
            <Icon name="save" size={14} />
            {busy ? "Working…" : cameraId ? "Save changes" : "Save camera"}
          </button>
        </div>
      </div>
      <Problem message={error} />
      {notice && (
        <p className="notice" role="status">
          {notice}
        </p>
      )}
      {deleting && (
        <div className="panel delete-confirm">
          <p>Delete this camera, its monitoring zones and recorded alerts?</p>
          <div className="button-row">
            <button
              className="btn secondary"
              onClick={() => setDeleting(false)}
            >
              Cancel
            </button>
            <button
              className="btn danger"
              disabled={busy}
              onClick={() =>
                execute(async () => {
                  await request(`/api/cameras/${cameraId}`, "DELETE");
                  router.replace("/cameras");
                })
              }
            >
              Delete camera
            </button>
          </div>
        </div>
      )}
      {loading ? (
        <div className="panel settings-card muted">
          Loading camera settings…
        </div>
      ) : cameraId && !camera ? null : (
        <>
          {cameraId && (
            <section className="panel settings-card detection-summary">
              <div className="section-heading">
                <h2>
                  {cameraId ? `Camera S${cameraId}` : "New camera"} · shared
                  detection
                </h2>
                <span
                  className={`status-pill ${running ? "running" : "stopped"}`}
                >
                  {camera ? camera.status : "Not saved"}
                </span>
              </div>
              <p className="muted">
                Enable or disable this stream. Saving changes updates its
                detection pipeline.
              </p>
              <div className="button-row">
                <button
                  className={`btn small ${running ? "danger-outline" : "success"}`}
                  disabled={!canEdit || camera?.status === "stopping"}
                  onClick={() => control(running ? "stop" : "start")}
                >
                  <Icon name={running ? "stop" : "play"} size={12} />
                  {running ? "Disable" : "Enable"}
                </button>
                <button
                  className="btn small secondary"
                  disabled={!canEdit || camera?.status === "stopping"}
                  onClick={() => control("restart")}
                >
                  ↻ Restart detection
                </button>
                {cameraId && (
                  <Link
                    className="btn small ghost"
                    href={`/cameras/${cameraId}`}
                  >
                    Open live view →
                  </Link>
                )}
              </div>
            </section>
          )}
          <nav className="settings-tabs" aria-label="Camera settings sections">
            {tabs.map((item) => (
              <button
                key={item.id}
                type="button"
                className={tab === item.id ? "active" : ""}
                aria-pressed={tab === item.id}
                onClick={() => setTab(item.id)}
              >
                <Icon name={item.icon} size={14} />
                {item.name}
              </button>
            ))}
          </nav>
          <section className="panel settings-card" hidden={tab !== "camera"}>
            <div className="settings-grid">
              <div className="camera-fields">
                <label className="field">
                  Camera name
                  <input
                    value={name}
                    maxLength={100}
                    onChange={(event) => setName(event.target.value)}
                    placeholder="e.g. Front side gate"
                  />
                </label>
                <label className="field">
                  Location
                  <input
                    value={location}
                    maxLength={200}
                    onChange={(event) => setLocation(event.target.value)}
                    placeholder="e.g. East entrance"
                  />
                </label>
                <label className="field">
                  Camera URI
                  <input
                    className="mono"
                    type="text"
                    autoComplete="off"
                    spellCheck={false}
                    value={source}
                    disabled={busy}
                    onChange={(event) => changeSource(event.target.value)}
                    placeholder="rtsp://camera/stream or /path/to/video.mp4"
                  />
                </label>
                <p className="field-hint">
                  RTSP camera URI or MP4 file on this computer.
                  {camera?.source_has_credentials && !sourceDirty
                    ? " Stored credentials are hidden."
                    : ""}
                </p>
                <div className="button-row">
                  <button
                    className="btn small secondary"
                    disabled={busy || !source.trim()}
                    onClick={() => preview()}
                  >
                    ↗ Test connection
                  </button>
                  {!cameraId && (
                    <select
                      aria-label="Use CCTV sample"
                      value=""
                      disabled={busy}
                      onChange={(event) => {
                        changeSource(event.target.value);
                        if (!name)
                          setName(
                            event.target.value.includes("courtyard")
                              ? "Courtyard drive"
                              : "Interior entry",
                          );
                      }}
                    >
                      <option value="">Use a CCTV sample…</option>
                      <option value="data/entrance.mp4">Interior entry</option>
                      <option value="data/courtyard.mp4">
                        Courtyard drive
                      </option>
                    </select>
                  )}
                </div>
                <label className="field">
                  Remark
                  <textarea
                    rows={3}
                    value={remark}
                    maxLength={2000}
                    onChange={(event) => setRemark(event.target.value)}
                    placeholder="Optional notes about this camera"
                  />
                </label>
              </div>
              <div className="settings-preview">
                {frame ? (
                  <FrameImage frame={frame} />
                ) : (
                  <div className="preview-empty">
                    <Icon name="camera" size={36} />
                    <span>Test the camera connection to load a snapshot.</span>
                  </div>
                )}
                <button
                  className="btn small secondary"
                  disabled={busy || (!source.trim() && !cameraId)}
                  onClick={() => preview()}
                >
                  <Icon name="camera" size={13} />
                  Refresh
                </button>
                <p className="field-hint">
                  {frame
                    ? "Current snapshot from the camera source."
                    : "Camera preview"}
                </p>
              </div>
            </div>
            {!cameraId && (
              <button
                className="btn primary"
                disabled={busy || !source.trim() || !name.trim()}
                onClick={() => (frame ? setTab("zones") : preview(true))}
              >
                Next · Configure zones <Icon name="arrow" size={13} />
              </button>
            )}
          </section>
          <section className="panel settings-card" hidden={tab !== "zones"}>
            {frame ? (
              <ZoneEditor
                frame={frame}
                zones={zones}
                enabledRules={enabledRules}
                onChange={setZones}
                onDraftChange={setDrawing}
                preferredKind={zoneKind}
                selectionRequest={zoneRequest}
              />
            ) : (
              <div className="preview-empty">
                <p>
                  Load a camera snapshot to configure its ROIs, ground ROIs and tripwires.
                </p>
                <button
                  className="btn primary"
                  disabled={busy || !source.trim()}
                  onClick={() => preview()}
                >
                  Load camera snapshot
                </button>
              </div>
            )}
            {!cameraId && (
              <button
                className="btn primary"
                disabled={drawing || busy}
                onClick={() => setTab("events")}
              >
                Next · Select events <Icon name="arrow" size={13} />
              </button>
            )}
          </section>
          <section className="panel settings-card" hidden={tab !== "events"}>
            <div className="event-toolbar">
              <p className="muted">
                Enable events, then expand each event to select its zones and
                adjust its thresholds.
              </p>
              <div className="button-row">
                <button
                  className="btn small ghost"
                  onClick={() =>
                    setExpanded(cameraEvents.map((event) => event.key))
                  }
                >
                  ⌄ Expand all
                </button>
                <button
                  className="btn small ghost"
                  onClick={() => setExpanded([])}
                >
                  ⌃ Collapse all
                </button>
              </div>
            </div>
            <div className="event-grid">
              {cameraEvents.map((event) => {
                const value = settings[event.key] || {};
                const open = expanded.includes(event.key);
                return (
                  <div className="event-card" key={event.key}>
                    <button
                      type="button"
                      className="event-heading"
                      onClick={() =>
                        setExpanded((current) =>
                          current.includes(event.key)
                            ? current.filter((key) => key !== event.key)
                            : [...current, event.key],
                        )
                      }
                      aria-expanded={open}
                    >
                      <span>
                        <Icon name={event.icon} size={13} />
                        {event.label}
                      </span>
                      <Icon name="down" size={13} />
                    </button>
                    <div className="event-options">
                      <label>
                        <input
                          type="checkbox"
                          checked={!!value.enabled}
                          disabled={!event.supported}
                          onChange={(change) => {
                            const enabled = change.target.checked;
                            updateEvent(event.key, {
                              enabled,
                            });
                            if (enabled)
                              setExpanded((current) =>
                                current.includes(event.key)
                                  ? current
                                  : [...current, event.key],
                              );
                          }}
                        />
                        Enable
                      </label>
                      {event.key !== "footfall" &&
                        (["notify", "popup", "ai_analysis"] as const).map(
                          (flag) => (
                            <label
                              key={flag}
                              title="Available in a future release"
                            >
                              <input
                                type="checkbox"
                                disabled
                                checked={!!value[flag]}
                                readOnly
                              />
                              {flag === "ai_analysis"
                                ? "AI Analysis"
                                : flag === "notify"
                                  ? "Notify"
                                  : "Popup"}
                            </label>
                          ),
                        )}
                      {!event.supported && (
                        <small className="muted">Preview</small>
                      )}
                    </div>
                    {open && (
                      <div className="event-parameters">
                        <p className="field-hint">
                          {event.hint ||
                            "Configuration preview. Detection is available in a future release."}
                        </p>
                        {event.key === "collision" && cameraId && (
                          <CollisionStatus cameraId={cameraId} />
                        )}
                        <div className="button-row">
                          {event.threshold !== undefined && (
                            <label className="field">
                              People threshold
                              <input
                                type="number"
                                min={1}
                                max={1000}
                                value={value.threshold ?? event.threshold}
                                onChange={(change) =>
                                  updateEvent(event.key, {
                                    threshold: Math.max(
                                      1,
                                      Math.min(
                                        1000,
                                        Number(change.target.value),
                                      ),
                                    ),
                                  })
                                }
                              />
                            </label>
                          )}
                          {event.duration !== undefined && (
                            <label className="field">
                              Duration (seconds)
                              <input
                                type="number"
                                min={0}
                                max={86400}
                                value={value.duration_seconds ?? event.duration}
                                onChange={(change) =>
                                  updateEvent(event.key, {
                                    duration_seconds: Math.max(
                                      0,
                                      Math.min(
                                        86400,
                                        Number(change.target.value),
                                      ),
                                    ),
                                  })
                                }
                              />
                            </label>
                          )}
                        </div>
                        {event.supported && (
                          <fieldset className="event-zones">
                            <legend>
                              {event.key === "collision" ? "Ground ROIs (road / ground surface only)" : event.key.startsWith("tripwire_")
                                ? "Tripwire polygons"
                                : "Monitoring ROIs"}
                            </legend>
                            {zones.map(
                              (zone, index) =>
                                acceptsRule(zone, event.key) && (
                                  <label key={index}>
                                    <input
                                      type="checkbox"
                                      disabled={!value.enabled}
                                      checked={zone.detection_types.includes(
                                        event.key as Rule,
                                      )}
                                      onChange={(change) =>
                                        assignZone(
                                          index,
                                          event.key as Rule,
                                          change.target.checked,
                                        )
                                      }
                                    />
                                    {zone.name}
                                  </label>
                                ),
                            )}
                            {(event.key === "collision" || !zones.some((zone) =>
                              acceptsRule(zone, event.key),
                            )) && (
                              <button
                                type="button"
                                className="text-button"
                                onClick={() => {
                                  setZoneKind(event.key === "collision" ? "ground_roi" : event.key.startsWith("tripwire_") ? "tripwire" : "roi");
                                  setZoneRequest((current) => current + 1);
                                  setTab("zones");
                                }}
                              >
                                {event.key === "collision" ? "Draw a ground ROI →" : "Add a zone →"}
                              </button>
                            )}
                          </fieldset>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </section>
          <section
            className="panel settings-card"
            hidden={tab !== "notifications"}
          >
            <h2>Notifications</h2>
            <p className="muted">
              Notification delivery is a configuration preview.
            </p>
            <div className="settings-grid">
              <label className="field">
                Telegram destination
                <input disabled placeholder="Not configured" />
              </label>
              <label className="field">
                Notification schedule
                <select disabled>
                  <option>Always</option>
                </select>
              </label>
            </div>
            <label className="check-row">
              <input type="checkbox" disabled />
              Browser popup and sound
            </label>
          </section>
        </>
      )}
    </main>
  );
}
