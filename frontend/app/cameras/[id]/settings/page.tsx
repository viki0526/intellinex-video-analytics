"use client";

import { useParams } from "next/navigation";
import { CameraSettings } from "../../../camera-settings";

export default function CameraSettingsPage() {
  const parameters = useParams<{ id: string }>();
  const cameraId = Number(parameters.id);
  if (!Number.isInteger(cameraId) || cameraId <= 0)
    return (
      <main className="workspace">
        <p role="alert">Camera not found.</p>
      </main>
    );
  return <CameraSettings key={cameraId} cameraId={cameraId} />;
}
