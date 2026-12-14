// Browser pose model: MediaPipe Pose Landmarker (Apache-2.0), served from this app's own
// /public folder. Frames are processed on-device; no video leaves the browser.
import type { PoseLandmarker } from "@mediapipe/tasks-vision";

export type ModelVariant = "full" | "lite";

// "" locally; "/onset" when hosted on GitHub Pages under the repo's path
const BASE = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

export async function loadLandmarker(onStatus?: (s: string) => void, variant: ModelVariant = "full"): Promise<PoseLandmarker> {
  const { FilesetResolver, PoseLandmarker } = await import("@mediapipe/tasks-vision");
  onStatus?.("Loading pose model…");
  const vision = await FilesetResolver.forVisionTasks(`${BASE}/mediapipe/wasm`);
  const opts = (delegate: "GPU" | "CPU") => ({
    baseOptions: { modelAssetPath: `${BASE}/models/pose_landmarker_${variant}.task`, delegate },
    runningMode: "VIDEO" as const,
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  try {
    return await PoseLandmarker.createFromOptions(vision, opts("GPU"));
  } catch {
    onStatus?.("GPU unavailable — using CPU (slower)…");
    return await PoseLandmarker.createFromOptions(vision, opts("CPU"));
  }
}
