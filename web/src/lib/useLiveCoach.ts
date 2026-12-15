"use client";
// Camera + pose model + live session, as one hook. Detection runs per camera frame
// (requestVideoFrameCallback); drawing runs per display frame (SmoothRenderer); React state
// updates ~8x a second plus immediately when a rep completes, so the UI stays light.

import type { PoseLandmarker } from "@mediapipe/tasks-vision";
import { useCallback, useEffect, useRef, useState } from "react";
import type { Exercise } from "./engine/exercises";
import { LiveSession, type Landmark, type Snapshot } from "./engine/session";
import type { W3 } from "./engine/measures";
import { synthesize } from "./engine/synth";
import { loadLandmarker, type ModelVariant } from "./pose/landmarker";
import { loadSquatModels, squatReader } from "./ml/squat";
import { SmoothRenderer } from "./render";

export type CoachState = "idle" | "loading" | "live";

const UI_MS = 125;
const SLOW_FPS = 14; // below this on the full model, switch to the lite model

interface Frame {
  t?: number; // ms; defaults to now
  lms: Landmark[] | null;
  world?: W3[] | null;
  w: number;
  h: number;
}

export function useLiveCoach(voice: boolean) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [state, setState] = useState<CoachState>("idle");
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [snap, setSnap] = useState<Snapshot | null>(null);

  const session = useRef<LiveSession | null>(null);
  const renderer = useRef<SmoothRenderer | null>(null);
  const model = useRef<{ lm: PoseLandmarker; variant: ModelVariant } | null>(null);
  const stopFn = useRef<() => void>(() => {});
  const voiceRef = useRef(voice);
  const lastSpokenRep = useRef(0);

  useEffect(() => {
    voiceRef.current = voice;
    if (!voice && typeof window !== "undefined" && "speechSynthesis" in window) window.speechSynthesis.cancel();
  }, [voice]);

  /** Voice: one short line per finished rep, never more. If it's still talking, the new line is
   *  skipped rather than queued or cut in, so it can't talk over itself or fall behind. */
  const speakRep = useCallback((snap: Snapshot) => {
    const r = snap.reps[snap.reps.length - 1];
    if (!r || r.index === lastSpokenRep.current) return;
    lastSpokenRep.current = r.index;
    if (!voiceRef.current || !("speechSynthesis" in window)) return;
    const synth = window.speechSynthesis;
    if (synth.speaking || synth.pending) return;
    let line: string;
    if (r.score === null) return; // not scored: the screen explains why; no need to say it
    if (r.perfect) line = "Perfect rep.";
    else if (r.score >= 85) line = `${r.score}. Good rep.`;
    else {
      const fb = snap.cues.find((c) => c.id === "fb")?.text ?? "";
      const tip = fb.split(" — ").slice(1).join(", ").split(/[.;]/)[0];
      line = tip ? `${r.score}. ${tip}.` : `${r.score}.`;
    }
    const u = new SpeechSynthesisUtterance(line);
    u.rate = 1.05;
    synth.speak(u);
  }, []);

  const stop = useCallback((): Snapshot | null => {
    stopFn.current();
    stopFn.current = () => {};
    renderer.current?.stop();
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    const s = session.current?.snapshot() ?? null;
    setState("idle");
    return s;
  }, []);

  // release camera and model when the component goes away (or its route is hidden)
  useEffect(
    () => () => {
      stopFn.current();
      renderer.current?.stop();
      model.current?.lm.close();
      model.current = null;
    },
    [],
  );

  /** Shared loop: feed frames to the session, the renderer and (throttled) React. */
  const run = useCallback(
    (next: (t: number) => Frame[] | Frame | null, schedule: (cb: () => void) => () => void, onFps?: (fps: number) => void) => {
      const s = session.current!;
      let lastUi = 0;
      let lastReps = 0;
      let alive = true;
      let cancel = () => {};
      const tick = () => {
        if (!alive) return;
        const t = performance.now();
        const got = next(t);
        const frames = !got ? [] : Array.isArray(got) ? got : [got];
        for (const f of frames) s.push(f.t ?? t, f.lms, f.w, f.h, f.world);
        if (frames.length) renderer.current?.set(s.overlay());
        const repsNow = s.repCount;
        if (t - lastUi > UI_MS || repsNow !== lastReps) {
          lastUi = t;
          lastReps = repsNow;
          const snap = s.snapshot();
          setSnap(snap);
          onFps?.(snap.fps);
          speakRep(snap);
        }
        cancel = schedule(tick);
      };
      cancel = schedule(tick);
      return () => {
        alive = false;
        cancel();
      };
    },
    [speakRep],
  );

  const start = useCallback(
    /** demo = a synthetic lifter variant (squat | squat-front | pushup, +nofeet/+messy) instead of the camera */
    async (ex: Exercise, strict: boolean, demo: string | null = null, personal = false) => {
      setError("");
      setNotice("");
      setSnap(null);
      const sess = new LiveSession(ex, { strict });
      session.current = sess;
      if (ex.id === "squat") {
        // the learned model is a bonus layer: if it fails to load, the rules still run
        loadSquatModels().then((m) => sess.setReader(squatReader(m, personal))).catch(() => setNotice("Learned model unavailable — rule checks only"));
      }
      lastSpokenRep.current = 0;
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      const canvas = canvasRef.current!;
      renderer.current?.stop();
      renderer.current = new SmoothRenderer(canvas, () => !demo);
      renderer.current.start();

      if (demo) {
        const view = demo.includes("front") ? "front" : "side";
        const push = demo.startsWith("pushup");
        const fault = push ? { sag: 0.12 } : view === "front" ? { valgus: 0.09 } : { depth: 98, lean: 24 };
        const { w, h, frames } = synthesize({
          exercise: push ? "pushup" : "squat", view, noisePx: demo.includes("messy") ? 3 : 1.5,
          hideFeet: demo.includes("nofeet"), visRange: demo.includes("messy") ? [0.35, 0.7] : undefined,
          reps: [{}, {}, {}, {}, fault, fault, fault, { ...fault, heel: view === "side" && !push ? 12 : 0 }],
        });
        const t0 = performance.now();
        let lastI = -1;
        setState("live");
        stopFn.current = run(
          (t) => {
            // feed every synthetic frame with its own timestamp, even if the display is throttled
            const i = Math.min(frames.length - 1, Math.floor(((t - t0) / 1000) * 30));
            const out: Frame[] = [];
            for (let k = lastI + 1; k <= i; k++) out.push({ t: t0 + (k * 1000) / 30, lms: frames[k].lms, world: frames[k].world, w, h });
            lastI = Math.max(lastI, i);
            return out;
          },
          (cb) => {
            const id = requestAnimationFrame(cb);
            return () => cancelAnimationFrame(id);
          },
        );
        return;
      }

      setState("loading");
      let stream: MediaStream | null = null;
      const loading = model.current
        ? Promise.resolve(model.current)
        : loadLandmarker(setStatus, "full").then((lm) => (model.current = { lm, variant: "full" }));
      loading.catch(() => {});
      try {
        setStatus("Starting camera…");
        if (!navigator.mediaDevices?.getUserMedia)
          throw new Error("This browser can't access a camera here — use Chrome, Edge, Safari or Firefox over https or localhost.");
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
          audio: false,
        });
        const video = videoRef.current!;
        video.srcObject = stream;
        await video.play();
        setStatus("Loading pose model…");
        await loading;
      } catch (e) {
        stream?.getTracks().forEach((t) => t.stop());
        renderer.current?.stop();
        const name = (e as DOMException)?.name;
        setError(
          name === "NotAllowedError" ? "Camera permission was denied. Allow camera access for this site in your browser settings, then try again."
            : name === "NotFoundError" ? "No camera was found. Connect a webcam and try again."
            : name === "NotReadableError" ? "The camera is in use by another app. Close it and try again."
            : `Could not start: ${(e as Error)?.message ?? e}`,
        );
        setState("idle");
        return;
      }

      const video = videoRef.current!;
      let lastTs = -1;
      let slowSince = 0;
      let switching = false;
      setState("live");
      const stopLoop = run(
        (t) => {
          if (video.readyState < 2 || !video.videoWidth || !model.current) return null;
          const ts = Math.max(t, lastTs + 1);
          lastTs = ts;
          const res = model.current.lm.detectForVideo(video, ts);
          return {
            lms: (res.landmarks?.[0] as Landmark[] | undefined) ?? null,
            world: (res.worldLandmarks?.[0] as W3[] | undefined) ?? null,
            w: video.videoWidth,
            h: video.videoHeight,
          };
        },
        (cb) => {
          if ("requestVideoFrameCallback" in video) {
            const id = video.requestVideoFrameCallback(() => cb());
            return () => video.cancelVideoFrameCallback(id);
          }
          const id = requestAnimationFrame(cb);
          return () => cancelAnimationFrame(id);
        },
        (fps) => {
          // Phase 6 (performance): a slow device gets the lite model instead of a choppy coach
          if (switching || model.current?.variant !== "full" || !(fps > 0)) return;
          const now = performance.now();
          if (fps >= SLOW_FPS) slowSince = 0;
          else if (!slowSince) slowSince = now;
          else if (now - slowSince > 3000) {
            switching = true;
            loadLandmarker(undefined, "lite").then((lm) => {
              model.current?.lm.close();
              model.current = { lm, variant: "lite" };
              setNotice(`Tracking was running at ${Math.round(fps)} fps — switched to the faster pose model for smoother feedback.`);
            }).catch(() => {});
          }
        },
      );
      stopFn.current = () => {
        stopLoop();
        stream?.getTracks().forEach((t) => t.stop());
        if (videoRef.current) videoRef.current.srcObject = null;
      };
    },
    [run],
  );

  return { videoRef, canvasRef, state, status, error, notice, snap, start, stop };
}
