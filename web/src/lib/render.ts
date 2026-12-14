// Smooth skeleton rendering. Pose detection runs at the camera's rate (often 15-30 fps); the
// skeleton is redrawn every display frame (60+ fps), easing toward the latest detection. Small
// jitter is absorbed and motion looks continuous instead of stepping from frame to frame.
import { drawOverlay } from "./draw";
import type { Overlay } from "./engine/session";

const TAU = 0.045; // s: time constant of the easing; low enough to add no visible lag
const SNAP_FRAC = 0.2; // jumps larger than this fraction of the frame snap instead of easing

export class SmoothRenderer {
  private shown: Float64Array | null = null;
  private target: Overlay | null = null;
  private raf = 0;
  private last = 0;

  constructor(private canvas: HTMLCanvasElement, private mirrored: () => boolean) {}

  set(o: Overlay) {
    this.target = o;
  }

  start() {
    const tick = (now: number) => {
      this.raf = requestAnimationFrame(tick);
      const dt = this.last ? Math.min(0.1, (now - this.last) / 1000) : 1 / 60;
      this.last = now;
      const o = this.target;
      const ctx = this.canvas.getContext("2d");
      if (!o || !ctx) return;
      if (!o.xy) {
        this.shown = null;
        drawOverlay(ctx, o, this.mirrored());
        return;
      }
      if (!this.shown) this.shown = Float64Array.from(o.xy);
      const a = 1 - Math.exp(-dt / TAU);
      const lim = SNAP_FRAC * o.h;
      for (let i = 0; i < o.xy.length; i++) {
        const t = o.xy[i], s = this.shown[i];
        this.shown[i] = !Number.isFinite(s) || !Number.isFinite(t) || Math.abs(t - s) > lim ? t : s + (t - s) * a;
      }
      drawOverlay(ctx, { ...o, xy: this.shown }, this.mirrored());
    };
    this.raf = requestAnimationFrame(tick);
  }

  stop() {
    cancelAnimationFrame(this.raf);
    this.shown = null;
    this.target = null;
    this.last = 0;
    const ctx = this.canvas.getContext("2d");
    ctx?.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }
}
