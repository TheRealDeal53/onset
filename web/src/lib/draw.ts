import type { Overlay } from "./engine/session";
import { KP, SKELETON, type KpName } from "./engine/schema";

export const C = { good: "#0aac23", warn: "#fbb315", bad: "#dc3c3d", line: "rgba(255,255,255,0.85)", dim: "rgba(255,255,255,0.35)" };

/** Draw the tracked skeleton; joints behind an active correction glow red, good ones green. */
export function drawOverlay(ctx: CanvasRenderingContext2D, o: Overlay, mirrored = false) {
  const { w, h } = o;
  if (ctx.canvas.width !== w || ctx.canvas.height !== h) {
    ctx.canvas.width = w;
    ctx.canvas.height = h;
  }
  ctx.clearRect(0, 0, w, h);
  if (!o.xy || !o.score) return;
  const u = Math.max(2, h / 260);
  const P = (n: KpName) => [o.xy![2 * KP[n]], o.xy![2 * KP[n] + 1], o.score![KP[n]]] as const;
  ctx.lineCap = "round";
  for (const [a, b] of SKELETON) {
    const [ax, ay, as] = P(a);
    const [bx, by, bs] = P(b);
    if (!(as > 0.3 && bs > 0.3)) continue;
    const hot = o.bad.has(a) && o.bad.has(b);
    ctx.strokeStyle = hot ? C.bad : o.ok ? C.line : C.dim;
    ctx.lineWidth = hot ? 1.8 * u : 1.1 * u;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  }
  for (const n of Object.keys(KP) as KpName[]) {
    if (n === "Nose" || n.endsWith("Eye") || n.endsWith("Ear") || n === "Head") continue;
    const [x, y, s] = P(n);
    if (!(s > 0.3)) continue;
    const bad = o.bad.has(n), good = o.good.has(n);
    if (bad || good) {
      ctx.fillStyle = bad ? "rgba(220,60,61,0.28)" : "rgba(10,172,35,0.28)";
      ctx.beginPath();
      ctx.arc(x, y, 5 * u, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = bad ? C.bad : good ? C.good : o.ok ? "#ffffff" : C.dim;
    ctx.beginPath();
    ctx.arc(x, y, (bad || good ? 2.2 : 1.6) * u, 0, Math.PI * 2);
    ctx.fill();
  }
  // live readings next to the joints they describe (text un-mirrored when the video is a selfie view)
  const fs = Math.round(Math.max(12, h / 42));
  ctx.font = `600 ${fs}px ui-sans-serif, system-ui, sans-serif`;
  ctx.textBaseline = "middle";
  const placed: number[] = [];
  for (const l of o.labels) {
    const [x, y, s] = P(l.at);
    if (!(s > 0.3)) continue;
    const tw = ctx.measureText(l.text).width;
    const pad = fs * 0.45;
    let ly = y;
    while (placed.some((p) => Math.abs(p - ly) < fs * 1.7)) ly += fs * 1.8; // avoid stacking
    placed.push(ly);
    const dx = fs * 1.2;
    ctx.save();
    ctx.translate(x, ly);
    if (mirrored) ctx.scale(-1, 1);
    const bx = mirrored ? -dx - tw - 2 * pad : dx;
    ctx.fillStyle = "rgba(0,0,0,0.72)";
    ctx.beginPath();
    ctx.roundRect(bx, -fs * 0.8, tw + 2 * pad, fs * 1.6, fs * 0.4);
    ctx.fill();
    ctx.fillStyle = l.status === "fault" ? C.bad : l.status === "warn" ? C.warn : l.status === "good" ? "#53c556" : "rgba(255,255,255,0.6)";
    ctx.fillRect(bx, -fs * 0.8, Math.max(3, fs * 0.22), fs * 1.6);
    ctx.fillStyle = "#fff";
    ctx.fillText(l.text, bx + pad + fs * 0.15, 0);
    ctx.restore();
  }
}
