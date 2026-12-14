// Copy the MediaPipe Tasks wasm runtime into public/ so the app never loads code from a CDN.
import { cpSync, mkdirSync } from "node:fs";
const src = new URL("../node_modules/@mediapipe/tasks-vision/wasm/", import.meta.url);
const dst = new URL("../public/mediapipe/wasm/", import.meta.url);
mkdirSync(dst, { recursive: true });
cpSync(src, dst, { recursive: true });
console.log("copied MediaPipe wasm to public/mediapipe/wasm");
