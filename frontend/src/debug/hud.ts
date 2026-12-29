// Live debug HUD for judging lip-sync quality (HANDOFF open item 4):
// audio-clock playhead, face-buffer delta, and the top blendshape weights
// currently driving the avatar. Updated at ~10 Hz straight from the render
// loop via direct DOM writes — no React re-renders per frame.

import { ARKIT_SHAPES } from "../avatar/arkitShapes";

const TOP_N = 5;
const MIN_WEIGHT = 0.03;   // below this a shape isn't worth a HUD row
const UPDATE_MS = 100;     // throttle

export interface FaceHud {
  el: HTMLElement;
  /** Call every render frame; internally throttled. */
  update(tMs: number, frames: number, lastFrameMs: number | null,
         weights: number[] | null, bodyPhase?: string, headPhase?: string): void;
}

function bar(w: number): string {
  return "█".repeat(Math.max(1, Math.round(w * 16)));
}

export function createFaceHud(): FaceHud {
  const el = document.createElement("div");
  el.className = "face-hud";
  const clock = document.createElement("div");
  clock.className = "face-hud-clock";
  const body = document.createElement("div");
  body.style.cssText = "margin:2px 0;font-weight:600;";
  const head = document.createElement("div");
  head.style.cssText = "margin:1px 0;font-weight:600;color:#7ec8e3;";
  const list = document.createElement("pre");
  el.append(clock, body, head, list);

  let lastUpdate = 0;

  const update = (tMs: number, frames: number, lastFrameMs: number | null,
                  weights: number[] | null, bodyPhase?: string, headPhase?: string) => {
    const now = performance.now();
    if (now - lastUpdate < UPDATE_MS) return;
    lastUpdate = now;

    body.textContent = bodyPhase ? `body: ${bodyPhase}` : "";
    head.textContent = headPhase ? `head: ${headPhase}` : "";
    if (tMs < 0) {
      clock.textContent = "idle — no utterance playing";
      list.textContent = "";
      return;
    }
    const delta = lastFrameMs !== null ? tMs - lastFrameMs : Number.NaN;
    clock.textContent =
      `t ${tMs.toFixed(0).padStart(5)} ms · ${frames} frames buffered · ` +
      `Δ ${Number.isFinite(delta) ? `${delta >= 0 ? "+" : ""}${delta.toFixed(0)}` : "--"} ms`;

    if (!weights) {
      list.textContent = "(no face frames yet)";
      return;
    }
    const rows = weights
      .map((w, i) => [i, w] as const)
      .filter(([, w]) => w >= MIN_WEIGHT)
      .sort((a, b) => b[1] - a[1])
      .slice(0, TOP_N);
    list.textContent = rows.length
      ? rows.map(([i, w]) =>
          `${ARKIT_SHAPES[i].padEnd(18)} ${w.toFixed(2)} ${bar(w)}`).join("\n")
      : "(neutral)";
  };

  return { el, update };
}
