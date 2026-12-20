import { useEffect, useRef, useState } from "react";
import { Caption, Segmented, StableText, card, divider, quietButton, usePlayInView } from "./ui";

// The four passes of the method on a toy image of 24 x 10 pixels, animated: a brick wall with a
// foreground block in front of it, warped one eye to the right. The block is tilted in depth, so
// its disparity drops by one pixel across it and the warp opens a one-pixel crack in it; beside it
// a disocclusion opens, and a column at the image border has no source pixel. Each pass is drawn
// from the same data the next pass starts from, so the steps can be played in order or picked.

const W = 24;
const H = 10;
const MAGENTA = "#ff00ff";

type Px = { color: [number, number, number]; depth: number; disparity: number };

// The source (left eye): wall at depth 0.85 with disparity 1, block at depth 0.3-0.4 with
// disparity 4 on its near half and 3 on its far half.
function sourcePixel(x: number, y: number): Px {
  if (x >= 9 && x <= 14 && y >= 2 && y <= 8) {
    const f = (x - 9) / 5;
    const shade = 0.95 - 0.25 * f - 0.04 * ((x + y) & 1);
    return { color: [0.25 * shade, 0.62 * shade, 0.98 * shade], depth: 0.3 + 0.1 * f, disparity: x <= 11 ? 4 : 3 };
  }
  const brick = ((x + (y & 1 ? 1 : 0)) >> 1) & 1;
  const mortar = y % 3 === 2 ? 0.82 : 1;
  const v = (brick ? 0.86 : 0.74) * mortar;
  return { color: [0.78 * v, 0.5 * v, 0.34 * v], depth: 0.85, disparity: 1 };
}
const SOURCE: Px[] = Array.from({ length: W * H }, (_, k) => sourcePixel(k % W, Math.floor(k / W)));

// Target cell after a pass: its depth (or depth guide), whether it is still a hole, its color.
type Cell = { depth: number | null; hole: boolean; color: [number, number, number] | null; crack?: boolean };

// 1. Forward depth projection: every source pixel moves left by its disparity and keeps the
// nearest depth per target pixel (the atomic minimum of the paper); no color moves.
const FORWARD: Cell[] = (() => {
  const out: Cell[] = Array.from({ length: W * H }, () => ({ depth: null, hole: true, color: null }));
  SOURCE.forEach((p, k) => {
    const x = k % W, y = Math.floor(k / W), tx = x - p.disparity;
    if (tx < 0) return;
    const c = out[y * W + tx];
    if (c.depth === null || p.depth < c.depth) { c.depth = p.depth; c.hole = false; }
  });
  return out;
})();

// 2. Scanline depth filling: a one-pixel gap between two covered pixels is closed with their
// depth; every remaining hole takes the depth of the background next to it as a guide.
const FILLED: Cell[] = (() => {
  const out = FORWARD.map((c) => ({ ...c }));
  for (let y = 0; y < H; y++) {
    const row = (x: number) => out[y * W + x];
    for (let x = 1; x < W - 1; x++) {
      const l = FORWARD[y * W + x - 1], r = FORWARD[y * W + x + 1];
      if (FORWARD[y * W + x].hole && !l.hole && !r.hole) {
        row(x).depth = Math.max(l.depth!, r.depth!);
        row(x).hole = false;
        row(x).crack = true;
      }
    }
    for (let x = 0; x < W; x++) {
      if (!row(x).hole) continue;
      let guide = 0;
      for (let dx = 1; dx < W; dx++) {
        for (const nx of [x - dx, x + dx]) if (nx >= 0 && nx < W && !FORWARD[y * W + nx].hole) guide = Math.max(guide, FORWARD[y * W + nx].depth!);
        if (guide) break;
      }
      row(x).depth = guide || 0.85;
    }
  }
  return out;
})();

// 3. Backward color reconstruction: each covered target pixel looks up the source pixel its depth
// points to and takes its color when the depths agree; holes stay without color.
const disparityOf = (depth: number) => (depth > 0.6 ? 1 : depth > 0.35 ? 3 : 4);
const sourceOf = (k: number) => {
  const x = k % W, y = Math.floor(k / W);
  return { sx: Math.min(W - 1, x + disparityOf(FILLED[k].depth!)), sy: y };
};
const BACKWARD: Cell[] = FILLED.map((c, k) => {
  if (c.hole) return { ...c };
  const { sx, sy } = sourceOf(k);
  return { ...c, color: SOURCE[sy * W + sx].color };
});

// 4. Depth-aware pull-push: coarser levels average 2 x 2 pixels, only those near the farthest
// depth of the footprint, so the block does not bleed into the hole; the holes then take the
// color of the coarser level, level by level back down.
type Level = { w: number; h: number; cells: Cell[] };
const LEVELS: { pull: Level[]; push: Level[] } = (() => {
  const pull: Level[] = [{ w: W, h: H, cells: BACKWARD }];
  while (pull[pull.length - 1].w > 1 || pull[pull.length - 1].h > 1) {
    const f = pull[pull.length - 1];
    const w = Math.max(1, f.w >> 1), h = Math.max(1, f.h >> 1);
    const cells: Cell[] = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const fp: Cell[] = [];
        for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) fp.push(f.cells[Math.min(f.h - 1, 2 * y + j) * f.w + Math.min(f.w - 1, 2 * x + i)]);
        const far = Math.max(...fp.map((c) => c.depth ?? 0));
        const use = fp.filter((c) => !c.hole && c.color && (c.depth ?? 0) >= far - 0.1);
        cells.push(use.length
          ? { depth: far, hole: false, color: [0, 1, 2].map((ch) => use.reduce((s, c) => s + c.color![ch], 0) / use.length) as [number, number, number] }
          : { depth: far, hole: true, color: null });
      }
    }
    pull.push({ w, h, cells });
  }
  const push: Level[] = [];
  push[pull.length - 1] = pull[pull.length - 1];
  for (let l = pull.length - 2; l >= 0; l--) {
    const f = pull[l], c = push[l + 1];
    push[l] = {
      w: f.w, h: f.h,
      cells: f.cells.map((cell, k) => {
        if (!cell.hole) return cell;
        const x = k % f.w, y = Math.floor(k / f.w);
        const parent = c.cells[Math.min(c.h - 1, y >> 1) * c.w + Math.min(c.w - 1, x >> 1)];
        return { ...cell, hole: parent.hole, color: parent.color };
      }),
    };
  }
  return { pull, push };
})();

// The 2 x 2 footprint of texel (x, y) of level l + 1 in level l, as the pull reads it (clamped at
// the edges, so a last odd row or column is not read).
const footprint = (l: number, x: number, y: number) => {
  const f = LEVELS.pull[l];
  const ks: number[] = [];
  for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) ks.push(Math.min(f.h - 1, 2 * y + j) * f.w + Math.min(f.w - 1, 2 * x + i));
  return [...new Set(ks)];
};
// One texel per level to show the correspondence with: for pull, a texel whose footprint the depth
// test splits (a near sample left out) or that mixes holes and color; for push, a hole that gets
// its color from the level above.
const EXAMPLE = (() => {
  const pull: number[] = [0], push: number[] = [];
  for (let l = 1; l < LEVELS.pull.length; l++) {
    const lv = LEVELS.pull[l];
    let best = 0, score = -1;
    lv.cells.forEach((_, k) => {
      const fp = footprint(l - 1, k % lv.w, Math.floor(k / lv.w)).map((i) => LEVELS.pull[l - 1].cells[i]);
      const colored = fp.filter((c) => !c.hole && c.color);
      const far = Math.max(...fp.map((c) => c.depth ?? 0));
      const sc = colored.some((c) => (c.depth ?? 0) < far - 0.1) ? 3 : colored.length && colored.length < fp.length ? 2 : 0;
      if (sc > score) { score = sc; best = k; }
    });
    pull[l] = best;
  }
  for (let l = 0; l < LEVELS.pull.length - 1; l++) {
    const before = LEVELS.pull[l].cells, after = LEVELS.push[l].cells;
    const holes = before.map((c, k) => (c.hole && !after[k].hole ? k : -1)).filter((k) => k >= 0);
    push[l] = holes.length ? holes[Math.floor(holes.length / 2)] : 0;
  }
  return { pull, push };
})();
const AMBER = "#f59e0b";

const STEPS = [
  { key: "forward", label: "1 · Forward pass", text: "Each source pixel is projected into the target view, shifted by its disparity, which is larger for nearer pixels; only its depth is written, and where several pixels map to one target pixel, an atomic minimum keeps the nearest. The slanted block is magnified, leaving single-pixel coverage gaps, and the wall behind it is disoccluded (magenta)." },
  { key: "fill", label: "2 · Depth filling pass", text: "Each scanline is traversed: single-pixel coverage gaps between valid pixels are closed, and every remaining hole receives the depth of the adjacent background as its depth guide for the inpainting (magenta-tinted)." },
  { key: "backward", label: "3 · Backward pass", text: "Each target pixel is back-projected into the source view with its depth, and its color is reconstructed from the source samples whose depths agree. Disoccluded pixels have no corresponding source pixel and remain holes (magenta)." },
  { key: "pullpush", label: "4 · Pull–push inpainting", text: "PULL halves the resolution level by level, aggregating only the samples close to the farthest depth of each 2 × 2 footprint (one footprint is marked in amber), so that the foreground block does not bleed into the holes. PUSH then fills each hole from the coarser level, from coarse to fine." },
] as const;
type StepKey = (typeof STEPS)[number]["key"];

const DURATION = 2800; // ms of motion per step
const HOLD = 1400;     // ms on the end state before the next step
// Pull-push takes one beat per level: pull up, a pause at the top, push down to the image.
const BEAT = 1200;
const PULL_PUSH_BEATS = 2 * LEVELS.pull.length - 1;
const stepDuration = (step: number) => (STEPS[step].key === "pullpush" ? BEAT * PULL_PUSH_BEATS : DURATION);

// Canvas layout in CSS pixels: the source above, the pyramid beside it, the target below.
const CELL = 26, MINI = 8, TOP = 18, TARGET_Y = 128, WIDTH = W * CELL, HEIGHT = TARGET_Y + H * CELL + 2;

const rgb = (c: [number, number, number], a = 1) => `rgba(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)},${a})`;
const depthGray = (d: number): [number, number, number] => { const v = 0.95 - (d - 0.25) * 1.1; return [v, v, v]; };
const mix = (a: [number, number, number], b: [number, number, number], t: number): [number, number, number] => [0, 1, 2].map((i) => a[i] * (1 - t) + b[i] * t) as [number, number, number];
const ease = (t: number) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
const clamp01 = (t: number) => Math.min(1, Math.max(0, t));
const MAGENTA_RGB: [number, number, number] = [1, 0, 1];

function draw(ctx: CanvasRenderingContext2D, step: number, t: number, ink: string) {
  ctx.clearRect(0, 0, WIDTH, HEIGHT);
  ctx.font = "600 10px ui-sans-serif, system-ui, sans-serif";
  ctx.fillStyle = ink;
  ctx.fillText("SOURCE · LEFT EYE", 0, 11);
  ctx.fillText("TARGET · RIGHT EYE", 0, TARGET_Y - 7);

  // Source image, small.
  SOURCE.forEach((p, k) => {
    ctx.fillStyle = rgb(step === 0 ? depthGray(p.depth) : p.color);
    ctx.fillRect((k % W) * MINI, TOP + Math.floor(k / W) * MINI, MINI - 1, MINI - 1);
  });

  const cell = (x: number, y: number, inset = 1) => ctx.fillRect(x * CELL + inset, TARGET_Y + y * CELL + inset, CELL - 2 * inset, CELL - 2 * inset);
  const outline = (x: number, y: number, color: string) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(x * CELL + 2, TARGET_Y + y * CELL + 2, CELL - 4, CELL - 4);
  };
  // Empty target grid.
  ctx.fillStyle = "rgba(127,127,127,0.12)";
  for (let k = 0; k < W * H; k++) cell(k % W, Math.floor(k / W));

  const stateCell = (c: Cell, colored: boolean): string => {
    if (colored && c.color && !c.hole) return rgb(c.color);
    if (c.hole) return rgb(c.depth !== null && step > 0 ? mix(depthGray(c.depth), MAGENTA_RGB, 0.55) : MAGENTA_RGB);
    return rgb(depthGray(c.depth!));
  };

  if (step === 0) {
    // Pixels in flight, far ones first so that near ones cover them.
    const e = ease(clamp01(t / 0.8));
    const order = SOURCE.map((p, k) => ({ p, k })).sort((a, b) => b.p.depth - a.p.depth);
    for (const { p, k } of order) {
      const x = k % W, y = Math.floor(k / W), tx = x - p.disparity * e;
      if (tx < -1) continue;
      ctx.fillStyle = rgb(depthGray(p.depth));
      ctx.fillRect(tx * CELL + 1, TARGET_Y + y * CELL + 1, CELL - 2, CELL - 2);
    }
    // Pixels past the left border leave the image.
    ctx.clearRect(-CELL, TARGET_Y, CELL, H * CELL);
    const a = clamp01((t - 0.75) / 0.2);
    FORWARD.forEach((c, k) => { if (c.hole && a > 0) { ctx.fillStyle = rgb(MAGENTA_RGB, a); cell(k % W, Math.floor(k / W)); } });
    return;
  }

  if (step === 1) {
    const row = t * (H + 1);
    FILLED.forEach((c, k) => {
      const y = Math.floor(k / W);
      ctx.fillStyle = y < row - 1 ? stateCell(c, false) : stateCell(FORWARD[k], false);
      cell(k % W, y);
      if (y < row - 1 && c.crack) outline(k % W, y, "#3b82f6");
    });
    if (row < H + 1) {
      ctx.fillStyle = "rgba(59,130,246,0.35)";
      ctx.fillRect(0, TARGET_Y + Math.min(H - 1, Math.floor(row)) * CELL, WIDTH, 3);
    }
    return;
  }

  if (step === 2) {
    const col = t * (W + 2);
    BACKWARD.forEach((c, k) => {
      const x = k % W, y = Math.floor(k / W);
      ctx.fillStyle = x < col - 1 ? stateCell(c, true) : stateCell(FILLED[k], false);
      cell(x, y);
    });
    // The lookups of the column being reconstructed.
    const x = Math.floor(col - 1);
    if (x >= 0 && x < W) {
      ctx.strokeStyle = "rgba(59,130,246,0.7)";
      ctx.lineWidth = 1;
      for (let y = 0; y < H; y++) {
        const k = y * W + x;
        if (FILLED[k].hole) continue;
        const { sx, sy } = sourceOf(k);
        ctx.beginPath();
        ctx.moveTo(x * CELL + CELL / 2, TARGET_Y + y * CELL + CELL / 2);
        ctx.lineTo(sx * MINI + MINI / 2, TOP + sy * MINI + MINI / 2);
        ctx.stroke();
      }
    }
    return;
  }

  // Step 4, one beat per level: pull builds the levels one by one, a pause at the top, then push
  // fills the holes of each level from the one above, down to the image itself. The level being
  // computed is outlined, the level it reads from dashed.
  const levels = LEVELS.pull.length;
  const b = Math.min(t * PULL_PUSH_BEATS, PULL_PUSH_BEATS - 1e-6);
  const beat = Math.floor(b);
  const p = ease(clamp01((b - beat) / 0.6)); // the change takes 60 % of the beat, then holds
  const pullBeats = levels - 1, pushStart = levels;
  // Per level: how far it has appeared (pull) and how far its holes are filled (push).
  const appear = (l: number) => (l === 0 ? 1 : beat >= pullBeats ? 1 : l <= beat ? 1 : l === beat + 1 ? p : 0);
  const pushLevel = beat >= pushStart ? levels - 2 - (beat - pushStart) : levels; // the level push works on
  const filled = (l: number) => (l === levels - 1 ? 1 : beat < pushStart ? 0 : l > pushLevel ? 1 : l === pushLevel ? p : 0);
  const current = beat < pullBeats ? beat + 1 : beat < pushStart ? levels - 1 : pushLevel;
  const from = beat < pullBeats ? current - 1 : beat < pushStart ? -1 : current + 1;

  const px = W * MINI + 28;
  ctx.fillStyle = ink;
  const size = (l: number) => `${LEVELS.pull[l].w} × ${LEVELS.pull[l].h}`;
  ctx.fillText(
    beat < pullBeats ? `PULL · LEVEL ${current} (${size(current)}) FROM LEVEL ${from}`
      : beat < pushStart ? `PULL DONE · TOP LEVEL ${levels - 1} (1 × 1)`
      : current > 0 ? `PUSH · HOLES OF LEVEL ${current} FROM LEVEL ${from}`
      : "PUSH · HOLES OF THE IMAGE FROM LEVEL 1",
    px, 11);

  const holeColor = (c: Cell): [number, number, number] => (c.hole || !c.color ? MAGENTA_RGB : c.color);
  const rects: { x: number; y: number; w: number; h: number; s: number }[] = [{ x: 0, y: TARGET_Y, w: W * CELL, h: H * CELL, s: CELL }];
  let ox = px;
  for (let l = 1; l < levels; l++) {
    const pl = LEVELS.pull[l], ql = LEVELS.push[l];
    // Texels grow by 1.4 per level, so that every level stays readable and the row fits.
    const sz = Math.min(Math.round(12 * 1.4 ** (l - 1)), Math.floor((TARGET_Y - TOP - 24) / pl.h));
    rects[l] = { x: ox, y: TOP, w: pl.w * sz, h: pl.h * sz, s: sz };
    const a = appear(l), f = filled(l);
    if (a > 0) {
      pl.cells.forEach((c, k) => {
        ctx.fillStyle = rgb(mix(holeColor(c), holeColor(ql.cells[k]), f), a);
        ctx.fillRect(ox + (k % pl.w) * sz, TOP + Math.floor(k / pl.w) * sz, sz - 1, sz - 1);
      });
    }
    ox += pl.w * sz + 12;
  }
  const fill = filled(0);
  BACKWARD.forEach((c, k) => {
    const x = k % W, y = Math.floor(k / W);
    if (c.hole) {
      const final = LEVELS.push[0].cells[k].color ?? MAGENTA_RGB;
      ctx.fillStyle = rgb(mix(mix(depthGray(c.depth!), MAGENTA_RGB, 0.55), final, fill));
    } else ctx.fillStyle = rgb(c.color!);
    cell(x, y);
  });

  const frame = (l: number, dashed: boolean) => {
    const r = rects[l];
    ctx.strokeStyle = ink;
    ctx.lineWidth = dashed ? 1 : 2;
    ctx.setLineDash(dashed ? [3, 3] : []);
    ctx.strokeRect(r.x - 3, r.y - 3, r.w + 5, r.h + 5);
    ctx.setLineDash([]);
  };
  if (from >= 0) frame(from, true);
  frame(current, false);

  // The 2 x 2 correspondence between the two levels: the finer level divided into its 2 x 2
  // blocks, and one example texel linked to what it is computed from.
  if (from < 0) return;
  const fine = beat < pullBeats ? from : current, coarse = beat < pullBeats ? current : from;
  const fr = rects[fine], fl = LEVELS.pull[fine];
  ctx.strokeStyle = ink;
  ctx.globalAlpha = 0.85;
  ctx.lineWidth = fine === 0 ? 2 : 1;
  ctx.beginPath();
  // In the gaps between the texels: 2 px in the image, 1 px in the levels.
  const gap = fine === 0 ? 0 : 0.5;
  for (let x = 2; x < fl.w; x += 2) { ctx.moveTo(fr.x + x * fr.s - gap, fr.y); ctx.lineTo(fr.x + x * fr.s - gap, fr.y + fr.h); }
  for (let y = 2; y < fl.h; y += 2) { ctx.moveTo(fr.x, fr.y + y * fr.s - gap); ctx.lineTo(fr.x + fr.w, fr.y + y * fr.s - gap); }
  ctx.stroke();
  ctx.globalAlpha = 1;
  const box = (l: number, ks: number[]) => {
    const r = rects[l], w = LEVELS.pull[l].w;
    const xs = ks.map((k) => k % w), ys = ks.map((k) => Math.floor(k / w));
    const x0 = Math.min(...xs), x1 = Math.max(...xs) + 1, y0 = Math.min(...ys), y1 = Math.max(...ys) + 1;
    ctx.strokeRect(r.x + x0 * r.s - 1, r.y + y0 * r.s - 1, (x1 - x0) * r.s + 1, (y1 - y0) * r.s + 1);
    return [r.x + ((x0 + x1) / 2) * r.s, r.y + ((y0 + y1) / 2) * r.s] as const;
  };
  ctx.strokeStyle = AMBER;
  ctx.lineWidth = 2;
  const cw = LEVELS.pull[coarse].w;
  let a: readonly [number, number], c: readonly [number, number];
  if (beat < pullBeats) {
    const k = EXAMPLE.pull[current];
    c = box(coarse, [k]);
    a = box(fine, footprint(fine, k % cw, Math.floor(k / cw)));
  } else {
    const k = EXAMPLE.push[current];
    a = box(fine, [k]);
    const parent = Math.min(LEVELS.pull[coarse].h - 1, Math.floor(k / fl.w) >> 1) * cw + Math.min(cw - 1, (k % fl.w) >> 1);
    c = box(coarse, [parent]);
  }
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 2]);
  ctx.beginPath();
  ctx.moveTo(a[0], a[1]);
  ctx.lineTo(c[0], c[1]);
  ctx.stroke();
  ctx.setLineDash([]);
}

export function PipelineExplainer() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [restart, setRestart] = useState(0); // restarts the clock of the step
  const state = useRef({ step: 0, start: 0, last: 0 });

  // From the first step, each time the figure scrolls into view; paused while it is not.
  usePlayInView(canvasRef, () => { setStep(0); setRestart((r) => r + 1); setPlaying(true); }, () => setPlaying(false));

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = WIDTH * dpr;
    canvas.height = HEIGHT * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const ink = () => getComputedStyle(canvas).color;
    state.current.start = state.current.last = performance.now();
    state.current.step = step;
    let raf = 0;
    const tick = (now: number) => {
      const s = state.current;
      if (!playing) {
        draw(ctx, s.step, 1, ink());
        return;
      }
      s.last = now;
      const elapsed = now - s.start;
      if (elapsed > stepDuration(s.step) + HOLD) {
        s.step = (s.step + 1) % STEPS.length;
        s.start = now;
        setStep(s.step);
        return; // the effect restarts with the new step
      }
      draw(ctx, s.step, clamp01(elapsed / stepDuration(s.step)), ink());
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [step, playing, restart]);

  const choose = (key: StepKey) => {
    setStep(STEPS.findIndex((s) => s.key === key));
  };

  return (
    <div className={`${card} my-6`}>
      <div className={`flex flex-wrap items-center gap-x-3 gap-y-2 border-b px-3 py-2.5 ${divider}`}>
        <Caption>Step</Caption>
        <Segmented label="Pass" value={STEPS[step].key} onChange={choose} options={STEPS.map((s) => ({ value: s.key, label: s.label }))} />
        <button type="button" className={`${quietButton} ml-auto`} onClick={() => setPlaying((p) => !p)} aria-pressed={playing}>
          {playing ? "Pause" : "Play"}
        </button>
      </div>
      <div className="overflow-x-auto px-3 pt-3 text-zinc-500 dark:text-zinc-400">
        <canvas ref={canvasRef} style={{ width: WIDTH, maxWidth: "100%", aspectRatio: `${WIDTH} / ${HEIGHT}` }} className="mx-auto block h-auto" role="img" aria-label={`Schematic example, ${STEPS[step].label}: ${STEPS[step].text}`} />
      </div>
      <StableText className="px-3 pt-2 pb-3 text-sm text-zinc-600 dark:text-zinc-300" texts={STEPS.map((st) => st.text)} index={step} />
    </div>
  );
}
