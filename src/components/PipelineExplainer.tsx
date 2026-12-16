import { useEffect, useRef, useState } from "react";
import { Caption, Segmented, card, divider, quietButton } from "./ui";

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

const STEPS = [
  { key: "forward", label: "1 · Forward depth", text: "Each source pixel moves by its disparity, near pixels farther than far ones, and only its depth is written; where two land on one pixel the nearer stays. The tilted block is magnified and cracks open, and the wall behind it is disoccluded (magenta)." },
  { key: "fill", label: "2 · Depth filling", text: "Each row is scanned. A one-pixel gap between covered pixels is closed; every remaining hole takes the depth of the background beside it, a guide for the inpainting (magenta-tinted)." },
  { key: "backward", label: "3 · Backward color", text: "Each target pixel uses its depth to look up its pixel in the source image and takes its color when the depths agree. The holes have no source pixel and stay magenta." },
  { key: "pullpush", label: "4 · Pull-push", text: "The image is halved level by level, averaging only the samples near the farthest depth of each 2 × 2 footprint, so the blue block does not bleed in. The holes are then filled from the coarser levels on the way back down." },
] as const;
type StepKey = (typeof STEPS)[number]["key"];

const DURATION = 2800; // ms of motion per step
const HOLD = 1400;     // ms on the end state before the next step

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

  // Step 4: pull up the pyramid, then push back down.
  const levels = LEVELS.pull.length;
  const pullT = clamp01(t / 0.45), pushT = clamp01((t - 0.5) / 0.45);
  const px = W * MINI + 28;
  ctx.fillStyle = ink;
  ctx.fillText(pushT > 0 ? "PYRAMID · PUSH" : "PYRAMID · PULL", px, 11);
  let ox = px;
  for (let l = 1; l < levels; l++) {
    const shown = pullT * (levels - 1) >= l - 0.5;
    const pushed = pushT * (levels - 1) >= levels - 1 - l;
    const lv = pushed && pushT > 0 ? LEVELS.push[l] : LEVELS.pull[l];
    const s = Math.max(5, Math.min(Math.round((MINI * W) / lv.w / 2.2), Math.floor((MINI * H) / lv.h)));
    if (shown) {
      lv.cells.forEach((c, k) => {
        ctx.fillStyle = c.hole || !c.color ? MAGENTA : rgb(c.color);
        ctx.fillRect(ox + (k % lv.w) * s, TOP + Math.floor(k / lv.w) * s, s - 1, s - 1);
      });
    }
    ox += lv.w * s + 12;
  }
  const fill = clamp01((pushT - 0.75) / 0.25);
  BACKWARD.forEach((c, k) => {
    const x = k % W, y = Math.floor(k / W);
    if (c.hole) {
      const final = LEVELS.push[0].cells[k].color ?? MAGENTA_RGB;
      ctx.fillStyle = rgb(mix(mix(depthGray(c.depth!), MAGENTA_RGB, 0.55), final, fill));
    } else ctx.fillStyle = rgb(c.color!);
    cell(x, y);
  });
}

export function PipelineExplainer() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const state = useRef({ step: 0, start: 0, last: 0, visible: false });

  // Play by default where motion is welcome, and only while the figure is on screen.
  useEffect(() => {
    if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) setPlaying(true);
    const canvas = canvasRef.current!;
    const io = new IntersectionObserver(([e]) => { state.current.visible = e.isIntersecting; });
    io.observe(canvas);
    return () => io.disconnect();
  }, []);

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
      // Off screen the clock stands still, so the figure resumes where it was left.
      if (!s.visible) s.start += now - s.last;
      s.last = now;
      const elapsed = now - s.start;
      if (elapsed > DURATION + HOLD) {
        s.step = (s.step + 1) % STEPS.length;
        s.start = now;
        setStep(s.step);
        return; // the effect restarts with the new step
      }
      draw(ctx, s.step, clamp01(elapsed / DURATION), ink());
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [step, playing]);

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
        <canvas ref={canvasRef} style={{ width: WIDTH, maxWidth: "100%", aspectRatio: `${WIDTH} / ${HEIGHT}` }} className="mx-auto block h-auto" role="img" aria-label={`Toy example, ${STEPS[step].label}: ${STEPS[step].text}`} />
      </div>
      <p className="min-h-16 px-3 pt-2 pb-3 text-sm text-zinc-600 dark:text-zinc-300">{STEPS[step].text}</p>
    </div>
  );
}
