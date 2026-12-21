import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { Caption, Segmented, StableText, card, divider, quietButton, usePlayInView } from "./ui";

// The four passes of the method on a toy image of 24 x 10 pixels, animated: a brick wall with sky
// above it and a foreground block in front of both, warped one eye to the right. The block is
// slanted in depth, so its disparity drops by one pixel across it and the warp opens a single-pixel
// gap in it; beside it a disocclusion opens in the wall and in the sky, and the column at the right
// border has no source pixel. The values follow the shaders of the public repository: the packed
// payload of warp_forward.slang and depth_scanline_fill.slang, the level-zero alpha of
// warp_backward.slang and the pyramid encodings of pull.slang and push.slang. Each pass is drawn
// from the same data the next pass starts from, so the steps can be played in order or picked, and
// a selected pixel shows what each pass stores for it.

const W = 24;
const H = 10;
const SKY_ROWS = 3;

type RGB = [number, number, number];
type Px = { color: RGB; depth: number; disparity: number; sky: boolean };

// The source (left eye): sky at depth 1, at infinity, so with disparity 0; wall at depth 0.85 with
// disparity 1; block at depth 0.3-0.4 with disparity 4 on its near half and 3 on its far half.
function sourcePixel(x: number, y: number): Px {
  // The top of the block, in front of the sky, is its near half only.
  if (x >= 9 && x <= (y < SKY_ROWS ? 11 : 14) && y >= 1 && y <= 8) {
    const f = (x - 9) / 5;
    const shade = 0.95 - 0.25 * f - 0.04 * ((x + y) & 1);
    return { color: [0.25 * shade, 0.62 * shade, 0.98 * shade], depth: 0.3 + 0.1 * f, disparity: x <= 11 ? 4 : 3, sky: false };
  }
  if (y < SKY_ROWS) {
    const v = 0.04 * y + 0.015 * ((x >> 2) & 1);
    return { color: [0.62 + v, 0.8 + v, 0.93], depth: 1, disparity: 0, sky: true };
  }
  const brick = ((x + (y & 1 ? 1 : 0)) >> 1) & 1;
  const mortar = y % 3 === 2 ? 0.82 : 1;
  const v = (brick ? 0.86 : 0.74) * mortar;
  return { color: [0.78 * v, 0.5 * v, 0.34 * v], depth: 0.85, disparity: 1, sky: false };
}
const SOURCE: Px[] = Array.from({ length: W * H }, (_, k) => sourcePixel(k % W, Math.floor(k / W)));

// Packed payload (warp_forward.slang): bit 31 is the hole flag, bits 0-30 the depth, 0x7FFFFFFF at
// the far plane. Unsigned values are kept as non-negative JavaScript numbers.
const DEPTH_MAX = 0x7fffffff;
const HOLE_BIT = 0x80000000;
const UNKNOWN = 0xffffffff;  // cleared buffer; hole without a guide
const SKY_GUIDED = 0xfffffffe; // hole whose guide is sky
const pack = (depth: number) => Math.min(Math.round(Math.min(1, Math.max(0, depth)) * DEPTH_MAX), DEPTH_MAX);
const isHole = (p: number) => p >= HOLE_BIT;
const depthOf = (p: number) => (p % HOLE_BIT) / DEPTH_MAX;
const hex = (p: number) => `0x${p.toString(16).toUpperCase().padStart(8, "0")}`;

// What a target pixel is after depth filling, which decides everything after it.
type Kind = "valid" | "sky" | "gap" | "guided" | "skyGuided" | "unknown";

// Target cell after a pass: payload, class, depth (or depth guide), color and level-zero alpha.
type Cell = {
  payload: number;
  kind: Kind;
  depth: number | null;
  hole: boolean;
  color: RGB | null;
  alpha?: number;
  skyFound?: boolean; // sky-guided hole resolved by the sky lookup of the backward pass
};

// 1. Forward pass: every source pixel moves left by its disparity and keeps the nearest depth per
// target pixel with an atomic minimum on the payload; no color moves. Sky is stored as 0x7FFFFFFF.
const FORWARD: Cell[] = (() => {
  const payload = new Array<number>(W * H).fill(UNKNOWN);
  SOURCE.forEach((p, k) => {
    const x = k % W, y = Math.floor(k / W), tx = x - p.disparity;
    if (tx < 0) return;
    payload[y * W + tx] = Math.min(payload[y * W + tx], pack(p.depth));
  });
  return payload.map((p): Cell => isHole(p)
    ? { payload: p, kind: "unknown", depth: null, hole: true, color: null }
    : { payload: p, kind: p === DEPTH_MAX ? "sky" : "valid", depth: depthOf(p), hole: false, color: null });
})();

// 2. Depth filling pass (depth_scanline_fill.slang): for a warp to the right eye each row is
// traversed from right to left. A hole takes the last valid payload before it in the traversal as
// its guide and keeps the hole flag; after sky it becomes the sky-guided hole 0xFFFFFFFE, and with
// no valid pixel before it stays the unknown hole 0xFFFFFFFF. A hole whose previous pixel is valid
// and not sky and whose next pixel is valid is a coverage gap: it becomes valid with the previous
// payload.
const FILLED: Cell[] = (() => {
  const out = FORWARD.map((c) => ({ ...c }));
  for (let y = 0; y < H; y++) {
    const at = (x: number) => (x >= 0 && x < W ? FORWARD[y * W + x].payload : UNKNOWN);
    let guide = UNKNOWN;
    for (let x = W - 1; x >= 0; x--) {
      const v = at(x);
      if (!isHole(v)) { guide = v; continue; }
      const previous = at(x + 1), next = at(x - 1);
      const c = out[y * W + x];
      if (!isHole(previous) && previous !== DEPTH_MAX && !isHole(next)) {
        Object.assign(c, { payload: previous, kind: "gap", depth: depthOf(previous), hole: false });
      } else if (guide === UNKNOWN) {
        Object.assign(c, { payload: UNKNOWN, kind: "unknown", depth: null });
      } else if (guide === DEPTH_MAX) {
        Object.assign(c, { payload: SKY_GUIDED, kind: "skyGuided", depth: 1 });
      } else {
        Object.assign(c, { payload: HOLE_BIT + guide, kind: "guided", depth: depthOf(guide) });
      }
    }
  }
  return out;
})();

// 3. Backward pass (warp_backward.slang): each valid target pixel is back-projected with its depth
// and takes the source color where the depths agree. A sky-guided hole looks the source up at the
// far plane and takes the sky color when the source shows sky there. Level-zero alpha: d / 2 for a
// valid pixel, 0.5 for sky, d for a hole with a depth guide, -1 for a sky-guided hole, 1 for an
// unknown hole.
const disparityOf = (depth: number) => (depth >= 1 ? 0 : depth > 0.6 ? 1 : depth > 0.35 ? 3 : 4);
const sourceOf = (k: number) => {
  const x = k % W, y = Math.floor(k / W);
  return { sx: Math.min(W - 1, x + disparityOf(FILLED[k].depth ?? 1)), sy: y };
};
const BACKWARD: Cell[] = FILLED.map((c, k) => {
  const { sx, sy } = sourceOf(k);
  const src = SOURCE[sy * W + sx];
  switch (c.kind) {
    case "valid":
    case "gap":
      return { ...c, color: src.color, alpha: c.depth! / 2 };
    case "sky":
      return { ...c, color: src.color, alpha: 0.5 };
    case "skyGuided":
      return src.sky ? { ...c, hole: false, color: src.color, alpha: 0.5, skyFound: true } : { ...c, alpha: -1 };
    case "guided":
      return { ...c, alpha: c.depth! };
    default:
      return { ...c, alpha: 1 };
  }
});

// 4. Depth-aware pull-push (pull.slang, push.slang) with sky propagation: two pyramids. The
// finite-depth pyramid treats sky and sky-guided holes as unknown holes. PULL averages the colors
// near the farthest depth d_m of each 2 x 2 footprint, so the block does not bleed into the holes,
// and stores a = d_m / 2 when a color contributed and d_m / 2 + 0.5 when none did. The sky pyramid
// averages known sky only (a = 0.5, or -1 without sky). PUSH fills the holes of each level from the
// level above: sky-guided holes from the sky pyramid, the other holes from the finite one.
type Texel = { depth: number | null; hole: boolean; color: RGB | null; alpha: number | null };
type Level = { w: number; h: number; cells: Texel[] };
const mean = (cs: RGB[]): RGB => [0, 1, 2].map((ch) => cs.reduce((s, c) => s + c[ch], 0) / cs.length) as RGB;
const fpIndices = (f: Level, x: number, y: number) => {
  const ks: number[] = [];
  for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) ks.push(Math.min(f.h - 1, 2 * y + j) * f.w + Math.min(f.w - 1, 2 * x + i));
  return ks;
};
const parentOf = (f: Level, c: Level, k: number) => Math.min(c.h - 1, Math.floor(k / f.w) >> 1) * c.w + Math.min(c.w - 1, (k % f.w) >> 1);

function pyramid(base: Texel[], pull1: (fp: Texel[]) => Texel, retain: (t: Texel) => boolean) {
  const pull: Level[] = [{ w: W, h: H, cells: base }];
  while (pull[pull.length - 1].w > 1 || pull[pull.length - 1].h > 1) {
    const f = pull[pull.length - 1];
    const w = Math.max(1, f.w >> 1), h = Math.max(1, f.h >> 1);
    const cells: Texel[] = [];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) cells.push(pull1(fpIndices(f, x, y).map((i) => f.cells[i])));
    pull.push({ w, h, cells });
  }
  const push: Level[] = [];
  push[pull.length - 1] = pull[pull.length - 1];
  for (let l = pull.length - 2; l >= 0; l--) {
    const f = pull[l], c = push[l + 1];
    push[l] = {
      w: f.w, h: f.h,
      cells: f.cells.map((t, k) => {
        if (retain(t)) return t;
        const p = c.cells[parentOf(f, c, k)];
        return { ...t, hole: p.hole, color: p.color };
      }),
    };
  }
  return { pull, push };
}

const FINITE = pyramid(
  BACKWARD.map((c): Texel => {
    if (c.kind === "sky" || c.kind === "skyGuided") return { depth: null, hole: true, color: null, alpha: 1 };
    return { depth: c.depth, hole: c.hole, color: c.hole ? null : c.color, alpha: c.alpha! };
  }),
  (fp) => {
    const far = Math.max(...fp.map((c) => c.depth ?? 0));
    const use = fp.filter((c) => !c.hole && c.color && (c.depth ?? 0) >= far - 0.1);
    return use.length
      ? { depth: far, hole: false, color: mean(use.map((c) => c.color!)), alpha: far / 2 }
      : { depth: far || null, hole: true, color: null, alpha: far ? far / 2 + 0.5 : null };
  },
  (t) => !t.hole,
);
const SKY = pyramid(
  BACKWARD.map((c): Texel => (c.alpha === 0.5 ? { depth: 1, hole: false, color: c.color, alpha: 0.5 } : { depth: null, hole: true, color: null, alpha: -1 })),
  (fp) => {
    const sky = fp.filter((c) => !c.hole);
    return sky.length ? { depth: 1, hole: false, color: mean(sky.map((c) => c.color!)), alpha: 0.5 } : { depth: null, hole: true, color: null, alpha: -1 };
  },
  // Every hole of a coarser level takes the sky above it. At level zero the sky pass updates only
  // the sky-guided holes, which is all FINAL reads from it.
  (t) => !t.hole,
);
// The image after inpainting: sky-guided holes from the sky pyramid, other holes from the finite one.
const FINAL: (RGB | null)[] = BACKWARD.map((c, k) => {
  if (!c.hole) return c.color;
  if (c.kind === "skyGuided") return SKY.push[0].cells[k].color;
  return FINITE.push[0].cells[k].color;
});
const LEVELS = FINITE;

// The 2 x 2 footprint of texel (x, y) of level l + 1 in level l, as the pull reads it (clamped at
// the edges, so a last odd row or column is not read).
const footprint = (l: number, x: number, y: number) => [...new Set(fpIndices(LEVELS.pull[l], x, y))];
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
    const holes = before.map((c, k) => (c.hole && !after[k].hole && (l > 0 || BACKWARD[k].kind === "guided") ? k : -1)).filter((k) => k >= 0);
    push[l] = holes.length ? holes[Math.floor(holes.length / 2)] : 0;
  }
  return { pull, push };
})();
const AMBER = "#f59e0b";

const STEPS = [
  { key: "forward", label: "1 · Forward pass", text: "Each source pixel is projected into the target view, shifted by its disparity, which is larger for nearer pixels and zero for the sky at infinity. Only its depth is written, as a packed payload (hole flag and 31-bit depth) with an atomic minimum, so the nearest surface is kept; the buffer starts as 0xFFFFFFFF, a hole. The slanted block is magnified, leaving a single-pixel coverage gap, and the wall and the sky behind it are disoccluded (magenta)." },
  { key: "fill", label: "2 · Depth filling pass", text: "Each scanline is traversed against the shift, from right to left. A single-pixel gap between two valid pixels is closed (red outline). Every other hole is a detected disocclusion (green outline): it keeps its hole flag and takes the depth of the last valid pixel before it as its depth guide (hatched over that depth); after sky it becomes a sky-guided hole, 0xFFFFFFFE, and with no valid pixel before it stays an unknown hole, 0xFFFFFFFF (plain magenta)." },
  { key: "backward", label: "3 · Backward pass", text: "Each valid target pixel is back-projected into the source view with its depth, and its color is reconstructed from the source samples whose depths agree. A sky-guided hole looks the source up at the far plane; here the block covers that point, so it stays a hole. The result is written with the level-zero alpha encoding: d / 2 for valid pixels, 0.5 for sky, d for holes with a depth guide, −1 for sky-guided holes and 1 for unknown holes." },
  { key: "pullpush", label: "4 · Pull–push inpainting", text: "Two pyramids are built. PULL halves the finite-depth image level by level, aggregating only the samples close to the farthest depth d_m of each 2 × 2 footprint (one footprint is marked in amber), and stores d_m / 2, or d_m / 2 + 0.5 when no color contributed; a second pyramid aggregates known sky only. PUSH then fills each hole from the coarser level: sky-guided holes from the sky pyramid, all other holes from the finite one." },
] as const;
type StepKey = (typeof STEPS)[number]["key"];

const DURATION = 2800; // ms of motion per step
const HOLD = 1400;     // ms on the end state before the next step
// Pull-push takes one beat per level: pull up, a pause at the top, push down to the image.
const BEAT = 1200;
const PULL_PUSH_BEATS = 2 * LEVELS.pull.length - 1;
const stepDuration = (step: number) => (STEPS[step].key === "pullpush" ? BEAT * PULL_PUSH_BEATS : DURATION);

// Canvas layout in CSS pixels: the source above, the two pyramids beside it, the target below.
const CELL = 26, MINI = 8, TOP = 18, ROW = 60, FINITE_Y = TOP + 22, SKY_Y = FINITE_Y + ROW + 26;
const TARGET_Y = SKY_Y + ROW + 26, WIDTH = W * CELL, HEIGHT = TARGET_Y + H * CELL + 2;

const rgb = (c: RGB, a = 1) => `rgba(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)},${a})`;
// Colors as in the paper's figures: depth in gray, nearer darker and farther lighter (Fig. 4, the
// far plane lightest); holes magenta, hatched over the gray of their depth guide once they carry
// one; a detected single-pixel gap outlined in red, a detected disocclusion in green; the scanline
// direction in light blue.
const depthGray = (d: number): RGB => { const v = d >= 1 ? 0.93 : 0.2 + (d - 0.3) * 0.85; return [v, v, v]; };
const mix = (a: RGB, b: RGB, t: number): RGB => [0, 1, 2].map((i) => a[i] * (1 - t) + b[i] * t) as RGB;
const ease = (t: number) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
const clamp01 = (t: number) => Math.min(1, Math.max(0, t));
// Hole colors as in the demo's Hole types view: magenta with a depth guide, blue sky-guided, red
// unknown; yellow marks a closed gap.
const MAGENTA_RGB: RGB = [1, 0, 1];
const MAGENTA = "#ff00ff";
const GAP = "#ef2b2b";        // detected single-pixel gap
const DISOCCLUSION = "#3fae3f"; // detected disocclusion
const SCAN = "rgba(127,198,234,0.9)"; // scanline direction

// A flat stand-in for a hole's look, for blending into its inpainted color: magenta over the gray
// of its depth guide, plain magenta without a guide.
function holeRgb(c: Cell): RGB {
  return c.kind === "unknown" || c.depth === null ? MAGENTA_RGB : mix(depthGray(c.depth), MAGENTA_RGB, 0.5);
}
// Draws a hole into a square: plain magenta without a guide, otherwise the gray of its depth guide
// hatched in magenta.
function paintHole(ctx: CanvasRenderingContext2D, x0: number, y0: number, s: number, guide: number | null) {
  if (guide === null) { ctx.fillStyle = MAGENTA; ctx.fillRect(x0, y0, s, s); return; }
  ctx.fillStyle = rgb(depthGray(guide));
  ctx.fillRect(x0, y0, s, s);
  ctx.save();
  ctx.beginPath();
  ctx.rect(x0, y0, s, s);
  ctx.clip();
  ctx.strokeStyle = MAGENTA;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let o = -s; o < s; o += 6) { ctx.moveTo(x0 + o, y0 + s); ctx.lineTo(x0 + o + s, y0); }
  ctx.stroke();
  ctx.restore();
}

function draw(ctx: CanvasRenderingContext2D, step: number, t: number, ink: string, selected: number) {
  ctx.clearRect(0, 0, WIDTH, HEIGHT);
  ctx.font = "600 10px ui-sans-serif, system-ui, sans-serif";
  ctx.fillStyle = ink;
  ctx.fillText("SOURCE · LEFT EYE", 0, 11);
  ctx.fillText("TARGET · RIGHT EYE · SELECT A PIXEL", 0, TARGET_Y - 7);

  // Source image, small.
  SOURCE.forEach((p, k) => {
    ctx.fillStyle = rgb(step === 0 ? depthGray(p.depth) : p.color);
    ctx.fillRect((k % W) * MINI, TOP + Math.floor(k / W) * MINI, MINI - 1, MINI - 1);
  });

  const cell = (x: number, y: number, inset = 1) => ctx.fillRect(x * CELL + inset, TARGET_Y + y * CELL + inset, CELL - 2 * inset, CELL - 2 * inset);
  const outline = (x: number, y: number, color: string, w = 2) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = w;
    ctx.strokeRect(x * CELL + 2, TARGET_Y + y * CELL + 2, CELL - 4, CELL - 4);
  };
  const mark = () => {
    if (selected < 0) return;
    const x = selected % W, y = Math.floor(selected / W);
    ctx.setLineDash([]);
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(0,0,0,0.55)";
    ctx.strokeRect(x * CELL - 1.5, TARGET_Y + y * CELL - 1.5, CELL + 3, CELL + 3);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffffff";
    ctx.strokeRect(x * CELL - 1, TARGET_Y + y * CELL - 1, CELL + 2, CELL + 2);
  };
  // Beside the source in the first three steps: what the target stores after this pass.
  const legend = (title: string, items: { fill: RGB | null; guide?: number | null; ring?: string; text: string }[]) => {
    const lx = W * MINI + 28;
    ctx.fillStyle = ink;
    ctx.fillText(title, lx, 11);
    items.forEach((it, i) => {
      const y = TOP + 4 + i * 22;
      if (it.guide !== undefined) paintHole(ctx, lx, y, 14, it.guide);
      else if (it.fill) { ctx.fillStyle = rgb(it.fill); ctx.fillRect(lx, y, 14, 14); }
      if (it.ring) { ctx.strokeStyle = it.ring; ctx.lineWidth = 2; ctx.strokeRect(lx + 1, y + 1, 12, 12); }
      ctx.fillStyle = ink;
      ctx.fillText(it.text, lx + 22, y + 11);
    });
  };
  if (step === 0) legend("PAYLOAD · BIT 31 HOLE FLAG, BITS 0–30 DEPTH", [
    { fill: depthGray(0.35), text: "valid · flag 0 and the depth (nearer is darker)" },
    { fill: depthGray(1), text: "sky · 0x7FFFFFFF, the far plane" },
    { fill: MAGENTA_RGB, text: "hole · 0xFFFFFFFF, the cleared value" },
  ]);
  if (step === 1) legend("PAYLOAD AFTER DEPTH FILLING", [
    { fill: depthGray(0.35), ring: GAP, text: "detected single-pixel gap · valid, previous depth" },
    { fill: null, guide: 0.85, ring: DISOCCLUSION, text: "hole with depth guide · 0x80000000 | d" },
    { fill: null, guide: 1, ring: DISOCCLUSION, text: "sky-guided hole · 0xFFFFFFFE" },
    { fill: null, guide: null, text: "unknown hole · 0xFFFFFFFF" },
  ]);
  if (step === 2) legend("ALPHA AFTER THE BACKWARD PASS (LEVEL ZERO)", [
    { fill: [0.45, 0.6, 0.95], text: "valid · a = d / 2, in [0, 0.5)" },
    { fill: [0.65, 0.82, 0.93], text: "sky · a = 0.5" },
    { fill: null, guide: 0.85, text: "hole with depth guide · a = d" },
    { fill: null, guide: 1, text: "sky-guided hole · a = −1" },
    { fill: null, guide: null, text: "unknown hole · a = 1" },
  ]);
  // Empty target grid.
  ctx.fillStyle = "rgba(127,127,127,0.12)";
  for (let k = 0; k < W * H; k++) cell(k % W, Math.floor(k / W));

  // A target cell before inpainting: valid pixels by depth, or by color once reconstructed; holes
  // as paintHole draws them.
  const paintCell = (x: number, y: number, c: Cell, colored: boolean) => {
    if (c.hole) { paintHole(ctx, x * CELL + 1, TARGET_Y + y * CELL + 1, CELL - 2, step > 0 && c.kind !== "unknown" ? c.depth : null); return; }
    ctx.fillStyle = rgb(colored && c.color ? c.color : depthGray(c.depth!));
    cell(x, y);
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
    mark();
    return;
  }

  if (step === 1) {
    // The traversal runs from right to left across all rows at once.
    const col = W - t * (W + 1);
    FILLED.forEach((c, k) => {
      const x = k % W, y = Math.floor(k / W);
      const done = x > col;
      paintCell(x, y, done ? c : FORWARD[k], false);
      if (done && c.kind === "gap") outline(x, y, GAP);
      if (done && (c.kind === "guided" || c.kind === "skyGuided")) outline(x, y, DISOCCLUSION);
    });
    if (col > -1) {
      ctx.fillStyle = SCAN;
      ctx.fillRect(Math.max(0, Math.ceil(col)) * CELL, TARGET_Y, 3, H * CELL);
    }
    mark();
    return;
  }

  if (step === 2) {
    const col = t * (W + 2);
    BACKWARD.forEach((c, k) => {
      const x = k % W, y = Math.floor(k / W);
      paintCell(x, y, x < col - 1 ? c : FILLED[k], x < col - 1);
      if (x < col - 1 && c.kind === "gap") outline(x, y, GAP);
    });
    // The lookups of the column being reconstructed.
    const x = Math.floor(col - 1);
    if (x >= 0 && x < W) {
      ctx.strokeStyle = SCAN;
      ctx.lineWidth = 1;
      for (let y = 0; y < H; y++) {
        const k = y * W + x;
        if (FILLED[k].hole && FILLED[k].kind !== "skyGuided") continue;
        const { sx, sy } = sourceOf(k);
        ctx.setLineDash(FILLED[k].kind === "skyGuided" ? [2, 2] : []);
        ctx.beginPath();
        ctx.moveTo(x * CELL + CELL / 2, TARGET_Y + y * CELL + CELL / 2);
        ctx.lineTo(sx * MINI + MINI / 2, TOP + sy * MINI + MINI / 2);
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    mark();
    return;
  }

  // Step 4, one beat per level: pull builds the levels one by one, a pause at the top, then push
  // fills the holes of each level from the one above, down to the image itself. The finite-depth
  // pyramid is in the upper row, the sky pyramid below it. In the finite row the level being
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
  ctx.font = "500 9px ui-sans-serif, system-ui, sans-serif";
  ctx.fillText("FINITE-DEPTH PYRAMID", px, FINITE_Y - 7);
  ctx.fillText("SKY PYRAMID (KNOWN SKY ONLY)", px, SKY_Y - 7);
  ctx.font = "600 10px ui-sans-serif, system-ui, sans-serif";

  const texelRgb = (c: Texel): RGB => (c.hole || !c.color ? MAGENTA_RGB : c.color);
  const rects: { x: number; y: number; w: number; h: number; s: number }[] = [{ x: 0, y: TARGET_Y, w: W * CELL, h: H * CELL, s: CELL }];
  let ox = px;
  for (let l = 1; l < levels; l++) {
    const pl = LEVELS.pull[l];
    // Texels grow by 1.4 per level, so that every level stays readable and the row fits.
    const sz = Math.min(Math.round(12 * 1.4 ** (l - 1)), Math.floor(ROW / pl.h));
    rects[l] = { x: ox, y: FINITE_Y, w: pl.w * sz, h: pl.h * sz, s: sz };
    const a = appear(l), f = filled(l);
    if (a > 0) {
      for (const [pyr, y0] of [[FINITE, FINITE_Y], [SKY, SKY_Y]] as const) {
        pyr.pull[l].cells.forEach((c, k) => {
          ctx.fillStyle = rgb(mix(texelRgb(c), texelRgb(pyr.push[l].cells[k]), f), a);
          ctx.fillRect(ox + (k % pl.w) * sz, y0 + Math.floor(k / pl.w) * sz, sz - 1, sz - 1);
        });
      }
    }
    ox += pl.w * sz + 12;
  }
  const fill = filled(0);
  BACKWARD.forEach((c, k) => {
    const x = k % W, y = Math.floor(k / W);
    if (c.hole && fill === 0) { paintCell(x, y, c, true); return; }
    ctx.fillStyle = c.hole ? rgb(mix(holeRgb(c), FINAL[k] ?? holeRgb(c), fill)) : rgb(c.color!);
    cell(x, y);
  });
  mark();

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
    c = box(coarse, [parentOf(fl, LEVELS.pull[coarse], k)]);
  }
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 2]);
  ctx.beginPath();
  ctx.moveTo(a[0], a[1]);
  ctx.lineTo(c[0], c[1]);
  ctx.stroke();
  ctx.setLineDash([]);
}

// What each pass stores for one target pixel, as listed under the figure.
const KIND_LABEL: Record<Kind, string> = {
  valid: "Valid pixel",
  sky: "Sky",
  gap: "Closed gap",
  guided: "Hole with depth guide",
  skyGuided: "Sky-guided hole",
  unknown: "Unknown hole",
};
const KINDS: Kind[] = ["valid", "sky", "gap", "guided", "skyGuided", "unknown"];
// A representative pixel of each class, for the class buttons: the middle one in reading order.
const REPRESENTATIVE: Record<Kind, number> = Object.fromEntries(
  KINDS.map((kind) => {
    const ks = FILLED.map((c, k) => (c.kind === kind ? k : -1)).filter((k) => k >= 0);
    return [kind, ks[Math.floor(ks.length / 2)] ?? -1];
  }),
) as Record<Kind, number>;

const fmt = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(3)).replace("-", "−");
const payloadText = (p: number) => `${hex(p)} · flag ${isHole(p) ? 1 : 0} · depth bits ${hex(p % HOLE_BIT)}`;

function describe(k: number) {
  const f = FORWARD[k], d = FILLED[k], b = BACKWARD[k];
  const rows: { pass: string; value: string; meaning: string }[] = [];
  rows.push({
    pass: "1 · Forward pass",
    value: payloadText(f.payload),
    meaning: f.hole ? "No source pixel lands here: the cleared value, a hole."
      : f.kind === "sky" ? "Sky, written as the far plane exactly (depth 1)."
      : `Nearest of the source depths that land here: ${fmt(f.depth!)}.`,
  });
  rows.push({
    pass: "2 · Depth filling pass",
    value: payloadText(d.payload),
    meaning: d.kind === "gap" ? "Single-pixel gap between two valid finite pixels: valid, with the depth of the previous pixel."
      : d.kind === "guided" ? `Hole flag kept; depth guide ${fmt(d.depth!)} from the last valid pixel to its right.`
      : d.kind === "skyGuided" ? "The last valid pixel to its right is sky: the reserved sky-guided payload."
      : d.kind === "unknown" ? "No valid pixel to its right in the row: stays an unknown hole."
      : "Valid: unchanged.",
  });
  rows.push({
    pass: "3 · Backward pass (alpha)",
    value: `a = ${fmt(b.alpha!)}`,
    meaning: d.kind === "valid" || d.kind === "gap" ? `Color from the source; a = d / 2 with d = ${fmt(d.depth!)}.`
      : d.kind === "sky" ? "Sky color from the source; known sky is a = 0.5."
      : d.kind === "skyGuided" ? (b.skyFound ? "The source shows sky at the far plane: its color is taken, a = 0.5." : "The source shows the block, not sky, at the far plane: the hole stays, a = −1.")
      : d.kind === "guided" ? "Hole carrying its depth guide: a = d, above 0.5 here, so it reads as invalid."
      : "Hole without a guide: a = 1.",
  });
  // Pull-push: the level-one texel above the pixel, in the pyramid that fills it.
  const sky = d.kind === "sky" || d.kind === "skyGuided";
  const pyr = sky ? SKY : FINITE;
  const t1 = pyr.pull[1].cells[parentOf(pyr.pull[0], pyr.pull[1], k)];
  const level1 = sky
    ? `Sky pyramid, level 1: a = ${fmt(t1.alpha!)} (${t1.alpha === 0.5 ? "known sky below" : "no sky below"})`
    : t1.alpha === null ? "Finite pyramid, level 1: no depth below"
    : `Finite pyramid, level 1: a = ${fmt(t1.alpha)} = d_m / 2${t1.hole ? " + 0.5, no color contributed" : ", colors near d_m averaged"}`;
  rows.push({
    pass: "4 · Pull–push inpainting",
    value: level1,
    meaning: !b.hole ? "Valid at level zero: retained by PUSH."
      : d.kind === "skyGuided" ? "Filled by PUSH from the sky pyramid only, never from the wall or the block."
      : d.kind === "unknown" ? "Filled by PUSH from the finite-depth pyramid; without a depth guide it takes whatever the coarser level holds."
      : "Filled by PUSH from the finite-depth pyramid, from background colors near its depth guide.",
  });
  return rows;
}

export function PipelineExplainer() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [restart, setRestart] = useState(0); // restarts the clock of the step
  const [selected, setSelected] = useState(REPRESENTATIVE.guided);
  const state = useRef({ step: 0, start: 0, last: 0 });
  const selectedRef = useRef(selected);
  selectedRef.current = selected;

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
        draw(ctx, s.step, 1, ink(), selectedRef.current);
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
      draw(ctx, s.step, clamp01(elapsed / stepDuration(s.step)), ink(), selectedRef.current);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [step, playing, restart, selected]);

  const choose = (key: StepKey) => {
    setStep(STEPS.findIndex((s) => s.key === key));
  };
  // A click or tap on the target grid selects that pixel.
  const pick = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.floor(((e.clientX - r.left) / r.width) * WIDTH / CELL);
    const y = Math.floor((((e.clientY - r.top) / r.height) * HEIGHT - TARGET_Y) / CELL);
    if (x >= 0 && x < W && y >= 0 && y < H) setSelected(y * W + x);
  };
  const kind = FILLED[selected].kind;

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
        <canvas ref={canvasRef} onPointerDown={pick} style={{ width: WIDTH, maxWidth: "100%", aspectRatio: `${WIDTH} / ${HEIGHT}` }} className="mx-auto block h-auto cursor-pointer" role="img" aria-label={`Schematic example, ${STEPS[step].label}: ${STEPS[step].text}`} />
      </div>
      <StableText className="px-3 pt-2 pb-3 text-sm text-zinc-600 dark:text-zinc-300" texts={STEPS.map((st) => st.text)} index={step} />
      <div className={`border-t px-3 py-3 ${divider}`}>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
          <Caption>Pixel</Caption>
          <Segmented
            label="Class of the selected pixel"
            value={kind}
            onChange={(k) => setSelected(REPRESENTATIVE[k])}
            options={KINDS.map((k) => ({ value: k, label: KIND_LABEL[k] }))}
          />
        </div>
        <p className="mt-2 text-xs text-zinc-500 dark:text-zinc-400">
          Pixel ({selected % W}, {Math.floor(selected / W)}) of the target, selected in the figure or by class. Payload: bit 31 is the hole flag, bits 0–30 the depth (0x7FFFFFFF at the far plane). Alpha after the backward pass: [0, 0.5] valid, above 0.5 a hole with a depth guide, −1 sky-guided.
        </p>
        <dl className="mt-2 grid gap-2 text-xs">
          {describe(selected).map((r) => (
            <div key={r.pass} className="grid gap-0.5 sm:grid-cols-[11rem_1fr] sm:gap-3">
              <dt className="font-medium text-zinc-700 dark:text-zinc-200">{r.pass}</dt>
              <dd className="min-w-0">
                <code className="font-mono text-[11px] break-all text-zinc-800 dark:text-zinc-100">{r.value}</code>
                <span className="block text-zinc-500 dark:text-zinc-400">{r.meaning}</span>
              </dd>
            </div>
          ))}
        </dl>
      </div>
    </div>
  );
}
