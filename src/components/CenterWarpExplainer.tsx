import { useEffect, useRef, useState } from "react";
import { Caption, Segmented, StableText, ValueSlider, card, divider, quietButton, usePlayInView } from "./ui";

// Lateral and center warping (Sec. V-B), seen from above, in meters. A wall 2 m ahead with a block
// at 0.4 m and a pillar at 1 m; the eyes sit half an IPD either side of the head, each with the
// asymmetric field of view of a headset (wider outward than inward). Lateral warping renders the
// left eye, widened toward the right eye by the source widening s, and synthesizes the right eye.
// Center warping (the Cyclops warping of Schollmeyer et al. 2017) renders one view from the
// midpoint between the eyes, its horizontal half-angles the outer half-angles of the eyes scaled
// by alpha <= 1 (Sec. V-B, Eqs. 10-11), and synthesizes both eyes. Alpha = 1 covers both eyes
// fully; the paper reduces it per headset to what the lens correction keeps (Table I). Rays from each synthesized eye find what it sees;
// a point hidden from the source behind an object is drawn in magenta, one outside the source
// view in gray, in the scene and in the row of pixels the eye gets.

type Vec = [number, number]; // x (right), z (forward)
type Box = { x0: number; x1: number; z0: number; z1: number; color: string };

const WALL_Z = 2;
const BOXES: Box[] = [
  { x0: -0.07, x1: 0.07, z0: 0.4, z1: 0.48, color: "#38bdf8" }, // block, held at arm's length
  { x0: 0.34, x1: 0.44, z0: 1.0, z1: 1.1, color: "#a78bfa" },   // pillar
];
// Horizontal half-tangents of the left eye of the Pimax Crystal as its OpenXR runtime reports them
// (the pimax-crystal profile of the public code): 51.7 degrees outward, 41.7 degrees inward. The
// right eye is the mirror image.
const TAN_OUT = 1.26409209;
const TAN_IN = 0.889501452;
const NEAR = 0.1; // near plane of the eye cameras, for the source widening
// The paper's alpha for the Pimax Crystal (Table I), chosen by visual tests in the headset: the
// center image still covers what the lens correction shows of both eyes.
const ALPHA_DEFAULT = 0.96;
const RAYS = 240;
const MAGENTA = "#ff00ff";

// Brick-like wall color along x, so that the rows of pixels show structure.
function wallColor(x: number) {
  const brick = Math.floor(x * 5) & 1;
  return brick ? "#b07a52" : "#94643f";
}

// Nearest hit of the ray from o along d (d.z > 0): the boxes, else the wall.
function trace(o: Vec, d: Vec): { p: Vec; color: string; t: number } {
  let best = { t: (WALL_Z - o[1]) / d[1], color: "", box: -1 };
  BOXES.forEach((b, k) => {
    const tx0 = (b.x0 - o[0]) / d[0], tx1 = (b.x1 - o[0]) / d[0];
    const tz0 = (b.z0 - o[1]) / d[1], tz1 = (b.z1 - o[1]) / d[1];
    const tmin = Math.max(Math.min(tx0, tx1), Math.min(tz0, tz1));
    const tmax = Math.min(Math.max(tx0, tx1), Math.max(tz0, tz1));
    if (tmax >= tmin && tmin > 1e-4 && tmin < best.t) best = { t: tmin, color: b.color, box: k };
  });
  const p: Vec = [o[0] + d[0] * best.t, o[1] + d[1] * best.t];
  return { p, color: best.box >= 0 ? best.color : wallColor(p[0]), t: best.t };
}

// What the source camera at s with horizontal tangents [tl, tr] has of the point p, looked at from
// the eye at e (p is moved a little towards e, off the surface): the point itself, nothing because
// the point lies outside its view, or nothing because an object hides it.
type Coverage = "seen" | "outside" | "hidden";
const GRAY = "#71717a";
function sourceSees(s: Vec, tl: number, tr: number, p: Vec, e: Vec): Coverage {
  const q: Vec = [p[0] + (e[0] - p[0]) * 1e-3, p[1] + (e[1] - p[1]) * 1e-3];
  const dz = q[1] - s[1];
  if (dz <= 0) return "outside";
  const tan = (q[0] - s[0]) / dz;
  if (tan < tl || tan > tr) return "outside";
  const h = trace(s, [q[0] - s[0], q[1] - s[1]]);
  return h.t >= 1 - 1e-3 ? "seen" : "hidden";
}

interface Eye { pos: Vec; name: string; warped: boolean; tl: number; tr: number }
interface Setup { source: Vec; tl: number; tr: number; eyes: Eye[] }

// The source camera and the eyes for a blend m between lateral (0) and center warping (1). ipd in
// meters; widening is the source widening s of lateral warping.
function setup(m: number, ipd: number, alpha: number, widening: number): Setup {
  const left: Vec = [-ipd / 2, 0], right: Vec = [ipd / 2, 0];
  // Lateral: the left eye's frustum, its right edge widened by s * ipd / near (sourceSetup).
  const lateral = { pos: left, tl: -TAN_OUT, tr: TAN_IN + widening * ipd / NEAR };
  // Center: at the midpoint, the outer half-angle of either eye scaled by alpha.
  const half = Math.tan(alpha * Math.atan(TAN_OUT));
  const center = { pos: [0, 0] as Vec, tl: -half, tr: half };
  const mix = (a: number, b: number) => a + (b - a) * m;
  return {
    source: [mix(lateral.pos[0], center.pos[0]), mix(lateral.pos[1], center.pos[1])],
    tl: mix(lateral.tl, center.tl),
    tr: mix(lateral.tr, center.tr),
    eyes: [
      { pos: left, name: "Left eye", warped: m > 0.5, tl: -TAN_OUT, tr: TAN_IN },
      { pos: right, name: "Right eye", warped: true, tl: -TAN_IN, tr: TAN_OUT },
    ],
  };
}

// The row of pixels an eye gets and where it has holes; pixels are even in tangent space, as in
// an image.
function eyeRow(e: Eye, st: Setup) {
  const row: { color: string; cover: Coverage; p: Vec }[] = [];
  for (let i = 0; i < RAYS; i++) {
    const tan = e.tl + ((i + 0.5) / RAYS) * (e.tr - e.tl);
    const h = trace(e.pos, [tan, 1]);
    row.push({ color: h.color, cover: e.warped ? sourceSees(st.source, st.tl, st.tr, h.p, e.pos) : "seen", p: h.p });
  }
  return row;
}

const W = 640, SCENE_H = 300, ROW_H = 22, H = SCENE_H + 2 * (ROW_H + 26) + 8;
// Scene to canvas at one scale for both axes, so that angles are true: z from -0.1 m to 2 m.
const SCALE = 134; // pixels per meter
const sx = (x: number) => W / 2 + x * SCALE;
const sz = (z: number) => SCENE_H - 28 - z * SCALE;

function draw(ctx: CanvasRenderingContext2D, st: Setup, m: number, ink: string) {
  ctx.clearRect(0, 0, W, H);
  ctx.font = "600 10px ui-sans-serif, system-ui, sans-serif";
  const rows = st.eyes.map((e) => eyeRow(e, st));

  // Frusta: the source in amber, the eyes as thin outlines.
  const wedge = (o: Vec, tl: number, tr: number, fill: string, stroke: string) => {
    const far = WALL_Z + 0.2 - o[1];
    ctx.beginPath();
    ctx.moveTo(sx(o[0]), sz(o[1]));
    ctx.lineTo(sx(o[0] + tl * far), sz(o[1] + far));
    ctx.lineTo(sx(o[0] + tr * far), sz(o[1] + far));
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1;
    ctx.stroke();
  };
  wedge(st.source, st.tl, st.tr, "rgba(245,158,11,0.14)", "rgba(245,158,11,0.8)");
  for (const e of st.eyes) wedge(e.pos, e.tl, e.tr, "rgba(0,0,0,0)", "rgba(127,127,127,0.55)");

  // Wall and objects.
  ctx.lineWidth = 5;
  for (let x = -2.6; x < 2.6; x += 0.05) {
    ctx.strokeStyle = wallColor(x + 0.025);
    ctx.beginPath(); ctx.moveTo(sx(x), sz(WALL_Z)); ctx.lineTo(sx(x + 0.05), sz(WALL_Z)); ctx.stroke();
  }
  for (const b of BOXES) {
    ctx.fillStyle = b.color;
    ctx.fillRect(sx(b.x0), sz(b.z1), sx(b.x1) - sx(b.x0), sz(b.z0) - sz(b.z1));
  }
  // Points a warped eye sees and the source does not: hidden (magenta) or outside its view (gray).
  rows.forEach((row, k) => {
    if (!st.eyes[k].warped) return;
    for (const px of row) {
      if (px.cover === "seen") continue;
      ctx.fillStyle = px.cover === "hidden" ? MAGENTA : GRAY;
      ctx.fillRect(sx(px.p[0]) - 2, sz(px.p[1]) - 2, 4, 4);
    }
  });

  // Cameras.
  const dot = (p: Vec, color: string, r: number) => { ctx.fillStyle = color; ctx.beginPath(); ctx.arc(sx(p[0]), sz(p[1]), r, 0, 2 * Math.PI); ctx.fill(); };
  for (const e of st.eyes) dot(e.pos, e.warped ? "#3b82f6" : "#f59e0b", 3.5);
  dot(st.source, "#f59e0b", 3);
  ctx.fillStyle = ink;
  ctx.fillText("SOURCE (RENDERED)", sx(st.source[0]) - 50, sz(st.source[1]) + 16);
  ctx.fillText("1 M", sx(-2.3), sz(1) + 4);
  ctx.fillStyle = "rgba(127,127,127,0.6)";
  ctx.fillRect(sx(-2.3) + 22, sz(1), SCALE, 1);
  ctx.fillText("WALL", sx(-4), sz(WALL_Z) - 8);
  const label = m < 0.5 ? "LATERAL WARPING" : "CENTER WARPING";
  ctx.fillText(label, W - ctx.measureText(label).width - 4, SCENE_H - 6);

  // The row of pixels of each eye.
  rows.forEach((row, k) => {
    const y = SCENE_H + 8 + k * (ROW_H + 26);
    const e = st.eyes[k];
    const pct = (c: Coverage) => ((100 * row.filter((p) => p.cover === c).length) / RAYS).toFixed(0);
    ctx.fillStyle = ink;
    ctx.fillText(`${e.name.toUpperCase()} · ${e.warped ? `SYNTHESIZED · ${pct("hidden")} % HIDDEN FROM THE SOURCE · ${pct("outside")} % OUTSIDE IT` : "RENDERED"}`, 0, y + 10);
    const pw = W / RAYS;
    row.forEach((px, i) => {
      ctx.fillStyle = px.cover === "hidden" ? MAGENTA : px.cover === "outside" ? GRAY : px.color;
      ctx.fillRect(i * pw, y + 16, Math.ceil(pw), ROW_H);
    });
  });
}

export function CenterWarpExplainer() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [mode, setMode] = useState<"lateral" | "center">("lateral");
  const [ipdMm, setIpdMm] = useState(65);
  const [widening, setWidening] = useState(0.35);
  const [alpha, setAlpha] = useState(ALPHA_DEFAULT);
  const [playing, setPlaying] = useState(false);
  const blend = useRef(0); // 0 lateral, 1 center; animated towards the mode

  // From lateral warping, each time the figure scrolls into view.
  usePlayInView(canvasRef, () => { blend.current = 0; setMode("lateral"); setPlaying(true); }, () => setPlaying(false));

  // Playing alternates the two modes every few seconds.
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => setMode((m) => (m === "lateral" ? "center" : "lateral")), 3500);
    return () => window.clearInterval(id);
  }, [playing]);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const ink = getComputedStyle(canvas).color;
    const target = mode === "center" ? 1 : 0;
    let raf = 0, last = performance.now();
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      const b = blend.current;
      // The source moves over about a second, eased.
      blend.current = reduced ? target : b + Math.sign(target - b) * Math.min(Math.abs(target - b), dt * 1.2);
      const t = blend.current, e = t * t * (3 - 2 * t);
      draw(ctx, setup(e, ipdMm / 1000, alpha, widening), e, ink);
      if (blend.current !== target) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [mode, ipdMm, alpha, widening]);

  const texts = [
    "Lateral warping renders the left eye with an asymmetric FoV, enlarged towards the right by the offset scale s, and reprojects it to the right eye at a baseline of one IPD. Magenta: points visible to the right eye but occluded in the source view. Gray: points outside the source view; the FoV of a headset eye extends farther outward than inward.",
    "Center warping renders a center-eye image from the midpoint between the eyes and reprojects it to both eyes, each at a baseline of half an IPD. Both eye views must be reconstructed, so the total disocclusion area depends on scene visibility. At α = 1 the source spans both eyes’ horizontal viewing angles; with the Pimax Crystal's α = 0.96 it omits an outer margin (gray) that is cropped after lens correction, which reduces the source resolution.",
  ];
  const text = texts[mode === "lateral" ? 0 : 1];

  return (
    <div className={`${card} my-6`}>
      <div className={`flex flex-wrap items-center gap-x-3 gap-y-2 border-b px-3 py-2.5 ${divider}`}>
        <Caption>Warping</Caption>
        <Segmented
          label="Warping"
          value={mode}
          onChange={(m) => { setPlaying(false); setMode(m); }}
          options={[{ value: "lateral", label: "Lateral" }, { value: "center", label: "Center" }]}
        />
        <button type="button" className={`${quietButton} ml-auto`} onClick={() => setPlaying((p) => !p)} aria-pressed={playing}>
          {playing ? "Pause" : "Play"}
        </button>
      </div>
      <div className="overflow-x-auto px-3 pt-3 text-zinc-500 dark:text-zinc-400">
        <canvas ref={canvasRef} style={{ width: W, maxWidth: "100%", aspectRatio: `${W} / ${H}` }} className="mx-auto block h-auto" role="img"
          aria-label={`Top-down view of ${mode} warping: ${text}`} />
      </div>
      <StableText className="px-3 pt-2 pb-1 text-sm text-zinc-600 dark:text-zinc-300" texts={texts} index={mode === "lateral" ? 0 : 1} />
      <div className={`grid grid-cols-1 gap-x-6 gap-y-2 border-t px-3 py-2.5 sm:grid-cols-3 ${divider}`}>
        <ValueSlider label="IPD" value={ipdMm} min={45} max={150} step={1} defaultValue={65} unit=" mm" onChange={setIpdMm} />
        <ValueSlider label="s" plainLabel display={<>Offset scale <i>s</i></>} value={widening} min={0} max={1} step={0.05} defaultValue={0.35} unit="" decimals={2} onChange={setWidening} />
        <ValueSlider label="α" plainLabel display={<i>α</i>} value={alpha} min={0.5} max={1} step={0.01} defaultValue={ALPHA_DEFAULT} unit="" decimals={2} onChange={setAlpha} />
      </div>
    </div>
  );
}
