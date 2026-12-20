import { useCallback, useEffect, useRef, useState } from "react";
import { DEFAULT_THRESHOLDS, OURS, StereoWarpRenderer, type FrameStats, type Thresholds, type RunConfig, type PyramidView, type SideConfig, type ViewState } from "../webgpu/renderer";
import { GltfScene, type AreaLightProfile } from "../webgpu/gltfScene";
import { parseTrack, sampleTrack, type CameraTrack } from "../webgpu/cameraTrack";
import type { Vec3 } from "../webgpu/math";
import { ProfilerPanel, type LaneInfo } from "./ProfilerPanel";
import { PyramidControls } from "./PyramidControls";
import type { Lane } from "../webgpu/profiler";
import { diagnostics, logDiagnostic } from "../webgpu/diagnostics";

// Set by astro.config (vite.define): when this build was made.
declare const __BUILD_TIME__: string;
import { Caption, DividerHandle, Kbd, Segmented, SideInfoBar, ValueSlider, bar, card, divider, quietButton, selectClass, sideDot, type SideDescription } from "./ui";

type CameraPose = Pick<ViewState, "position" | "yaw" | "pitch" | "fovY">;

// Icons of the touch controls and the walkthrough button, drawn as SVG: iOS shows the geometric
// shape characters (such as U+25B6) as color emoji.
const ICON_PATHS = {
  up: "M12 5l7 12H5z",
  down: "M12 19L5 7h14z",
  left: "M5 12l12-7v14z",
  right: "M19 12L7 5v14z",
  rise: "M12 4l6 7h-4v9h-4v-9H6z",
  sink: "M12 20l-6-7h4V4h4v9h4z",
  play: "M8 5l11 7-11 7z",
  stop: "M6 6h12v12H6z",
  expand: "M4 4h6v2H6v4H4zm10 0h6v6h-2V6h-4zM4 14h2v4h4v2H4zm14 0h2v6h-6v-2h4z",
  sliders: "M3 6h11v2H3zm15 0h3v2h-3zM14 4h2v6h-2zM3 16h4v2H3zm8 0h10v2H11zM7 14h2v6H7z",
  sprint: "M4 6l7 6-7 6V6zm8 0l7 6-7 6V6z",
  gyro: "M8 2h8a2 2 0 0 1 2 2v16a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2zm0 3v13h8V5zm3 14.5h2v1h-2zM2.5 9.5 4 8l1.5 1.5-.7.7L4 9.4v5.2l.8-.8.7.7L4 16l-1.5-1.5.7-.7.8.8V9.4l-.8.8zm19 0L20 8l-1.5 1.5.7.7.8-.8v5.2l-.8-.8-.7.7L20 16l1.5-1.5-.7-.7-.8.8V9.4l.8.8z",
  close: "M6.4 5L12 10.6 17.6 5 19 6.4 13.4 12l5.6 5.6-1.4 1.4-5.6-5.6L6.4 19 5 17.6l5.6-5.6L5 6.4z",
} as const;
function Icon({ name, className = "h-4 w-4" }: { name: keyof typeof ICON_PATHS; className?: string }) {
  return <svg viewBox="0 0 24 24" className={className} fill="currentColor" aria-hidden="true"><path d={ICON_PATHS[name]} /></svg>;
}

// The automatic resolution keeps a pixel budget: the number of pixels the GPU renders in about
// TARGET_FRAME_MS (the cost follows the pixel count). Slow frames shrink it to fit at once, fast
// ones grow it step by step, and on a resize, entering full screen for one, the scale follows from
// it right away. Touch devices start from a budget a phone can keep up with, other devices from
// about 1600 x 900: a maximized window on a high-density display asks for 2560 x 1440 or more,
// which an integrated GPU renders at a few frames per second, and the budget grows from there
// while frames are fast.
const TARGET_FRAME_MS = 26;
const SLOW_FRAME_MS = 34;
const FAST_FRAME_MS = 16;
const MIN_SCALE = 0.25;
const isTouch = typeof window !== "undefined" && window.matchMedia("(pointer: coarse)").matches;
// The lighter rendering for phones: the scenes with smaller textures (the full geometry: on an
// iPhone the frame time did not change with the triangle count),
// half-resolution ambient occlusion, one shadow sample, 30 frames per second. ?phone in the address
// selects it on any device, to see what a phone shows.
const phoneMode = isTouch || (typeof window !== "undefined" && new URLSearchParams(window.location.search).has("phone"));
const sceneDir = (id: keyof typeof SCENES) => (phoneMode ? SCENES[id].phoneDir : SCENES[id].dir);
const START_BUDGET = isTouch ? 350_000 : 1_500_000;
// Phones render at most 30 frames per second, which leaves the GPU time for the page and keeps the
// device cooler.
const MIN_FRAME_INTERVAL_MS = isTouch ? 32 : 0;
// The camera looks at most this far up or down (89 degrees), short of straight up or down, where its
// heading would be undefined.
const PITCH_LIMIT = (89 * Math.PI) / 180;
// How long the view has to stay unchanged before it is rendered once at full resolution.
const SETTLE_MS = 300;

const BASE = import.meta.env.BASE_URL.replace(/\/?$/, "/");
// Scenes converted by scripts/build-scene.mjs, with the paper's scene profiles and camera tracks.
const SCENES = {
  sponza: { label: "Intel Sponza + Sculpture", size: "About 41 MB", phoneSize: "About 33 MB", dir: `${BASE}scenes/sponza-tree/`, phoneDir: `${BASE}scenes/sponza-tree-phone/`, track: "intel_sponza_hall.track" },
  bistro: { label: "Bistro Exterior", size: "About 27 MB", phoneSize: "About 24 MB", dir: `${BASE}scenes/bistro/`, phoneDir: `${BASE}scenes/bistro-phone/`, track: "bistro_plaza_v1.track" },
} as const;
type SceneId = keyof typeof SCENES;

// Pose looking from eye to target, in the yaw/pitch convention of cameraToWorld.
function poseFromLookAt(eye: Vec3, target: Vec3, fovYDeg: number): CameraPose {
  const d = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
  const l = Math.hypot(d[0], d[1], d[2]);
  return { position: [...eye], yaw: Math.atan2(-d[0], -d[2]), pitch: Math.asin(d[1] / l), fovY: (fovYDeg * Math.PI) / 180 };
}

// Pose in the convention of the paper's FPS camera (fps_camera.hpp): forward =
// (cos p cos y, sin p, cos p sin y), as printed by its --camera-pos/--camera-yaw/--camera-pitch.
function poseFromPaperCamera(position: Vec3, yawDeg: number, pitchDeg: number, fovYDeg: number): CameraPose {
  const y = (yawDeg * Math.PI) / 180, p = (pitchDeg * Math.PI) / 180;
  const target: Vec3 = [position[0] + Math.cos(p) * Math.cos(y), position[1] + Math.sin(p), position[2] + Math.cos(p) * Math.sin(y)];
  return poseFromLookAt(position, target, fovYDeg);
}

// Default views: the viewpoints of the paper's figures, at their 39.6 deg field of view, as the
// teaser and bistro-pipeline viewpoints of reproduce_quality_table. Sponza opens at the teaser
// (Fig. 1), lit by its sculpture fill light (vr-sculpture); the Bistro at the pipeline figure
// (Fig. 2).
const DEFAULT_POSES: Partial<Record<SceneId, CameraPose>> = {
  sponza: poseFromPaperCamera([7.238, 1.45, 1.375], -143.0, -1.55, 39.6),
  bistro: poseFromPaperCamera([-1.9812, 0.3047, 0.8995], -19.332, 1.404, 39.6),
};

const SKY_URL = `${BASE}scenes/sky/`;

// What each side of the handle shows: a method (or a directly rendered image) and a view.
type MethodId = "ours" | "mesh" | "iterative" | "splat" | "ground-truth" | "source";
const METHOD_OPTIONS: { id: MethodId; label: string }[] = [
  { id: "ours", label: "Ours" },
  { id: "mesh", label: "Mesh-based warping" },
  { id: "iterative", label: "Iterative depth (single layer)" },
  { id: "splat", label: "2×2 depth splatting" },
  { id: "ground-truth", label: "Ground truth" },
  { id: "source", label: "Source view" },
];
const VIEW_OPTIONS: { id: SideConfig["stage"]; label: string }[] = [
  { id: "inpainted", label: "After inpainting" },
  { id: "warped", label: "Before inpainting" },
  { id: "holes", label: "Holes" },
  { id: "forward", label: "Forward depth" },
  { id: "filled", label: "Filled depth" },
  { id: "corrected", label: "Corrected depth" },
  { id: "error", label: "Error map" },
  { id: "pyramid", label: "Pull–push pyramid" },
  // A directly rendered image: the final image (shown as "inpainted"), the lit image before FXAA
  // and the targets of the deferred renderer.
  { id: "lit", label: "Before FXAA" },
  { id: "albedo", label: "Albedo" },
  { id: "normal", label: "Normal" },
  { id: "emissive", label: "Emissive" },
  { id: "material", label: "Metallic (R), roughness (G)" },
  { id: "ao", label: "Ambient occlusion" },
  { id: "depth", label: "Depth" },
  { id: "disparity", label: "Disparity" },
  { id: "holetypes", label: "Hole types" },
  { id: "grid", label: "Mesh grid" },
  { id: "iterations", label: "Iterations" },
  { id: "writecount", label: "Atomic-min updates" },
];

// What the colors of a debug view mean, shown under the view's controls.
const VIEW_LEGENDS: Partial<Record<SideConfig["stage"], string>> = {
  disparity: "Disparity of each pixel between the source view and this eye: dark 0 px, bright 96 px or more. Nearer objects have larger disparity; disocclusions open at disparity discontinuities.",
  holetypes: "Yellow: single-pixel coverage gaps closed by depth filling. Magenta: disocclusion holes carrying a depth guide. Blue: sky-guided holes. Red: unknown holes, without a depth guide. Gray: reconstructed pixels.",
  grid: "The warped triangle mesh: blue cells of one pixel, through green and yellow, to red cells of 16 pixels (adaptive grids); magenta triangles are stretched across a disocclusion and provide the depth guide for the inpainting. Edges are drawn where cells span a few pixels.",
  writecount: "Atomic-min updates per target pixel in the forward pass, colored as in the supplementary material; 0 is a hole. Ours: one per source pixel; 2×2 splatting: up to four.",
  iterations: "Fixed-point iterations needed for the depth each pixel kept: dark 1, bright 32 (the limit). More iterations are needed where the motion changes rapidly, at depth discontinuities. Magenta: no seed converged, and the pixel is a hole.",
};

// Color keys of debug views with discrete colors, shown under the legend.
const VIEW_SWATCHES: Partial<Record<SideConfig["stage"], { color: string; label: string }[]>> = {
  writecount: [
    { color: "#000000", label: "0" }, { color: "#0000ff", label: "1" }, { color: "#00ffff", label: "2" }, { color: "#00ff00", label: "3" },
    { color: "#ffff00", label: "4" }, { color: "#ff0000", label: "5" }, { color: "#ff00ff", label: "6" }, { color: "#ffffff", label: "7+" },
  ],
};

// onImage: the compact key drawn over the view, in white on a dark chip.
function Swatches({ stage, onImage = false }: { stage: SideConfig["stage"]; onImage?: boolean }) {
  const keys = VIEW_SWATCHES[stage];
  if (!keys) return null;
  return (
    <div
      className={onImage ? "flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[10px] leading-3 text-white" : "flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[11px] leading-4 text-zinc-600 dark:text-zinc-300"}
      aria-label={onImage ? undefined : "Color key"}
    >
      <span className={onImage ? "text-white/75" : "text-zinc-500 dark:text-zinc-400"}>Writes{onImage ? "" : " per pixel"}</span>
      {keys.map((k) => (
        <span key={k.label} className="inline-flex items-center gap-1">
          <span className="inline-block size-2.5 rounded-[3px] ring-1 ring-zinc-400/70" style={{ background: k.color }} />
          {k.label}
        </span>
      ))}
    </div>
  );
}

// Views of a directly rendered image, in two groups like the views of a warped side.
const SCENE_VIEW_GROUPS: { caption: string; views: { id: SideConfig["stage"]; short: string; title?: string }[] }[] = [
  { caption: "Image", views: [{ id: "inpainted", short: "Final" }, { id: "lit", short: "Before FXAA" }] },
  {
    caption: "G-buffer",
    views: [
      { id: "albedo", short: "Albedo" },
      { id: "normal", short: "Normal", title: "World-space normal as 0.5 n + 0.5" },
      { id: "emissive", short: "Emissive" },
      { id: "material", short: "Metal/rough", title: "Metallic in red, roughness in green" },
      { id: "ao", short: "AO", title: "Ambient occlusion (HBAO) before the blur of the lighting pass" },
      { id: "depth", short: "Depth" },
      { id: "disparity", short: "Disparity", title: "Disparity of each pixel between the source view and the other eye" },
    ],
  },
];
const SCENE_VIEWS = new Set(SCENE_VIEW_GROUPS.flatMap((g) => g.views.map((v) => v.id)));

// Range of human interpupillary distances (adults mostly 54-74 mm); the IPD control warns outside it.
const IPD_HUMAN_MIN_MM = 45;
const IPD_HUMAN_MAX_MM = 80;

// Default source widening s per warping mode, the configurations of the static results: 0.35 for
// lateral warping; none for center warping, whose alpha and pull-back already widen the view.
const WIDENING_DEFAULT = { lateral: 0.35, center: 0 } as const;

// The depth tolerances shown under Settings > Advanced.
const THRESHOLD_FIELDS: { key: keyof Thresholds; label: string; symbol: string; min: number; max: number }[] = [
  { key: "sameSurface", label: "Same surface", symbol: "s", min: 0.001, max: 0.5 },
  { key: "outlier", label: "Outlier", symbol: "o", min: 0.001, max: 0.5 },
  { key: "color", label: "Color filtering", symbol: "c", min: 0.001, max: 0.5 },
  { key: "pullPush", label: "Pull–push", symbol: "", min: 0.001, max: 0.1 },
];

// The views grouped for the side panels, with the short labels used inside a group.
const VIEW_GROUPS: { caption: string; views: { id: SideConfig["stage"]; short: string }[] }[] = [
  { caption: "Image", views: [{ id: "inpainted", short: "After inpainting" }, { id: "warped", short: "Before inpainting" }, { id: "holes", short: "Holes" }, { id: "holetypes", short: "Hole types" }, { id: "error", short: "Error map" }] },
  { caption: "Depth", views: [{ id: "forward", short: "Forward" }, { id: "filled", short: "Filled" }, { id: "corrected", short: "Corrected" }, { id: "disparity", short: "Disparity" }] },
  { caption: "Inpaint", views: [{ id: "pyramid", short: "Pull–push pyramid" }] },
  // Views of one method each: the mesh warp's grid, the iterative search's steps.
  { caption: "Method", views: [{ id: "grid", short: "Mesh grid" }, { id: "iterations", short: "Iterations" }, { id: "writecount", short: "Atomic-min updates" }] },
];

// The baselines use the settings of reproduce_quality_table: graphics (mesh), iterative, or
// compute with the 2x2 splatting kernel; every other setting keeps its default.
const RUNS: Record<"ours" | "mesh" | "iterative" | "splat", Partial<RunConfig>> = {
  ours: {},
  mesh: { method: "mesh" },
  iterative: { method: "iterative" },
  splat: { splat2x2: true },
};

function methodOf(side: SideConfig): MethodId {
  if (side.source !== "warp") return side.source;
  if (side.run.method === "mesh") return "mesh";
  if (side.run.method === "iterative") return "iterative";
  return side.run.splat2x2 ? "splat" : "ours";
}

function makeSide(method: MethodId, stage: SideConfig["stage"] = "inpainted", ablation: Partial<RunConfig> = {}, pyramid?: PyramidView): SideConfig {
  if (method === "ground-truth" || method === "source") return { source: method, stage: SCENE_VIEWS.has(stage) ? stage : "inpainted", run: { ...OURS } };
  return { source: "warp", stage, run: { ...OURS, ...RUNS[method], ...ablation }, ...(pyramid ? { pyramid } : {}) };
}

// Views a side can show: the image and G-buffer views for rendered images, no depth stages for the
// mesh warp. The corrected depth is encoded in the warped image only with depth filling and
// depth-aware inpainting, as in the public repository's debug view.
function viewAvailable(method: MethodId, view: SideConfig["stage"], run?: RunConfig) {
  if (method === "ground-truth" || method === "source") return SCENE_VIEWS.has(view);
  // Views of rendered eyes only; the final image and the disparity exist for both kinds of side.
  if (SCENE_VIEWS.has(view) && view !== "inpainted" && view !== "disparity") return false;
  if (method === "mesh" && (view === "forward" || view === "filled" || view === "corrected" || view === "disparity")) return false;
  if (view === "grid") return method === "mesh";
  if (view === "iterations") return method === "iterative";
  if (view === "writecount") return method === "ours" || method === "splat";
  return !(view === "corrected" && run && !(run.depthFill && run.depthAware));
}

interface Preset {
  name: string;
  sides: [SideConfig, SideConfig];
}

const COMPARISONS: Preset[] = [
  { name: "Ours vs. ground truth", sides: [makeSide("ours"), makeSide("ground-truth")] },
  { name: "Mesh-based vs. ours", sides: [makeSide("mesh"), makeSide("ours")] },
  { name: "Iterative depth vs. ours", sides: [makeSide("iterative"), makeSide("ours")] },
  { name: "2×2 splatting vs. ours", sides: [makeSide("splat"), makeSide("ours")] },
  { name: "Before vs. after inpainting", sides: [makeSide("ours", "holes"), makeSide("ours")] },
];

// Ablations of our method (supplementary Sec. 3): the step switched off on the left.
const ABLATIONS: Preset[] = [
  { name: "Without vs. with depth filling", sides: [makeSide("ours", "holes", { depthFill: false }), makeSide("ours", "holes")] },
  { name: "Without vs. with outlier correction", sides: [makeSide("ours", "error", { outlierFix: false }), makeSide("ours", "error")] },
  { name: "Point sampling vs. color filtering", sides: [makeSide("ours", "error", { pointSampling: true }), makeSide("ours", "error")] },
  { name: "Plain vs. depth-aware pull–push", sides: [makeSide("ours", "inpainted", { depthAware: false }), makeSide("ours")] },
  {
    name: "Plain vs. depth-aware pull–push, pyramid",
    sides: [
      makeSide("ours", "pyramid", { depthAware: false }, { phase: "push", level: 2, pass: "finite", show: "color" }),
      makeSide("ours", "pyramid", {}, { phase: "push", level: 2, pass: "finite", show: "color" }),
    ],
  },
  { name: "Mesh: regular vs. adaptive 16×16 grid", sides: [makeSide("mesh", "inpainted", { gridSize: 16 }), makeSide("mesh", "inpainted", { gridSize: 16, adaptiveGrid: true })] },
  { name: "Mesh: depth-range vs. collinearity adaptive grid", sides: [makeSide("mesh", "inpainted", { gridSize: 16, adaptiveGrid: true }), makeSide("mesh", "inpainted", { gridSize: 16, adaptiveGrid: true, collinearGrid: true })] },
];

// The guided walkthrough of the pipeline: each step shows the image before a pass on the left and
// after it on the right. In the pull-push steps the level of the right side runs through the
// pyramid: up from the warped image, then back down to the inpainted one.
interface TourStep {
  title: string;
  text: string;
  sides: [SideConfig, SideConfig];
  sweep?: "pull" | "push"; // the right side steps through the pyramid levels
}
const pyramidAt = (phase: "pull" | "push", level: number): PyramidView => ({ phase, level, pass: "finite", show: "color" });
// The walkthrough shows one image per step, without the divider: both sides show it.
const both = (s: SideConfig): [SideConfig, SideConfig] => [s, structuredClone(s)];
const TOUR: TourStep[] = [
  { title: "Input", text: "The source view: the rendered left eye with its depth buffer, the only view that is rendered. The right eye is synthesized from it.", sides: both(makeSide("source")) },
  { title: "1 · Forward pass", text: "Each source pixel is projected into the target view and its depth written with an atomic minimum, so that the nearest depth is kept. No color is transferred; disocclusions and single-pixel coverage gaps remain holes (magenta).", sides: both(makeSide("ours", "forward")) },
  { title: "2 · Depth filling pass", text: "A scanline traversal closes single-pixel coverage gaps, and every remaining hole receives the depth of the adjacent background as its depth guide for the inpainting.", sides: both(makeSide("ours", "filled")) },
  { title: "3 · Backward pass", text: "Each target pixel is back-projected into the source view with its depth, and its color is reconstructed from the source samples whose depths agree. Disoccluded pixels remain holes (magenta).", sides: both(makeSide("ours", "holes")) },
  { title: "4 · Pull–push inpainting: PULL", text: "The image pyramid is built by downsampling level by level. Each sample aggregates only the samples close to the farthest depth of its footprint, so that foreground color does not propagate into the holes.", sides: both(makeSide("ours", "pyramid", {}, pyramidAt("pull", 0))), sweep: "pull" },
  { title: "4 · Pull–push inpainting: PUSH", text: "From coarse to fine, the holes of each level take their color from the next coarser level, down to full resolution.", sides: both(makeSide("ours", "pyramid", {}, pyramidAt("push", 99))), sweep: "push" },
  { title: "Result", text: "The synthesized right eye. End the walkthrough to compare it with the directly rendered ground truth using the divider.", sides: both(makeSide("ours")) },
];
const TOUR_STEP_MS = 5000;
const TOUR_LEVEL_MS = 450;

// Grid of the mesh-based warp: one vertex every n source pixels, or with the adaptive grid cells
// of up to n x n pixels where the source depth is nearly constant (Didyk et al. 2010) or the
// pixels form a nearly planar surface (Schollmeyer et al. 2017).
const GRID_SIZES = [1, 2, 4, 8, 16];

type RunFlag = "depthFill" | "outlierFix" | "pointSampling" | "depthAware";
// Steps that can be switched off, and the methods that have them: the mesh warp has no payload
// stages.
const RUN_FLAGS: { key: RunFlag; label: string; off: boolean; methods: MethodId[] }[] = [
  { key: "depthFill", label: "Scanline depth filling", off: false, methods: ["ours", "iterative", "splat"] },
  { key: "outlierFix", label: "Outlier correction", off: false, methods: ["ours", "iterative", "splat"] },
  { key: "pointSampling", label: "Depth-aware color filtering", off: true, methods: ["ours", "iterative", "splat"] },
  { key: "depthAware", label: "Depth-aware pull–push", off: false, methods: ["ours", "iterative", "splat", "mesh"] },
];

const sameSides = (a: [SideConfig, SideConfig], b: [SideConfig, SideConfig]) => JSON.stringify(a) === JSON.stringify(b);

type Status = { kind: "loading" } | { kind: "ready" } | { kind: "error"; message: string };
// The prefixed Fullscreen API of Safari on iPad.
type WebkitDocument = Document & { webkitFullscreenEnabled?: boolean; webkitFullscreenElement?: Element | null; webkitExitFullscreen?: () => void };

export function WarpDemo() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const rendererRef = useRef<StereoWarpRenderer | null>(null);
  const keys = useRef(new Set<string>());
  const drag = useRef<{ mode: "split" | "look"; x: number; y: number } | null>(null);
  const tourRef = useRef(false); // the walkthrough has no divider to drag
  // The walkthrough: the step shown, whether it advances by itself, and the sides to restore.
  const [tour, setTour] = useState<{ index: number; playing: boolean; restore: [SideConfig, SideConfig] } | null>(null);
  tourRef.current = tour !== null;
  // While the walkthrough runs it sets the sides itself: the settings are locked (the walkthrough's
  // own controls, the view and full screen stay usable).
  const locked = tour !== null;
  const lockedLook = locked ? "pointer-events-none opacity-50" : "";
  const [status, setStatus] = useState<Status>({ kind: "loading" });
  const [sides, setSides] = useState<[SideConfig, SideConfig]>(COMPARISONS[0].sides);
  const [split, setSplit] = useState(0.5);
  const [ipd, setIpd] = useState(0.065); // --warp-offset default
  const [warpMode, setWarpMode] = useState<"lateral" | "center">("lateral");
  // Center warping (Sec. V-B): the synthesized eye and the center camera, --center-alpha 1.05 and
  // --center-z-offset 0.5 by default as in the public repository.
  const [targetEye, setTargetEye] = useState<"left" | "right">("right");
  const [centerAlpha, setCenterAlpha] = useState(1.05);
  const [centerZOffset, setCenterZOffset] = useState(0.5);
  // Source widening s (Sec. V-A, Eq. 6), kept per warping mode.
  const [wideningByMode, setWideningByMode] = useState<{ lateral: number; center: number }>({ ...WIDENING_DEFAULT });
  const widening = wideningByMode[warpMode];
  const setWidening = (v: number) => setWideningByMode((w) => ({ ...w, [warpMode]: v }));
  const [scale, setScale] = useState(1);          // the manual render scale
  const [autoScale, setAutoScale] = useState(true);
  const [shownScale, setShownScale] = useState(1); // the scale in use, automatic or manual
  const budget = useRef(START_BUDGET);
  const [budgetVersion, setBudgetVersion] = useState(0);
  const autoRef = useRef(true);
  const inputs = useRef(0); // touches and key presses on the view, for the diagnostics log
  useEffect(() => { autoRef.current = autoScale; }, [autoScale]);
  // With the automatic scale, a view that has not changed for SETTLE_MS is rendered once at full
  // resolution and then reused; any change returns to the scale that keeps motion smooth.
  const [settled, setSettled] = useState(false);
  const settledRef = useRef(false);
  // Full-screen view: the browser's fullscreen where the page may request it, else (iPhone
  // Safari) the view laid over the whole visible page.
  const [immersive, setImmersive] = useState(false);
  // Gyroscope: on a phone, turning the device turns the camera. Off by default; iOS asks for the
  // motion sensors on the first tap.
  const [gyro, setGyro] = useState(false);
  // Touch controls in full screen, as in mobile games: an analog stick on the left (x right, y
  // down, each -1 to 1) and a sprint toggle beside the up and down buttons on the right.
  const stick = useRef({ x: 0, y: 0 });
  const [sprint, setSprint] = useState(false);
  const sprintRef = useRef(false);
  sprintRef.current = sprint;
  const gyroAvailable = isTouch && typeof window !== "undefined" && "DeviceOrientationEvent" in window;
  const [panelOpen, setPanelOpen] = useState(false); // the controls drawer in full screen
  const panelOpenRef = useRef(false);
  // Two columns of controls on the page; one in the full-screen drawer, which is too narrow.
  const twoCols = immersive ? "" : "sm:grid-cols-2";
  panelOpenRef.current = panelOpen;
  const [errorScale, setErrorScale] = useState(8);
  const [thresholds, setThresholds] = useState<Thresholds>(DEFAULT_THRESHOLDS);
  const [autoMove, setAutoMove] = useState(false);
  const [stats, setStats] = useState<FrameStats | null>(null);
  // Frame-rate readout: computed frames per second (still frames reuse the last one), and the
  // render size.
  const [perf, setPerf] = useState<{ fps: number; still: boolean; width: number; height: number } | null>(null);
  const [sceneId, setSceneId] = useState<SceneId | null>(null);
  const describeViewRef = useRef<() => string>(() => "");
  const [sceneLoad, setSceneLoad] = useState<{ stage: string; fraction: number } | null>(null);
  const cameraDefault = useRef<CameraPose | null>(null);
  const sceneCache = useRef(new Map<SceneId, GltfScene>());
  const currentScene = sceneId ? sceneCache.current.get(sceneId) ?? null : null;
  const track = useRef<{ data: CameraTrack; frame: number } | null>(null);
  const [playingTrack, setPlayingTrack] = useState(false);
  const [areaLights, setAreaLights] = useState<AreaLightProfile>("vr");
  const [paperSky, setPaperSky] = useState(false);
  // The cypress of the intel-sponza-tree profile, the Sponza of the paper's figures; hidden, the
  // scene is the intel-sponza-study profile. ?tree=0 starts with it hidden.
  const [tree, setTree] = useState(true);
  const treeFromUrl = useRef(typeof window === "undefined" || new URLSearchParams(window.location.search).get("tree") !== "0");

  // Phones start the demo on request: WebGPU, the scene and its textures take much of the memory
  // a phone gives a page, and the rest of the page stays usable until then. Elsewhere it starts by
  // itself once the view comes within 400 px of the screen, so that a reader who stays at the top
  // of the page does not download the scene (about 20 MB) or keep the GPU busy.
  const [started, setStarted] = useState(false);
  useEffect(() => {
    if (isTouch || started) return;
    const box = boxRef.current;
    if (!box) return;
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) setStarted(true);
    }, { rootMargin: "400px 0px" });
    io.observe(box);
    return () => io.disconnect();
  }, [started]);

  // Renderer lifetime and the animation loop.
  useEffect(() => {
    if (!started) return;
    logDiagnostic(`start (build ${__BUILD_TIME__}): ${navigator.userAgent}; dpr ${window.devicePixelRatio}; touch ${isTouch}; ${(navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? "?"} GB`);
    const onError = (e: ErrorEvent) => logDiagnostic(`error: ${e.message}`);
    const onRejection = (e: PromiseRejectionEvent) => logDiagnostic(`unhandled rejection: ${String(e.reason).slice(0, 300)}`);
    window.addEventListener("error", onError);
    window.addEventListener("unhandledrejection", onRejection);
    // Every touch on the page, logged with the element it lands on (at most one per second and
    // event type), read before any handler can stop it: shows whether touches reach the demo.
    const lastTouchLog = new Map<string, number>();
    const onTouch = (e: Event) => {
      const now = performance.now();
      if (now - (lastTouchLog.get(e.type) ?? -Infinity) < 1000) return;
      lastTouchLog.set(e.type, now);
      const el = e.target as Element | null;
      const name = el ? `${el.tagName.toLowerCase()}${el.getAttribute?.("aria-label") ? ` "${el.getAttribute("aria-label")}"` : ""}${typeof el.className === "string" && el.className ? ` .${el.className.split(" ").slice(0, 3).join(".")}` : ""}` : "nothing";
      logDiagnostic(`${e.type} on ${name}`);
    };
    for (const type of ["touchstart", "pointerdown"]) document.addEventListener(type, onTouch, { capture: true, passive: true });
    let disposed = false;
    let raf = 0;
    const canvas = canvasRef.current!;
    StereoWarpRenderer.create(canvas)
      .then((r) => {
        if (disposed) { r.destroy(); return; }
        rendererRef.current = r;
        setStatus({ kind: "ready" });
        // The paper's environment map (about 5 MB); the analytic sky is shown until it arrives.
        r.loadSkyMap(SKY_URL).catch((e: unknown) => console.warn("Sky map not loaded:", e));
        r.lost.then((info) => {
          if (!disposed && info.reason !== "destroyed") setStatus({ kind: "error", message: `The GPU device was lost: ${info.message}` });
        });
        let last = performance.now();
        let statTimer = 0;
        let computed = 0, presented = 0;
        // GPU frame times for the automatic render scale, judged about once a second.
        // ceiling: the pixel count last found too slow; the budget stays below it for a minute, so
        // that the resolution does not climb back to a size it just left.
        const pace = {
          times: [] as number[], since: 0, holdUp: 0, lastSubmit: 0, reports: 0, ceiling: Infinity, ceilingAge: 0,
          // floor: the size found not to be faster when smaller; no shrinking below it for a minute.
          lastShrink: null as { pixels: number; ms: number } | null, floor: 0, floorAge: 0,
          // Counts over the 5 s between two log lines.
          presented: 0, computed: 0, waited: 0,
        };
        const tick = (now: number) => {
          const interval = now - last;
          const dt = Math.min(0.1, interval / 1000);
          last = now;
          const v = r.view;
          const speed = (keys.current.has("shift") || sprintRef.current ? 6 : 2.5) * dt;
          const f = [-Math.sin(v.yaw), 0, -Math.cos(v.yaw)];
          const s = [Math.cos(v.yaw), 0, -Math.sin(v.yaw)];
          const k = keys.current;
          const mv = (dir: number[], a: number) => { v.position = [v.position[0] + dir[0] * a, v.position[1] + dir[1] * a, v.position[2] + dir[2] * a]; };
          if (k.has("w") || k.has("arrowup")) mv(f, speed);
          if (k.has("s") || k.has("arrowdown")) mv(f, -speed);
          if (k.has("d") || k.has("arrowright")) mv(s, speed);
          if (k.has("a") || k.has("arrowleft")) mv(s, -speed);
          if (k.has("e")) mv([0, 1, 0], speed);
          if (k.has("q")) mv([0, 1, 0], -speed);
          // The stick moves at its deflection: forward for up, sideways for left and right.
          const st = stick.current;
          if (st.x || st.y) { mv(f, -st.y * speed); mv(s, st.x * speed); }
          const tr = track.current;
          if (tr) {
            tr.frame += dt * 60;
            const p = sampleTrack(tr.data, tr.frame);
            const pose = poseFromLookAt(p.eye, p.target, (v.fovY * 180) / Math.PI);
            v.position = pose.position;
            v.yaw = pose.yaw;
            v.pitch = pose.pitch;
          } else if (autoMoveRef.current) {
            // Sway sideways around the scene's default pose.
            autoPhase.current += dt * 0.6;
            const home = cameraDefault.current ?? v;
            const side = Math.sin(autoPhase.current) * 1.5;
            v.position = [home.position[0] + Math.cos(home.yaw) * side, home.position[1], home.position[2] - Math.sin(home.yaw) * side];
            v.yaw = home.yaw + Math.sin(autoPhase.current * 0.7) * 0.25;
          }
          const submitted = now - pace.lastSubmit >= MIN_FRAME_INTERVAL_MS && r.frame();
          if (!submitted) pace.waited++;
          if (submitted) {
            pace.lastSubmit = now;
            pace.presented++;
            if (r.lastFrame === "computed") pace.computed++;
            presented++;
            if (r.lastFrame === "computed") computed++;
          }
          // Full resolution when still: the frames at that size do not count for the budget, which
          // is the budget for motion.
          const quiet = autoRef.current && now - r.contentChangedAt > SETTLE_MS;
          if (quiet !== settledRef.current) {
            settledRef.current = quiet;
            setSettled(quiet);
            logDiagnostic(quiet ? "view still: full resolution" : "view changed: automatic scale");
            if (quiet) { const line = describeViewRef.current(); if (line) logDiagnostic(line); }
            pace.times = []; pace.since = 0; pace.lastShrink = null;
          }
          const times = r.takeFrameTimes();
          if (!settledRef.current) pace.times.push(...times);
          pace.since += Math.min(interval, 250) / 1000;
          pace.holdUp = Math.max(0, pace.holdUp - Math.min(interval, 250) / 1000);
          pace.ceilingAge += Math.min(interval, 250) / 1000;
          if (pace.ceilingAge > 60) pace.ceiling = Infinity;
          pace.floorAge += Math.min(interval, 250) / 1000;
          if (pace.floorAge > 60) pace.floor = 0;
          // Judged about once a second, or at once when two frames in a row are far too slow: at a few
          // frames per second, waiting for a second of motion would leave short movements unscaled.
          const verySlow = pace.times.length >= 2 && Math.min(...pace.times.slice(-2)) > 2 * SLOW_FRAME_MS;
          if (!settledRef.current && ((pace.since >= 1 && pace.times.length >= 3) || verySlow)) {
            const sorted = [...pace.times].sort((a, b) => a - b);
            const ms = sorted[Math.floor(sorted.length / 2)]; // median: one slow frame does not count
            if (ms > SLOW_FRAME_MS) logDiagnostic(`GPU frame ${ms.toFixed(0)} ms at ${canvasRef.current?.width} x ${canvasRef.current?.height}`);
            const canvas = canvasRef.current;
            const pixels = canvas ? canvas.width * canvas.height : 0;
            // A smaller size that did not make frames at least 15 % faster shows a cost that does not
            // follow the resolution (the geometry, on a phone): the size before is restored and
            // kept for a minute, as shrinking further only blurs the image.
            const flat = pace.lastShrink && pixels < pace.lastShrink.pixels && ms > pace.lastShrink.ms * 0.85;
            if (autoRef.current && flat) {
              logDiagnostic(`frame time does not follow the resolution (${pace.lastShrink!.ms.toFixed(0)} ms at ${pace.lastShrink!.pixels} px, ${ms.toFixed(0)} ms at ${pixels} px); keeping the larger size`);
              budget.current = pace.lastShrink!.pixels;
              pace.floor = pace.lastShrink!.pixels;
              pace.floorAge = 0;
              pace.lastShrink = null;
              pace.holdUp = 60;
              setBudgetVersion((v) => v + 1);
            } else if (autoRef.current && pixels > 0 && ms > SLOW_FRAME_MS && pixels > pace.floor * 1.02) {
              pace.lastShrink = { pixels, ms };
              budget.current = Math.max(pixels * (TARGET_FRAME_MS / ms), pace.floor);
              pace.ceiling = pixels * 0.95;
              pace.ceilingAge = 0;
              setBudgetVersion((v) => v + 1);
              pace.holdUp = 10; // no growth for a while, so that the scale does not oscillate
            } else if (autoRef.current && pixels > 0 && ms < FAST_FRAME_MS && pace.holdUp === 0 && budget.current < Infinity) {
              const next = Math.min(pixels * 1.3, pace.ceiling);
              if (next > budget.current * 1.02) {
                budget.current = next;
                setBudgetVersion((v) => v + 1);
              }
            }
            pace.times = []; pace.since = 0;
          }
          statTimer += dt;
          if (statTimer > 0.5) {
            setStats({ ...r.stats });
            setPerf({ fps: computed / statTimer, still: presented > 0 && computed === 0, width: canvasRef.current?.width ?? 0, height: canvasRef.current?.height ?? 0 });
            if (++pace.reports % 10 === 0) {
              // Over the last 5 s: frames presented and computed, ticks without a frame (GPU still
              // busy, or the frame-rate cap), touches and key presses on the view, GPU watchdog.
              logDiagnostic(`5 s: ${pace.presented} frames presented, ${pace.computed} computed, ${pace.waited} ticks waited; ${inputs.current} inputs; ${r.watchdogFires} watchdog; ${canvasRef.current?.width} x ${canvasRef.current?.height}`);
              pace.presented = 0; pace.computed = 0; pace.waited = 0; inputs.current = 0;
            }
            statTimer = 0; computed = 0; presented = 0;
          }
          raf = requestAnimationFrame(tick);
        };
        raf = requestAnimationFrame(tick);
      })
      .catch((e: unknown) => setStatus({ kind: "error", message: e instanceof Error ? e.message : String(e) }));
    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      for (const sc of sceneCache.current.values()) sc.destroy();
      sceneCache.current.clear();
      rendererRef.current?.destroy();
      rendererRef.current = null;
      window.removeEventListener("error", onError);
      window.removeEventListener("unhandledrejection", onRejection);
      for (const type of ["touchstart", "pointerdown"]) document.removeEventListener(type, onTouch, { capture: true });
    };
  }, [started]);

  const autoMoveRef = useRef(autoMove);
  const autoPhase = useRef(0);
  useEffect(() => { autoMoveRef.current = autoMove; }, [autoMove]);

  // Canvas size follows the element; the internal resolution is the device-pixel size times
  // the resolution scale.
  useEffect(() => {
    const canvas = canvasRef.current!;
    const apply = () => {
      const r = rendererRef.current;
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const full = Math.max(1, rect.width * dpr * rect.height * dpr);
      let s = scale;
      if (autoScale) {
        // The scale that fits the budget, in steps of 5 %.
        s = settled ? 1 : Math.min(1, Math.max(MIN_SCALE, Math.floor(Math.sqrt(budget.current / full) * 20) / 20));
      }
      setShownScale(s);
      let w = Math.round(rect.width * dpr * s);
      let h = Math.round(rect.height * dpr * s);
      const cap = 2560 / Math.max(w, 1);
      if (cap < 1) { w = Math.round(w * cap); h = Math.round(h * cap); }
      canvas.width = Math.max(16, w);
      canvas.height = Math.max(16, h);
      r?.resize(canvas.width, canvas.height);
    };
    const ro = new ResizeObserver(apply);
    ro.observe(canvas);
    apply();
    return () => ro.disconnect();
  }, [scale, autoScale, budgetVersion, status.kind, settled]);

  useEffect(() => {
    const r = rendererRef.current;
    if (!r) return;
    r.sides = [structuredClone(sides[0]), structuredClone(sides[1])];
    // The walkthrough shows the right side alone, without the divider.
    r.split = tour ? 0 : split;
    r.showSplit = !tour;
    r.view.ipd = ipd;
    r.view.warpMode = warpMode;
    r.view.targetEye = targetEye;
    r.view.centerAlpha = centerAlpha;
    r.view.centerZOffset = centerZOffset;
    r.view.widening = widening;
    r.errorScale = errorScale;
    r.thresholds = { ...thresholds };
    r.invalidate();
  }, [sides, split, tour !== null, ipd, warpMode, targetEye, centerAlpha, centerZOffset, widening, errorScale, thresholds, status.kind]);
  // The eye that is synthesized and scored: always the right eye with lateral warping.
  const eyeName = warpMode === "center" ? targetEye : "right";

  const onPointerDown = useCallback((e: React.PointerEvent<HTMLCanvasElement>) => {
    inputs.current++;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const mode = !tourRef.current && Math.abs(x - split * rect.width) < 22 ? "split" : "look";
    drag.current = { mode, x: e.clientX, y: e.clientY };
    e.currentTarget.setPointerCapture(e.pointerId);
    boxRef.current?.focus({ preventScroll: true });
  }, [split]);

  const onPointerMove = useCallback((e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current;
    const rect = e.currentTarget.getBoundingClientRect();
    if (!d) {
      const near = !tourRef.current && Math.abs(e.clientX - rect.left - split * rect.width) < 22;
      e.currentTarget.style.cursor = near ? "ew-resize" : "grab";
      return;
    }
    if (d.mode === "split") {
      setSplit(Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width)));
    } else {
      const r = rendererRef.current;
      if (track.current) stopTrack();
      if (r) {
        r.view.yaw -= (e.clientX - d.x) * 0.004;
        r.view.pitch = Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, r.view.pitch - (e.clientY - d.y) * 0.004));
      }
      d.x = e.clientX;
      d.y = e.clientY;
    }
  }, [split]);

  const onPointerUp = useCallback(() => { drag.current = null; }, []);

  const hold = (key: string) => ({
    onPointerDown: () => { inputs.current++; keys.current.add(key); },
    onPointerUp: () => keys.current.delete(key),
    onPointerLeave: () => keys.current.delete(key),
    onPointerCancel: () => keys.current.delete(key),
  });

  // The stick: the knob follows the finger within the base's radius; the deflection, past a small
  // dead zone, is the stick's value. Pointer capture keeps it independent of a finger dragging the
  // view at the same time.
  const knobRef = useRef<HTMLDivElement>(null);
  const STICK_RADIUS = 40; // px of knob travel
  const moveStick = (e: React.PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    let dx = e.clientX - (r.left + r.width / 2), dy = e.clientY - (r.top + r.height / 2);
    const len = Math.hypot(dx, dy);
    if (len > STICK_RADIUS) { dx *= STICK_RADIUS / len; dy *= STICK_RADIUS / len; }
    if (knobRef.current) knobRef.current.style.transform = `translate(${dx}px, ${dy}px)`;
    const m = Math.min(1, len / STICK_RADIUS);
    const live = m < 0.12 ? 0 : (m - 0.12) / 0.88; // dead zone, then the full range
    stick.current = len > 0 ? { x: (dx / Math.max(len, 1e-6)) * live, y: (dy / Math.max(len, 1e-6)) * live } : { x: 0, y: 0 };
  };
  // The finger on the stick; others (one dragging the view) leave it alone.
  const stickPointer = useRef<number | null>(null);
  const releaseStick = () => {
    stickPointer.current = null;
    stick.current = { x: 0, y: 0 };
    if (knobRef.current) knobRef.current.style.transform = "";
  };
  const stickHandlers = {
    onPointerDown: (e: React.PointerEvent<HTMLDivElement>) => {
      inputs.current++;
      stickPointer.current = e.pointerId;
      try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* the stick still follows its finger */ }
      moveStick(e);
    },
    onPointerMove: (e: React.PointerEvent<HTMLDivElement>) => { if (e.pointerId === stickPointer.current) moveStick(e); },
    onPointerUp: (e: React.PointerEvent<HTMLDivElement>) => { if (e.pointerId === stickPointer.current) releaseStick(); },
    onPointerCancel: (e: React.PointerEvent<HTMLDivElement>) => { if (e.pointerId === stickPointer.current) releaseStick(); },
  };

  const applyPose = (pose: CameraPose) => {
    const r = rendererRef.current;
    if (!r) return;
    r.view.position = [...pose.position];
    r.view.yaw = pose.yaw;
    r.view.pitch = pose.pitch;
    r.view.fovY = pose.fovY;
  };

  // The direction the back of the phone points in, from the device orientation (W3C: the device
  // frame rotated by Rz(alpha) Rx(beta) Ry(gamma) into the earth frame, x east, y north, z up), as a
  // heading and an inclination. Only their change is added to the camera, like a drag, so the
  // camera starts where it is, works however the phone is held (portrait, landscape, tilted) and
  // can still be dragged. The reference is taken again when the gyroscope is switched on and when
  // the screen rotates.
  useEffect(() => {
    if (!gyro) return;
    let last: { yaw: number; pitch: number } | null = null;
    // The camera's inclination as the gyroscope would have it, unclamped: clamping only what is
    // shown keeps the camera in step with the phone after it has turned past the limit.
    let virtualPitch = 0, shownPitch = 0;
    // Diagnostics: the raw sensor values, the screen angle, the computed direction and the camera,
    // twice a second, so that a report from a phone shows where a coordinate frame goes wrong.
    let lastLog = 0;
    const screenAngle = () => screen.orientation?.angle ?? (window as Window & { orientation?: number }).orientation ?? 0;
    const deg = (r: number) => ((r * 180) / Math.PI).toFixed(1);
    logDiagnostic(`gyroscope on; screen ${screenAngle()}°`);
    const reset = () => { last = null; logDiagnostic(`gyroscope: screen rotated to ${screenAngle()}°, reference reset`); };
    const onOrientation = (e: DeviceOrientationEvent) => {
      const r = rendererRef.current;
      if (!r || e.alpha === null || e.beta === null || e.gamma === null) return;
      if (track.current) { last = null; return; }
      const d = Math.PI / 180;
      const cA = Math.cos(e.alpha * d), sA = Math.sin(e.alpha * d);
      const cB = Math.cos(e.beta * d), sB = Math.sin(e.beta * d);
      const cG = Math.cos(e.gamma * d), sG = Math.sin(e.gamma * d);
      // Device axes in the earth frame, the columns of the rotation (the full rotation, not angles
      // decomposed from it): x, y, and the back of the device, -z.
      const X = [cA * cG - sA * sB * sG, cG * sA + cA * sB * sG];
      const Y = [-cB * sA, cA * cB];
      const fx = -(cA * sG + sA * sB * cG), fy = -(sA * sG - cA * sB * cG), fz = -(cB * cG);
      const pitch = Math.asin(Math.max(-1, Math.min(1, fz)));
      // Heading: the back alone loses its horizontal part as the phone faces down (held as for
      // reading), and hand tremor then swings it by tens of degrees. The screen's top edge points
      // forward exactly there; the back plus the top edge, signed to point forward when the phone
      // looks up, is a horizontal direction at any inclination, straight down included. The top
      // edge depends on the screen angle (portrait or landscape).
      const a = screenAngle() * d;
      const ux = X[0] * Math.sin(a) + Y[0] * Math.cos(a), uy = X[1] * Math.sin(a) + Y[1] * Math.cos(a);
      const sign = fz < 0 ? 1 : -1;
      const yaw = Math.atan2(-(fx + sign * ux), fy + sign * uy); // counterclockwise from north
      const now = performance.now();
      if (now - lastLog > 500) {
        lastLog = now;
        logDiagnostic(`gyro a ${e.alpha.toFixed(1)} b ${e.beta.toFixed(1)} g ${e.gamma.toFixed(1)} screen ${screenAngle()} | back yaw ${deg(yaw)} pitch ${deg(pitch)} | camera yaw ${deg(r.view.yaw)} pitch ${deg(r.view.pitch)}`);
      }
      if (last) {
        let dYaw = yaw - last.yaw;
        if (dYaw > Math.PI) dYaw -= 2 * Math.PI;
        if (dYaw < -Math.PI) dYaw += 2 * Math.PI;
        r.view.yaw += dYaw;
        // A drag since the last event moved the camera: continue from there.
        if (Math.abs(r.view.pitch - shownPitch) > 1e-6) virtualPitch = r.view.pitch;
        virtualPitch += pitch - last.pitch;
        r.view.pitch = Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, virtualPitch));
      } else {
        virtualPitch = r.view.pitch;
      }
      shownPitch = r.view.pitch;
      last = { yaw, pitch };
    };
    window.addEventListener("deviceorientation", onOrientation);
    screen.orientation?.addEventListener("change", reset);
    window.addEventListener("orientationchange", reset);
    return () => {
      logDiagnostic("gyroscope off");
      window.removeEventListener("deviceorientation", onOrientation);
      screen.orientation?.removeEventListener("change", reset);
      window.removeEventListener("orientationchange", reset);
    };
  }, [gyro]);
  const toggleGyro = async () => {
    if (gyro) { setGyro(false); return; }
    // iOS: permission for the orientation sensors, asked in the tap that turns the gyroscope on.
    const Orientation = DeviceOrientationEvent as typeof DeviceOrientationEvent & { requestPermission?: () => Promise<"granted" | "denied"> };
    if (typeof Orientation.requestPermission === "function") {
      try {
        if ((await Orientation.requestPermission()) !== "granted") { logDiagnostic("gyroscope: orientation permission denied"); return; }
      } catch (err) {
        logDiagnostic(`gyroscope: ${err instanceof Error ? err.message : String(err)}`);
        return;
      }
    }
    setGyro(true);
  };

  const stopTrack = () => {
    track.current = null;
    setPlayingTrack(false);
  };

  const toggleTrack = async () => {
    if (track.current) { stopTrack(); return; }
    if (!sceneId) return;
    const text = await (await fetch(sceneDir(sceneId) + SCENES[sceneId].track)).text();
    setAutoMove(false);
    track.current = { data: parseTrack(text), frame: 0 };
    setPlayingTrack(true);
  };

  const resetCamera = () => {
    stopTrack();
    if (cameraDefault.current) applyPose(cameraDefault.current);
    autoPhase.current = 0;
    setAutoMove(false);
  };

  const selectScene = async (id: SceneId) => {
    const r = rendererRef.current;
    if (!r || id === sceneId || sceneLoad) return;
    setAutoMove(false);
    stopTrack();
    try {
      let scene = sceneCache.current.get(id);
      if (!scene) {
        setSceneLoad({ stage: "Downloading", fraction: 0 });
        const t0 = performance.now();
        logDiagnostic(`loading scene ${id}${phoneMode ? " (phone version)" : ""}`);
        const stages = new Set<string>();
        scene = await GltfScene.load(r.gpu, sceneDir(id), (p) => {
          if (!stages.has(p.stage)) { logDiagnostic(`  ${p.stage}`); stages.add(p.stage); }
          setSceneLoad(p);
        }, { lite: phoneMode });
        logDiagnostic(`scene ${id} ready after ${((performance.now() - t0) / 1000).toFixed(1)} s`);
        sceneCache.current.set(id, scene);
      }
      // Each scene starts with the settings of its profile in the paper.
      // Sponza opens at the teaser, so with the teaser's fill light on the sculpture.
      const lights = id === "sponza" ? "vr-sculpture" : scene.defaultAreaLights;
      scene.setAreaLights(lights);
      scene.setSky(scene.defaultSky);
      setAreaLights(lights);
      setPaperSky(scene.defaultSky);
      const showTree = treeFromUrl.current;
      treeFromUrl.current = true; // the link applies to the first scene only
      scene.setGroupVisible("tree", showTree);
      setTree(showTree);
      r.setScene(scene);
      // The scene's default view, else the curated viewpoint of its profile at the default
      // --camera-fov (60).
      cameraDefault.current = DEFAULT_POSES[id] ?? poseFromLookAt(scene.camera.eye, scene.camera.target, 60);
      applyPose(cameraDefault.current);
      // ?pose=x,y,z,yaw,pitch (radians) starts at that view, to reproduce one.
      const pose = new URLSearchParams(window.location.search).get("pose")?.split(",").map(Number);
      if (pose?.length === 5 && pose.every(Number.isFinite)) {
        applyPose({ ...cameraDefault.current, position: [pose[0], pose[1], pose[2]], yaw: pose[3], pitch: pose[4] });
        logDiagnostic(`pose from the URL: ${pose.join(", ")}`);
      }
      setSceneId(id);
    } catch (e) {
      setStatus({ kind: "error", message: e instanceof Error ? e.message : String(e) });
    } finally {
      setSceneLoad(null);
    }
  };

  // The paper scene is loaded as soon as WebGPU is ready.
  useEffect(() => {
    if (status.kind === "ready" && !sceneId && !sceneLoad) {
      // ?scene=bistro starts in that scene (with ?pose=, to reproduce a view).
      const wanted = new URLSearchParams(window.location.search).get("scene");
      void selectScene(wanted && wanted in SCENES ? (wanted as SceneId) : "sponza");
    }
  }, [status.kind]);

  // The pyramid of each side, read by its pyramid controls.
  const pyramidInfo = [
    useCallback(() => rendererRef.current?.pyramidInfo(0) ?? null, []),
    useCallback(() => rendererRef.current?.pyramidInfo(1) ?? null, []),
  ] as const;

  const endTour = (restore = true) => {
    if (!tour) return;
    if (restore) setSides(tour.restore);
    setTour(null);
  };
  useEffect(() => {
    if (!tour) return;
    const step = TOUR[tour.index];
    setSides([structuredClone(step.sides[0]), structuredClone(step.sides[1])]);
    if (!tour.playing && !step.sweep) return;
    let level = 0, timer = 0;
    const levels = () => rendererRef.current?.pyramidInfo(1)?.sizes.length ?? 10;
    // The walkthrough stops on its last step.
    const next = () => setTour((t) => (t && t.index === tour.index ? (t.index + 1 < TOUR.length ? { ...t, index: t.index + 1 } : { ...t, playing: false }) : t));
    if (step.sweep) {
      // One level after the other; the step ends a moment after the last.
      const total = levels();
      level = step.sweep === "pull" ? 0 : total - 1;
      const advance = () => {
        level += step.sweep === "pull" ? 1 : -1;
        const done = step.sweep === "pull" ? level >= total - 1 : level <= 0;
        const clamped = Math.max(0, Math.min(total - 1, level));
        setSides((prev) => [prev[0], { ...prev[1], pyramid: pyramidAt(step.sweep!, clamped) }]);
        timer = window.setTimeout(done ? (tour.playing ? next : () => {}) : advance, done ? 1600 : TOUR_LEVEL_MS);
      };
      setSides((prev) => [prev[0], { ...prev[1], pyramid: pyramidAt(step.sweep!, level) }]);
      timer = window.setTimeout(advance, 900);
    } else {
      timer = window.setTimeout(next, TOUR_STEP_MS);
    }
    return () => window.clearTimeout(timer);
  }, [tour?.index, tour?.playing]);

  // Choosing anything by hand ends the walkthrough where it is.
  const setSidesByHand = (v: [SideConfig, SideConfig]) => { endTour(false); setSides(v); };
  const setSide = (i: 0 | 1, side: SideConfig) => {
    endTour(false);
    setSides((prev) => (i === 0 ? [side, prev[1]] : [prev[0], side]));
  };

  // Changing the method keeps the view where the new method has it.
  const chooseMethod = (i: 0 | 1, method: MethodId) => {
    const stage = viewAvailable(method, sides[i].stage) ? sides[i].stage : "inpainted";
    setSide(i, makeSide(method, stage));
  };

  // Human interpupillary distances lie within about 45-80 mm (adults mostly 54-74 mm). Outside
  // that range the demo still works, but no headset shows such a stereo pair.
  const ipdMm = Math.round(ipd * 1000);
  const ipdWarning = ipdMm > IPD_HUMAN_MAX_MM
    ? `${ipdMm} mm is beyond the human range (about ${IPD_HUMAN_MIN_MM}–${IPD_HUMAN_MAX_MM} mm). The wider baseline exaggerates the disocclusions: a stress test, not a stereo pair a headset would show.`
    : ipdMm < IPD_HUMAN_MIN_MM
      ? `${ipdMm} mm is below the human range (about ${IPD_HUMAN_MIN_MM}–${IPD_HUMAN_MAX_MM} mm). The disocclusions shrink, so the methods are harder to tell apart than in a headset.`
      : null;

  const fmtDb = (v: number | null) => (v === null ? "–" : Number.isFinite(v) ? `${v.toFixed(2)} dB` : "∞");
  const showsError = sides.some((s) => s.source === "warp" && s.stage === "error");
  const cameraMode = playingTrack ? "track" : autoMove ? "sway" : "still";
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [profilerOpen, setProfilerOpen] = useState(false);
  useEffect(() => {
    rendererRef.current?.setProfiling(profilerOpen);
  }, [profilerOpen, status.kind]);
  const readProfile = useCallback(() => rendererRef.current?.profile() ?? null, []);
  const thresholdsChanged = (Object.keys(DEFAULT_THRESHOLDS) as (keyof Thresholds)[]).some((k) => Math.abs(thresholds[k] - DEFAULT_THRESHOLDS[k]) > 1e-6);

  // The comparison menu: common comparisons and the ablations, or "custom" once a side was edited.
  const comparison = (() => {
    const c = COMPARISONS.findIndex((p) => sameSides(p.sides, sides));
    if (c >= 0) return `c${c}`;
    const a = ABLATIONS.findIndex((p) => sameSides(p.sides, sides));
    return a >= 0 ? `a${a}` : "custom";
  })();
  // The current view in one line, for the diagnostics log: enough to reproduce it, natively or on
  // this page (the pose in the format of ?pose=, x, y, z, yaw and pitch in radians).
  const describeView = () => {
    const r = rendererRef.current;
    if (!r || !sceneId) return "";
    const v = r.view;
    const pose = [...v.position, v.yaw, v.pitch].map((n) => n.toFixed(4)).join(",");
    const cmp = comparison === "custom" ? "Custom" : (comparison[0] === "c" ? COMPARISONS : ABLATIONS)[Number(comparison.slice(1))].name;
    const eye = warpMode === "center" ? targetEye : "right";
    const treeOff = !!currentScene?.groups.includes("tree") && !currentScene.isGroupVisible("tree");
    return `pose ?scene=${sceneId}&pose=${pose}${treeOff ? "&tree=0" : ""} | scene ${sceneId}${treeOff ? " without tree" : ""}${phoneMode ? " (phone)" : ""} | render ${canvasRef.current?.width} x ${canvasRef.current?.height} | fovY ${((v.fovY * 180) / Math.PI).toFixed(1)} | warp ${warpMode} ${eye} | ipd ${ipd} | widening ${widening} | compare ${cmp}`;
  };
  describeViewRef.current = describeView;
  // A link to this view: the page with ?scene=, ?pose= and, in phone mode, ?phone.
  const [linkCopied, setLinkCopied] = useState(false);
  const copyViewLink = () => {
    const r = rendererRef.current;
    if (!r || !sceneId) return;
    const url = new URL(window.location.href);
    url.hash = "";
    url.searchParams.set("scene", sceneId);
    url.searchParams.set("pose", [...r.view.position, r.view.yaw, r.view.pitch].map((n) => n.toFixed(4)).join(","));
    const s = currentScene;
    if (s?.groups.includes("tree") && !s.isGroupVisible("tree")) url.searchParams.set("tree", "0"); else url.searchParams.delete("tree");
    if (phoneMode) url.searchParams.set("phone", ""); else url.searchParams.delete("phone");
    logDiagnostic(describeView());
    // Plain commas and a bare ?phone, so that the link reads well in a message.
    const link = url.href.replace(/%2C/gi, ",").replace("phone=&", "phone&").replace(/phone=$/, "phone");
    void navigator.clipboard?.writeText(link).then(() => {
      setLinkCopied(true);
      window.setTimeout(() => setLinkCopied(false), 1500);
    });
  };
  const chooseComparison = (v: string) => {
    if (v === "custom") return;
    setSidesByHand((v[0] === "c" ? COMPARISONS : ABLATIONS)[Number(v.slice(1))].sides);
  };

  // Lanes of the profiler: the two rendered views, the two sides of the comparison, presentation.
  const profileLanes: Record<Lane, LaneInfo> = {
    source: { label: "Source view", sub: warpMode === "center" ? "center view" : "left eye" },
    target: { label: "Ground truth", sub: `${warpMode === "center" ? targetEye : "right"} eye` },
    side0: { label: "Left side", sub: METHOD_OPTIONS.find((m) => m.id === methodOf(sides[0]))!.label },
    side1: { label: "Right side", sub: METHOD_OPTIONS.find((m) => m.id === methodOf(sides[1]))!.label },
    present: { label: "Presentation" },
  };

  // What a side shows, for the strip above the view: method (with switched-off stages), view,
  // and its scores.
  const sideInfo = (i: 0 | 1): SideDescription => {
    const side = sides[i];
    const sc = stats?.scores[i];
    const method = METHOD_OPTIONS.find((m) => m.id === methodOf(side))!.label;
    const off = side.source === "warp" ? RUN_FLAGS.filter((f) => f.methods.includes(methodOf(side)) && side.run[f.key] === f.off).map((f) => f.label.toLowerCase()) : [];
    const pyramid = side.pyramid;
    const view = side.stage === "pyramid"
      ? `${pyramid?.phase === "push" ? "Push" : "Pull"} level ${pyramid?.level ?? 3}${rendererRef.current?.pyramidInfo(i)?.skyPass ? `, ${pyramid?.pass === "sky" ? "sky" : "depth"} pass` : ""}`
      : side.source === "warp" || side.stage !== "inpainted" ? VIEW_OPTIONS.find((v) => v.id === side.stage)!.label : undefined;
    const metrics = side.source === "warp" && sc
      ? [[
          { label: "PSNR", value: fmtDb(sc.psnr) },
          { label: "Holes", value: `${(sc.holeFraction * 100).toFixed(1)} %` },
          ...(sc.holePsnr !== null ? [{ label: "Hole PSNR", value: fmtDb(sc.holePsnr) }] : []),
        ]]
      : [];
    return {
      title: method,
      subtitle: side.source === "warp" ? [view, off.length ? `without ${off.join(", ")}` : ""].filter(Boolean).join(" · ") : ["Rendered directly", view].filter(Boolean).join(" · "),
      metrics,
    };
  };

  // Method, view and the stages of the method for one side of the divider.
  const sidePanel = (i: 0 | 1) => {
    const side = sides[i];
    const method = methodOf(side);
    const flags = RUN_FLAGS.filter((f) => f.methods.includes(method));
    return (
      <div className={`flex min-w-0 flex-col gap-2.5 p-3 ${i === 1 ? `border-t sm:border-t-0 sm:border-l ${divider}` : ""}`}>
        <div className="flex items-center gap-2">
          <span className={`h-2 w-2 rounded-full ${sideDot[i]}`} />
          <Caption>{i === 0 ? "Left" : "Right"}</Caption>
          <select className={`${selectClass} ml-auto min-w-0 flex-1 sm:max-w-64`} value={method} onChange={(e) => chooseMethod(i, e.target.value as MethodId)} aria-label={`Method, ${i === 0 ? "left" : "right"}`}>
            {METHOD_OPTIONS.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
          </select>
        </div>
        {side.source !== "warp" ? (
          <>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              {side.source === "ground-truth"
                ? `The ${eyeName} eye rendered directly; the reference for the scores.`
                : warpMode === "center"
                  ? "The center-eye image from which both eyes are synthesized, rendered directly."
                  : "The left eye, rendered directly; the right eye is synthesized from it."}
            </p>
            {SCENE_VIEW_GROUPS.map((g) => (
              <div key={g.caption} className="flex items-center gap-2">
                <Caption className="w-16 shrink-0">{g.caption}</Caption>
                <Segmented
                  className="min-w-0"
                  label={`${g.caption} view, ${i === 0 ? "left" : "right"}`}
                  value={g.views.some((v) => v.id === side.stage) ? side.stage : null}
                  onChange={(stage) => setSide(i, { ...side, stage })}
                  options={g.views.map((v) => ({ value: v.id, label: v.short, title: v.title }))}
                />
              </div>
            ))}
            {VIEW_LEGENDS[side.stage] && <p className="text-[11px] leading-4 text-zinc-500 dark:text-zinc-400">{VIEW_LEGENDS[side.stage]}</p>}
            <Swatches stage={side.stage} />
          </>
        ) : (
          <>
            {/* One choice, shown as two groups so that every view fits: image views and depth views. */}
            {VIEW_GROUPS.map((g) => (
              <div key={g.caption} className="flex items-center gap-2">
                <Caption className="w-11">{g.caption}</Caption>
                <Segmented
                  className="min-w-0"
                  label={`${g.caption} view, ${i === 0 ? "left" : "right"}`}
                  value={g.views.some((v) => v.id === side.stage) ? side.stage : null}
                  onChange={(stage) => setSide(i, { ...side, stage })}
                  options={g.views.map((v) => {
                    const ok = viewAvailable(method, v.id, side.run);
                    const why = v.id === "grid" ? "Only mesh-based warping uses a grid"
                      : v.id === "iterations" ? "Only iterative warping uses fixed-point iteration"
                      : v.id === "writecount" ? "Only our method and 2×2 splatting use atomic-min updates"
                      : method === "mesh" ? "Mesh-based warping has no forward pass or depth filling pass"
                      : "Needs scanline depth filling and depth-aware pull–push";
                    return { value: v.id, label: v.short, disabled: !ok, title: ok ? undefined : why };
                  })}
                />
              </div>
            ))}
            {VIEW_LEGENDS[side.stage] && <p className="text-[11px] leading-4 text-zinc-500 dark:text-zinc-400">{VIEW_LEGENDS[side.stage]}</p>}
            <Swatches stage={side.stage} />
            {side.stage === "pyramid" && (
              <PyramidControls
                side={i}
                view={side.pyramid}
                getInfo={pyramidInfo[i]}
                depthAware={side.run.depthAware}
                attachStrip={(canvas) => rendererRef.current?.attachPyramidStrip(i, canvas)}
                onChange={(pyramid) => setSide(i, { ...side, pyramid })}
              />
            )}
            {method === "mesh" && (
              <div className="flex flex-wrap items-center gap-2">
                <Caption className="w-11">Grid</Caption>
                <Segmented
                  label={`Grid, ${i === 0 ? "left" : "right"}`}
                  value={!side.run.adaptiveGrid ? "regular" : side.run.collinearGrid ? "collinear" : "adaptive"}
                  onChange={(kind) => setSide(i, { ...side, run: { ...side.run, adaptiveGrid: kind !== "regular", collinearGrid: kind === "collinear" } })}
                  options={[
                    { value: "regular", label: "Regular", title: "One vertex every n source pixels" },
                    { value: "adaptive", label: "Depth range", title: "Adaptive: cells of up to n × n pixels where the source depth is nearly constant (Didyk et al. 2010)" },
                    { value: "collinear", label: "Collinearity", title: "Adaptive: cells of up to n × n pixels where the pixels form a nearly planar surface (Schollmeyer et al. 2017)" },
                  ]}
                />
                <Segmented
                  label={`Cell size, ${i === 0 ? "left" : "right"}`}
                  value={String(side.run.gridSize)}
                  onChange={(n) => setSide(i, { ...side, run: { ...side.run, gridSize: Number(n) } })}
                  options={GRID_SIZES.map((n) => ({ value: String(n), label: `${n}×${n}`, title: side.run.adaptiveGrid ? `Cells of up to ${n} × ${n} pixels` : `One vertex every ${n} source pixels` }))}
                />
              </div>
            )}
            <details className="group text-xs text-zinc-600 dark:text-zinc-400">
              <summary className="flex min-h-7 cursor-pointer list-none items-center gap-1 select-none hover:text-zinc-900 dark:hover:text-white">
                <span className="transition-transform group-open:rotate-90">›</span> Pipeline stages
                {flags.some((f) => side.run[f.key] === f.off) && <span className="ml-1 rounded bg-amber-100 px-1.5 text-[10px] font-medium text-amber-800 dark:bg-amber-900/40 dark:text-amber-300">modified</span>}
              </summary>
              <div className={`mt-2 grid gap-1.5 pl-3 ${twoCols}`}>
                {flags.map((f) => (
                  <label key={f.key} className="flex cursor-pointer items-center gap-2">
                    <input
                      type="checkbox"
                      className="rounded border-zinc-300 text-blue-600 focus:ring-blue-500 dark:border-zinc-600 dark:bg-zinc-800"
                      checked={side.run[f.key] !== f.off}
                      onChange={(e) => {
                        const run = { ...side.run, [f.key]: e.target.checked !== f.off };
                        setSide(i, { ...side, run, stage: viewAvailable(method, side.stage, run) ? side.stage : "inpainted" });
                      }}
                    />
                    {f.label}
                  </label>
                ))}
              </div>
            </details>
          </>
        )}
      </div>
    );
  };

  // Full screen: the view box takes the whole screen; the page's fullscreen where available.
  // Real full screen where the browser has it: the Fullscreen API, prefixed on iPad Safari. The
  // iPhone has none for page elements; there the view fills the window (viewport-fit=cover).
  const enterImmersive = () => {
    setImmersive(true);
    // On a touch screen the back gesture or button closes full screen instead of leaving the page:
    // full screen is a history entry of its own.
    if (isTouch && !history.state?.pvwFullScreen) history.pushState({ ...(history.state ?? {}), pvwFullScreen: true }, "");
    const box = boxRef.current as (HTMLDivElement & { webkitRequestFullscreen?: () => Promise<void> | void }) | null;
    const lockLandscape = () => (screen.orientation as ScreenOrientation & { lock?: (o: string) => Promise<void> }).lock?.("landscape").catch(() => {});
    if (box && document.fullscreenEnabled) {
      box.requestFullscreen({ navigationUI: "hide" }).then(lockLandscape).catch(() => {});
    } else if (box?.webkitRequestFullscreen && (document as WebkitDocument).webkitFullscreenEnabled) {
      try { void Promise.resolve(box.webkitRequestFullscreen()).catch(() => {}); } catch { /* the window-filling view stays */ }
    }
  };
  const exitRef = useRef(() => {});
  const exitImmersive = () => {
    setImmersive(false);
    setGyro(false);
    setPanelOpen(false);
    setSprint(false);
    releaseStick();
    // Closed by a button, Escape or the end of the browser's full screen: drop its history entry.
    if (history.state?.pvwFullScreen) history.back();
    const doc = document as WebkitDocument;
    if (document.fullscreenElement) void document.exitFullscreen().catch(() => {});
    else if (doc.webkitFullscreenElement) doc.webkitExitFullscreen?.();
  };
  exitRef.current = exitImmersive;
  useEffect(() => {
    const doc = document as WebkitDocument;
    const onChange = () => { if (!document.fullscreenElement && !doc.webkitFullscreenElement) exitRef.current(); };
    document.addEventListener("fullscreenchange", onChange);
    document.addEventListener("webkitfullscreenchange", onChange);
    return () => {
      document.removeEventListener("fullscreenchange", onChange);
      document.removeEventListener("webkitfullscreenchange", onChange);
    };
  }, []);
  useEffect(() => {
    if (!immersive) return;
    // No page scrolling behind the view; Escape leaves where the browser has no fullscreen.
    const root = document.documentElement;
    const overflow = root.style.overflow, overscroll = root.style.overscrollBehavior;
    root.style.overflow = "hidden";
    // No pull-to-refresh (Chrome on Android) from a swipe in the full-screen view.
    root.style.overscrollBehavior = "none";
    // The back gesture or button removed full screen's history entry.
    const onPop = () => { if (!history.state?.pvwFullScreen) exitImmersive(); };
    window.addEventListener("popstate", onPop);
    // Escape closes the controls drawer first.
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (panelOpenRef.current) setPanelOpen(false);
      else exitImmersive();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      root.style.overflow = overflow;
      root.style.overscrollBehavior = overscroll;
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("popstate", onPop);
    };
  }, [immersive]);
  const [portrait, setPortrait] = useState(false);
  useEffect(() => {
    const check = () => setPortrait(window.innerHeight > window.innerWidth);
    check();
    window.addEventListener("resize", check);
    return () => window.removeEventListener("resize", check);
  }, []);
  // The scores of a side in one line, for the corners of the full-screen view.
  const cornerLabel = (i: 0 | 1) => {
    const info = sideInfo(i);
    const psnr = info.metrics?.[0]?.find((m) => m.label === "PSNR")?.value;
    return `${info.title}${psnr ? ` · ${psnr}` : ""}`;
  };
  const overlayButton = "flex h-9 shrink-0 items-center gap-1.5 rounded-lg bg-black/55 px-2.5 text-xs font-medium text-white ring-1 ring-white/15 backdrop-blur-sm active:bg-black/75";

  const touchButton = "flex h-10 w-10 items-center justify-center rounded-lg bg-black/50 text-white ring-1 ring-white/15 backdrop-blur-sm active:bg-black/70";

  // The controls: above and below the view on the page, in a drawer over it in full screen.
  const controlsTop = (
    <>
      {/* Header: scene and comparison. */}
      <div className={`${bar} border-b ${divider}`}>
        <fieldset disabled={locked} className={`flex min-w-0 ${lockedLook}`}>
        <Segmented
          label="Scene"
          value={sceneId}
          onChange={(id) => void selectScene(id)}
          options={(Object.keys(SCENES) as SceneId[]).map((id) => ({ value: id, label: SCENES[id].label, title: phoneMode ? SCENES[id].phoneSize : SCENES[id].size, disabled: status.kind !== "ready" || !!sceneLoad }))}
        />
        </fieldset>
        <button
          type="button"
          className={`${quietButton} ml-auto`}
          disabled={status.kind !== "ready" || !sceneId}
          onClick={() => (tour ? endTour() : setTour({ index: 0, playing: true, restore: sides }))}
          title="Step through the passes of the method on the current view"
        >
          <Icon name={tour ? "stop" : "play"} className="h-3 w-3" />
          {tour ? "End walkthrough" : "Walk through the pipeline"}
        </button>
        <label className={`flex min-w-0 items-center gap-2 ${lockedLook}`}>
          <Caption>Compare</Caption>
          <select className={`${selectClass} min-w-0`} disabled={locked} value={comparison} onChange={(e) => chooseComparison(e.target.value)}>
            <optgroup label="Methods">
              {COMPARISONS.map((p, k) => <option key={p.name} value={`c${k}`}>{p.name}</option>)}
            </optgroup>
            <optgroup label="Ablations of ours">
              {ABLATIONS.map((p, k) => <option key={p.name} value={`a${k}`}>{p.name}</option>)}
            </optgroup>
            {comparison === "custom" && <option value="custom">Custom</option>}
          </select>
        </label>
      </div>

      {/* What each side of the divider shows, above the view rather than over it. */}
      {status.kind === "ready" && <SideInfoBar left={sideInfo(tour ? 1 : 0)} right={tour ? undefined : sideInfo(1)} reserveRows={1} />}
    </>
  );
  const controlsBottom = (
    <>
      {locked && <p className={`border-b px-3 py-2 text-xs text-zinc-600 dark:text-zinc-400 ${divider}`}>The settings are locked while the walkthrough runs; end it to change them.</p>}
      <fieldset disabled={locked} className={`m-0 min-w-0 border-0 p-0 ${lockedLook}`}>
      {/* One column in the full-screen drawer, which is too narrow for two. */}
      <div className={`grid grid-cols-1 border-b ${twoCols} ${divider}`}>
        {sidePanel(0)}
        {sidePanel(1)}
      </div>

      {/* Footer: camera, IPD, error gain, settings. */}
      <div className={bar}>
        <div className="flex flex-wrap items-center gap-2">
          <Caption>Camera</Caption>
          <Segmented
            label="Camera"
            value={cameraMode}
            onChange={(m) => {
              if (m === "track") { void toggleTrack(); return; }
              stopTrack();
              setAutoMove(m === "sway");
            }}
            options={[
              { value: "still", label: "Fixed" },
              { value: "sway", label: "Side-to-side" },
              { value: "track", label: "Paper track", title: "The camera track of the paper's timing measurements", disabled: !sceneId },
            ]}
          />
          <button type="button" className={quietButton} onClick={resetCamera} title="Back to the scene's default view">↺ Reset view</button>
          <button type="button" className={quietButton} onClick={copyViewLink} disabled={!sceneId} title="Copy a link that opens the demo at this view">{linkCopied ? "Link copied" : "Copy view link"}</button>
        </div>
        {/* Interpupillary distance; 65 mm, --warp-offset 0.065 of the paper's application. */}
        <ValueSlider className="min-w-60 flex-1" label="IPD" value={Math.round(ipd * 1000)} min={20} max={600} step={1} defaultValue={65} unit=" mm" onChange={(mm) => setIpd(mm / 1000)} />
        {ipdWarning && (
          <p role="status" className="order-last flex basis-full items-start gap-1.5 rounded-md bg-amber-50 px-2.5 py-1.5 text-xs text-amber-900 dark:bg-amber-900/30 dark:text-amber-200">
            <svg viewBox="0 0 24 24" className="mt-px h-3.5 w-3.5 shrink-0" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 3 2 21h20L12 3zM12 10v5M12 18h.01" /></svg>
            <span>{ipdWarning}</span>
          </p>
        )}
        {showsError && (
          <ValueSlider className="min-w-52" label="Error gain" value={errorScale} min={1} max={32} step={1} defaultValue={8} unit="×" onChange={setErrorScale} />
        )}
        <button type="button" className={`${quietButton} ${settingsOpen ? "bg-zinc-100 text-zinc-900 dark:bg-zinc-800 dark:text-white" : ""}`} aria-expanded={settingsOpen} onClick={() => setSettingsOpen((o) => !o)}>
          <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0" /><circle cx="16" cy="6" r="2" /><circle cx="10" cy="12" r="2" /><circle cx="18" cy="18" r="2" /></svg>
          Settings
        </button>
        <button type="button" className={`${quietButton} ${profilerOpen ? "bg-zinc-100 text-zinc-900 dark:bg-zinc-800 dark:text-white" : ""}`} aria-expanded={profilerOpen} onClick={() => setProfilerOpen((o) => !o)} title="GPU time of every pass, and the render graph">
          <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2" /></svg>
          Profiler
        </button>
      </div>

      {settingsOpen && <DiagnosticsPanel describe={() => describeViewRef.current()} readPyramid={async () => {
        logDiagnostic("pyramid: reading the pull levels of the left side");
        const r = rendererRef.current;
        if (!r) { logDiagnostic("pyramid: no renderer"); return; }
        const timeout = new Promise<string[]>((resolve) => window.setTimeout(() => resolve(["pyramid: no result after 5 s"]), 5000));
        try {
          for (const l of await Promise.race([r.readPyramid(0), timeout])) logDiagnostic(l);
        } catch (err) {
          logDiagnostic(`pyramid: ${err instanceof Error ? err.message : String(err)}`);
        }
      }} />}
      {settingsOpen && (
        <div className={`grid grid-cols-1 gap-x-6 gap-y-3 border-t px-3 py-3 ${twoCols} ${divider}`}>
          <div className="flex flex-wrap items-center gap-2.5">
            <Caption>Warping</Caption>
            <Segmented
              label="Warping"
              value={warpMode}
              onChange={setWarpMode}
              options={[
                { value: "lateral", label: "Lateral", title: "The left eye is rendered and the right eye is synthesized from it" },
                { value: "center", label: "Center", title: "A center-eye image is rendered and both eyes are synthesized from it" },
              ]}
            />
            {warpMode === "center" && (
              <div className="flex items-center gap-2">
                <Caption>Eye</Caption>
                <Segmented
                  label="Synthesized eye"
                  value={targetEye}
                  onChange={setTargetEye}
                  options={[
                    { value: "left", label: "Left" },
                    { value: "right", label: "Right" },
                  ]}
                />
              </div>
            )}
          </div>
          <div className="flex items-center gap-3">
            <ValueSlider className="min-w-0 flex-1" label="Render scale" value={Math.round(shownScale * 100)} min={25} max={100} step={5} defaultValue={100} unit=" %" onChange={(p) => { setAutoScale(false); setScale(p / 100); }} />
            <label className="flex shrink-0 cursor-pointer items-center gap-1.5 text-xs text-zinc-600 dark:text-zinc-400" title="Lower the resolution while the frame rate is below about 30 fps, and raise it again when there is headroom">
              <input type="checkbox" className="rounded border-zinc-300 text-blue-600 focus:ring-blue-500 dark:border-zinc-600 dark:bg-zinc-800" checked={autoScale} onChange={(e) => setAutoScale(e.target.checked)} />
              Auto
            </label>
          </div>
          {currentScene && (
            <label className="flex items-center gap-2.5">
              <Caption>Area lights</Caption>
              <select
                className={`${selectClass} min-w-0 flex-1`}
                value={areaLights}
                onChange={(e) => {
                  const p = e.target.value as AreaLightProfile;
                  setAreaLights(p);
                  currentScene.setAreaLights(p);
                }}
              >
                <option value="vr">VR letters</option>
                <option value="vr-sculpture">VR letters + sculpture fill (teaser)</option>
                <option value="none">None</option>
              </select>
            </label>
          )}
          {currentScene && (
            <label className="flex cursor-pointer items-center gap-2.5">
              <Caption>Sky</Caption>
              <input
                type="checkbox"
                className="rounded border-zinc-300 text-blue-600 focus:ring-blue-500 dark:border-zinc-600 dark:bg-zinc-800"
                checked={paperSky}
                onChange={(e) => {
                  setPaperSky(e.target.checked);
                  currentScene.setSky(e.target.checked);
                }}
              />
              <span className="text-xs text-zinc-600 dark:text-zinc-400">Environment map</span>
            </label>
          )}
          {currentScene?.groups.includes("tree") && (
            <label className="flex cursor-pointer items-center gap-2.5">
              <Caption>Tree</Caption>
              <input
                type="checkbox"
                className="rounded border-zinc-300 text-blue-600 focus:ring-blue-500 dark:border-zinc-600 dark:bg-zinc-800"
                checked={tree}
                onChange={(e) => {
                  setTree(e.target.checked);
                  currentScene.setGroupVisible("tree", e.target.checked);
                  logDiagnostic(`tree ${e.target.checked ? "shown" : "hidden"}`);
                }}
              />
              <span className="text-xs text-zinc-600 dark:text-zinc-400">Cypress (as in the paper's figures)</span>
            </label>
          )}
          <div className="flex flex-col gap-1 sm:col-span-2">
            {/* Sec. V-A, Eq. 6: the source frustum is widened toward the target view(s), so the
                band at the frame edge that the source does not see receives samples. */}
            <ValueSlider
              className="sm:max-w-[calc(50%-0.75rem)]"
              plainLabel
              labelWidth="w-24 sm:w-36"
              label="Source widening s"
              display={<>Source widening <i>s</i></>}
              value={widening}
              min={0}
              max={1}
              step={0.05}
              decimals={2}
              defaultValue={WIDENING_DEFAULT[warpMode]}
              unit=""
              onChange={setWidening}
            />
            <p className="text-[11px] leading-4 text-zinc-500">
              Widens the rendered source toward the {warpMode === "center" ? "eyes" : "right eye"}, so the band along the frame edge that the source cannot see is filled with real samples instead of inpainting. 0 turns it off. The default is that of the static results: 0.35 for lateral warping, 0 for center warping, where α and the pull-back already widen the view.
            </p>
          </div>
          {warpMode === "center" && (
            <div className={`grid grid-cols-1 gap-x-6 gap-y-2.5 sm:col-span-2 ${twoCols}`}>
              {/* Sec. V-B: tan(theta_C) = alpha * tan(theta); the center view keeps the angular
                  density of the eyes, so it is alpha times as wide. */}
              <ValueSlider
                plainLabel
                labelWidth="w-24 sm:w-36"
                label="Center field of view α"
                display={<>Center field of view <i>α</i></>}
                value={centerAlpha}
                min={1}
                max={1.5}
                step={0.01}
                decimals={2}
                defaultValue={1.05}
                unit=""
                onChange={setCenterAlpha}
              />
              <ValueSlider
                plainLabel
                labelWidth="w-24 sm:w-36"
                label="Center pull-back"
                value={centerZOffset}
                min={0}
                max={1}
                step={0.05}
                decimals={2}
                defaultValue={0.5}
                unit=""
                onChange={setCenterZOffset}
              />
              <p className="text-[11px] leading-4 text-zinc-500 sm:col-span-2">
                The center camera sits between the eyes with its horizontal field of view widened by α, and is moved back by the given fraction of (IPD / 2) · tan θ<sub>h</sub>. Both eyes are synthesized from it; the scores are for the eye selected above.
              </p>
            </div>
          )}
          {/* Advanced: the depth tolerances (supplementary Eq. 1 and 3), collapsed by default. */}
          <details className="group sm:col-span-2">
            <summary className="flex cursor-pointer list-none items-center gap-1.5 text-xs text-zinc-600 select-none hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-white">
              <span className="transition-transform group-open:rotate-90">›</span>
              <Caption>Advanced</Caption>
              <span>depth tolerances</span>
              {thresholdsChanged && <span className="ml-1 rounded bg-amber-100 px-1.5 text-[10px] font-medium text-amber-800 dark:bg-amber-900/40 dark:text-amber-300">modified</span>}
            </summary>
            <div className={`mt-3 grid grid-cols-1 gap-x-6 gap-y-2.5 pl-3 ${twoCols}`}>
              {THRESHOLD_FIELDS.map((f) => (
                <ValueSlider
                  key={f.key}
                  plainLabel
                  labelWidth="w-24 sm:w-36"
                  label={`${f.label} t${f.symbol ? ` ${f.symbol}` : ""}`}
                  display={<>{f.label} <i>t</i>{f.symbol && <sub>{f.symbol}</sub>}</>}
                  value={thresholds[f.key]}
                  min={f.min}
                  max={f.max}
                  step={0.001}
                  decimals={3}
                  defaultValue={DEFAULT_THRESHOLDS[f.key]}
                  unit=""
                  onChange={(v) => setThresholds((t) => ({ ...t, [f.key]: v }))}
                />
              ))}
              <p className="text-[11px] leading-4 text-zinc-500 sm:col-span-2">
                Relative depth tolerances of supplementary Eq. 1; the defaults are those of the paper (Table 1). The pull–push uses min(t · 2<sup>l</sup>, 0.1) at level l. The static results below always use the defaults.
                {thresholdsChanged && (
                  <button type="button" className="ml-2 font-medium text-blue-600 hover:underline dark:text-blue-400" onClick={() => setThresholds(DEFAULT_THRESHOLDS)}>
                    Reset all
                  </button>
                )}
              </p>
            </div>
          </details>
          {stats && (
            <p className="font-mono text-[11px] text-zinc-500 sm:col-span-2">
              {stats.width} × {stats.height}
              {stats.sourceWidth !== stats.width && ` · ${warpMode === "center" ? "center view" : "source"} ${stats.sourceWidth} × ${stats.height}`}
            </p>
          )}
        </div>
      )}

      {profilerOpen && <ProfilerPanel read={readProfile} lanes={profileLanes} />}
      </fieldset>

      {/* How to use it, below the view rather than over it. */}
      {(
        <div className={`hidden flex-wrap items-center gap-x-3 gap-y-1 border-t bg-zinc-50 px-3 py-2 text-[11px] text-zinc-500 sm:flex dark:bg-zinc-900/60 dark:text-zinc-400 ${divider}`}>
          {!tour && <span>Drag the handle to compare</span>}
          <span>Drag the view to look around</span>
          <span><Kbd>W</Kbd> <Kbd>A</Kbd> <Kbd>S</Kbd> <Kbd>D</Kbd> move</span>
          <span><Kbd>Q</Kbd> <Kbd>E</Kbd> down / up</span>
          <span><Kbd>Shift</Kbd> faster</span>
        </div>
      )}
    </>
  );

  return (
    <div className={`${card} my-6`}>
      {/* On a phone the controls are only in the full-screen view, in its drawer: the page shows
          the view and a button that opens it. */}
      {!immersive && !phoneMode && controlsTop}
      <div
        ref={boxRef}
        tabIndex={0}
        // Without WebGPU the view holds the help text instead, which needs more height than a
        // phone gives a 16:9 view.
        className={`${immersive ? "safe-area fixed inset-0 z-[100] h-[100dvh] w-screen" : `relative aspect-video w-full ${started && status.kind === "error" ? "min-h-[26rem]" : ""}`} overflow-hidden bg-zinc-950 outline-none select-none [-webkit-touch-callout:none] [-webkit-user-select:none] focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-inset`}
        // A long press on the view or its buttons would select text or open the callout menu.
        onContextMenu={(e) => e.preventDefault()}
        onKeyDown={(e) => {
          // Typing in a field of the controls drawer does not move the camera.
          if (e.target instanceof HTMLElement && e.target.closest("input, select, textarea")) return;
          const k = e.key.toLowerCase();
          if (["w", "a", "s", "d", "q", "e", "shift", "arrowup", "arrowdown", "arrowleft", "arrowright"].includes(k)) {
            keys.current.add(k);
            e.preventDefault();
          }
        }}
        onKeyUp={(e) => keys.current.delete(e.key.toLowerCase())}
        onBlur={() => keys.current.clear()}
      >
        <canvas
          ref={canvasRef}
          className="block h-full w-full touch-none select-none"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
        />
        {status.kind === "ready" && (
          <>
            {!tour && <DividerHandle position={split} />}
            {/* The color key of a view with discrete colors, over its side of the view. */}
            {([0, 1] as const).map((i) => VIEW_SWATCHES[sides[i].stage] && (
              <div
                key={`key${i}`}
                aria-hidden="true"
                className={`pointer-events-none absolute ${immersive ? "top-[calc(max(0.5rem,var(--sa-t,0px))+4.75rem)]" : "bottom-2"} ${i === 0 ? "left-[max(0.5rem,var(--sa-l,0px))]" : "right-[max(0.5rem,var(--sa-r,0px))]"} max-w-[45%] rounded-md bg-black/60 px-2 py-1 backdrop-blur-sm`}
              >
                <Swatches stage={sides[i].stage} onImage />
              </div>
            ))}
            {immersive ? (
              <>
                {/* Full screen: what each side shows, the comparison, the walkthrough and exit. */}
                {/* On a narrow screen the buttons show only their icons and the comparison takes the
                    remaining width, so that the bar never runs past the screen edge. */}
                <div className="pointer-events-none absolute top-[max(0.5rem,var(--sa-t,0px))] right-[max(0.5rem,var(--sa-r,0px))] left-[max(0.5rem,var(--sa-l,0px))] flex items-start gap-2">
                  <div className="pointer-events-auto ml-auto flex max-w-full min-w-0 items-center gap-1.5">
                    <select className="h-9 w-44 min-w-0 shrink rounded-lg bg-black/55 px-2 text-xs text-white ring-1 ring-white/15 backdrop-blur-sm disabled:opacity-50" disabled={locked} value={comparison} onChange={(e) => chooseComparison(e.target.value)} aria-label="Comparison">
                      <optgroup label="Methods">{COMPARISONS.map((p, k) => <option key={p.name} value={`c${k}`}>{p.name}</option>)}</optgroup>
                      <optgroup label="Ablations of ours">{ABLATIONS.map((p, k) => <option key={p.name} value={`a${k}`}>{p.name}</option>)}</optgroup>
                      {comparison === "custom" && <option value="custom">Custom</option>}
                    </select>
                    <button type="button" className={overlayButton} onClick={() => (tour ? endTour() : setTour({ index: 0, playing: true, restore: sides }))} aria-label={tour ? "End walkthrough" : "Walk through the pipeline"}>
                      <Icon name={tour ? "stop" : "play"} className="h-3 w-3" /><span className="hidden min-[520px]:inline">{tour ? "End" : "Walkthrough"}</span>
                    </button>
                    {gyroAvailable && (
                      <button type="button" className={`${overlayButton} ${gyro ? "bg-blue-600/80 ring-blue-300/60" : ""}`} onClick={() => void toggleGyro()} aria-label="Gyroscope" aria-pressed={gyro} title="Look around by turning the phone">
                        <Icon name="gyro" className="h-4 w-4" />
                      </button>
                    )}
                    <button type="button" className={overlayButton} onClick={() => setPanelOpen(true)} aria-label="Controls" aria-expanded={panelOpen}>
                      <Icon name="sliders" className="h-3.5 w-3.5" /><span className="hidden min-[520px]:inline">Controls</span>
                    </button>
                    <button type="button" className={overlayButton} onClick={exitImmersive} aria-label="Leave full screen"><Icon name="close" /></button>
                  </div>
                </div>
                {(tour ? ([1] as const) : ([0, 1] as const)).map((i) => (
                  <span key={i} className={`pointer-events-none absolute top-[calc(max(0.5rem,var(--sa-t,0px))+2.75rem)] ${i === 0 ? "left-[max(0.5rem,var(--sa-l,0px))]" : "right-[max(0.5rem,var(--sa-r,0px))]"} max-w-[45%] truncate rounded-md bg-black/55 px-2 py-1 text-[11px] text-white backdrop-blur-sm`}>
                    <span className={`mr-1.5 inline-block h-2 w-2 rounded-full ${sideDot[i]}`} />{cornerLabel(i)}
                  </span>
                ))}
                {panelOpen && (
                  // The page's controls, scrollable: across the screen on a phone held upright, at
                  // the right beside the view otherwise.
                  <div className="absolute inset-y-0 right-0 z-20 flex w-full flex-col pt-[var(--sa-t,0px)] pr-[var(--sa-r,0px)] pb-[var(--sa-b,0px)] max-sm:pl-[var(--sa-l,0px)] bg-white text-zinc-900 shadow-2xl ring-1 ring-black/10 select-text sm:w-[26rem] dark:bg-zinc-950 dark:text-zinc-100 dark:ring-white/10" role="dialog" aria-label="Controls">
                    <div className={`flex items-center gap-2 border-b px-3 py-2 ${divider}`}>
                      <span className="text-sm font-semibold">Controls</span>
                      <button type="button" className={`${quietButton} ml-auto`} onClick={() => setPanelOpen(false)} aria-label="Close the controls"><Icon name="close" /></button>
                    </div>
                    <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
                      {controlsTop}
                      {controlsBottom}
                    </div>
                  </div>
                )}
                {portrait && isTouch && (
                  <span className="pointer-events-none absolute top-1/2 left-1/2 -translate-x-1/2 translate-y-10 rounded-md bg-black/60 px-2.5 py-1 text-xs whitespace-nowrap text-zinc-200">Turn the phone sideways for a wider view</span>
                )}
              </>
            ) : phoneMode ? (
              <div className="absolute inset-0 flex items-center justify-center bg-black/35">
                <button type="button" className="flex items-center gap-2 rounded-lg bg-white px-4 py-2.5 text-sm font-semibold text-zinc-900 shadow active:bg-zinc-200" onClick={enterImmersive}>
                  <Icon name="expand" className="h-3.5 w-3.5" /> Open live demo
                </button>
              </div>
            ) : (
              <button type="button" className={`${overlayButton} absolute top-2 right-2 px-2`} onClick={enterImmersive} aria-label="Full screen" title="Full screen">
                <Icon name="expand" />
              </button>
            )}
            <div className={`absolute right-[max(0.625rem,var(--sa-r,0px))] bottom-[max(0.625rem,var(--sa-b,0px))] grid grid-cols-3 gap-1 ${isTouch || phoneMode ? "hidden" : "sm:hidden"}`}>
              <span />
              <button type="button" aria-label="Move forward" className={touchButton} {...hold("w")}><Icon name="up" /></button>
              <span />
              <button type="button" aria-label="Move left" className={touchButton} {...hold("a")}><Icon name="left" /></button>
              <button type="button" aria-label="Move back" className={touchButton} {...hold("s")}><Icon name="down" /></button>
              <button type="button" aria-label="Move right" className={touchButton} {...hold("d")}><Icon name="right" /></button>
            </div>
            {/* Up and down, the E and Q keys. */}
            <div className={`absolute bottom-[max(0.625rem,var(--sa-b,0px))] left-[max(0.625rem,var(--sa-l,0px))] flex flex-col gap-1 ${isTouch || phoneMode ? "hidden" : "sm:hidden"}`}>
              <button type="button" aria-label="Move up" className={touchButton} {...hold("e")}><Icon name="rise" /></button>
              <button type="button" aria-label="Move down" className={touchButton} {...hold("q")}><Icon name="sink" /></button>
            </div>
            {immersive && isTouch && (
              <>
                {/* Left: the movement stick. */}
                <div className="absolute bottom-[max(0.625rem,var(--sa-b,0px))] left-[max(0.625rem,var(--sa-l,0px))] flex h-28 w-28 touch-none items-center justify-center rounded-full bg-black/35 ring-1 ring-white/20 backdrop-blur-sm" role="group" aria-label="Movement stick" {...stickHandlers}>
                  <div ref={knobRef} className="pointer-events-none h-12 w-12 rounded-full bg-white/70 shadow ring-1 ring-black/20" />
                </div>
                {/* Right: up and down (held) and sprint (a toggle, which leaves the thumb free to look). */}
                <div className="absolute right-[max(0.625rem,var(--sa-r,0px))] bottom-[max(0.625rem,var(--sa-b,0px))] flex items-end gap-2">
                  <div className="flex flex-col gap-2">
                    <button type="button" aria-label="Move up" className={touchButton} {...hold("e")}><Icon name="rise" /></button>
                    <button type="button" aria-label="Move down" className={touchButton} {...hold("q")}><Icon name="sink" /></button>
                  </div>
                  <button type="button" aria-label="Sprint" aria-pressed={sprint} className={`flex h-14 w-14 items-center justify-center rounded-full text-white ring-1 backdrop-blur-sm ${sprint ? "bg-blue-600/85 ring-blue-300/60" : "bg-black/50 ring-white/15 active:bg-black/70"}`} onClick={() => setSprint((v) => !v)}>
                    <Icon name="sprint" className="h-5 w-5" />
                  </button>
                </div>
              </>
            )}
          </>
        )}
        {perf && status.kind === "ready" && !(immersive && tour) && (immersive || !phoneMode) && (
          <span className={`pointer-events-none absolute left-1/2 -translate-x-1/2 rounded bg-black/45 px-1.5 py-0.5 text-[10px] text-zinc-300 tabular-nums ${immersive ? (isTouch ? "bottom-[calc(max(0.625rem,var(--sa-b,0px))+7.75rem)] min-[544px]:bottom-[max(0.625rem,var(--sa-b,0px))]" : "bottom-[max(0.625rem,var(--sa-b,0px))]") : "top-2"}`}>
            {perf.still ? "still" : `${Math.round(perf.fps)} fps`} · {perf.width} × {perf.height} · {Math.round(shownScale * 100)} %
          </span>
        )}
        {tour && (
          // The touch controls take the bottom corners (in full screen on a touch screen, and below
          // 640 px on the page). The card sits between them where it fits beside them (544 px:
          // 15 rem of buttons and a card of 15 rem); on a narrower screen it moves above them.
          <div className={`pointer-events-none absolute right-[max(0.625rem,var(--sa-r,0px))] left-[max(0.625rem,var(--sa-l,0px))] flex justify-center ${immersive && isTouch ? "bottom-[calc(max(0.625rem,var(--sa-b,0px))+7.75rem)] min-[544px]:bottom-[max(0.625rem,var(--sa-b,0px))]" : "bottom-2.5 max-sm:bottom-[6.25rem] sm:bottom-3"}`}>
            <div className={`pointer-events-auto rounded-lg bg-black/70 px-3.5 py-2.5 text-zinc-100 ring-1 ring-white/10 backdrop-blur-sm ${immersive && isTouch ? "w-full min-[544px]:w-auto min-[544px]:max-w-[calc(100%-19rem)] min-[544px]:min-w-60" : "max-w-xl"}`}>
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold">{TOUR[tour.index].title}</span>
                <span className="ml-auto text-[11px] text-zinc-400 tabular-nums">{tour.index + 1} / {TOUR.length}</span>
              </div>
              <p className="mt-1 text-xs leading-5 text-zinc-300">{TOUR[tour.index].text}</p>
              <div className="mt-2 flex items-center gap-1.5 text-xs">
                <button type="button" className="rounded px-2 py-1 hover:bg-white/10 disabled:opacity-40" disabled={tour.index === 0} onClick={() => setTour({ ...tour, index: tour.index - 1, playing: false })}>‹ Back</button>
                <button type="button" className="rounded px-2 py-1 hover:bg-white/10" onClick={() => setTour({ ...tour, playing: !tour.playing })}>{tour.playing ? "Pause" : "Play"}</button>
                <button type="button" className="rounded px-2 py-1 hover:bg-white/10 disabled:opacity-40" disabled={tour.index === TOUR.length - 1} onClick={() => setTour({ ...tour, index: tour.index + 1, playing: false })}>Next ›</button>
                <button type="button" className="ml-auto rounded px-2 py-1 text-zinc-400 hover:bg-white/10 hover:text-white" onClick={() => endTour()}>Done</button>
              </div>
            </div>
          </div>
        )}
        {sceneLoad && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-black/60 text-zinc-100 backdrop-blur-sm">
            <span className="text-sm">{sceneLoad.stage}…</span>
            <div className="h-1 w-1/3 overflow-hidden rounded-full bg-white/20">
              <div className="h-full rounded-full bg-white transition-[width]" style={{ width: `${Math.round(sceneLoad.fraction * 100)}%` }} />
            </div>
          </div>
        )}
        {!started && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 p-6 text-center text-zinc-200">
            {/* On a phone the demo opens in full screen, in the same tap, which a browser
                requires for full screen. */}
            <button type="button" className="flex items-center gap-2 rounded-lg bg-white px-4 py-2.5 text-sm font-semibold text-zinc-900 shadow active:bg-zinc-200" onClick={() => { setStarted(true); if (phoneMode) enterImmersive(); }}>
              <Icon name={phoneMode ? "expand" : "play"} className="h-3.5 w-3.5" /> {phoneMode ? "Open live demo" : "Start live demo"}
            </button>
            <p className="max-w-xs text-xs text-zinc-400">{phoneMode ? "Opens in full screen, with all controls under Controls. " : ""}Renders the scene on your GPU with WebGPU. Downloads {(phoneMode ? SCENES.sponza.phoneSize : SCENES.sponza.size).replace(/^About/, "about")}.</p>
          </div>
        )}
        {started && status.kind !== "ready" && (
          <div className="absolute inset-0 overflow-y-auto p-4 text-center text-zinc-200 sm:p-6">
            {/* Full screen has its controls only once the demo runs; this one leaves it before. */}
            {immersive && (
              <button type="button" className={`${overlayButton} absolute top-[max(0.5rem,var(--sa-t,0px))] right-[max(0.5rem,var(--sa-r,0px))]`} onClick={exitImmersive} aria-label="Leave full screen"><Icon name="close" /></button>
            )}
            <div className="flex min-h-full items-center justify-center">
              {status.kind === "loading" ? "Starting WebGPU…" : (
                <div className="max-w-md text-xs sm:text-sm">
                  <p className="mb-2 text-sm font-semibold">The live demo needs WebGPU.</p>
                  <p className="text-zinc-400">{status.message}</p>
                  <p className="mt-2 text-zinc-400">
                    Check what your browser supports at <a className="text-blue-300 underline underline-offset-2" href="https://webgpureport.org/" target="_blank" rel="noopener">webgpureport.org</a>.
                    WebGPU is on by default in recent Chrome and Edge, and in Safari 26. Elsewhere it can be switched on:
                  </p>
                  <ul className="mt-1 space-y-0.5 text-zinc-400">
                    <li>Safari 18: Settings › Apps › Safari › Advanced › Feature Flags › WebGPU</li>
                    <li>Chrome on Android: on from Android 12 with a supported GPU; otherwise <code className="text-zinc-300">chrome://flags/#enable-unsafe-webgpu</code></li>
                    <li>Chrome on Linux: <code className="text-zinc-300">chrome://flags/#enable-unsafe-webgpu</code></li>
                    <li>Firefox: <code className="text-zinc-300">about:config</code> › <code className="text-zinc-300">dom.webgpu.enabled</code> (on Android in Firefox Beta or Nightly)</li>
                  </ul>
                  <p className="mt-2 text-zinc-400">
                    Status per browser and platform: <a className="text-blue-300 underline underline-offset-2" href="https://github.com/gpuweb/gpuweb/wiki/Implementation-Status" target="_blank" rel="noopener">WebGPU implementation status</a>. The pre-rendered results below work without WebGPU.
                  </p>
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {!immersive && !phoneMode && controlsBottom}
    </div>
  );
}

// Settings > Diagnostics: the log of this session (and of the previous one, if the page was closed
// or froze), to copy into a report.
function DiagnosticsPanel({ describe, readPyramid }: { describe: () => string; readPyramid: () => Promise<void> }) {
  const [, setVersion] = useState(0);
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    const off = diagnostics?.subscribe(() => setVersion((v) => v + 1));
    return () => { off?.(); };
  }, []);
  if (!diagnostics) return null;
  const text = diagnostics.text();
  return (
    <details className={`border-t px-3 py-2 text-xs ${divider}`} onToggle={(e) => { if (e.currentTarget.open) { const line = describe(); if (line) logDiagnostic(line); } }}>
      <summary className="cursor-pointer text-zinc-600 select-none dark:text-zinc-400">Diagnostics</summary>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <span className="min-w-48 flex-1 text-zinc-500">Load steps, render sizes, frame rates, GPU errors and the view (as ?pose=), to include in a report.</span>
        <button type="button" className={`${quietButton} ml-auto shrink-0`} title="Logs the values of the coarse pull levels of the left side" onClick={() => { void readPyramid(); }}>
          Pyramid values
        </button>
        <button type="button" className={`${quietButton} shrink-0`} onClick={() => {
          // The view at the moment of copying goes into the report.
          const line = describe();
          if (line) logDiagnostic(line);
          void navigator.clipboard?.writeText(diagnostics?.text() ?? text).then(() => { setCopied(true); window.setTimeout(() => setCopied(false), 1500); });
        }}>
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="mt-2 max-h-56 overflow-auto rounded-md bg-zinc-100 p-2 text-[10px] leading-4 whitespace-pre-wrap text-zinc-700 dark:bg-zinc-900 dark:text-zinc-300">{text || "Nothing logged yet."}</pre>
    </details>
  );
}
