// Real-time WebGPU implementation of the stereo view synthesis pipeline of the paper:
//
//   source eye render -> forward depth projection -> scanline depth filling
//   -> backward color reconstruction -> depth-aware pull-push inpainting
//
// The target eye is also rendered directly as the ground truth, so every frame can be compared
// with the reference. Two independent "runs" of the warp exist, one per side of the split view,
// each with its own configuration (method components, baselines, ablations).

import { cameraToWorld, frustum, invert, multiply, transformPoint, type Mat4, type Vec3 } from "./math";
import { clearCountWgsl, clearPayloadWgsl, copyPayloadWgsl, depthFillWgsl, warpBackwardWgsl, warpForwardCountWgsl, warpForwardWgsl } from "./shaders/warp.wgsl";
import { pullWgsl, pushWgsl } from "./shaders/inpaint.wgsl";
import { displayWgsl, metricsWgsl, pyramidStripWgsl } from "./shaders/display.wgsl";
import { fxaaWgsl } from "./shaders/gltf.wgsl";
import { adaptiveCollinearInitWgsl, adaptiveCollinearReduceWgsl, adaptiveInitWgsl, adaptiveReduceWgsl, adaptiveSelectWgsl, holeMaskAlphaWgsl, iterativeInitWgsl, iterativeReduceWgsl, iterativeSearchWgsl, meshWarpWgsl } from "./shaders/baselines.wgsl";
import type { PassTimer, SceneDrawer } from "./sceneDrawer";
import { logDiagnostic } from "./diagnostics";
import { GpuProfiler, type Lane, type ProfileSnapshot } from "./profiler";
import { gunzipIfNeeded } from "./fetchUtil";

// Warping method (--warp-method): the paper's compute warp, or one of the two baselines of the
// evaluation. The baselines share the inpainting; iterative warping also shares the scanline
// depth filling and the backward pass of the compute warp.
export type WarpMethod = "compute" | "mesh" | "iterative";

export interface RunConfig {
  method: WarpMethod;
  splat2x2: boolean;      // 2x2 depth splatting baseline instead of one pixel per source pixel
  depthFill: boolean;     // scanline depth filling (Sec. IV-B)
  outlierFix: boolean;    // outlier correction of the back-projection depth (Sec. IV-D)
  pointSampling: boolean; // point sampling ablation instead of the depth-aware color filtering
  depthAware: boolean;    // depth-aware pull-push; off = plain Lumigraph pull-push
  // Mesh warp only (--grid-size, --adaptive-grid): source pixels per grid cell, or with the
  // adaptive grid the edge of the largest cell (a power of two, at most 16).
  gridSize: number;
  adaptiveGrid: boolean;
  // Adaptive grid only (--adaptive-grid-criterion): keep a cell whole by the collinearity of its
  // pixels (Schollmeyer et al. 2017) instead of its depth range (Didyk et al. 2010).
  collinearGrid: boolean;
}

export const OURS: RunConfig = { method: "compute", splat2x2: false, depthFill: true, outlierFix: true, pointSampling: false, depthAware: true, gridSize: 1, adaptiveGrid: false, collinearGrid: false };

// adaptiveGridTolerance (render_settings.hpp): the error, in target pixels, up to which a cell of
// the adaptive grid is kept whole.
const ADAPTIVE_GRID_TOLERANCE = 0.5;
const ADAPTIVE_GRID_MAX_LEVELS = 4; // kAdaptiveGridMaxLevels

// The grid the mesh warp draws (graphics_warp.cpp makeSettings): the largest adaptive cell is the
// grid size rounded down to a power of two, at most 16; at 1 the adaptive grid is the regular one.
// The adaptive grid has one-pixel cells where it is divided fully, so its vertex spacing and
// edge-length threshold are those of grid size 1.
export function meshGrid(c: RunConfig) {
  const maxCell = 2 ** Math.floor(Math.log2(Math.min(Math.max(c.gridSize, 1), 16)));
  const adaptive = c.adaptiveGrid && maxCell >= 2;
  return { adaptive, maxCell, gridSize: adaptive ? 1 : Math.max(Math.round(c.gridSize), 1) };
}

export type SideSource = "ground-truth" | "source" | "warp";
// What a warped side shows: the result, the warped image before inpainting (holes black), the
// same with the holes in magenta, the forward-projected depth before depth filling (holes in
// magenta), the depth after filling (holes show their depth guide), the depth after outlier
// correction, or the error against the ground truth. The mesh warp has none of the depth stages.
export type SideStage = "inpainted" | "warped" | "holes" | "forward" | "filled" | "corrected" | "error"
  // One level of the pull-push pyramid (PyramidView).
  | "pyramid"
  // Views of a directly rendered image (ground truth or source): the lit image before FXAA and
  // the targets of the deferred renderer.
  | "lit" | "albedo" | "normal" | "emissive" | "material" | "ao" | "depth"
  // Debug views: disparity (a warped side or a rendered eye), hole types, the mesh grid and the
  // fixed-point steps of iterative warping.
  | "disparity" | "holetypes" | "grid" | "iterations"
  // The forward projection's updates per target pixel (our method and 2x2 splatting).
  | "writecount";

export interface SideConfig {
  source: SideSource;
  stage: SideStage;
  run: RunConfig;
  pyramid?: PyramidView; // the "pyramid" view; DEFAULT_PYRAMID when absent
}

// A level of the pull-push pyramid: the pull side coarsens from the warped image (level 0) to
// 1 x 1, the push side refines back to the inpainted image (level 0). With a sky the pull-push runs
// twice, first for the sky-guided holes and then for the finite-depth ones; pass picks the
// pyramid. Shown as color, or as the depth and validity that alpha carries.
export interface PyramidView {
  phase: "pull" | "push";
  level: number;
  pass: "sky" | "finite";
  show: "color" | "depth";
}
export const DEFAULT_PYRAMID: PyramidView = { phase: "pull", level: 3, pass: "finite", show: "color" };

// Levels of the pyramid of a side, for its controls: their extents, and whether it has a sky pass.
export interface PyramidInfo {
  sizes: [number, number][];
  skyPass: boolean;
}

export interface ViewState {
  position: Vec3;
  yaw: number;
  pitch: number;
  ipd: number;              // eye separation in scene units (meters)
  // Lateral warping synthesizes the right eye from the rendered left eye. Center warping
  // (Sec. V-B) renders a wider center view and synthesizes either eye from it.
  warpMode: "lateral" | "center";
  targetEye: "left" | "right"; // center warping only; lateral warping always targets the right eye
  centerAlpha: number;         // --center-alpha: scale of the horizontal tangents of the center frustum
  centerZOffset: number;       // --center-z-offset: pull-back as a fraction of (ipd / 2) * tan(theta_h)
  widening: number;            // --wider-reference: source widening s (Sec. V-A, Eq. 6), 0..1
  fovY: number;
}

// Scores of the final result of a warped side against the ground truth, in display RGB: the full
// image and the pixels that were holes before inpainting.
export interface SideScores {
  psnr: number;
  holePsnr: number | null;
  holeFraction: number;
}

export interface FrameStats {
  scores: [SideScores | null, SideScores | null];
  width: number;
  height: number;
  sourceWidth: number; // width of the rendered source view; its height is the eye height
}

// Depth tolerances of the warp and the inpainting (supplementary Eq. 1 and 3). The defaults are
// Table 1 of the supplementary material and the defaults of the public repository.
export interface Thresholds {
  sameSurface: number; // t_s, same-surface test of the outlier correction's neighbour pairs
  outlier: number;     // t_o, outlier test of the centre against the pair
  color: number;       // t_c, colour filtering, source visibility and the hole guide search
  pullPush: number;    // t of the depth-aware pull-push; level l uses min(t * 2^l, 0.1)
}
export const DEFAULT_THRESHOLDS: Thresholds = { sameSurface: 0.05, outlier: 0.01, color: 0.1, pullPush: 0.01 };

// Parameter block of one pull or push level: level, its tolerance t_l = min(t * 2^l, 0.1)
// (t at level 0), and the sky mode.
function pullPushBlock(lod: number, skyMode: number, t: number) {
  const b = new ArrayBuffer(16);
  new Int32Array(b, 0, 1)[0] = lod;
  new Float32Array(b, 4, 1)[0] = lod <= 0 ? t : Math.min(t * 2 ** lod, 0.1);
  new Uint32Array(b, 8, 1)[0] = skyMode;
  return b;
}

const WARP_UNIFORM_SIZE = 192;

interface Eye {
  linear: GPUTexture; // before FXAA: the warp source
  color: GPUTexture;  // after FXAA: display and ground truth
  depth: GPUTexture;
  uniform: GPUBuffer;
  viewProj: Mat4;
  written?: Float32Array; // contents of the uniform buffer, to upload only changes
}

// True when two uniform blocks are equal, so that an unchanged block is not uploaded again.
function sameBlock(a: ArrayBufferView | undefined, b: ArrayBufferView) {
  if (!a || a.byteLength !== b.byteLength) return false;
  const x = new Uint32Array(a.buffer, a.byteOffset, a.byteLength / 4), y = new Uint32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  for (let k = 0; k < x.length; ++k) if (x[k] !== y[k]) return false;
  return true;
}

interface ComputeSpec {
  key: string;
  code: string;
  label: string;
  constants?: Record<string, boolean>;
}
interface MeshSpec {
  key: string;
  mesh: true;
  depthAware: boolean;
  adaptive: boolean;
  grid?: boolean; // the debug view of the grid (fsGrid), drawn over the warp's depth
}

interface Dispatch {
  pipeline: GPUComputePipeline;
  bind: GPUBindGroup[];
  x: number;
  y: number;
}

// A named group of dispatches, run as one compute pass so that the profiler can time it. Resource
// names are local to the run ("payload") or name an eye's texture ("source.depth").
interface Stage {
  label: string;
  reads: string[];
  writes: string[];
  detail?: string;
  viewOnly?: SideStage[];    // debug-view work: runs, untimed, only while the side shows one of these views
  beforeRaster?: boolean;    // mesh warp: runs before the raster pass (the adaptive grid)
  dispatches: Dispatch[];
}

interface Run {
  key: string;
  serial: number; // distinguishes a rebuilt run from the one before, for the still-frame check
  config: RunConfig;
  payload: GPUBuffer;
  forwardPayload: GPUBuffer; // the payload before depth filling, for the forward-depth view
  warpUniform: GPUBuffer;
  warped: GPUTexture;
  hole: GPUTexture;
  final: GPUTexture;
  display: GPUTexture; // FXAA(final), as stereo_pipeline.cpp inpaintAndPresent
  // Mesh warping: the raster pass that writes the warped image before the compute dispatches.
  // With the adaptive grid the draw takes its arguments from the cell buffer.
  raster: {
    pipeline: GPURenderPipeline; binds: GPUBindGroup[]; vertexCount: number; indirect: GPUBuffer | null; color: GPUTexture; depth: GPUTexture;
    // The bind group entries, for the grid view's pipeline, and the grid view itself, made the
    // first time it is shown.
    entries: GPUBindGroupEntry[][]; adaptive: boolean;
    grid: { pipeline: GPURenderPipeline; binds: GPUBindGroup[]; color: GPUTexture } | null;
  } | null;
  // Iterative warping: the fixed-point steps per target pixel, for its debug view.
  iterations: GPUBuffer | null;
  // Our method and 2x2 splatting: the updates the forward projection issued per target pixel.
  writeCount: GPUBuffer | null;
  fxaaBind: GPUBindGroup;
  // Levels of the pull-push pyramids, one per pass: pull[0] is the pass input, push[0] its output.
  pyramids: { skyMode: number; pull: GPUTexture[]; push: GPUTexture[] }[];
  levelSizes: [number, number][];
  // Pull-push parameter blocks, rewritten when the threshold changes (pullPushWritten).
  pullPushParams: { buffer: GPUBuffer; lod: number; skyMode: number }[];
  pullPushWritten?: number;
  warpWritten?: Float32Array; // contents of warpUniform, to upload only changes
  stages: Stage[];
  buffers: GPUBuffer[];
  textures: GPUTexture[];
}

function runKey(c: RunConfig) {
  const grid = c.method === "mesh" ? `g${c.gridSize}${c.adaptiveGrid ? (c.collinearGrid ? "c" : "a") : ""}` : "";
  return c.method + [c.splat2x2, c.depthFill, c.outlierFix, c.pointSampling, c.depthAware].map(Number).join("") + grid;
}

export class StereoWarpRenderer {
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private format: GPUTextureFormat;
  readonly timestamps: boolean; // timestamp-query available: per-pass GPU timings

  private displayPipeline!: GPURenderPipeline;
  private fxaaPipeline!: GPURenderPipeline;
  private clearPipeline!: GPUComputePipeline;
  private forwardPipeline!: GPUComputePipeline;
  private countPipeline!: GPUComputePipeline;
  private clearCountPipeline!: GPUComputePipeline;
  private fillPipeline!: GPUComputePipeline;
  private copyPayloadPipeline!: GPUComputePipeline;
  private metricsPipeline!: GPUComputePipeline;
  // Compiled pipelines by name. They are compiled asynchronously ahead of use (warmPipelines), so
  // that compiling never blocks the page: Safari compiles slowly, and a synchronous compile stalls
  // the main thread. A pipeline needed before it is ready is compiled synchronously and logged.
  private pipelines = new Map<string, GPUComputePipeline | GPURenderPipeline>();
  private warming = new Map<string, Promise<void>>();
  private linearSampler: GPUSampler;

  private width = 0;
  private sourceCrop = { x: 0, w: 1 }; // native window of the source view, for its display
  private srcWidth = 0; // source extent; wider than the eye with center warping or source widening
  private height = 0;
  private source!: Eye;
  private target!: Eye;
  private runs: (Run | null)[] = [null, null];
  private displayUniform: GPUBuffer;
  private skyMap: GPUTexture | null = null;
  private metricsUniform: GPUBuffer;
  private displayBind: GPUBindGroup | null = null;
  private partials: GPUBuffer[] = [];
  private readback: GPUBuffer | null = null;
  private readbackPending = false;
  // At most one frame on the GPU: a new frame is encoded only once the previous one has finished,
  // so that a slow GPU (a phone) does not collect a queue of frames and stall the page. The time
  // from submission to completion of each frame is kept for the automatic render scale.
  // Frames submitted and not yet confirmed, by submission time. At most two, where the second
  // hides the delay with which a browser reports a finished frame; more would let a slow GPU
  // collect a queue of frames. On Apple GPUs one: WebKit's WebGPU can break with two command
  // buffers in flight (WebKit bug 311598).
  private pending: number[] = [];
  private maxInFlight = 2;
  // GPU time of each computed frame from two timestamps (the start of its first pass and the end of
  // its last), where timestamp queries are available. The time from submission to the reported
  // completion includes that reporting delay, which on an iPhone made every frame look like 40 ms.
  private frameQuery: GPUQuerySet | null = null;
  private frameQueryResolve: GPUBuffer | null = null;
  private frameQueryReadbacks: GPUBuffer[] = [];
  watchdogFires = 0; // frames not confirmed after 2 s, for the diagnostics log
  private lastKey = "";
  private runSerial = 0;
  private measuredKey = "";
  private lastScene: SceneDrawer | null = null;
  // Whether the last frame was computed or reused from the one before, for the frame-rate readout.
  lastFrame: "computed" | "still" = "computed";
  // When what the frames show last changed (the view, the methods, the scene), not counting the
  // render size.
  contentChangedAt = 0;
  private contentKey = "";
  private gpuFrameMs: number[] = [];
  private profiler: GpuProfiler;
  private frameIndex = 0;

  sides: [SideConfig, SideConfig] = [
    { source: "warp", stage: "inpainted", run: { ...OURS } },
    { source: "ground-truth", stage: "inpainted", run: { ...OURS } },
  ];
  split = 0.5;
  showSplit = true; // the divider line
  errorScale = 8;
  thresholds: Thresholds = { ...DEFAULT_THRESHOLDS };
  // --warp-offset 0.065 and --camera-fov 60 are the defaults of the paper's application.
  view: ViewState = { position: [0, 1.6, 5.5], yaw: 0, pitch: -0.08, ipd: 0.065, warpMode: "lateral", targetEye: "right", centerAlpha: 1.05, centerZOffset: 0.5, widening: 0.35, fovY: (60 * Math.PI) / 180 };
  stats: FrameStats = { scores: [null, null], width: 0, height: 0, sourceWidth: 0 };

  static async create(canvas: HTMLCanvasElement): Promise<StereoWarpRenderer> {
    // The property can exist and be undefined (an insecure context, a browser with WebGPU off).
    if (!navigator.gpu) throw new Error("WebGPU is not available in this browser.");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("No WebGPU adapter was found.");
    const timestamps = adapter.features.has("timestamp-query");
    // rg11b10ufloat-renderable: the emissive target of the G-buffer in 4 bytes instead of 8.
    const features: GPUFeatureName[] = [];
    if (timestamps) features.push("timestamp-query");
    if (adapter.features.has("rg11b10ufloat-renderable")) features.push("rg11b10ufloat-renderable");
    const device = await adapter.requestDevice({ requiredFeatures: features });
    const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
    logDiagnostic(`adapter ${info ? [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" ") : "(no info)"}; features ${features.join(", ") || "none"}; max texture ${device.limits.maxTextureDimension2D}, max buffer ${Math.round(device.limits.maxBufferSize / 2 ** 20)} MiB`);
    device.lost.then((l) => logDiagnostic(`device lost (${l.reason}): ${l.message}`));
    device.addEventListener("uncapturederror", (e) => logDiagnostic(`GPU error: ${(e as GPUUncapturedErrorEvent).error.message.slice(0, 300)}`));
    const context = canvas.getContext("webgpu");
    if (!context) throw new Error("Could not create a WebGPU canvas context.");
    const renderer = new StereoWarpRenderer(device, context, timestamps);
    if (info?.vendor === "apple") renderer.maxInFlight = 1;
    await renderer.createPipelines();
    // Desktop GPUs compile the other variants in the background without a visible cost. On an
    // iPhone the compiling held up every frame for seconds (1.6 s frames for the first 20 s), so
    // touch devices compile a variant only when it is first chosen (ensureRuns).
    if (!window.matchMedia("(pointer: coarse)").matches) void renderer.warmPipelines();
    return renderer;
  }

  private constructor(device: GPUDevice, context: GPUCanvasContext, timestamps: boolean) {
    this.device = device;
    this.context = context;
    this.timestamps = timestamps;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format: this.format, alphaMode: "opaque" });

    this.linearSampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });
    this.displayUniform = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.metricsUniform = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.profiler = new GpuProfiler(device, timestamps);
  }

  // Loads the paper's environment map (public/scenes/sky, written by scripts/build-sky.mjs) and
  // shares it with the loaded scene.
  async loadSkyMap(baseUrl: string) {
    const info: { file: string; width: number; height: number } = await (await fetch(`${baseUrl}sky.json`)).json();
    const data = await gunzipIfNeeded(await (await fetch(baseUrl + info.file)).arrayBuffer());
    const tex = this.device.createTexture({
      size: { width: info.width, height: info.height },
      format: "rgb9e5ufloat",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture({ texture: tex }, data, { bytesPerRow: info.width * 4 }, { width: info.width, height: info.height });
    this.skyMap?.destroy();
    this.skyMap = tex;
    this.external?.setSkyMap?.(tex);
  }

  get lost() {
    return this.device.lost;
  }

  get gpu() {
    return this.device;
  }

  // Whether the scene draws a sky (the paper's --sky); the Sponza profiles have none.
  private get hasSky() {
    return this.external?.sky ?? false;
  }

  // Scene drawn into both eyes; nothing is drawn until one is set.
  private external: SceneDrawer | null = null;
  // The caller owns the scene and destroys it; the renderer destroys the current one on teardown.
  setScene(scene: SceneDrawer | null) {
    this.external = scene;
    if (scene && this.skyMap) scene.setSkyMap?.(this.skyMap);
  }

  // The pipelines of every frame and of our method with its default settings; the others follow
  // in the background.
  private async createPipelines() {
    const d = this.device;
    const fxaa = d.createShaderModule({ code: fxaaWgsl, label: "fxaa" });
    const fxaaPipeline = d.createRenderPipelineAsync({
      layout: "auto",
      vertex: { module: fxaa, entryPoint: "vsFullscreen" },
      fragment: { module: fxaa, entryPoint: "fsMain", targets: [{ format: "rgba16float" }] },
    });
    const display = d.createShaderModule({ code: displayWgsl, label: "display" });
    const displayPipeline = d.createRenderPipelineAsync({
      layout: "auto",
      vertex: { module: display, entryPoint: "vsMain" },
      fragment: { module: display, entryPoint: "fsMain", targets: [{ format: this.format }] },
    });
    const compute = (code: string, label: string) =>
      d.createComputePipelineAsync({ label, layout: "auto", compute: { module: d.createShaderModule({ code, label }), entryPoint: "main" } });
    [this.fxaaPipeline, this.displayPipeline, this.clearPipeline, this.forwardPipeline, this.countPipeline, this.clearCountPipeline, this.fillPipeline, this.copyPayloadPipeline, this.metricsPipeline] = await Promise.all([
      fxaaPipeline, displayPipeline,
      compute(clearPayloadWgsl, "clear payload"),
      compute(warpForwardWgsl, "warp forward"),
      compute(warpForwardCountWgsl, "warp forward write count"),
      compute(clearCountWgsl, "clear write count"),
      compute(depthFillWgsl, "depth scanline fill"),
      compute(copyPayloadWgsl, "copy payload"),
      compute(metricsWgsl, "metrics"),
    ]);
    // Our method with its default settings, the first run shown.
    await Promise.all(this.methodSpecs(OURS).map((spec) => this.warm(spec)));
  }

  // A compute pipeline: its name, shader and pipeline-overridable constants.
  private computeSpec(code: string, label: string, constants?: Record<string, boolean>): ComputeSpec {
    return { key: constants ? `${label} ${JSON.stringify(constants)}` : label, code, label, constants };
  }

  private computeDescriptor(spec: ComputeSpec): GPUComputePipelineDescriptor {
    const constants = spec.constants ? Object.fromEntries(Object.entries(spec.constants).map(([k, v]) => [k, v ? 1 : 0])) : undefined;
    return { label: spec.key, layout: "auto", compute: { module: this.device.createShaderModule({ code: spec.code, label: spec.label }), entryPoint: "main", constants } };
  }

  // Compiles a pipeline in the background, once.
  private warm(spec: ComputeSpec | MeshSpec): Promise<void> {
    if (this.pipelines.has(spec.key)) return Promise.resolve();
    let w = this.warming.get(spec.key);
    if (!w) {
      const compiled: Promise<GPUComputePipeline | GPURenderPipeline> = "mesh" in spec
        ? this.device.createRenderPipelineAsync(this.meshDescriptor(spec))
        : this.device.createComputePipelineAsync(this.computeDescriptor(spec));
      w = compiled.then((p) => { this.pipelines.set(spec.key, p); }, (e: unknown) => logDiagnostic(`compiling ${spec.key} failed: ${String(e)}`));
      this.warming.set(spec.key, w);
    }
    return w;
  }

  private computePipeline(spec: ComputeSpec): GPUComputePipeline {
    let p = this.pipelines.get(spec.key) as GPUComputePipeline | undefined;
    if (!p) {
      logDiagnostic(`compiling ${spec.key} synchronously`);
      p = this.device.createComputePipeline(this.computeDescriptor(spec));
      this.pipelines.set(spec.key, p);
    }
    return p;
  }

  // The pipelines a run of the given method and settings uses; they follow createRun.
  private methodSpecs(c: RunConfig): (ComputeSpec | MeshSpec)[] {
    const specs: (ComputeSpec | MeshSpec)[] = [];
    if (c.method === "mesh") {
      const grid = meshGrid(c);
      specs.push(this.meshSpec(c.depthAware, grid.adaptive), this.computeSpec(holeMaskAlphaWgsl, "hole mask"));
      if (grid.adaptive) {
        specs.push(c.collinearGrid
          ? this.computeSpec(adaptiveCollinearInitWgsl, "adaptive grid collinear init")
          : this.computeSpec(adaptiveInitWgsl, "adaptive grid init"));
        specs.push(c.collinearGrid
          ? this.computeSpec(adaptiveCollinearReduceWgsl, "adaptive grid collinear reduce")
          : this.computeSpec(adaptiveReduceWgsl, "adaptive grid reduce"));
        specs.push(this.computeSpec(adaptiveSelectWgsl(c.collinearGrid), `adaptive grid select${c.collinearGrid ? " collinear" : ""}`));
      }
    } else {
      if (c.method === "iterative") {
        specs.push(this.computeSpec(iterativeInitWgsl, "iterative init"), this.computeSpec(iterativeReduceWgsl, "iterative reduce"),
          this.computeSpec(iterativeSearchWgsl, "iterative search"));
      }
      specs.push(this.computeSpec(warpBackwardWgsl, "warp backward", { USE_DEPTH_AWARE: c.depthAware, ENABLE_DEPTH_SCANLINE_FILL: c.depthFill, POSTFIX_AA_DEPTH_FIX: c.outlierFix }));
    }
    const pp = { USE_DEPTH_AWARE: c.depthAware, ENABLE_DEPTH_SCANLINE_FILL: c.method !== "mesh" && c.depthFill, USE_COMPUTE_WARPING: c.method !== "mesh" };
    specs.push(this.computeSpec(pullWgsl, "pull", pp), this.computeSpec(pushWgsl, "push", pp));
    return specs;
  }

  // Every other pipeline, one after the other in the background: the baselines and the ablations.
  private async warmPipelines() {
    const configs: RunConfig[] = [];
    for (const method of ["compute", "mesh", "iterative"] as const) {
      for (const depthAware of [true, false]) for (const depthFill of [true, false]) for (const outlierFix of [true, false]) {
        for (const adaptiveGrid of method === "mesh" ? [false, true] : [false]) {
          configs.push({ ...OURS, method, depthAware, depthFill, outlierFix, adaptiveGrid, gridSize: adaptiveGrid ? 16 : 1 });
        }
      }
    }
    const specs = [
      ...configs.flatMap((c) => this.methodSpecs(c)),
      ...[["iterative init", iterativeInitWgsl], ["iterative reduce", iterativeReduceWgsl], ["iterative search", iterativeSearchWgsl],
        ["adaptive grid init", adaptiveInitWgsl], ["adaptive grid reduce", adaptiveReduceWgsl], ["adaptive grid select", adaptiveSelectWgsl(false)],
        ["adaptive grid collinear init", adaptiveCollinearInitWgsl], ["adaptive grid collinear reduce", adaptiveCollinearReduceWgsl],
        ["adaptive grid select collinear", adaptiveSelectWgsl(true)]].map(([label, code]) => this.computeSpec(code, label)),
    ];
    for (const spec of specs) await this.warm(spec);
    logDiagnostic(`all ${this.pipelines.size} warp pipelines compiled`);
  }

  private variant(code: string, label: string, constants: Record<string, boolean>) {
    return this.computePipeline(this.computeSpec(code, label, constants));
  }

  resize(width: number, height: number) {
    width = Math.max(16, Math.floor(width));
    height = Math.max(16, Math.floor(height));
    if (width === this.width && height === this.height) return;
    logDiagnostic(`render size ${width} x ${height}`);
    this.destroySized();
    this.width = width;
    this.height = height;
    this.srcWidth = width;
    this.source = this.createEye(width, height);
    this.target = this.createEye(width, height);
    const tiles = Math.ceil(width / 16) * Math.ceil(height / 16);
    this.partials = [0, 1].map(() => this.device.createBuffer({ size: tiles * 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
    this.readback = this.device.createBuffer({ size: tiles * 24, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.readbackPending = false;
  }

  private destroySized() {
    for (const e of [this.source, this.target]) if (e) { e.linear.destroy(); e.color.destroy(); e.depth.destroy(); e.uniform.destroy(); }
    for (let i = 0; i < 2; ++i) this.destroyRun(i);
    for (const b of this.partials) b.destroy();
    this.partials = [];
    if (this.readback && !this.readbackPending) this.readback.destroy();
    this.readback = null;
    this.displayBind = null;
  }

  // Releases the run of a side; its resources are destroyed once neither side uses it.
  private destroyRun(i: number) {
    const r = this.runs[i];
    if (!r) return;
    this.runs[i] = null;
    this.displayBind = null;
    if (this.runs.includes(r)) return;
    for (const t of r.textures) t.destroy();
    for (const b of r.buffers) b.destroy();
  }

  // Source camera of the warp, as benchmark_frame.cpp builds it: the left eye (lateral warping)
  // or the center view (center warping, Sec. V-B), then widened toward the target view(s) by s
  // (Sec. V-A, Eq. 6, wider_reference.hpp). Returns the head-space offset, the frustum tangents,
  // near and far, the extent, and the native window inside it (displayCrop).
  private sourceSetup(v: ViewState) {
    const near = this.external?.near ?? 0.1, far = this.external?.far ?? 1000;
    const tanY = Math.tan(v.fovY / 2);
    const tanX = tanY * (this.width / this.height);
    let offset: Vec3 = [-v.ipd / 2, 0, 0];
    let t = { left: -tanX, right: tanX, up: tanY, down: -tanY };
    let n = near, f = far, width = this.width;
    const center = v.warpMode === "center";
    if (center) {
      // Center frustum: the union of the two eye frusta, which is the eye frustum for this
      // parallel pair, with alpha applied to the horizontal tangents. The camera is pulled back
      // by centerZOffset * (ipd / 2) * tan(theta_h); near and far stay at the world-space
      // distances of the eyes, so the pull-back widens the world-space coverage. The extent is
      // the alpha-resolution of Table I, which keeps the angular density of the eyes.
      const alpha = Math.max(v.centerAlpha, 1e-3);
      const pullBack = Math.abs(v.ipd) * 0.5 * tanX * v.centerZOffset;
      offset = [0, 0, pullBack];
      t = { left: -tanX * alpha, right: tanX * alpha, up: tanY, down: -tanY };
      n = Math.max(near + pullBack, 1e-4);
      f = far + pullBack;
      width = Math.max(Math.ceil((this.width * (t.right - t.left)) / (2 * tanX)), 1);
    }
    let crop = { x: 0, w: 1 };
    const s = Math.min(v.widening, 1);
    if (s > 0) {
      // The target lies `displacement` to the side, so at depth z its frustum edge is
      // displacement / z further out in tangent space; the margin is taken at the near plane.
      // Lateral warping widens the right edge by the full baseline, center warping both edges by
      // half of it. The width is rounded up to whole columns at the same angular density.
      const displacement = center ? v.ipd / 2 : v.ipd;
      const tanWidth = t.right - t.left;
      const margin = (Math.abs(displacement) / n) * s;
      const sides = center ? 2 : 1;
      let wide = Math.max(Math.ceil((width * (tanWidth + sides * margin)) / tanWidth), width);
      if (center && (wide - width) % 2 !== 0) ++wide;
      const grow = (tanWidth * wide) / width - tanWidth;
      t = center ? { ...t, left: t.left - grow / 2, right: t.right + grow / 2 } : { ...t, right: t.right + grow };
      crop = { x: center ? (1 - width / wide) / 2 : 0, w: width / wide };
      width = wide;
    }
    return { offset, t, near: n, far: f, width, crop };
  }

  // Recreates the source eye, and the runs that bind it, when its extent changes.
  private ensureSource() {
    const w = this.sourceSetup(this.view).width;
    if (w === this.srcWidth) return;
    const e = this.source;
    e.linear.destroy(); e.color.destroy(); e.depth.destroy(); e.uniform.destroy();
    for (let i = 0; i < 2; ++i) this.destroyRun(i);
    this.srcWidth = w;
    this.source = this.createEye(w, this.height);
    this.displayBind = null;
  }

  private createEye(width: number, height: number): Eye {
    const d = this.device;
    const size = { width, height };
    const color = d.createTexture({ size, format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const linear = d.createTexture({ size, format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const depth = d.createTexture({ size, format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const uniform = d.createBuffer({ size: 272, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    return { linear, color, depth, uniform, viewProj: new Float32Array(16) };
  }

  // Builds the per-run resources and the fixed sequence of compute dispatches.
  private createRun(config: RunConfig): Run {
    const d = this.device;
    const W = this.width, H = this.height;
    const SW = this.srcWidth, SH = this.height; // source extent
    const buffers: GPUBuffer[] = [];
    const textures: GPUTexture[] = [];
    const tex = (w: number, h: number, format: GPUTextureFormat = "rgba16float") => {
      const t = d.createTexture({ size: { width: w, height: h }, format, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | (format === "rgba16float" ? GPUTextureUsage.RENDER_ATTACHMENT : 0) });
      textures.push(t);
      return t;
    };
    const uniform = (data: ArrayBuffer | ArrayBufferView, size = data.byteLength) => {
      const b = d.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(b, 0, data as BufferSource);
      buffers.push(b);
      return b;
    };

    const payload = d.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.STORAGE });
    buffers.push(payload);
    const forwardPayload = d.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.STORAGE });
    buffers.push(forwardPayload);
    const warpUniform = d.createBuffer({ size: WARP_UNIFORM_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    buffers.push(warpUniform);
    const warped = tex(W, H);
    const hole = tex(W, H, "r32float");
    const skyOut = tex(W, H);
    const final = tex(W, H);

    const stages: Stage[] = [];
    const stage = (label: string, reads: string[], writes: string[], detail?: string) => stages.push({ label, reads, writes, detail, dispatches: [] });
    const dispatches = { push: (d: Dispatch) => stages[stages.length - 1].dispatches.push(d) };
    const g16 = (n: number) => Math.ceil(n / 16);
    const g8 = (n: number) => Math.ceil(n / 8);
    const bg = (p: GPUComputePipeline, group: number, entries: GPUBindGroupEntry[]) => d.createBindGroup({ layout: p.getBindGroupLayout(group), entries });

    let raster: Run["raster"] = null;
    let iterations: GPUBuffer | null = null;
    let writeCount: GPUBuffer | null = null;
    if (config.method === "mesh") {
      // Graphics-based warping: one raster pass over the grid, then the hole mask (alpha > 0.5).
      const grid = meshGrid(config);
      const adaptive = grid.adaptive && SW >= 3 && SH >= 3 ? this.adaptiveGrid(SW, SH, W, H, grid.maxCell, config.collinearGrid, warpUniform, buffers, stage, dispatches) : null;
      // The adaptive grid's stages are the only ones so far; they run before the raster pass.
      for (const st of stages) st.beforeRaster = true;
      const pipeline = this.meshPipeline(config.depthAware, !!adaptive);
      const depth = d.createTexture({ size: { width: W, height: H }, format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT });
      textures.push(depth);
      // Cells per axis as gridCells() in warp_grid.slang.
      const g = grid.gridSize;
      const cells = [Math.max(Math.floor((SW + g - 2) / g), 1), Math.max(Math.floor((SH + g - 2) / g), 1)];
      const entries: GPUBindGroupEntry[][] = [
        [{ binding: 0, resource: { buffer: warpUniform } }],
        [
          { binding: 0, resource: this.source.linear.createView() },
          { binding: 1, resource: this.source.depth.createView() },
          { binding: 2, resource: this.linearSampler },
          ...(adaptive ? [{ binding: 3, resource: { buffer: adaptive.cells } }, { binding: 4, resource: { buffer: adaptive.levels } }] : []),
        ],
      ];
      raster = {
        pipeline,
        binds: entries.map((e, g) => d.createBindGroup({ layout: pipeline.getBindGroupLayout(g), entries: e })),
        entries,
        adaptive: !!adaptive,
        grid: null,
        vertexCount: cells[0] * cells[1] * 6,
        indirect: adaptive?.cells ?? null,
        color: warped,
        depth,
      };
      stage("Hole mask", ["warped"], ["hole mask"]);
      const mask = this.baseline("hole mask", holeMaskAlphaWgsl);
      dispatches.push({ pipeline: mask, bind: [bg(mask, 0, [{ binding: 0, resource: warped.createView() }, { binding: 1, resource: hole.createView() }])], x: g16(W), y: g16(H) });
    } else {
      stage("Clear payload", [], ["payload"]);
      dispatches.push({ pipeline: this.clearPipeline, bind: [bg(this.clearPipeline, 0, [{ binding: 0, resource: { buffer: payload } }])], x: Math.ceil((W * H) / 256), y: 1 });
      const warpBind = (p: GPUComputePipeline) => bg(p, 0, [{ binding: 0, resource: { buffer: warpUniform } }]);
      if (config.method === "iterative") {
        iterations = d.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.STORAGE });
        buffers.push(iterations);
        this.addIterativeSearch(stage, dispatches, bg, warpBind, uniform, buffers, payload, iterations, SW, SH, W, H);
      } else {
        stage(config.splat2x2 ? "Forward projection (2×2 splats)" : "Forward projection", ["source.depth", "payload"], ["payload"]);
        dispatches.push({
          pipeline: this.forwardPipeline,
          bind: [warpBind(this.forwardPipeline), bg(this.forwardPipeline, 1, [
            { binding: 0, resource: this.source.depth.createView() },
            { binding: 1, resource: { buffer: payload } },
          ])],
          x: g16(SW), y: g16(SH),
        });
        // The same projection, counting its updates instead, for the write-count view.
        const counts = d.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.STORAGE });
        buffers.push(counts);
        writeCount = counts;
        stage("Write count", ["source.depth"], ["write count"], "for the write-count view");
        stages[stages.length - 1].viewOnly = ["writecount"];
        dispatches.push({ pipeline: this.clearCountPipeline, bind: [bg(this.clearCountPipeline, 0, [{ binding: 0, resource: { buffer: counts } }])], x: Math.ceil((W * H) / 256), y: 1 });
        dispatches.push({
          pipeline: this.countPipeline,
          bind: [warpBind(this.countPipeline), bg(this.countPipeline, 1, [
            { binding: 0, resource: this.source.depth.createView() },
            { binding: 1, resource: { buffer: counts } },
          ])],
          x: g16(SW), y: g16(SH),
        });
      }
      // Snapshot for the forward-depth view, before depth filling changes the payload.
      stage("Copy payload", ["payload"], ["forward payload"], "for the forward-depth view");
      stages[stages.length - 1].viewOnly = ["forward", "holetypes"];
      dispatches.push({
        pipeline: this.copyPayloadPipeline,
        bind: [bg(this.copyPayloadPipeline, 0, [{ binding: 0, resource: { buffer: payload } }, { binding: 1, resource: { buffer: forwardPayload } }])],
        x: Math.ceil((W * H) / 256), y: 1,
      });
      if (config.depthFill) {
        stage("Scanline depth filling", ["payload"], ["payload"], "one work group per row");
        dispatches.push({ pipeline: this.fillPipeline, bind: [warpBind(this.fillPipeline), bg(this.fillPipeline, 1, [{ binding: 0, resource: { buffer: payload } }])], x: H, y: 1 });
      }
      const backward = this.variant(warpBackwardWgsl, "warp backward", {
        USE_DEPTH_AWARE: config.depthAware,
        ENABLE_DEPTH_SCANLINE_FILL: config.depthFill,
        POSTFIX_AA_DEPTH_FIX: config.outlierFix,
      });
      stage("Backward reconstruction", ["source.lit color", "source.depth", "payload"], ["warped", "hole mask"]);
      dispatches.push({
        pipeline: backward,
        bind: [warpBind(backward), bg(backward, 1, [
          { binding: 0, resource: this.source.linear.createView() },
          { binding: 1, resource: this.source.depth.createView() },
          { binding: 2, resource: this.linearSampler },
          { binding: 3, resource: warped.createView() },
          { binding: 4, resource: { buffer: payload } },
          { binding: 5, resource: hole.createView() },
        ])],
        x: g16(W), y: g16(H),
      });
    }

    // Pull-push pyramid. Level extents halve with a minimum of 1 until 1 x 1.
    const sizes: [number, number][] = [[W, H]];
    while (sizes[sizes.length - 1][0] > 1 || sizes[sizes.length - 1][1] > 1) {
      const [w, h] = sizes[sizes.length - 1];
      sizes.push([Math.max(1, w >> 1), Math.max(1, h >> 1)]);
    }
    const levels = sizes.length;

    const constants = { USE_DEPTH_AWARE: config.depthAware, ENABLE_DEPTH_SCANLINE_FILL: config.method !== "mesh" && config.depthFill, USE_COMPUTE_WARPING: config.method !== "mesh" };
    const pull = this.variant(pullWgsl, "pull", constants);
    const push = this.variant(pushWgsl, "push", constants);
    const pullPushParams: Run["pullPushParams"] = [];
    const params = (lod: number, skyMode: number) => {
      const buffer = uniform(pullPushBlock(lod, skyMode, this.thresholds.pullPush));
      pullPushParams.push({ buffer, lod, skyMode });
      return buffer;
    };

    // The scene has a sky, so as in the C++ implementation a sky pass (skyMode 1) fills
    // sky-guided holes before the finite-depth pass (skyMode 2). Plain pull-push has no sky
    // classes and runs once.
    const passes: [GPUTexture, GPUTexture, number][] = config.depthAware && this.hasSky
      ? [[warped, skyOut, 1], [skyOut, final, 2]]
      : [[warped, final, 0]];
    const names = new Map<GPUTexture, string>([[warped, "warped"], [skyOut, "sky-filled"], [final, "inpainted"]]);
    const pyramids: Run["pyramids"] = [];
    for (const [input, output, skyMode] of passes) {
      // Each pass keeps its own levels, so that the pyramid views can show either.
      const pullTex: GPUTexture[] = [];
      const pushTex: GPUTexture[] = [];
      for (let l = 1; l < levels; ++l) pullTex[l] = tex(sizes[l][0], sizes[l][1]);
      for (let l = 1; l < levels - 1; ++l) pushTex[l] = tex(sizes[l][0], sizes[l][1]);
      const suffix = skyMode === 1 ? " (sky)" : skyMode === 2 ? " (finite depth)" : "";
      const pyramid = `pyramid${suffix}`;
      stage(`Pull${suffix}`, [names.get(input)!], [pyramid], `${levels - 1} levels`);
      for (let l = 1; l < levels; ++l) {
        const src = l === 1 ? input : pullTex[l - 1];
        dispatches.push({
          pipeline: pull,
          bind: [bg(pull, 0, [
            { binding: 0, resource: { buffer: params(l - 1, skyMode) } },
            { binding: 1, resource: src.createView() },
            { binding: 2, resource: pullTex[l].createView() },
          ])],
          x: g8(sizes[l][0]), y: g8(sizes[l][1]),
        });
      }
      stage(`Push${suffix}`, [names.get(input)!, pyramid], [names.get(output)!], `${levels - 1} levels`);
      const pushed: GPUTexture[] = [];
      pushed[levels - 1] = pullTex[levels - 1];
      for (let l = levels - 2; l >= 0; --l) {
        const cur = l === 0 ? input : pullTex[l];
        const out = l === 0 ? output : pushTex[l];
        dispatches.push({
          pipeline: push,
          bind: [bg(push, 0, [
            { binding: 0, resource: { buffer: params(l, skyMode) } },
            { binding: 1, resource: cur.createView() },
            { binding: 2, resource: pushed[l + 1].createView() },
            { binding: 3, resource: this.linearSampler },
            { binding: 4, resource: out.createView() },
          ])],
          x: g8(sizes[l][0]), y: g8(sizes[l][1]),
        });
        pushed[l] = out;
      }
      pyramids.push({ skyMode, pull: [input, ...pullTex.slice(1)], push: pushed });
    }
    const display = d.createTexture({ size: { width: W, height: H }, format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    textures.push(display);
    const fxaaBind = d.createBindGroup({
      layout: this.fxaaPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: final.createView() }, { binding: 1, resource: this.linearSampler }],
    });
    return { key: runKey(config) + (this.hasSky ? "s" : ""), config: { ...config }, pullPushParams, pyramids, levelSizes: sizes, serial: ++this.runSerial, payload, forwardPayload, iterations, writeCount, warpUniform, warped, hole, final, display, fxaaBind, raster, stages, buffers, textures };
  }

  // Adaptive grid of the mesh warp (adaptive_grid_pass.cpp): the pyramid of levels 1..levels (depth
  // ranges, or with the collinearity criterion node flags and estimation errors), then the cells
  // that are drawn. Returns the cell buffer, which also holds the draw
  // arguments, and the level of every one-pixel cell.
  private adaptiveGrid(SW: number, SH: number, W: number, H: number, maxCell: number, collinear: boolean, warpUniform: GPUBuffer, buffers: GPUBuffer[],
    stage: (label: string, reads: string[], writes: string[], detail?: string) => void, dispatches: { push: (d: Dispatch) => void }) {
    const d = this.device;
    const cells = [SW - 1, SH - 1];
    const constants = new ArrayBuffer(64);
    const ci = new Int32Array(constants), cu = new Uint32Array(constants), cf = new Float32Array(constants);
    ci[0] = SW; ci[1] = SH; ci[2] = W; ci[3] = H;
    cf[11] = ADAPTIVE_GRID_TOLERANCE;
    // Levels 1..levels, each holding the cells of that size that lie inside the image.
    let capacity = 0;
    for (let l = 1; l <= ADAPTIVE_GRID_MAX_LEVELS && 2 ** l <= maxCell; ++l) {
      const size = [cells[0] >> l, cells[1] >> l];
      if (size[0] < 1 || size[1] < 1) break;
      cu[12 + l - 1] = capacity;
      capacity += size[0] * size[1];
      cu[10] = l;
    }
    const levels = cu[10];
    const block = (inputSize: number[], inputOffset: number, outputSize: number[], outputOffset: number) => {
      ci[4] = inputSize[0]; ci[5] = inputSize[1]; ci[6] = outputSize[0]; ci[7] = outputSize[1];
      cu[8] = inputOffset; cu[9] = outputOffset;
      const b = d.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(b, 0, constants);
      buffers.push(b);
      return b;
    };
    const storage = (size: number, extra = 0) => {
      const b = d.createBuffer({ size: Math.max(size, 16), usage: GPUBufferUsage.STORAGE | extra });
      buffers.push(b);
      return b;
    };
    const range = storage(capacity * 8);
    const cellBuffer = storage((4 + cells[0] * cells[1]) * 4, GPUBufferUsage.INDIRECT);
    const levelBuffer = storage(cells[0] * cells[1] * 4);
    const g8 = (n: number) => Math.ceil(n / 8);
    const bg = (p: GPUComputePipeline, group: number, entries: GPUBindGroupEntry[]) => d.createBindGroup({ layout: p.getBindGroupLayout(group), entries });

    // Stage 0: level 1 of the pyramid; resets the draw arguments. The collinearity criterion also
    // reads the warp matrices.
    const name = collinear ? "surface" : "range";
    stage(`Adaptive grid: ${name} init`, ["source.depth"], ["grid pyramid", "grid cells"], collinear ? "collinearity" : "depth range");
    const init = collinear ? this.baseline("adaptive grid collinear init", adaptiveCollinearInitWgsl) : this.baseline("adaptive grid init", adaptiveInitWgsl);
    const level1 = [cells[0] >> 1, cells[1] >> 1];
    const initTextures: GPUBindGroupEntry[] = [{ binding: 0, resource: this.source.depth.createView() }, { binding: 1, resource: { buffer: range } }, { binding: 2, resource: { buffer: cellBuffer } }];
    const initBlock = block([0, 0], 0, level1, cu[12]);
    dispatches.push({ pipeline: init, x: g8(level1[0]), y: g8(level1[1]), bind: collinear
      ? [bg(init, 0, [{ binding: 0, resource: { buffer: warpUniform } }]), bg(init, 1, initTextures), bg(init, 2, [{ binding: 0, resource: { buffer: initBlock } }])]
      : [bg(init, 0, initTextures), bg(init, 1, [{ binding: 0, resource: { buffer: initBlock } }])] });
    // Stage 1: one dispatch per further level.
    if (levels >= 2) {
      stage(`Adaptive grid: ${name} reduce`, ["grid pyramid"], ["grid pyramid"], `${levels - 1} levels`);
      const reduce = collinear ? this.baseline("adaptive grid collinear reduce", adaptiveCollinearReduceWgsl) : this.baseline("adaptive grid reduce", adaptiveReduceWgsl);
      for (let l = 2; l <= levels; ++l) {
        const input = [cells[0] >> (l - 1), cells[1] >> (l - 1)], output = [cells[0] >> l, cells[1] >> l];
        dispatches.push({ pipeline: reduce, x: g8(output[0]), y: g8(output[1]), bind: [
          bg(reduce, 0, [{ binding: 0, resource: { buffer: range } }]),
          bg(reduce, 1, [{ binding: 0, resource: { buffer: block(input, cu[12 + l - 2], output, cu[12 + l - 1]) } }]),
        ] });
      }
    }
    // Stage 2: the cells that are drawn. The collinearity variant needs no warp matrices.
    stage("Adaptive grid: select", ["grid pyramid"], ["grid cells", "grid levels"]);
    const select = this.baseline(`adaptive grid select${collinear ? " collinear" : ""}`, adaptiveSelectWgsl(collinear));
    const selectBuffers = bg(select, collinear ? 0 : 1, [{ binding: 0, resource: { buffer: range } }, { binding: 1, resource: { buffer: levelBuffer } }, { binding: 2, resource: { buffer: cellBuffer } }]);
    const selectBlock = bg(select, collinear ? 1 : 2, [{ binding: 0, resource: { buffer: block([0, 0], 0, [0, 0], 0) } }]);
    dispatches.push({ pipeline: select, x: g8(cells[0]), y: g8(cells[1]), bind: collinear
      ? [selectBuffers, selectBlock]
      : [bg(select, 0, [{ binding: 0, resource: { buffer: warpUniform } }]), selectBuffers, selectBlock] });
    return { cells: cellBuffer, levels: levelBuffer };
  }

  private meshSpec(depthAware: boolean, adaptive: boolean, grid = false): MeshSpec {
    return { key: `mesh warp ${depthAware}${adaptive ? " adaptive" : ""}${grid ? " grid" : ""}`, mesh: true, depthAware, adaptive, grid };
  }

  // graphics_warp_pass.cpp: back faces culled (counter-clockwise front), depth test Less.
  private meshDescriptor(spec: MeshSpec): GPURenderPipelineDescriptor {
    const module = this.device.createShaderModule({ code: meshWarpWgsl, label: "mesh warp" });
    const constants = { USE_DEPTH_AWARE: spec.depthAware ? 1 : 0 };
    return {
      label: spec.key,
      layout: "auto",
      vertex: { module, entryPoint: spec.adaptive ? "vsAdaptive" : "vsMain", constants },
      fragment: { module, entryPoint: spec.grid ? "fsGrid" : "fsMain", constants, targets: [{ format: "rgba16float" }] },
      primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
      // The grid view draws the same triangles again over the warp's depth: only what the depth
      // test kept passes "less-equal".
      depthStencil: spec.grid
        ? { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" }
        : { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
    };
  }

  private meshPipeline(depthAware: boolean, adaptive: boolean, grid = false) {
    const spec = this.meshSpec(depthAware, adaptive, grid);
    let p = this.pipelines.get(spec.key) as GPURenderPipeline | undefined;
    if (!p) {
      logDiagnostic(`compiling ${spec.key} synchronously`);
      p = this.device.createRenderPipeline(this.meshDescriptor(spec));
      this.pipelines.set(spec.key, p);
    }
    return p;
  }

  // The grid view of a mesh run, made when it is first shown: a pipeline drawing the same triangles
  // with fsGrid and a texture of the view's size.
  private meshGrid(run: Run) {
    const r = run.raster!;
    if (!r.grid) {
      const pipeline = this.meshPipeline(run.config.depthAware, r.adaptive, true);
      const color = this.device.createTexture({ size: { width: this.width, height: this.height }, format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      run.textures.push(color);
      r.grid = { pipeline, binds: r.entries.map((e, g) => this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(g), entries: e })), color };
      this.invalidate();
    }
    return r.grid;
  }

  private baseline(label: string, code: string) {
    return this.computePipeline(this.computeSpec(code, label));
  }

  // Iterative depth warping (iterative_depth_pass.cpp): motion-bounds pyramid of the source, then
  // the per-pixel search, which writes the forward payload. 32 seeds, 8 iterations, convergence
  // 0.5 target pixels are the defaults of --iterative-seeds and --iterative-iterations.
  private addIterativeSearch(
    stage: (label: string, reads: string[], writes: string[], detail?: string) => void,
    dispatches: { push: (d: Dispatch) => void },
    bg: (p: GPUComputePipeline, group: number, entries: GPUBindGroupEntry[]) => GPUBindGroup,
    warpBind: (p: GPUComputePipeline) => GPUBindGroup,
    uniform: (data: ArrayBuffer) => GPUBuffer,
    buffers: GPUBuffer[],
    payload: GPUBuffer,
    iterations: GPUBuffer,
    SW: number,
    SH: number,
    W: number,
    H: number,
  ) {
    const sizes: [number, number][] = [];
    const offsets: number[] = [];
    let capacity = 0, lastOffset = 0;
    let size: [number, number] = [SW, SH]; // motion-bounds pyramid of the source
    for (;;) {
      lastOffset = capacity;
      offsets.push(capacity);
      sizes.push(size);
      capacity += size[0] * size[1];
      if (size[0] === 1 && size[1] === 1) break;
      size = [Math.floor((size[0] + 1) / 2), Math.floor((size[1] + 1) / 2)];
    }
    const levels = sizes.length;
    const constants = (input: [number, number], output: [number, number], inputOffset: number, outputOffset: number) => {
      const b = new ArrayBuffer(64);
      const i = new Int32Array(b), u = new Uint32Array(b), f = new Float32Array(b);
      i.set([SW, SH, W, H, ...input, ...output]);
      u[8] = inputOffset; u[9] = outputOffset; u[10] = levels; u[11] = lastOffset;
      u[12] = 32; u[13] = 8; f[14] = 0.5;
      return uniform(b);
    };
    const bounds = this.device.createBuffer({ size: capacity * 16, usage: GPUBufferUsage.STORAGE });
    buffers.push(bounds);
    const g8 = (n: number) => Math.ceil(n / 8);
    stage("Motion bounds", ["source.depth"], ["bounds"], `${levels} levels`);
    const init = this.baseline("iterative init", iterativeInitWgsl);
    dispatches.push({
      pipeline: init,
      bind: [warpBind(init), bg(init, 1, [
        { binding: 0, resource: this.source.depth.createView() },
        { binding: 1, resource: { buffer: bounds } },
      ]), bg(init, 2, [{ binding: 0, resource: { buffer: constants([SW, SH], [SW, SH], 0, 0) } }])],
      x: g8(SW), y: g8(SH),
    });
    const reduce = this.baseline("iterative reduce", iterativeReduceWgsl);
    for (let l = 1; l < levels; ++l) {
      dispatches.push({
        pipeline: reduce,
        bind: [bg(reduce, 0, [
          { binding: 0, resource: { buffer: bounds } },
          { binding: 1, resource: { buffer: constants(sizes[l - 1], sizes[l], offsets[l - 1], offsets[l]) } },
        ])],
        x: g8(sizes[l][0]), y: g8(sizes[l][1]),
      });
    }
    stage("Iterative search", ["source.depth", "bounds"], ["payload"]);
    const search = this.baseline("iterative search", iterativeSearchWgsl);
    dispatches.push({
      pipeline: search,
      bind: [warpBind(search), bg(search, 1, [
        { binding: 0, resource: this.source.depth.createView() },
        { binding: 1, resource: { buffer: bounds } },
        { binding: 2, resource: { buffer: payload } },
        { binding: 3, resource: { buffer: iterations } },
      ]), bg(search, 2, [{ binding: 0, resource: { buffer: constants([SW, SH], [SW, SH], 0, 0) } }])],
      x: g8(W), y: g8(H),
    });
  }

  private ensureRuns() {
    for (let i = 0; i < 2; ++i) {
      const side = this.sides[i];
      if (side.source !== "warp") {
        this.destroyRun(i);
        continue;
      }
      const key = runKey(side.run) + (this.hasSky ? "s" : "");
      // A run whose pipelines are not compiled yet is built once they are: they are compiled in
      // the background, never on the main thread, and the side keeps showing its previous run
      // meanwhile, or the source view if it has none (sideTextures).
      const wanted = this.runs[i]?.key !== key && !(i === 1 && this.runs[0]?.key === key);
      if (wanted) {
        const missing = this.methodSpecs(side.run).filter((spec) => !this.pipelines.has(spec.key));
        if (missing.length) {
          for (const spec of missing) void this.warm(spec);
          continue;
        }
      }
      // Both sides with the same method and settings share one run: it is computed once, and the
      // right side only shows another view of it.
      if (i === 1 && this.runs[0]?.key === key) {
        if (this.runs[1] !== this.runs[0]) {
          this.destroyRun(1);
          this.runs[1] = this.runs[0];
        }
        continue;
      }
      if (this.runs[i]?.key !== key || (i === 1 && this.runs[1] === this.runs[0])) {
        this.destroyRun(i);
        this.runs[i] = this.createRun(side.run);
      }
    }
  }

  // Display modes of display.wgsl. Warped side: 0 color, 1 holes, 2 error, 3 forward depth,
  // 4 filled depth, 5 corrected depth. Rendered eye: 6 albedo, 7 normal, 8 emissive, 9 metallic
  // and roughness, 10 ambient occlusion, 11 depth.
  // 12 and 13: a level of the pull-push pyramid as color or as depth.
  private sideTextures(i: number): { color: GPUTexture; hole: GPUTexture; payload: GPUBuffer; depth: GPUTexture; mode: number; levelZero?: boolean; skyPass?: boolean } {
    const side = this.sides[i];
    const anyRun = this.runs[i] ?? this.runs[1 - i];
    const fallbackHole = anyRun?.hole ?? this.dummyHole();
    const fallbackPayload = anyRun?.payload ?? this.dummyPayload();
    if (side.source !== "warp") {
      const eye = side.source === "ground-truth" ? this.target : this.source;
      const targets = this.external?.debugTargets?.({ linear: eye.linear, color: eye.color, depth: eye.depth, uniform: eye.uniform }) ?? null;
      const base = { hole: fallbackHole, payload: fallbackPayload, depth: eye.depth };
      switch (side.stage) {
        case "lit": return { ...base, color: eye.linear, mode: 0 };
        case "depth": return { ...base, color: eye.color, mode: 11 };
        case "disparity": return { ...base, color: eye.color, mode: 15 };
        case "albedo": if (targets) return { ...base, color: targets.albedo, mode: 6 }; break;
        case "normal": if (targets) return { ...base, color: targets.normal, mode: 7 }; break;
        case "emissive": if (targets) return { ...base, color: targets.emissive, mode: 8 }; break;
        case "material": if (targets) return { ...base, color: targets.material, mode: 9 }; break;
        case "ao": if (targets) return { ...base, color: targets.ao, mode: 10 }; break;
      }
      return { ...base, color: eye.color, mode: 0 };
    }
    const run = this.runs[i];
    // A run waiting for its pipelines: the source view stands in.
    if (!run) return { color: this.source.color, hole: fallbackHole, payload: fallbackPayload, depth: this.target.depth, mode: 0 };
    if (side.stage === "pyramid") {
      const { texture, levelZero, skyPass } = this.pyramidLevel(run, side.pyramid ?? DEFAULT_PYRAMID);
      // The sky pass holds sky color only; it has no depth to show.
      const depth = (side.pyramid ?? DEFAULT_PYRAMID).show === "depth" && !skyPass;
      return { color: texture, hole: run.hole, payload: run.payload, depth: this.target.depth, mode: depth ? 13 : 12, levelZero, skyPass };
    }
    if (side.stage === "grid") {
      // The mesh grid, once its pass has drawn it; the warped image until then.
      const grid = run.raster?.grid;
      return { color: grid?.color ?? run.warped, hole: run.hole, payload: run.payload, depth: this.target.depth, mode: grid ? 17 : 0 };
    }
    if (side.stage === "writecount") return { color: run.warped, hole: run.hole, payload: run.writeCount ?? run.payload, depth: this.target.depth, mode: run.writeCount ? 19 : 0 };
    if (side.stage === "iterations") return { color: run.warped, hole: run.hole, payload: run.iterations ?? run.payload, depth: this.target.depth, mode: run.iterations ? 18 : 0 };
    const mode = ({ inpainted: 0, warped: 0, holes: 1, error: 2, forward: 3, filled: 4, corrected: 5, disparity: 14, holetypes: 16 } as Record<string, number>)[side.stage] ?? 0;
    const color = side.stage === "warped" || side.stage === "holes" || side.stage === "corrected" || side.stage === "holetypes" ? run.warped : run.display;
    // Hole types compare with the payload before depth filling, to find the cracks it closed.
    const payload = side.stage === "forward" || side.stage === "holetypes" ? run.forwardPayload : run.payload;
    return { color, hole: run.hole, payload, depth: this.target.depth, mode };
  }

  // The texture of a pyramid level, with the level clamped to the pyramid and the sky pass falling
  // back to the only pass where there is none.
  private pyramidLevel(run: Run, v: PyramidView) {
    const pyramid = run.pyramids.find((p) => (v.pass === "sky") === (p.skyMode === 1)) ?? run.pyramids[run.pyramids.length - 1];
    const level = Math.max(0, Math.min(Math.round(v.level), run.levelSizes.length - 1));
    const texture = (v.phase === "pull" ? pyramid.pull : pyramid.push)[level];
    return { texture, level, levelZero: v.phase === "pull" && level === 0, skyPass: pyramid.skyMode === 1 };
  }

  // Diagnostics: the values of the coarse pull levels of side i, to compare devices. Per level the
  // count of each alpha class, the alpha range and the mean color of the valid texels; every
  // texel for the levels of at most 32 texels. The textures have no COPY_SRC usage, so a compute
  // pass loads them into a buffer.
  async readPyramid(i: number): Promise<string[]> {
    const run = this.runs[i];
    if (!run) return ["pyramid: the side has no warp"];
    const d = this.device;
    const module = d.createShaderModule({ code: /* wgsl */ `
@group(0) @binding(0) var t : texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> o : array<vec4<f32>>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g : vec3<u32>) {
  let s = textureDimensions(t);
  if (g.x >= s.x || g.y >= s.y) { return; }
  o[g.y * s.x + g.x] = textureLoad(t, g.xy, 0);
}`, label: "pyramid readback" });
    const pipeline = d.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });
    const lines: string[] = [];
    for (const p of run.pyramids) {
      const pass = p.skyMode === 1 ? "sky" : p.skyMode === 2 ? "finite" : "single";
      for (let l = 1; l < p.pull.length; ++l) {
        const t = p.pull[l];
        if (t.width * t.height > 48 * 84) continue;
        const bytes = t.width * t.height * 16;
        const buffer = d.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const read = d.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const enc = d.createCommandEncoder();
        const cp = enc.beginComputePass();
        cp.setPipeline(pipeline);
        cp.setBindGroup(0, d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: t.createView() }, { binding: 1, resource: { buffer } }] }));
        cp.dispatchWorkgroups(Math.ceil(t.width / 8), Math.ceil(t.height / 8));
        cp.end();
        enc.copyBufferToBuffer(buffer, 0, read, 0, bytes);
        d.queue.submit([enc.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const v = new Float32Array(read.getMappedRange().slice(0));
        read.unmap(); read.destroy(); buffer.destroy();
        // Classes of the encoding of pull.slang at levels above zero.
        const count: Record<string, number> = { valid: 0, half: 0, guided: 0, hole: 0, sky: 0, nan: 0 };
        let lo = Infinity, hi = -Infinity;
        const rgb = [0, 0, 0];
        const cls = (a: number) => Number.isNaN(a) ? "nan" : a < 0 ? "sky" : a === 0.5 ? "half" : a < 0.5 ? "valid" : a > 0.999 ? "hole" : "guided";
        for (let k = 0; k < v.length; k += 4) {
          const a = v[k + 3];
          const c = cls(a);
          count[c]++;
          if (!Number.isNaN(a)) { lo = Math.min(lo, a); hi = Math.max(hi, a); }
          if (c === "valid") for (let j = 0; j < 3; ++j) rgb[j] += v[k + j];
        }
        const n = Math.max(count.valid, 1);
        lines.push(`pyramid ${pass} pull ${l} ${t.width}x${t.height}: ${Object.entries(count).filter(([, c]) => c).map(([k, c]) => `${k} ${c}`).join(", ")}; alpha ${lo.toFixed(6)}..${hi.toFixed(6)}; valid rgb ${rgb.map((x) => (x / n).toFixed(3)).join(" ")}`);
        if (t.width * t.height <= 32) {
          for (let k = 0; k < v.length; k += 4) {
            const x = (k / 4) % t.width, y = Math.floor(k / 4 / t.width);
            lines.push(`  (${x},${y}) a ${v[k + 3].toFixed(6)} ${cls(v[k + 3])} rgb ${v[k].toFixed(3)} ${v[k + 1].toFixed(3)} ${v[k + 2].toFixed(3)}`);
          }
        }
      }
    }
    return lines;
  }

  // Levels of the pyramid a side shows, for its controls; null before the side has a run.
  pyramidInfo(i: number): PyramidInfo | null {
    const run = this.runs[i];
    if (!run) return null;
    return { sizes: run.levelSizes, skyPass: run.pyramids.some((p) => p.skyMode === 1) };
  }

  // Thumbnail strip of the pyramid of a side: a canvas under the view with every pull level in
  // the top row and every push level in the bottom row (pyramidStripLayout), drawn each frame while
  // the side shows the pyramid.
  private strips: ({ canvas: HTMLCanvasElement; context: GPUCanvasContext } | null)[] = [null, null];
  private stripPipeline: GPURenderPipeline | null = null;
  private stripCompiling: Promise<void> | null = null;
  private stripUniforms: GPUBuffer[] = [];
  attachPyramidStrip(i: number, canvas: HTMLCanvasElement | null) {
    if (!canvas) { this.strips[i] = null; return; }
    const context = canvas.getContext("webgpu");
    if (!context) return;
    context.configure({ device: this.device, format: this.format, alphaMode: "opaque" });
    this.strips[i] = { canvas, context };
  }

  private drawStrip(encoder: GPUCommandEncoder, i: number) {
    const strip = this.strips[i];
    const run = this.runs[i];
    const side = this.sides[i];
    if (!strip || !run || side.source !== "warp" || side.stage !== "pyramid" || strip.canvas.width < 8) return;
    const d = this.device;
    if (!this.stripPipeline) {
      // Compiled in the background on first use; the strip is drawn once it is ready.
      if (!this.stripCompiling) {
        const module = d.createShaderModule({ code: pyramidStripWgsl, label: "pyramid strip" });
        this.stripCompiling = d.createRenderPipelineAsync({ layout: "auto", vertex: { module, entryPoint: "vsMain" }, fragment: { module, entryPoint: "fsMain", targets: [{ format: this.format }] } })
          .then((pl) => { this.stripPipeline = pl; });
      }
      return;
    }
    const view = side.pyramid ?? DEFAULT_PYRAMID;
    const current = this.pyramidLevel(run, view);
    const rects = pyramidStripLayout(strip.canvas.width, strip.canvas.height, run.levelSizes);
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: strip.context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0.035, g: 0.035, b: 0.043, a: 1 } }],
    });
    pass.setPipeline(this.stripPipeline);
    rects.forEach((r, k) => {
      const texture = this.pyramidLevel(run, { ...view, phase: r.phase, level: r.level }).texture;
      const data = new ArrayBuffer(48);
      const f = new Float32Array(data), u = new Uint32Array(data);
      f.set([r.x, r.y, r.w, r.h], 0);
      u[4] = view.show === "depth" && !current.skyPass ? 1 : 0;
      u[5] = r.phase === "pull" && r.level === 0 ? 1 : 0;
      u[6] = r.phase === view.phase && r.level === current.level ? 1 : 0;
      u[7] = 0;
      f[8] = this.external?.near ?? 0.1;
      f[9] = this.external?.far ?? 1000;
      u[10] = current.skyPass ? 1 : 0;
      this.stripUniforms[i * 64 + k] ??= d.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const buffer = this.stripUniforms[i * 64 + k];
      d.queue.writeBuffer(buffer, 0, data);
      pass.setBindGroup(0, d.createBindGroup({
        layout: this.stripPipeline!.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer } }, { binding: 1, resource: texture.createView() }, { binding: 2, resource: run.hole.createView() }],
      }));
      // Safari drops a whole frame whose viewport reaches outside its target, so the rectangle is
      // clamped to the canvas.
      const vx = Math.max(0, Math.min(r.x, strip.canvas.width - 1)), vy = Math.max(0, Math.min(r.y, strip.canvas.height - 1));
      const vw = Math.max(1, Math.min(r.w, strip.canvas.width - vx)), vh = Math.max(1, Math.min(r.h, strip.canvas.height - vy));
      pass.setViewport(vx, vy, vw, vh, 0, 1);
      pass.draw(3);
    });
    pass.end();
  }

  private dummyBuffer: GPUBuffer | null = null;
  private dummyPayload() {
    this.dummyBuffer ??= this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    return this.dummyBuffer;
  }

  private dummy: GPUTexture | null = null;
  private dummyHole() {
    if (!this.dummy || this.dummy.width !== this.width || this.dummy.height !== this.height) {
      this.dummy?.destroy();
      this.dummy = this.device.createTexture({ size: { width: this.width, height: this.height }, format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING });
    }
    return this.dummy;
  }

  // Marks the display bind group stale after a change of the side configuration.
  invalidate() {
    this.displayBind = null;
  }

  private eyeMatrices() {
    const v = this.view;
    const near = this.external?.near ?? 0.1, far = this.external?.far ?? 1000;
    const tanY = Math.tan(v.fovY / 2);
    const tanX = tanY * (this.width / this.height);
    const head = cameraToWorld(v.position, v.yaw, v.pitch);
    const camera = (offset: Vec3, t: { left: number; right: number; up: number; down: number }, n: number, f: number) => {
      const proj = frustum(t.left, t.right, t.up, t.down, n, f);
      const p = transformPoint(head, offset);
      const viewM = invert(cameraToWorld(p, v.yaw, v.pitch));
      return { viewProj: multiply(proj, viewM), position: p, view: viewM, proj };
    };
    const src = this.sourceSetup(v);
    this.sourceCrop = src.crop;
    const eyeSide = v.warpMode === "center" && v.targetEye === "left" ? -1 : 1;
    const target = camera([(eyeSide * v.ipd) / 2, 0, 0], { left: -tanX, right: tanX, up: tanY, down: -tanY }, near, far);
    return { source: camera(src.offset, src.t, src.near, src.far), target };
  }

  private writeEye(eye: Eye, m: { viewProj: Mat4; position: Vec3; view: Mat4; proj: Mat4 }) {
    const data = new Float32Array(68);
    data.set(m.viewProj, 0);
    data.set(invert(m.viewProj), 16);
    data.set([...m.position, 1], 32);
    data.set(m.view, 36);
    data.set(invert(m.proj), 52);
    eye.viewProj = m.viewProj;
    if (sameBlock(eye.written, data)) return;
    this.device.queue.writeBuffer(eye.uniform, 0, data);
    eye.written = data;
  }

  private writeWarpUniform(run: Run) {
    const MA = this.source.viewProj;
    const MB = this.target.viewProj;
    const forward = multiply(MB, invert(MA));
    const backward = multiply(MA, invert(MB));
    const b = new ArrayBuffer(WARP_UNIFORM_SIZE);
    const f = new Float32Array(b);
    const i = new Int32Array(b);
    const u = new Uint32Array(b);
    f.set(forward, 0);
    f.set(backward, 16);
    i[32] = this.width; i[33] = this.height;    // target (warped) extent
    i[34] = this.srcWidth; i[35] = this.height; // source extent
    i[36] = run.config.splat2x2 ? 1 : 0;
    u[37] = this.hasSky ? 1 : 0; // skyAware: non-zero when a sky is rendered
    u[38] = run.config.pointSampling ? 1 : 0;
    // occlusionAware (compute_warp.cpp): the source visibility test and the hole guide search follow
    // the depth warp, so 2x2 splatting and iterative depth warping use them as well.
    u[39] = 1;
    f[40] = this.thresholds.sameSurface; f[41] = this.thresholds.outlier; f[42] = this.thresholds.color;
    // Mesh warp: autoSideLenThreshold (render_settings.hpp), 1.5 times the NDC diagonal of a grid
    // cell at rest over the target extent (graphics_warp.cpp), in single precision as in the C++ code.
    const fr = Math.fround;
    const g = meshGrid(run.config).gridSize;
    const cx = Math.max(Math.floor((Math.max(this.width, 1) + g - 2) / g), 1), cy = Math.max(Math.floor((Math.max(this.height, 1) + g - 2) / g), 1);
    const ex = fr(2 / cx), ey = fr(2 / cy);
    f[43] = fr(1.5 * fr(Math.sqrt(fr(fr(ex * ex) + fr(ey * ey)))));
    i[44] = g;
    if (sameBlock(run.warpWritten, f)) return;
    this.device.queue.writeBuffer(run.warpUniform, 0, b);
    run.warpWritten = f;
  }

  // Draws the scene into an eye; its passes are registered in the eye's lane, with the eye's
  // resources prefixed by the lane ("source.depth") and the shared ones as they are.
  private renderEye(encoder: GPUCommandEncoder, eye: Eye, lane: "source" | "target", skip = false) {
    const shared = new Set(["scene", "shadow map"]);
    const name = (r: string) => (shared.has(r) ? r : `${lane}.${r}`);
    const timer: PassTimer = (label, io, options) =>
      this.profiler.pass(label, lane, { reads: io.reads?.map(name), writes: io.writes?.map(name) }, { cached: options?.cached });
    this.external!.render(encoder, { linear: eye.linear, color: eye.color, depth: eye.depth, uniform: eye.uniform }, timer, { skip });
  }

  // Run resources are local to the side; eye resources keep their names.
  private static resource(side: number, r: string) {
    return r.startsWith("source.") || r.startsWith("target.") ? r : `side${side}.${r}`;
  }

  // Input of the presentation pass in the render graph: the final image of a side. Debug views
  // read other resources but are left out of the graph.
  private shownResource(i: number) {
    const side = this.sides[i];
    if (side.source === "ground-truth") return ["target.color"];
    if (side.source === "source") return ["source.color"];
    return [StereoWarpRenderer.resource(i, "display")];
  }

  // Per-pass GPU timings and the render graph (profiler.ts). Timestamps are written only while
  // profiling is on.
  setProfiling(on: boolean) {
    if (this.profiler.enabled !== on) this.profiler.reset();
    this.profiler.enabled = on;
  }

  profile(): ProfileSnapshot {
    return this.profiler.snapshot();
  }

  // Times of the frames finished since the last call, from submission to completion, in ms.
  takeFrameTimes() {
    const t = this.gpuFrameMs;
    this.gpuFrameMs = [];
    return t;
  }

  // Encodes and submits one frame; false while two frames are still on the GPU.
  frame(): boolean {
    if (!this.width || !this.external) return false;
    if (this.pending.length >= this.maxInFlight) {
      // A frame the GPU has not confirmed after 2 s is not waited for any longer, so that a lost
      // completion cannot stop the demo for good.
      if (performance.now() - this.pending[0] < 2000) return false;
      logDiagnostic("frame not confirmed by the GPU after 2 s; continuing");
      this.watchdogFires++;
      this.pending.shift();
    }
    this.ensureSource();
    this.ensureRuns();
    const m = this.eyeMatrices();

    // A still frame: nothing that the eyes or the warps depend on changed since the last frame,
    // so their images are reused and only the presentation is drawn again. While the profiler
    // is open every frame is computed, so that every pass keeps its timing.
    // contentKey leaves out the render size, and the runs rebuilt for it (a run's key names its
    // method, its serial the build): the demo renders at full size once the content has not
    // changed for a moment, and that change of size does not count as the view moving.
    const contentKey = JSON.stringify([this.view, this.sides.map((s) => [s.source, s.run, s.stage === "forward" || s.stage === "error" || s.stage === "holetypes" || s.stage === "grid" || s.stage === "writecount"]), this.thresholds,
      this.external.version, this.external.sky, this.runs.map((r) => r?.key ?? "")]);
    if (contentKey !== this.contentKey || this.external !== this.lastScene) {
      this.contentKey = contentKey;
      this.contentChangedAt = performance.now();
    }
    const key = `${contentKey}|${this.width}x${this.height}|${this.srcWidth}|${this.runs.map((r) => r?.serial ?? 0)}`;
    let still = !this.profiler.enabled && this.external === this.lastScene && key === this.lastKey;
    this.lastKey = key;
    this.lastScene = this.external;
    this.frameIndex++;
    // PSNR is measured on every 15th computed frame, and once more when the view comes to rest, so
    // that the scores shown are those of the image shown. That frame is computed in full.
    const settle = still && this.measuredKey !== key && !this.readbackPending;
    if (settle) still = false;
    const measure = !still && (settle || this.frameIndex % 15 === 0) && !this.readbackPending && this.readback;
    if (measure) this.measuredKey = key;
    // The ground truth is rendered when a side shows it and on the frames that measure PSNR.
    // The error map compares with it in every frame as well.
    const targetShown = this.sides.some((s) => s.source === "ground-truth" || (s.source === "warp" && s.stage === "error"));
    const renderTarget = targetShown || !!measure;

    if (!still) {
      this.writeEye(this.source, m.source);
      this.writeEye(this.target, m.target);
      for (const r of new Set(this.runs)) {
        if (!r) continue;
        this.writeWarpUniform(r);
        if (r.pullPushWritten !== this.thresholds.pullPush) {
          for (const p of r.pullPushParams) this.device.queue.writeBuffer(p.buffer, 0, pullPushBlock(p.lod, p.skyMode, this.thresholds.pullPush));
          r.pullPushWritten = this.thresholds.pullPush;
        }
      }
    }

    const profiler = this.profiler;
    profiler.beginFrame();
    const encoder = this.device.createCommandEncoder();
    const timeFrame = !still && this.timestamps;
    if (timeFrame) {
      if (!this.frameQuery) {
        this.frameQuery = this.device.createQuerySet({ type: "timestamp", count: 2 });
        this.frameQueryResolve = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      }
      const start = encoder.beginComputePass({ timestampWrites: { querySet: this.frameQuery, beginningOfPassWriteIndex: 0 } });
      start.end();
    }
    if (!still) {
    this.renderEye(encoder, this.source, "source");
    this.renderEye(encoder, this.target, "target", !renderTarget);
    for (let i = 0; i < 2; ++i) {
      const run = this.runs[i];
      if (!run) continue;
      const lane: Lane = i === 0 ? "side0" : "side1";
      const io = (st: { reads: string[]; writes: string[] }) => ({
        reads: st.reads.map((r) => StereoWarpRenderer.resource(i, r)),
        writes: st.writes.map((r) => StereoWarpRenderer.resource(i, r)),
      });
      // The right side shares the left side's run: its passes are listed as reused. Debug-view
      // work runs here when only this side shows its view.
      if (i === 1 && run === this.runs[0]) {
        const reused = { cached: true, detail: "same run as the left side" };
        for (const st of run.stages) if (!st.viewOnly) profiler.pass(st.label, lane, io(st), reused);
        if (run.raster) profiler.pass("Mesh warp (raster)", lane, io({ reads: ["source.lit color", "source.depth"], writes: ["warped"] }), reused);
        profiler.pass("FXAA", lane, io({ reads: ["inpainted"], writes: ["display"] }), reused);
        for (const st of run.stages) {
          if (!st.viewOnly?.includes(this.sides[1].stage) || st.viewOnly.includes(this.sides[0].stage)) continue;
          const pass = encoder.beginComputePass({ label: st.label });
          for (const dsp of st.dispatches) {
            pass.setPipeline(dsp.pipeline);
            dsp.bind.forEach((b, g) => pass.setBindGroup(g, b));
            pass.dispatchWorkgroups(dsp.x, dsp.y);
          }
          pass.end();
        }
        continue;
      }
      const runStage = (st: Stage) => {
        const pass = encoder.beginComputePass({
          label: st.label,
          // Debug-view work is neither timed nor in the render graph.
          timestampWrites: st.viewOnly ? undefined
            : profiler.pass(st.label, lane, io(st), { detail: st.detail ?? (st.dispatches.length > 1 ? `${st.dispatches.length} dispatches` : undefined) }),
        });
        for (const dsp of st.dispatches) {
          pass.setPipeline(dsp.pipeline);
          dsp.bind.forEach((b, g) => pass.setBindGroup(g, b));
          pass.dispatchWorkgroups(dsp.x, dsp.y);
        }
        pass.end();
      };
      for (const st of run.stages) if (st.beforeRaster) runStage(st);
      if (run.raster) {
        const rp = encoder.beginRenderPass({
          colorAttachments: [{ view: run.raster.color.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
          depthStencilAttachment: { view: run.raster.depth.createView(), depthLoadOp: "clear", depthClearValue: 1, depthStoreOp: this.sides[i].stage === "grid" ? "store" : "discard" },
          timestampWrites: profiler.pass("Mesh warp (raster)", lane, io({ reads: ["source.lit color", "source.depth", ...(run.raster.indirect ? ["grid cells", "grid levels"] : [])], writes: ["warped"] }),
            { detail: run.raster.indirect ? (run.config.collinearGrid ? "adaptive grid, collinearity" : "adaptive grid, depth range") : meshGrid(run.config).gridSize > 1 ? `1:${meshGrid(run.config).gridSize} grid` : undefined }),
        });
        rp.setPipeline(run.raster.pipeline);
        run.raster.binds.forEach((b, g) => rp.setBindGroup(g, b));
        if (run.raster.indirect) rp.drawIndirect(run.raster.indirect, 0);
        else rp.draw(run.raster.vertexCount);
        rp.end();
        if (this.sides[i].stage === "grid") {
          const grid = this.meshGrid(run);
          const gp = encoder.beginRenderPass({
            colorAttachments: [{ view: grid.color.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
            depthStencilAttachment: { view: run.raster.depth.createView(), depthLoadOp: "load", depthStoreOp: "discard" },
            timestampWrites: profiler.pass("Mesh grid (debug view)", lane, io({ reads: ["source.lit color", "source.depth"], writes: ["grid view"] })),
          });
          gp.setPipeline(grid.pipeline);
          grid.binds.forEach((b, g) => gp.setBindGroup(g, b));
          if (run.raster.indirect) gp.drawIndirect(run.raster.indirect, 0);
          else gp.draw(run.raster.vertexCount);
          gp.end();
        }
      }
      for (const st of run.stages) {
        if (st.beforeRaster || (st.viewOnly && !st.viewOnly.includes(this.sides[i].stage))) continue;
        runStage(st);
      }
      // FXAA of the inpainted eye (stereo_pipeline.cpp inpaintAndPresent).
      const fx = encoder.beginRenderPass({
        colorAttachments: [{ view: run.display.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        timestampWrites: profiler.pass("FXAA", lane, io({ reads: ["inpainted"], writes: ["display"] })),
      });
      fx.setPipeline(this.fxaaPipeline);
      fx.setBindGroup(0, run.fxaaBind);
      fx.draw(3);
      fx.end();
    }
    }

    // Presentation.
    const L = this.sideTextures(0), R = this.sideTextures(1);
    const params = new ArrayBuffer(80);
    const pf = new Float32Array(params), pu = new Uint32Array(params);
    pf[0] = this.split * this.width;
    pf[1] = this.errorScale;
    pu[2] = L.mode; pu[3] = R.mode;
    pf[4] = this.width; pf[5] = this.height;
    pu[6] = this.showSplit ? 1 : 0;
    pu[7] = 0; // no tone mapping, as in the paper's renderer
    pf[8] = this.external?.near ?? 0.1;
    pf[9] = this.external?.far ?? 1000;
    pf[10] = this.sourceCrop.x; pf[11] = this.sourceCrop.w;
    pu[12] = L.levelZero ? 1 : 0; pu[13] = R.levelZero ? 1 : 0;
    pu[14] = L.skyPass ? 1 : 0; pu[15] = R.skyPass ? 1 : 0;
    // Disparity views: focal length in pixels of the view times the baseline between the source and
    // the shown eye (the IPD with lateral warping, half of it with center warping).
    const tanY = Math.tan(this.view.fovY / 2), tanX = tanY * (this.width / this.height);
    pf[16] = (this.width / 2 / tanX) * (this.view.warpMode === "center" ? this.view.ipd / 2 : this.view.ipd);
    this.device.queue.writeBuffer(this.metricsUniform, 0, new Uint32Array([0, 0, 0, 0]));
    this.device.queue.writeBuffer(this.displayUniform, 0, params);
    if (!this.displayBind) {
      this.displayBind = this.device.createBindGroup({
        layout: this.displayPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.displayUniform } },
          { binding: 1, resource: L.color.createView() },
          { binding: 2, resource: R.color.createView() },
          { binding: 3, resource: L.hole.createView() },
          { binding: 4, resource: R.hole.createView() },
          { binding: 5, resource: this.target.color.createView() },
          { binding: 6, resource: { buffer: L.payload } },
          { binding: 7, resource: { buffer: R.payload } },
          { binding: 8, resource: L.depth.createView() },
          { binding: 9, resource: R.depth.createView() },
        ],
      });
    }
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      timestampWrites: profiler.pass("Split view", "present", { reads: [...new Set([...this.shownResource(0), ...this.shownResource(1)])], writes: ["screen"] }),
    });
    pass.setPipeline(this.displayPipeline);
    pass.setBindGroup(0, this.displayBind);
    pass.draw(3);
    pass.end();
    this.drawStrip(encoder, 0);
    this.drawStrip(encoder, 1);

    // Every 15th computed frame: PSNR of each warped side against the ground truth.
    if (measure) {
      const tiles = Math.ceil(this.width / 16) * Math.ceil(this.height / 16);
      for (let i = 0; i < 2; ++i) {
        const side = this.sides[i];
        if (side.source !== "warp" || !this.runs[i]) continue;
        // Scored on the final result whatever view is shown. Not profiled: not part of the method.
        const run = this.runs[i]!;
        const cp = encoder.beginComputePass();
        cp.setPipeline(this.metricsPipeline);
        cp.setBindGroup(0, this.device.createBindGroup({
          layout: this.metricsPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: run.display.createView() },
            { binding: 1, resource: this.target.color.createView() },
            { binding: 2, resource: { buffer: this.partials[i] } },
            { binding: 3, resource: { buffer: this.metricsUniform } },
            { binding: 4, resource: run.hole.createView() },
          ],
        }));
        cp.dispatchWorkgroups(Math.ceil(this.width / 16), Math.ceil(this.height / 16));
        cp.end();
        encoder.copyBufferToBuffer(this.partials[i], 0, this.readback!, i * tiles * 12, tiles * 12);
      }
    }
    let frameReadback: GPUBuffer | null = null;
    if (timeFrame) {
      const end = encoder.beginComputePass({ timestampWrites: { querySet: this.frameQuery!, endOfPassWriteIndex: 1 } });
      end.end();
      frameReadback = this.frameQueryReadbacks.pop() ?? this.device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      encoder.resolveQuerySet(this.frameQuery!, 0, 2, this.frameQueryResolve!, 0);
      encoder.copyBufferToBuffer(this.frameQueryResolve!, 0, frameReadback, 0, 16);
    }
    const timestamps = profiler.resolve(encoder);
    this.device.queue.submit([encoder.finish()]);
    const submitted = performance.now();
    this.pending.push(submitted);
    const done = () => { const k = this.pending.indexOf(submitted); if (k >= 0) this.pending.splice(k, 1); };
    this.device.queue.onSubmittedWorkDone().then(
      () => {
        // Only computed frames say how long the GPU takes; a still frame only presents. Without
        // timestamps the time to the reported completion stands in.
        if (!still && !timeFrame) this.gpuFrameMs.push(performance.now() - submitted);
        done();
      },
      done,
    );
    if (frameReadback) {
      const rb = frameReadback;
      rb.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigUint64Array(rb.getMappedRange());
        const ms = Number(t[1] - t[0]) / 1e6;
        rb.unmap();
        this.frameQueryReadbacks.push(rb);
        if (ms > 0 && ms < 2000) this.gpuFrameMs.push(ms);
      }, () => {});
    }
    profiler.collect(timestamps);
    if (measure) this.collect(this.readback!, this.width, this.height);
    this.lastFrame = still ? "still" : "computed";
    return true;
  }

  private collect(buffer: GPUBuffer, width: number, height: number) {
    this.readbackPending = true;
    const sides = this.sides.map((s, i) => s.source === "warp" && this.runs[i] !== null);
    const sourceWidth = this.srcWidth;
    buffer.mapAsync(GPUMapMode.READ).then(() => {
      const tiles = Math.ceil(width / 16) * Math.ceil(height / 16);
      const data = buffer.getMappedRange();
      const scores: [SideScores | null, SideScores | null] = [null, null];
      const toPsnr = (sum: number, n: number) => (sum > 0 ? 10 * Math.log10(n / sum) : Infinity);
      for (let i = 0; i < 2; ++i) {
        if (!sides[i]) continue;
        // Per tile: squared error over all pixels, over the hole pixels, and the hole count.
        const p = new Float32Array(data, i * tiles * 12, tiles * 3);
        let all = 0, hole = 0, holes = 0;
        for (let k = 0; k < tiles; ++k) { all += p[3 * k]; hole += p[3 * k + 1]; holes += p[3 * k + 2]; }
        scores[i] = {
          psnr: toPsnr(all, width * height * 3),
          holePsnr: holes > 0 ? toPsnr(hole, holes * 3) : null,
          holeFraction: holes / (width * height),
        };
      }
      this.stats = { scores, width, height, sourceWidth };
      buffer.unmap();
      this.readbackPending = false;
      if (buffer !== this.readback) buffer.destroy();
    }).catch(() => {
      this.readbackPending = false;
    });
  }

  destroy() {
    this.external?.destroy();
    this.destroySized();
    this.dummy?.destroy();
    this.skyMap?.destroy();
    this.profiler.destroy();
    this.device.destroy();
  }
}

// Layout of the pyramid strip: one column per level, the pull level in the top row and the push
// level in the bottom row. Columns shrink with the level down to a minimum, so that the strip
// reads as a pyramid, and every level keeps the aspect ratio of the view.
export function pyramidStripLayout(width: number, height: number, sizes: [number, number][]) {
  const gap = Math.max(2, Math.round(height * 0.03));
  const rowH = (height - 3 * gap) / 2;
  const aspect = sizes[0][0] / Math.max(sizes[0][1], 1);
  const scale = (l: number) => Math.max(0.28, 0.8 ** l);
  const total = sizes.reduce((sum, _, l) => sum + scale(l), 0);
  const unit = Math.min((width - (sizes.length + 1) * gap) / total, rowH * aspect);
  const rects: { phase: "pull" | "push"; level: number; x: number; y: number; w: number; h: number }[] = [];
  let x = gap;
  sizes.forEach((_, l) => {
    const w = Math.floor(unit * scale(l));
    const h = Math.max(1, Math.floor(w / aspect));
    for (const [row, phase] of (["pull", "push"] as const).entries()) {
      const y = Math.round(gap + row * (rowH + gap) + (rowH - h) / 2);
      rects.push({ phase, level: l, x: Math.round(x), y, w: Math.max(1, w), h });
    }
    x += w + gap;
  });
  return rects;
}
