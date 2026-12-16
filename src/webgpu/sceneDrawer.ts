// A scene the stereo renderer draws into an eye's color and depth targets. The eye uniform
// buffer holds viewProj, invViewProj, the camera position, view and invProj (272 bytes; see View
// in the scene shaders).
export interface EyeTarget {
  // The paper's reference stage writes two images: the warp samples the lit image before FXAA
  // (reference_stage.cpp: "The warp does not sample antialiased colour"); the FXAA image is the
  // displayed eye and the ground truth.
  linear: GPUTexture; // rgba16float, lit radiance before FXAA: the warp source
  color: GPUTexture;  // rgba16float, after FXAA: display and ground truth
  depth: GPUTexture;  // depth32float, 1 = sky
  uniform: GPUBuffer;
}

// Registers one pass of the scene with the profiler and returns its timestamp writes, if timed.
// Resource names are local to the eye ("depth", "gbuffer"), except the shared ones ("shadow map",
// "scene"), which the renderer keeps as they are. `cached` marks a pass that was not executed
// because its result is reused.
export type PassTimer = (
  label: string,
  io: { reads?: string[]; writes?: string[] },
  options?: { cached?: boolean },
) => GPURenderPassTimestampWrites | undefined;

// Intermediate targets of the deferred renderer, for the debug views.
export interface SceneDebugTargets {
  albedo: GPUTexture;   // rgba8unorm-srgb, linear base color
  normal: GPUTexture;   // rgb10a2unorm, world-space normal as 0.5 n + 0.5 (n zero for emitters and the sky)
  emissive: GPUTexture; // rg11b10ufloat (rgba16float without that renderable format), linear emission
  material: GPUTexture; // rgba8unorm: metallic, roughness
  ao: GPUTexture;       // r8unorm, HBAO before the blur of the lighting pass
}

export interface SceneDrawer {
  readonly near: number;
  readonly far: number;
  // Whether the scene draws a sky (--sky): enables the sky passes of the warp.
  readonly sky: boolean;
  // Changes whenever what render() draws changes (lights, sky, environment map), so that the
  // renderer can reuse a frame while nothing changed.
  readonly version: number;
  // Receives the shared environment map once it has loaded.
  setSkyMap?(map: GPUTexture): void;
  // With skip, the eye keeps its last image: the passes are only registered with the timer, as
  // reused.
  render(encoder: GPUCommandEncoder, eye: EyeTarget, timer?: PassTimer, options?: { skip?: boolean }): void;
  // The intermediate targets of the last render of an eye, for the debug views; null before the
  // eye was rendered.
  debugTargets?(eye: EyeTarget): SceneDebugTargets | null;
  destroy(): void;
}
