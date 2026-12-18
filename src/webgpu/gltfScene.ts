// Loader and deferred renderer for the converted paper scene (public/scenes/<name>/, written by
// scripts/build-scene.mjs). The passes follow the reference renderer of the public repository:
// G-buffer + area-light emitters, shadow map, HBAO, deferred OpenPBR lighting with LTC area
// lights, FXAA. See shaders/gltf.wgsl.ts for the shader-level differences.

import { fxaaWgsl, gbufferWgsl, hbaoWgsl, lightingWgsl, mipWgsl } from "./shaders/gltf.wgsl";
import type { EyeTarget, PassTimer, SceneDebugTargets, SceneDrawer } from "./sceneDrawer";
import type { Vec3 } from "./math";
import { fetchWithProgress, gunzipIfNeeded } from "./fetchUtil";

interface MaterialDesc {
  name: string;
  baseColor: string | null;
  baseColorFactor: number[];
  normal: string | null;
  metallicRoughness: string | null;
  metallicFactor: number;
  roughnessFactor: number;
  alphaCutoff: number;
  doubleSided: boolean;
  emissive: number[];
  emissiveTexture?: string | null;
}

interface Manifest {
  vertexCount: number;
  indexCount: number;
  vertexBytes: number;
  boundsMin: Vec3;
  boundsExtent: Vec3;
  // group: draws the demo can hide together ("tree": the cypress of the intel-sponza-tree profile).
  draws: { material: number; firstIndex: number; indexCount: number; group?: string }[];
  materials: MaterialDesc[];
  camera: { eye: Vec3; target: Vec3; fovYDeg: number };
  sunDirection: Vec3;
  // Scene-profile settings of the paper's renderer (scene_profile.hpp); Sponza defaults if absent.
  profile?: {
    shadow?: Partial<ShadowSettings>;
    areaLights?: AreaLightProfile;
    sky?: boolean;
  };
}

interface ShadowSettings {
  left: number; right: number; bottom: number; top: number;
  lightDistance: number; near: number; far: number; bias: number; size: number;
}

export interface LoadProgress {
  stage: string;
  fraction: number;
}

export type AreaLightProfile = "vr" | "vr-sculpture" | "none";

interface AreaLightDesc {
  position: Vec3;
  width: number;
  height: number;
  rotY: number; // turns
  rotZ: number; // turns
  color: Vec3;
  intensity: number;
  twoSided: boolean;
  visible?: boolean; // false: lights the scene, emitter surface not drawn
}

// light_presets.hpp makeVrAreaLights: bars forming the letters V and R.
const GOLD: Vec3 = [1.0, 0.84, 0.0];
const VR_LIGHTS: AreaLightDesc[] = [
  { position: [-1.6, 1.5, -2.25], width: 3.1, height: 0.3, rotY: 0, rotZ: 0.792, color: GOLD, intensity: 10, twoSided: true },
  { position: [-0.45, 1.5, -2.25], width: 3.1, height: 0.3, rotY: 0, rotZ: 0.208, color: GOLD, intensity: 10, twoSided: true },
  { position: [-1.0, 0.15, -2.25], width: 0.6, height: 0.3, rotY: 0, rotZ: 0.0, color: GOLD, intensity: 10, twoSided: true },
  { position: [1.2, 1.5, -2.25], width: 0.4, height: 3.0, rotY: 0, rotZ: 0.0, color: GOLD, intensity: 10, twoSided: true },
  { position: [2.0, 2.85, -2.25], width: 1.2, height: 0.3, rotY: 0, rotZ: 0.0, color: GOLD, intensity: 10, twoSided: true },
  { position: [2.0, 1.5, -2.25], width: 1.2, height: 0.3, rotY: 0, rotZ: 0.0, color: GOLD, intensity: 10, twoSided: true },
  { position: [2.75, 2.18, -2.25], width: 0.3, height: 1.05, rotY: 0, rotZ: 0.0, color: GOLD, intensity: 10, twoSided: true },
  { position: [1.95, 0.75, -2.25], width: 2.1, height: 0.3, rotY: 0, rotZ: 0.875, color: GOLD, intensity: 10, twoSided: true },
  { position: [1.95, 0.65, -2.25], width: 2.1, height: 0.2, rotY: 0, rotZ: 0.875, color: GOLD, intensity: 10, twoSided: true },
];

// RenderSettings defaults (render_settings.hpp).
const SUN_INTENSITY = 2.0;
// light_presets.hpp makeVrSculptureAreaLights: the VR bars plus a fill light in front of the
// sculpture, the lighting of the teaser (Fig. 1). The fill only lights the scene; its emitter
// surface is not drawn.
const SCULPTURE_FILL: AreaLightDesc = {
  position: [7.6, 2.0, 0.0], width: 2.0, height: 2.0, rotY: 0.138, rotZ: 0, color: [1.0, 247 / 255, 209 / 255], intensity: 1.9, twoSided: false, visible: false,
};

const EMITTER_RADIANCE_SCALE = 0.08;
const SHADOW: ShadowSettings = { left: -24, right: 24, bottom: -24, top: 24, lightDistance: 40, near: 1, far: 60, bias: 0.002, size: 4096 };

const VERTEX_STRIDE = 24;
const LIGHTS_SIZE = 64 + 16 + 16 + 16 + 16 * 64;

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = (v: Vec3): Vec3 => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };

// reference_stage.cpp makeLightSpace: lookAt(-dir * distance, 0, up), orthoRH_ZO.
function lightSpaceMatrix(direction: Vec3, SHADOW: ShadowSettings): Float32Array<ArrayBuffer> {
  const dir = normalize(direction);
  const up: Vec3 = Math.abs(dir[1]) > 0.999 ? [0, 0, 1] : [0, 1, 0];
  const eye: Vec3 = [-dir[0] * SHADOW.lightDistance, -dir[1] * SHADOW.lightDistance, -dir[2] * SHADOW.lightDistance];
  const f = normalize(sub([0, 0, 0], eye));
  const s = normalize(cross(f, up));
  const u = cross(s, f);
  const view = [s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0, -dot(s, eye), -dot(u, eye), dot(f, eye), 1];
  const { left: l, right: r, bottom: b, top: t, near: n, far: fa } = SHADOW;
  const proj = [2 / (r - l), 0, 0, 0, 0, 2 / (t - b), 0, 0, 0, 0, -1 / (fa - n), 0, -(r + l) / (r - l), -(t + b) / (t - b), -n / (fa - n), 1];
  const m = new Float32Array(16);
  for (let c = 0; c < 4; ++c) for (let row = 0; row < 4; ++row) {
    let acc = 0;
    for (let k = 0; k < 4; ++k) acc += proj[k * 4 + row] * view[c * 4 + k];
    m[c * 4 + row] = acc;
  }
  return m;
}

interface EyeResources {
  width: number;
  height: number;
  textures: GPUTexture[];
  gbufferViews: GPUTextureView[];
  hbao: GPUTexture;
  hbaoBind: GPUBindGroup;
  lightingBind: GPUBindGroup;
  fxaaBind: GPUBindGroup;
}

const LITE_TEXTURE_SIZE = 512;

export class GltfScene implements SceneDrawer {
  readonly near = 0.1;
  readonly far = 1000;
  // --sky of the paper's renderer; off by default for the Sponza profiles.
  sky = false;
  private areaProfile: AreaLightProfile = "vr";
  private shadow: ShadowSettings;
  // Defaults of the scene profile, for the controls of the page.
  readonly defaultAreaLights: AreaLightProfile;
  readonly defaultSky: boolean;
  readonly camera: Manifest["camera"];

  private device: GPUDevice;
  // G-buffer targets, 16 bytes per pixel instead of 28 (and 20 without rg11b10ufloat-renderable):
  // albedo in 8-bit sRGB like the textures it comes from, the normal as 0.5 n + 0.5 in 10 bits per
  // channel, the emission as small floats. Every format is read back as the same value up to
  // rounding, so both eyes still match each other and the shading is unchanged.
  private static gbufferFormatsFor(device: GPUDevice): GPUTextureFormat[] {
    const emissive: GPUTextureFormat = device.features.has("rg11b10ufloat-renderable") ? "rg11b10ufloat" : "rgba16float";
    return ["rgba8unorm-srgb", "rgb10a2unorm", emissive, "rgba8unorm"];
  }
  private get gbufferFormats() { return GltfScene.gbufferFormatsFor(this.device); }
  private gbufferPipeline: GPURenderPipeline;
  private emitterPipeline: GPURenderPipeline;
  private hbaoPipeline: GPURenderPipeline;
  private lightingPipeline: GPURenderPipeline;
  private fxaaPipeline: GPURenderPipeline;
  private vertexBuffer: GPUBuffer;
  private indexBuffer: GPUBuffer;
  private lightsUniform: GPUBuffer;
  private sceneBind: GPUBindGroup;   // gbuffer pipeline, group 1
  private emitterBind: GPUBindGroup; // emitter pipeline, group 1
  private lightingLightsBind: GPUBindGroup;
  private shadowMap: GPUTexture;
  private shadowPipeline: GPURenderPipeline;
  private shadowBinds: GPUBindGroup[];
  private shadowDirty = true;
  private materialBinds: GPUBindGroup[];
  private shadowMaterialBinds: GPUBindGroup[];
  private draws: Manifest["draws"];
  private linearSampler: GPUSampler;
  private shadowSampler: GPUSampler;
  private ltc: GPUTexture[];
  private eyeBinds = new WeakMap<GPUBuffer, Map<GPURenderPipeline, GPUBindGroup>>(); // released with the eye uniforms
  private eyes = new Map<GPUTexture, EyeResources>();
  private owned: { destroy(): void }[] = [];
  private sunDirection: Vec3;
  private envMap: GPUTexture;
  private hasEnvMap = false;
  private envSampler: GPUSampler;

  // lite: the lighter rendering for phones (HBAO at half resolution, one shadow sample, textures
  // of at most LITE_TEXTURE_SIZE).
  static async load(device: GPUDevice, baseUrl: string, onProgress: (p: LoadProgress) => void, options: { lite?: boolean } = {}): Promise<GltfScene> {
    const pipelinesPromise = GltfScene.compilePipelines(device, options.lite ?? false);
    const manifest: Manifest = await (await fetch(`${baseUrl}scene.json`)).json();
    const textures = new Set<string>();
    for (const m of manifest.materials) for (const t of [m.baseColor, m.normal, m.metallicRoughness, m.emissiveTexture]) if (t) textures.add(t);
    let loaded = 0;
    const totalTextures = textures.size;
    const geometryBytesEstimate = 16e6;
    let geometryBytes = 0;
    const report = (stage: string) =>
      onProgress({ stage, fraction: Math.min(1, 0.65 * Math.min(1, geometryBytes / geometryBytesEstimate) + 0.35 * (loaded / Math.max(1, totalTextures))) });

    const geometryPromise = fetchWithProgress(`${baseUrl}geometry.bin.gz`, (n) => { geometryBytes += n; report("Downloading geometry"); })
      .then(gunzipIfNeeded);
    const ltcPromise = Promise.all(["ltc_1", "ltc_2"].map(async (n) => (await fetch(`${baseUrl}${n}.rgba16f`)).arrayBuffer()));
    // A few textures are decoded at a time, so that the decoded images do not all sit in memory
    // at once. The lighter rendering for phones also caps them at LITE_TEXTURE_SIZE: phones give a
    // page far less memory than the full textures take (Sponza: about 240 MB on the GPU).
    const images = new Map<string, ImageBitmap>();
    const queue = [...textures];
    const decodeOptions: ImageBitmapOptions = { colorSpaceConversion: "none", premultiplyAlpha: "none" };
    const worker = async () => {
      for (let t = queue.shift(); t !== undefined; t = queue.shift()) {
        const blob = await (await fetch(baseUrl + t)).blob();
        let bitmap = await createImageBitmap(blob, decodeOptions);
        const largest = Math.max(bitmap.width, bitmap.height);
        if (options.lite && largest > LITE_TEXTURE_SIZE) {
          const f = LITE_TEXTURE_SIZE / largest;
          const smaller = await createImageBitmap(bitmap, { ...decodeOptions, resizeWidth: Math.max(1, Math.round(bitmap.width * f)), resizeHeight: Math.max(1, Math.round(bitmap.height * f)), resizeQuality: "high" });
          bitmap.close();
          bitmap = smaller;
        }
        images.set(t, bitmap);
        loaded++;
        report("Downloading textures");
      }
    };
    const texturePromise = Promise.all(Array.from({ length: options.lite ? 4 : 8 }, worker));
    const [geometry, ltc] = await Promise.all([geometryPromise, ltcPromise, texturePromise]);
    onProgress({ stage: "Compiling shaders", fraction: 1 });
    const pipelines = await pipelinesPromise;
    onProgress({ stage: "Uploading to the GPU", fraction: 1 });
    return new GltfScene(device, manifest, geometry, images, ltc, options.lite ?? false, pipelines);
  }

  // The render pipelines of the scene. They are compiled asynchronously while the scene downloads
  // (compilePipelines), so that compiling does not block the page; Safari compiles slowly.
  private static pipelineDescriptors(d: GPUDevice, lite: boolean) {
    const gmod = d.createShaderModule({ code: gbufferWgsl, label: "paper gbuffer" });
    const vertexLayout: GPUVertexBufferLayout = {
      arrayStride: VERTEX_STRIDE,
      attributes: [
        { shaderLocation: 0, offset: 0, format: "unorm16x4" },
        { shaderLocation: 1, offset: 8, format: "snorm16x2" },
        { shaderLocation: 2, offset: 12, format: "float32x2" },
        { shaderLocation: 3, offset: 20, format: "unorm8x4" },
      ],
    };
    const gbufferTargets: GPUColorTargetState[] = GltfScene.gbufferFormatsFor(d).map((format) => ({ format }));
    // gbuffer_pass.cpp: LessOrEqual.
    const depthState: GPUDepthStencilState = { format: "depth32float", depthWriteEnabled: true, depthCompare: "less-equal" };
    const gbuffer: GPURenderPipelineDescriptor = ({
      layout: "auto",
      vertex: { module: gmod, entryPoint: "vsMain", buffers: [vertexLayout] },
      fragment: { module: gmod, entryPoint: "fsMain", targets: gbufferTargets },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: depthState,
    });
    const emitter: GPURenderPipelineDescriptor = ({
      layout: "auto",
      vertex: { module: gmod, entryPoint: "vsEmitter" },
      fragment: { module: gmod, entryPoint: "fsEmitter", targets: gbufferTargets },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: depthState,
    });
    const shadow: GPURenderPipelineDescriptor = ({
      layout: "auto",
      vertex: { module: gmod, entryPoint: "vsShadow", buffers: [vertexLayout] },
      fragment: { module: gmod, entryPoint: "fsShadow", targets: [] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: depthState,
    });
    const hmod = d.createShaderModule({ code: hbaoWgsl, label: "paper hbao" });
    const hbao: GPURenderPipelineDescriptor = ({
      layout: "auto",
      vertex: { module: hmod, entryPoint: "vsFullscreen" },
      fragment: { module: hmod, entryPoint: "fsMain", targets: [{ format: "r8unorm" }] },
    });
    const lmod = d.createShaderModule({ code: lightingWgsl, label: "paper lighting" });
    const lighting: GPURenderPipelineDescriptor = ({
      layout: "auto",
      vertex: { module: lmod, entryPoint: "vsFullscreen" },
      fragment: { module: lmod, entryPoint: "fsMain", targets: [{ format: "rgba16float" }], constants: { LITE_SHADOW: lite ? 1 : 0 } },
    });
    const fmod = d.createShaderModule({ code: fxaaWgsl, label: "paper fxaa" });
    const fxaa: GPURenderPipelineDescriptor = ({
      layout: "auto",
      vertex: { module: fmod, entryPoint: "vsFullscreen" },
      fragment: { module: fmod, entryPoint: "fsMain", targets: [{ format: "rgba16float" }] },
    });

    const mipModule = d.createShaderModule({ code: mipWgsl, label: "mip generation" });
    const mip: GPURenderPipelineDescriptor = {
      layout: "auto",
      vertex: { module: mipModule, entryPoint: "vsMip" },
      fragment: { module: mipModule, entryPoint: "fsMip", targets: [{ format: "rgba8unorm" }] },
    };
    return { gbuffer, emitter, shadow, hbao, lighting, fxaa, mip };
  }

  private static async compilePipelines(d: GPUDevice, lite: boolean) {
    const descriptors = GltfScene.pipelineDescriptors(d, lite);
    const names = Object.keys(descriptors) as (keyof typeof descriptors)[];
    const compiled = await Promise.all(names.map((n) => d.createRenderPipelineAsync({ ...descriptors[n], label: `scene ${n}` })));
    return Object.fromEntries(names.map((n, i) => [n, compiled[i]])) as Record<keyof typeof descriptors, GPURenderPipeline>;
  }

  private constructor(device: GPUDevice, manifest: Manifest, geometry: ArrayBuffer, images: Map<string, ImageBitmap>, ltcData: ArrayBuffer[], private readonly lite: boolean,
    pipelines: Awaited<ReturnType<typeof GltfScene.compilePipelines>>) {
    this.device = device;
    this.camera = manifest.camera;
    this.sunDirection = manifest.sunDirection;
    this.shadow = { ...SHADOW, ...manifest.profile?.shadow };
    this.defaultAreaLights = manifest.profile?.areaLights ?? "vr";
    this.defaultSky = manifest.profile?.sky ?? false;
    this.sky = this.defaultSky;
    const d = device;
    this.gbufferPipeline = pipelines.gbuffer;
    this.emitterPipeline = pipelines.emitter;
    this.shadowPipeline = pipelines.shadow;
    this.hbaoPipeline = pipelines.hbao;
    this.lightingPipeline = pipelines.lighting;
    this.fxaaPipeline = pipelines.fxaa;

    this.vertexBuffer = d.createBuffer({ size: manifest.vertexBytes, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(this.vertexBuffer, 0, geometry, 0, manifest.vertexBytes);
    this.indexBuffer = d.createBuffer({ size: manifest.indexCount * 4, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(this.indexBuffer, 0, geometry, manifest.vertexBytes, manifest.indexCount * 4);
    this.owned.push(this.vertexBuffer, this.indexBuffer);

    this.linearSampler = d.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });
    this.shadowSampler = d.createSampler({ compare: "less-equal", magFilter: "linear", minFilter: "linear" });

    // Environment map (set by the renderer once it has loaded); a 1 x 1 placeholder until then.
    this.envMap = d.createTexture({ size: { width: 1, height: 1 }, format: "rgb9e5ufloat", usage: GPUTextureUsage.TEXTURE_BINDING });
    this.owned.push(this.envMap);
    this.envSampler = d.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "repeat", addressModeV: "clamp-to-edge" });

    // LTC tables.
    this.ltc = ltcData.map((data) => {
      const t = d.createTexture({ size: { width: 64, height: 64 }, format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      d.queue.writeTexture({ texture: t }, data, { bytesPerRow: 64 * 8 }, { width: 64, height: 64 });
      this.owned.push(t);
      return t;
    });

    // Material textures with mip chains, generated in the stored (sRGB-encoded) space.
    const mipPipeline = pipelines.mip;
    const mipSampler = d.createSampler({ minFilter: "linear", magFilter: "linear" });
    const upload = (bitmap: ImageBitmap) => {
      const levels = Math.floor(Math.log2(Math.max(bitmap.width, bitmap.height))) + 1;
      const t = d.createTexture({
        size: { width: bitmap.width, height: bitmap.height },
        format: "rgba8unorm",
        mipLevelCount: levels,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      d.queue.copyExternalImageToTexture({ source: bitmap }, { texture: t }, { width: bitmap.width, height: bitmap.height });
      const enc = d.createCommandEncoder();
      for (let l = 1; l < levels; ++l) {
        const pass = enc.beginRenderPass({
          colorAttachments: [{ view: t.createView({ baseMipLevel: l, mipLevelCount: 1 }), loadOp: "clear", storeOp: "store" }],
        });
        pass.setPipeline(mipPipeline);
        pass.setBindGroup(0, d.createBindGroup({
          layout: mipPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: t.createView({ baseMipLevel: l - 1, mipLevelCount: 1 }) },
            { binding: 1, resource: mipSampler },
          ],
        }));
        pass.draw(3);
        pass.end();
      }
      d.queue.submit([enc.finish()]);
      bitmap.close();
      this.owned.push(t);
      return t;
    };
    const solid = (rgba: number[]) => {
      const t = d.createTexture({ size: { width: 1, height: 1 }, format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      d.queue.writeTexture({ texture: t }, new Uint8Array(rgba), { bytesPerRow: 4 }, { width: 1, height: 1 });
      this.owned.push(t);
      return t;
    };
    const white = solid([255, 255, 255, 255]);
    const flat = solid([128, 128, 255, 255]);
    const gpuTextures = new Map<string, GPUTexture>();
    for (const [name, bitmap] of images) gpuTextures.set(name, upload(bitmap));

    // Uniforms.
    const sceneUniform = d.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(sceneUniform, 0, new Float32Array([...manifest.boundsMin, 0, ...manifest.boundsExtent, 0]));
    this.lightsUniform = d.createBuffer({ size: LIGHTS_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.owned.push(sceneUniform, this.lightsUniform);
    this.setAreaLights(this.defaultAreaLights);

    this.shadowMap = d.createTexture({ size: { width: this.shadow.size, height: this.shadow.size }, format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.owned.push(this.shadowMap);

    const bg = (p: GPURenderPipeline, group: number, entries: GPUBindGroupEntry[]) => d.createBindGroup({ layout: p.getBindGroupLayout(group), entries });
    this.sceneBind = bg(this.gbufferPipeline, 1, [{ binding: 1, resource: { buffer: sceneUniform } }]);
    this.emitterBind = bg(this.emitterPipeline, 1, [{ binding: 0, resource: { buffer: this.lightsUniform } }]);
    this.shadowBinds = [
      bg(this.shadowPipeline, 0, []),
      bg(this.shadowPipeline, 1, [{ binding: 0, resource: { buffer: this.lightsUniform } }, { binding: 1, resource: { buffer: sceneUniform } }]),
    ];
    this.lightingLightsBind = bg(this.lightingPipeline, 1, [{ binding: 0, resource: { buffer: this.lightsUniform } }]);

    const materialSampler = d.createSampler({
      magFilter: "linear", minFilter: "linear", mipmapFilter: "linear",
      addressModeU: "repeat", addressModeV: "repeat", maxAnisotropy: 8,
    });
    const materialUniforms = manifest.materials.map((m) => {
      const u = d.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.owned.push(u);
      d.queue.writeBuffer(u, 0, new Float32Array([
        ...m.baseColorFactor, ...m.emissive, m.emissiveTexture ? 1 : 0,
        m.alphaCutoff, m.normal ? 1 : 0, m.metallicRoughness ? 1 : 0, m.doubleSided ? 1 : 0,
        m.metallicFactor ?? 1, m.roughnessFactor ?? 1, 0, 0,
      ]));
      return u;
    });
    // The shadow pass reads the alpha test and the culling of each material (shadow.slang).
    this.shadowMaterialBinds = manifest.materials.map((m, i) => bg(this.shadowPipeline, 2, [
      { binding: 0, resource: { buffer: materialUniforms[i] } },
      { binding: 1, resource: (m.baseColor ? gpuTextures.get(m.baseColor)! : white).createView() },
      { binding: 4, resource: materialSampler },
    ]));
    this.materialBinds = manifest.materials.map((m, i) => {
      const u = materialUniforms[i];
      return bg(this.gbufferPipeline, 2, [
        { binding: 0, resource: { buffer: u } },
        { binding: 1, resource: (m.baseColor ? gpuTextures.get(m.baseColor)! : white).createView() },
        { binding: 2, resource: (m.normal ? gpuTextures.get(m.normal)! : flat).createView() },
        { binding: 3, resource: (m.metallicRoughness ? gpuTextures.get(m.metallicRoughness)! : white).createView() },
        { binding: 4, resource: materialSampler },
        { binding: 5, resource: (m.emissiveTexture ? gpuTextures.get(m.emissiveTexture)! : white).createView() },
      ]);
    });
    // Blended materials, the Sponza dirt decals included, are drawn alpha-tested at 0.5 as in
    // scene.cpp (the converter sets the cutoff).
    this.draws = manifest.draws;
  }

  // Selects the area-light layout (--area-light-profile): "vr" is the default of the Sponza
  // profiles, "vr-sculpture" adds the teaser's fill light on the sculpture, "none" is the setting
  // of the quality comparison.
  version = 0;

  setAreaLights(profile: AreaLightProfile) {
    this.version++;
    this.areaProfile = profile;
    const lights = profile === "vr" ? VR_LIGHTS : profile === "vr-sculpture" ? [...VR_LIGHTS, SCULPTURE_FILL] : [];
    const buf = new ArrayBuffer(LIGHTS_SIZE);
    const f = new Float32Array(buf);
    const u = new Uint32Array(buf);
    f.set(lightSpaceMatrix(this.sunDirection, this.shadow), 0);
    f.set([...this.sunDirection, this.shadow.bias], 16);
    f.set([SUN_INTENSITY, SUN_INTENSITY, SUN_INTENSITY, SUN_INTENSITY], 20); // white color * intensity, intensity
    u[24] = lights.length;
    f[25] = EMITTER_RADIANCE_SCALE;
    u[26] = 1; // shadows
    u[27] = this.sky ? (this.hasEnvMap ? 2 : 1) : 0;
    lights.forEach((l, i) => {
      const a = l.rotZ * 2 * Math.PI, b = l.rotY * 2 * Math.PI;
      // reference_stage.cpp: rotation = Rz(rotZ) * Ry(rotY); u = R x * width/2, v = R y * height/2.
      const ux: Vec3 = [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), -Math.sin(b)];
      const vy: Vec3 = [-Math.sin(a), Math.cos(a), 0];
      const o = 28 + i * 16;
      f.set([...l.position, l.intensity], o);
      f.set([...ux.map((x) => x * l.width * 0.5), l.twoSided ? 1 : 0], o + 4);
      f.set([...vy.map((x) => x * l.height * 0.5), l.visible === false ? 1 : 0], o + 8);
      f.set([...l.color, 0], o + 12);
    });
    this.device.queue.writeBuffer(this.lightsUniform, 0, buf);
  }

  // The renderer owns the map; the lighting bind groups are rebuilt for it.
  setSkyMap(map: GPUTexture) {
    this.envMap = map;
    this.hasEnvMap = true;
    for (const r of this.eyes.values()) for (const t of r.textures) t.destroy();
    this.eyes.clear();
    this.setAreaLights(this.areaProfile);
  }

  setSky(enabled: boolean) {
    this.sky = enabled;
    this.setAreaLights(this.areaProfile);
  }

  // Draw groups of the scene ("tree" in Sponza) and which of them are hidden. Hiding the cypress
  // turns the intel-sponza-tree profile into intel-sponza-study.
  get groups(): string[] {
    return [...new Set(this.draws.flatMap((d) => (d.group ? [d.group] : [])))];
  }
  private hiddenGroups = new Set<string>();
  isGroupVisible(group: string) {
    return !this.hiddenGroups.has(group);
  }
  setGroupVisible(group: string, visible: boolean) {
    if (visible === !this.hiddenGroups.has(group)) return;
    if (visible) this.hiddenGroups.delete(group);
    else this.hiddenGroups.add(group);
    this.gbufferBundles.clear();
    this.shadowDirty = true;
    this.version++;
  }
  private drawn(d: Manifest["draws"][number]) {
    return !d.group || !this.hiddenGroups.has(d.group);
  }

  private eyeBind(pipeline: GPURenderPipeline, uniform: GPUBuffer) {
    let m = this.eyeBinds.get(uniform);
    if (!m) { m = new Map(); this.eyeBinds.set(uniform, m); }
    let b = m.get(pipeline);
    if (!b) {
      b = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniform } }] });
      m.set(pipeline, b);
    }
    return b;
  }

  private eyeResources(eye: EyeTarget): EyeResources {
    const existing = this.eyes.get(eye.color);
    if (existing) return existing;
    // The renderer draws two eyes, which may differ in size (the wider center view of center
    // warping), and replaces them together on a resize. Only the two most recent targets are kept.
    while (this.eyes.size >= 2) {
      const [key, r] = this.eyes.entries().next().value!;
      for (const t of r.textures) t.destroy();
      this.eyes.delete(key);
    }
    const d = this.device;
    const size = { width: eye.color.width, height: eye.color.height };
    const tex = (format: GPUTextureFormat) => d.createTexture({ size, format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const [albedoFormat, normalFormat, emissiveFormat, mraoFormat] = this.gbufferFormats;
    const albedo = tex(albedoFormat), normal = tex(normalFormat), emissive = tex(emissiveFormat), mrao = tex(mraoFormat);
    // The lighter rendering computes the ambient occlusion at half resolution; the lighting pass
    // samples it with its normalized coordinates and a linear filter either way.
    const hbao = this.lite
      ? d.createTexture({ size: { width: Math.max(1, size.width >> 1), height: Math.max(1, size.height >> 1) }, format: "r8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING })
      : tex("r8unorm");
    const bg = (p: GPURenderPipeline, group: number, entries: GPUBindGroupEntry[]) => d.createBindGroup({ layout: p.getBindGroupLayout(group), entries });
    const res: EyeResources = {
      width: size.width,
      height: size.height,
      textures: [albedo, normal, emissive, mrao, hbao],
      gbufferViews: [albedo.createView(), normal.createView(), emissive.createView(), mrao.createView()],
      hbao,
      hbaoBind: bg(this.hbaoPipeline, 1, [
        { binding: 0, resource: eye.depth.createView() },
        { binding: 1, resource: normal.createView() },
        { binding: 2, resource: this.linearSampler },
      ]),
      lightingBind: bg(this.lightingPipeline, 2, [
        { binding: 0, resource: albedo.createView() },
        { binding: 1, resource: normal.createView() },
        { binding: 2, resource: emissive.createView() },
        { binding: 3, resource: mrao.createView() },
        { binding: 4, resource: eye.depth.createView() },
        { binding: 5, resource: this.shadowMap.createView() },
        { binding: 6, resource: this.shadowSampler },
        { binding: 7, resource: hbao.createView() },
        { binding: 8, resource: this.linearSampler },
        { binding: 9, resource: this.ltc[0].createView() },
        { binding: 10, resource: this.ltc[1].createView() },
        { binding: 11, resource: this.envMap.createView() },
        { binding: 12, resource: this.envSampler },
      ]),
      fxaaBind: bg(this.fxaaPipeline, 0, [
        { binding: 0, resource: eye.linear.createView() },
        { binding: 1, resource: this.linearSampler },
      ]),
    };
    this.eyes.set(eye.color, res);
    return res;
  }

  debugTargets(eye: EyeTarget): SceneDebugTargets | null {
    const r = this.eyes.get(eye.color);
    if (!r) return null;
    const [albedo, normal, emissive, material, ao] = r.textures;
    return { albedo, normal, emissive, material, ao };
  }

  // G-buffer draw list of each eye (by its uniform buffer), recorded once as a render bundle: the
  // scene is static, and replaying a bundle saves encoding every draw again in every frame.
  private gbufferBundles = new Map<GPUBuffer, GPURenderBundle>();
  private gbufferBundle(uniform: GPUBuffer) {
    let b = this.gbufferBundles.get(uniform);
    if (b) return b;
    // The renderer replaces its eye buffers on a resize; only the most recent ones are kept.
    while (this.gbufferBundles.size >= 4) this.gbufferBundles.delete(this.gbufferBundles.keys().next().value!);
    const e = this.device.createRenderBundleEncoder({ colorFormats: this.gbufferFormats, depthStencilFormat: "depth32float", label: "G-buffer" });
    e.setPipeline(this.gbufferPipeline);
    e.setBindGroup(0, this.eyeBind(this.gbufferPipeline, uniform));
    e.setBindGroup(1, this.sceneBind);
    e.setVertexBuffer(0, this.vertexBuffer);
    e.setIndexBuffer(this.indexBuffer, "uint32");
    for (const dr of this.draws) {
      if (!this.drawn(dr)) continue;
      e.setBindGroup(2, this.materialBinds[dr.material]);
      e.drawIndexed(dr.indexCount, 1, dr.firstIndex, 0, 0);
    }
    e.setPipeline(this.emitterPipeline);
    e.setBindGroup(0, this.eyeBind(this.emitterPipeline, uniform));
    e.setBindGroup(1, this.emitterBind);
    e.draw(16 * 6);
    b = e.finish();
    this.gbufferBundles.set(uniform, b);
    return b;
  }

  render(encoder: GPUCommandEncoder, eye: EyeTarget, timer?: PassTimer, options?: { skip?: boolean }) {
    const time: PassTimer = timer ?? (() => undefined);
    if (options?.skip) {
      time("Shadow map", { reads: ["scene"], writes: ["shadow map"] }, { cached: true });
      time("G-buffer", { reads: ["scene"], writes: ["G-buffer", "depth"] }, { cached: true });
      time("HBAO", { reads: ["depth", "G-buffer"], writes: ["AO"] }, { cached: true });
      time("Lighting", { reads: ["G-buffer", "depth", "AO", "shadow map"], writes: ["lit color"] }, { cached: true });
      time("FXAA", { reads: ["lit color"], writes: ["color"] }, { cached: true });
      return;
    }
    // The scene and the sun are static: the shadow map is rendered once and reused.
    const shadowWrites = time("Shadow map", { reads: ["scene"], writes: ["shadow map"] }, { cached: !this.shadowDirty });
    if (this.shadowDirty) {
      const pass = encoder.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: { view: this.shadowMap.createView(), depthLoadOp: "clear", depthClearValue: 1, depthStoreOp: "store" },
        timestampWrites: shadowWrites,
      });
      pass.setPipeline(this.shadowPipeline);
      this.shadowBinds.forEach((b, i) => pass.setBindGroup(i, b));
      pass.setVertexBuffer(0, this.vertexBuffer);
      pass.setIndexBuffer(this.indexBuffer, "uint32");
      for (const dr of this.draws) {
        if (!this.drawn(dr)) continue;
        pass.setBindGroup(2, this.shadowMaterialBinds[dr.material]);
        pass.drawIndexed(dr.indexCount, 1, dr.firstIndex, 0, 0);
      }
      pass.end();
      this.shadowDirty = false;
    }
    const r = this.eyeResources(eye);

    // G-buffer and emitters.
    const g = encoder.beginRenderPass({
      colorAttachments: r.gbufferViews.map((view) => ({ view, loadOp: "clear" as const, storeOp: "store" as const, clearValue: { r: 0, g: 0, b: 0, a: 0 } })),
      depthStencilAttachment: { view: eye.depth.createView(), depthLoadOp: "clear", depthClearValue: 1, depthStoreOp: "store" },
      timestampWrites: time("G-buffer", { reads: ["scene"], writes: ["G-buffer", "depth"] }),
    });
    g.executeBundles([this.gbufferBundle(eye.uniform)]);
    g.end();

    const fullscreen = (target: GPUTextureView, pipeline: GPURenderPipeline, binds: [number, GPUBindGroup][], timestampWrites?: GPURenderPassTimestampWrites) => {
      const p = encoder.beginRenderPass({
        colorAttachments: [{ view: target, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        timestampWrites,
      });
      p.setPipeline(pipeline);
      for (const [i, b] of binds) p.setBindGroup(i, b);
      p.draw(3);
      p.end();
    };
    fullscreen(r.hbao.createView(), this.hbaoPipeline, [[0, this.eyeBind(this.hbaoPipeline, eye.uniform)], [1, r.hbaoBind]],
      time("HBAO", { reads: ["depth", "G-buffer"], writes: ["AO"] }));
    fullscreen(eye.linear.createView(), this.lightingPipeline, [[0, this.eyeBind(this.lightingPipeline, eye.uniform)], [1, this.lightingLightsBind], [2, r.lightingBind]],
      time("Lighting", { reads: ["G-buffer", "depth", "AO", "shadow map"], writes: ["lit color"] }));
    fullscreen(eye.color.createView(), this.fxaaPipeline, [[0, r.fxaaBind]], time("FXAA", { reads: ["lit color"], writes: ["color"] }));
  }

  destroy() {
    for (const r of this.eyes.values()) for (const t of r.textures) t.destroy();
    this.eyes.clear();
    for (const o of this.owned) o.destroy();
    this.owned = [];
  }
}
