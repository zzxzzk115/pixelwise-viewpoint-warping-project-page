// WGSL port of the reference renderer shaders of
// https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public:
//   assets/shaders/slang/reference/{gbuffer, shadow, area_light_debug, deferred_lighting}.slang,
//   assets/shaders/slang/post/{hbao, post_process}.slang,
//   assets/shaders/slang_modules/{camera, brdf, normal_mapping, lights, openpbr, ltc}.slang.
// Differences forced by WebGPU or the web scene are marked "WebGPU:". The repository holds the
// reference implementation.
import { paperSkyWgsl } from "./sky.wgsl";

// Eye uniform shared with the stereo renderer (renderer.ts writeEye): 272 bytes. It holds the
// matrices of camera.slang Camera that these passes read, and the camera position.
const viewBlock = /* wgsl */ `
struct View {
  viewProj : mat4x4<f32>,
  invViewProj : mat4x4<f32>,
  cameraPos : vec4<f32>,
  view : mat4x4<f32>,
  invProj : mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> view : View;

const PI = 3.14159265359;

// camera.slang viewPositionFromDepth. Texture coordinates have a top-left origin; clip space is
// Y-up.
fn viewPositionFromDepth(z : f32, uv : vec2<f32>) -> vec3<f32> {
  let clip = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
  let v = view.invProj * clip;
  return v.xyz / v.w;
}

struct FullscreenOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) uv : vec2<f32>,
};

// vertexMain of deferred_lighting.slang and hbao.slang. Fullscreen triangle. Clip space is Y-up
// and texture v grows downward, so v is flipped.
@vertex
fn vsFullscreen(@builtin(vertex_index) vid : u32) -> FullscreenOut {
  let corner = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
  var o : FullscreenOut;
  o.clip = vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2<f32>(corner.x, 1.0 - corner.y);
  return o;
}
`;

// ---------------------------------------------------------------------------------------------
// lights.slang: light uniform block.
// WebGPU: reduced LightBlock for the web scene: no point lights, 16 instead of 32 area lights,
// the directional color premultiplied by its intensity, the shadow bias in direction.w and the
// sky colors as constants (sky.wgsl.ts). Reference only; see the repository for the
// implementation.
const lightBlock = /* wgsl */ `
struct AreaLight {
  posIntensity : vec4<f32>, // xyz position, w intensity
  uTwoSided : vec4<f32>,    // xyz half-axis U, w twoSided (0/1)
  vPadding : vec4<f32>,     // xyz half-axis V, w = 1: the emitter quad is not drawn
  color : vec4<f32>,        // rgb color, a unused
};
struct Lights {
  lightSpace : mat4x4<f32>,
  direction : vec4<f32>,     // xyz direction the light travels, w shadow bias
  radiance : vec4<f32>,      // rgb color * intensity, w intensity
  areaCount : u32,
  emitterRadianceScale : f32, // see areaLightEmissive
  shadowsEnabled : u32,      // 0: the shadow map is not sampled
  skyEnabled : u32,          // skyParams.x: 0 off, 1 analytic, 2 map
  areas : array<AreaLight, 16>,
};
@group(1) @binding(0) var<uniform> lights : Lights;
`;

// Quantized vertex format of scripts/build-scene.mjs.
// WebGPU: the web scene is pre-transformed and quantized to keep the download small: positions
// are unorm16 within the scene bounds, normals octahedral snorm16, and there are no tangents. The
// repository reads float attributes and applies MeshConstants::modelMatrix. Reference only; see
// the repository for the implementation.
const vertexInput = /* wgsl */ `
struct SceneBlock {
  boundsMin : vec4<f32>,
  boundsExtent : vec4<f32>,
};
@group(1) @binding(1) var<uniform> sceneBlock : SceneBlock;

struct VSIn {
  @location(0) pos : vec4<f32>,       // unorm16x4
  @location(1) octNormal : vec2<f32>, // snorm16x2
  @location(2) uv : vec2<f32>,
  @location(3) color : vec4<f32>,     // unorm8x4, linear COLOR_0
};

fn octDecode(e : vec2<f32>) -> vec3<f32> {
  var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}

fn worldPosition(p : vec4<f32>) -> vec3<f32> {
  return sceneBlock.boundsMin.xyz + p.xyz * sceneBlock.boundsExtent.xyz;
}
`;

// ---------------------------------------------------------------------------------------------
// gbuffer.slang: G-buffer pass of the reference renderer.
export const gbufferWgsl = /* wgsl */ `
${viewBlock}
${lightBlock}
${vertexInput}

// WebGPU: there are no push constants, so the material is a uniform block, and only the base
// color, normal, metallic-roughness and emissive textures are bound, as WebP images instead of
// the BC7 textures of the repository. Specular and coat parameters are not stored; the lighting
// pass uses the makeOpenPBRFromMR defaults. Reference only; see the repository for the
// implementation.
struct Material {
  baseColorFactor : vec4<f32>,
  emissive : vec4<f32>,
  flags : vec4<f32>,   // alphaCutoff, hasNormal, hasMetallicRoughness, doubleSided
  factors : vec4<f32>, // metallicFactor, roughnessFactor, -, -
};
@group(2) @binding(0) var<uniform> material : Material;
@group(2) @binding(1) var baseColorTex : texture_2d<f32>;
@group(2) @binding(2) var normalTex : texture_2d<f32>;
@group(2) @binding(3) var mrTex : texture_2d<f32>;
@group(2) @binding(4) var materialSampler : sampler;
@group(2) @binding(5) var emissiveTex : texture_2d<f32>;

struct VSOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) world : vec3<f32>,
  @location(1) normal : vec3<f32>,
  @location(2) uv : vec2<f32>,
  @location(3) color : vec4<f32>,
};

@vertex
fn vsMain(in : VSIn) -> VSOut {
  var o : VSOut;
  let w = worldPosition(in.pos);
  o.clip = view.viewProj * vec4<f32>(w, 1.0);
  o.world = w;
  o.normal = octDecode(in.octNormal);
  o.uv = in.uv;
  o.color = in.color;
  return o;
}

struct GBufferOut {
  @location(0) albedo : vec4<f32>,
  @location(1) normal : vec4<f32>,
  @location(2) emissive : vec4<f32>,
  @location(3) mrao : vec4<f32>,
};

// brdf.slang srgbToLinear. glTF base-color and emissive images are sRGB-encoded and sampled from
// UNORM textures, so they are decoded in the shader.
fn srgbToLinear(c : vec3<f32>) -> vec3<f32> {
  return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

@fragment
fn fsMain(in : VSOut, @builtin(front_facing) front : bool) -> GBufferOut {
  let baseSample = textureSample(baseColorTex, materialSampler, in.uv);
  let normalSample = textureSample(normalTex, materialSampler, in.uv);
  let mrSample = textureSample(mrTex, materialSampler, in.uv);
  let emissiveSample = textureSample(emissiveTex, materialSampler, in.uv);
  let dp1 = dpdx(in.world);
  let dp2 = dpdy(in.world);
  let duv1 = dpdx(in.uv);
  let duv2 = dpdy(in.uv);

  // glTF COLOR_0 is linear and modulates all four base-color channels.
  let albedo = vec4<f32>(srgbToLinear(baseSample.rgb), baseSample.a) * material.baseColorFactor * in.color;
  if (material.flags.x > 0.0 && albedo.a < material.flags.x) { discard; }
  // gbuffer_pass.cpp culls back faces of single-sided materials (CullMode Back, None for double
  // sided). The port draws all materials with one pipeline and discards those back faces here,
  // which gives the same image. Double-sided back faces keep the front normal, as in the original.
  if (!front && material.flags.w < 0.5) { discard; }

  var n = normalize(in.normal);
  if (material.flags.y > 0.5) {
    // WebGPU: the web meshes carry no tangents, so the tangent frame is built per pixel from
    // screen-space derivatives (Schueler, ShaderX5) instead of the vertex tbn0..tbn2 of
    // gbuffer.slang. Reference only; see the repository for the implementation.
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let invmax = inverseSqrt(max(max(dot(t, t), dot(b, b)), 1e-20));
    let tn = normalSample.xyz * 2.0 - 1.0; // normal_mapping.slang decodeNormalMap, three channels
    n = normalize(tn.x * t * invmax + tn.y * b * invmax + tn.z * n);
  }

  var metallic = 1.0;
  var roughness = 1.0;
  if (material.flags.z > 0.5) {
    metallic = mrSample.b;
    roughness = mrSample.g;
  }
  metallic *= material.factors.x;
  roughness *= material.factors.y;

  var o : GBufferOut;
  o.albedo = vec4<f32>(albedo.rgb, 1.0);
  // WebGPU: the normal target is unsigned (rgb10a2unorm), so the normal is stored as 0.5 n + 0.5.
  o.normal = vec4<f32>(n * 0.5 + 0.5, 1.0);
  // Emissive is an sRGB texture modulated by the linear glTF factor (emissive.w: texture bound).
  var emissive = material.emissive.rgb;
  if (material.emissive.w > 0.5) { emissive *= srgbToLinear(emissiveSample.rgb); }
  o.emissive = vec4<f32>(emissive, 1.0);
  // ao is 1 and specIorPacked is 0.25 (IOR 1.5): the converted scenes have no occlusion,
  // specular, IOR or coat inputs, so the original's defaults apply. The alpha channels of albedo,
  // normal and emissive carry the specular color, white by default.
  o.mrao = vec4<f32>(metallic, roughness, 1.0, 0.25);
  return o;
}

// area_light_debug.slang: draws the rectangular area lights as emissive quads into the G-buffer,
// so that the emitters are visible in the reference image. Six vertices per light, generated from
// the vertex index. The zero normal marks the surface as emissive-only for the deferred lighting
// pass.
struct EmitterOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) emissive : vec3<f32>,
};

@vertex
fn vsEmitter(@builtin(vertex_index) vid : u32) -> EmitterOut {
  var o : EmitterOut;
  let i = vid / 6u;
  o.clip = vec4<f32>(2.0, 2.0, 0.0, 1.0);
  o.emissive = vec3<f32>(0.0);
  if (i >= lights.areaCount) { return o; }
  let light = lights.areas[i];
  if (light.vPadding.w > 0.5) { return o; }
  // lights.slang areaLightCorners: quad corners, drawn as the triangles 0-1-2 and 0-2-3.
  let c = light.posIntensity.xyz;
  let u = light.uTwoSided.xyz;
  let v = light.vPadding.xyz;
  var corners = array<vec3<f32>, 4>(c - u - v, c + u - v, c + u + v, c - u + v);
  var idx = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
  o.clip = view.viewProj * vec4<f32>(corners[idx[vid % 6u]], 1.0);
  // lights.slang areaLightEmissive. At scale 1 it equals the radiance the area-light shading
  // integrates over the quad; a smaller scale dims the visible quad only.
  o.emissive = light.color.rgb * light.posIntensity.w * lights.emitterRadianceScale;
  return o;
}

@fragment
fn fsEmitter(in : EmitterOut) -> GBufferOut {
  var o : GBufferOut;
  o.albedo = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  o.normal = vec4<f32>(0.5, 0.5, 0.5, 0.0); // the zero normal, encoded
  o.emissive = vec4<f32>(in.emissive, 1.0);
  o.mrao = vec4<f32>(0.0, 1.0, 0.0, 0.25);
  return o;
}

// shadow.slang: depth-only pass for the directional shadow map. MeshConstants and the alpha test
// match gbuffer.slang.
struct ShadowOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) texCoord : vec2<f32>,
  @location(1) vertexAlpha : f32,
};

@vertex
fn vsShadow(in : VSIn) -> ShadowOut {
  var o : ShadowOut;
  o.texCoord = in.uv;
  o.vertexAlpha = in.color.a;
  o.clipPos = lights.lightSpace * vec4<f32>(worldPosition(in.pos), 1.0);
  return o;
}

// The ALPHA_MASKING variant, and the culling of shadow_pass.cpp ("same culling as the G-buffer
// pass"), done by discarding as in fsMain above.
@fragment
fn fsShadow(in : ShadowOut, @builtin(front_facing) front : bool) {
  if (!front && material.flags.w < 0.5) { discard; }
  if (material.flags.x > 0.0) {
    let alpha = material.baseColorFactor.a * in.vertexAlpha * textureSample(baseColorTex, materialSampler, in.texCoord).a;
    if (alpha < material.flags.x) { discard; }
  }
}
`;

// ---------------------------------------------------------------------------------------------
// post/hbao.slang: screen-space ambient occlusion for the reference renderer, after Bavoil,
// Sainz, Dimitrov, "Image-space horizon-based ambient occlusion", SIGGRAPH 2008 Talks. For each
// of several jittered screen directions the depth buffer is marched and the occlusion of each
// sample that rises above the current horizon is accumulated with a distance falloff.
export const hbaoWgsl = /* wgsl */ `
${viewBlock}
@group(1) @binding(0) var depthTex : texture_depth_2d;
@group(1) @binding(1) var normalTex : texture_2d<f32>;
@group(1) @binding(2) var linearClamp : sampler;

// HbaoSettings, fixed to the RenderSettings::Post defaults.
// WebGPU: there are no push constants, so the settings are constants. Reference only; see the
// repository for the implementation.
const RADIUS = 80.0;
const BIAS = 0.2;
const INTENSITY = 4.0;
const NEG_INV_RADIUS2 = -1.0 / (80.0 * 80.0);
const MAX_RADIUS_PIXELS = 256.0;
const STEPS = 4;
const DIRECTIONS = 4;

fn hash12(p : vec2<f32>) -> f32 {
  let p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
  let q = p3 + dot(p3, p3.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

// t_Depth.SampleLevel(s_Linear, uv, 0).
// WebGPU: depth formats cannot be read through a filtering sampler, so the bilinear filter of
// s_Linear (clamp to edge) is computed from four loads. Reference only; see the repository for
// the implementation.
fn loadDepth(uv : vec2<f32>) -> f32 {
  let size = vec2<i32>(textureDimensions(depthTex));
  let p = uv * vec2<f32>(size) - 0.5;
  let i = vec2<i32>(floor(p));
  let f = p - floor(p);
  let hi = size - 1;
  let d00 = textureLoad(depthTex, clamp(i, vec2<i32>(0), hi), 0);
  let d10 = textureLoad(depthTex, clamp(i + vec2<i32>(1, 0), vec2<i32>(0), hi), 0);
  let d01 = textureLoad(depthTex, clamp(i + vec2<i32>(0, 1), vec2<i32>(0), hi), 0);
  let d11 = textureLoad(depthTex, clamp(i + vec2<i32>(1, 1), vec2<i32>(0), hi), 0);
  return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
}

// falloff(distanceSquare) is inlined as d * d * NEG_INV_RADIUS2 + 1.
fn computeAO(center : vec3<f32>, n : vec3<f32>, samplePos : vec3<f32>, top : ptr<function, f32>) -> f32 {
  let h = samplePos - center;
  let d = length(h);
  if (d <= 1e-5) { return 0.0; }
  let sinBlock = dot(n, h) / d;
  let diff = max(sinBlock - *top - BIAS, 0.0);
  *top = max(sinBlock, *top);
  let attenuation = 1.0 / (1.0 + d * d);
  return clamp(diff, 0.0, 1.0) * clamp(d * d * NEG_INV_RADIUS2 + 1.0, 0.0, 1.0) * attenuation;
}

@fragment
fn fsMain(in : FullscreenOut) -> @location(0) vec4<f32> {
  let depth = loadDepth(in.uv);
  if (depth >= 1.0) { return vec4<f32>(1.0); }
  let size = vec2<f32>(textureDimensions(depthTex));
  let texel = 1.0 / size;
  let center = viewPositionFromDepth(depth, in.uv);
  let worldNormal = textureSampleLevel(normalTex, linearClamp, in.uv, 0.0).xyz * 2.0 - 1.0;
  let n = normalize((view.view * vec4<f32>(worldNormal, 0.0)).xyz);
  let radiusPixels = min(abs(RADIUS / max(abs(center.z), 1e-4)), MAX_RADIUS_PIXELS);
  let stepSize = radiusPixels / f32(STEPS + 1);
  let randomAngle = hash12(in.uv * size);
  let randomOffset = hash12(in.uv.yx * size.yx + 19.19);
  var occlusion = 0.0;
  for (var d = 0; d < DIRECTIONS; d++) {
    let angle = (6.28318530718 * (f32(d) + randomAngle)) / f32(DIRECTIONS);
    let dir = vec2<f32>(cos(angle), sin(angle));
    var rayPixels = fract(randomOffset) * stepSize;
    var top = 0.0;
    for (var s = 0; s < STEPS; s++) {
      let suv = in.uv + dir * rayPixels * texel;
      let sp = viewPositionFromDepth(loadDepth(suv), suv);
      rayPixels += stepSize;
      occlusion += computeAO(center, n, sp, &top);
    }
  }
  let ao = clamp(1.0 - occlusion * INTENSITY / f32(DIRECTIONS * STEPS), 0.0, 1.0);
  return vec4<f32>(ao, ao, ao, 1.0);
}
`;

// ---------------------------------------------------------------------------------------------
// deferred_lighting.slang: deferred lighting of the reference renderer. A fullscreen pass shades
// the G-buffer with the OpenPBR surface model (openpbr module): one shadowed directional light,
// rectangular area lights and an ambient term. The area lights are evaluated with linearly
// transformed cosines (ltc module). Sky pixels (depth 1) show the environment.
// WebGPU: WGSL has no preprocessor, so ENABLE_HBAO and ENABLE_LTC are always on and
// ENABLE_ENV_MAP is the runtime switch skyEnabled == 2. Reference only; see the repository for
// the implementation.
export const lightingWgsl = /* wgsl */ `
${viewBlock}
${lightBlock}
${paperSkyWgsl}
@group(2) @binding(0) var gAlbedo : texture_2d<f32>;
@group(2) @binding(1) var gNormal : texture_2d<f32>;
@group(2) @binding(2) var gEmissive : texture_2d<f32>;
@group(2) @binding(3) var gMrao : texture_2d<f32>;
@group(2) @binding(4) var gDepth : texture_depth_2d;
@group(2) @binding(5) var shadowMap : texture_depth_2d;
@group(2) @binding(6) var shadowSampler : sampler_comparison;
@group(2) @binding(7) var hbaoTex : texture_2d<f32>;
@group(2) @binding(8) var linearSampler : sampler;
@group(2) @binding(9) var ltcMatrix : texture_2d<f32>;
@group(2) @binding(10) var ltcMagnitude : texture_2d<f32>;
@group(2) @binding(11) var envMap : texture_2d<f32>;
@group(2) @binding(12) var envSampler : sampler;

// ---- brdf.slang: microfacet BRDF terms used by the openpbr module ----
// Fresnel: C. Schlick, "An Inexpensive BRDF Model for Physically-Based Rendering", 1994.
// Distribution: generalized Trowbridge-Reitz (GTR) of B. Burley, "Physically Based Shading at
// Disney", SIGGRAPH 2012 course; gamma = 2 is GGX.
// Geometry: Smith with the Schlick-GGX term and k = (roughness + 1)^2 / 8, as in B. Karis, "Real
// Shading in Unreal Engine 4", SIGGRAPH 2013 course.
fn fresnelSchlick(cosTheta : f32, f0 : vec3<f32>) -> vec3<f32> {
  return f0 + (1.0 - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}
fn distributionGTR(n : vec3<f32>, h : vec3<f32>, roughness : f32, gamma : f32) -> f32 {
  let alpha = roughness * roughness;
  let nDotH = max(dot(n, h), 0.0);
  let alpha2 = alpha * alpha;
  var denom = nDotH * nDotH * (alpha2 - 1.0) + 1.0;
  denom = PI * pow(denom, gamma);
  return alpha2 / denom + 1e-12;
}
fn geometrySchlickGGX(nDotV : f32, roughness : f32) -> f32 {
  let r = roughness + 1.0;
  let k = (r * r) / 8.0;
  return nDotV / (nDotV * (1.0 - k) + k + 1e-12);
}
fn geometrySmith(n : vec3<f32>, v : vec3<f32>, l : vec3<f32>, roughness : f32) -> f32 {
  return geometrySchlickGGX(max(dot(n, l), 0.0), roughness) * geometrySchlickGGX(max(dot(n, v), 0.0), roughness);
}

// ---- openpbr.slang: real-time subset of the OpenPBR Surface shading model (Andersson et al.,
// "OpenPBR Surface", Academy Software Foundation, 2024) ----
// Surface holds the fields of OpenPBRSurface that makeOpenPBRFromMR sets from the glTF
// metallic-roughness parameters; the others keep its defaults (specular weight 1, specular IOR
// 1.5, specular color 1, base_diffuse_roughness 0, no coat, sheen or subsurface), and those terms
// are omitted.
struct Surface {
  baseColor : vec3<f32>,
  metalness : f32,
  roughness : f32,
};
// Fresnel reflectance at normal incidence of a dielectric in air. An IOR of 1.5 gives 0.04.
fn f0FromIor(ior : f32) -> f32 {
  let r = (ior - 1.0) / (ior + 1.0);
  return r * r;
}
// evalOpenPBRBRDF: BRDF value f(n, v, l), without radiance and without the cosine term. The GGX
// distribution (GTR with gamma = 2) and the Smith term come from the brdf module.
fn evalBRDF(s : Surface, n : vec3<f32>, v : vec3<f32>, l : vec3<f32>) -> vec3<f32> {
  let h = normalize(v + l);
  let noV = max(dot(n, v), 1e-4);
  let noL = max(dot(n, l), 1e-4);
  let hoV = max(dot(h, v), 0.0);
  let D = distributionGTR(n, h, s.roughness, 2.0);
  let G = geometrySmith(n, v, l, s.roughness);
  let denom = 4.0 * noV * noL + 1e-6;
  // Dielectric base: GGX specular with F0 from the IOR, over diffuse scaled by 1 - F.
  let f0d = vec3<f32>(f0FromIor(1.5));
  let Fd = fresnelSchlick(hoV, f0d);
  let specD = (D * G * Fd) / denom;
  let diff = (1.0 - Fd) * s.baseColor / PI; // diffuseFactor is 1 (Lambert) at roughness 0
  let dielectric = diff + specD;
  // Metal base: conductor GGX with base_color as F0, no diffuse.
  let Fm = fresnelSchlick(hoV, s.baseColor);
  let metal = (D * G * Fm) / denom;
  return mix(dielectric, metal, s.metalness);
}

// ---- lights.slang ----
// Shadow visibility (1 = lit) of a light-clip-space position, with 3x3 percentage-closer
// filtering. Clip space is Y-up with depth in [0, 1]. Positions outside the light frustum are
// lit.
// WebGPU: LITE_SHADOW, the lighter rendering for phones, takes a single sample, which the
// comparison sampler filters over 2x2 texels, instead of the 3x3 kernel. Reference only; see the
// repository for the implementation.
override LITE_SHADOW : bool = false;
fn sampleShadowVisibility(lightClip : vec4<f32>) -> f32 {
  if (lightClip.w <= 0.0) { return 1.0; }
  let ndc = lightClip.xyz / lightClip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) { return 1.0; }
  let texel = 1.0 / vec2<f32>(textureDimensions(shadowMap));
  let refDepth = ndc.z - max(lights.direction.w, 0.0);
  if (LITE_SHADOW) { return textureSampleCompareLevel(shadowMap, shadowSampler, uv, refDepth); }
  var visibility = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let tap = uv + vec2<f32>(f32(x), f32(y)) * texel;
      // Samples outside the map are lit. This is tested explicitly, since a border color for
      // comparison samplers is not available on every backend.
      if (any(tap < vec2<f32>(0.0)) || any(tap > vec2<f32>(1.0))) { visibility += 1.0; }
      else { visibility += textureSampleCompareLevel(shadowMap, shadowSampler, tap, refDepth); }
    }
  }
  return visibility / 9.0;
}

// ---- ltc.slang: linearly transformed cosines for rectangular area lights ----
// Heitz, Dupuy, Hill, Neubelt, "Real-Time Polygonal-Light Shading with Linearly Transformed
// Cosines", ACM Transactions on Graphics 35(4), SIGGRAPH 2016. A GGX lobe is approximated by a
// linear transform of a clamped cosine, so its integral over a polygon has a closed form. The
// transform and the BRDF magnitude are tabulated over (roughness, view angle) in two 64x64
// lookup tables. Edge integration, horizon clipping and table lookup follow the authors'
// reference implementation.
// WebGPU: WGSL matrices are column-major, so each mat3x3 holds the transpose of the Slang matrix
// M: mul(M, v) becomes v * M_w and mul(A, B) becomes B_w * A_w. Reference only; see the
// repository for the implementation.
const LUT_SIZE = 64.0;
const LUT_SCALE = (LUT_SIZE - 1.0) / LUT_SIZE;
const LUT_BIAS = 0.5 / LUT_SIZE;

fn safeNormalize(v : vec3<f32>) -> vec3<f32> {
  let l2 = dot(v, v);
  return select(vec3<f32>(0.0), v * inverseSqrt(max(l2, 1e-30)), l2 > 1e-12);
}
// Edge integral of the clamped cosine between two unit vectors (integrateEdgeVector, z
// component). A rational fit replaces acos(x) / sin(x) and includes the factor 1 / (2 pi).
fn integrateEdge(v1 : vec3<f32>, v2 : vec3<f32>) -> f32 {
  let x = clamp(dot(v1, v2), -0.999999, 0.999999);
  let y = abs(x);
  let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
  let b = 3.4175940 + (4.1616724 + y) * y;
  let value = a / b;
  let thetaSinTheta = select(0.5 * inverseSqrt(max(1.0 - x * x, 1e-7)) - value, value, x > 0.0);
  return cross(v1, v2).z * thetaSinTheta;
}

// Clips the quad to the upper hemisphere z > 0. config has one bit per vertex above the
// horizon; the return value is the resulting vertex count, 0 when the quad is entirely below.
fn clipQuadToHorizon(L : ptr<function, array<vec3<f32>, 5>>) -> i32 {
  var config = 0;
  if ((*L)[0].z > 0.0) { config += 1; }
  if ((*L)[1].z > 0.0) { config += 2; }
  if ((*L)[2].z > 0.0) { config += 4; }
  if ((*L)[3].z > 0.0) { config += 8; }
  var count = 0;
  let L0 = (*L)[0];
  let L1 = (*L)[1];
  let L2 = (*L)[2];
  let L3 = (*L)[3];
  switch config {
    case 1: { count = 3; (*L)[1] = -L1.z * L0 + L0.z * L1; (*L)[2] = -L3.z * L0 + L0.z * L3; }
    case 2: { count = 3; (*L)[0] = -L0.z * L1 + L1.z * L0; (*L)[2] = -L2.z * L1 + L1.z * L2; }
    case 3: { count = 4; (*L)[2] = -L2.z * L1 + L1.z * L2; (*L)[3] = -L3.z * L0 + L0.z * L3; }
    case 4: { count = 3; (*L)[0] = -L3.z * L2 + L2.z * L3; (*L)[1] = -L1.z * L2 + L2.z * L1; }
    case 6: { count = 4; (*L)[0] = -L0.z * L1 + L1.z * L0; (*L)[3] = -L3.z * L2 + L2.z * L3; }
    case 7: { count = 5; (*L)[4] = -L3.z * L0 + L0.z * L3; (*L)[3] = -L3.z * L2 + L2.z * L3; }
    case 8: { count = 3; (*L)[0] = -L0.z * L3 + L3.z * L0; (*L)[1] = -L2.z * L3 + L3.z * L2; (*L)[2] = L3; }
    case 9: { count = 4; (*L)[1] = -L1.z * L0 + L0.z * L1; (*L)[2] = -L2.z * L3 + L3.z * L2; }
    case 11: { count = 5; (*L)[4] = L3; (*L)[3] = -L2.z * L3 + L3.z * L2; (*L)[2] = -L2.z * L1 + L1.z * L2; }
    case 12: { count = 4; (*L)[1] = -L1.z * L2 + L2.z * L1; (*L)[0] = -L0.z * L3 + L3.z * L0; }
    case 13: { count = 5; (*L)[4] = L3; (*L)[3] = L2; (*L)[2] = -L1.z * L2 + L2.z * L1; (*L)[1] = -L1.z * L0 + L0.z * L1; }
    case 14: { count = 5; (*L)[4] = -L0.z * L3 + L3.z * L0; (*L)[0] = -L0.z * L1 + L1.z * L0; }
    case 15: { count = 4; }
    default: { }
  }
  if (count == 3) { (*L)[3] = (*L)[0]; }
  if (count == 4) { (*L)[4] = (*L)[0]; }
  return count;
}

// The shading frame of evaluateLtc: rows t1, t2, n (transposed storage), with t1 the view
// direction projected onto the surface.
fn ltcBasis(n : vec3<f32>, v : vec3<f32>) -> mat3x3<f32> {
  var t1 = v - n * dot(v, n);
  if (dot(t1, t1) <= 1e-12) {
    let axis = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    t1 = cross(axis, n);
  }
  t1 = safeNormalize(t1);
  let t2 = cross(n, t1);
  return mat3x3<f32>(t1, t2, n);
}

// Integrates the transformed cosine over the quad, given as its corners relative to the shading
// point already transformed by mul(inverseMatrix, worldToBasis) (evaluateLtc of ltc.slang after
// the transform). The identity inverse matrix gives the diffuse (clamped cosine) integral.
// WebGPU: the transform is applied by the caller, once per pixel instead of once per light and
// lobe, and a quad with no corner above the horizon is skipped there; both give the same result.
// Reference only; see the repository for the implementation.
fn evaluateLtc(corners : array<vec3<f32>, 4>, twoSided : bool) -> f32 {
  var L : array<vec3<f32>, 5>;
  for (var i = 0; i < 4; i++) { L[i] = corners[i]; }
  L[4] = vec3<f32>(0.0);
  let count = clipQuadToHorizon(&L);
  if (count == 0) { return 0.0; }
  for (var i = 0; i < 5; i++) { L[i] = safeNormalize(L[i]); }
  var sum = integrateEdge(L[0], L[1]) + integrateEdge(L[1], L[2]) + integrateEdge(L[2], L[3]);
  if (count >= 4) { sum += integrateEdge(L[3], L[4]); }
  if (count == 5) { sum += integrateEdge(L[4], L[0]); }
  sum = select(max(0.0, sum), abs(sum), twoSided);
  // sum is the form factor divided by 2 pi and is at most 0.5 for a valid polygon. The clamp
  // only bounds the result for numerically degenerate polygons at the horizon.
  return min(sum, PI);
}

// openpbr.slang evalOpenPBRAreaLtc, with ltc.slang evaluateLtcRect inlined. Area lights by
// linearly transformed cosines. ltcMatrix holds the inverse transform of the GGX lobe,
// ltcMagnitude the BRDF magnitude and Fresnel terms. Unshadowed.
fn evalAreaLtc(s : Surface, n : vec3<f32>, v : vec3<f32>, p : vec3<f32>) -> vec3<f32> {
  let f0 = mix(vec3<f32>(f0FromIor(1.5)), s.baseColor, s.metalness);
  // inverseMatrixFromLut: inverse LTC transform for (roughness, n.v); t2.xy scale the specular
  // result by f0 and by 1 - f0.
  var uv = vec2<f32>(s.roughness, sqrt(max(1.0 - clamp(dot(n, v), 0.0, 1.0), 0.0)));
  uv = uv * LUT_SCALE + LUT_BIAS;
  let t1 = textureSampleLevel(ltcMatrix, linearSampler, uv, 0.0);
  let t2 = textureSampleLevel(ltcMagnitude, linearSampler, uv, 0.0);
  // Rows of the matrix as used with mul(M, v): (t1.x, 0, t1.z), (0, 1, 0), (t1.y, 0, t1.w),
  // stored transposed.
  let minv = mat3x3<f32>(vec3<f32>(t1.x, 0.0, t1.z), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(t1.y, 0.0, t1.w));
  let basis = ltcBasis(n, v);
  let specToLtc = basis * minv; // mul(inverseMatrix, worldToBasis); the diffuse lobe uses basis
  var color = vec3<f32>(0.0);
  for (var i = 0u; i < lights.areaCount; i++) {
    let a = lights.areas[i];
    let c = a.posIntensity.xyz;
    let U = a.uTwoSided.xyz;
    let W = a.vPadding.xyz;
    let pts = array<vec3<f32>, 4>(c - U - W, c + U - W, c + U + W, c - U + W);
    let twoSided = a.uTwoSided.w > 0.5;
    // Each lobe sees the quad in its own space; one with no corner above the horizon there is
    // clipped away entirely (clipQuadToHorizon returns 0), so its evaluation is skipped.
    var cs : array<vec3<f32>, 4>;
    var cd : array<vec3<f32>, 4>;
    var specAbove = false;
    var diffAbove = false;
    for (var k = 0; k < 4; k++) {
      let r = pts[k] - p;
      cs[k] = r * specToLtc;
      cd[k] = r * basis;
      specAbove = specAbove || cs[k].z > 0.0;
      diffAbove = diffAbove || cd[k].z > 0.0;
    }
    var spec = vec3<f32>(0.0);
    var diff = vec3<f32>(0.0);
    if (specAbove) { spec = evaluateLtc(cs, twoSided) * (f0 * t2.x + (1.0 - f0) * t2.y); }
    if (diffAbove) { diff = evaluateLtc(cd, twoSided) * s.baseColor; }
    color += a.posIntensity.w * a.color.rgb * (spec + diff);
  }
  // Ambient occlusion is not applied to this direct term.
  return color;
}

// ---- deferred_lighting.slang ----
fn sampleBlurredHbao(uv : vec2<f32>) -> f32 {
  let texel = 1.0 / vec2<f32>(textureDimensions(hbaoTex));
  var r = 0.0;
  var w = array<f32, 3>(1.0, 2.0, 1.0);
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      r += textureSampleLevel(hbaoTex, linearSampler, uv + vec2<f32>(f32(x), f32(y)) * texel, 0.0).r * w[x + 1] * w[y + 1];
    }
  }
  return r / 16.0;
}

@fragment
fn fsMain(in : FullscreenOut) -> @location(0) vec4<f32> {
  let pix = vec2<i32>(in.clip.xy);
  // Depth 1 classifies the pixel as sky. It is loaded at the integer pixel coordinate so that the
  // classification is exact per pixel.
  let depth = textureLoad(gDepth, pix, 0);
  if (depth >= 1.0) {
    // The repository discards here, leaving the opaque black clear color.
    if (lights.skyEnabled == 0u) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    // environment.slang environmentRayDirection: the unprojected far-plane point.
    let far = view.invViewProj * vec4<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, 1.0, 1.0);
    let rayDir = far.xyz / far.w - view.cameraPos.xyz;
    if (lights.skyEnabled == 2u) { return vec4<f32>(evalPaperSkyMap(envMap, envSampler, rayDir), 1.0); }
    // directionalLight.color: radiance holds color * intensity, with the intensity in w.
    return vec4<f32>(evalPaperSky(rayDir, -lights.direction.xyz, lights.radiance.rgb / max(lights.radiance.w, 1e-6)), 1.0);
  }

  let albedo = textureLoad(gAlbedo, pix, 0).rgb;
  let encodedNormal = textureLoad(gNormal, pix, 0).xyz * 2.0 - 1.0;
  let emissive = textureLoad(gEmissive, pix, 0).rgb;
  let mrao = textureLoad(gMrao, pix, 0);
  // A zero normal marks emissive-only surfaces (area light quads). Stored in 10 bits, it decodes
  // to about 0.001; a surface normal has length 1.
  if (length(encodedNormal) < 0.5) { return vec4<f32>(emissive, 1.0); }
  let normal = normalize(encodedNormal);

  let worldH = view.invViewProj * vec4<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, depth, 1.0);
  let fragPos = worldH.xyz / worldH.w;
  let ao = mrao.b * sampleBlurredHbao(in.uv);
  // OpenPBR base and specular lobes from the metallic-roughness parameters (makeOpenPBRFromMR).
  // GGX is singular at roughness 0.
  let s = Surface(albedo, mrao.r, clamp(mrao.g, 0.03, 1.0));
  let v = normalize(view.cameraPos.xyz - fragPos);

  var visibility = 1.0;
  if (lights.shadowsEnabled != 0u) { visibility = sampleShadowVisibility(lights.lightSpace * vec4<f32>(fragPos, 1.0)); }

  // openpbr.slang evalOpenPBR: emissive, a constant ambient term scaled by AO, and the
  // directional light scaled by visibility (1 = lit). Then evalOpenPBRAreaLtc.
  var color = emissive + vec3<f32>(0.15) * s.baseColor * ao;
  let l = normalize(-lights.direction.xyz);
  let noL = max(dot(normal, l), 0.0);
  color += visibility * evalBRDF(s, normal, v, l) * lights.radiance.rgb * noL;
  color += evalAreaLtc(s, normal, v, fragPos);
  return vec4<f32>(color, 1.0);
}
`;

// ---------------------------------------------------------------------------------------------
// post/post_process.slang: post-processing of the reference renderer. FXAA: T. Lottes, "FXAA",
// NVIDIA white paper, 2009.
// WebGPU: only FXAA is ported; screen-space reflections and tone mapping are off by default
// (RenderSettings::Post) and are not used for the web scene. Reference only; see the repository
// for the implementation.
export const fxaaWgsl = /* wgsl */ `
@group(0) @binding(0) var colorTex : texture_2d<f32>;
@group(0) @binding(1) var linearSampler : sampler;

struct FullscreenOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) uv : vec2<f32>,
};
@vertex
fn vsFullscreen(@builtin(vertex_index) vid : u32) -> FullscreenOut {
  let corner = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
  var o : FullscreenOut;
  o.clip = vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2<f32>(corner.x, 1.0 - corner.y);
  return o;
}

fn luminance(c : vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.299, 0.587, 0.114)); }
fn tap(uv : vec2<f32>) -> vec3<f32> { return textureSampleLevel(colorTex, linearSampler, uv, 0.0).rgb; }

// fxaa: edge-directed blur along the local luma gradient, from four diagonal neighbors.
@fragment
fn fsMain(in : FullscreenOut) -> @location(0) vec4<f32> {
  let uv = in.uv;
  let rcpFrame = 1.0 / vec2<f32>(textureDimensions(colorTex));
  let shifted = uv - rcpFrame * 0.75;
  let rgbNW = tap(shifted);
  let rgbNE = tap(shifted + vec2<f32>(rcpFrame.x, 0.0));
  let rgbSW = tap(shifted + vec2<f32>(0.0, rcpFrame.y));
  let rgbSE = tap(shifted + rcpFrame);
  let rgbM = tap(uv);
  let lumaNW = luminance(rgbNW);
  let lumaNE = luminance(rgbNE);
  let lumaSW = luminance(rgbSW);
  let lumaSE = luminance(rgbSE);
  let lumaM = luminance(rgbM);
  let lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
  let lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
  var dir = vec2<f32>(-((lumaNW + lumaNE) - (lumaSW + lumaSE)), (lumaNW + lumaSW) - (lumaNE + lumaSE));
  let reduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * (0.25 / 16.0), 1.0 / 64.0);
  let rcpMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
  dir = clamp(dir * rcpMin, vec2<f32>(-16.0), vec2<f32>(16.0)) * rcpFrame;
  let rgbA = 0.5 * (tap(uv + dir * (1.0 / 3.0 - 0.5)) + tap(uv + dir * (2.0 / 3.0 - 0.5)));
  let rgbB = rgbA * 0.5 + 0.25 * (tap(uv + dir * -0.5) + tap(uv + dir * 0.5));
  let lumaB = luminance(rgbB);
  let rgb = select(rgbB, rgbA, lumaB < lumaMin || lumaB > lumaMax);
  return vec4<f32>(rgb, 1.0);
}
`;

// ---------------------------------------------------------------------------------------------
// Mip generation: box-filtered downsample of the previous level.
// WebGPU: there is no built-in mip generation, so the levels of the scene textures are rendered
// here; the repository has no counterpart. Reference only; see the repository for the
// implementation.
export const mipWgsl = /* wgsl */ `
struct MipOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) uv : vec2<f32>,
};
@group(0) @binding(0) var mipSrc : texture_2d<f32>;
@group(0) @binding(1) var mipSampler : sampler;

@vertex
fn vsMip(@builtin(vertex_index) vid : u32) -> MipOut {
  let corner = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
  var o : MipOut;
  o.clip = vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2<f32>(corner.x, 1.0 - corner.y);
  return o;
}

@fragment
fn fsMip(in : MipOut) -> @location(0) vec4<f32> {
  return textureSampleLevel(mipSrc, mipSampler, in.uv, 0.0);
}
`;
