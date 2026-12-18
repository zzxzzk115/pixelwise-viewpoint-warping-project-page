// WGSL port of inpaint/pull.slang, inpaint/push.slang and slang_modules/depth_compare.slang of
// https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public, which
// holds the reference implementation. Differences forced by WebGPU are marked "WebGPU:".

// Shared by both shaders: the keywords, mode macros and push constants of pull.slang and push.slang,
// and depthViewSeparated of depth_compare.slang.
const common = /* wgsl */ `
// WebGPU: WGSL has no preprocessor, so the Slang permutation keywords and #define mode macros are
// pipeline-overridable constants; the defaults select MODE_COMPUTE_FILL_DEPTH_AWARE instead of 0.
// Reference only; see the repository for the implementation.
override USE_DEPTH_AWARE : bool = true;
override USE_COMPUTE_WARPING : bool = true;
override ENABLE_DEPTH_SCANLINE_FILL : bool = true;
// Mode macros of pull.slang and push.slang. MODE_COMPUTE_FILL_NON_DEPTH_AWARE is written as
// MODE_COMPUTE_FILL inside non-depth-aware branches; MODE_GRAPHICS_NON_DEPTH_AWARE is unused.
override MODE_COMPUTE_FILL : bool = USE_COMPUTE_WARPING && ENABLE_DEPTH_SCANLINE_FILL;
override MODE_COMPUTE_FILL_DEPTH_AWARE : bool = MODE_COMPUTE_FILL && USE_DEPTH_AWARE;
override MODE_COMPUTE_DEPTH_AWARE_NOFILL : bool = USE_DEPTH_AWARE && USE_COMPUTE_WARPING && !ENABLE_DEPTH_SCANLINE_FILL;
override MODE_COMPUTE_NON_DEPTH_AWARE_NOFILL : bool = !USE_DEPTH_AWARE && USE_COMPUTE_WARPING && !ENABLE_DEPTH_SCANLINE_FILL;
override MODE_GRAPHICS_DEPTH_AWARE : bool = USE_DEPTH_AWARE && !USE_COMPUTE_WARPING;
override MODE_ANY_COMPUTE_DEPTH_AWARE : bool = USE_DEPTH_AWARE && USE_COMPUTE_WARPING;
// Margin that keeps encoded alpha away from the class boundaries 0.5 and 1.
const kAlphaClassEps = 1.0 / 255.0;

// WebGPU: core WebGPU has no push constants, so PushConstants is a uniform buffer; pad fills the
// struct to 16 bytes. Reference only; see the repository for the implementation.
struct Params {
  lod : i32,            // index l of the finer level; the shaders only test l == 0
  depthThreshold : f32, // t_l = min(0.01 * 2^l, 0.1) with the Table 1 values (suppl. Eq. 3)
  skyMode : u32,        // 0: single pass, 1: sky pass, 2: finite-depth pass after a sky pass
  pad : u32,
};
@group(0) @binding(0) var<uniform> pc : Params;

// depth_compare.slang. Relative depth comparison shared by the warp and the pull-push inpainting
// (supplementary Eq. 1). Two normalized depths d_i, d_j are compatible when
//   |d_i - d_j| <= t (1 - max(d_i, d_j)) + eps,  eps = 1e-6.
// Depth is normalized to [0, 1], 0 at the near plane and 1 at the far plane. For a far plane much
// farther than the surfaces compared, 1 - d is approximately proportional to 1 / view depth, so
// the tolerance t acts as a fraction of view distance (0.01 is about 1 %). An absolute tolerance
// on d would lose resolution towards the far plane. eps keeps the test defined at d = 1.
const kDepthViewFloor = 1e-6;
// True when farZ lies behind nearZ by more than the tolerance. farZ is the larger depth.
fn depthViewSeparated(nearZ : f32, farZ : f32, relTolerance : f32) -> bool {
  return (farZ - nearZ) > relTolerance * (1.0 - farZ) + kDepthViewFloor;
}

// SampleLevel(s_Point, uv, 0) of the originals, with s_Point a nearest, clamp-to-edge sampler.
// WebGPU: a nearest sampler leaves open which texel it returns when the sample position falls
// exactly on a texel border, and the pull and push positions do so at levels of odd extent:
// a 3-texel level coarsened to 1 is sampled at 1.0 and 2.0 texels. Apple GPUs return the texel
// after the border and NVIDIA GPUs the one before, which picks other footprints and, through the
// depth-aware averaging, other colors (a bright color spread across the coarse levels on iPhone).
// The texel is therefore computed exactly from the integer ratio n / d of the sample position in
// texels, with a border resolved to the texel before it as the reference implementation on
// NVIDIA does: ceil(n / d) - 1, clamped to the edge.
fn pointTexel(n : i32, d : i32, size : i32) -> i32 {
  return clamp((n - 1) / d, 0, size - 1);
}
`;

// pull.slang. Coarsening step of the depth-aware pull-push inpainting: the PULL operation of
// Sec. V-D and supplementary Alg. 4 (supplementary Sec. 1.4). The refinement step, PUSH, is
// pushWgsl (push.slang).
//
// Pull-push: Gortler, Grzeszczuk, Szeliski, Cohen, "The Lumigraph", SIGGRAPH 1996, Sec. 3.5.
// Depth-aware formulation: Dos Anjos et al., "Metameric inpainting for image warping", IEEE
// TVCG 29(12), 2023. Each output pixel aggregates an N x N footprint of the finer level (N = 2).
// The depth-aware modes average only the valid samples near the farthest depth d_m of the
// footprint, which favors background color.
//
// Alpha carries depth and validity. Level zero is written by the warp (see warp_backward.slang
// and warp_grid.slang). The output of this shader uses
//   d_m / 2          at least one color contributed (valid)
//   d_m / 2 + 0.5    no color contributed (invalid); d_m is kept as a depth guide
//   -1               sky-guided: d_m = 1 and no color contributed
// The sky pass outputs 0.5 for known sky and -1 otherwise.
// MODE_COMPUTE_FILL_DEPTH_AWARE (compute warping with scanline depth filling) is the
// configuration described in the paper; its level-dependent decoding follows supplementary
// Sec. 1.4. The non-depth-aware modes store 0 for valid and 1 for hole.
//
// A compute pass with one invocation per output pixel replaces the fullscreen-triangle raster
// pass (vertexMain, fragmentMain); uv is the output pixel center as in fragmentMain.
// WebGPU: function-scope WGSL arrays cannot be sized by override constants, so the footprint is
// fixed at N = 2 and INDEX_COUNT_4 / INDEX_COUNT_8 are not ported. Reference only; see the
// repository for the implementation.
export const pullWgsl = /* wgsl */ `
${common}
@group(0) @binding(1) var t_Point : texture_2d<f32>;              // finer level l being coarsened
@group(0) @binding(2) var t_Out : texture_storage_2d<rgba16float, write>; // level l + 1

// Depth 1 maps to exactly 0.5, which is still in the valid range.
fn encodeValidAlpha(depth : f32) -> f32 { return clamp(depth * 0.5, 0.0, 0.5); }
fn encodeInvalidAlpha(depth : f32) -> f32 {
  if (MODE_ANY_COMPUTE_DEPTH_AWARE || MODE_COMPUTE_NON_DEPTH_AWARE_NOFILL) { return depth * 0.5 + 0.5; }
  return clamp(depth * 0.5 + 0.5, 0.5 + kAlphaClassEps, 1.0 - kAlphaClassEps);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let outSize = textureDimensions(t_Out);
  if (gid.x >= outSize.x || gid.y >= outSize.y) { return; }

  // Point samples at half-texel offsets of the input level around the output pixel center,
  // clamp-to-edge. Sample offset i in half texels: -1, +1 for N = 2 (getOffset). In input texels
  // the sample position is ((2 x + 1) I + s O) / (2 O) for output extent O, input extent I and
  // s = -1, +1 (pointTexel).
  let inI = vec2<i32>(textureDimensions(t_Point));
  let outI = vec2<i32>(outSize);
  let centre = (2 * vec2<i32>(gid.xy) + 1) * inI;
  var colors : array<vec4<f32>, 4>;
  for (var i = 0; i < 2; i++) {
    for (var j = 0; j < 2; j++) {
      let s = vec2<i32>(2 * i - 1, 2 * j - 1);
      let n = centre + s * outI;
      let t = vec2<i32>(pointTexel(n.x, 2 * outI.x, inI.x), pointTexel(n.y, 2 * outI.y, inI.y));
      colors[i * 2 + j] = textureLoad(t_Point, t, 0);
    }
  }

  // Sky and finite-depth holes are filled from separate pyramids (supplementary Sec. 1.4, sky
  // propagation). The sky pass averages known sky samples (alpha 0.5) and returns alpha 0.5,
  // or -1 when the footprint has none. The finite-depth pass turns known sky and sky-guided
  // holes into unknown holes (zero color, alpha 1) so that they contribute no color.
  if (pc.skyMode == 1u) {
    var sky = vec3<f32>(0.0);
    var count = 0;
    for (var i = 0; i < 4; i++) {
      if (colors[i].a == 0.5) { sky += colors[i].rgb; count++; }
    }
    textureStore(t_Out, gid.xy, select(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec4<f32>(sky / f32(max(count, 1)), 0.5), count > 0));
    return;
  }
  if (pc.skyMode == 2u) {
    for (var i = 0; i < 4; i++) {
      if (colors[i].a == 0.5 || colors[i].a < 0.0) { colors[i] = vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    }
  }

  // Validity per sample. MODE_COMPUTE_FILL_DEPTH_AWARE also classifies alpha > 0.999 as
  // valid; such samples decode to depth 0 below.
  var valid : array<bool, 4>;
  for (var i = 0; i < 4; i++) {
    let a = colors[i].a;
    if (USE_DEPTH_AWARE) {
      valid[i] = (a >= 0.0 && a <= 0.5) || (MODE_COMPUTE_FILL_DEPTH_AWARE && a > 0.999);
    } else if (MODE_COMPUTE_FILL) {
      valid[i] = a == 0.0;
    } else {
      valid[i] = a < 1.0;
    }
  }

  var maxDepth = 0.0;
  var maxDepthColor = vec4<f32>(0.0);
  var nonOneDepthCount = 0;
  var depths : array<f32, 4>;
  if (USE_DEPTH_AWARE) {
    // Depth per sample, including the depth guides of invalid samples. With scanline depth
    // filling the decoding d(a, l) of supplementary Sec. 1.4 applies: 0 for a > 0.999, 2a for
    // valid samples, a for level-zero holes and 2 (a - 0.5) for invalid samples at l > 0.
    for (var i = 0; i < 4; i++) {
      let a = colors[i].a;
      if (MODE_COMPUTE_FILL_DEPTH_AWARE) {
        depths[i] = select(select(select((a - 0.5) * 2.0, a, pc.lod == 0), a * 2.0, valid[i]), 0.0, a > 0.999);
      } else {
        depths[i] = select((a - 0.5) * 2.0, a * 2.0, valid[i]);
      }
      if (a < 0.0) { depths[i] = 1.0; } // sky-guided hole
      if (depths[i] < 1.0 || valid[i]) { nonOneDepthCount++; }
    }
    for (var i = 0; i < 4; i++) {
      // Alg. 4, step 2: d_m is the largest sample depth. A depth of 1 counts only for a valid
      // sample or a sky-guided hole, not for an invalid sample without a depth guide.
      if (depths[i] > maxDepth && (depths[i] < 1.0 || valid[i] || colors[i].a < 0.0)) {
        maxDepth = depths[i];
        maxDepthColor = colors[i];
      }
    }
  }

  var validCount = 0;
  var res = vec4<f32>(0.0);
  for (var i = 0; i < 4; i++) {
    // Alg. 4, step 3: a valid color contributes when d_m - d_i <= t_l (1 - d_m) + eps
    // (supplementary Eq. 3). Samples in front of the background depth are left out, so
    // foreground color does not spread into the hole.
    var contributes = valid[i];
    if (USE_DEPTH_AWARE) { contributes = valid[i] && !depthViewSeparated(depths[i], maxDepth, pc.depthThreshold); }
    if (contributes) { validCount++; res += colors[i]; }
  }
  if (validCount > 0) { res /= f32(validCount); }

  // Alg. 4, steps 4-8: encode d_m and the classification in alpha.
  if (MODE_COMPUTE_DEPTH_AWARE_NOFILL) {
    // Without scanline depth filling the output takes the color of the farthest sample unless
    // every sample contributed, and is valid only when every sample has a depth.
    let validA = encodeValidAlpha(maxDepth);
    let invalidA = encodeInvalidAlpha(maxDepth);
    if (validCount == 4) {
      res.a = validA; // all valid
    } else if (validCount == 0) {
      if (nonOneDepthCount == 4) { res.a = validA; res = vec4<f32>(maxDepthColor.rgb, res.a); } // no valid, all with depth
      else if (nonOneDepthCount > 0) { res.a = invalidA; res = vec4<f32>(maxDepthColor.rgb, res.a); } // no valid, some depth
      else { res.a = 1.0; } // hole
    } else {
      if (nonOneDepthCount == 4) { res = vec4<f32>(maxDepthColor.rgb, validA); }
      else { res = vec4<f32>(maxDepthColor.rgb, invalidA); }
    }
  } else if (MODE_COMPUTE_FILL_DEPTH_AWARE) {
    // Eq. (12): a = d_m / 2 when valid, d_m / 2 + 0.5 otherwise.
    res.a = maxDepth / 2.0 + select(0.0, 0.5, validCount == 0);
  } else if (USE_DEPTH_AWARE) {
    res.a = select(encodeValidAlpha(maxDepth), encodeInvalidAlpha(maxDepth), validCount == 0);
  } else {
    res.a = select(0.0, 1.0, validCount == 0);
  }
  // A footprint at depth 1 without any contributing color stays a sky-guided hole, so that
  // coarser levels keep that classification.
  if (USE_DEPTH_AWARE && maxDepth == 1.0 && validCount == 0) { res.a = -1.0; }
  // A footprint without a contributing color still carries a color: the mean of its samples that
  // hold one, at any depth, or else the mean of the colors its samples without one carry up from
  // finer levels. The push step replaces such a texel by the coarser level, so the carried color
  // is read only at the coarsest level, which nothing refines. That level must hold a color: every
  // hole whose footprints have none up to the top takes its color from it, and without one these
  // holes would stay black (reference commit 249bd07).
  if (USE_DEPTH_AWARE && validCount == 0) {
    var colorSum = vec3<f32>(0.0);
    var colorCount = 0;
    var carriedSum = vec3<f32>(0.0);
    var carriedCount = 0;
    for (var i = 0; i < 4; i++) {
      let a = colors[i].a;
      if (a >= 0.0 && a <= 0.5) { colorSum += colors[i].rgb; colorCount++; }
      else if (pc.lod > 0 && (a < 0.0 || (a > 0.5 && a < 0.999))) { carriedSum += colors[i].rgb; carriedCount++; }
    }
    let hasColor = colorCount > 0 || carriedCount > 0;
    let color = select(select(vec3<f32>(0.0), carriedSum / f32(max(carriedCount, 1)), carriedCount > 0), colorSum / f32(max(colorCount, 1)), colorCount > 0);
    if (!MODE_COMPUTE_DEPTH_AWARE_NOFILL) { res = vec4<f32>(color, res.a); }
    let noColor = res.a > 0.5 || res.a < 0.0;
    // WebGPU: the output size gives the coarsest level, 1 x 1, directly.
    if (hasColor && noColor && outSize.x == 1u && outSize.y == 1u) { res = vec4<f32>(color, encodeValidAlpha(maxDepth)); }
  }
  textureStore(t_Out, gid.xy, res);
}
`;

// push.slang. Refinement step of the depth-aware pull-push inpainting: the PUSH operation of
// Sec. V-D and supplementary Alg. 4 (supplementary Sec. 1.4). It fills a finer level from the next
// coarser one. The coarsening step, PULL, is pullWgsl (pull.slang).
//
// Pull-push: Gortler, Grzeszczuk, Szeliski, Cohen, "The Lumigraph", SIGGRAPH 1996, Sec. 3.5.
// Depth-aware formulation: Dos Anjos et al., "Metameric inpainting for image warping", IEEE
// TVCG 29(12), 2023.
//
// A pixel that requires filling takes its color and alpha from the coarser level; every other
// pixel is retained. Alpha carries depth and validity as described in pull.slang: [0, 0.5] is
// valid, (0.5, 1) invalid with a depth guide, 1 an unknown hole, -1 a sky-guided hole, which is
// filled only from known sky (alpha 0.5). Each pyramid level is a separate texture.
//
// One compute entry point refines every level, in place of the fragment entry point (any level)
// and the compute entry point (level zero) of the original.
// WebGPU: core read-write storage textures are limited to r32float, r32sint and r32uint, so level
// zero is not refined in place in an rgba16float texture (computeMain, u_Inplace); every level
// reads t_Cur and stores every pixel to a separate t_Out. Reference only; see the repository for
// the implementation.
export const pushWgsl = /* wgsl */ `
${common}
@group(0) @binding(1) var t_Cur : texture_2d<f32>;   // level being refined
@group(0) @binding(2) var t_Next : texture_2d<f32>;  // next coarser level
@group(0) @binding(3) var s_Linear : sampler;
@group(0) @binding(4) var t_Out : texture_storage_2d<rgba16float, write>; // refined level

// Alpha classes and depth decoding used when scanline depth filling is off (isHole, isInvalid,
// isValid).
fn isHoleA(a : f32) -> bool { return a >= 0.999; }
fn isInvalidA(a : f32) -> bool { return a > 0.5 && a < 0.999; }
fn isValidA(a : f32) -> bool { return a >= 0.0 && a <= 0.5; }
fn decodeDepth(a : f32) -> f32 {
  if (isValidA(a)) { return a * 2.0; }
  if (isInvalidA(a)) { return (a - 0.5) * 2.0; }
  return 1.0;
}
fn encodeDepth(d : f32) -> f32 { return clamp(d * 0.5, 0.0, 0.999); }

// Bilinear sample of the coarse level restricted to known sky (alpha 0.5). The weights are
// renormalized when their sum exceeds 1e-6; otherwise the result is alpha -1 (no sky).
fn sampleSkyCoarse(uv : vec2<f32>) -> vec4<f32> {
  let size = vec2<i32>(textureDimensions(t_Next));
  let pos = uv * vec2<f32>(size) - 0.5;
  let base = vec2<i32>(floor(pos));
  let f = fract(pos);
  var sum = vec3<f32>(0.0);
  var weight = 0.0;
  for (var y = 0; y < 2; y++) {
    for (var x = 0; x < 2; x++) {
      let tap = textureLoad(t_Next, clamp(base + vec2<i32>(x, y), vec2<i32>(0), size - 1), 0);
      let w = select(f.x, 1.0 - f.x, x == 0) * select(f.y, 1.0 - f.y, y == 0);
      if (tap.a == 0.5) { sum += tap.rgb * w; weight += w; }
    }
  }
  return select(vec4<f32>(0.0, 0.0, 0.0, -1.0), vec4<f32>(sum / max(weight, 1e-6), 0.5), weight > 1e-6);
}

// Filtered sample of the coarse level for a pixel that is filled. An invalid pixel carries the
// depth guide d_m of its footprint (pull.slang). A coarse texel that lies in front of this
// guide by more than the tolerance (supplementary Eq. 3) belongs to an occluder; plain
// bilinear filtering would blend its color into the hole along the silhouette. Such taps are
// left out and the remaining weights renormalized. Where every tap is left out, the taps that
// hold a color are filtered without the restriction; a single point-sampled texel would repeat
// over the footprint and leave blocks in the filled region. A pixel without a depth guide, or a
// coarse texel without a color, is filtered without the restriction.
fn sampleCoarse(uv : vec2<f32>, current : vec4<f32>, next : vec4<f32>) -> vec4<f32> {
  if (USE_DEPTH_AWARE && isInvalidA(current.a) && isValidA(next.a)) {
    let size = vec2<i32>(textureDimensions(t_Next));
    let pos = uv * vec2<f32>(size) - 0.5;
    let base = vec2<i32>(floor(pos));
    let f = fract(pos);
    let guideDepth = decodeDepth(current.a);
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    var anySum = vec3<f32>(0.0);
    var anyWeight = 0.0;
    for (var y = 0; y < 2; y++) {
      for (var x = 0; x < 2; x++) {
        let tap = textureLoad(t_Next, clamp(base + vec2<i32>(x, y), vec2<i32>(0), size - 1), 0);
        let w = select(f.x, 1.0 - f.x, x == 0) * select(f.y, 1.0 - f.y, y == 0);
        if (!isValidA(tap.a)) { continue; }
        anySum += tap.rgb * w;
        anyWeight += w;
        if (!depthViewSeparated(decodeDepth(tap.a), guideDepth, pc.depthThreshold)) {
          sum += tap.rgb * w;
          weight += w;
        }
      }
    }
    if (weight > 1e-6) { return vec4<f32>(sum / weight, next.a); }
    return select(next, vec4<f32>(anySum / max(anyWeight, 1e-6), next.a), anyWeight > 1e-6);
  }
  return textureSampleLevel(t_Next, s_Linear, uv, 0.0);
}

// Fill criterion on the fine-level alpha (Alg. 4, step 10). With compute warping and scanline
// depth filling a pixel is filled when alpha > 0.5 or alpha == 0 (supplementary Sec. 1.4).
fn refineNeedsCoarse(a : f32) -> bool {
  if (USE_DEPTH_AWARE && a < 0.0) { return true; }
  if (MODE_COMPUTE_DEPTH_AWARE_NOFILL) { return !isValidA(a); }
  if (MODE_COMPUTE_NON_DEPTH_AWARE_NOFILL) { return a == 1.0; }
  if (MODE_COMPUTE_FILL_DEPTH_AWARE) { return a > 0.5 || a == 0.0; }
  if (MODE_COMPUTE_FILL) { return a > 0.0; }
  if (MODE_GRAPHICS_DEPTH_AWARE) { return a > 0.5; }
  return a == 1.0;
}

// Alg. 4, steps 9-14 for one pixel (refineTexel). current is the fine-level pixel, next the
// point-sampled and nextLinear the filtered coarse-level sample. Returns the color only, since
// every pixel is stored.
fn refine(current : vec4<f32>, next : vec4<f32>, nextLinear : vec4<f32>) -> vec4<f32> {
  // Sky pass: at level zero only sky-guided holes are updated. Finite-depth pass: sky-guided
  // holes are retained at every level and known sky at level zero.
  if ((pc.skyMode == 1u && pc.lod == 0 && current.a >= 0.0) ||
      (pc.skyMode == 2u && (current.a < 0.0 || (pc.lod == 0 && current.a == 0.5)))) {
    return current;
  }
  // Sky-guided hole: nextLinear comes from sampleSkyCoarse and holds known sky only, or
  // alpha -1 when the coarse footprint has none, in which case the hole stays unresolved.
  if (USE_DEPTH_AWARE && current.a < 0.0) {
    return select(current, nextLinear, nextLinear.a == 0.5);
  }
  if (MODE_COMPUTE_DEPTH_AWARE_NOFILL) {
    // Without scanline depth filling: a hole is always filled, an invalid pixel only when the
    // coarse depth lies behind it by more than the tolerance.
    if (isHoleA(current.a)) { return vec4<f32>(nextLinear.rgb, next.a); }
    if (isInvalidA(current.a)) {
      let depth = decodeDepth(current.a);
      let nextDepth = decodeDepth(next.a);
      if (depthViewSeparated(depth, nextDepth, pc.depthThreshold)) {
        return vec4<f32>(nextLinear.rgb, encodeDepth(nextDepth));
      }
    }
    return current;
  }
  if (MODE_COMPUTE_NON_DEPTH_AWARE_NOFILL) {
    return select(current, nextLinear, current.a == 1.0);
  }
  // Graphics-based warping, or compute warping with scanline depth filling. Color is
  // point-sampled when refining level zero and filtered by sampleCoarse otherwise; alpha is
  // point-sampled.
  if (refineNeedsCoarse(current.a)) {
    let rgb = select(nextLinear.rgb, next.rgb, pc.lod == 0);
    return vec4<f32>(rgb, next.a);
  }
  return current;
}

// fragmentMain / computeMain: current and next are point samples at the pixel center.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let size = textureDimensions(t_Out);
  if (gid.x >= size.x || gid.y >= size.y) { return; }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(size);
  let current = textureLoad(t_Cur, vec2<i32>(gid.xy), 0);
  // The coarse texel under the pixel center: ((2 x + 1) C) / (2 F) for coarse extent C and
  // fine extent F (pointTexel).
  let coarseI = vec2<i32>(textureDimensions(t_Next));
  let fineI = vec2<i32>(size);
  let nextN = (2 * vec2<i32>(gid.xy) + 1) * coarseI;
  let next = textureLoad(t_Next, vec2<i32>(pointTexel(nextN.x, 2 * fineI.x, coarseI.x), pointTexel(nextN.y, 2 * fineI.y, coarseI.y)), 0);
  var nextLinear : vec4<f32>;
  if (current.a < 0.0) { nextLinear = sampleSkyCoarse(uv); }
  else { nextLinear = sampleCoarse(uv, current, next); }
  textureStore(t_Out, gid.xy, refine(current, next, nextLinear));
}
`;
