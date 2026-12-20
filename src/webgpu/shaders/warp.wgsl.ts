// WGSL port of warp_forward.slang, depth_scanline_fill.slang, warp_backward.slang and
// depth_compare.slang of https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public
// Differences forced by WebGPU are marked "WebGPU:"; the repository holds the reference
// implementation.

// WarpBlock plus the push constants of the Slang passes. 192 bytes; must match WarpUniforms in
// renderer.ts.
// WebGPU: there are no push constants, so all per-pass parameters share this uniform buffer.
// Reference only; see the repository for the implementation.
export const warpBlock = /* wgsl */ `
struct Warp {
  forward : mat4x4<f32>,   // F = M_B * M_A^-1, source NDC -> target NDC
  backward : mat4x4<f32>,  // B = M_A * M_B^-1, target NDC -> source NDC
  size : vec2<i32>,        // warpedTexSize, target size
  srcSize : vec2<i32>,     // source size
  splatKernel : i32,       // 0: one target pixel per source pixel (ours), 1: 2x2 depth splatting
  skyAware : u32,          // non-zero: reconstruct sky-guided holes from source sky
  pointSampling : u32,     // non-zero: point-sample finite depths (ablation, supplementary Sec. 3)
  occlusionAware : u32,    // non-zero: source visibility test and source-checked hole guides
  tS : f32,                // depthSimilarityThreshold, t_s, same-surface tolerance
  tO : f32,                // depthDisparityThreshold4PostFix, t_o, outlier tolerance
  tC : f32,                // depthDisparityThreshold4SamplingColor, t_c, color filtering tolerance
  sideLen : f32,           // mesh warp: sideLenThreshold, longest valid edge in target NDC
  gridSize : i32,          // mesh warp: source pixels per grid cell (1 with the adaptive grid)
  pad0 : u32,
  pad1 : u32,
  pad2 : u32,
};
@group(0) @binding(0) var<uniform> u_Warp : Warp;
`;

// depth_compare.slang
// Relative depth comparison shared by the warp and the pull-push inpainting (supplementary
// Eq. 1). Two normalized depths d_i, d_j are compatible when
//   |d_i - d_j| <= t (1 - max(d_i, d_j)) + eps,  eps = 1e-6.
//
// Depth is normalized to [0, 1], 0 at the near plane and 1 at the far plane. For a far plane
// much farther than the surfaces compared, 1 - d is approximately proportional to 1 / view
// depth, so the tolerance t acts as a fraction of view distance (0.01 is about 1 %). An
// absolute tolerance on d would lose resolution towards the far plane. eps keeps the test
// defined at d = 1.
export const depthCompare = /* wgsl */ `
const kDepthViewFloor = 1e-6;
// True when farZ lies behind nearZ by more than the tolerance. farZ is the larger depth.
fn depthViewSeparated(nearZ : f32, farZ : f32, relTolerance : f32) -> bool {
  return (farZ - nearZ) > relTolerance * (1.0 - farZ) + kDepthViewFloor;
}
// Eq. (1): true when the two depths are compatible. The argument order does not matter.
fn depthViewSameSurface(a : f32, b : f32, relTolerance : f32) -> bool {
  return !depthViewSeparated(min(a, b), max(a, b), relTolerance);
}
`;

// Copy of the payload after the forward projection, before depth filling, for the forward-depth
// debug view (IntermediateView::WarpForwardDepth of the repository).
// WebGPU: the repository decodes the unfilled payload with hole_mask_snapshot.slang into an R8
// mask and an R32F depth texture; core WebGPU has no R8 storage textures, so the raw payload is
// copied and decoded by the display shader. Reference only; see the repository for the
// implementation.
export const copyPayloadWgsl = /* wgsl */ `
@group(0) @binding(0) var<storage, read> s_Source : array<u32>;
@group(0) @binding(1) var<storage, read_write> s_Target : array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  if (gid.x < arrayLength(&s_Source)) { s_Target[gid.x] = s_Source[gid.x]; }
}
`;

// Alg. 1, step 1. Every entry starts as a hole at depth 1 (0xFFFFFFFF), so any valid payload
// compares smaller.
// WebGPU: clearBuffer writes only zeros, so this compute pass replaces the buffer fill of
// compute_warp_passes.cpp. Reference only; see the repository for the implementation.
export const clearPayloadWgsl = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> s_Payload : array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id : vec3<u32>) {
  if (id.x < arrayLength(&s_Payload)) { s_Payload[id.x] = 0xFFFFFFFFu; }
}
`;

// warp_forward.slang
// Forward depth projection (Sec. IV-A, supplementary Alg. 1).
//
// Each source pixel is projected into the target view through F = M_B * M_A^-1 and its depth is
// written to the payload buffer with an atomic minimum (Eq. 1), which keeps the nearest surface
// per target pixel. No color is written; the backward pass reconstructs it.
//
// Payload (Eq. 2): bit 31 is the hole flag, bits 0-30 hold the normalized depth, 0 at the near
// plane and 0x7FFFFFFF at the far plane. The buffer is cleared to 0xFFFFFFFF before this pass
// (Alg. 1, step 1), so any valid payload compares smaller than a hole.
//
// WebGPU: atomicMin requires the payload to be declared array<atomic<u32>>, and the depth
// texture binds as texture_depth_2d. Reference only; see the repository for the implementation.
// The ATOMIC_PLAIN_STORE timing variant is not ported.
export const warpForwardWgsl = /* wgsl */ `
${warpBlock}
@group(1) @binding(0) var t_Depth : texture_depth_2d;
@group(1) @binding(1) var<storage, read_write> s_Payload : array<atomic<u32>>;

const kDepth31Max = 0x7FFFFFFFu;

// Encodes a normalized depth as a valid payload: clamp to [0, 1], round to 31 bits, hole flag
// cleared (Alg. 1, step 5).
fn packDepthPayload(depth01In : f32) -> u32 {
  let depth01 = clamp(depth01In, 0.0, 1.0);
  return min(u32(round(depth01 * f32(kDepth31Max))), kDepth31Max);
}

fn inBounds(p : vec2<i32>, size : vec2<i32>) -> bool {
  return p.x >= 0 && p.x < size.x && p.y >= 0 && p.y < size.y;
}

fn writePayload(c : vec2<i32>, packedDepth : u32) {
  let flatIndex = u32(c.y) * u32(u_Warp.size.x) + u32(c.x);
  atomicMin(&s_Payload[flatIndex], packedDepth);
}

// Alg. 1, steps 3-6 for one source sample given in NDC.
fn warpAndStore(ndcOriginal : vec4<f32>) {
  var ndcWarped = u_Warp.forward * ndcOriginal;
  // The homogeneous division is accepted when |w| >= 1e-8.
  if (abs(ndcWarped.w) < 1e-8) { return; }
  ndcWarped /= ndcWarped.w;
  let size = u_Warp.size;
  let cont = vec2<f32>(((ndcWarped.x + 1.0) * 0.5) * f32(size.x),
                       ((1.0 - ndcWarped.y) * 0.5) * f32(size.y));
  let px = vec2<i32>(floor(cont));
  // Source sky (depth 1) is stored as exactly 1 instead of its projected depth. Depth filling
  // identifies sky by the payload 0x7FFFFFFF, so roundoff must not turn it into a finite depth.
  let warpedDepth01 = select(ndcWarped.z, 1.0, ndcOriginal.z >= 1.0);
  let packedDepth = packDepthPayload(warpedDepth01);

  if (u_Warp.splatKernel == 0) {
    if (!inBounds(px, size)) { return; }
    writePayload(px, packedDepth);
    return;
  }
  // 2x2 depth splatting baseline: the same payload goes to the floor pixel and its right,
  // lower and lower-right neighbors; overlaps are resolved by the atomic minimum.
  for (var dy = 0; dy <= 1; dy++) {
    for (var dx = 0; dx <= 1; dx++) {
      let c = px + vec2<i32>(dx, dy);
      if (inBounds(c, size)) { writePayload(c, packedDepth); }
    }
  }
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let p = vec2<i32>(gid.xy);
  let texSize = vec2<i32>(textureDimensions(t_Depth));
  // The dispatch is rounded up to whole work groups. Invocations outside the source image
  // contribute nothing.
  if (!inBounds(p, texSize)) { return; }
  // Pixel center to NDC. NDC is Y-up: pixel row 0 maps to y = +1.
  let depth = textureLoad(t_Depth, p, 0);
  let ndcX = (2.0 * (f32(p.x) + 0.5)) / f32(texSize.x) - 1.0;
  let ndcY = 1.0 - (2.0 * (f32(p.y) + 0.5)) / f32(texSize.y);
  warpAndStore(vec4<f32>(ndcX, ndcY, depth, 1.0));
}
`;

// depth_scanline_fill.slang
// Scanline depth filling (Sec. IV-B, supplementary Alg. 2).
//
// Operates in place on the payload buffer written by the forward pass. Each row is traversed in
// the direction given by the warp. A hole receives the depth of the last valid pixel in its
// lower 31 bits and keeps its hole flag; this depth guides the pull-push inpainting. An isolated
// valid-hole-valid gap that follows finite geometry is converted to a valid pixel.
//
// Hole payloads after this pass:
//   0xFFFFFFFF      unknown hole, no valid pixel precedes it in the row
//   0xFFFFFFFE      sky-guided hole, the last valid pixel is sky
//   0x80000000 | d  hole with the 31-bit depth guide d
//
// WebGPU: WGSL has no preprocessor, so the COLUMN macro is the function column(), and
// AllMemoryBarrierWithGroupSync becomes storageBarrier followed by workgroupBarrier. Reference
// only; see the repository for the implementation.
export const depthFillWgsl = /* wgsl */ `
${warpBlock}
@group(1) @binding(0) var<storage, read_write> s_HoleDepth : array<u32>;

const kHoleBit = 0x80000000u;
const kDepthMask = 0x7FFFFFFFu;
const kGroupSize = 256u; // threads per row
const kChunkSize = 8u;   // consecutive scan positions per thread
const kTileSize = 2048u; // kGroupSize * kChunkSize
const kNone = 0xFFFFFFFFu; // no valid pixel yet; also pads a tile past the row end

var<workgroup> g_Tile : array<u32, 2048>;
// Two banks of kGroupSize entries, swapped by each step of the prefix maximum.
var<workgroup> g_Last : array<u32, 512>;
// Last valid payload of the tiles already processed, or kNone.
var<workgroup> g_Carry : u32;

fn isHole(p : u32) -> bool { return (p & kHoleBit) != 0u; }
fn makeHoleWithDepth(d : u32) -> u32 { return kHoleBit | (d & kDepthMask); }

// Traversal direction from v = F (0, 0, 0, 1)^T: -1 (left to right) when
// v.x / max(|v.w|, 1e-6) >= 0, +1 (right to left) otherwise.
fn inferWarpDirection() -> i32 {
  let origin = u_Warp.forward * vec4<f32>(0.0, 0.0, 0.0, 1.0);
  let x = origin.x / max(abs(origin.w), 1e-6);
  return select(1, -1, x >= 0.0);
}

// Scan position s is column s when the row is traversed left to right, width - 1 - s
// otherwise.
fn column(scan : u32, width : u32, reverse : bool) -> u32 {
  return select(scan, width - 1u - scan, reverse);
}

// Alg. 2, steps 2-11 for one row, evaluated by kGroupSize threads (fillScanline).
//
// The sequential traversal carries one value from pixel to pixel: the last valid payload. The
// gap test of step 8 reads only the two neighbours, because a repaired pixel is always followed
// by a valid one. The row is therefore processed in tiles of kTileSize scan positions: each
// thread finds the last valid pixel of its chunk, a prefix maximum over the threads gives every
// chunk the last valid pixel before it, and g_Carry links the tiles.
//
// One work group per row. Dispatched as (height, 1, 1).
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) groupId : vec3<u32>, @builtin(local_invocation_index) lane : u32) {
  let row = groupId.x;
  let width = u32(u_Warp.size.x);
  let rowBase = row * width;
  let reverse = inferWarpDirection() >= 0;

  if (lane == 0u) { g_Carry = kNone; } // step 2
  for (var tile = 0u; tile < width; tile += kTileSize) {
    // Neighbouring threads load neighbouring words.
    for (var i = lane; i < kTileSize; i += kGroupSize) {
      var value = kNone;
      if (tile + i < width) { value = s_HoleDepth[rowBase + column(tile + i, width, reverse)]; }
      g_Tile[i] = value;
    }
    workgroupBarrier();

    // In-tile position + 1 of the last valid pixel of this chunk; 0 when it has none.
    var last = 0u;
    for (var i = lane * kChunkSize; i < (lane + 1u) * kChunkSize; i++) {
      if (!isHole(g_Tile[i])) { last = i + 1u; }
    }
    g_Last[lane] = last;
    workgroupBarrier();
    var bank = 0u;
    for (var offset = 1u; offset < kGroupSize; offset *= 2u) {
      var prefix = g_Last[bank + lane];
      if (lane >= offset) { prefix = max(prefix, g_Last[bank + lane - offset]); }
      let nextBank = kGroupSize - bank;
      g_Last[nextBank + lane] = prefix;
      workgroupBarrier();
      bank = nextBank;
    }

    // Last valid payload before this chunk.
    var preceding = 0u;
    if (lane > 0u) { preceding = g_Last[bank + lane - 1u]; }
    var guide = g_Carry;
    if (preceding != 0u) { guide = g_Tile[preceding - 1u]; }
    var nextCarry = g_Carry;
    if (lane == 0u && g_Last[bank + kGroupSize - 1u] != 0u) {
      nextCarry = g_Tile[g_Last[bank + kGroupSize - 1u] - 1u];
    }

    var results : array<u32, 8>;
    for (var item = 0u; item < kChunkSize; item++) {
      let i = lane * kChunkSize + item;
      let scan = tile + i;
      let value = g_Tile[i];
      var result = value;
      if (!isHole(value)) {
        guide = value;
      } else if (scan < width) {
        // The neighbours across a tile border are read from the buffer. The previous
        // tile has been written back, which does not change whether its last pixel is
        // valid when this pixel is a hole; the next tile is still untouched.
        var previous = kNone;
        if (i > 0u) { previous = g_Tile[i - 1u]; }
        else if (scan > 0u) { previous = s_HoleDepth[rowBase + column(scan - 1u, width, reverse)]; }
        var next = kNone;
        if (i + 1u < kTileSize) { next = g_Tile[i + 1u]; } // padded with kNone past the row end
        else if (scan + 1u < width) { next = s_HoleDepth[rowBase + column(scan + 1u, width, reverse)]; }

        if (!isHole(previous) && previous != kDepthMask && !isHole(next)) {
          // Step 8: a valid-hole-valid pattern is treated as a coverage gap of the
          // forward projection. The pixel becomes valid with the preceding depth. Sky
          // (depth 1) does not count as a valid predecessor, and a next pixel outside
          // the image counts as invalid.
          result = previous;
        } else if (guide == kNone) {
          result = 0xFFFFFFFFu;
        } else {
          // Step 7: propagate the guide and keep the hole flag. Sky-guided holes use
          // the reserved payload 0xFFFFFFFE. Its depth bits 0x7FFFFFFE are never
          // produced by the forward pass: encoded 32-bit float depths just below 1 are
          // 128 apart.
          result = select(makeHoleWithDepth(guide), 0xFFFFFFFEu, guide == kDepthMask);
        }
      }
      results[item] = result;
    }
    // Every read of the original tile has finished; it now stages the results.
    workgroupBarrier();
    for (var item = 0u; item < kChunkSize; item++) { g_Tile[lane * kChunkSize + item] = results[item]; }
    if (lane == 0u) { g_Carry = nextCarry; }
    workgroupBarrier();
    for (var i = lane; i < kTileSize && tile + i < width; i += kGroupSize) {
      s_HoleDepth[rowBase + column(tile + i, width, reverse)] = g_Tile[i];
    }
    // The next tile reads the last pixel of this one from the buffer.
    storageBarrier();
    workgroupBarrier();
  }
}
`;

// warp_backward.slang
// Backward color reconstruction (Sec. IV-C and IV-D, supplementary Alg. 3).
//
// Each valid target pixel is projected back into the source view through B = M_A * M_B^-1
// (Eq. 3) using its payload depth, and the source color is sampled there. Bilinear samples whose
// depth is incompatible with the source point sample are discarded and the remaining weights
// renormalized. With POSTFIX_AA_DEPTH_FIX the depth is first corrected from the 3x3 payload
// neighborhood (outlier correction, Sec. IV-D); the payload buffer itself is not modified.
//
// Output alpha with USE_DEPTH_AWARE (level-zero encoding of supplementary Sec. 1.4), d being the
// normalized target depth:
//   d / 2   valid pixel at finite depth, in [0, 0.5)
//   0.5     known sky
//   -1      sky-guided hole
//   d       hole carrying a depth guide (ENABLE_DEPTH_SCANLINE_FILL)
//   1       unknown hole, or source sample out of bounds
// Without USE_DEPTH_AWARE valid pixels store 0 and holes store 1, or the depth guide when
// ENABLE_DEPTH_SCANLINE_FILL is set.
//
// Tolerances (supplementary Eq. 1 and Table 1): depthSimilarityThreshold is t_s,
// depthDisparityThreshold4PostFix is t_o, depthDisparityThreshold4SamplingColor is t_c.
//
// WebGPU: the preprocessor variants USE_DEPTH_AWARE, ENABLE_DEPTH_SCANLINE_FILL and
// POSTFIX_AA_DEPTH_FIX are pipeline-overridable constants. Core WebGPU has no R8 storage
// textures, so the hole mask (SKY_HOLE_MASK in the repository) is R32F and written for every
// pixel. Reference only; see the repository for the implementation.
// The geometry-based VB_WARP variant is not ported.
export const warpBackwardWgsl = /* wgsl */ `
${warpBlock}
${depthCompare}
override USE_DEPTH_AWARE : bool = true;
override ENABLE_DEPTH_SCANLINE_FILL : bool = true;
override POSTFIX_AA_DEPTH_FIX : bool = true;

@group(1) @binding(0) var t_Color : texture_2d<f32>;
@group(1) @binding(1) var t_Depth : texture_depth_2d;
@group(1) @binding(2) var s_Linear : sampler;
@group(1) @binding(3) var t_WarpedColor : texture_storage_2d<rgba16float, write>;
@group(1) @binding(4) var<storage, read> s_HoleDepth : array<u32>;
@group(1) @binding(5) var t_HoleMask : texture_storage_2d<r32float, write>;

const kDepth31Max = 2147483647.0; // 0x7FFFFFFF
// Payloads of the work group's pixels with a one-pixel border, for the outlier correction.
var<workgroup> g_Tile : array<array<u32, 18>, 18>;

fn isHole(p : u32) -> bool { return (p & 0x80000000u) != 0u; }
fn decodeDepth01(p : u32) -> f32 { return f32(p & 0x7FFFFFFFu) / kDepth31Max; }

// A farther guide is searched over at most height / kGuideSearchFraction rows above and below.
const kGuideSearchFraction = 64;

// Depth guide of a hole pixel after a search along its column. Depth filling assigns the guide
// row by row, from the valid pixel next to the hole on the far side. Where that pixel belongs to
// a surface that ends at the hole, for example the tip of a thin object or a part of the
// occluder's own silhouette, the guide is the depth of that surface and the inpainting spreads
// its color into the hole. The rows above or below often carry the guide of the surface behind
// it. The search follows the holes in both vertical directions for as long as their guides agree
// with the guide of this pixel (Eq. (1), t = t_c). It adopts the first guide that lies behind
// them across a depth step, and ends at a nearer guide, at a guide that has drifted away without
// a step, as on a floor, and at any pixel that is not a hole with a finite guide.
fn columnGuide(coords : vec2<i32>, size : vec2<i32>, payload : u32) -> u32 {
  let t = u_Warp.tC;
  let own = decodeDepth01(payload);
  let reach = max(size.y / kGuideSearchFraction, 1);
  var result = payload;
  for (var direction = -1; direction <= 1; direction += 2) {
    var previous = own;
    for (var step = 1; step <= reach; step++) {
      let y = coords.y + direction * step;
      if (y < 0 || y >= size.y) { break; }
      let q = s_HoleDepth[u32(y) * u32(size.x) + u32(coords.x)];
      if (!isHole(q) || q >= 0xfffffffeu) { break; }
      let depth = decodeDepth01(q);
      if (depthViewSameSurface(depth, own, t)) {
        previous = depth;
        continue;
      }
      if (depthViewSeparated(previous, depth, t)) { result = max(result, q); }
      break;
    }
  }
  return result;
}

// The row search reaches this many times as far as the column search: a disocclusion is as wide
// as the parallax between its surfaces, and is usually wider than it is tall.
const kRowSearchScale = 4;

// Where a point of the target pixel at a given depth lands in the source: its texel and its
// depth there. False when the homogeneous division fails or the texel is outside the source.
// WebGPU: WGSL has no out parameters; the texel and depth are returned through pointers.
fn projectToSource(coords : vec2<i32>, warpedSize : vec2<i32>, texSize : vec2<i32>, depth01 : f32,
                   sourceCoord : ptr<function, vec2<i32>>, sourceZ : ptr<function, f32>) -> bool {
  let nx = (2.0 * (f32(coords.x) + 0.5)) / f32(warpedSize.x) - 1.0;
  let ny = 1.0 - (2.0 * (f32(coords.y) + 0.5)) / f32(warpedSize.y);
  var ndc = u_Warp.backward * vec4<f32>(nx, ny, depth01, 1.0);
  *sourceCoord = vec2<i32>(0);
  *sourceZ = 1.0;
  if (abs(ndc.w) < 1e-8) { return false; }
  ndc /= ndc.w;
  let sc = vec2<i32>(i32(((ndc.x + 1.0) * 0.5) * f32(texSize.x)), i32(((1.0 - ndc.y) * 0.5) * f32(texSize.y)));
  *sourceCoord = sc;
  *sourceZ = ndc.z;
  return all(sc >= vec2<i32>(0)) && all(sc < texSize);
}

// Whether the source view contradicts the depth guide of a hole pixel. A surface at the guide's
// depth would appear in the source where the pixel back-projects; when the source shows a surface
// behind that point there (Eq. (1), t = t_c), it would have seen the guide's surface, so that
// surface does not reach the pixel: the guide came from the tip of a thin object or from the
// occluder's own silhouette. A guide whose back-projection leaves the source cannot be tested and
// counts as contradicted.
fn guideContradicted(coords : vec2<i32>, warpedSize : vec2<i32>, texSize : vec2<i32>, payload : u32) -> bool {
  var sc : vec2<i32>;
  var sz : f32;
  if (!projectToSource(coords, warpedSize, texSize, decodeDepth01(payload), &sc, &sz)) { return true; }
  return depthViewSeparated(sz, textureLoad(t_Depth, sc, 0), u_Warp.tC);
}

// A candidate guide is the depth of a surface where it borders the hole. The surface may recede
// behind the occluder, as a rounded head does, so it is tested up to this many steps of t_c
// (relative view distance) behind that depth.
const kRecedeSteps = 1;

// Whether the source supports a candidate guide that lies behind the row guide. The candidate's
// point, or the point of its surface receding by up to kRecedeSteps * t_c, must not be
// contradicted: the source shows it, or a surface in front of it. When an occluder hides it, the
// source shows what lies behind the occluder just past its edge, in the direction in which nearer
// points move between the views (that of the row guide's point from the candidate's). A surface
// that continues behind the occluder appears there at about the candidate's depth (within
// (kRecedeSteps + 1) * t_c); one that ends before it, as the top of a head does below a curtain,
// leaves the farther surface there, and the candidate is refused. Where the edge lies beyond the
// row search's reach or outside the source, the candidate is kept.
fn candidateSupported(coords : vec2<i32>, warpedSize : vec2<i32>, texSize : vec2<i32>, candidate : u32, payload : u32) -> bool {
  let t = u_Warp.tC;
  let d = decodeDepth01(candidate);
  for (var i = 0; i <= kRecedeSteps; i++) {
    // 1 - d is about proportional to 1 / view distance (depth_compare.slang).
    let receded = 1.0 - (1.0 - d) / (1.0 + f32(i) * t);
    var sc : vec2<i32>;
    var sz : f32;
    if (!projectToSource(coords, warpedSize, texSize, receded, &sc, &sz)) { continue; }
    let shown = textureLoad(t_Depth, sc, 0);
    if (depthViewSeparated(sz, shown, t)) { continue; }
    if (!depthViewSeparated(shown, sz, t)) { return true; }

    // Hidden behind an occluder: look past its edge.
    var nc : vec2<i32>;
    var nz : f32;
    if (!projectToSource(coords, warpedSize, texSize, decodeDepth01(payload), &nc, &nz)) { return true; }
    let delta = vec2<f32>(nc - sc);
    let len = length(delta);
    if (len < 0.5) { return true; }
    let dir = delta / len;
    let reach = max(texSize.x / kGuideSearchFraction, 1) * kRowSearchScale;
    for (var step = 1; step <= reach; step++) {
      let c = vec2<i32>(floor(vec2<f32>(sc) + 0.5 + dir * f32(step)));
      if (any(c < vec2<i32>(0)) || any(c >= texSize)) { return true; }
      let behind = textureLoad(t_Depth, c, 0);
      if (depthViewSeparated(behind, sz, t)) { continue; }
      return !depthViewSeparated(sz, behind, t * f32(kRecedeSteps + 1));
    }
    return true;
  }
  return false;
}

// Depth guide of a hole pixel that the source view does not contradict. The row guide is kept
// where the source allows it. Otherwise the candidates are the farther guide of the column search
// and the depths of the valid pixels that end the run of holes in the four directions (above and
// below within the reach of the column search, left and right within kRowSearchScale times it);
// the nearest of them behind the row guide that the source supports (candidateSupported) is
// taken. A disocclusion can hold more than one surface, such as a head behind a curl of hair and
// the curtain behind the head. When the source supports no candidate, the column search decides
// as before.
fn consistentGuide(coords : vec2<i32>, warpedSize : vec2<i32>, texSize : vec2<i32>, payload : u32) -> u32 {
  if (!guideContradicted(coords, warpedSize, texSize, payload)) { return payload; }
  let fallback = columnGuide(coords, warpedSize, payload);
  var candidates = array<u32, 5>(fallback, payload, payload, payload, payload);
  let steps = array<vec2<i32>, 4>(vec2<i32>(0, -1), vec2<i32>(0, 1), vec2<i32>(-1, 0), vec2<i32>(1, 0));
  for (var side = 0; side < 4; side++) {
    let vertical = side < 2;
    let reach = max(select(warpedSize.x, warpedSize.y, vertical) / kGuideSearchFraction, 1) * select(kRowSearchScale, 1, vertical);
    for (var step = 1; step <= reach; step++) {
      let c = coords + steps[side] * step;
      if (any(c < vec2<i32>(0)) || any(c >= warpedSize)) { break; }
      let q = s_HoleDepth[u32(c.y) * u32(warpedSize.x) + u32(c.x)];
      if (!isHole(q)) {
        // Sky ends the search without a candidate: its guide is the sky lookup's.
        if (q < 0x7FFFFFFFu) { candidates[1 + side] = 0x80000000u | q; }
        break;
      }
      if (q >= 0xfffffffeu) { break; }
    }
  }
  var best = 0xffffffffu;
  for (var i = 0; i < 5; i++) {
    let c = candidates[i];
    if (c > payload && c < best && candidateSupported(coords, warpedSize, texSize, c, payload)) { best = c; }
  }
  return select(fallback, best, best != 0xffffffffu);
}

// colorStore and markHole. The mask records holes (1 = hole). Pixels that are valid in the
// payload can still become holes in this pass when their source sample is unavailable.
// compute_warp.cpp: the mask is the hole flag of the payload after depth filling
// (hole_mask_snapshot.slang); only with a skybox (SKY_HOLE_MASK) does this pass update it: sky-guided
// holes it resolves become valid, pixels it cannot reconstruct become holes.
// WebGPU: the snapshot and the update are one store per pixel here, because core WebGPU has no
// r8 storage textures to keep a separate snapshot. Reference only; see the repository for the
// implementation.
fn store(c : vec2<i32>, color : vec4<f32>, hole : bool) {
  textureStore(t_WarpedColor, c, color);
  var mask = hole;
  if (u_Warp.skyAware == 0u) {
    mask = (s_HoleDepth[u32(c.y) * u32(u_Warp.size.x) + u32(c.x)] & 0x80000000u) != 0u;
  }
  textureStore(t_HoleMask, c, vec4<f32>(select(0.0, 1.0, mask), 0.0, 0.0, 0.0));
}

fn payloadAt(p : vec2<i32>, size : vec2<i32>) -> u32 {
  let c = clamp(p, vec2<i32>(0), size - 1);
  return s_HoleDepth[u32(c.y) * u32(size.x) + u32(c.x)];
}

// Sky lookup for a hole (supplementary Sec. 1.3, skybox handling): back-projects the target
// pixel at depth 1 and point-samples the source color. Succeeds only when the homogeneous
// division is valid, the source index is in bounds and the source pixel is sky.
fn resolveEnvironmentHole(c : vec2<i32>, warpedSize : vec2<i32>, texSize : vec2<i32>, color : ptr<function, vec3<f32>>) -> bool {
  if (u_Warp.skyAware == 0u) { return false; }
  let nx = (2.0 * (f32(c.x) + 0.5)) / f32(warpedSize.x) - 1.0;
  let ny = 1.0 - (2.0 * (f32(c.y) + 0.5)) / f32(warpedSize.y);
  var ndc = u_Warp.backward * vec4<f32>(nx, ny, 1.0, 1.0);
  if (abs(ndc.w) < 1e-8) { return false; }
  ndc /= ndc.w;
  let sc = vec2<i32>(i32(((ndc.x + 1.0) * 0.5) * f32(texSize.x)), i32(((1.0 - ndc.y) * 0.5) * f32(texSize.y)));
  if (sc.x < 0 || sc.x >= texSize.x || sc.y < 0 || sc.y >= texSize.y) { return false; }
  // Sky is the source depth 1. The depth is tested, not the geometry identifier, because a
  // time-warp source has no identifier buffer.
  if (textureLoad(t_Depth, sc, 0) < 1.0) { return false; }
  *color = textureLoad(t_Color, sc, 0).rgb;
  return true;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(local_invocation_id) lid : vec3<u32>) {
  let pix = vec2<i32>(gid.xy);
  let texSize = vec2<i32>(textureDimensions(t_Color));
  let warpedSize = u_Warp.size;

  // loadToShared: fills g_Tile. Each thread loads its own payload; threads on the group edge
  // also load the adjacent border entries. Coordinates are clamped to the image. Every thread of
  // the group must reach the barrier, so the bounds check follows it.
  let l = vec2<i32>(lid.xy) + 1;
  g_Tile[l.y][l.x] = payloadAt(pix, warpedSize);
  if (lid.x == 0u) { g_Tile[l.y][0] = payloadAt(pix + vec2(-1, 0), warpedSize); }
  if (lid.x == 15u) { g_Tile[l.y][17] = payloadAt(pix + vec2(1, 0), warpedSize); }
  if (lid.y == 0u) { g_Tile[0][l.x] = payloadAt(pix + vec2(0, -1), warpedSize); }
  if (lid.y == 15u) { g_Tile[17][l.x] = payloadAt(pix + vec2(0, 1), warpedSize); }
  if (lid.x == 0u && lid.y == 0u) { g_Tile[0][0] = payloadAt(pix + vec2(-1, -1), warpedSize); }
  if (lid.x == 15u && lid.y == 0u) { g_Tile[0][17] = payloadAt(pix + vec2(1, -1), warpedSize); }
  if (lid.x == 0u && lid.y == 15u) { g_Tile[17][0] = payloadAt(pix + vec2(-1, 1), warpedSize); }
  if (lid.x == 15u && lid.y == 15u) { g_Tile[17][17] = payloadAt(pix + vec2(1, 1), warpedSize); }
  workgroupBarrier();

  if (pix.x >= warpedSize.x || pix.y >= warpedSize.y) { return; }

  var p = g_Tile[l.y][l.x];
  let hole = isHole(p);

  // Alg. 3, step 1. With depth filling only sky-guided holes (payload 0xFFFFFFFE) attempt the
  // sky lookup; without it every hole does.
  if (hole && (!ENABLE_DEPTH_SCANLINE_FILL || p == 0xFFFFFFFEu)) {
    var env = vec3<f32>(0.0);
    if (resolveEnvironmentHole(pix, warpedSize, texSize, &env)) {
      store(pix, vec4<f32>(env, select(0.0, 0.5, USE_DEPTH_AWARE)), false);
      return;
    }
  }

  if (hole) {
    var alpha = 1.0;
    if (ENABLE_DEPTH_SCANLINE_FILL) {
      if (u_Warp.occlusionAware != 0u && p < 0xfffffffeu) { p = consistentGuide(pix, warpedSize, texSize, p); }
      // A remaining hole stores zero color and its depth guide d unscaled in alpha. This is the
      // level-zero encoding; only coarser pull-push levels use d / 2 + 0.5 for invalid
      // samples. Guides below 0.5 overlap the valid range and are classified as valid by the
      // push step.
      alpha = decodeDepth01(p);
      // Sky-guided holes use -1, which RGBA16F represents exactly and which no depth takes.
      if (USE_DEPTH_AWARE && p == 0xFFFFFFFEu) { alpha = -1.0; }
    }
    store(pix, vec4<f32>(0.0, 0.0, 0.0, alpha), true);
    return;
  }

  if (POSTFIX_AA_DEPTH_FIX) {
    // Outlier correction (Sec. IV-D; Alg. 3, step 3). The four opposing pairs left/right,
    // up/down and the two diagonals are tested for the center depth d. A pair (d1, d2) supports
    // correction when both pixels are valid and inside the image, d1 and d2 satisfy Eq. (1) with
    // t = t_s, and d - max(d1, d2) > t_o (1 - d) + eps (supplementary Eq. 2). The smallest pair
    // mean (d1 + d2) / 2 replaces d for this pixel's back-projection only.
    //
    // The paper tests finite center depths only. A source sky pixel lands in a gap of a
    // magnified near surface in the same way as a pixel of a farther surface does, and sky cannot
    // be seen through a surface, so a center at depth 1 is tested as well; Eq. 2 then reduces to
    // the center lying behind the pair.
    let centerDepth = decodeDepth01(p);
    var offs = array<vec2<i32>, 8>(vec2(-1, 0), vec2(1, 0), vec2(0, -1), vec2(0, 1),
                                   vec2(-1, -1), vec2(1, 1), vec2(1, -1), vec2(-1, 1));
    var repaired = centerDepth;
    for (var i = 0; i < 4; i++) {
      // At the image border the tile holds clamped copies, which do not oppose each other.
      let oa = offs[i * 2];
      let ob = offs[i * 2 + 1];
      let ca = pix + oa;
      let cb = pix + ob;
      if (any(ca < vec2<i32>(0)) || any(ca >= warpedSize) || any(cb < vec2<i32>(0)) || any(cb >= warpedSize)) { continue; }
      let pa = g_Tile[l.y + oa.y][l.x + oa.x];
      let pb = g_Tile[l.y + ob.y][l.x + ob.x];
      // Holes are excluded even when they carry a depth guide.
      if (isHole(pa) || isHole(pb)) { continue; }
      let a = decodeDepth01(pa);
      let b = decodeDepth01(pb);
      let pairSameSurface = depthViewSameSurface(a, b, u_Warp.tS);
      // Only a center behind both neighbors is corrected. A center between the pair lies on a
      // slope, and one in front of it may be a thin occluder.
      let behindPair = centerDepth > max(a, b);
      let outlier = depthViewSeparated(max(a, b), centerDepth, u_Warp.tO);
      // Normalized depth is affine in screen space on a plane, so the pair mean is the
      // depth of the pair's surface at the center.
      if (pairSameSurface && behindPair && outlier) { repaired = min(repaired, 0.5 * (a + b)); }
    }
    if (repaired < centerDepth) { p = min(u32(repaired * kDepth31Max), 0x7FFFFFFFu); }
  }

  let depth01 = decodeDepth01(p);

  // Alg. 3, step 4: back-project the pixel center. NDC is Y-up: pixel row 0 maps to y = +1.
  let ndcX = (2.0 * (f32(pix.x) + 0.5)) / f32(warpedSize.x) - 1.0;
  let ndcY = 1.0 - (2.0 * (f32(pix.y) + 0.5)) / f32(warpedSize.y);
  var ndcO = u_Warp.backward * vec4<f32>(ndcX, ndcY, depth01, 1.0);
  ndcO /= ndcO.w;
  let pf = vec2<f32>(((ndcO.x + 1.0) * 0.5) * f32(texSize.x), ((1.0 - ndcO.y) * 0.5) * f32(texSize.y));
  let pi = vec2<i32>(pf); // source point sample index x0: truncation toward zero

  // A valid target pixel whose point sample falls outside the source becomes an ordinary hole.
  if (pi.x < 0 || pi.x >= texSize.x || pi.y < 0 || pi.y >= texSize.y) {
    store(pix, vec4<f32>(0.0, 0.0, 0.0, 1.0), true);
    return;
  }

  // Source visibility. The back-projection also gives the depth at which the point would appear
  // in the source view. A source surface in front of that depth by more than t_c hides the
  // point, so its color is not available in the source image. This happens where depth filling
  // closes a one-pixel disocclusion with the depth of the surface behind it. The pixel becomes a
  // hole that keeps its depth as guide.
  if (u_Warp.occlusionAware != 0u && depth01 < 1.0 && depthViewSeparated(textureLoad(t_Depth, pi, 0), ndcO.z, u_Warp.tC)) {
    store(pix, vec4<f32>(0.0, 0.0, 0.0, select(1.0, depth01, ENABLE_DEPTH_SCANLINE_FILL)), true);
    return;
  }

  let uvF = pf / vec2<f32>(texSize);
  var color = vec4<f32>(0.0);

  // Bilinear 2x2 footprint starting at u - 0.5, clamp-to-edge.
  let tapBase = vec2<i32>(floor(pf - 0.5));
  let f = fract(pf - 0.5);
  var tapOffsets = array<vec2<i32>, 4>(vec2(0, 0), vec2(1, 0), vec2(0, 1), vec2(1, 1));
  var tapWeights = array<f32, 4>((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
  // Color filtering (Sec. IV-C; Alg. 3, steps 6-7). Each bilinear sample is compared with the
  // depth of the source point sample, or with 1 for sky, using Eq. (1) with t = t_c. If all
  // four agree the hardware bilinear result is used. Otherwise the accepted weights are
  // renormalized when their sum exceeds 1e-4. Below that a finite depth falls back to the
  // point sample and a sky pixel becomes a sky-guided hole.
  let anchorDepth = select(textureLoad(t_Depth, pi, 0), 1.0, depth01 >= 1.0);
  var sum = vec3<f32>(0.0);
  var weightSum = 0.0;
  var homogeneous = true;
  for (var tap = 0; tap < 4; tap++) {
    let c = clamp(tapBase + tapOffsets[tap], vec2<i32>(0), texSize - 1);
    let d = textureLoad(t_Depth, c, 0);
    if (depthViewSameSurface(d, anchorDepth, u_Warp.tC)) {
      sum += textureLoad(t_Color, c, 0).rgb * tapWeights[tap];
      weightSum += tapWeights[tap];
    } else {
      homogeneous = false;
    }
  }
  if (homogeneous) {
    color = textureSampleLevel(t_Color, s_Linear, uvF, 0.0);
  } else if (weightSum > 1e-4) {
    color = vec4<f32>(sum / weightSum, 1.0);
  } else {
    if (depth01 >= 1.0) {
      store(pix, vec4<f32>(0.0, 0.0, 0.0, select(1.0, -1.0, USE_DEPTH_AWARE && ENABLE_DEPTH_SCANLINE_FILL)), true);
      return;
    }
    color = textureLoad(t_Color, pi, 0);
  }

  // Point-sampling ablation: overrides the filtered color at finite depths.
  if (u_Warp.pointSampling != 0u && depth01 < 1.0) { color = textureLoad(t_Color, pi, 0); }

  store(pix, vec4<f32>(color.rgb, select(0.0, clamp(depth01 * 0.5, 0.0, 0.5), USE_DEPTH_AWARE)), false);
}
`;

// Write counts of the forward pass (--debug-view write-count in the repository): the projection
// of warp_forward, with the atomic minimum replaced by a count of the updates each target pixel
// receives, as in the write-count captures of supplementary Sec. 5. Our method issues one update
// per source pixel, 2x2 depth splatting up to four. A debug view: it runs, untimed, only while
// a side shows it.
// WebGPU: a separate pass instead of a variant of the forward pass, so the forward pass keeps
// its timing.
function countVariant(code : string) {
  const swaps : [string, string][] = [
    ["var<storage, read_write> s_Payload : array<atomic<u32>>;", "var<storage, read_write> s_WriteCount : array<atomic<u32>>;"],
    ["atomicMin(&s_Payload[flatIndex], packedDepth);", "atomicAdd(&s_WriteCount[flatIndex], 1u);"],
  ];
  for (const [from, to] of swaps) {
    if (!code.includes(from)) throw new Error(`warpForwardCountWgsl: "${from}" not found`);
    code = code.replace(from, to);
  }
  return code;
}
export const warpForwardCountWgsl = countVariant(warpForwardWgsl);

// Clears the write counts to 0.
export const clearCountWgsl = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> s_WriteCount : array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id : vec3<u32>) {
  if (id.x < arrayLength(&s_WriteCount)) { s_WriteCount[id.x] = 0u; }
}
`;
