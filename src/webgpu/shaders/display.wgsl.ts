// Presentation of the live demo: split view, debug views and the squared-error reduction for PSNR.
// Follows blit.slang, figure_depth.slang, hole_overlay.slang and image_metrics.slang.

const toneMap = /* wgsl */ `
// Display transform, as blit.slang with GAMMA_CORRECTION: clamp to [0, 1], then gamma 2.2. The
// demo's procedural scene applies the ACES fit (Narkowicz) first.
fn display(c : vec3<f32>, aces : bool) -> vec3<f32> {
  var t = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  if (aces) {
    let x = max(c, vec3<f32>(0.0)) * 0.8;
    t = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
  }
  return pow(t, vec3<f32>(1.0 / 2.2));
}
`;

// One level of the pull-push pyramid (pull.slang, push.slang), for the pyramid views. Alpha
// carries depth and validity: [0, 0.5] a color with depth 2a, (0.5, 1) no color yet and the depth
// guide 2 (a - 0.5), 1 no color and no guide, -1 a sky-guided hole. Level zero of the pull side
// is the warped image, whose holes are read from the hole mask and store their guide d itself.
// Shown as color with the pixels that have no color yet in magenta, or as depth: gray for
// colored pixels, magenta-tinted gray for a depth guide, magenta without one, blue for sky.
// The plain (not depth-aware) pull-push stores 0 for a color and 1 for a hole. In the sky pass
// the levels above zero hold known sky (alpha 0.5) or -1 where the footprint has no sky; those
// pixels are not holes of this pass and are drawn dark gray.
const pyramidShade = /* wgsl */ `
fn pyramidView(v : vec4<f32>, levelZero : bool, holeMask : bool, depthMode : bool, skyPass : bool, aces : bool, near : f32, far : f32) -> vec3<f32> {
  let a = v.a;
  if (skyPass && !levelZero && a < 0.0) { return vec3<f32>(0.13); }
  let hole = select(a > 0.5 || a < 0.0, holeMask, levelZero);
  if (!depthMode) {
    if (hole) { return vec3<f32>(1.0, 0.0, 1.0); }
    return display(v.rgb, aces);
  }
  if (a < 0.0) { return vec3<f32>(0.25, 0.55, 0.95); }
  if (levelZero) {
    if (hole && a >= 0.999) { return vec3<f32>(1.0, 0.0, 1.0); }
    let g = gray(select(a * 2.0, a, hole), near, far);
    return select(g, mix(g, vec3<f32>(1.0, 0.0, 1.0), 0.45), hole);
  }
  if (a >= 0.999) { return vec3<f32>(1.0, 0.0, 1.0); }
  if (a > 0.5) { return mix(gray((a - 0.5) * 2.0, near, far), vec3<f32>(1.0, 0.0, 1.0), 0.45); }
  return gray(a * 2.0, near, far);
}

// Normalized depth to view depth, then logarithmic gray (figure_depth.slang fragmentMain).
fn gray(z : f32, near : f32, far : f32) -> vec3<f32> {
  let viewDistance = near * far / max(far - z * (far - near), 1e-6);
  let t = clamp(log2(max(viewDistance / near, 1.0)) / max(log2(far / near), 1e-6), 0.0, 1.0);
  return vec3<f32>(1.0 - t);
}
`;

export const displayWgsl = /* wgsl */ `
${toneMap}
${pyramidShade}
struct Params {
  split : f32,       // split position in pixels
  errorScale : f32,
  modeL : u32,       // 0 color, 1 holes in magenta, 2 error vs ground truth, 3 forward depth,
                     // 4 filled depth, 5 corrected depth; for a rendered eye 6 albedo, 7 normal,
                     // 8 emissive, 9 metallic and roughness, 10 ambient occlusion, 11 depth;
                     // 12 pyramid level as color, 13 as depth; 14 disparity of a warped side
                     // (from its payload), 15 of a rendered eye (from its depth), 16 hole types,
                     // 17 the mesh grid (display-referred), 18 fixed-point steps of iterative
                     // warping
  modeR : u32,
  size : vec2<f32>,
  showLine : u32,
  aces : u32,
  near : f32,
  far : f32,
  cropX : f32,       // native window of the source view inside its widened image (displayCrop)
  cropW : f32,
  levelZeroL : u32,  // pyramid views: the side shows level zero of the pull side
  levelZeroR : u32,
  skyPassL : u32,    // pyramid views: the side shows the sky pass
  skyPassR : u32,
  // Disparity in pixels times view distance: focal length in pixels times the baseline between
  // the source and the shown eye.
  dispK : f32,
  pad0 : f32,
  pad1 : f32,
  pad2 : f32,
};
@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var texL : texture_2d<f32>;
@group(0) @binding(2) var texR : texture_2d<f32>;
@group(0) @binding(3) var holeL : texture_2d<f32>;
@group(0) @binding(4) var holeR : texture_2d<f32>;
@group(0) @binding(5) var texGT : texture_2d<f32>;
// Payloads of the forward projection after depth filling (bit 31: hole, bits 0-30: depth).
@group(0) @binding(6) var<storage, read> payloadL : array<u32>;
@group(0) @binding(7) var<storage, read> payloadR : array<u32>;
// Depth of the eye shown by a rendered side (mode 11).
@group(0) @binding(8) var depthL : texture_depth_2d;
@group(0) @binding(9) var depthR : texture_depth_2d;

@vertex
fn vsMain(@builtin(vertex_index) vid : u32) -> @builtin(position) vec4<f32> {
  let corner = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
  return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

// Error heat map of the display-referred RGB difference to the ground truth.
// WebGPU: an RGB difference heat map instead of FLIP, which is not ported. Reference only; see the
// repository for the implementation.
fn heat(t : f32) -> vec3<f32> {
  let x = clamp(t, 0.0, 1.0);
  return clamp(vec3<f32>(1.5 * x, 2.0 * x - 0.5, 0.25 + 3.0 * x * (1.0 - x) - 0.3 * x), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Depth visualization, after figure_depth.slang. Normalized depth is converted to view depth and
// mapped logarithmically between the near plane (light) and the far plane (dark). With markHoles
// the holes are drawn in magenta; without it they show the depth stored for them, which after
// depth filling is their guide.
// WebGPU: depth and hole flag come from the payload storage buffer (bit 31: hole) the demo keeps,
// not from a depth texture and hole mask. Reference only; see the repository for the
// implementation.
fn depthView(p : u32, markHoles : bool) -> vec3<f32> {
  if (markHoles && (p & 0x80000000u) != 0u) { return vec3<f32>(1.0, 0.0, 1.0); }
  return depthGray(f32(p & 0x7FFFFFFFu) / 2147483647.0);
}

// figure_depth.slang with alphaDepth: the depth is decoded from the alpha channel the backward
// warp writes with depth filling (warp_backward.slang): d / 2 for a reconstructed pixel, d for a
// hole with a depth guide, 1 or -1 for a hole without one. This is the depth each pixel was
// reconstructed with, after the outlier correction, which the payload buffer does not show.
fn correctedDepthView(texel : vec4<f32>, holeMask : f32) -> vec3<f32> {
  let a = texel.a;
  let hole = a > 0.5 || a < 0.0 || holeMask > 0.5;
  let z = select(a * 2.0, select(a, 1.0, a < 0.0 || a >= 0.999), hole);
  return depthGray(z);
}

// Normalized depth to view depth, then logarithmic gray (figure_depth.slang fragmentMain).
fn depthGray(z : f32) -> vec3<f32> { return gray(z, P.near, P.far); }

// Debug views, not in the paper's figures.
// Disparity: how many pixels a pixel at normalized depth z moves between the source and the eye,
// as a heat ramp from 0 (dark) to 96 pixels (bright); the sky does not move.
fn disparityView(z : f32) -> vec3<f32> {
  let viewDistance = P.near * P.far / max(P.far - z * (P.far - P.near), 1e-6);
  return heat(P.dispK / max(viewDistance, 1e-6) / 96.0);
}

// Hole types after the warp: a crack the depth filling closed (the pixel was a hole after the
// forward projection, payload f), a disocclusion with a depth guide (magenta), one guided to the
// sky (blue) and one without a guide (red); reconstructed pixels in gray.
fn holeTypeView(texel : vec4<f32>, holeMask : f32, f : u32) -> vec3<f32> {
  let a = texel.a;
  if (holeMask > 0.5 || a < 0.0) {
    if (a < 0.0) { return vec3<f32>(0.30, 0.55, 1.0); }
    if (a >= 0.999) { return vec3<f32>(1.0, 0.2, 0.2); }
    return vec3<f32>(1.0, 0.0, 1.0);
  }
  if ((f & 0x80000000u) != 0u) { return vec3<f32>(1.0, 0.85, 0.1); }
  let col = display(texel.rgb, P.aces != 0u);
  return vec3<f32>(0.15 + 0.55 * dot(col, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

// Fixed-point steps of iterative warping: those of the seed that gave the pixel its depth,
// logarithmic from 1 (dark) to the limit of 32 (bright); magenta where no seed converged.
fn iterationView(v : u32) -> vec3<f32> {
  if ((v & 0x80000000u) != 0u) { return vec3<f32>(1.0, 0.0, 1.0); }
  return heat(log2(1.0 + f32(v)) / log2(33.0));
}

// G-buffer views: colours with the display transform, the normal as 0.5 n + 0.5 (black where
// there is none: sky and emitters), metallic in red and roughness in green, occlusion as gray.
fn gbufferView(v : vec4<f32>, mode : u32) -> vec3<f32> {
  if (mode == 7u) {
    // Stored as 0.5 n + 0.5 (rgb10a2unorm); the zero normal decodes to about 0.001.
    let n = v.xyz * 2.0 - 1.0;
    if (length(n) < 0.5) { return vec3<f32>(0.0); }
    return normalize(n) * 0.5 + 0.5;
  }
  if (mode == 9u) { return vec3<f32>(v.r, v.g, 0.0); }
  if (mode == 10u) { return vec3<f32>(v.r); }
  return display(v.rgb, P.aces != 0u);
}

// Write counts of the forward pass in the colours of the supplementary figure: black 0 (no
// update, a hole), blue 1, cyan 2, green 3, yellow 4, red 5, magenta 6, white 7 or more.
fn writeCountView(n : u32) -> vec3<f32> {
  var colors = array<vec3<f32>, 8>(
    vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 1.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 1.0), vec3<f32>(1.0, 1.0, 1.0));
  return colors[min(n, 7u)];
}

fn shade(c : vec2<i32>, t : texture_2d<f32>, h : texture_2d<f32>, mode : u32, left : bool) -> vec3<f32> {
  if (mode == 19u) {
    let index = u32(c.y) * u32(P.size.x) + u32(c.x);
    return writeCountView(select(payloadR[index], payloadL[index], left));
  }
  if (mode == 3u || mode == 4u || mode == 14u || mode == 18u) {
    let index = u32(c.y) * u32(P.size.x) + u32(c.x);
    let p = select(payloadR[index], payloadL[index], left);
    if (mode == 14u) { return disparityView(f32(p & 0x7FFFFFFFu) / 2147483647.0); }
    if (mode == 18u) { return iterationView(p); }
    return depthView(p, mode == 3u);
  }
  if (mode == 16u) {
    let index = u32(c.y) * u32(P.size.x) + u32(c.x);
    return holeTypeView(textureLoad(t, c, 0), textureLoad(h, c, 0).r, select(payloadR[index], payloadL[index], left));
  }
  if (mode == 17u) { return textureLoad(t, c, 0).rgb; }
  // Pyramid views: the level, coarser than the view, is enlarged with nearest filtering so that
  // its pixels stay visible.
  if (mode == 12u || mode == 13u) {
    let dims = vec2<f32>(textureDimensions(t));
    let tc = min(vec2<i32>((vec2<f32>(c) + 0.5) * dims / P.size), vec2<i32>(dims) - 1);
    let levelZero = select(P.levelZeroR, P.levelZeroL, left) != 0u;
    let holeMask = levelZero && textureLoad(h, tc, 0).r > 0.5;
    let skyPass = select(P.skyPassR, P.skyPassL, left) != 0u;
    return pyramidView(textureLoad(t, tc, 0), levelZero, holeMask, mode == 13u, skyPass, P.aces != 0u, P.near, P.far);
  }
  // Source window, as the blit.slang uvOffset and uvScale: the source is wider than the eye with
  // source widening or center warping, so its native window (displayCrop) is scaled to the view;
  // for center warping that is the whole center view.
  let dims = vec2<f32>(textureDimensions(t));
  var tc = c;
  if (dims.x != P.size.x) {
    let uv = (vec2<f32>(c) + 0.5) / P.size;
    tc = vec2<i32>(vec2<f32>((P.cropX + uv.x * P.cropW) * dims.x, uv.y * dims.y));
  }
  if (mode == 11u || mode == 15u) {
    let z = select(textureLoad(depthR, tc, 0), textureLoad(depthL, tc, 0), left);
    if (mode == 15u) { return disparityView(z); }
    return depthGray(z);
  }
  let v = textureLoad(t, tc, 0);
  if (mode >= 6u && mode <= 10u) { return gbufferView(v, mode); }
  if (mode == 5u) { return correctedDepthView(v, textureLoad(h, c, 0).r); }
  let col = display(v.rgb, P.aces != 0u);
  // hole_overlay.slang: the hole mask in magenta over the image, as in the paper's figures of
  // warped results before inpainting.
  if (mode == 1u) {
    if (textureLoad(h, c, 0).r > 0.5) { return vec3<f32>(1.0, 0.0, 1.0); }
    return col;
  }
  if (mode == 2u) {
    let gt = display(textureLoad(texGT, c, 0).rgb, P.aces != 0u);
    let e = length(col - gt) / 1.732;
    return heat(e * P.errorScale);
  }
  return col;
}

// Split view: left image left of the split, right image right of it, with an optional line.
@fragment
fn fsMain(@builtin(position) pos : vec4<f32>) -> @location(0) vec4<f32> {
  let c = vec2<i32>(pos.xy);
  var rgb : vec3<f32>;
  if (pos.x < P.split) { rgb = shade(c, texL, holeL, P.modeL, true); }
  else { rgb = shade(c, texR, holeR, P.modeR, false); }
  if (P.showLine != 0u) {
    let d = abs(pos.x - P.split);
    rgb = mix(rgb, vec3<f32>(1.0), 1.0 - smoothstep(0.75, 1.75, d));
  }
  return vec4<f32>(rgb, 1.0);
}
`;

// Squared error for PSNR against the ground truth, for the full image and for the hole region,
// after image_metrics.slang. One partial per 16x16 work group: squared error summed over the three
// channels, the same over hole pixels, and the number of hole pixels.
// WebGPU: PSNR is computed on the GPU from the display values quantized to 8 bits, instead of from
// the saved 8-bit images as in reproduce_quality_table.ps1; SSIM and FLIP are not ported, and the
// partials are summed on the CPU instead of by metrics_reduce.slang. Reference only; see the
// repository for the implementation.
export const metricsWgsl = /* wgsl */ `
${toneMap}
@group(0) @binding(0) var texA : texture_2d<f32>;
@group(0) @binding(1) var texB : texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> partials : array<f32>;
@group(0) @binding(3) var<uniform> metricsAces : vec4<u32>;
@group(0) @binding(4) var holeMask : texture_2d<f32>;

var<workgroup> sums : array<vec3<f32>, 256>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>, @builtin(local_invocation_index) li : u32,
        @builtin(workgroup_id) wg : vec3<u32>, @builtin(num_workgroups) nwg : vec3<u32>) {
  let size = textureDimensions(texA);
  var e = vec3<f32>(0.0);
  if (gid.x < size.x && gid.y < size.y) {
    let qa = round(display(textureLoad(texA, gid.xy, 0).rgb, metricsAces.x != 0u) * 255.0);
    let qb = round(display(textureLoad(texB, gid.xy, 0).rgb, metricsAces.x != 0u) * 255.0);
    let d = (qa - qb) / 255.0;
    let hole = select(0.0, 1.0, textureLoad(holeMask, gid.xy, 0).r > 0.5);
    e = vec3<f32>(dot(d, d), hole * dot(d, d), hole);
  }
  // Parallel sum over the work group.
  sums[li] = e;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) { sums[li] += sums[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u) {
    let tile = (wg.y * nwg.x + wg.x) * 3u;
    partials[tile] = sums[0].x;
    partials[tile + 1u] = sums[0].y;
    partials[tile + 2u] = sums[0].z;
  }
}
`;

// Thumbnails of the pull-push pyramid under the live demo: one draw per level, with the viewport
// set to the thumbnail and the level enlarged with nearest filtering. A selected level is framed.
export const pyramidStripWgsl = /* wgsl */ `
${toneMap}
${pyramidShade}
struct Thumb {
  origin : vec2<f32>, // thumbnail rectangle in canvas pixels
  size : vec2<f32>,
  depthMode : u32,
  levelZero : u32,
  selected : u32,
  aces : u32,
  near : f32,
  far : f32,
  skyPass : u32,
  pad0 : u32,
};
@group(0) @binding(0) var<uniform> T : Thumb;
@group(0) @binding(1) var level : texture_2d<f32>;
@group(0) @binding(2) var hole : texture_2d<f32>;

@vertex
fn vsMain(@builtin(vertex_index) vid : u32) -> @builtin(position) vec4<f32> {
  let corner = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
  return vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fsMain(@builtin(position) pos : vec4<f32>) -> @location(0) vec4<f32> {
  let p = pos.xy - T.origin;
  let edge = min(min(p.x, p.y), min(T.size.x - p.x, T.size.y - p.y));
  if (T.selected != 0u && edge < 2.0) { return vec4<f32>(0.23, 0.51, 0.96, 1.0); }
  let dims = vec2<f32>(textureDimensions(level));
  let tc = min(vec2<i32>(p * dims / T.size), vec2<i32>(dims) - 1);
  let levelZero = T.levelZero != 0u;
  var holeMask = false;
  if (levelZero) {
    let hd = vec2<f32>(textureDimensions(hole));
    holeMask = textureLoad(hole, min(vec2<i32>(p * hd / T.size), vec2<i32>(hd) - 1), 0).r > 0.5;
  }
  let rgb = pyramidView(textureLoad(level, tc, 0), levelZero, holeMask, T.depthMode != 0u, T.skyPass != 0u, T.aces != 0u, T.near, T.far);
  return vec4<f32>(rgb, 1.0);
}
`;
