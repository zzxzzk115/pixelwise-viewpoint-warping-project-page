// WGSL port of warp_grid, adaptive_grid_init, adaptive_grid_reduce, adaptive_grid_collinear_init,
// adaptive_grid_collinear_reduce, adaptive_grid_select, adaptive_grid_common, hole_mask_alpha, iterative_bounds_init, iterative_bounds_reduce,
// iterative_depth_search and iterative_depth_common (.slang) of the public repository
// https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public.
// Differences forced by WebGPU are marked; the repository holds the reference implementation.

import { warpBlock } from "./warp.wgsl";

// ---------------------------------------------------------------------------------------------
// adaptive_grid_common.slang
//
// Shared declarations of the adaptive grid of the mesh warping baseline (the adaptive_grid_*
// stages and the ADAPTIVE_GRID variant of warp_grid).
//
// Grid vertices lie on the source pixel centers. A cell of level L has its origin at a multiple
// of 2^L and spans 2^L pixels per axis, from the vertex at its origin to the vertex 2^L further.
// The pyramid has one entry per cell of the levels 1..levels; level L holds
// ((width - 1) >> L) x ((height - 1) >> L) cells, those that lie inside the image. An entry is
// eight bytes: with the depth-range criterion the minimum and maximum source depth of the cell
// (float2), with the collinearity criterion its node flags and estimation error (uint2).
const adaptiveCommon = /* wgsl */ `
const kAdaptiveGridMaxLevels = 4u; // cells of up to 16 x 16 pixels

// WebGPU: no push constants; the stages bind this struct as the uniform buffer pc, one buffer per
// dispatch. Reference only; see the repository for the implementation.
struct AdaptiveGridConstants {
  sourceSize : vec2<i32>,
  targetSize : vec2<i32>,
  inputSize : vec2<i32>,     // reduce step: finer level
  outputSize : vec2<i32>,    // reduce step: coarser level
  inputOffset : u32,
  outputOffset : u32,
  levels : u32,              // pyramid levels in use, at most kAdaptiveGridMaxLevels
  tolerance : f32,           // in target pixels; see the criteria in adaptive_grid_select
  levelOffset : vec4<u32>,   // offset of level L in the pyramid buffer, at index L - 1
};

// Target position, in pixels from the image center, of the source pixel center pixel at
// normalized depth depth.
fn targetPosition(forward : mat4x4<f32>, sourceSize : vec2<i32>, targetSize : vec2<i32>, pixel : vec2<i32>, depth : f32) -> vec2<f32> {
  let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(sourceSize);
  let p = forward * vec4<f32>(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, depth, 1.0);
  return (p.xy / p.w) * vec2<f32>(0.5, -0.5) * vec2<f32>(targetSize);
}

// Node flags of the collinearity criterion. A side flag is set when the pixel rows (or columns)
// of the cell continue collinearly across that side, a surface flag when the whole cell is.
const kNodeLeft = 1u;
const kNodeRight = 2u;
const kNodeTop = 4u;
const kNodeBottom = 8u;
const kNodeSurface = 16u;

// Cells of a pyramid level.
fn levelSize(sourceSize : vec2<i32>, level : u32) -> vec2<i32> { return (sourceSize - 1) >> vec2<u32>(level); }

// Layout of the cell buffer: the draw arguments (vertices, instances, first vertex, first
// instance) followed by one packed cell per instance.
const kCellListStart = 4u;
fn packCell(origin : vec2<i32>, level : u32) -> u32 { return u32(origin.x) | (u32(origin.y) << 13u) | (level << 26u); }
fn cellOrigin(cell : u32) -> vec2<i32> { return vec2<i32>(i32(cell & 0x1FFFu), i32((cell >> 13u) & 0x1FFFu)); }
fn cellLevel(cell : u32) -> u32 { return cell >> 26u; }
`;

// ---------------------------------------------------------------------------------------------
// warp_grid.slang
//
// Graphics-based (mesh) warping, the rasterization baseline of the paper (supplementary Sec. 4),
// after Mark, McMillan, Bishop, "Post-rendering 3D warping", Symposium on Interactive 3D
// Graphics, 1997. The grid is regular, or with ADAPTIVE_GRID divided where the source depth
// varies, by the depth-range criterion of Didyk et al., "Adaptive image-space stereo view
// synthesis", 2010, or the collinearity criterion of Schollmeyer et al., "Efficient hybrid image
// warping for high frame-rate stereoscopic rendering", 2017 (see adaptive_grid_select).
//
// A triangular grid over the source image, one vertex every gridSize source pixels, is drawn
// with its vertices displaced by the forward projection F. The geometry stage measures the
// longest projected edge of each triangle. A triangle longer than sideLenThreshold spans a
// disocclusion: it is marked invalid and moved behind the valid geometry, where it supplies a
// depth guide for the inpainting instead of color. The fragment stage samples the source color
// per pixel and writes the same alpha encoding as the compute warp, so both share the
// pull-push inpainting.
//
// Output alpha with USE_DEPTH_AWARE, d being the normalized target depth:
//   d / 2        valid fragment, in [0, 0.5]
//   d / 2 + 0.5  fragment of a stretched triangle, d its depth guide, in (0.5, 1)
//   0.5          sky reconstructed inside a stretched triangle
//   -1           sky-guided hole
// Pixels not covered by any triangle keep the clear value of the target. Without
// USE_DEPTH_AWARE valid fragments store 0 and stretched ones 1.
//
// With ADAPTIVE_GRID the regular grid is replaced by the quadtree cells that the adaptive_grid
// stages select: larger cells where the source depth is nearly constant, one-pixel cells
// elsewhere. Each cell is one instance of two triangles.
//
// WebGPU: no push constants; gridSize, sideLenThreshold, targetSize and skyAware are read from
// the uniform block u_Warp (gridSize, sideLen, size, skyAware). WGSL has no preprocessor, so the
// ADAPTIVE_GRID permutation is the vertex entry point vsAdaptive instead of vsMain. Reference
// only; see the repository for the implementation.
export const meshWarpWgsl = /* wgsl */ `
${warpBlock}
// WebGPU: WGSL has no preprocessor, so the USE_DEPTH_AWARE permutation is a
// pipeline-overridable constant. Reference only; see the repository for the implementation.
override USE_DEPTH_AWARE : bool = true;

@group(1) @binding(0) var t_Color : texture_2d<f32>;
@group(1) @binding(1) var t_Depth : texture_depth_2d;
@group(1) @binding(2) var s_Linear : sampler;
// ADAPTIVE_GRID only (vsAdaptive).
@group(1) @binding(3) var<storage, read> s_Cells : array<u32>; // draw arguments, then the cells
@group(1) @binding(4) var<storage, read> s_Level : array<u32>; // quadtree level of each one-pixel cell

// Margin that keeps encoded alpha away from the class boundary 0.5.
const kAlphaClassEps = 1.0 / 255.0;

// VSOutput of the original.
struct GridPoint {
  clipPos : vec4<f32>,
  // Source texture coordinate of the vertex. It is interpolated so that the fragment stage
  // samples color per pixel, independent of the grid resolution.
  srcUv : vec2<f32>,
  // Normalized depth in the source view.
  refDepth : f32,
  // Edge length of the grid cell in units of the regular grid's cell.
  cellSize : f32,
};

// GSOutput of the original.
struct VSOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) srcUv : vec2<f32>,
  @location(1) @interpolate(flat) valid : i32,       // 0 for a stretched triangle
  @location(2) @interpolate(flat) skyGuide : i32,    // stretched triangle with a sky vertex
  @location(3) @interpolate(flat) backgroundU : f32, // source u of the farthest vertex
  // Debug view of the grid (fsGrid) only: the barycentric coordinates of the fragment in its
  // triangle, for the edges, and the edge length of the triangle's cell in regular-grid cells.
  @location(4) bary : vec3<f32>,
  @location(5) @interpolate(flat) cell : f32,
};

// Cells per axis: ceil((extent - 1) / gridSize), so that the last vertex lies on the last
// source pixel. The vertex count drawn by the renderer uses the same count.
fn gridCells() -> vec2<i32> {
  let size = vec2<i32>(textureDimensions(t_Color));
  let gridSize = max(u_Warp.gridSize, 1);
  return vec2<i32>(max((size.x + gridSize - 2) / gridSize, 1), max((size.y + gridSize - 2) / gridSize, 1));
}

// Projects a grid vertex into the target view, with the source depth at the vertex or, where
// the vertex lies on the edge of a larger cell, the depth given in edgeDepth (negative: none).
// WebGPU: WGSL has no default arguments; the regular grid passes -1 and 1. Reference only; see
// the repository for the implementation.
fn warpGridPoint(gridCoord : vec2<f32>, cells : vec2<i32>, edgeDepth : f32, cellSize : f32) -> GridPoint {
  let dims = textureDimensions(t_Color);
  let width = f32(dims.x);
  let height = f32(dims.y);
  // Grid coordinate to source pixel. The vertex spacing is (extent - 1) / cells, which covers
  // the image exactly and equals one pixel at gridSize 1.
  let srcPos = gridCoord * vec2<f32>(width - 1.0, height - 1.0) / vec2<f32>(f32(max(cells.x, 1)), f32(max(cells.y, 1)));
  let srcPixel = clamp(vec2<i32>(round(srcPos)), vec2<i32>(0, 0), vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1));
  let depth = select(textureLoad(t_Depth, srcPixel, 0), edgeDepth, edgeDepth >= 0.0);

  var o : GridPoint;
  o.refDepth = depth;
  o.cellSize = cellSize;
  // The NDC position below is derived from this texture coordinate, so the projected vertex
  // and the color sampled at it refer to the same source position.
  o.srcUv = (srcPos + 0.5) / vec2<f32>(width, height);
  if (depth >= 1.0) {
    // A sky vertex on the source border is moved from the pixel center to the image edge,
    // so that sky covers the whole border pixel after rasterization.
    if (gridCoord.x <= 0.0) { o.srcUv.x = 0.0; }
    if (gridCoord.y <= 0.0) { o.srcUv.y = 0.0; }
    if (gridCoord.x >= f32(cells.x)) { o.srcUv.x = 1.0; }
    if (gridCoord.y >= f32(cells.y)) { o.srcUv.y = 1.0; }
  }
  // NDC is Y-up: source row 0 maps to y = +1.
  let ndcX = 2.0 * o.srcUv.x - 1.0;
  let ndcY = 1.0 - 2.0 * o.srcUv.y;
  // The position is output after the homogeneous division, with w = 1. Sky keeps depth 1.
  var ndcWarped = u_Warp.forward * vec4<f32>(ndcX, ndcY, depth, 1.0);
  ndcWarped /= ndcWarped.w;
  if (depth >= 1.0) { ndcWarped.z = 1.0; }
  o.clipPos = ndcWarped;
  return o;
}

// geometryMain of the original: classifies each triangle as valid or stretched and remaps its
// depth accordingly; returns the output vertex corner of the triangle.
fn geometryMain(input : array<GridPoint, 3>, corner : i32) -> VSOut {
  let maxSideLen = max(length(input[0].clipPos.xy - input[1].clipPos.xy),
                       max(length(input[0].clipPos.xy - input[2].clipPos.xy),
                           length(input[1].clipPos.xy - input[2].clipPos.xy)));
  // The threshold is that of the regular grid's cell; a larger cell is longer at rest.
  let valid = maxSideLen <= u_Warp.sideLen * input[0].cellSize;
  // A stretched triangle takes the depth of its farthest vertex as the guide.
  let maxDepth = max(input[0].clipPos.z, max(input[1].clipPos.z, input[2].clipPos.z));
  var backgroundVertex = select(0, 1, input[1].refDepth > input[0].refDepth);
  if (input[2].refDepth > input[backgroundVertex].refDepth) { backgroundVertex = 2; }

  var o : VSOut;
  o.srcUv = input[corner].srcUv;
  o.valid = select(0, 1, valid);
  o.skyGuide = select(0, 1, !valid && maxDepth >= 1.0);
  o.backgroundU = input[backgroundVertex].srcUv.x;
  o.clipPos = input[corner].clipPos;
  o.bary = select(select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), corner == 1), vec3<f32>(1.0, 0.0, 0.0), corner == 0);
  o.cell = input[0].cellSize;
  if (USE_DEPTH_AWARE) {
    // The depth range is split: valid triangles use [0, 0.5], stretched ones [0.5, 1). The
    // depth test then always prefers valid geometry, and the fragment stage reads the
    // class and the depth back from position.z.
    if (valid) { o.clipPos.z = o.clipPos.z * 0.5; }
    // Kept below 1 so that a triangle with a sky vertex passes the less-than depth test
    // against a depth buffer cleared to 1.
    else { o.clipPos.z = min(maxDepth * 0.5 + 0.5, 0.9999999); }
  } else {
    // Stretched triangles are moved to the far plane.
    o.clipPos.z = select(1.0, o.clipPos.z, valid);
  }
  return o;
}

// vertexMain of the original for the regular grid. The grid has no vertex buffer; the grid
// coordinates are derived from vertex_index.
// WebGPU: no geometry shaders, so the per-triangle classification of geometryMain runs in the
// vertex shader with vertex pulling: the grid is a non-indexed triangle list, vertex v belongs to
// triangle v / 3, and each invocation warps all three grid points of its triangle (the three
// compute the same values). Mesh-warp timings are therefore not comparable with the original.
// Reference only; see the repository for the implementation.
// Triangles and their vertices follow the order of the original's strips (one strip per grid
// row, Vulkan strip rule), which keeps the depth-test tie-breaking and the farthest vertex.
@vertex
fn vsMain(@builtin(vertex_index) vid : u32) -> VSOut {
  let cells = gridCells();
  let tri = i32(vid / 3u);
  let corner = i32(vid % 3u);
  let perRow = 2 * cells.x;
  let r = tri / perRow;        // strip (grid row)
  let i = tri % perRow;        // triangle within the strip
  let j = i / 2;               // grid column
  // Strip vertices alternate top (row r) and bottom (row r + 1): t0 b0 t1 b1 ...
  // Even triangle: (t_j, b_j, t_j+1); odd triangle: (b_j, b_j+1, t_j+1).
  var g : array<vec2<f32>, 3>;
  if (i % 2 == 0) {
    g = array<vec2<f32>, 3>(vec2<f32>(f32(j), f32(r)), vec2<f32>(f32(j), f32(r + 1)), vec2<f32>(f32(j + 1), f32(r)));
  } else {
    g = array<vec2<f32>, 3>(vec2<f32>(f32(j), f32(r + 1)), vec2<f32>(f32(j + 1), f32(r + 1)), vec2<f32>(f32(j + 1), f32(r)));
  }
  var input : array<GridPoint, 3>;
  for (var k = 0; k < 3; k++) { input[k] = warpGridPoint(g[k], cells, -1.0, 1.0); }
  var o = geometryMain(input, corner);
  // The regular grid's cells measure gridSize pixels (for the grid view's tint).
  o.cell = f32(max(u_Warp.gridSize, 1));
  return o;
}

${adaptiveCommon}

// Depth of the grid vertex v where it lies inside an edge of a larger cell, negative otherwise.
// Such a vertex takes the depth interpolated between the two ends of that edge, so that it stays
// on the edge after warping and the smaller cells on its other side leave no gap. Of several
// larger cells the largest decides: the ends of the edges of the others lie on its edge too.
fn edgeDepthAt(v : vec2<i32>, cells : vec2<i32>) -> f32 {
  var depth = -1.0;
  var best = 0u;
  for (var i = 0; i < 4; i++) {
    let n = v - vec2<i32>(i & 1, i >> 1u); // the four one-pixel cells around v
    if (any(n < vec2<i32>(0)) || any(n >= cells)) { continue; }
    let level = s_Level[n.y * cells.x + n.x];
    if (level <= best) { continue; }
    let size = 1 << level;
    let origin = (n >> vec2<u32>(level)) << vec2<u32>(level);
    let rel = v - origin;
    let onLine = (rel == vec2<i32>(0)) | (rel == vec2<i32>(size));
    if (onLine.x == onLine.y) { continue; } // a corner of that cell
    let a = select(vec2<i32>(origin.x, v.y), vec2<i32>(v.x, origin.y), onLine.x);
    let b = select(vec2<i32>(origin.x + size, v.y), vec2<i32>(v.x, origin.y + size), onLine.x);
    let t = f32(select(rel.x, rel.y, onLine.x)) / f32(size);
    depth = mix(textureLoad(t_Depth, a, 0), textureLoad(t_Depth, b, 0), t);
    best = level;
  }
  return depth;
}

// vertexMain of the original with ADAPTIVE_GRID: one instance per cell, six vertices in the
// winding of the regular grid's strips.
// WebGPU: as in vsMain, each invocation warps the three vertices of its triangle and classifies
// it. Reference only; see the repository for the implementation.
@vertex
fn vsAdaptive(@builtin(vertex_index) vid : u32, @builtin(instance_index) instance : u32) -> VSOut {
  var kCorners = array<vec2<i32>, 6>(vec2<i32>(0, 0), vec2<i32>(0, 1), vec2<i32>(1, 0), vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(1, 1));
  let dims = vec2<i32>(textureDimensions(t_Color));
  let cells = dims - 1;
  let cell = s_Cells[kCellListStart + instance];
  let size = 1 << cellLevel(cell);
  let first = (vid % 6u) / 3u * 3u;
  var input : array<GridPoint, 3>;
  for (var k = 0u; k < 3u; k++) {
    let v = cellOrigin(cell) + kCorners[first + k] * size;
    input[k] = warpGridPoint(vec2<f32>(v), cells, edgeDepthAt(v, cells), f32(size));
  }
  return geometryMain(input, i32(vid % 3u));
}

// Debug view of the mesh warp, not in the original: the warped grid as the depth test leaves it.
// Triangle edges are drawn as lines where the triangles are large enough on screen to show them
// (at a vertex per pixel they fade out); valid triangles are tinted by the size of their cell
// (blue one pixel, through green and yellow, to red for 16 pixels and more), and stretched
// triangles, which span a disocclusion and give the inpainting its depth guide, are magenta.
fn cellTint(t : f32) -> vec3<f32> {
  let c0 = vec3<f32>(0.20, 0.45, 1.00);
  let c1 = vec3<f32>(0.15, 0.80, 0.45);
  let c2 = vec3<f32>(1.00, 0.85, 0.15);
  let c3 = vec3<f32>(1.00, 0.30, 0.15);
  if (t < 1.0 / 3.0) { return mix(c0, c1, t * 3.0); }
  if (t < 2.0 / 3.0) { return mix(c1, c2, t * 3.0 - 1.0); }
  return mix(c2, c3, t * 3.0 - 2.0);
}

@fragment
fn fsGrid(input : VSOut) -> @location(0) vec4<f32> {
  let c = textureSampleLevel(t_Color, s_Linear, clamp(input.srcUv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
  let lum = dot(c / (c + vec3<f32>(1.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
  var base = vec3<f32>(0.2 + 0.6 * lum);
  if (input.valid == 0) {
    base = mix(base, vec3<f32>(1.0, 0.0, 1.0), 0.75);
  } else {
    base = mix(base, cellTint(clamp(log2(max(input.cell, 1.0)) / 4.0, 0.0, 1.0)), 0.5);
  }
  let e = min(input.bary.x, min(input.bary.y, input.bary.z));
  let w = max(fwidth(e), 1e-6);
  // Full lines on triangles a few pixels across, none where a triangle covers about a pixel.
  let line = (1.0 - smoothstep(0.5 * w, 1.5 * w, e)) * (1.0 - smoothstep(0.12, 0.3, w));
  return vec4<f32>(mix(base, vec3<f32>(0.03), 0.85 * line), 1.0);
}

// WebGPU: a depth texture cannot be sampled with a filtering sampler, so the linear-clamp
// SampleLevel of t_Depth in resolveEnvironmentFragment is done by weighting four loads.
// Reference only; see the repository for the implementation.
fn depthBilinear(uv : vec2<f32>) -> f32 {
  let size = vec2<i32>(textureDimensions(t_Depth));
  let pos = uv * vec2<f32>(size) - 0.5;
  let base = vec2<i32>(floor(pos));
  let f = fract(pos);
  let d00 = textureLoad(t_Depth, clamp(base, vec2<i32>(0), size - 1), 0);
  let d10 = textureLoad(t_Depth, clamp(base + vec2<i32>(1, 0), vec2<i32>(0), size - 1), 0);
  let d01 = textureLoad(t_Depth, clamp(base + vec2<i32>(0, 1), vec2<i32>(0), size - 1), 0);
  let d11 = textureLoad(t_Depth, clamp(base + vec2<i32>(1, 1), vec2<i32>(0), size - 1), 0);
  return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
}

// Sky lookup for a sky-guided fragment: back-projects the fragment at depth 1 and samples the
// source bilinearly. Succeeds only inside the source image where the filtered depth is 1.
fn resolveEnvironmentFragment(svPosition : vec4<f32>, color : ptr<function, vec3<f32>>) -> bool {
  *color = vec3<f32>(0.0);
  if (u_Warp.skyAware == 0u) { return false; }
  let nx = (2.0 * svPosition.x) / f32(u_Warp.size.x) - 1.0;
  let ny = 1.0 - (2.0 * svPosition.y) / f32(u_Warp.size.y);
  var ndc = u_Warp.backward * vec4<f32>(nx, ny, 1.0, 1.0);
  if (abs(ndc.w) < 1e-8) { return false; }
  ndc /= ndc.w;
  let uv = vec2<f32>((ndc.x + 1.0) * 0.5, (1.0 - ndc.y) * 0.5);
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { return false; }
  if (depthBilinear(uv) < 1.0) { return false; }
  *color = textureSampleLevel(t_Color, s_Linear, uv, 0.0).rgb;
  return true;
}

@fragment
fn fsMain(input : VSOut) -> @location(0) vec4<f32> {
  // Source color at the interpolated coordinate, bilinear.
  var color = textureSampleLevel(t_Color, s_Linear, clamp(input.srcUv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0);

  // A stretched triangle with a sky vertex assigns a sky guide only where the source depth on
  // the fragment's row, at the column of the triangle's farthest vertex, is also sky
  // (supplementary Sec. 4). Otherwise that depth becomes the guide.
  var hasSkyGuide = input.skyGuide != 0;
  var backgroundDepth = 1.0;
  if (hasSkyGuide) {
    let dims = vec2<i32>(textureDimensions(t_Depth));
    let backgroundUv = vec2<f32>(input.backgroundU, input.srcUv.y);
    let coord = clamp(vec2<i32>(backgroundUv * vec2<f32>(dims)), vec2<i32>(0), dims - 1);
    backgroundDepth = textureLoad(t_Depth, coord, 0);
    hasSkyGuide = backgroundDepth >= 1.0;
  }
  if (input.valid == 0 && hasSkyGuide) {
    var environmentColor : vec3<f32>;
    if (resolveEnvironmentFragment(input.clipPos, &environmentColor)) {
      return vec4<f32>(environmentColor, select(0.0, 0.5, USE_DEPTH_AWARE));
    }
  }

  if (USE_DEPTH_AWARE) {
    if (input.valid != 0) {
      color.a = clamp(input.clipPos.z, 0.0, 0.5);
    } else {
      // position.z already holds d / 2 + 0.5 for the triangle's guide depth. When the sky
      // guide was rejected, the guide is the projected depth of the same-row source sample.
      var guideAlpha = input.clipPos.z;
      if (input.skyGuide != 0 && !hasSkyGuide) {
        let refPoint = vec4<f32>(2.0 * input.backgroundU - 1.0, 1.0 - 2.0 * input.srcUv.y, backgroundDepth, 1.0);
        let warped = u_Warp.forward * refPoint;
        guideAlpha = (warped.z / warped.w) * 0.5 + 0.5;
      }
      color.a = select(clamp(guideAlpha, 0.5 + kAlphaClassEps, 1.0 - 1e-6), -1.0, hasSkyGuide);
    }
  } else {
    // Binary encoding: 0 valid, 1 hole. Depth is not stored, since a valid depth of 1 would
    // coincide with the hole value.
    color.a = select(1.0, 0.0, input.valid != 0);
  }
  return color;
}
`;

// adaptive_grid_init.slang
//
// Adaptive grid of the mesh warping baseline, depth-range criterion, stage 1 of 3: level 1 of
// the depth-range pyramid.
//
// The grid is divided where the source depth varies, after the adaptive subdivision of Didyk et
// al., "Adaptive image-space stereo view synthesis", Vision, Modeling, and Visualization, 2010.
// Each entry holds the minimum and the maximum source depth over the 3x3 vertices of a 2x2-pixel
// cell. The first thread also resets the draw arguments at the head of the cell buffer.
export const adaptiveInitWgsl = /* wgsl */ `
${adaptiveCommon}
@group(0) @binding(0) var t_Depth : texture_depth_2d;
@group(0) @binding(1) var<storage, read_write> s_Pyramid : array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> s_Cells : array<u32>;
@group(1) @binding(0) var<uniform> pc : AdaptiveGridConstants;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) tid : vec3<u32>) {
  if (all(tid.xy == vec2<u32>(0u))) {
    s_Cells[0] = 6u; // two triangles per cell
    s_Cells[1] = 0u; // cells, counted by the select stage
    s_Cells[2] = 0u;
    s_Cells[3] = 0u;
  }
  let q = vec2<i32>(tid.xy);
  if (any(q >= pc.outputSize)) { return; }
  var range = vec2<f32>(1.0, 0.0);
  for (var y = 0; y <= 2; y++) {
    for (var x = 0; x <= 2; x++) {
      let d = textureLoad(t_Depth, q * 2 + vec2<i32>(x, y), 0);
      range = vec2<f32>(min(range.x, d), max(range.y, d));
    }
  }
  s_Pyramid[pc.outputOffset + u32(q.y * pc.outputSize.x + q.x)] = range;
}
`;

// adaptive_grid_reduce.slang
//
// Adaptive grid of the mesh warping baseline, depth-range criterion, stage 2 of 3: one level of
// the depth-range pyramid.
//
// Each output entry is the union of the ranges of its four child cells. All levels live in one
// buffer; inputOffset and outputOffset address the two levels of this step.
export const adaptiveReduceWgsl = /* wgsl */ `
${adaptiveCommon}
@group(0) @binding(0) var<storage, read_write> s_Pyramid : array<vec2<f32>>;
@group(1) @binding(0) var<uniform> pc : AdaptiveGridConstants;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) tid : vec3<u32>) {
  let q = vec2<i32>(tid.xy);
  if (any(q >= pc.outputSize)) { return; }
  var range = vec2<f32>(1.0, 0.0);
  for (var y = 0; y < 2; y++) {
    for (var x = 0; x < 2; x++) {
      // A cell inside the image has its four children inside it.
      let c = q * 2 + vec2<i32>(x, y);
      let child = s_Pyramid[pc.inputOffset + u32(c.y * pc.inputSize.x + c.x)];
      range = vec2<f32>(min(range.x, child.x), max(range.y, child.y));
    }
  }
  s_Pyramid[pc.outputOffset + u32(q.y * pc.outputSize.x + q.x)] = range;
}
`;

// adaptive_grid_collinear_init.slang
//
// Adaptive grid of the mesh warping baseline, collinearity criterion, stage 1 of 3: level 1 of
// the surface-estimation pyramid.
//
// Follows the partial cross-kernel surface reduction of Schollmeyer et al., "Efficient hybrid
// image warping for high frame-rate stereoscopic rendering", IEEE TVCG 23(4), 2017, Sec. 4.1.
// Three adjacent pixels are collinear when the change of their differences,
// |(p[i-1] - p[i]) - (p[i] - p[i+1])|, is below the tolerance. Schollmeyer et al. apply the test
// to source depth; here p is the target position of the pixel, so that the test and the
// tolerance are in target pixels, as with the depth-range criterion. For a planar surface p is
// an affine function of the pixel position under a stereo warp, and the test is exact.
//
// A one-pixel cell (four pixels) is connected to a neighboring cell if both pixel rows (or
// columns) it shares with that neighbor are collinear; a larger cell is a surface if its
// children are surfaces and connected to each other. This stage evaluates level 1 directly:
// the cell of 3 x 3 pixels with origin o is a surface if its three rows and three columns are
// collinear, and its side flags are those of its children, merged by a logical and. The
// estimation error is the largest deviation of the tests that passed, as in the paper.
export const adaptiveCollinearInitWgsl = /* wgsl */ `
${warpBlock}
${adaptiveCommon}
@group(1) @binding(0) var t_Depth : texture_depth_2d;
@group(1) @binding(1) var<storage, read_write> s_Pyramid : array<vec2<u32>>;
@group(1) @binding(2) var<storage, read_write> s_Cells : array<u32>;
@group(2) @binding(0) var<uniform> pc : AdaptiveGridConstants;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) tid : vec3<u32>) {
  if (all(tid.xy == vec2<u32>(0u))) {
    s_Cells[0] = 6u; // two triangles per cell
    s_Cells[1] = 0u; // cells, counted by the select stage
    s_Cells[2] = 0u;
    s_Cells[3] = 0u;
  }
  let q = vec2<i32>(tid.xy);
  if (any(q >= pc.outputSize)) { return; }

  // Target positions of the pixels o - 1 .. o + 3 per axis: the cell and one pixel around it.
  let o = q * 2;
  var p : array<array<vec2<f32>, 5>, 5>;
  var inside : array<array<bool, 5>, 5>;
  for (var j = 0; j < 5; j++) {
    for (var i = 0; i < 5; i++) {
      let pixel = o + vec2<i32>(i - 1, j - 1);
      inside[j][i] = all(pixel >= vec2<i32>(0)) && all(pixel < pc.sourceSize);
      p[j][i] = vec2<f32>(0.0);
      if (inside[j][i]) {
        p[j][i] = targetPosition(u_Warp.forward, pc.sourceSize, pc.targetSize, pixel, textureLoad(t_Depth, pixel, 0));
      }
    }
  }

  // Tests centered on the pixels of the cell (indices 1..3), along rows (h) and columns (v).
  // h[j][i]: the pixels (i - 1, i, i + 1) of row j are collinear.
  var h : array<array<bool, 3>, 3>;
  var v : array<array<bool, 3>, 3>;
  var error = 0.0;
  for (var j = 0; j < 3; j++) {
    for (var i = 0; i < 3; i++) {
      let r = j + 1;
      let c = i + 1;
      let fh = length((p[r][c - 1] - p[r][c]) - (p[r][c] - p[r][c + 1]));
      h[j][i] = inside[r][c - 1] && inside[r][c + 1] && fh < pc.tolerance;
      let fv = length((p[r - 1][c] - p[r][c]) - (p[r][c] - p[r + 1][c]));
      v[j][i] = inside[r - 1][c] && inside[r + 1][c] && fv < pc.tolerance;
      if (h[j][i]) { error = max(error, fh); }
      if (v[j][i]) { error = max(error, fv); }
    }
  }

  // Rows: tests at column 0 join the cell to its left neighbor, at column 2 to its right one,
  // at column 1 the two halves of the cell; columns likewise.
  var left = true;
  var right = true;
  var top = true;
  var bottom = true;
  var surface = true;
  for (var k = 0; k < 3; k++) {
    left = left && h[k][0] && h[k][1];
    right = right && h[k][1] && h[k][2];
    top = top && v[0][k] && v[1][k];
    bottom = bottom && v[1][k] && v[2][k];
    surface = surface && h[k][1] && v[1][k];
  }
  let flags = select(0u, kNodeLeft, left) | select(0u, kNodeRight, right) | select(0u, kNodeTop, top) |
              select(0u, kNodeBottom, bottom) | select(0u, kNodeSurface, surface);
  s_Pyramid[pc.outputOffset + u32(q.y * pc.outputSize.x + q.x)] = vec2<u32>(flags, bitcast<u32>(error));
}
`;

// adaptive_grid_collinear_reduce.slang
//
// Adaptive grid of the mesh warping baseline, collinearity criterion, stage 2 of 3: one level of
// the surface-estimation pyramid (Schollmeyer et al. 2017, Sec. 4.1.2; see
// adaptive_grid_collinear_init).
//
// A cell is a surface if its four children are surfaces and connected to each other across the
// sides they share. Its side flags are those of the children merged by a logical and, and its
// estimation error is the largest of theirs.
export const adaptiveCollinearReduceWgsl = /* wgsl */ `
${adaptiveCommon}
@group(0) @binding(0) var<storage, read_write> s_Pyramid : array<vec2<u32>>;
@group(1) @binding(0) var<uniform> pc : AdaptiveGridConstants;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) tid : vec3<u32>) {
  let q = vec2<i32>(tid.xy);
  if (any(q >= pc.outputSize)) { return; }
  // Children: 0 top left, 1 top right, 2 bottom left, 3 bottom right. A cell inside the image
  // has its four children inside it.
  var n : array<vec2<u32>, 4>;
  for (var k = 0; k < 4; k++) {
    let c = q * 2 + vec2<i32>(k & 1, k >> 1u);
    n[k] = s_Pyramid[pc.inputOffset + u32(c.y * pc.inputSize.x + c.x)];
  }
  let all4 = n[0].x & n[1].x & n[2].x & n[3].x;
  let joined = (n[0].x & kNodeRight) != 0u && (n[1].x & kNodeLeft) != 0u &&
               (n[2].x & kNodeRight) != 0u && (n[3].x & kNodeLeft) != 0u &&
               (n[0].x & kNodeBottom) != 0u && (n[2].x & kNodeTop) != 0u &&
               (n[1].x & kNodeBottom) != 0u && (n[3].x & kNodeTop) != 0u;
  let surface = (all4 & kNodeSurface) != 0u && joined;
  let flags = (all4 & (kNodeLeft | kNodeRight | kNodeTop | kNodeBottom)) | select(0u, kNodeSurface, surface);
  let error = max(max(bitcast<f32>(n[0].y), bitcast<f32>(n[1].y)), max(bitcast<f32>(n[2].y), bitcast<f32>(n[3].y)));
  s_Pyramid[pc.outputOffset + u32(q.y * pc.outputSize.x + q.x)] = vec2<u32>(flags, bitcast<u32>(error));
}
`;

// adaptive_grid_select.slang
//
// Adaptive grid of the mesh warping baseline, stage 3 of 3: the cells that are drawn.
//
// One thread per one-pixel cell finds the cell of the quadtree that contains it: the largest
// enclosing cell that is kept whole, or the one-pixel cell itself. Its level is stored for the
// vertex stage, and the thread at the cell's origin appends the cell to the draw list. Cells
// are tested from the top, so all one-pixel cells of a kept cell find the same cell.
//
// A cell is kept whole
//   - depth-range criterion (Didyk et al. 2010): if its depth range moves its content by at most
//     pc.tolerance target pixels relative to each other;
//   - collinearity criterion (Schollmeyer et al. 2017; COLLINEAR_GRID): if it is a surface and
//     its estimation error stays within the tolerance. Schollmeyer et al. split a connected cell
//     whose accumulated error exceeds a threshold without stating the bound; here the error e
//     is the largest change of differences between adjacent pixels, which bounds the deviation of
//     the interpolation across a cell of n pixels by e n^2 / 8 per axis, so a cell is kept if
//     e n^2 / 4 <= pc.tolerance.
//
// WebGPU: WGSL has no preprocessor, so the COLLINEAR_GRID permutation is a separate module that
// this function builds; as in the repository, its variant has no warp matrices and its bindings
// start at group 0. Reference only; see the repository for the implementation.
export function adaptiveSelectWgsl(collinear: boolean) {
  const g = collinear ? 0 : 1;
  const keepWhole = collinear
    ? `fn keepWhole(level : u32, index : u32, origin : vec2<i32>) -> bool {
  let node = s_Pyramid[index];
  let n = f32(1u << level);
  return (node.x & kNodeSurface) != 0u && bitcast<f32>(node.y) * n * n * 0.25 <= pc.tolerance;
}`
    : `fn keepWhole(level : u32, index : u32, origin : vec2<i32>) -> bool {
  let range = s_Pyramid[index];
  return distance(targetPosition(u_Warp.forward, pc.sourceSize, pc.targetSize, origin, range.x),
                  targetPosition(u_Warp.forward, pc.sourceSize, pc.targetSize, origin, range.y)) <= pc.tolerance;
}`;
  return /* wgsl */ `
${collinear ? "" : warpBlock}
${adaptiveCommon}
@group(${g}) @binding(0) var<storage, read> s_Pyramid : array<${collinear ? "vec2<u32>" : "vec2<f32>"}>;
@group(${g}) @binding(1) var<storage, read_write> s_Level : array<u32>;
@group(${g}) @binding(2) var<storage, read_write> s_Cells : array<atomic<u32>>;
@group(${g + 1}) @binding(0) var<uniform> pc : AdaptiveGridConstants;

${keepWhole}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) tid : vec3<u32>) {
  let q = vec2<i32>(tid.xy);
  let cells = pc.sourceSize - 1;
  if (any(q >= cells)) { return; }

  var level = 0u;
  for (var l = pc.levels; l >= 1u; l--) {
    let c = q >> vec2<u32>(l);
    let size = levelSize(pc.sourceSize, l);
    if (any(c >= size)) { continue; } // the cell of this level reaches outside the image
    if (keepWhole(l, pc.levelOffset[l - 1u] + u32(c.y * size.x + c.x), c << vec2<u32>(l))) {
      level = l;
      break;
    }
  }
  s_Level[q.y * cells.x + q.x] = level;

  let origin = (q >> vec2<u32>(level)) << vec2<u32>(level);
  if (all(q == origin)) {
    let slot = atomicAdd(&s_Cells[1], 1u);
    atomicStore(&s_Cells[kCellListStart + slot], packCell(origin, level));
  }
}
`;
}

// hole_mask_alpha.slang
//
// Hole mask of the graphics-based warp (1 = hole), derived from the alpha channel of the warped
// image. The mesh warp has no payload buffer; its holes are the pixels not covered by a valid
// triangle, which alpha encodes.
//
// The threshold 0.5 separates both encodings. Depth-aware: valid [0, 0.5], invalid (0.5, 1],
// sky-guided hole -1. Non-depth-aware: valid 0, hole 1.
//
// WebGPU: r8unorm is not a storage-texture format in core WebGPU, so the mask is r32float;
// without push constants the size test uses the dimensions of t_Warped instead of texSize.
// Reference only; see the repository for the implementation.
export const holeMaskAlphaWgsl = /* wgsl */ `
@group(0) @binding(0) var t_Warped : texture_2d<f32>;
@group(0) @binding(1) var t_Mask : texture_storage_2d<r32float, write>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let size = textureDimensions(t_Warped);
  if (gid.x >= size.x || gid.y >= size.y) { return; }
  let alpha = textureLoad(t_Warped, vec2<i32>(gid.xy), 0).a;
  textureStore(t_Mask, gid.xy, vec4<f32>(select(0.0, 1.0, alpha > 0.5 || alpha < 0.0), 0.0, 0.0, 0.0));
}
`;

// ---------------------------------------------------------------------------------------------
// iterative_depth_common.slang
//
// Shared declarations of the iterative depth warping baseline (iterative_bounds_init,
// iterative_bounds_reduce, iterative_depth_search).
const iterativeCommon = /* wgsl */ `
// Push constants of the three stages. The motion-bounds pyramid is stored level after level in
// one buffer; each level halves the previous one, rounding up.
// WebGPU: no push constants; the stages bind this struct as the uniform buffer pc. Reference
// only; see the repository for the implementation.
struct IterativeConstants {
  sourceSize : vec2<i32>,
  targetSize : vec2<i32>,
  inputSize : vec2<i32>,     // reduce step: finer level
  outputSize : vec2<i32>,    // reduce step: coarser level
  inputOffset : u32,
  outputOffset : u32,
  levels : u32,              // number of pyramid levels
  lastOffset : u32,          // offset of the 1x1 level
  seeds : u32,               // searches per target pixel
  iterations : u32,          // maximum updates per search
  convergence : f32,         // accepted residual in target pixels
  pad : u32,
};

// Motion bounds are axis-aligned boxes (min.xy, max.xy).
fn validBounds(b : vec4<f32>) -> bool { return all(b.xy <= b.zw); }
fn emptyBounds() -> vec4<f32> { return vec4<f32>(1e30, 1e30, -1e30, -1e30); }
fn unionBounds(a : vec4<f32>, b : vec4<f32>) -> vec4<f32> { return vec4<f32>(min(a.xy, b.xy), max(a.zw, b.zw)); }

// WebGPU: WGSL has no isfinite(), so all(isfinite(v)) of the original tests the exponent bits.
// Reference only; see the repository for the implementation.
fn isFinite3(v : vec3<f32>) -> bool {
  let e = bitcast<vec3<u32>>(v) & vec3<u32>(0x7f800000u);
  return all(e != vec3<u32>(0x7f800000u));
}

// Motion of a source pixel under the forward projection F, as (target - source).xy in
// source-pixel units, and its target depth in z. The target position is expressed in the
// source's pixel grid, also when the two resolutions differ. The sky is warped as a surface on
// the far plane and keeps depth 1. A point with w <= 1e-8 has no target position and returns
// depth 2, which callers reject.
fn projectedMotion(F : mat4x4<f32>, pixel : vec2<i32>, depth : f32, size : vec2<i32>) -> vec3<f32> {
  let uv = (vec2<f32>(pixel) + 0.5) / vec2<f32>(size);
  var p = F * vec4<f32>(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, min(depth, 1.0), 1.0);
  if (p.w <= 1e-8) { return vec3<f32>(0.0, 0.0, 2.0); }
  p /= p.w;
  let targetUV = vec2<f32>(0.5 * (p.x + 1.0), 0.5 * (1.0 - p.y));
  return vec3<f32>((targetUV - uv) * vec2<f32>(size), select(p.z, 1.0, depth >= 1.0));
}
`;

// iterative_bounds_init.slang
//
// Iterative depth warping baseline, stage 1 of 3: level 0 of the motion-bounds pyramid.
//
// Each source pixel stores the motion to its target position as a degenerate bounding box
// (min.xy, max.xy) in source-pixel units. Pixels that do not project to a depth in [0, 1] store
// an empty box.
export const iterativeInitWgsl = /* wgsl */ `
${warpBlock}
${iterativeCommon}
@group(1) @binding(0) var t_Depth : texture_depth_2d;
@group(1) @binding(1) var<storage, read_write> s_Bounds : array<vec4<f32>>;
@group(2) @binding(0) var<uniform> pc : IterativeConstants;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) tid : vec3<u32>) {
  let q = vec2<i32>(tid.xy);
  if (any(q >= pc.sourceSize)) { return; }
  let s = projectedMotion(u_Warp.forward, q, textureLoad(t_Depth, q, 0), pc.sourceSize);
  s_Bounds[q.y * pc.sourceSize.x + q.x] = select(emptyBounds(), vec4<f32>(s.xy, s.xy), s.z >= 0.0 && s.z <= 1.0 && isFinite3(s));
}
`;

// iterative_bounds_reduce.slang
//
// Iterative depth warping baseline, stage 2 of 3: one level of the min-max motion pyramid.
//
// Each output entry is the union of the 2x2 bounding boxes of the level below. All levels live
// in one buffer; inputOffset and outputOffset address the two levels of this step.
export const iterativeReduceWgsl = /* wgsl */ `
${iterativeCommon}
@group(0) @binding(0) var<storage, read_write> s_Bounds : array<vec4<f32>>;
@group(0) @binding(1) var<uniform> pc : IterativeConstants;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) tid : vec3<u32>) {
  let q = vec2<i32>(tid.xy);
  if (any(q >= pc.outputSize)) { return; }
  var b = emptyBounds();
  for (var y = 0; y < 2; y++) {
    for (var x = 0; x < 2; x++) {
      let c = q * 2 + vec2<i32>(x, y);
      if (all(c < pc.inputSize)) { b = unionBounds(b, s_Bounds[pc.inputOffset + u32(c.y * pc.inputSize.x + c.x)]); }
    }
  }
  s_Bounds[pc.outputOffset + u32(q.y * pc.outputSize.x + q.x)] = b;
}
`;

// iterative_depth_search.slang
//
// Iterative depth warping baseline, stage 3 of 3: per-pixel depth search (supplementary Sec. 4).
//
// Fixed-point inversion of the forward mapping after Bowles et al., "Iterative image warping",
// Computer Graphics Forum 31(2), 2012, with the bounded search of Lee, Kim, Eisemann,
// "Iterative depth warping", ACM Transactions on Graphics 37(5), 2018. Neither publication comes
// with source code; motionBound, the bound tightening and the search follow the pseudocode of
// Lee et al. (their Figs. 5 and 4). This variant uses one source depth layer and axis-aligned
// search bounds, and it differs from that pseudocode in one point: a pixel at depth 1 is the sky
// here, which is part of the image, so it is searched as a surface on the far plane instead of
// ending the search.
//
// For a target pixel p the source position q with q + motion(q) = p is searched from several
// seeds inside the motion bound. The nearest converged depth is written as a valid payload;
// pixels without a converged search stay holes (0xFFFFFFFF). The payload has the layout of the
// forward pass, so scanline depth filling and the backward pass follow unchanged. Motion and
// depth are point-sampled. Positions and motion are in source-pixel units.
export const iterativeSearchWgsl = /* wgsl */ `
${warpBlock}
${iterativeCommon}
@group(1) @binding(0) var t_Depth : texture_depth_2d;
@group(1) @binding(1) var<storage, read> s_Bounds : array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> s_Payload : array<u32>;
// Debug view, not in the original: the fixed-point steps the seed that gave the pixel its depth
// needed to converge, with bit 31 set where no seed converged (a hole).
@group(1) @binding(3) var<storage, read_write> s_Iterations : array<u32>;
@group(2) @binding(0) var<uniform> pc : IterativeConstants;

// Union of the motion bounds over a source rectangle (min.xy, max.xy), read from the pyramid.
fn motionBound(box : vec4<f32>) -> vec4<f32> {
  // At level ceil(log2(side)) the entries at the four corners cover the rectangle.
  let side = max(1.0, max(box.z - box.x, box.w - box.y));
  let level = min(u32(ceil(log2(side))), pc.levels - 1u);
  var size = pc.sourceSize;
  var offset = 0u;
  for (var l = 0u; l < level; l++) {
    offset += u32(size.x * size.y);
    size = (size + 1) / 2;
  }
  let scale = f32(1u << level);
  var b = emptyBounds();
  for (var i = 0; i < 4; i++) {
    let p = vec2<f32>(select(box.x, box.z, (i & 1) != 0), select(box.y, box.w, (i & 2) != 0));
    let c = clamp(vec2<i32>(floor(p / scale)), vec2<i32>(0), size - 1);
    b = unionBounds(b, s_Bounds[offset + u32(c.y * size.x + c.x)]);
  }
  return b;
}

// 32-bit integer hash for the seed jitter.
fn hashBits(xIn : u32) -> u32 {
  var x = xIn;
  x ^= x >> 16u; x *= 0x7feb352du; x ^= x >> 15u;
  x *= 0x846ca68bu; return x ^ (x >> 16u);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) tid : vec3<u32>) {
  let pixel = vec2<i32>(tid.xy);
  if (any(pixel >= pc.targetSize)) { return; }
  let index = u32(pixel.y * pc.targetSize.x + pixel.x);
  s_Payload[index] = 0xFFFFFFFFu;
  s_Iterations[index] = 0x80000000u;
  let p = (vec2<f32>(pixel) + 0.5) * vec2<f32>(pc.sourceSize) / vec2<f32>(pc.targetSize);
  // Start from the bound of the whole image (the 1x1 level) and tighten it three times: the
  // sources that can reach p lie in p - bound, and the motion bound of that rectangle replaces
  // the current one. A rectangle without valid motion keeps the bound before it.
  var bound = s_Bounds[pc.lastOffset];
  if (!validBounds(bound)) { return; }
  for (var step = 0u; step < 3u; step++) {
    let tighter = motionBound(vec4<f32>(p - bound.zw, p - bound.xy));
    if (!validBounds(tighter)) { break; }
    bound = tighter;
  }
  let range = bound.zw - bound.xy;
  // Stratified seeds over the bound: an nx x ny grid with one jittered seed per stratum. A
  // bound that varies along one axis only places all seeds along that axis.
  let horizontal = range.y <= 0.5;
  let vertical = !horizontal && range.x <= 0.5;
  let nx = select(select(min(8u, pc.seeds), 1u, vertical), pc.seeds, horizontal);
  let ny = (pc.seeds + nx - 1u) / nx;
  var bestDepth = 1.0;
  var converged = false;
  var steps = 0u; // of the seed whose depth is kept
  for (var seed = 0u; seed < pc.seeds; seed++) {
    let bits = hashBits(index ^ (seed * 0x9e3779b9u));
    let jitter = vec2<f32>(f32(bits & 65535u), f32(bits >> 16u)) / 65536.0;
    let f = (vec2<f32>(f32(seed % nx), f32(seed / nx)) + jitter) / vec2<f32>(f32(nx), f32(ny));
    var q = p - mix(bound.xy, bound.zw, f);
    // Fixed-point iteration q <- p - motion(q). It stops when q leaves the source or the
    // update is shorter than pc.convergence target pixels.
    for (var k = 0u; k < pc.iterations; k++) {
      if (any(q < vec2<f32>(0.0)) || any(q >= vec2<f32>(pc.sourceSize))) { break; }
      let samplePixel = vec2<i32>(floor(q));
      let s = projectedMotion(u_Warp.forward, samplePixel, textureLoad(t_Depth, samplePixel, 0), pc.sourceSize);
      if (s.z < 0.0 || s.z > 1.0 || !isFinite3(s)) { break; }
      let next = p - s.xy;
      let err = length((next - q) * vec2<f32>(pc.targetSize) / vec2<f32>(pc.sourceSize));
      if (err < pc.convergence) {
        if (!converged || s.z < bestDepth) { steps = k + 1u; }
        bestDepth = min(bestDepth, s.z);
        converged = true;
        break;
      }
      q = next;
    }
  }
  // f32(0x7FFFFFFF) rounds up to 2^31, so depth 1 needs the clamp to stay clear of the hole bit.
  if (converged) { s_Payload[index] = min(u32(round(clamp(bestDepth, 0.0, 1.0) * f32(0x7FFFFFFFu))), 0x7FFFFFFFu); }
  s_Iterations[index] = min(steps, 0x7FFFFFFFu) | select(0x80000000u, 0u, converged);
}
`;
