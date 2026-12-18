// Builds the web versions of the paper's scene profiles (source/app/include/scene_profile.hpp and
// source/app/src/stereo_pipeline.cpp of the public repository):
//
//   node scripts/build-scene.mjs sponza <public repository>        -> public/scenes/sponza-tree/
//     Intel Sponza with the Intel Sponza cypress at translate (-5, 0, 0), scale 0.65, and the
//     Ehrengrab Johannes Benk sculpture at translate (6, 0, 0), rotate 90 degrees about Y
//     ("intel-sponza-tree", the profile of the paper's Sponza figures). The cypress draws carry
//     group "tree", so that the demo can hide it ("intel-sponza-study").
//   node scripts/build-scene.mjs bistro <public repository> <BistroExterior.fbx>
//                                                                  -> public/scenes/bistro/
//     The ORCA Amazon Lumberyard Bistro exterior (v5.2 FBX) at translate (7, -1, 0), scale 0.8
//     ("bistro"), read as fbx_loader.cpp reads it.
//
// Options: --ratio r (triangle ratio kept by the simplifier), --base-size, --normal-size,
// --statue-ratio, --statue-size, --tree-ratio, --tree-size, --error, --free-borders, --out <folder>.
//
// The meshes are simplified with meshoptimizer, flattened to world space, quantized and written
// as one gzip-compressed vertex/index blob with a draw per material. Textures are resized and
// converted to WebP.

import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import sharp from "sharp";
import { MeshoptSimplifier } from "meshoptimizer";
import { parseFbx, child, childrenNamed, props70 } from "./lib/fbx.mjs";
import { decodeDds } from "./lib/dds.mjs";

const args = process.argv.slice(2);
const [SCENE, repo, fbxPath] = args;
if (!["sponza", "bistro"].includes(SCENE) || !repo || (SCENE === "bistro" && !fbxPath)) {
  console.error("usage: node scripts/build-scene.mjs sponza <public repository> [options]\n" +
                "       node scripts/build-scene.mjs bistro <public repository> <BistroExterior.fbx> [options]");
  process.exit(1);
}
const opt = (name, def) => {
  const i = args.indexOf(name);
  return i >= 0 ? Number(args[i + 1]) : def;
};
const RATIO = opt("--ratio", SCENE === "sponza" ? 0.06 : 0.3);
const STATUE_RATIO = opt("--statue-ratio", 0.3);
// The cypress: about 2 million triangles, most of them alpha-tested leaf cards. The cards are
// separate quads whose locked borders keep them, so mainly the bark and branches are reduced.
const TREE_RATIO = opt("--tree-ratio", 0.15);
// --error: the simplification error the simplifier may reach, relative to the mesh extent; it
// stops before the triangle ratio once a further step would exceed it.
const ERROR = opt("--error", 0.02);
// --free-borders: let the simplifier move mesh borders too. It reaches far lower triangle counts on
// scenes of many small meshes (Intel Sponza), at the cost of small gaps along some seams.
const FREE_BORDERS = args.includes("--free-borders");
// The scanned sculpture tears where its borders move, so it keeps them locked either way.
let keepBorders = false;
const BASE_SIZE = opt("--base-size", SCENE === "sponza" ? 1024 : 512);
const NORMAL_SIZE = opt("--normal-size", SCENE === "sponza" ? 512 : 256);
const STATUE_SIZE = opt("--statue-size", 2048);
const TREE_SIZE = opt("--tree-size", 1024);
// --out: another output folder, such as the lighter scenes phones load (npm run build:phone).
const OUT = path.resolve(args.includes("--out") ? args[args.indexOf("--out") + 1] : SCENE === "sponza" ? "public/scenes/sponza-tree" : "public/scenes/bistro");

// ---- matrices (column-major) ----
const mul = (a, b) => {
  const o = new Array(16).fill(0);
  for (let c = 0; c < 4; ++c) for (let r = 0; r < 4; ++r) for (let k = 0; k < 4; ++k) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
};
const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const translate = ([x, y, z]) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1];
const scale = ([x, y, z]) => [x, 0, 0, 0, 0, y, 0, 0, 0, 0, z, 0, 0, 0, 0, 1];
const rotX = (d) => { const a = (d * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a); return [1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]; };
const rotY = (d) => { const a = (d * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a); return [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]; };
const rotZ = (d) => { const a = (d * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a); return [c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]; };
function invert(m) {
  const inv = new Array(16);
  inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
  inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
  inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
  inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
  inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
  inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
  inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
  inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
  inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
  inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
  inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
  inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
  inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
  inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
  inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
  inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
  const det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
  return inv.map((v) => v / det);
}
const det3 = (m) => m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2]);
function trs(n) {
  if (n.matrix) return n.matrix;
  const [tx, ty, tz] = n.translation ?? [0, 0, 0];
  const [x, y, z, w] = n.rotation ?? [0, 0, 0, 1];
  const [sx, sy, sz] = n.scale ?? [1, 1, 1];
  return [
    (1 - 2 * (y * y + z * z)) * sx, 2 * (x * y + z * w) * sx, 2 * (x * z - y * w) * sx, 0,
    2 * (x * y - z * w) * sy, (1 - 2 * (x * x + z * z)) * sy, 2 * (y * z + x * w) * sy, 0,
    2 * (x * z + y * w) * sz, 2 * (y * z - x * w) * sz, (1 - 2 * (x * x + y * y)) * sz, 0,
    tx, ty, tz, 1,
  ];
}
// Normal matrix: inverse transpose of the upper 3x3.
function normalXform(m) {
  const a = [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]]; // row-major 3x3
  const det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6]);
  const inv = [
    (a[4] * a[8] - a[5] * a[7]) / det, (a[2] * a[7] - a[1] * a[8]) / det, (a[1] * a[5] - a[2] * a[4]) / det,
    (a[5] * a[6] - a[3] * a[8]) / det, (a[0] * a[8] - a[2] * a[6]) / det, (a[2] * a[3] - a[0] * a[5]) / det,
    (a[3] * a[7] - a[4] * a[6]) / det, (a[1] * a[6] - a[0] * a[7]) / det, (a[0] * a[4] - a[1] * a[3]) / det,
  ];
  return (n) => [
    inv[0] * n[0] + inv[3] * n[1] + inv[6] * n[2],
    inv[1] * n[0] + inv[4] * n[1] + inv[7] * n[2],
    inv[2] * n[0] + inv[5] * n[1] + inv[8] * n[2],
  ];
}

// ---- scene assembly ----
const materials = []; // MaterialDesc of src/webgpu/gltfScene.ts
const batches = []; // per material: { positions, normals, uvs, colors, indices, vertexCount }
const textureJobs = new Map(); // source path -> { out, size, kind }
let srcTris = 0, dstTris = 0;
function addTexture(src, out, size, kind) {
  const prev = textureJobs.get(src);
  textureJobs.set(src, { out, size: Math.max(size, prev?.size ?? 0), kind: prev?.kind ?? kind });
}

// Draw group of the materials added next; the demo can hide a group ("tree").
let group = null;
function addMaterial(m) {
  materials.push(group ? { ...m, group } : m);
  batches.push({ positions: [], normals: [], uvs: [], colors: [], indices: [], vertexCount: 0 });
  return materials.length - 1;
}

// Simplifies one indexed primitive in object space and appends it to the batch of its material
// in world space. pos/nrm: 3 floats per vertex, uv: 2, col: 4 or null.
function addPrimitive(material, world, pos, nrm, uv, col, indices, ratio) {
  const count = pos.length / 3;
  srcTris += indices.length / 3;
  // Simplify in object space, preserving borders so that seams between meshes stay closed.
  const target = Math.max(3, Math.floor((indices.length * ratio) / 3) * 3);
  if (target < indices.length) {
    const attr = new Float32Array(count * 5);
    for (let i = 0; i < count; ++i) {
      if (nrm) { attr[i * 5] = nrm[i * 3]; attr[i * 5 + 1] = nrm[i * 3 + 1]; attr[i * 5 + 2] = nrm[i * 3 + 2]; }
      if (uv) { attr[i * 5 + 3] = uv[i * 2]; attr[i * 5 + 4] = uv[i * 2 + 1]; }
    }
    const [simplified] = MeshoptSimplifier.simplifyWithAttributes(
      indices, pos, 3, attr, 5, [0.5, 0.5, 0.5, 1, 1], null, target, ERROR, FREE_BORDERS && !keepBorders ? [] : ["LockBorder"]);
    if (simplified.length >= 3) indices = simplified;
  }
  dstTris += indices.length / 3;
  // A mirroring transform reverses the winding (fbx_loader.cpp swaps two corners).
  if (det3(world) < 0) {
    indices = Uint32Array.from(indices);
    for (let t = 0; t < indices.length; t += 3) { const s = indices[t + 1]; indices[t + 1] = indices[t + 2]; indices[t + 2] = s; }
  }
  const nx = normalXform(world);
  const remap = new Int32Array(count).fill(-1);
  const b = batches[material];
  for (let k = 0; k < indices.length; ++k) {
    const v = indices[k];
    if (remap[v] < 0) {
      remap[v] = b.vertexCount++;
      const p = [pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]];
      b.positions.push(
        world[0] * p[0] + world[4] * p[1] + world[8] * p[2] + world[12],
        world[1] * p[0] + world[5] * p[1] + world[9] * p[2] + world[13],
        world[2] * p[0] + world[6] * p[1] + world[10] * p[2] + world[14]);
      const n = nrm ? nx([nrm[v * 3], nrm[v * 3 + 1], nrm[v * 3 + 2]]) : [0, 1, 0];
      const l = Math.hypot(n[0], n[1], n[2]) || 1;
      b.normals.push(n[0] / l, n[1] / l, n[2] / l);
      b.uvs.push(uv ? uv[v * 2] : 0, uv ? uv[v * 2 + 1] : 0);
      if (col) b.colors.push(col[v * 4], col[v * 4 + 1], col[v * 4 + 2], col[v * 4 + 3]);
      else b.colors.push(1, 1, 1, 1);
    }
    b.indices.push(remap[v]);
  }
}

// ---- glTF (Sponza, sculpture) ----
const COMPONENTS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
function readAccessor(g, bin, index) {
  const acc = g.accessors[index];
  const view = g.bufferViews[acc.bufferView];
  const n = COMPONENTS[acc.type];
  const ctor = { 5126: Float32Array, 5125: Uint32Array, 5123: Uint16Array, 5121: Uint8Array }[acc.componentType];
  const stride = view.byteStride ?? n * ctor.BYTES_PER_ELEMENT;
  const base = (view.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  const out = new Float32Array(acc.count * n);
  const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
  const get = { 5126: (o) => dv.getFloat32(o, true), 5125: (o) => dv.getUint32(o, true), 5123: (o) => dv.getUint16(o, true), 5121: (o) => dv.getUint8(o) }[acc.componentType];
  const norm = acc.normalized ? { 5123: 65535, 5121: 255 }[acc.componentType] ?? 1 : 1;
  for (let i = 0; i < acc.count; ++i)
    for (let k = 0; k < n; ++k) out[i * n + k] = get(base + i * stride + k * ctor.BYTES_PER_ELEMENT) / norm;
  return { data: out, n, count: acc.count };
}

function addGltf(dir, rootTransform, ratio, texSize) {
  const g = JSON.parse(fs.readFileSync(path.join(dir, "scene.gltf"), "utf8"));
  const bin = fs.readFileSync(path.join(dir, g.buffers[0].uri));
  const tex = (info, kind, size) => {
    if (!info) return null;
    const img = g.images[g.textures[info.index].source];
    const src = path.join(dir, decodeURIComponent(img.uri));
    const name = `${path.basename(dir)}_${path.basename(img.uri, path.extname(img.uri))}`.replace(/[^A-Za-z0-9_-]/g, "_");
    const out = `textures/${name}.webp`;
    addTexture(src, out, size, kind);
    return out;
  };
  const matIndex = (g.materials ?? []).map((m) => {
    const pbr = m.pbrMetallicRoughness ?? {};
    return addMaterial({
      name: m.name ?? "",
      baseColor: tex(pbr.baseColorTexture, "color", texSize),
      baseColorFactor: pbr.baseColorFactor ?? [1, 1, 1, 1],
      normal: tex(m.normalTexture, "normal", Math.min(NORMAL_SIZE, texSize)),
      // glTF packing: roughness in G, metallic in B (gbuffer.slang reads the same channels).
      metallicRoughness: tex(pbr.metallicRoughnessTexture, "data", Math.min(NORMAL_SIZE, texSize)),
      metallicFactor: pbr.metallicFactor ?? 1,
      roughnessFactor: pbr.roughnessFactor ?? 1,
      // Blended materials are drawn as alpha-tested: the warp needs one depth per pixel.
      alphaCutoff: m.alphaMode === "MASK" ? (m.alphaCutoff ?? 0.5) : m.alphaMode === "BLEND" ? 0.5 : 0,
      doubleSided: !!m.doubleSided,
      emissive: (m.emissiveFactor ?? [0, 0, 0]).map((v) => v * (m.extensions?.KHR_materials_emissive_strength?.emissiveStrength ?? 1)),
      emissiveTexture: null,
    });
  });
  const before = srcTris, beforeDst = dstTris;
  const visit = (nodeIndex, parent) => {
    const node = g.nodes[nodeIndex];
    const world = mul(parent, trs(node));
    if (node.mesh !== undefined) {
      for (const prim of g.meshes[node.mesh].primitives) {
        const pos = readAccessor(g, bin, prim.attributes.POSITION);
        const nrm = prim.attributes.NORMAL !== undefined ? readAccessor(g, bin, prim.attributes.NORMAL) : null;
        const uv = prim.attributes.TEXCOORD_0 !== undefined ? readAccessor(g, bin, prim.attributes.TEXCOORD_0) : null;
        let col = prim.attributes.COLOR_0 !== undefined ? readAccessor(g, bin, prim.attributes.COLOR_0) : null;
        let colData = null;
        if (col) {
          colData = new Float32Array(col.count * 4);
          for (let i = 0; i < col.count; ++i)
            for (let k = 0; k < 4; ++k) colData[i * 4 + k] = k < col.n ? col.data[i * col.n + k] : 1;
        }
        const indices = Uint32Array.from(readAccessor(g, bin, prim.indices).data);
        addPrimitive(matIndex[prim.material ?? 0], world, pos.data, nrm?.data ?? null, uv?.data ?? null, colData, indices, ratio);
      }
    }
    for (const c of node.children ?? []) visit(c, world);
  };
  for (const root of g.scenes[g.scene ?? 0].nodes) visit(root, rootTransform);
  console.log(`${path.basename(dir)}: ${srcTris - before} -> ${dstTris - beforeDst} triangles`);
}

// ---- FBX (ORCA Bistro), following fbx_loader.cpp ----
function fbxName(node) {
  return String(node.props[1]).split("\x00")[0];
}
// FBX local transform: T * Roff * Rp * Rpre * R * Rpost^-1 * Rp^-1 * Soff * Sp * S * Sp^-1,
// Euler angles in degrees applied in X, Y, Z order.
function fbxLocal(p) {
  const v = (k, d) => (p[k] ? p[k].slice(0, 3).map(Number) : d);
  const euler = ([x, y, z]) => mul(rotZ(z), mul(rotY(y), rotX(x)));
  if (p.RotationOrder && Number(p.RotationOrder[0]) !== 0) throw new Error("unsupported rotation order");
  const Rp = translate(v("RotationPivot", [0, 0, 0])), Sp = translate(v("ScalingPivot", [0, 0, 0]));
  const parts = [
    translate(v("Lcl Translation", [0, 0, 0])), translate(v("RotationOffset", [0, 0, 0])), Rp,
    euler(v("PreRotation", [0, 0, 0])), euler(v("Lcl Rotation", [0, 0, 0])), invert(euler(v("PostRotation", [0, 0, 0]))),
    invert(Rp), translate(v("ScalingOffset", [0, 0, 0])), Sp, scale(v("Lcl Scaling", [1, 1, 1])), invert(Sp),
  ];
  return parts.reduce((a, b) => mul(a, b), I);
}
function fbxGeometric(p) {
  const v = (k, d) => (p[k] ? p[k].slice(0, 3).map(Number) : d);
  const [x, y, z] = v("GeometricRotation", [0, 0, 0]);
  return mul(translate(v("GeometricTranslation", [0, 0, 0])), mul(mul(rotZ(z), mul(rotY(y), rotX(x))), scale(v("GeometricScaling", [1, 1, 1]))));
}

function addFbx(file, profileTransform, ratio, texDir) {
  const root = parseFbx(fs.readFileSync(file));
  const unitScale = Number(props70(root.find((n) => n.name === "GlobalSettings")).UnitScaleFactor?.[0] ?? 1) * 0.01;
  const objects = root.find((n) => n.name === "Objects").children;
  const byId = new Map(objects.map((o) => [String(o.props[0]), o]));
  const parentOf = new Map(); // model id -> parent model id
  const geometryOf = new Map(); // model id -> geometry node
  const materialsOf = new Map(); // model id -> [material node]
  const texturesOf = new Map(); // material id -> { property: texture node }
  for (const c of root.find((n) => n.name === "Connections").children) {
    const [kind, srcId, dstId, prop] = [c.props[0], String(c.props[1]), String(c.props[2]), c.props[3]];
    const src = byId.get(srcId), dst = byId.get(dstId);
    if (!src || !dst) continue;
    if (kind === "OO" && src.name === "Model" && dst.name === "Model") parentOf.set(srcId, dstId);
    else if (kind === "OO" && src.name === "Geometry" && dst.name === "Model") geometryOf.set(dstId, src);
    else if (kind === "OO" && src.name === "Material" && dst.name === "Model") {
      if (!materialsOf.has(dstId)) materialsOf.set(dstId, []);
      materialsOf.get(dstId).push(src);
    } else if (kind === "OP" && src.name === "Texture" && dst.name === "Material") {
      if (!texturesOf.has(dstId)) texturesOf.set(dstId, {});
      texturesOf.get(dstId)[prop] = src;
    }
  }
  const globalCache = new Map();
  const globalOf = (id) => {
    if (globalCache.has(id)) return globalCache.get(id);
    const local = fbxLocal(props70(byId.get(id)));
    const parent = parentOf.get(id);
    const m = parent ? mul(globalOf(parent), local) : local;
    globalCache.set(id, m);
    return m;
  };

  const tex = (node, kind, size) => {
    if (!node) return null;
    const rel = String(child(node, "RelativeFilename")?.props[0] ?? child(node, "FileName").props[0]).replace(/\\/g, "/");
    const src = path.join(texDir, path.basename(rel));
    const out = `textures/${path.basename(rel, path.extname(rel)).replace(/[^A-Za-z0-9_-]/g, "_")}.webp`;
    addTexture(src, out, size, kind);
    return out;
  };
  const materialIndex = new Map();
  const material = (node) => {
    if (!node) {
      if (!materialIndex.has(null)) materialIndex.set(null, addMaterial({ name: "default", baseColor: null, baseColorFactor: [1, 1, 1, 1], normal: null, metallicRoughness: null, metallicFactor: 0, roughnessFactor: 1, alphaCutoff: 0, doubleSided: false, emissive: [0, 0, 0], emissiveTexture: null }));
      return materialIndex.get(null);
    }
    const id = String(node.props[0]);
    if (materialIndex.has(id)) return materialIndex.get(id);
    const p = props70(node);
    const t = texturesOf.get(id) ?? {};
    const diffuse = (p.DiffuseColor ?? [1, 1, 1]).map(Number);
    const emissiveColor = (p.EmissiveColor ?? [0, 0, 0]).map(Number);
    const emissionFactor = Number(p.EmissiveFactor?.[0] ?? 0);
    const name = fbxName(node);
    const baseColor = tex(t.DiffuseColor, "color", BASE_SIZE);
    const mr = tex(t.SpecularColor, "data", NORMAL_SIZE);
    const emissiveTexture = tex(t.EmissiveColor, "color", NORMAL_SIZE);
    const index = addMaterial({
      name,
      baseColor,
      baseColorFactor: [...diffuse, 1],
      normal: tex(t.NormalMap, "normal", NORMAL_SIZE),
      // ORCA "Specular": occlusion (unused), roughness, metalness - the glTF channel layout.
      metallicRoughness: mr,
      metallicFactor: mr ? 1 : 0,
      roughnessFactor: 1,
      // ORCA stores opacity in base-color alpha, including leaf cutouts: alpha-masked.
      alphaCutoff: baseColor ? 0.5 : 0,
      doubleSided: name.endsWith(".DoubleSided"),
      emissive: emissiveTexture ? [1, 1, 1] : emissiveColor.map((c) => c * emissionFactor),
      emissiveTexture,
    });
    materialIndex.set(id, index);
    return index;
  };

  for (const [modelId, geom] of geometryOf) {
    const model = byId.get(modelId);
    const world = mul(profileTransform, mul(scale([unitScale, unitScale, unitScale]), mul(globalOf(modelId), fbxGeometric(props70(model)))));
    const verts = child(geom, "Vertices").props[0];
    const polyIndex = child(geom, "PolygonVertexIndex").props[0];
    const normalLayer = child(geom, "LayerElementNormal");
    const uvLayer = childrenNamed(geom, "LayerElementUV")[0];
    const matLayer = child(geom, "LayerElementMaterial");
    const layerValue = (layer, dataName, indexName, comps, corner, vertex, polygon) => {
      const mapping = child(layer, "MappingInformationType").props[0];
      const reference = child(layer, "ReferenceInformationType").props[0];
      const data = child(layer, dataName).props[0];
      let i = mapping === "ByPolygonVertex" ? corner : mapping === "ByVertice" || mapping === "ByVertex" ? vertex : mapping === "ByPolygon" ? polygon : 0;
      if (reference === "IndexToDirect") i = child(layer, indexName).props[0][i];
      const out = [];
      for (let k = 0; k < comps; ++k) out.push(data[i * comps + k]);
      return out;
    };
    const mats = materialsOf.get(modelId) ?? [];
    const matMapping = matLayer ? child(matLayer, "MappingInformationType").props[0] : "AllSame";
    const matIndices = matLayer ? child(matLayer, "Materials").props[0] : null;
    // Corners grouped by material partition; vertices deduplicated by position, normal and UV.
    const parts = new Map();
    let polygon = 0, start = 0;
    for (let c = 0; c < polyIndex.length; ++c) {
      if (polyIndex[c] >= 0) continue;
      const n = c - start + 1;
      if (n < 3 || n > 4) throw new Error(`${fbxName(model)}: polygon with ${n} corners`);
      const slot = matIndices ? (matMapping === "AllSame" ? matIndices[0] : matIndices[polygon]) : 0;
      if (!parts.has(slot)) parts.set(slot, { keys: new Map(), pos: [], nrm: [], uv: [], idx: [] });
      const part = parts.get(slot);
      const corner = (cc) => {
        const vtx = polyIndex[cc] < 0 ? ~polyIndex[cc] : polyIndex[cc];
        const nn = layerValue(normalLayer, "Normals", "NormalsIndex", 3, cc, vtx, polygon);
        const uu = uvLayer ? layerValue(uvLayer, "UV", "UVIndex", 2, cc, vtx, polygon) : [0, 0];
        const key = `${vtx}|${nn.join(",")}|${uu.join(",")}`;
        let id = part.keys.get(key);
        if (id === undefined) {
          id = part.pos.length / 3;
          part.keys.set(key, id);
          part.pos.push(verts[vtx * 3], verts[vtx * 3 + 1], verts[vtx * 3 + 2]);
          part.nrm.push(...nn);
          part.uv.push(uu[0], 1 - uu[1]); // flipTexCoordY
        }
        return id;
      };
      // ofbx::triangulate: a fan from the first corner.
      for (let t = 0; t < n - 2; ++t) part.idx.push(corner(start), corner(start + t + 1), corner(start + t + 2));
      start = c + 1;
      polygon++;
    }
    for (const [slot, part] of parts) {
      addPrimitive(material(mats[slot] ?? null), world, Float32Array.from(part.pos), Float32Array.from(part.nrm),
        Float32Array.from(part.uv), null, Uint32Array.from(part.idx), ratio);
    }
  }
  console.log(`${path.basename(file)}: ${srcTris} -> ${dstTris} triangles, ${materials.length} materials`);
}

await MeshoptSimplifier.ready;
let manifestProfile;
let tracks;
if (SCENE === "sponza") {
  const models = path.join(repo, "assets/models");
  addGltf(path.join(models, "Intel_Sponza"), I, RATIO, BASE_SIZE);
  // The cypress is scaled to fit the atrium and placed on the left (stereo_pipeline.cpp).
  group = "tree";
  addGltf(path.join(models, "Intel_Sponza_Tree"), mul(translate([-5, 0, 0]), scale([0.65, 0.65, 0.65])), TREE_RATIO, TREE_SIZE);
  group = null;
  keepBorders = true;
  addGltf(path.join(models, "Ehrengrab_Johannes_Benk"), mul(translate([6, 0, 0]), rotY(90)), STATUE_RATIO, STATUE_SIZE);
  keepBorders = false;
  manifestProfile = {
    source: "Intel Sponza (Intel Sample Library, CC BY 4.0) with Ehrengrab Johannes Benk by noe-3d.at (CC0) and the Intel Sponza cypress (Intel Sample Library, CC BY 4.0), arranged as the intel-sponza-tree profile",
    camera: { eye: [6.885, 1.394, 0.155], target: [3.98, 1.21, -0.58], fovYDeg: 70 },
    sunDirection: [0.09, -0.9, 0.0],
  };
  // The paper's fly-through of the hall, played by the demo.
  tracks = ["intel_sponza_hall.track"];
} else {
  addFbx(fbxPath, mul(translate([7, -1, 0]), scale([0.8, 0.8, 0.8])), RATIO, path.join(path.dirname(fbxPath), "Textures"));
  manifestProfile = {
    source: "Amazon Lumberyard Bistro exterior (NVIDIA ORCA, CC BY 4.0), arranged as the bistro profile",
    camera: { eye: [-1.0, 0.6, 8.0], target: [-6.0, 0.6, -0.66], fovYDeg: 70 },
    sunDirection: [0.09, -0.9, 0.0],
    // scene_profile.hpp: wider shadow camera, no area lights; the Bistro views use --sky --env-map.
    profile: { shadow: { left: -50, right: 50, bottom: -50, top: 50, lightDistance: 30 }, areaLights: "none", sky: true },
  };
  tracks = ["bistro_plaza_v1.track"];
}

// ---- quantize and pack ----
// Vertex (24 bytes): position unorm16x4 (w unused), octahedral normal snorm16x2,
// uv float32x2, color unorm8x4.
let min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
for (const b of batches)
  for (let i = 0; i < b.positions.length; i += 3)
    for (let k = 0; k < 3; ++k) { min[k] = Math.min(min[k], b.positions[i + k]); max[k] = Math.max(max[k], b.positions[i + k]); }
const ext = max.map((v, k) => Math.max(v - min[k], 1e-6));

const totalVerts = batches.reduce((a, b) => a + b.vertexCount, 0);
const totalIdx = batches.reduce((a, b) => a + b.indices.length, 0);
const vbuf = Buffer.alloc(totalVerts * 24);
const ibuf = Buffer.alloc(totalIdx * 4);
const draws = [];
let vOff = 0, iOff = 0;
const oct = (n) => {
  const l1 = Math.abs(n[0]) + Math.abs(n[1]) + Math.abs(n[2]);
  let x = n[0] / l1, y = n[1] / l1;
  if (n[2] < 0) { const ox = x; x = (1 - Math.abs(y)) * Math.sign(ox || 1); y = (1 - Math.abs(ox)) * Math.sign(y || 1); }
  return [Math.round(x * 32767), Math.round(y * 32767)];
};
batches.forEach((b, m) => {
  if (!b.indices.length) return;
  for (let i = 0; i < b.vertexCount; ++i) {
    const o = (vOff + i) * 24;
    for (let k = 0; k < 3; ++k) vbuf.writeUInt16LE(Math.round(((b.positions[i * 3 + k] - min[k]) / ext[k]) * 65535), o + k * 2);
    vbuf.writeUInt16LE(0, o + 6);
    const [ox, oy] = oct([b.normals[i * 3], b.normals[i * 3 + 1], b.normals[i * 3 + 2]]);
    vbuf.writeInt16LE(ox, o + 8);
    vbuf.writeInt16LE(oy, o + 10);
    vbuf.writeFloatLE(b.uvs[i * 2], o + 12);
    vbuf.writeFloatLE(b.uvs[i * 2 + 1], o + 16);
    for (let k = 0; k < 4; ++k) vbuf.writeUInt8(Math.round(Math.min(1, Math.max(0, b.colors[i * 4 + k])) * 255), o + 20 + k);
  }
  for (let k = 0; k < b.indices.length; ++k) ibuf.writeUInt32LE(b.indices[k] + vOff, (iOff + k) * 4);
  draws.push({ material: m, firstIndex: iOff, indexCount: b.indices.length, ...(materials[m].group ? { group: materials[m].group } : {}) });
  vOff += b.vertexCount;
  iOff += b.indices.length;
});

fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(path.join(OUT, "textures"), { recursive: true });
const geometry = zlib.gzipSync(Buffer.concat([vbuf, ibuf]), { level: 9 });
fs.writeFileSync(path.join(OUT, "geometry.bin.gz"), geometry);

// ---- textures ----
// Materials that share a texture at different sizes keep the largest.
let texBytes = 0;
for (const [src, job] of textureJobs) {
  let img;
  if (path.extname(src).toLowerCase() === ".dds") {
    const dds = decodeDds(fs.readFileSync(src));
    if (dds.fourCC === "ATI2") {
      // Two-channel (BC5) normal map: z reconstructed on the positive hemisphere, as
      // normal_mapping.slang decodeNormalMap does for these maps.
      for (let i = 0; i < dds.data.length; i += 4) {
        const x = dds.data[i] / 127.5 - 1, y = dds.data[i + 1] / 127.5 - 1;
        dds.data[i + 2] = Math.round((Math.sqrt(Math.max(0, 1 - x * x - y * y)) * 0.5 + 0.5) * 255);
        dds.data[i + 3] = 255;
      }
    }
    img = sharp(Buffer.from(dds.data.buffer), { raw: { width: dds.width, height: dds.height, channels: 4 } });
    const size = Math.min(job.size, Math.max(dds.width, dds.height));
    img = img.resize(size, size, { fit: "fill", kernel: "lanczos3" });
  } else {
    img = sharp(src).resize(job.size, job.size, { fit: "fill", kernel: "lanczos3" });
  }
  const data = await img.webp({ quality: job.kind === "color" ? 85 : 90, alphaQuality: 90, effort: 5 }).toBuffer();
  fs.writeFileSync(path.join(OUT, job.out), data);
  texBytes += data.length;
}

const manifest = {
  ...manifestProfile,
  vertexCount: totalVerts,
  indexCount: totalIdx,
  vertexBytes: vbuf.length,
  boundsMin: min,
  boundsExtent: ext,
  draws,
  materials,
};
fs.writeFileSync(path.join(OUT, "scene.json"), JSON.stringify(manifest, null, 1));
// LTC lookup tables of Heitz et al. 2016: 64 x 64 RGBA16F, DDS header (128 bytes) stripped.
for (const name of ["ltc_1", "ltc_2"]) {
  const dds = fs.readFileSync(path.join(repo, `assets/textures/${name}.dds`));
  fs.writeFileSync(path.join(OUT, `${name}.rgba16f`), dds.subarray(128, 128 + 64 * 64 * 8));
}
for (const t of tracks) fs.copyFileSync(path.join(repo, "assets/camera_tracks", t), path.join(OUT, t));
console.log(`vertices ${totalVerts}, triangles ${totalIdx / 3}, geometry ${(geometry.length / 1e6).toFixed(1)} MB gz, textures ${textureJobs.size} files ${(texBytes / 1e6).toFixed(1)} MB`);
