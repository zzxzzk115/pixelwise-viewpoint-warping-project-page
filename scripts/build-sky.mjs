// Converts the paper's environment map (citrus_orchard_puresky_4k.hdr, Poly Haven, CC0; passed
// to the paper's renderer with --sky --env-map) for the web demo:
//
//   node scripts/build-sky.mjs <path to citrus_orchard_puresky_4k.hdr> [--downsample 2]
//
// The Radiance RGBE image is decoded, box-filtered by the downsample factor (2: 2048 x 1024; the
// sky is smooth) and stored as RGB9E5 texels (the shared-
// exponent HDR format WebGPU can sample), gzip-compressed. The direction of the sun, the
// brightest region of the map, is written to sky.json so that the procedural scene can light
// itself from the same direction. Output: public/scenes/sky/.

import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";

const src = process.argv[2];
if (!src) {
  console.error("usage: node scripts/build-sky.mjs <citrus_orchard_puresky_4k.hdr>");
  process.exit(1);
}
const di = process.argv.indexOf("--downsample");
const DOWN = di >= 0 ? Number(process.argv[di + 1]) : 2;
const OUT = path.resolve("public/scenes/sky");
const buf = fs.readFileSync(src);

// ---- Radiance header ----
let pos = 0;
const line = () => {
  const end = buf.indexOf(0x0a, pos);
  const s = buf.toString("latin1", pos, end);
  pos = end + 1;
  return s;
};
if (!line().startsWith("#?")) throw new Error("not a Radiance HDR file");
for (;;) {
  const l = line();
  if (l === "") break;
  if (l.startsWith("FORMAT=") && l !== "FORMAT=32-bit_rle_rgbe") throw new Error(`unsupported ${l}`);
}
const res = line().match(/-Y (\d+) \+X (\d+)/);
if (!res) throw new Error("unsupported orientation");
const height = Number(res[1]), width = Number(res[2]);

// ---- RLE scanlines ----
const rgbe = new Uint8Array(width * height * 4);
const scan = new Uint8Array(width * 4);
for (let y = 0; y < height; ++y) {
  if (buf[pos] !== 2 || buf[pos + 1] !== 2 || ((buf[pos + 2] << 8) | buf[pos + 3]) !== width) {
    throw new Error("only new-style RLE scanlines are supported");
  }
  pos += 4;
  for (let c = 0; c < 4; ++c) {
    let x = 0;
    while (x < width) {
      let count = buf[pos++];
      if (count > 128) {
        count -= 128;
        const v = buf[pos++];
        for (let k = 0; k < count; ++k) scan[(x++) * 4 + c] = v;
      } else {
        for (let k = 0; k < count; ++k) scan[(x++) * 4 + c] = buf[pos++];
      }
    }
  }
  rgbe.set(scan, y * width * 4);
}

// ---- RGBE -> float -> RGB9E5 ----
const N = 9, B = 15, EMAX = 31;
const MAXV = ((2 ** N - 1) / 2 ** N) * 2 ** (EMAX - B);
function packRgb9e5(r, g, b) {
  r = Math.min(Math.max(r, 0), MAXV);
  g = Math.min(Math.max(g, 0), MAXV);
  b = Math.min(Math.max(b, 0), MAXV);
  const maxc = Math.max(r, g, b);
  let e = Math.max(-B - 1, Math.floor(Math.log2(maxc || 1e-30))) + 1 + B;
  let denom = 2 ** (e - B - N);
  if (Math.floor(maxc / denom + 0.5) === 2 ** N) { e += 1; denom *= 2; }
  const rm = Math.floor(r / denom + 0.5), gm = Math.floor(g / denom + 0.5), bm = Math.floor(b / denom + 0.5);
  return (rm | (gm << 9) | (bm << 18) | (e << 27)) >>> 0;
}
const texel = (i) => {
  const e = rgbe[i * 4 + 3];
  const f = e ? 2 ** (e - 136) : 0; // ldexp(1, e - 128 - 8)
  return [(rgbe[i * 4] + 0.5) * f, (rgbe[i * 4 + 1] + 0.5) * f, (rgbe[i * 4 + 2] + 0.5) * f];
};
let best = -1, bestIndex = 0;
for (let i = 0; i < width * height; ++i) {
  const [r, g, b] = texel(i);
  const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  if (lum > best) { best = lum; bestIndex = i; }
}
const outW = width / DOWN, outH = height / DOWN;
const packed = new Uint32Array(outW * outH);
for (let y = 0; y < outH; ++y)
  for (let x = 0; x < outW; ++x) {
    const acc = [0, 0, 0];
    for (let dy = 0; dy < DOWN; ++dy)
      for (let dx = 0; dx < DOWN; ++dx) {
        const t = texel((y * DOWN + dy) * width + x * DOWN + dx);
        acc[0] += t[0]; acc[1] += t[1]; acc[2] += t[2];
      }
    const k = 1 / (DOWN * DOWN);
    packed[y * outW + x] = packRgb9e5(acc[0] * k, acc[1] * k, acc[2] * k);
  }

// Direction of a texel center, inverting environment.slang environmentEquirectUv (yaw 0):
// u = atan2(x, -z) / (2 pi) + 0.5, v = acos(y) / pi.
const u = ((bestIndex % width) + 0.5) / width, v = (Math.floor(bestIndex / width) + 0.5) / height;
const phi = (u - 0.5) * 2 * Math.PI, theta = v * Math.PI;
const toSun = [Math.sin(theta) * Math.sin(phi), Math.cos(theta), -Math.sin(theta) * Math.cos(phi)];

fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(OUT, { recursive: true });
const gz = zlib.gzipSync(Buffer.from(packed.buffer), { level: 9 });
fs.writeFileSync(path.join(OUT, "citrus_orchard_puresky.rgb9e5.gz"), gz);
fs.writeFileSync(path.join(OUT, "sky.json"), JSON.stringify({
  source: "citrus_orchard_puresky_4k.hdr, Poly Haven (CC0)",
  file: "citrus_orchard_puresky.rgb9e5.gz",
  width: outW, height: outH,
  toSun,
  peakLuminance: best,
}, null, 1));
console.log(`${outW}x${outH}, ${(gz.length / 1e6).toFixed(1)} MB gz, sun at ${toSun.map((x) => x.toFixed(3)).join(", ")} (peak ${best.toFixed(0)})`);
