// Decoder for the top mip level of DXT1 (BC1), DXT5 (BC3) and ATI2 (BC5) DDS files, the formats
// of the ORCA Bistro textures. Returns RGBA8 rows from top to bottom, as stored in the file.

function color565(c) {
  return [((c >> 11) & 31) * 255 / 31, ((c >> 5) & 63) * 255 / 63, (c & 31) * 255 / 31];
}

function decodeColorBlock(src, o, out, stride, x0, y0, w, h, opaqueOnly) {
  const c0 = src.readUInt16LE(o), c1 = src.readUInt16LE(o + 2);
  const a = color565(c0), b = color565(c1);
  const palette = [[...a, 255], [...b, 255]];
  if (c0 > c1 || opaqueOnly) {
    palette.push([0, 1, 2].map((k) => (2 * a[k] + b[k]) / 3).concat(255));
    palette.push([0, 1, 2].map((k) => (a[k] + 2 * b[k]) / 3).concat(255));
  } else {
    palette.push([0, 1, 2].map((k) => (a[k] + b[k]) / 2).concat(255));
    palette.push([0, 0, 0, 0]);
  }
  const bits = src.readUInt32LE(o + 4);
  for (let py = 0; py < 4; ++py) for (let px = 0; px < 4; ++px) {
    const x = x0 + px, y = y0 + py;
    if (x >= w || y >= h) continue;
    const p = palette[(bits >>> (2 * (py * 4 + px))) & 3];
    const d = (y * stride + x) * 4;
    out[d] = p[0]; out[d + 1] = p[1]; out[d + 2] = p[2]; out[d + 3] = p[3];
  }
}

// BC4 block (alpha of BC3, each channel of BC5) written to channel `ch`.
function decodeBc4(src, o, out, stride, x0, y0, w, h, ch) {
  const a0 = src[o], a1 = src[o + 1];
  const pal = [a0, a1];
  if (a0 > a1) for (let i = 1; i < 7; ++i) pal.push(((7 - i) * a0 + i * a1) / 7);
  else { for (let i = 1; i < 5; ++i) pal.push(((5 - i) * a0 + i * a1) / 5); pal.push(0, 255); }
  let bits = 0n;
  for (let i = 0; i < 6; ++i) bits |= BigInt(src[o + 2 + i]) << BigInt(8 * i);
  for (let py = 0; py < 4; ++py) for (let px = 0; px < 4; ++px) {
    const x = x0 + px, y = y0 + py;
    if (x >= w || y >= h) continue;
    out[(y * stride + x) * 4 + ch] = pal[Number((bits >> BigInt(3 * (py * 4 + px))) & 7n)];
  }
}

export function decodeDds(buf) {
  if (buf.toString("latin1", 0, 4) !== "DDS ") throw new Error("not a DDS file");
  const height = buf.readUInt32LE(12), width = buf.readUInt32LE(16);
  const fourCC = buf.toString("latin1", 84, 88);
  const out = new Uint8ClampedArray(width * height * 4).fill(255);
  const bw = Math.ceil(width / 4), bh = Math.ceil(height / 4);
  let o = 128;
  for (let by = 0; by < bh; ++by) for (let bx = 0; bx < bw; ++bx) {
    const x0 = bx * 4, y0 = by * 4;
    if (fourCC === "DXT1") { decodeColorBlock(buf, o, out, width, x0, y0, width, height, false); o += 8; }
    else if (fourCC === "DXT5") { decodeColorBlock(buf, o + 8, out, width, x0, y0, width, height, true); decodeBc4(buf, o, out, width, x0, y0, width, height, 3); o += 16; }
    else if (fourCC === "ATI2") { decodeBc4(buf, o, out, width, x0, y0, width, height, 0); decodeBc4(buf, o + 8, out, width, x0, y0, width, height, 1); o += 16; }
    else throw new Error("unsupported DDS format " + fourCC);
  }
  return { width, height, fourCC, data: out };
}
