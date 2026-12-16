// Minimal binary FBX (7.x) reader: node tree with typed properties.
import zlib from "node:zlib";
export function parseFbx(buf) {
  if (buf.toString("latin1", 0, 18) !== "Kaydara FBX Binary") throw new Error("not a binary FBX");
  const version = buf.readUInt32LE(23);
  const big = version >= 7500;
  const hdr = big ? 25 : 13;
  function readArray(p, type) {
    const len = buf.readUInt32LE(p), enc = buf.readUInt32LE(p + 4), clen = buf.readUInt32LE(p + 8);
    let data = buf.subarray(p + 12, p + 12 + clen);
    if (enc === 1) data = zlib.inflateSync(data);
    const copy = new Uint8Array(data.length); copy.set(data);
    const ab = copy.buffer;
    const arr = type === "d" ? new Float64Array(ab, 0, len) : type === "f" ? new Float32Array(ab, 0, len)
      : type === "i" ? new Int32Array(ab, 0, len) : type === "l" ? new BigInt64Array(ab, 0, len) : new Uint8Array(ab, 0, len);
    return { value: arr, next: p + 12 + clen };
  }
  function readProp(p) {
    const t = String.fromCharCode(buf[p]); p++;
    switch (t) {
      case "Y": return { value: buf.readInt16LE(p), next: p + 2 };
      case "C": return { value: buf[p] !== 0, next: p + 1 };
      case "I": return { value: buf.readInt32LE(p), next: p + 4 };
      case "F": return { value: buf.readFloatLE(p), next: p + 4 };
      case "D": return { value: buf.readDoubleLE(p), next: p + 8 };
      case "L": return { value: buf.readBigInt64LE(p), next: p + 8 };
      case "S": case "R": { const n = buf.readUInt32LE(p); const v = t === "S" ? buf.toString("utf8", p + 4, p + 4 + n) : buf.subarray(p + 4, p + 4 + n); return { value: v, next: p + 4 + n }; }
      case "f": case "d": case "l": case "i": case "b": return readArray(p, t);
      default: throw new Error("unknown property type " + t + " at " + p);
    }
  }
  function readNode(off) {
    const end = big ? Number(buf.readBigUInt64LE(off)) : buf.readUInt32LE(off);
    if (end === 0) return null;
    const numProps = big ? Number(buf.readBigUInt64LE(off + 8)) : buf.readUInt32LE(off + 4);
    let p = off + (big ? 24 : 12);
    const nameLen = buf[p]; p++;
    const name = buf.toString("latin1", p, p + nameLen); p += nameLen;
    const props = [];
    for (let i = 0; i < numProps; i++) { const r = readProp(p); props.push(r.value); p = r.next; }
    const children = [];
    while (p < end - hdr || (p < end && end - p > hdr)) {
      const c = readNode(p);
      if (!c) break;
      children.push(c.node); p = c.end;
    }
    return { node: { name, props, children }, end };
  }
  const root = [];
  let off = 27;
  for (;;) { const r = readNode(off); if (!r) break; root.push(r.node); off = r.end; }
  return root;
}
export const child = (n, name) => n.children.find((c) => c.name === name);
export const childrenNamed = (n, name) => n.children.filter((c) => c.name === name);
// Properties70 -> { name: [values...] }
export function props70(n) {
  const p = child(n, "Properties70"), out = {};
  if (p) for (const c of p.children) out[c.props[0]] = c.props.slice(4);
  return out;
}
