// Per-pass GPU profiler and render graph of the live demo.
//
// Every pass of a frame is registered in execution order with the lane it belongs to (an eye, a
// side of the comparison, the presentation) and the resources it reads and writes. A timed pass
// gets a begin and an end timestamp (timestamp-query); the timestamps of a frame are resolved into
// one buffer and read back asynchronously from a small pool, so the frame never waits for them.
//
// Browsers may quantize timestamps (Chrome rounds them to 0.1 ms unless WebGPU developer features
// are enabled), so a single sample of a short pass is often 0 or 0.1 ms. The durations are
// therefore averaged over a window of frames; the average of quantized samples converges to the
// true duration.
//
// The same registration gives the render graph: a pass depends on the last pass that wrote each
// resource it reads.

export type Lane = "source" | "target" | "side0" | "side1" | "present";

export interface PassIO {
  reads?: string[];
  writes?: string[];
}

export interface PassNode {
  key: string;         // lane + label; stable across frames
  label: string;
  lane: Lane;
  reads: string[];
  writes: string[];
  detail?: string;     // e.g. the number of dispatches or levels a pass groups
  cached?: boolean;    // computed once and reused (not executed this frame)
}

export interface PassTiming extends PassNode {
  ms: number | null;   // average GPU time; null when the pass is not timed
}

export interface ProfileSnapshot {
  passes: PassTiming[];
  frames: number;      // frames averaged
  timed: boolean;      // timestamp-query is available
}

const WINDOW_FRAMES = 30;

export class GpuProfiler {
  readonly timed: boolean;
  private readonly capacity: number;
  private querySet: GPUQuerySet | null = null;
  private resolveBuffer: GPUBuffer | null = null;
  private pool: GPUBuffer[] = [];
  private busy = new Set<GPUBuffer>();

  private nodes: PassNode[] = [];
  private slots = new Map<number, number>(); // node index -> first query slot
  private nextSlot = 0;

  // Sums over the current window, by pass key.
  private sums = new Map<string, { total: number; count: number }>();
  private windowFrames = 0;
  private latest: ProfileSnapshot = { passes: [], frames: 0, timed: false };
  private lastStructure: PassNode[] = [];

  enabled = false;

  constructor(private device: GPUDevice, timestamps: boolean, capacity = 128) {
    this.timed = timestamps;
    this.capacity = capacity;
    if (timestamps) {
      this.querySet = device.createQuerySet({ type: "timestamp", count: capacity * 2 });
      this.resolveBuffer = device.createBuffer({ size: capacity * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    }
  }

  beginFrame() {
    this.nodes = [];
    this.slots.clear();
    this.nextSlot = 0;
  }

  // Registers a pass; returns the timestamp writes for its pass descriptor when it is timed.
  pass(label: string, lane: Lane, io: PassIO = {}, extra: Partial<PassNode> = {}): GPUComputePassTimestampWrites | undefined {
    const index = this.nodes.length;
    this.nodes.push({ key: `${lane}:${label}`, label, lane, reads: io.reads ?? [], writes: io.writes ?? [], ...extra });
    if (!this.enabled || !this.querySet || extra.cached || this.nextSlot + 2 > this.capacity * 2) return undefined;
    const slot = this.nextSlot;
    this.nextSlot += 2;
    this.slots.set(index, slot);
    return { querySet: this.querySet, beginningOfPassWriteIndex: slot, endOfPassWriteIndex: slot + 1 };
  }

  // Resolves this frame's timestamps into a free readback buffer, if one is free.
  resolve(encoder: GPUCommandEncoder): GPUBuffer | null {
    this.lastStructure = this.nodes;
    if (!this.enabled || !this.querySet || !this.resolveBuffer || this.nextSlot === 0) return null;
    let target = this.pool.find((b) => !this.busy.has(b));
    if (!target) {
      if (this.pool.length >= 3) return null;
      target = this.device.createBuffer({ size: this.capacity * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      this.pool.push(target);
    }
    encoder.resolveQuerySet(this.querySet, 0, this.nextSlot, this.resolveBuffer, 0);
    encoder.copyBufferToBuffer(this.resolveBuffer, 0, target, 0, this.nextSlot * 8);
    this.busy.add(target);
    return target;
  }

  // Call after the frame's submit with the buffer resolve returned.
  collect(buffer: GPUBuffer | null) {
    if (!buffer) return;
    const nodes = this.nodes.slice();
    const slots = new Map(this.slots);
    const used = this.nextSlot;
    buffer.mapAsync(GPUMapMode.READ, 0, used * 8).then(() => {
      const t = new BigUint64Array(buffer.getMappedRange(0, used * 8));
      for (const [index, slot] of slots) {
        const a = t[slot], b = t[slot + 1];
        const ms = b > a ? Number(b - a) / 1e6 : 0;
        const key = nodes[index].key;
        const s = this.sums.get(key) ?? { total: 0, count: 0 };
        s.total += ms;
        s.count += 1;
        this.sums.set(key, s);
      }
      buffer.unmap();
      this.busy.delete(buffer);
      if (++this.windowFrames >= WINDOW_FRAMES) this.publish();
    }).catch(() => this.busy.delete(buffer));
  }

  private publish() {
    const averages = new Map([...this.sums].map(([k, s]) => [k, s.count ? s.total / s.count : null]));
    this.latest = { passes: this.withTimings(averages), frames: this.windowFrames, timed: true };
    this.sums.clear();
    this.windowFrames = 0;
  }

  private withTimings(averages: Map<string, number | null>): PassTiming[] {
    return this.lastStructure.map((n) => ({ ...n, ms: averages.get(n.key) ?? null }));
  }

  // Latest averages. Without timestamp-query, the structure alone (the render graph).
  snapshot(): ProfileSnapshot {
    if (!this.timed || !this.enabled) return { passes: this.withTimings(new Map()), frames: 0, timed: this.timed };
    return this.latest.passes.length ? this.latest : { passes: this.withTimings(new Map()), frames: 0, timed: true };
  }

  reset() {
    this.sums.clear();
    this.windowFrames = 0;
    this.latest = { passes: [], frames: 0, timed: this.timed };
  }

  destroy() {
    this.querySet?.destroy();
    this.resolveBuffer?.destroy();
    for (const b of this.pool) if (!this.busy.has(b)) b.destroy();
  }
}

// Layout of the render graph: each pass is placed in the first column after the passes it
// depends on (the last writer of each resource it reads, and the previous pass of its lane).
export interface GraphEdge {
  from: number;
  to: number;
  resources: string[];
}

export function buildGraph(passes: PassNode[]): { columns: number[]; edges: GraphEdge[] } {
  const lastWriter = new Map<string, number>();
  const lastInLane = new Map<Lane, number>();
  const columns: number[] = [];
  const edges = new Map<string, GraphEdge>();
  passes.forEach((p, i) => {
    let column = 0;
    const prev = lastInLane.get(p.lane);
    if (prev !== undefined) column = columns[prev] + 1;
    for (const r of p.reads) {
      const w = lastWriter.get(r);
      if (w === undefined || w === i) continue;
      column = Math.max(column, columns[w] + 1);
      const key = `${w}>${i}`;
      const e = edges.get(key) ?? { from: w, to: i, resources: [] };
      e.resources.push(r);
      edges.set(key, e);
    }
    columns.push(column);
    lastInLane.set(p.lane, i);
    for (const r of p.writes) lastWriter.set(r, i);
  });
  return { columns, edges: [...edges.values()] };
}
