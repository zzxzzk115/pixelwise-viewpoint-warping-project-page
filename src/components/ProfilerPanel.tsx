// Per-pass GPU timings of the live demo and its render graph (src/webgpu/profiler.ts).
import { useEffect, useMemo, useState } from "react";
import { buildGraph, type Lane, type PassTiming, type ProfileSnapshot } from "../webgpu/profiler";
import { Caption, Segmented, divider } from "./ui";

export interface LaneInfo {
  label: string;
  sub?: string;
}

// Lane colours: the two sides use the side colours of the viewer (sky, amber).
const LANE_STYLE: Record<Lane, { dot: string; node: string; bar: string }> = {
  source: { dot: "bg-violet-400", node: "fill-violet-50 stroke-violet-300 dark:fill-violet-950/60 dark:stroke-violet-700", bar: "bg-violet-400" },
  target: { dot: "bg-zinc-400", node: "fill-zinc-50 stroke-zinc-300 dark:fill-zinc-800/60 dark:stroke-zinc-600", bar: "bg-zinc-400" },
  side0: { dot: "bg-sky-400", node: "fill-sky-50 stroke-sky-300 dark:fill-sky-950/60 dark:stroke-sky-700", bar: "bg-sky-400" },
  side1: { dot: "bg-amber-400", node: "fill-amber-50 stroke-amber-300 dark:fill-amber-950/60 dark:stroke-amber-700", bar: "bg-amber-400" },
  present: { dot: "bg-emerald-400", node: "fill-emerald-50 stroke-emerald-300 dark:fill-emerald-950/60 dark:stroke-emerald-700", bar: "bg-emerald-400" },
};
const LANE_ORDER: Lane[] = ["source", "target", "side0", "side1", "present"];

const fmt = (ms: number | null) => (ms === null ? "–" : ms < 0.01 ? "<0.01" : ms.toFixed(ms < 1 ? 3 : 2));

// Frame interval of the page (requestAnimationFrame), averaged over half a second.
function useFrameInterval() {
  const [ms, setMs] = useState<number | null>(null);
  useEffect(() => {
    let raf = 0, start = performance.now(), frames = 0;
    const tick = (t: number) => {
      frames++;
      if (t - start > 500) { setMs((t - start) / frames); start = t; frames = 0; }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);
  return ms;
}

function Badge({ children }: { children: string }) {
  return <span className="rounded bg-zinc-100 px-1 text-[10px] text-zinc-500 dark:bg-zinc-800 dark:text-zinc-400">{children}</span>;
}

function PassTable({ passes, lanes }: { passes: PassTiming[]; lanes: Record<Lane, LaneInfo> }) {
  const max = Math.max(1e-6, ...passes.map((p) => p.ms ?? 0));
  const groups = LANE_ORDER.map((lane) => ({ lane, passes: passes.filter((p) => p.lane === lane) })).filter((g) => g.passes.length);
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs">
        <tbody>
          {groups.map((g) => {
            const total = g.passes.reduce((a, p) => a + (p.ms ?? 0), 0);
            return [
              <tr key={g.lane} className="bg-zinc-50 dark:bg-zinc-900">
                <td className="px-3 py-1.5" colSpan={2}>
                  <span className="flex items-center gap-2">
                    <span className={`h-2 w-2 rounded-full ${LANE_STYLE[g.lane].dot}`} />
                    <span className="font-medium text-zinc-800 dark:text-zinc-200">{lanes[g.lane].label}</span>
                    {lanes[g.lane].sub && <span className="text-zinc-500">{lanes[g.lane].sub}</span>}
                  </span>
                </td>
                <td className="px-3 py-1.5 text-right font-medium whitespace-nowrap tabular-nums">{fmt(total)} ms</td>
              </tr>,
              ...g.passes.map((p) => (
                <tr key={p.key} className="border-t border-zinc-100 dark:border-zinc-800">
                  <td className="py-1 pr-2 pl-5 whitespace-nowrap sm:pr-3 sm:pl-7">
                    <span className="flex items-center gap-1.5">
                      {p.label}
                      {p.detail && <span className="hidden text-zinc-400 sm:inline">· {p.detail}</span>}
                      {p.cached && <Badge>reused</Badge>}
                    </span>
                  </td>
                  {/* On phones the bar is left out so that the times stay in view; the cell stays,
                      so the times line up with the lane totals. */}
                  <td className="w-full px-0 py-1 sm:px-3">
                    <div className="hidden h-1.5 min-w-16 rounded-full bg-zinc-100 sm:block dark:bg-zinc-800">
                      <div className={`h-1.5 rounded-full ${LANE_STYLE[p.lane].bar}`} style={{ width: `${((p.ms ?? 0) / max) * 100}%` }} />
                    </div>
                  </td>
                  <td className="px-2 py-1 text-right whitespace-nowrap text-zinc-600 tabular-nums sm:px-3 dark:text-zinc-400">{p.cached ? "–" : `${fmt(p.ms)} ms`}</td>
                </tr>
              )),
            ];
          })}
        </tbody>
      </table>
    </div>
  );
}

// Lanes as rows, passes in dependency columns; an edge joins the last writer of a resource to each
// pass that reads it. Hovering or tapping a pass highlights its edges and lists its resources.
function RenderGraph({ passes, lanes }: { passes: PassTiming[]; lanes: Record<Lane, LaneInfo> }) {
  const [hover, setHover] = useState<number | null>(null);
  const { columns, edges } = useMemo(() => buildGraph(passes), [passes]);
  const usedLanes = LANE_ORDER.filter((l) => passes.some((p) => p.lane === l));
  const NODE_W = 152, NODE_H = 42, COL = 174, ROW = 62, LEFT = 128, TOP = 10;
  const pos = passes.map((p, i) => ({ x: LEFT + columns[i] * COL, y: TOP + usedLanes.indexOf(p.lane) * ROW }));
  const width = LEFT + (Math.max(0, ...columns) + 1) * COL;
  const height = TOP * 2 + usedLanes.length * ROW - (ROW - NODE_H);
  const max = Math.max(1e-6, ...passes.map((p) => p.ms ?? 0));
  const active = hover === null ? null : new Set(edges.filter((e) => e.from === hover || e.to === hover).flatMap((e) => [e.from, e.to]));
  const shown = hover !== null ? passes[hover] : null;
  return (
    <div>
      <div className="overflow-x-auto">
        <svg width={width} height={height} className="block text-zinc-500" role="img" aria-label="Render graph of the current frame">
          {usedLanes.map((l, r) => (
            <g key={l}>
              <rect x={0} y={TOP + r * ROW - 6} width={width} height={NODE_H + 12} className={r % 2 ? "fill-zinc-50 dark:fill-zinc-900/60" : "fill-transparent"} />
              <text x={8} y={TOP + r * ROW + NODE_H / 2 - 3} className="fill-zinc-700 text-[11px] font-medium dark:fill-zinc-300">{lanes[l].label}</text>
              {lanes[l].sub && <text x={8} y={TOP + r * ROW + NODE_H / 2 + 11} className="fill-zinc-500 text-[10px]">{lanes[l].sub.length > 20 ? `${lanes[l].sub.slice(0, 19)}…` : lanes[l].sub}</text>}
            </g>
          ))}
          {edges.map((e) => {
            const a = pos[e.from], b = pos[e.to];
            const x1 = a.x + NODE_W, y1 = a.y + NODE_H / 2, x2 = b.x, y2 = b.y + NODE_H / 2;
            const on = hover !== null && (e.from === hover || e.to === hover);
            const mid = (x1 + x2) / 2;
            return (
              <path
                key={`${e.from}-${e.to}`}
                d={`M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`}
                fill="none"
                className={on ? "stroke-blue-500" : "stroke-zinc-300 dark:stroke-zinc-700"}
                strokeWidth={on ? 1.75 : 1}
                markerEnd={on ? "url(#arrow-on)" : "url(#arrow)"}
              >
                <title>{e.resources.join(", ")}</title>
              </path>
            );
          })}
          <defs>
            <marker id="arrow" viewBox="0 0 6 6" refX={6} refY={3} markerWidth={6} markerHeight={6} orient="auto"><path d="M0,0 L6,3 L0,6 z" className="fill-zinc-300 dark:fill-zinc-700" /></marker>
            <marker id="arrow-on" viewBox="0 0 6 6" refX={6} refY={3} markerWidth={6} markerHeight={6} orient="auto"><path d="M0,0 L6,3 L0,6 z" className="fill-blue-500" /></marker>
          </defs>
          {passes.map((p, i) => {
            const { x, y } = pos[i];
            const dim = active !== null && !active.has(i);
            const label = p.label.length > 24 ? `${p.label.slice(0, 23)}…` : p.label;
            return (
              <g key={p.key} opacity={dim ? 0.35 : 1} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} onClick={() => setHover((h) => (h === i ? null : i))} className="cursor-pointer">
                <rect x={x} y={y} width={NODE_W} height={NODE_H} rx={6} className={LANE_STYLE[p.lane].node} strokeDasharray={p.cached ? "4 3" : undefined} strokeWidth={hover === i ? 2 : 1} />
                <text x={x + 8} y={y + 16} className="fill-zinc-800 text-[11px] dark:fill-zinc-100">{label}</text>
                <text x={x + 8} y={y + 31} className="fill-zinc-500 text-[10px] tabular-nums">{p.cached ? "reused" : `${fmt(p.ms)} ms`}</text>
                {!p.cached && p.ms !== null && <rect x={x + 6} y={y + NODE_H - 5} width={Math.max(1, ((NODE_W - 12) * p.ms) / max)} height={2} rx={1} className="fill-current opacity-60" />}
                <title>{[p.label, p.detail].filter(Boolean).join(" · ")}</title>
              </g>
            );
          })}
        </svg>
      </div>
      <p className="mt-2 min-h-8 px-3 text-[11px] leading-4 text-zinc-500">
        {shown ? (
          <>
            <span className="font-medium text-zinc-700 dark:text-zinc-300">{shown.label}</span>
            {shown.detail && ` (${shown.detail})`} · reads {shown.reads.length ? shown.reads.join(", ") : "nothing"} · writes {shown.writes.join(", ") || "nothing"}
          </>
        ) : (
          "Each column runs after the passes it depends on; an arrow is a resource one pass writes and another reads. Hover or tap a pass to see its resources. Dashed: reused from an earlier frame."
        )}
      </p>
    </div>
  );
}

export function ProfilerPanel({ read, lanes }: { read: () => ProfileSnapshot | null; lanes: Record<Lane, LaneInfo> }) {
  const [tab, setTab] = useState<"passes" | "graph">("passes");
  const [snap, setSnap] = useState<ProfileSnapshot | null>(null);
  const frameMs = useFrameInterval();
  useEffect(() => {
    const update = () => setSnap(read());
    update();
    const id = window.setInterval(update, 500);
    return () => window.clearInterval(id);
  }, [read]);

  const passes = snap?.passes ?? [];
  const gpuTotal = passes.reduce((a, p) => a + (p.cached ? 0 : (p.ms ?? 0)), 0);
  return (
    <div className={`border-t ${divider}`}>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 px-3 py-2.5">
        <Caption>Profiler</Caption>
        <Segmented label="Profiler view" value={tab} onChange={setTab} options={[{ value: "passes", label: "Passes" }, { value: "graph", label: "Render graph" }]} />
        <span className="ml-auto text-[11px] text-zinc-500 tabular-nums dark:text-zinc-400">
          {snap?.timed ? `GPU ${fmt(gpuTotal)} ms per frame (sum of passes)` : "GPU timestamps are not available in this browser"}
          {frameMs !== null && ` · frame interval ${frameMs.toFixed(1)} ms (${(1000 / frameMs).toFixed(0)} fps)`}
        </span>
      </div>
      {passes.length === 0 ? (
        <p className="px-3 pb-3 text-xs text-zinc-500">Collecting…</p>
      ) : tab === "passes" ? (
        <PassTable passes={passes} lanes={lanes} />
      ) : (
        <RenderGraph passes={passes} lanes={lanes} />
      )}
      <p className={`border-t px-3 py-2 text-[11px] leading-4 text-zinc-500 ${divider}`}>
        GPU time of each pass from timestamp queries, averaged over {snap?.frames || 30} frames. Browsers may round timestamps (Chrome to 0.1 ms), so short passes are only accurate on average; the frame interval is limited by the display's refresh rate.
      </p>
    </div>
  );
}
