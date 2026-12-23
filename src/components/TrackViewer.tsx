import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { Caption, DividerHandle, Segmented, SideInfoBar, Slider, bar, card, divider, quietButton, selectClass, type Metric } from "./ui";

// Camera-track comparison: the synthesized right eye of a method and the directly rendered right
// eye, played side by side under a divider, with the scores of every frame and their means over
// the track. Written by scripts/build-tracks.py from runs of the native renderer.
type Region = "crop" | "full";

// Videos are downloaded whole with fetch, so that the download can be shown in bytes and the
// video then plays and seeks from memory. The last few are kept as object URLs, so that switching
// back does not download them again; older ones are released to spare the memory of phones.
const KEEP = 6;
const downloaded = new Map<string, string>(); // video URL -> object URL, in order of use
function remember(url: string, objectUrl: string) {
  downloaded.delete(url);
  downloaded.set(url, objectUrl);
  while (downloaded.size > KEEP) {
    const [oldest, old] = downloaded.entries().next().value as [string, string];
    downloaded.delete(oldest);
    URL.revokeObjectURL(old);
  }
}
type Download = { url: string; src: string | null; loaded: number; total: number; cached: boolean };
function useDownload(url: string): Download {
  const [state, setState] = useState<Download>(() => ({ url, src: downloaded.get(url) ?? null, loaded: 0, total: 0, cached: downloaded.has(url) }));
  useEffect(() => {
    const kept = downloaded.get(url);
    if (kept) {
      remember(url, kept);
      setState({ url, src: kept, loaded: 0, total: 0, cached: true });
      return;
    }
    setState({ url, src: null, loaded: 0, total: 0, cached: false });
    const abort = new AbortController();
    void (async () => {
      try {
        const response = await fetch(url, { signal: abort.signal });
        if (!response.ok || !response.body) throw new Error(`${response.status}`);
        // The HTTP cache can answer with 206 when the file was cached by range requests; only a
        // range that covers the whole file will do.
        if (response.status === 206) {
          const range = /bytes (\d+)-(\d+)\/(\d+)/.exec(response.headers.get("content-range") ?? "");
          if (!range || Number(range[1]) !== 0 || Number(range[2]) + 1 !== Number(range[3])) throw new Error("partial");
        }
        // total: 0 until the headers arrive, -1 when they give no length.
        const total = Number(response.headers.get("content-length")) || -1;
        setState({ url, src: null, loaded: 0, total, cached: false });
        const reader = response.body.getReader();
        const parts: BlobPart[] = [];
        let loaded = 0;
        let shown = 0;
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          parts.push(value as Uint8Array<ArrayBuffer>);
          loaded += value.length;
          if (performance.now() - shown > 100) {
            shown = performance.now();
            setState({ url, src: null, loaded, total, cached: false });
          }
        }
        const objectUrl = URL.createObjectURL(new Blob(parts, { type: "video/mp4" }));
        remember(url, objectUrl);
        setState({ url, src: objectUrl, loaded, total: total > 0 ? total : loaded, cached: false });
      } catch {
        // Aborted by a newer source, or the download failed: then let the video stream itself.
        if (!abort.signal.aborted) setState({ url, src: url, loaded: 0, total: 0, cached: false });
      }
    })();
    return () => abort.abort();
  }, [url]);
  // Until the effect has run for a new URL, the state still describes the previous one.
  return state.url === url ? state : { url, src: downloaded.get(url) ?? null, loaded: 0, total: 0, cached: downloaded.has(url) };
}
type Videos = Record<Region, string>;
type Mean = {
  psnr_db: number;
  ssim: number;
  flip: number;
  hole_percent: number;
  region_percent: number;
  region_psnr_db: number;
  region_ssim: number;
  flicker: number;
  flicker_hole: number;
  worst_psnr_db: number;
};
type SeriesKey = "psnr_db" | "flip" | "hole_percent" | "region_psnr_db";
export type TrackMethod = { key: string; name: string; mean: Mean; series: Record<SeriesKey, number[]>; videos: Videos };
export type Track = {
  id: string;
  label: string;
  description: string;
  frames: number;
  fps: number;
  settings: { width: number; height: number; fov_y_deg: number; eye_separation_m: number; source_widening: number };
  groundTruth: Videos;
  methods: TrackMethod[];
};

const REGIONS: { value: Region; label: string }[] = [
  { value: "crop", label: "Detail crop" },
  { value: "full", label: "Full frame" },
];
const SERIES: { value: SeriesKey; label: string; unit: string; decimals: number; better: "higher" | "lower" }[] = [
  { value: "psnr_db", label: "PSNR", unit: " dB", decimals: 2, better: "higher" },
  { value: "flip", label: "FLIP", unit: "", decimals: 4, better: "lower" },
  { value: "hole_percent", label: "Own holes", unit: " %", decimals: 1, better: "lower" },
  { value: "region_psnr_db", label: "Hole-region PSNR", unit: " dB", decimals: 2, better: "higher" },
];
const SPEEDS = [1, 0.25];

// Short names for the buttons; the full name is the title and appears in the table.
function shortName(key: string): string {
  if (key === "ours") return "Ours";
  if (key === "mesh") return "Mesh 1:1";
  if (key === "splat2x2") return "2×2 splatting";
  if (key === "iterative") return "Iterative";
  const m = /^mesh_(adaptive|collinear)_(\d+)$/.exec(key);
  if (m) return `${m[1] === "adaptive" ? "Depth-range" : "Collinear"} ≤1:${m[2]}`;
  return key;
}

// The per-frame scores of all methods on one axis: the selected method in its colour, the others
// in grey for reference, and the current frame as a cursor. A click or drag seeks.
function SeriesChart({ track, selected, series, frame, onSeek }: { track: Track; selected: string; series: SeriesKey; frame: number; onSeek: (f: number) => void }) {
  // Drawn at the width of its box, in CSS pixels, so that the labels keep their size on phones.
  const box = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(800);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(200, Math.round(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const H = 150;
  const pad = { l: 44, r: 8, t: 8, b: 18 };
  const s = SERIES.find((x) => x.value === series)!;
  const all = track.methods.flatMap((m) => m.series[series]);
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  const span = hi - lo || 1;
  lo -= span * 0.05;
  hi += span * 0.05;
  const x = (f: number) => pad.l + ((W - pad.l - pad.r) * f) / Math.max(1, track.frames - 1);
  const y = (v: number) => pad.t + (H - pad.t - pad.b) * (1 - (v - lo) / (hi - lo));
  const path = (vals: number[]) => vals.map((v, f) => `${f ? "L" : "M"}${x(f).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const ticks = [lo + (hi - lo) * 0.1, (lo + hi) / 2, hi - (hi - lo) * 0.1];
  const sel = track.methods.find((m) => m.key === selected) ?? track.methods[0];
  const [hover, setHover] = useState<number | null>(null);
  const shown = hover ?? frame;
  const frameAt = (e: ReactPointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    return Math.round(Math.min(1, Math.max(0, (px - pad.l) / (W - pad.l - pad.r))) * (track.frames - 1));
  };
  return (
    <div ref={box} className="px-3 pt-2 pb-1">
      <div className="flex flex-wrap items-baseline justify-between gap-x-2 text-[11px] text-zinc-500 tabular-nums dark:text-zinc-400">
        <span>
          {s.label} per frame ({s.better} is better) · <span className="inline-block h-0.5 w-3 bg-sky-500 align-middle" /> {sel.name} ·{" "}
          <span className="inline-block h-0.5 w-3 bg-zinc-300 align-middle dark:bg-zinc-600" /> other methods
        </span>
        <span className="whitespace-nowrap">
          frame {shown} · <span className="font-medium text-zinc-900 dark:text-zinc-100">{sel.series[series][shown].toFixed(s.decimals)}{s.unit}</span>
        </span>
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        width={W}
        height={H}
        className="block h-auto max-w-full cursor-crosshair touch-pan-y select-none"
        role="img"
        aria-label={`${s.label} of every frame along the track; the table below gives the means`}
        onPointerDown={(e) => {
          try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* the moves still arrive over the chart */ }
          onSeek(frameAt(e));
        }}
        onPointerMove={(e) => {
          setHover(frameAt(e));
          if (e.buttons & 1) onSeek(frameAt(e));
        }}
        onPointerLeave={() => setHover(null)}
      >
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} className="stroke-zinc-200 dark:stroke-zinc-800" strokeWidth={1} />
            <text x={pad.l - 6} y={y(t) + 3} textAnchor="end" className="fill-zinc-500 text-[10px] tabular-nums dark:fill-zinc-400">
              {t.toFixed(s.decimals === 4 ? 3 : 1)}
            </text>
          </g>
        ))}
        <text x={pad.l} y={H - 4} className="fill-zinc-500 text-[10px] dark:fill-zinc-400">0 s</text>
        <text x={W - pad.r} y={H - 4} textAnchor="end" className="fill-zinc-500 text-[10px] dark:fill-zinc-400">
          {((track.frames - 1) / track.fps).toFixed(0)} s
        </text>
        {track.methods
          .filter((m) => m.key !== sel.key)
          .map((m) => (
            <path key={m.key} d={path(m.series[series])} fill="none" className="stroke-zinc-300 dark:stroke-zinc-700" strokeWidth={1.25} vectorEffect="non-scaling-stroke" />
          ))}
        <path d={path(sel.series[series])} fill="none" className="stroke-sky-500" strokeWidth={2} vectorEffect="non-scaling-stroke" />
        {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={pad.t} y2={H - pad.b} className="stroke-zinc-400 dark:stroke-zinc-500" strokeDasharray="3 3" strokeWidth={1} />}
        <line x1={x(frame)} x2={x(frame)} y1={pad.t} y2={H - pad.b} className="stroke-zinc-900 dark:stroke-zinc-100" strokeWidth={1.5} />
        <circle cx={x(shown)} cy={y(sel.series[series][shown])} r={4} className="fill-sky-500 stroke-white dark:stroke-zinc-900" strokeWidth={2} />
      </svg>
    </div>
  );
}

// The means over the track of every method. A row selects its method.
function MeanTable({ methods, selected, onSelect }: { methods: TrackMethod[]; selected: string; onSelect: (k: string) => void }) {
  const th = "px-3 py-2 text-[11px] font-semibold tracking-wider whitespace-nowrap text-zinc-500 uppercase dark:text-zinc-400";
  const td = "px-3 py-1.5 whitespace-nowrap tabular-nums";
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs">
        <thead className="bg-zinc-50 dark:bg-zinc-900">
          <tr>
            <th className={`${th} text-left`}>Method</th>
            <th className={`${th} text-right`} title="Mean over the frames of the track">PSNR (dB) ↑</th>
            <th className={`${th} text-right`} title="Lowest PSNR of any frame of the track">Worst frame (dB) ↑</th>
            <th className={`${th} text-right`}>SSIM ↑</th>
            <th className={`${th} text-right`}>FLIP ↓</th>
            <th className={`${th} text-right`} title="The method's own holes before inpainting, share of the frame">Own holes</th>
            <th className={`${th} text-right`} title="PSNR on the hole region">Hole-region PSNR (dB) ↑</th>
            <th className={`${th} text-right`} title="SSIM on the hole region">Hole-region SSIM ↑</th>
            <th className={`${th} text-right`} title="Mean absolute temporal change in image error, |(I_t − G_t) − (I_t−1 − G_t−1)|, in thousandths of the color range">Temporal error ↓</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-zinc-100 dark:divide-zinc-800">
          {methods.map((m) => (
            <tr key={m.key} onClick={() => onSelect(m.key)} className={`cursor-pointer ${m.key === selected ? "bg-zinc-50 dark:bg-zinc-900/60" : "hover:bg-zinc-50/60 dark:hover:bg-zinc-900/40"}`}>
              <td className={`${td} text-zinc-900 dark:text-zinc-100`}>{m.name}</td>
              <td className={`${td} text-right`}>{m.mean.psnr_db.toFixed(2)}</td>
              <td className={`${td} text-right`}>{m.mean.worst_psnr_db.toFixed(2)}</td>
              <td className={`${td} text-right`}>{m.mean.ssim.toFixed(4)}</td>
              <td className={`${td} text-right`}>{m.mean.flip.toFixed(4)}</td>
              <td className={`${td} text-right`}>{m.mean.hole_percent.toFixed(1)} %</td>
              <td className={`${td} text-right`}>{m.mean.region_psnr_db.toFixed(2)}</td>
              <td className={`${td} text-right`}>{m.mean.region_ssim.toFixed(4)}</td>
              <td className={`${td} text-right`}>{(1000 * m.mean.flicker).toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function TrackViewer({ tracks }: { tracks: Track[] }) {
  const [trackId, setTrackId] = useState(tracks[0].id);
  const [methodKey, setMethodKey] = useState(tracks[0].methods[0].key);
  const [region, setRegion] = useState<Region>("crop");
  const [series, setSeries] = useState<SeriesKey>("psnr_db");
  const [speed, setSpeed] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [split, setSplit] = useState(0.5);
  const [ready, setReady] = useState(false);
  // Whether either video is seeking, or stalls while it plays.
  const [waiting, setWaiting] = useState(false);
  // Downloaded but no metadata yet: WebKit on phones may load a video only once Play is pressed.
  const [needsPlay, setNeedsPlay] = useState(false);
  const methodVideo = useRef<HTMLVideoElement>(null);
  const truthVideo = useRef<HTMLVideoElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const resumeAt = useRef(0); // the time to keep when the sources change

  const track = tracks.find((t) => t.id === trackId) ?? tracks[0];
  const method = track.methods.find((m) => m.key === methodKey) ?? track.methods[0];
  const s = track.settings;
  const at = Math.min(frame, track.frames - 1);
  // The time of the middle of a frame, so that seeking shows that frame and not its neighbour.
  const timeOf = (f: number) => (f + 0.5) / track.fps;

  const truthDownload = useDownload(track.groundTruth[region]);
  const methodDownload = useDownload(method.videos[region]);
  // Progress over the videos that are being downloaded, in bytes; null while a size is unknown.
  const fetching = [truthDownload, methodDownload].filter((d) => !d.cached);
  const downloading = fetching.some((d) => d.src === null);
  // A percentage once every size is known; downloaded megabytes when a server gives no size.
  const sizesKnown = fetching.every((d) => d.total > 0);
  const noSize = fetching.some((d) => d.total < 0);
  const progress = sizesKnown ? fetching.reduce((a, d) => a + d.loaded, 0) / fetching.reduce((a, d) => a + d.total, 0) : null;
  const megabytes = fetching.reduce((a, d) => a + d.loaded, 0) / 1e6;
  // While a new video downloads, the other one holds still; playback resumes when both have
  // loaded (onLoaded), from the time kept in resumeAt.
  useEffect(() => {
    if (!downloading) return;
    const lead = truthVideo.current;
    if (lead && !lead.paused) {
      resumeAt.current = lead.currentTime;
      lead.pause();
    }
  }, [downloading]);

  // The ground truth leads; the method's video follows it, and the frame shown is derived from it.
  useEffect(() => {
    let id = 0;
    const tick = () => {
      const lead = truthVideo.current;
      const follow = methodVideo.current;
      if (lead && follow) {
        if (Math.abs(follow.currentTime - lead.currentTime) > 0.5 / track.fps) follow.currentTime = lead.currentTime;
        setFrame(Math.min(track.frames - 1, Math.floor(lead.currentTime * track.fps)));
        // HAVE_FUTURE_DATA is asked of a playing video only: a paused one on a phone, or one at
        // its end, stays below it although it shows its frame.
        const stalled = (v: HTMLVideoElement) => v.seeking || (!v.paused && !v.ended && v.readyState < 3);
        setWaiting(stalled(lead) || stalled(follow));
        // Read from the elements rather than set by their events: a cached video can report its
        // metadata before an effect of the new sources would have reset the flag.
        setReady(lead.readyState >= 1 && follow.readyState >= 1);
      }
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [track]);

  // New sources: keep the time (same track) or start over (other track), and the play state.
  const onLoaded = () => {
    const lead = truthVideo.current;
    const follow = methodVideo.current;
    if (!lead || !follow || lead.readyState < 1 || follow.readyState < 1) return;
    lead.currentTime = follow.currentTime = resumeAt.current;
    lead.playbackRate = follow.playbackRate = speed;
    if (playing) void Promise.all([lead.play(), follow.play()]).catch(() => setPlaying(false));
  };

  const seek = (f: number) => {
    const t = timeOf(Math.max(0, Math.min(track.frames - 1, f)));
    resumeAt.current = t;
    for (const v of [truthVideo.current, methodVideo.current]) if (v) v.currentTime = t;
    setFrame(Math.floor(t * track.fps));
  };
  const toggle = () => {
    const vs = [truthVideo.current, methodVideo.current].filter((v): v is HTMLVideoElement => !!v);
    if (playing) {
      vs.forEach((v) => v.pause());
      setPlaying(false);
    } else {
      if (vs[0] && vs[0].ended) seek(0);
      void Promise.all(vs.map((v) => v.play())).then(() => setPlaying(true), () => setPlaying(false));
    }
  };
  const chooseSpeed = (v: number) => {
    setSpeed(v);
    for (const el of [truthVideo.current, methodVideo.current]) if (el) el.playbackRate = v;
  };
  const chooseTrack = (id: string) => {
    resumeAt.current = 0;
    setFrame(0);
    setTrackId(id);
  };
  const chooseMethod = (key: string) => {
    resumeAt.current = truthVideo.current?.currentTime ?? 0;
    setMethodKey(key);
  };
  const chooseRegion = (r: Region) => {
    resumeAt.current = truthVideo.current?.currentTime ?? 0;
    setRegion(r);
  };

  useEffect(() => {
    if (downloading || ready) {
      setNeedsPlay(false);
      return;
    }
    const id = setTimeout(() => setNeedsPlay(true), 1500);
    return () => clearTimeout(id);
  }, [downloading, ready]);

  // Pause when the viewer leaves the screen, so that two videos do not decode out of sight.
  useEffect(() => {
    const el = stage.current;
    if (!el) return;
    const io = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) {
        truthVideo.current?.pause();
        methodVideo.current?.pause();
        setPlaying(false);
      }
    });
    io.observe(el);
    return () => io.disconnect();
  }, []);

  const dragSplit = (e: ReactPointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setSplit(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)));
  };

  const frameMetrics: Metric[][] = [
    [
      { label: "PSNR", value: `${method.series.psnr_db[at].toFixed(2)} dB` },
      { label: "FLIP", value: method.series.flip[at].toFixed(4) },
      { label: "Own holes", value: `${method.series.hole_percent[at].toFixed(1)} %` },
    ],
    [
      { label: "Track mean PSNR", value: `${method.mean.psnr_db.toFixed(2)} dB` },
      { label: "FLIP", value: method.mean.flip.toFixed(4) },
    ],
  ];
  const aspect = region === "crop" ? "1 / 1" : `${s.width} / ${s.height}`;

  return (
    <div className={`${card} my-6`}>
      <div className={`${bar} border-b ${divider}`}>
        <label className="flex min-w-0 items-center gap-2">
          <Caption>Track</Caption>
          <select className={`${selectClass} min-w-0`} value={track.id} onChange={(e) => chooseTrack(e.target.value)}>
            {tracks.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
          </select>
        </label>
        <span className="text-[11px] text-zinc-500 tabular-nums dark:text-zinc-400">
          {s.width} × {s.height} per eye · vertical FoV {s.fov_y_deg}° · IPD {Math.round(s.eye_separation_m * 1000)} mm · lateral, <i>s</i> {s.source_widening} · {track.frames} frames at {track.fps} fps
        </span>
        <Segmented className="ml-auto" label="Framing" value={region} onChange={chooseRegion} options={REGIONS} />
      </div>
      <div className={`${bar} border-b ${divider}`}>
        <Caption>Method</Caption>
        <Segmented
          className="hidden min-w-0 sm:block"
          label="Method"
          value={method.key}
          onChange={chooseMethod}
          options={track.methods.map((m) => ({ value: m.key, label: shortName(m.key), title: m.name }))}
        />
        <select className={`${selectClass} min-w-0 flex-1 sm:hidden`} value={method.key} onChange={(e) => chooseMethod(e.target.value)} aria-label="Method">
          {track.methods.map((m) => <option key={m.key} value={m.key}>{shortName(m.key)}</option>)}
        </select>
      </div>

      <SideInfoBar
        left={{ title: method.name, subtitle: `Frame ${at} of ${track.frames - 1}`, metrics: frameMetrics }}
        right={{ title: "Ground truth", subtitle: "The right eye, rendered directly" }}
        reserveRows={2}
      />
      <div
        ref={stage}
        // pan-y: a horizontal drag moves the divider, a vertical one still scrolls the page.
        className="relative w-full cursor-ew-resize touch-pan-y overflow-hidden bg-zinc-950 select-none"
        style={{ aspectRatio: aspect }}
        onPointerDown={(e) => {
          try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* the moves still arrive over the stage */ }
          dragSplit(e);
        }}
        onPointerMove={(e) => e.buttons & 1 && dragSplit(e)}
      >
        <video
          ref={truthVideo}
          key={`gt-${track.id}-${region}`}
          src={truthDownload.src ?? undefined}
          className="absolute inset-0 h-full w-full object-contain"
          muted
          playsInline
          preload="auto"
          onLoadedMetadata={onLoaded}
          onEnded={() => setPlaying(false)}
        />
        <video
          ref={methodVideo}
          key={`m-${track.id}-${method.key}-${region}`}
          src={methodDownload.src ?? undefined}
          className="absolute inset-0 h-full w-full object-contain"
          style={{ clipPath: `inset(0 ${100 - split * 100}% 0 0)` }}
          muted
          playsInline
          preload="auto"
          onLoadedMetadata={onLoaded}
        />
        <div className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white/90 shadow-[0_0_4px_rgba(0,0,0,0.4)]" style={{ left: `${split * 100}%` }} />
        <DividerHandle position={split} />
        {needsPlay && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-black/40 text-xs text-zinc-100">Press Play to start the video</div>
        )}
        {!needsPlay && (downloading || !ready || waiting) && (
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-3 bg-black/40 text-zinc-100">
            <span className="text-xs tabular-nums">
              {downloading && progress !== null
                ? `Loading video… ${Math.floor(progress * 100)} %`
                : downloading && noSize
                  ? `Loading video… ${megabytes.toFixed(1)} MB`
                  : "Loading video…"}
            </span>
            {downloading && progress !== null && (
              <div className="h-1 w-1/3 overflow-hidden rounded-full bg-white/20">
                <div className="h-full rounded-full bg-white" style={{ width: `${Math.floor(progress * 100)}%` }} />
              </div>
            )}
          </div>
        )}
      </div>

      <div className={`${bar} border-t border-b ${divider}`}>
        <button type="button" className={quietButton} onClick={toggle} aria-label={playing ? "Pause" : "Play"} disabled={downloading}>
          <svg viewBox="0 0 24 24" className="h-4 w-4" fill="currentColor">{playing ? <path d="M7 5h4v14H7zM13 5h4v14h-4z" /> : <path d="M8 5v14l11-7z" />}</svg>
          {playing ? "Pause" : "Play"}
        </button>
        <button type="button" className={quietButton} onClick={() => seek(at - 1)} aria-label="Previous frame" title="Previous frame">‹</button>
        <Slider className="min-w-24 flex-1" accent="bg-sky-500" min={0} max={track.frames - 1} value={at} onChange={seek} label="Frame" />
        <button type="button" className={quietButton} onClick={() => seek(at + 1)} aria-label="Next frame" title="Next frame">›</button>
        <span className="w-20 text-right text-[11px] text-zinc-500 tabular-nums dark:text-zinc-400">{(at / track.fps).toFixed(2)} s</span>
        <Segmented label="Speed" value={String(speed)} onChange={(v) => chooseSpeed(Number(v))} options={SPEEDS.map((v) => ({ value: String(v), label: `${v}×`, title: v === 1 ? "Real time" : "Slow motion" }))} />
      </div>

      <div className={`${bar} border-b pb-0 ${divider}`}>
        <Caption>Per frame</Caption>
        <Segmented label="Score per frame" value={series} onChange={setSeries} options={SERIES.map((x) => ({ value: x.value, label: x.label }))} />
      </div>
      <SeriesChart track={track} selected={method.key} series={series} frame={at} onSeek={seek} />
      <p className="px-3 pb-2 text-[11px] text-zinc-500 dark:text-zinc-400">{track.description}</p>

      <div className={`border-t ${divider}`}>
        <MeanTable methods={track.methods} selected={method.key} onSelect={chooseMethod} />
        <p className="px-3 py-2 text-[11px] text-zinc-500 dark:text-zinc-400">
          Means over the {track.frames} frames of the track, each score taken per frame and then averaged. PSNR, SSIM and FLIP: over the full image.
          Hole-region PSNR and SSIM: as in the paper, over the union of the pre-inpainting hole masks of Mesh-based warping, 2×2 depth splatting,
          Iterative depth and Ours, taken anew in every frame ({track.methods[0].mean.region_percent.toFixed(1)} % of the frame on average), the same
          pixels for every method. Own holes: each method's own holes before inpainting. Temporal error: the mean absolute temporal change in image error between consecutive frames, (I<sub>t</sub> − G<sub>t</sub>) − (I<sub>t−1</sub> − G<sub>t−1</sub>)
          as in Sec. VII-A of the paper, in thousandths of the color range.
        </p>
      </div>
    </div>
  );
}
