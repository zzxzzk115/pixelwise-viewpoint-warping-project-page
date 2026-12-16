import { useEffect, useRef, useState } from "react";
import { DEFAULT_PYRAMID, pyramidStripLayout, type PyramidInfo, type PyramidView } from "../webgpu/renderer";
import { Caption, Segmented, StableText } from "./ui";

// Controls of the pull-push pyramid view of one side: pull or push, the level, the pass (with a
// sky, the sky-guided holes are filled by a pyramid of their own first), color or depth, and a
// strip of every level that the renderer draws and that picks a level on click.
export function PyramidControls({ side, view, getInfo, depthAware, attachStrip, onChange }: {
  side: 0 | 1;
  view: PyramidView | undefined;
  getInfo: () => PyramidInfo | null; // the pyramid of the side's current run, once it exists
  depthAware: boolean;
  attachStrip: (canvas: HTMLCanvasElement | null) => void;
  onChange: (view: PyramidView) => void;
}) {
  // The run, and with it the pyramid, is created by the next frame after a change and again on a
  // resize, so its extent is polled.
  const [info, setInfo] = useState<PyramidInfo | null>(getInfo);
  useEffect(() => {
    const id = window.setInterval(() => {
      const next = getInfo();
      setInfo((prev) => (JSON.stringify(prev) === JSON.stringify(next) ? prev : next));
    }, 300);
    return () => window.clearInterval(id);
  }, [getInfo]);
  const v = view ?? DEFAULT_PYRAMID;
  const levels = info?.sizes.length ?? 1;
  const level = info ? Math.min(v.level, levels - 1) : v.level;
  const size = info?.sizes[level];
  const name = side === 0 ? "left" : "right";
  const skyShown = !!info?.skyPass && v.pass === "sky";
  const set = (patch: Partial<PyramidView>) => onChange({ ...v, level, ...patch });
  // Every description the line can show; the line keeps the height of the longest.
  const STAGES = [
    "the warped image, holes in magenta",
    "averaged from the level below; magenta where no color reached it yet",
    "the inpainted image",
    "the coarsest level, where push starts",
    "holes filled from the level above",
    "sky samples averaged from the level below; dark gray where the footprint has no sky",
    "sky-guided holes filled from the level above",
  ];
  const stageIndex = skyShown && level > 0
    ? v.phase === "pull" ? 5 : 6
    : v.phase === "pull"
    ? level === 0 ? 0 : 1
    : level === 0 ? 2 : level === levels - 1 ? 3 : 4;
  const lines = STAGES.map((st, k) => `${k === 2 || k === 3 || k === 4 || k === 6 ? "Push" : "Pull"} level ${k === stageIndex ? level : levels - 1}: ${st}.`);

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-2">
        <Caption className="w-11">Step</Caption>
        <Segmented
          label={`Pull or push, ${name}`}
          value={v.phase}
          onChange={(phase) => set({ phase })}
          options={[
            { value: "pull", label: "Pull", title: "Coarsen: each level averages 2 × 2 pixels of the finer one, only the background samples when depth-aware" },
            { value: "push", label: "Push", title: "Refine: the holes of each level take the color of the coarser one" },
          ]}
        />
        <Segmented
          label={`Pyramid shown as, ${name}`}
          value={depthAware && !skyShown ? v.show : "color"}
          onChange={(show) => set({ show })}
          options={[
            { value: "color", label: "Color" },
            { value: "depth", label: "Depth", disabled: !depthAware || skyShown, title: skyShown ? "The sky pass holds sky color only" : depthAware ? "Depth and validity in alpha: gray with a color, tinted with only a depth guide, magenta with neither, blue for sky" : "The plain pull-push keeps no depth" },
          ]}
        />
        {info?.skyPass && (
          <Segmented
            label={`Pull-push pass, ${name}`}
            value={v.pass}
            onChange={(pass) => set({ pass })}
            options={[
              { value: "sky", label: "Sky pass", title: "First pass: the holes guided to the sky, filled from sky samples only" },
              { value: "finite", label: "Depth pass", title: "Second pass: the remaining holes, filled from the background" },
            ]}
          />
        )}
      </div>
      <div className="flex items-center gap-2.5">
        <Caption className="w-11">Level</Caption>
        <input
          className="h-1.5 min-w-12 flex-1 cursor-pointer accent-blue-600"
          type="range"
          min={0}
          max={levels - 1}
          step={1}
          value={level}
          onChange={(e) => set({ level: Number(e.target.value) })}
          aria-label={`Pyramid level, ${name}`}
        />
        <span className="w-24 shrink-0 text-right text-xs text-zinc-600 tabular-nums dark:text-zinc-400">
          {level}{size ? ` · ${size[0]} × ${size[1]}` : ""}
        </span>
      </div>
      <StableText className="text-xs text-zinc-500 dark:text-zinc-400" texts={lines} index={stageIndex} />
      <PyramidStrip info={info} attach={attachStrip} onPick={(phase, l) => set({ phase, level: l })} />
    </div>
  );
}

// The strip canvas: the renderer draws into it, this component sizes it and maps clicks to levels.
function PyramidStrip({ info, attach, onPick }: {
  info: PyramidInfo | null;
  attach: (canvas: HTMLCanvasElement | null) => void;
  onPick: (phase: "pull" | "push", level: number) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(8, Math.round(canvas.clientWidth * dpr));
      canvas.height = Math.max(8, Math.round(canvas.clientHeight * dpr));
    };
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    resize();
    attach(canvas);
    return () => { ro.disconnect(); attach(null); };
  }, []);

  const pick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!info) return;
    const canvas = e.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const rects = pyramidStripLayout(canvas.width, canvas.height, info.sizes);
    // The nearest thumbnail: the small ones are hard to hit exactly.
    let best = rects[0], dist = Infinity;
    for (const r of rects) {
      const dx = Math.max(r.x - x, 0, x - (r.x + r.w)), dy = Math.max(r.y - y, 0, y - (r.y + r.h));
      const dd = dx * dx + dy * dy;
      if (dd < dist) { dist = dd; best = r; }
    }
    onPick(best.phase, best.level);
  };

  return (
    <div className="flex items-stretch gap-2">
      <div className="flex flex-col justify-around text-[10px] font-semibold tracking-wider text-zinc-500 uppercase dark:text-zinc-400">
        <span>Pull →</span>
        <span>← Push</span>
      </div>
      <canvas ref={ref} className="h-24 min-w-0 flex-1 cursor-pointer rounded-md" onClick={pick} aria-label="Pyramid levels: pull in the top row, push in the bottom row; click a level to show it" />
    </div>
  );
}
