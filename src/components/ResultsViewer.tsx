import { useEffect, useState } from "react";
import { ReactCompareSlider } from "react-compare-slider";
import { Caption, Segmented, SideInfoBar, bar, card, divider, selectClass, type Metric } from "./ui";

export type ResultImage = { src: string; width: number; height: number };
type Region = "crop" | "full";
type Pair = Record<Region, ResultImage>;
type Scores = {
  psnr_db: number;
  ssim: number;
  flip: number;
  hole_px: number; // the method's own holes before inpainting
  // On the shared hole region of the viewpoint (HoleRegion), the same pixels for every method.
  hole_psnr_db: number;
  hole_ssim: number;
  hole_flip: number;
  // Mesh-based warping only: the cells drawn, and their share of the cells of the 1:1 grid.
  grid_cells?: number;
  grid_cells_percent?: number;
};
type Method = { key: string; name: string; scores: Scores; views: Record<string, Pair> };
// The pixels on which the hole scores are taken: the union of the pre-inpainting hole masks of the
// listed methods (paper Sec. VII), so that all methods are scored on the same pixels.
type HoleRegion<Px> = { px: Px; methods: string[] };
type View = { key: string; label: string };
type Eye = "left" | "right";
// Center warping (Sec. V-B): both eyes synthesized from a wider center view, each scored against its
// own directly rendered eye. The eyes sit half an IPD either side of the viewpoint's camera.
type Center = {
  settings: { centerWidth: number; centerHeight: number; alpha: number; zOffset: number };
  groundTruth: Record<Eye, Pair>;
  holeRegion: HoleRegion<Record<Eye, number>>;
  methods: { key: string; name: string; eyes: Record<Eye, { scores: Scores; views: Record<string, Pair> }> }[];
};
type Viewpoint = {
  id: string;
  label: string;
  settings: { width: number; height: number; fov: number; ipd: number; widening: number };
  groundTruth: Pair;
  holeRegion: HoleRegion<number>;
  methods: Method[];
  center?: Center;
};
type Warping = "lateral" | "center";

const REGIONS: { key: Region; label: string }[] = [
  { key: "crop", label: "Detail crop" },
  { key: "full", label: "Full frame" },
];

function Img({ image, alt }: { image: ResultImage; alt: string }) {
  return <img src={image.src} width={image.width} height={image.height} alt={alt} className="block h-auto w-full" draggable={false} />;
}

// The mesh-based warp is listed with its 1:1 grid (key "mesh"), coarser regular grids
// ("mesh_grid_<n>", one vertex every n source pixels) and adaptive grids of cells of up to n x n
// pixels, divided by the depth range of a cell ("mesh_adaptive_<n>", Didyk et al. 2010) or by the
// collinearity of its pixels ("mesh_collinear_<n>", Schollmeyer et al. 2017).
type GridKind = "regular" | "adaptive" | "collinear";
const GRID_KINDS: { value: GridKind; label: string; title: string }[] = [
  { value: "regular", label: "Regular", title: "One vertex every n source pixels" },
  { value: "adaptive", label: "Depth range", title: "Adaptive: cells of up to n × n pixels where the source depth is nearly constant (Didyk et al. 2010)" },
  { value: "collinear", label: "Collinearity", title: "Adaptive: cells of up to n × n pixels where the pixels form a nearly planar surface (Schollmeyer et al. 2017)" },
];
const GRID_SIZES = [1, 2, 4, 8, 16];
const meshKey = (kind: GridKind, size: number) => (size === 1 ? "mesh" : `mesh_${kind === "regular" ? "grid" : kind}_${size}`);
function gridOf(key: string): { kind: GridKind; size: number } | null {
  if (key === "mesh") return { kind: "regular", size: 1 };
  const m = /^mesh_(grid|adaptive|collinear)_(\d+)$/.exec(key);
  return m ? { kind: m[1] === "grid" ? "regular" : (m[1] as GridKind), size: Number(m[2]) } : null;
}
const familyOf = (key: string) => (gridOf(key) ? "mesh" : key);

// Scores of the method shown on the left, in the terms of the live demo: full image, then the
// method's own holes and the scores on the shared hole region. No method is singled out: the
// ranking depends on the viewpoint.
function metricsOf(method: Method, pixels: number): Metric[][] {
  const s = method.scores;
  return [
    [
      { label: "PSNR", value: `${s.psnr_db.toFixed(2)} dB` },
      { label: "SSIM", value: s.ssim.toFixed(4) },
      { label: "FLIP", value: s.flip.toFixed(4) },
    ],
    [
      { label: "Own holes", value: `${((100 * s.hole_px) / pixels).toFixed(1)} %` },
      { label: "Hole-region PSNR", value: `${s.hole_psnr_db.toFixed(2)} dB` },
      { label: "Hole-region SSIM", value: s.hole_ssim.toFixed(4) },
    ],
  ];
}

// The views in two groups with the short labels used inside a group; keys of results.json.
const VIEW_GROUPS = [
  { caption: "Image", views: [{ key: "result", short: "After inpainting" }, { key: "warped", short: "Before inpainting" }, { key: "warped_holes", short: "Holes" }, { key: "flip_error", short: "FLIP error" }, { key: "hole_region", short: "Hole region" }] },
  { caption: "Depth", views: [{ key: "forward_depth", short: "Forward" }, { key: "filled_depth", short: "Filled" }, { key: "corrected_depth", short: "Corrected" }] },
];

// The divider of the comparison slider, matching the live demo's.
const handle = (
  <div className="relative h-full w-0.5 bg-white/90 shadow-[0_0_4px_rgba(0,0,0,0.4)]">
    <div className="absolute top-1/2 left-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-white/90 text-zinc-800 shadow-lg ring-1 ring-black/10">
      <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
        <path d="M9 6l-6 6 6 6M15 6l6 6-6 6" />
      </svg>
    </div>
  </div>
);

// Scores of all methods at one viewpoint, in a plain table (no method singled out). The grid cells
// of the mesh-based warp are a share of the cells of its 1:1 grid.
function ScoreTable({ methods, pixels, selected, region }: { methods: Method[]; pixels: number; selected: string; region: HoleRegion<number> }) {
  const th = "px-3 py-2 text-[11px] font-semibold tracking-wider whitespace-nowrap text-zinc-500 uppercase dark:text-zinc-400";
  const td = "px-3 py-1.5 whitespace-nowrap tabular-nums";
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs">
        <thead className="bg-zinc-50 dark:bg-zinc-900">
          <tr>
            <th className={`${th} text-left`}>Method</th>
            <th className={`${th} text-right`}>PSNR (dB) ↑</th>
            <th className={`${th} text-right`}>SSIM ↑</th>
            <th className={`${th} text-right`}>FLIP ↓</th>
            <th className={`${th} text-right`} title="The method's own holes before inpainting, share of the frame">Own holes</th>
            <th className={`${th} text-right`} title="PSNR on the hole region">Hole-region PSNR (dB) ↑</th>
            <th className={`${th} text-right`} title="SSIM on the hole region">Hole-region SSIM ↑</th>
            <th className={`${th} text-right`}>Grid cells</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-zinc-100 dark:divide-zinc-800">
          {methods.map((m) => (
            <tr key={m.key} className={m.key === selected ? "bg-zinc-50 dark:bg-zinc-900/60" : undefined}>
              <td className={`${td} text-zinc-900 dark:text-zinc-100 ${m.key !== "mesh" && gridOf(m.key) ? "pl-6" : ""}`}>{m.name}</td>
              <td className={`${td} text-right`}>{m.scores.psnr_db.toFixed(3)}</td>
              <td className={`${td} text-right`}>{m.scores.ssim.toFixed(4)}</td>
              <td className={`${td} text-right`}>{m.scores.flip.toFixed(4)}</td>
              <td className={`${td} text-right`}>{((100 * m.scores.hole_px) / pixels).toFixed(1)} %</td>
              <td className={`${td} text-right`}>{m.scores.hole_psnr_db.toFixed(2)}</td>
              <td className={`${td} text-right`}>{m.scores.hole_ssim.toFixed(4)}</td>
              <td className={`${td} text-right`}>{m.scores.grid_cells_percent !== undefined ? `${m.scores.grid_cells_percent.toFixed(2)} %` : "–"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="px-3 py-2 text-[11px] text-zinc-500 dark:text-zinc-400">
        PSNR, SSIM and FLIP: over the full image. Hole-region PSNR and SSIM: as in the paper, over the union of the
        pre-inpainting hole masks of {region.methods.map((k) => methods.find((m) => m.key === k)?.name.replace(/\s*\(.*\)$/, "") ?? k).join(", ")}{" "}
        ({((100 * region.px) / pixels).toFixed(1)} % of the frame), the same pixels for every method. Own holes: each
        method's own holes before inpainting.
      </p>
    </div>
  );
}

export function ResultsViewer({ viewpoints, views }: { viewpoints: Viewpoint[]; views: View[] }) {
  const [viewpointId, setViewpointId] = useState(viewpoints[0].id);
  const [methodKey, setMethodKey] = useState(viewpoints[0].methods[0].key);
  const [viewKey, setViewKey] = useState(views[0].key);
  const [region, setRegion] = useState<Region>("crop");
  const [warpingChoice, setWarping] = useState<Warping>("lateral");
  const [eye, setEye] = useState<Eye>("right");
  const [lastGrid, setLastGrid] = useState<{ kind: GridKind; size: number }>({ kind: "regular", size: 1 });

  const viewpoint = viewpoints.find((v) => v.id === viewpointId) ?? viewpoints[0];
  // A viewpoint without center results shows lateral warping; the choice is kept for the others.
  const center = warpingChoice === "center" ? viewpoint.center : undefined;
  const warping: Warping = center ? "center" : "lateral";
  const methods: Method[] = center
    ? center.methods.map((m) => ({ key: m.key, name: m.name, scores: m.eyes[eye].scores, views: m.eyes[eye].views }))
    : viewpoint.methods;
  const groundTruth = center ? center.groundTruth[eye] : viewpoint.groundTruth;
  const holeRegion: HoleRegion<number> = center ? { px: center.holeRegion.px[eye], methods: center.holeRegion.methods } : viewpoint.holeRegion;
  const eyeName = center ? `${eye} eye` : "right eye";
  const pixels = viewpoint.settings.width * viewpoint.settings.height;
  const method = methods.find((m) => m.key === methodKey) ?? methods[0];
  // A view the method does not have (the depth stages of the mesh warp) falls back to the result.
  const shownView = method.views[viewKey] ? viewKey : views[0].key;
  const view = views.find((v) => v.key === shownView) ?? views[0];
  const left = method.views[shownView][region];
  const metrics = metricsOf(method, pixels);
  // One button per method; the grid of the mesh-based warp is chosen in its own row.
  // The 1:1 grid is both the finest regular and the finest adaptive grid; it keeps the kind chosen.
  const parsed = gridOf(method.key);
  const grid = parsed && method.key === "mesh" ? { kind: lastGrid.kind, size: 1 } : parsed;
  const families = methods.filter((m) => !gridOf(m.key) || m.key === "mesh");
  const familyName = (m: Method) => (m.key === "mesh" ? m.name.replace(/\s*\(.*\)$/, "") : m.name);
  const chooseFamily = (key: string) => setMethodKey(key === "mesh" ? meshKey(lastGrid.kind, lastGrid.size) : key);
  const chooseGrid = (kind: GridKind, size: number) => {
    const key = meshKey(kind, size);
    if (!methods.some((m) => m.key === key)) return;
    setLastGrid({ kind, size });
    setMethodKey(key);
  };

  // Load the images one click away in the background, so that switching to them is immediate: the
  // other views of this method and this view of the other methods. Not every view of every method:
  // decoded, those would take several hundred megabytes, more than a phone gives a page.
  useEffect(() => {
    const id = window.setTimeout(() => {
      for (const pair of Object.values(method.views)) new Image().src = pair[region].src;
      for (const m of methods) if (m.views[shownView]) new Image().src = m.views[shownView][region].src;
      new Image().src = groundTruth[region].src;
    }, 1500);
    return () => window.clearTimeout(id);
  }, [viewpoint.id, warping, eye, region, method.key, shownView]);

  const s = viewpoint.settings;
  return (
    <div className={`${card} my-6`}>
      <div className={`${bar} border-b ${divider}`}>
        <label className="flex min-w-0 items-center gap-2">
          <Caption>Viewpoint</Caption>
          <select className={`${selectClass} min-w-0`} value={viewpoint.id} onChange={(e) => setViewpointId(e.target.value)} disabled={viewpoints.length < 2}>
            {viewpoints.map((v) => <option key={v.id} value={v.id}>{v.label}</option>)}
          </select>
        </label>
        <span className="text-[11px] text-zinc-500 tabular-nums dark:text-zinc-400">
          {s.width} × {s.height} per eye · vertical FoV {s.fov}° · IPD {Math.round(s.ipd * 1000)} mm ·{" "}
          {center
            ? <>center view {center.settings.centerWidth} × {center.settings.centerHeight}, tangent scale {center.settings.alpha}, pull-back factor {center.settings.zOffset}</>
            : <>offset scale <i>s</i> {s.widening}</>}
        </span>
        <Segmented className="ml-auto" label="Framing" value={region} onChange={setRegion} options={REGIONS.map((r) => ({ value: r.key, label: r.label }))} />
      </div>
      {/* Lateral warping synthesizes the right eye from the rendered left eye; center warping
          synthesizes either eye from a wider center view. */}
      <div className={`${bar} border-b ${divider}`}>
        <Caption>Warping</Caption>
        <Segmented
          label="Warping"
          value={warping}
          onChange={setWarping}
          options={[
            { value: "lateral", label: "Lateral", title: "Right eye synthesized from the rendered left eye" },
            { value: "center", label: "Center", title: viewpoint.center ? "Both eyes synthesized from a center-eye image" : "Not rendered for this viewpoint", disabled: !viewpoint.center },
          ]}
        />
        {center && (
          <>
            <div className="flex items-center gap-2">
              <Caption>Eye</Caption>
              <Segmented label="Synthesized eye" value={eye} onChange={setEye} options={[{ value: "left", label: "Left" }, { value: "right", label: "Right" }]} />
            </div>
          </>
        )}
      </div>
      <div className={`${bar} border-b ${divider}`}>
        <Caption>Method</Caption>
        <Segmented className="hidden min-w-0 sm:block" label="Method" value={familyOf(method.key)} onChange={chooseFamily} options={families.map((m) => ({ value: m.key, label: familyName(m) }))} />
        {/* A menu on phones, where the four method names would wrap into several rows. */}
        <select className={`${selectClass} min-w-0 flex-1 sm:hidden`} value={familyOf(method.key)} onChange={(e) => chooseFamily(e.target.value)} aria-label="Method">
          {families.map((m) => <option key={m.key} value={m.key}>{familyName(m)}</option>)}
        </select>
      </div>
      {/* Mesh-based warping: a regular grid with one vertex every n source pixels, or an adaptive
          grid whose cells grow up to n x n pixels where the depth range or collinearity allows.
          The row stays for the other methods, disabled, so that the image does not move. */}
      <div className={`${bar} border-b ${divider}`}>
        <div className="flex min-w-0 items-center gap-2">
          <Caption>Grid</Caption>
          <Segmented
            label="Grid"
            value={grid?.kind ?? null}
            onChange={(kind) => grid && chooseGrid(kind, grid.size)}
            options={GRID_KINDS.map((k) => ({ ...k, disabled: !grid, title: grid ? k.title : "Mesh-based warping only" }))}
          />
        </div>
        <div className="flex min-w-0 items-center gap-2">
          <Caption>Cell</Caption>
          <Segmented
            className="min-w-0"
            label="Cell size"
            value={grid ? String(grid.size) : null}
            onChange={(size) => grid && chooseGrid(grid.kind, Number(size))}
            options={GRID_SIZES.map((n) => ({
              value: String(n),
              label: `${n}×${n}`,
              disabled: !grid || !methods.some((m) => m.key === meshKey(grid.kind, n)),
              title: !grid ? "Mesh-based warping only" : grid.kind === "regular" ? `One vertex every ${n} source pixels` : `Cells of up to ${n} × ${n} pixels`,
            }))}
          />
        </div>
        {/* The cells drawn, as a share of the cells of the 1:1 grid. */}
        <span className="ml-auto text-[11px] whitespace-nowrap text-zinc-500 tabular-nums dark:text-zinc-400" title="Cells drawn, as a share of the cells of the 1:1 grid">
          Grid cells{" "}
          <span className="font-medium text-zinc-900 dark:text-zinc-100">{method.scores.grid_cells_percent !== undefined ? `${method.scores.grid_cells_percent.toFixed(2)} %` : "–"}</span>
        </span>
      </div>
      {/* One choice of view, in two groups as in the live demo: image views and depth views. */}
      <div className={`${bar} border-b ${divider}`}>
        {VIEW_GROUPS.map((g) => (
          <div key={g.caption} className="flex min-w-0 items-center gap-2">
            <Caption>{g.caption}</Caption>
            <Segmented
              className="min-w-0"
              label={`${g.caption} view`}
              value={g.views.some((v) => v.key === shownView) ? shownView : null}
              onChange={setViewKey}
              options={g.views
                .filter((v) => views.some((w) => w.key === v.key))
                .map((v) => ({
                  value: v.key,
                  label: v.short,
                  disabled: !method.views[v.key],
                  title: v.key === "hole_region" ? "The pixels on which the region scores of every method are taken" : method.views[v.key] ? undefined : "Mesh-based warping has no forward pass or depth filling pass",
                }))}
            />
          </div>
        ))}
      </div>

      <SideInfoBar
        left={{ title: method.name, subtitle: `${center ? `${eye === "left" ? "Left" : "Right"} eye · ` : ""}${view.label}`, metrics }}
        right={{ title: "Ground truth", subtitle: `The ${eyeName}, rendered directly` }}
      />
      <div className="relative w-full bg-zinc-950">
        <ReactCompareSlider
          className="w-full"
          handle={handle}
          itemOne={<Img image={left} alt={`${method.name}, ${view.label.toLowerCase()}`} />}
          itemTwo={<Img image={groundTruth[region]} alt={`Ground truth, ${eyeName}`} />}
        />
      </div>
      {/* All methods at this viewpoint. */}
      <div className={`border-t ${divider}`}>
        <ScoreTable methods={methods} pixels={pixels} selected={method.key} region={holeRegion} />
      </div>
    </div>
  );
}
