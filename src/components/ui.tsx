// Shared controls of the two viewers (live demo and static comparison), so that both use one
// control height, one accent colour and one way of choosing between options.
import { useEffect, useRef, useState, type ReactNode, type PointerEvent as ReactPointerEvent, type RefObject } from "react";

// A framed viewer: header, image, side panels and footer sit in one card.
export const card =
  "not-prose overflow-hidden rounded-xl border border-zinc-200 bg-white text-sm shadow-sm dark:border-zinc-800 dark:bg-zinc-900";
export const bar = "flex flex-wrap items-center gap-x-4 gap-y-2 px-3 py-2.5";
export const divider = "border-zinc-200 dark:border-zinc-800";

export function Caption({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <span className={`text-[11px] font-semibold tracking-wider whitespace-nowrap text-zinc-500 uppercase dark:text-zinc-400 ${className}`}>{children}</span>;
}

export interface SegmentOption<T extends string> {
  value: T;
  label: ReactNode;
  disabled?: boolean;
  title?: string;
}

// One choice among a few options. Wraps onto a second line when space is short, so that no option
// is hidden.
export function Segmented<T extends string>({ options, value, onChange, label, className = "" }: {
  options: SegmentOption<T>[];
  value: T | null;
  onChange: (v: T) => void;
  label: string;
  className?: string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className={`max-w-full ${className}`}>
      <div className="inline-flex max-w-full flex-wrap gap-0.5 rounded-lg bg-zinc-100 p-0.5 dark:bg-zinc-800">
        {options.map((o) => {
          const active = o.value === value;
          return (
            <button
              key={o.value}
              type="button"
              role="radio"
              aria-checked={active}
              disabled={o.disabled}
              title={o.title}
              onClick={() => onChange(o.value)}
              className={`h-7 rounded-md px-2.5 text-xs font-medium whitespace-nowrap transition-colors disabled:cursor-not-allowed disabled:opacity-35 ${
                active
                  ? "bg-white text-zinc-900 shadow-sm ring-1 ring-zinc-900/5 dark:bg-zinc-600 dark:text-white dark:ring-white/10"
                  : "text-zinc-600 hover:text-zinc-900 disabled:hover:text-zinc-600 dark:text-zinc-400 dark:hover:text-white dark:disabled:hover:text-zinc-400"
              }`}
            >
              {o.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

// Several independent on/off options, drawn like Segmented so that they sit with its rows: an
// option that is on has the selected look and a check mark. Wraps like Segmented.
export function ToggleGroup<T extends string>({ options, isOn, onToggle, label, className = "" }: {
  options: SegmentOption<T>[];
  isOn: (v: T) => boolean;
  onToggle: (v: T) => void;
  label: string;
  className?: string;
}) {
  return (
    <div role="group" aria-label={label} className={`max-w-full ${className}`}>
      <div className="inline-flex max-w-full flex-wrap gap-0.5 rounded-lg bg-zinc-100 p-0.5 dark:bg-zinc-800">
        {options.map((o) => {
          const on = isOn(o.value);
          return (
            <button
              key={o.value}
              type="button"
              aria-pressed={on}
              disabled={o.disabled}
              title={o.title}
              onClick={() => onToggle(o.value)}
              className={`inline-flex h-7 items-center gap-1 rounded-md px-2.5 text-xs font-medium whitespace-nowrap transition-colors disabled:cursor-not-allowed disabled:opacity-35 ${
                on
                  ? "bg-white text-zinc-900 shadow-sm ring-1 ring-zinc-900/5 dark:bg-zinc-600 dark:text-white dark:ring-white/10"
                  : "text-zinc-500 line-through decoration-zinc-400/70 hover:text-zinc-900 dark:text-zinc-500 dark:hover:text-white"
              }`}
            >
              <svg viewBox="0 0 16 16" aria-hidden="true" className={`h-3 w-3 shrink-0 ${on ? "" : "opacity-0"}`}>
                <path d="M3 8.5 6.5 12 13 4.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              {o.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export const selectClass =
  "h-8 rounded-md border border-zinc-300 bg-white py-0 pr-8 pl-2.5 text-sm text-zinc-900 focus:border-blue-500 focus:ring-1 focus:ring-blue-500 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100";

export const quietButton =
  "inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-xs font-medium whitespace-nowrap text-zinc-600 transition-colors hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-white";

// A slider drawn and driven here rather than an <input type="range">: WebKit on phones drags the
// native thumb only from the thumb itself, and a thin native track leaves a few pixels to touch.
// Here the whole row takes the touch (and some space above and below it), a tap jumps to its
// place and a drag follows the finger; a vertical drag still scrolls the page.
export function Slider({ value, min, max, step = 1, onChange, label, className = "", accent = "bg-blue-600", onDoubleClick }: {
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  label: string;
  className?: string;
  accent?: string; // the background class of the filled track and the thumb
  onDoubleClick?: () => void;
}) {
  const span = max - min || 1;
  const frac = Math.min(1, Math.max(0, (value - min) / span));
  const dragging = useRef(false);
  const THUMB = 16; // px; the thumb stays inside the box at both ends
  const set = (v: number) => {
    const c = Math.min(max, Math.max(min, Number((min + Math.round((v - min) / step) * step).toFixed(10))));
    if (c !== value) onChange(c);
  };
  const pick = (e: ReactPointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    set(min + Math.min(1, Math.max(0, (e.clientX - r.left - THUMB / 2) / Math.max(1, r.width - THUMB))) * span);
  };
  const at = `calc(${THUMB / 2}px + ${frac} * (100% - ${THUMB}px))`;
  return (
    <div
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={value}
      className={`group relative flex h-7 cursor-pointer touch-pan-y items-center outline-none select-none before:absolute before:inset-x-0 before:-inset-y-2 before:content-[''] ${className}`}
      onPointerDown={(e) => {
        if (e.pointerType === "mouse" && e.button !== 0) return;
        dragging.current = true;
        try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* the moves still arrive while over the slider */ }
        pick(e);
      }}
      onPointerMove={(e) => dragging.current && pick(e)}
      onPointerUp={() => (dragging.current = false)}
      onPointerCancel={() => (dragging.current = false)}
      onLostPointerCapture={() => (dragging.current = false)}
      onKeyDown={(e) => {
        const big = Math.max(step, span / 10);
        const to =
          e.key === "ArrowLeft" || e.key === "ArrowDown" ? value - step
          : e.key === "ArrowRight" || e.key === "ArrowUp" ? value + step
          : e.key === "PageDown" ? value - big
          : e.key === "PageUp" ? value + big
          : e.key === "Home" ? min
          : e.key === "End" ? max
          : null;
        if (to === null) return;
        e.preventDefault();
        set(to);
      }}
      onDoubleClick={onDoubleClick}
    >
      <div className="pointer-events-none absolute inset-x-0 h-1.5 overflow-hidden rounded-full bg-zinc-200 dark:bg-zinc-700">
        <div className={`h-full ${accent}`} style={{ width: at }} />
      </div>
      <div
        className={`pointer-events-none absolute h-4 w-4 -translate-x-1/2 rounded-full shadow ring-2 ring-white group-focus-visible:ring-4 group-focus-visible:ring-blue-300 dark:ring-zinc-900 ${accent}`}
        style={{ left: at }}
      />
    </div>
  );
}

// A slider with a number box and a reset to the default. The number box applies on Enter or when
// it loses focus, clamped to the range; a double click on the slider also resets.
export function ValueSlider({ label, display, value, min, max, step, defaultValue, unit, decimals = 0, onChange, className = "", plainLabel = false, labelWidth }: {
  label: string;
  display?: ReactNode; // shown instead of label, which stays the accessible name
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  unit: string;
  decimals?: number;
  onChange: (v: number) => void;
  className?: string;
  plainLabel?: boolean; // a label in normal case, for symbols such as t_s
  labelWidth?: string;  // fixed label width, to align a column of sliders
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = () => {
    if (draft === null) return;
    const v = Number(draft);
    if (Number.isFinite(v)) onChange(Math.min(max, Math.max(min, v)));
    setDraft(null);
  };
  const isDefault = Math.abs(value - defaultValue) < step / 2;
  return (
    <div className={`flex items-center gap-2.5 ${className}`}>
      {plainLabel ? <span className={`shrink-0 text-xs leading-4 text-zinc-600 dark:text-zinc-400 ${labelWidth ?? ""}`}>{display ?? label}</span> : <Caption className={labelWidth}>{label}</Caption>}
      <Slider
        // The slider takes what the label, the value and the reset button leave, down to a narrow
        // phone (320 px), so that the row never runs past its panel.
        className="min-w-6 flex-1"
        min={min}
        max={max}
        step={step}
        value={value}
        label={label}
        onChange={onChange}
        onDoubleClick={() => onChange(defaultValue)}
      />
      <div className="flex h-7 items-center rounded-md border border-zinc-300 focus-within:border-blue-500 dark:border-zinc-700">
        <input
          className="h-full w-12 border-0 bg-transparent p-0 pr-1 text-right text-xs tabular-nums focus:ring-0 [&::-webkit-inner-spin-button]:appearance-none"
          type="number"
          min={min}
          max={max}
          step={step}
          value={draft ?? value.toFixed(decimals)}
          aria-label={unit.trim() ? `${label} (${unit.trim()})` : `${label}, value`}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter") commit();
            if (e.key === "Escape") setDraft(null);
          }}
        />
        {unit.trim() && <span className="pr-2 text-xs text-zinc-500">{unit.trim()}</span>}
      </div>
      <button
        type="button"
        title={`Reset to ${defaultValue.toFixed(decimals)}${unit.trim() ? ` ${unit.trim()}` : ""}`}
        aria-label={`Reset ${label}`}
        className={`${quietButton} shrink-0 px-1.5 ${isDefault ? "invisible" : ""}`}
        onClick={() => onChange(defaultValue)}
      >
        ↺
      </button>
    </div>
  );
}

// Marker colours of the two sides of the divider, shared by the image labels and the panels.
export const sideDot = ["bg-sky-400", "bg-amber-400"] as const;

export interface Metric {
  label: string;
  value: string;
  best?: boolean;
}

// What one side of a comparison shows: name, view and scores. Placed in a strip above the image
// rather than over it, so that nothing covers the image being compared.
// reserveRows: score rows kept even when a side has fewer, so that the strip, and the image under
// it, do not move when what a side shows changes.
function SideInfo({ side, title, subtitle, metrics = [], reserveRows = 0 }: { side: 0 | 1; title: string; subtitle?: string; metrics?: Metric[][]; reserveRows?: number }) {
  const right = side === 1;
  return (
    <div className={`flex min-w-0 flex-col gap-0.5 px-3 py-2 ${right ? `items-end border-l text-right ${divider}` : ""}`}>
      <div className={`flex max-w-full items-center gap-1.5 ${right ? "flex-row-reverse" : ""}`}>
        <span className={`h-2 w-2 shrink-0 rounded-full ${sideDot[side]}`} />
        <span className="truncate text-[13px] font-semibold text-zinc-900 dark:text-zinc-100">{title}</span>
        {subtitle && <span className="hidden truncate text-xs text-zinc-500 sm:inline dark:text-zinc-400">{subtitle}</span>}
      </div>
      {/* On phones the subtitle gets its own lines instead of being truncated next to the name. */}
      {/* Two lines are kept on phones, the longest subtitles. */}
      <div className="min-h-8 max-w-full text-xs leading-4 break-words text-zinc-500 sm:hidden dark:text-zinc-400">{subtitle}</div>
      {Array.from({ length: Math.max(0, reserveRows - metrics.length) }, (_, r) => <div key={`reserve${r}`} className="h-4" aria-hidden="true" />)}
      {metrics.map((row, r) => (
        <div key={r} className={`flex flex-wrap gap-x-2.5 text-[11px] leading-4 tabular-nums ${right ? "justify-end" : ""}`}>
          {row.map((m) => (
            <span key={m.label} className="whitespace-nowrap">
              <span className="text-zinc-500 dark:text-zinc-400">{m.label}</span>{" "}
              <span className={m.best ? "font-semibold text-emerald-600 dark:text-emerald-400" : "text-zinc-800 dark:text-zinc-200"}>{m.value}</span>
            </span>
          ))}
        </div>
      ))}
    </div>
  );
}

export interface SideDescription {
  title: string;
  subtitle?: string;
  metrics?: Metric[][];
}

// The strip above a comparison image: the left side on the left, the right side on the right.
// Without right, the strip describes one image across its width (the walkthrough).
export function SideInfoBar({ left, right, reserveRows = 0 }: { left: SideDescription; right?: SideDescription; reserveRows?: number }) {
  return (
    <div className={`grid ${right ? "grid-cols-2" : "grid-cols-1"} border-b bg-zinc-50/60 dark:bg-zinc-900 ${divider}`}>
      <SideInfo side={0} {...left} reserveRows={reserveRows} />
      {right && <SideInfo side={1} {...right} reserveRows={reserveRows} />}
    </div>
  );
}

// The comparison divider's handle, drawn over the image at the split position.
export function DividerHandle({ position }: { position: number }) {
  return (
    <div
      className="pointer-events-none absolute top-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-white/90 text-zinc-800 shadow-lg ring-1 ring-black/10"
      style={{ left: `${position * 100}%` }}
    >
      <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
        <path d="M9 6l-6 6 6 6M15 6l6 6-6 6" />
      </svg>
    </div>
  );
}

export function Kbd({ children }: { children: ReactNode }) {
  return (
    <kbd className="rounded border border-zinc-300 bg-zinc-50 px-1 font-sans text-[10px] font-medium text-zinc-600 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">
      {children}
    </kbd>
  );
}

// Text that changes, at the height of its longest variant: every variant takes the same grid cell
// and only the current one is visible, so that a card does not grow or shrink with the text.
export function StableText({ texts, index, className = "" }: { texts: ReactNode[]; index: number; className?: string }) {
  return (
    <div className={`grid grid-cols-1 ${className}`}>
      {texts.map((t, k) => (
        <div key={k} className={`col-start-1 row-start-1 ${k === index ? "" : "invisible"}`} aria-hidden={k === index ? undefined : true}>
          {t}
        </div>
      ))}
    </div>
  );
}

// An animated figure plays from its beginning each time it scrolls into view and pauses when it
// leaves: onEnter resets it and starts it, onLeave stops it. It plays also with reduced motion,
// which Windows reports whenever its animation effects are off: the figures step through a
// sequence the reader can pause, and the center-warping figure switches without a transition then.
export function usePlayInView(ref: RefObject<Element | null>, onEnter: () => void, onLeave: () => void) {
  const handlers = useRef({ onEnter, onLeave });
  handlers.current = { onEnter, onLeave };
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let inView = false;
    const io = new IntersectionObserver((entries) => {
      // One callback can carry several changes (leaving and coming back): the last one counts.
      const now = entries[entries.length - 1].intersectionRatio >= 0.4;
      if (now === inView) return;
      inView = now;
      if (now) handlers.current.onEnter();
      if (!now) handlers.current.onLeave();
    }, { threshold: [0, 0.4] });
    io.observe(el);
    return () => io.disconnect();
  }, [ref]);
}
