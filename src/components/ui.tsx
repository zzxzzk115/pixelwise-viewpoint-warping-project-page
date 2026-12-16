// Shared controls of the two viewers (live demo and static comparison), so that both use one
// control height, one accent colour and one way of choosing between options.
import { useState, type ReactNode } from "react";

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

export const selectClass =
  "h-8 rounded-md border border-zinc-300 bg-white py-0 pr-8 pl-2.5 text-sm text-zinc-900 focus:border-blue-500 focus:ring-1 focus:ring-blue-500 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100";

export const quietButton =
  "inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-xs font-medium whitespace-nowrap text-zinc-600 transition-colors hover:bg-zinc-100 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-white";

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
      <input
        className="h-1.5 min-w-12 flex-1 cursor-pointer accent-blue-600"
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-label={label}
        onChange={(e) => onChange(Number(e.target.value))}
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
        className={`${quietButton} px-1.5 ${isDefault ? "invisible" : ""}`}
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
function SideInfo({ side, title, subtitle, metrics = [] }: { side: 0 | 1; title: string; subtitle?: string; metrics?: Metric[][] }) {
  const right = side === 1;
  return (
    <div className={`flex min-w-0 flex-col gap-0.5 px-3 py-2 ${right ? `items-end border-l text-right ${divider}` : ""}`}>
      <div className={`flex max-w-full items-center gap-1.5 ${right ? "flex-row-reverse" : ""}`}>
        <span className={`h-2 w-2 shrink-0 rounded-full ${sideDot[side]}`} />
        <span className="truncate text-[13px] font-semibold text-zinc-900 dark:text-zinc-100">{title}</span>
        {subtitle && <span className="hidden truncate text-xs text-zinc-500 sm:inline dark:text-zinc-400">{subtitle}</span>}
      </div>
      {/* On phones the subtitle gets its own lines instead of being truncated next to the name. */}
      {subtitle && <div className="max-w-full text-xs leading-4 break-words text-zinc-500 sm:hidden dark:text-zinc-400">{subtitle}</div>}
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
export function SideInfoBar({ left, right }: { left: SideDescription; right: SideDescription }) {
  return (
    <div className={`grid grid-cols-2 border-b bg-zinc-50/60 dark:bg-zinc-900 ${divider}`}>
      <SideInfo side={0} {...left} />
      <SideInfo side={1} {...right} />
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
