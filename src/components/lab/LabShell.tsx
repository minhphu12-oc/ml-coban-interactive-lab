"use client";

import type { ReactNode } from "react";
import { Tex } from "@/components/math/Tex";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";

/* ---------------- Buttons ---------------- */

export function LabButton({
  children,
  onClick,
  variant = "ghost",
  disabled,
  title,
}: {
  children: ReactNode;
  onClick: () => void;
  variant?: "primary" | "ghost";
  disabled?: boolean;
  title?: string;
}) {
  const base =
    "inline-flex h-8 items-center gap-1.5 rounded-full px-3 text-[13px] font-medium transition-all duration-200 active:scale-95 disabled:pointer-events-none disabled:opacity-40";
  const styles =
    variant === "primary"
      ? "bg-ink text-paper hover:bg-accent hover:text-white"
      : "border border-line bg-surface text-ink-2 hover:border-ink/30 hover:text-ink";
  return (
    <button type="button" title={title} onClick={onClick} disabled={disabled} className={`${base} ${styles}`}>
      {children}
    </button>
  );
}

/* ---------------- Segmented control ---------------- */

export function Segmented<T extends string>({
  value,
  options,
  onChange,
}: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <div className="flex w-full rounded-full border border-line bg-paper-2 p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          onClick={() => onChange(o.value)}
          className={`flex-1 rounded-full px-2.5 py-1 text-[12px] font-medium transition-all duration-300 ${
            value === o.value ? "bg-surface text-ink shadow-sm" : "text-muted hover:text-ink"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/* ---------------- Toggle ---------------- */

export function Toggle({
  label,
  checked,
  onChange,
}: {
  label: ReactNode;
  checked: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <label className="flex cursor-pointer items-center justify-between gap-3 text-[13px] text-ink-2">
      <span>{label}</span>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative h-5 w-9 rounded-full transition-colors duration-300 ${checked ? "bg-accent" : "bg-line"}`}
      >
        <span
          className={`absolute top-0.5 left-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform duration-300 ${
            checked ? "translate-x-4" : ""
          }`}
        />
      </button>
    </label>
  );
}

/* ---------------- Slider ---------------- */

export function Slider({
  label,
  tex,
  tok,
  value,
  min,
  max,
  step = 0.01,
  log = false,
  format = (v) => v.toFixed(2),
  onChange,
}: {
  label: string;
  tex?: string;
  tok?: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  log?: boolean;
  format?: (v: number) => string;
  onChange: (v: number) => void;
}) {
  const store = useLiveStore();
  const active = useActiveToken();
  const toPos = (v: number) => (log ? Math.log10(v) : v);
  const fromPos = (p: number) => (log ? 10 ** p : p);
  const lo = toPos(min);
  const hi = toPos(max);
  const pos = toPos(value);
  const fill = ((pos - lo) / (hi - lo)) * 100;
  const isActive = tok && active === tok;

  return (
    <div
      className={`rounded-xl px-2 py-1.5 transition-colors duration-300 ${isActive ? "bg-accent-soft" : ""}`}
      onMouseEnter={() => tok && store.setActive(tok)}
      onMouseLeave={() => tok && store.setActive(null)}
    >
      <div className="mb-1.5 flex items-baseline justify-between text-[13px]">
        <span className="text-ink-2">
          {label} {tex && <Tex className="ml-1 text-ink">{tex}</Tex>}
        </span>
        <span className="font-mono text-[12px] tabular-nums text-ink">{format(value)}</span>
      </div>
      <input
        type="range"
        className="slider"
        min={lo}
        max={hi}
        step={log ? (hi - lo) / 400 : step}
        value={pos}
        onChange={(e) => onChange(fromPos(parseFloat(e.target.value)))}
        style={{ "--fill": `${fill}%` } as React.CSSProperties}
      />
    </div>
  );
}

/* ---------------- Stats ---------------- */

export type Stat = { label: ReactNode; value: string; tok?: string; color?: string };

export function StatList({ stats }: { stats: Stat[] }) {
  const store = useLiveStore();
  const active = useActiveToken();
  return (
    <dl className="divide-y divide-line overflow-hidden rounded-xl border border-line bg-surface">
      {stats.map((s, i) => {
        const on = s.tok && s.tok === active;
        return (
          <div
            key={i}
            onMouseEnter={() => s.tok && store.setActive(s.tok)}
            onMouseLeave={() => s.tok && store.setActive(null)}
            className={`flex items-center justify-between gap-3 px-3 py-2 text-[13px] transition-colors duration-300 ${
              on ? "bg-accent-soft" : ""
            } ${s.tok ? "cursor-default" : ""}`}
          >
            <dt className="flex items-center gap-2 text-muted">
              {s.color && <span className="h-2 w-2 rounded-full" style={{ background: s.color }} />}
              {s.label}
            </dt>
            <dd className="font-mono tabular-nums text-ink">{s.value}</dd>
          </div>
        );
      })}
    </dl>
  );
}

/* ---------------- Shell ---------------- */

export function LabShell({
  title,
  hint,
  toolbar,
  controls,
  stats,
  badge,
  children,
}: {
  title: string;
  hint?: ReactNode;
  toolbar?: ReactNode;
  controls?: ReactNode;
  stats?: Stat[];
  badge?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="overflow-hidden rounded-3xl border border-line bg-surface shadow-[0_30px_80px_-50px_rgba(0,0,0,0.4)]">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="live-dot" />
          <span className="font-mono text-[11px] uppercase tracking-[0.18em] text-muted">Lab</span>
          <h3 className="text-sm font-semibold">{title}</h3>
          {badge}
        </div>
        <div className="flex flex-wrap items-center gap-1.5">{toolbar}</div>
      </header>
      <div className="grid lg:grid-cols-[minmax(0,1fr)_300px]">
        <div className="relative border-b border-line bg-paper/50 lg:border-r lg:border-b-0">
          {children}
          {hint && (
            <div className="pointer-events-none absolute bottom-3 left-3 rounded-full border border-line bg-surface/90 px-3 py-1 text-[11px] text-muted backdrop-blur">
              {hint}
            </div>
          )}
        </div>
        <aside className="flex flex-col gap-4 p-4">
          {controls && <div className="flex flex-col gap-2">{controls}</div>}
          {stats && <StatList stats={stats} />}
        </aside>
      </div>
    </section>
  );
}
