"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { renderTex } from "./Tex";
import { useLiveSnapshot, useLiveStore } from "./LiveStore";

export type TokenInfo = {
  /** Short name shown in the tooltip header, e.g. "Learning rate". */
  label: string;
  /** Plain-language meaning of the symbol. */
  desc: string;
  /** Key in the live store whose value should be shown next to the symbol. */
  live?: string;
  /** CSS color for this symbol. */
  color?: string;
};

type Tip = { key: string; x: number; y: number; w: number; pinned: boolean };

/**
 * KaTeX formula whose symbols are interactive.
 * Mark a symbol with  \tok{key}{...}  inside `tex`, then describe it in `tokens`.
 * Hovering a symbol highlights it, shows its meaning + current lab value,
 * and broadcasts it as the "active token" so labs can highlight the matching visual.
 */
export function InteractiveFormula({
  tex,
  tokens,
  caption,
  display = true,
}: {
  tex: string;
  tokens: Record<string, TokenInfo>;
  caption?: string;
  display?: boolean;
}) {
  const html = useMemo(() => renderTex(tex, display), [tex, display]);
  const box = useRef<HTMLDivElement>(null);
  const store = useLiveStore();
  const { values, active } = useLiveSnapshot();
  const [tip, setTip] = useState<Tip | null>(null);

  // Colour tokens once after render.
  useEffect(() => {
    box.current?.querySelectorAll<HTMLElement>("[data-tok]").forEach((el) => {
      const c = tokens[el.dataset.tok ?? ""]?.color;
      if (c) el.style.setProperty("--tok", c);
    });
  }, [html, tokens]);

  // Reflect the globally active token (it may come from the lab or another formula).
  useEffect(() => {
    const root = box.current;
    if (!root) return;
    let has = false;
    root.querySelectorAll<HTMLElement>("[data-tok]").forEach((el) => {
      const on = el.dataset.tok === active;
      el.classList.toggle("tok-active", on);
      has ||= on;
    });
    root.classList.toggle("formula-dim", has);
  }, [active, html]);

  const locate = (el: HTMLElement) => {
    const r = el.getBoundingClientRect();
    const b = box.current!.getBoundingClientRect();
    return { x: r.left - b.left + r.width / 2, y: r.bottom - b.top + 10, w: b.width };
  };

  const onOver = (e: React.MouseEvent) => {
    if (tip?.pinned) return;
    const el = (e.target as HTMLElement).closest<HTMLElement>("[data-tok]");
    const key = el?.dataset.tok;
    if (!el || !key || !tokens[key]) return;
    setTip({ key, ...locate(el), pinned: false });
    store.setActive(key);
  };

  const onOut = (e: React.MouseEvent) => {
    if (tip?.pinned) return;
    const to = e.relatedTarget as HTMLElement | null;
    if (to && box.current?.contains(to) && to.closest("[data-tok]")) return;
    if ((e.target as HTMLElement).closest("[data-tok]")) {
      setTip(null);
      store.setActive(null);
    }
  };

  const onClick = (e: React.MouseEvent) => {
    const el = (e.target as HTMLElement).closest<HTMLElement>("[data-tok]");
    const key = el?.dataset.tok;
    if (!el || !key || !tokens[key]) {
      setTip(null);
      store.setActive(null);
      return;
    }
    if (tip?.pinned && tip.key === key) {
      setTip(null);
      store.setActive(null);
      return;
    }
    setTip({ key, ...locate(el), pinned: true });
    store.setActive(key);
  };

  const info = tip ? tokens[tip.key] : null;
  const live = info?.live ? values[info.live] : undefined;

  return (
    <figure className="group relative my-6">
      <div
        ref={box}
        onMouseOver={onOver}
        onMouseOut={onOut}
        onClick={onClick}
        className="relative overflow-visible rounded-2xl border border-line bg-surface px-5 py-6 text-center transition-shadow duration-500 hover:shadow-[0_10px_40px_-20px_rgba(0,0,0,0.28)] sm:px-8"
      >
        <div className="overflow-x-auto" dangerouslySetInnerHTML={{ __html: html }} />
        {info && tip && (
          <div
            key={tip.key}
            className="fade-in pointer-events-none absolute z-20 w-64 -translate-x-1/2 rounded-xl border border-line px-4 py-3 text-left text-sm shadow-xl"
            style={{
              left: Math.min(Math.max(tip.x, 136), tip.w - 136),
              top: tip.y,
              background: "var(--tooltip-bg)",
              color: "var(--tooltip-fg)",
            }}
          >
            <div className="mb-1 flex items-center justify-between gap-3">
              <span className="font-semibold" style={{ color: info.color ? lighten(info.color) : undefined }}>
                {info.label}
              </span>
              {tip.pinned && <span className="text-[10px] uppercase tracking-wider opacity-60">đã ghim</span>}
            </div>
            <p className="leading-relaxed opacity-85">{info.desc}</p>
            {info.live && (
              <div className="mt-2 flex items-center justify-between rounded-lg bg-white/10 px-2.5 py-1.5 font-mono text-xs">
                <span className="opacity-65">giá trị trong lab</span>
                <span>{live ?? "—"}</span>
              </div>
            )}
          </div>
        )}
      </div>
      {caption && (
        <figcaption className="mt-2 flex items-center justify-center gap-2 text-xs text-muted">
          <span className="inline-block h-1.5 w-1.5 rounded-full bg-accent transition-transform group-hover:scale-150" />
          {caption}
        </figcaption>
      )}
    </figure>
  );
}

function lighten(c: string) {
  return `color-mix(in srgb, ${c} 55%, white)`;
}
