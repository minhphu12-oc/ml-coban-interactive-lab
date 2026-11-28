"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { Tex } from "@/components/math/Tex";

/**
 * Minimalist self-playing + interactive mini visual in the Hero section:
 * shows a ball rolling down J(θ) = θ² while updating θ, ∇J(θ), and J(θ) in real time,
 * giving visitors an immediate feel for "math + motion" without clutter.
 */
const DOMAIN: [number, number] = [-3.2, 3.2];
const W = 380;
const H = 210;
const PAD = 24;

const sx = (x: number) => PAD + ((x - DOMAIN[0]) / (DOMAIN[1] - DOMAIN[0])) * (W - 2 * PAD);
const sy = (y: number) => H - PAD - (y / 11) * (H - 2 * PAD - 12);

const CURVE = (() => {
  const n = 120;
  let d = "";
  for (let i = 0; i <= n; i++) {
    const x = DOMAIN[0] + ((DOMAIN[1] - DOMAIN[0]) * i) / n;
    d += `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(x * x).toFixed(1)}`;
  }
  return d;
})();

export function HeroPreview() {
  const [theta, setTheta] = useState(2.75);
  const [eta, setEta] = useState(0.18);
  const [trail, setTrail] = useState<number[]>([2.75]);
  const [paused, setPaused] = useState(false);

  useEffect(() => {
    if (paused) return;
    const id = setInterval(() => {
      setTheta((cur) => {
        if (Math.abs(cur) < 0.05) {
          const restart = cur >= 0 ? -2.75 : 2.75;
          setTrail([restart]);
          return restart;
        }
        const next = cur - eta * (2 * cur);
        setTrail((t) => [...t.slice(-8), next]);
        return next;
      });
    }, 650);
    return () => clearInterval(id);
  }, [eta, paused]);

  const grad = 2 * theta;
  const loss = theta * theta;
  const cx = sx(theta);
  const cy = sy(loss);
  const nextTheta = theta - eta * grad;

  const handlePick = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const picked = Math.max(
      DOMAIN[0],
      Math.min(DOMAIN[1], DOMAIN[0] + ((px - PAD) / (W - 2 * PAD)) * (DOMAIN[1] - DOMAIN[0])),
    );
    setTheta(picked);
    setTrail([picked]);
  };

  return (
    <div
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      className="relative overflow-hidden rounded-3xl border border-line bg-surface p-5 shadow-[0_30px_80px_-45px_rgba(0,0,0,0.28)] transition-shadow duration-500 hover:shadow-[0_35px_90px_-40px_rgba(47,91,255,0.22)]"
    >
      <div className="mb-3 flex items-center justify-between text-xs">
        <div className="flex items-center gap-2">
          <span className="live-dot" />
          <span className="font-mono uppercase tracking-[0.16em] text-muted">Mô phỏng trực tiếp</span>
        </div>
        <span className="rounded-full bg-paper-2 px-2.5 py-0.5 font-mono text-[11px] text-muted">
          {paused ? "Đang giữ · click để thả θ" : "Tự động lặp"}
        </span>
      </div>

      {/* Formula bar */}
      <div className="mb-3 flex items-center justify-between rounded-2xl border border-line/80 bg-paper/70 px-4 py-2.5">
        <Tex className="text-sm">{"\\theta_{t+1} = \\theta_t - \\eta \\nabla J(\\theta_t)"}</Tex>
        <span className="font-mono text-xs text-accent">η = {eta.toFixed(2)}</span>
      </div>

      {/* Interactive SVG curve */}
      <svg
        viewBox={`0 0 ${W} ${H}`}
        onPointerDown={handlePick}
        className="block w-full cursor-crosshair select-none rounded-2xl bg-paper/40"
      >
        <defs>
          <linearGradient id="hero-curve-fill" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0" stopColor="var(--accent)" stopOpacity="0.10" />
            <stop offset="1" stopColor="var(--accent)" stopOpacity="0" />
          </linearGradient>
          <marker id="hero-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--accent)" />
          </marker>
        </defs>

        <line x1={PAD} y1={H - PAD} x2={W - PAD} y2={H - PAD} stroke="var(--line)" strokeWidth={1.2} />
        <line x1={sx(0)} y1={14} x2={sx(0)} y2={H - PAD} stroke="var(--line)" strokeDasharray="3 3" />

        <path d={`${CURVE} L${sx(DOMAIN[1])},${H - PAD} L${sx(DOMAIN[0])},${H - PAD} Z`} fill="url(#hero-curve-fill)" />
        <path d={CURVE} pathLength={1} fill="none" stroke="var(--ink)" strokeWidth={2} className="draw-path" />

        {/* Trail */}
        {trail.slice(0, -1).map((tVal, i) => (
          <circle
            key={i}
            cx={sx(tVal)}
            cy={sy(tVal * tVal)}
            r={3}
            fill="var(--accent)"
            opacity={0.2 + (i / trail.length) * 0.45}
          />
        ))}

        {/* Tangent line */}
        <line
          x1={sx(theta - 0.65)}
          y1={sy(loss - grad * 0.65)}
          x2={sx(theta + 0.65)}
          y2={sy(loss + grad * 0.65)}
          stroke="var(--coral)"
          strokeWidth={1.8}
          strokeLinecap="round"
          style={{ transition: "all 0.45s var(--ease-out)" }}
        />

        {/* Next step arrow */}
        {Math.abs(sx(nextTheta) - cx) > 3 && (
          <line
            x1={cx}
            y1={H - PAD - 8}
            x2={sx(Math.max(DOMAIN[0], Math.min(DOMAIN[1], nextTheta)))}
            y2={H - PAD - 8}
            stroke="var(--accent)"
            strokeWidth={2}
            markerEnd="url(#hero-arrow)"
            style={{ transition: "all 0.45s var(--ease-out)" }}
          />
        )}

        {/* Minimum dot */}
        <circle cx={sx(0)} cy={sy(0)} r={3.5} fill="var(--green)" />

        {/* Rolling ball */}
        <g style={{ transform: `translate(${cx}px, ${cy}px)`, transition: "transform 0.45s var(--ease-out)" }}>
          <circle r={11} fill="var(--accent)" opacity={0.16} />
          <circle r={6} fill="var(--ink)" stroke="var(--surface)" strokeWidth={2} />
        </g>
      </svg>

      {/* Live readout + quick eta pills */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-3 font-mono">
          <span className="text-muted">
            θ = <strong className="text-ink">{theta.toFixed(2).replace("-", "−")}</strong>
          </span>
          <span className="text-muted">
            ∇J = <strong className="text-coral">{grad.toFixed(2).replace("-", "−")}</strong>
          </span>
          <span className="text-muted">
            J = <strong className="text-ink">{loss.toFixed(2)}</strong>
          </span>
        </div>

        <div className="flex items-center gap-1">
          {[0.08, 0.18, 0.88].map((v) => (
            <button
              key={v}
              type="button"
              onClick={() => setEta(v)}
              className={`rounded-full px-2 py-0.5 font-mono text-[11px] transition-colors ${
                eta === v ? "bg-ink text-paper" : "bg-paper-2 text-muted hover:text-ink"
              }`}
            >
              η={v}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-3 flex items-center justify-between border-t border-line pt-3 text-xs text-muted">
        <span>Click lên parabol để thả điểm khởi tạo mới</span>
        <Link href="/learn/gradient-descent" className="arrow-link font-medium text-accent">
          Mở Lab đầy đủ <span className="arrow">→</span>
        </Link>
      </div>
    </div>
  );
}
