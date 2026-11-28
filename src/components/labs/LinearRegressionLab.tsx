"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { LabButton, LabShell, Segmented, Slider, Toggle } from "@/components/lab/LabShell";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import { fitNormalEquation, mseLoss, predict, type LineWeights } from "@/lib/ml/linearRegression";
import { clamp, fmt, mulberry32 } from "@/lib/util";

type P = { id: number; x: number; y: number };

const VB = 420;
const PAD = 34;
const S = (VB - 2 * PAD) / 10;
const sx = (x: number) => PAD + x * S;
const sy = (y: number) => VB - PAD - y * S;

function makeData(rand: () => number, n = 9): P[] {
  const slope = 0.35 + rand() * 0.6;
  const icpt = 1 + rand() * 2.5;
  return Array.from({ length: n }, (_, i) => {
    const x = 0.8 + (i / (n - 1)) * 8.4 + (rand() - 0.5) * 0.6;
    const y = clamp(icpt + slope * x + (rand() - 0.5) * 2.6, 0.3, 9.7);
    return { id: i, x, y };
  });
}

/** Smoothly animates line weights toward a target. */
function useTween(target: LineWeights | null): LineWeights | null {
  const [cur, setCur] = useState<LineWeights | null>(target);
  const ref = useRef<LineWeights | null>(target);
  useEffect(() => {
    if (!target) {
      ref.current = null;
      return;
    }
    let raf = 0;
    const tick = () => {
      const c = ref.current ?? target;
      const n = { w0: c.w0 + (target.w0 - c.w0) * 0.2, w1: c.w1 + (target.w1 - c.w1) * 0.2 };
      const done = Math.abs(n.w0 - target.w0) < 1e-4 && Math.abs(n.w1 - target.w1) < 1e-4;
      ref.current = done ? target : n;
      setCur(ref.current);
      if (!done) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target]);
  return target ? (cur ?? target) : null;
}

export function LinearRegressionLab() {
  const store = useLiveStore();
  const active = useActiveToken();
  const [points, setPoints] = useState<P[]>(() => makeData(mulberry32(7)));
  const nextId = useRef(100);
  const [mode, setMode] = useState<"auto" | "manual">("auto");
  const [manual, setManual] = useState<LineWeights>({ w0: 1, w1: 0.2 });
  const [squares, setSquares] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);
  const drag = useRef<{ id: number; x0: number; y0: number; moved: boolean } | null>(null);

  const fit = useMemo(() => fitNormalEquation(points), [points]);
  const target = mode === "auto" ? fit : manual;
  const w = useTween(target);
  const J = target ? mseLoss(points, target) : NaN;
  const Jstar = fit ? mseLoss(points, fit) : NaN;
  const quality = mode === "manual" && fit && J > 0 ? clamp((Jstar + 1e-9) / (J + 1e-9), 0, 1) : 1;

  useEffect(() => {
    store.setValues({
      N: String(points.length),
      w0: target ? fmt(target.w0) : "—",
      w1: target ? fmt(target.w1) : "—",
      wvec: target ? `(${fmt(target.w0, 2)}, ${fmt(target.w1, 2)})` : "—",
      J: Number.isFinite(J) ? fmt(J) : "—",
      Jstar: Number.isFinite(Jstar) ? fmt(Jstar) : "—",
    });
  }, [store, points.length, target, J, Jstar]);

  const toData = (e: React.PointerEvent) => {
    const r = svgRef.current!.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * VB;
    const py = ((e.clientY - r.top) / r.height) * VB;
    return { x: clamp((px - PAD) / S, 0, 10), y: clamp((VB - PAD - py) / S, 0, 10), px, py };
  };

  const onDown = (e: React.PointerEvent<SVGSVGElement>) => {
    const t = e.target as Element;
    const idAttr = t.getAttribute("data-id");
    const d = toData(e);
    svgRef.current!.setPointerCapture(e.pointerId);
    if (idAttr !== null) {
      drag.current = { id: Number(idAttr), x0: d.px, y0: d.py, moved: false };
      return;
    }
    if (d.px < PAD - 10 || d.px > VB - PAD + 10 || d.py < PAD - 10 || d.py > VB - PAD + 10) return;
    const id = nextId.current++;
    setPoints((ps) => [...ps, { id, x: d.x, y: d.y }]);
  };

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const g = drag.current;
    if (!g) return;
    const d = toData(e);
    if (!g.moved && Math.hypot(d.px - g.x0, d.py - g.y0) < 4) return;
    g.moved = true;
    setPoints((ps) => ps.map((p) => (p.id === g.id ? { ...p, x: d.x, y: d.y } : p)));
  };

  const onUp = () => {
    const g = drag.current;
    drag.current = null;
    if (g && !g.moved) setPoints((ps) => ps.filter((p) => p.id !== g.id));
  };

  const randomize = () => {
    const data = makeData(Math.random, 6 + Math.floor(Math.random() * 6));
    setPoints(data.map((p) => ({ ...p, id: nextId.current++ })));
  };

  const hiRes = active === "res" || active === "loss" || active === "J";
  const hiLine = active === "yhat";
  const hiPts = active === "y" || active === "N" || active === "x";
  const showSquares = squares || active === "sq";

  const line = w && (
    <line
      x1={sx(0)}
      y1={sy(predict(w, 0))}
      x2={sx(10)}
      y2={sy(predict(w, 10))}
      stroke="var(--accent)"
      strokeWidth={hiLine ? 4 : 2.5}
      strokeLinecap="round"
      className="transition-[stroke-width] duration-300"
    />
  );

  return (
    <LabShell
      title="Hồi quy tuyến tính"
      hint="Click: thêm điểm · Kéo: di chuyển · Click vào điểm: xóa"
      toolbar={
        <>
          <LabButton onClick={randomize}>↻ Dữ liệu mới</LabButton>
          <LabButton onClick={() => setPoints([])}>Xóa hết</LabButton>
        </>
      }
      controls={
        <>
          <Segmented
            value={mode}
            onChange={(m) => {
              if (m === "manual" && fit) setManual({ w0: fit.w0 + 1.5, w1: fit.w1 - 0.3 });
              setMode(m);
            }}
            options={[
              { value: "auto", label: "Nghiệm đóng" },
              { value: "manual", label: "Tự chỉnh w" },
            ]}
          />
          {mode === "manual" ? (
            <div className="fade-in flex flex-col gap-1">
              <Slider label="Hệ số chặn" tex="w_0" tok="w0" value={manual.w0} min={-4} max={10} onChange={(v) => setManual((m) => ({ ...m, w0: v }))} />
              <Slider label="Độ dốc" tex="w_1" tok="w1" value={manual.w1} min={-2} max={3} onChange={(v) => setManual((m) => ({ ...m, w1: v }))} />
              <div className="px-2 pt-1">
                <div className="mb-1 flex justify-between text-[12px] text-muted">
                  <span>Độ khớp so với tối ưu</span>
                  <span className="font-mono text-ink">{Math.round(quality * 100)}%</span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-line">
                  <div
                    className="h-full rounded-full transition-[width,background] duration-500"
                    style={{ width: `${quality * 100}%`, background: quality > 0.98 ? "var(--green)" : "var(--ink)" }}
                  />
                </div>
              </div>
              <LabButton onClick={() => fit && setManual(fit)} disabled={!fit}>
                ✦ Nhảy tới nghiệm tối ưu
              </LabButton>
            </div>
          ) : (
            <p className="fade-in px-2 text-[12px] leading-relaxed text-muted">
              Đường thẳng luôn là nghiệm của phương trình chuẩn. Kéo một điểm và xem nó “kéo” đường hồi quy theo.
            </p>
          )}
          <div className="px-2 pt-1">
            <Toggle label="Hiện bình phương sai số" checked={squares} onChange={setSquares} />
          </div>
        </>
      }
      stats={[
        { label: "Số điểm N", value: String(points.length), tok: "N" },
        { label: "w₀ (hệ số chặn)", value: target ? fmt(target.w0) : "—", tok: "w0" },
        { label: "w₁ (độ dốc)", value: target ? fmt(target.w1) : "—", tok: "w1" },
        { label: "J(w)", value: Number.isFinite(J) ? fmt(J) : "—", tok: "loss", color: "var(--coral)" },
        ...(mode === "manual" ? [{ label: "J tối ưu", value: Number.isFinite(Jstar) ? fmt(Jstar) : "—", color: "var(--green)" }] : []),
      ]}
    >
      <svg
        ref={svgRef}
        viewBox={`0 0 ${VB} ${VB}`}
        className="block aspect-square w-full touch-none select-none"
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
      >
        <defs>
          <clipPath id="lr-clip">
            <rect x={PAD} y={PAD} width={VB - 2 * PAD} height={VB - 2 * PAD} />
          </clipPath>
        </defs>

        {/* grid */}
        <g>
          {Array.from({ length: 11 }, (_, i) => (
            <g key={i}>
              <line x1={sx(i)} y1={sy(0)} x2={sx(i)} y2={sy(10)} stroke="var(--line)" strokeWidth={i === 0 ? 1.4 : 0.7} />
              <line x1={sx(0)} y1={sy(i)} x2={sx(10)} y2={sy(i)} stroke="var(--line)" strokeWidth={i === 0 ? 1.4 : 0.7} />
              {i % 2 === 0 && (
                <>
                  <text x={sx(i)} y={sy(0) + 16} textAnchor="middle" className="fill-muted font-mono text-[10px]">
                    {i}
                  </text>
                  <text x={sx(0) - 10} y={sy(i) + 3} textAnchor="end" className="fill-muted font-mono text-[10px]">
                    {i}
                  </text>
                </>
              )}
            </g>
          ))}
          <text x={sx(10)} y={sy(0) - 6} textAnchor="end" className="fill-muted font-mono text-[11px] italic">x</text>
          <text x={sx(0) + 6} y={sy(10) + 12} className="fill-muted font-mono text-[11px] italic">y</text>
        </g>

        <g clipPath="url(#lr-clip)">
          {/* ghost optimum in manual mode */}
          {mode === "manual" && fit && (
            <line
              x1={sx(0)}
              y1={sy(predict(fit, 0))}
              x2={sx(10)}
              y2={sy(predict(fit, 10))}
              stroke="var(--green)"
              strokeWidth={1.5}
              strokeDasharray="5 6"
              opacity={0.7}
            />
          )}

          {/* squared errors */}
          {w &&
            showSquares &&
            points.map((p) => {
              const yh = predict(w, p.x);
              const side = Math.abs(p.y - yh) * S;
              const left = p.x > 5;
              return (
                <rect
                  key={`sq-${p.id}`}
                  x={left ? sx(p.x) - side : sx(p.x)}
                  y={Math.min(sy(p.y), sy(yh))}
                  width={side}
                  height={side}
                  fill="var(--coral)"
                  fillOpacity={hiRes ? 0.22 : 0.12}
                  stroke="var(--coral)"
                  strokeOpacity={0.5}
                  strokeWidth={0.8}
                  className="transition-[fill-opacity] duration-300"
                />
              );
            })}

          {/* residuals */}
          {w &&
            points.map((p) => (
              <line
                key={`r-${p.id}`}
                x1={sx(p.x)}
                y1={sy(p.y)}
                x2={sx(p.x)}
                y2={sy(predict(w, p.x))}
                stroke="var(--coral)"
                strokeWidth={hiRes ? 2.6 : 1.4}
                strokeDasharray={hiRes ? undefined : "3 3"}
                className="transition-all duration-300"
              />
            ))}

          {line}

          {/* slope triangle for w1, intercept marker for w0 */}
          {w && active === "w1" && (
            <g className="fade-in">
              <path
                d={`M${sx(4)},${sy(predict(w, 4))} L${sx(5)},${sy(predict(w, 4))} L${sx(5)},${sy(predict(w, 5))}`}
                fill="var(--accent-soft)"
                stroke="var(--accent)"
                strokeWidth={1.2}
              />
              <text x={sx(4.5)} y={sy(predict(w, 4)) + 14} textAnchor="middle" className="fill-accent font-mono text-[10px]">1</text>
              <text x={sx(5) + 6} y={(sy(predict(w, 4)) + sy(predict(w, 5))) / 2 + 3} className="fill-accent font-mono text-[10px]">
                w₁={fmt(w.w1, 2)}
              </text>
            </g>
          )}
        </g>
        {w && active === "w0" && (
          <g className="fade-in">
            <circle cx={sx(0)} cy={clamp(sy(predict(w, 0)), PAD, VB - PAD)} r={7} fill="none" stroke="var(--accent)" strokeWidth={2} />
            <text x={sx(0) + 12} y={clamp(sy(predict(w, 0)), PAD, VB - PAD) - 8} className="fill-accent font-mono text-[10px]">
              w₀={fmt(w.w0, 2)}
            </text>
          </g>
        )}

        {/* points */}
        {points.map((p, i) => (
          <g key={p.id}>
            {hiPts && <circle cx={sx(p.x)} cy={sy(p.y)} r={11} fill="var(--accent-soft)" className="pop" />}
            <circle
              data-id={p.id}
              cx={sx(p.x)}
              cy={sy(p.y)}
              r={6}
              fill="var(--ink)"
              stroke="var(--surface)"
              strokeWidth={2}
              className="pop cursor-grab transition-[r] duration-200 hover:[r:8]"
            />
            {active === "N" && (
              <text x={sx(p.x) + 9} y={sy(p.y) - 8} className="fill-ink-2 font-mono text-[9px]">
                {i + 1}
              </text>
            )}
          </g>
        ))}

        {!fit && (
          <text x={VB / 2} y={VB / 2} textAnchor="middle" className="fill-muted text-[13px]">
            Thêm ít nhất 2 điểm (khác hoành độ) để vẽ đường hồi quy
          </text>
        )}
      </svg>
    </LabShell>
  );
}
