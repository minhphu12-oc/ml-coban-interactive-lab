"use client";

import { useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import { svd2x2, svdJacobi, truncateSVD } from "@/lib/ml/g4";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";

/* ---------------- Deterministic 12×12 Grayscale Patterns ---------------- */

type PatternKey = "smiley" | "letterA" | "heart";

const PATTERNS: Record<PatternKey, { label: string; grid: number[][] }> = {
  smiley: {
    label: "☺ Mặt cười",
    grid: [
      [0.05, 0.05, 0.20, 0.55, 0.80, 0.85, 0.85, 0.80, 0.55, 0.20, 0.05, 0.05],
      [0.05, 0.30, 0.78, 0.92, 0.70, 0.60, 0.60, 0.70, 0.92, 0.78, 0.30, 0.05],
      [0.20, 0.78, 0.65, 0.40, 0.35, 0.35, 0.35, 0.35, 0.40, 0.65, 0.78, 0.20],
      [0.55, 0.90, 0.40, 0.95, 0.95, 0.30, 0.30, 0.95, 0.95, 0.40, 0.90, 0.55],
      [0.80, 0.68, 0.32, 0.95, 0.98, 0.30, 0.30, 0.98, 0.95, 0.32, 0.68, 0.80],
      [0.85, 0.58, 0.30, 0.32, 0.32, 0.45, 0.45, 0.32, 0.32, 0.30, 0.58, 0.85],
      [0.85, 0.58, 0.35, 0.28, 0.30, 0.45, 0.45, 0.30, 0.28, 0.35, 0.58, 0.85],
      [0.80, 0.68, 0.88, 0.45, 0.25, 0.25, 0.25, 0.25, 0.45, 0.88, 0.68, 0.80],
      [0.55, 0.90, 0.45, 0.92, 0.82, 0.75, 0.75, 0.82, 0.92, 0.45, 0.90, 0.55],
      [0.20, 0.78, 0.62, 0.42, 0.88, 0.95, 0.95, 0.88, 0.42, 0.62, 0.78, 0.20],
      [0.05, 0.30, 0.78, 0.92, 0.72, 0.62, 0.62, 0.72, 0.92, 0.78, 0.30, 0.05],
      [0.05, 0.05, 0.20, 0.55, 0.80, 0.85, 0.85, 0.80, 0.55, 0.20, 0.05, 0.05],
    ],
  },
  letterA: {
    label: "A Chữ cái",
    grid: [
      [0.05, 0.05, 0.05, 0.05, 0.35, 0.92, 0.92, 0.35, 0.05, 0.05, 0.05, 0.05],
      [0.05, 0.05, 0.05, 0.30, 0.88, 0.95, 0.95, 0.88, 0.30, 0.05, 0.05, 0.05],
      [0.05, 0.05, 0.15, 0.78, 0.90, 0.35, 0.35, 0.90, 0.78, 0.15, 0.05, 0.05],
      [0.05, 0.05, 0.55, 0.95, 0.45, 0.10, 0.10, 0.45, 0.95, 0.55, 0.05, 0.05],
      [0.05, 0.20, 0.85, 0.85, 0.15, 0.08, 0.08, 0.15, 0.85, 0.85, 0.20, 0.05],
      [0.05, 0.45, 0.95, 0.65, 0.15, 0.08, 0.08, 0.15, 0.65, 0.95, 0.45, 0.05],
      [0.05, 0.65, 0.95, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.95, 0.65, 0.05],
      [0.10, 0.85, 0.95, 0.88, 0.85, 0.85, 0.85, 0.85, 0.88, 0.95, 0.85, 0.10],
      [0.20, 0.95, 0.80, 0.20, 0.10, 0.10, 0.10, 0.10, 0.20, 0.80, 0.95, 0.20],
      [0.35, 0.95, 0.60, 0.08, 0.05, 0.05, 0.05, 0.05, 0.08, 0.60, 0.95, 0.35],
      [0.45, 0.95, 0.40, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.40, 0.95, 0.45],
      [0.20, 0.60, 0.15, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.15, 0.60, 0.20],
    ],
  },
  heart: {
    label: "♥ Trái tim",
    grid: [
      [0.04, 0.08, 0.35, 0.65, 0.45, 0.08, 0.08, 0.45, 0.65, 0.35, 0.08, 0.04],
      [0.08, 0.55, 0.92, 0.98, 0.88, 0.42, 0.42, 0.88, 0.98, 0.92, 0.55, 0.08],
      [0.25, 0.88, 0.98, 0.95, 0.95, 0.85, 0.85, 0.95, 0.95, 0.98, 0.88, 0.25],
      [0.35, 0.95, 0.98, 0.92, 0.90, 0.95, 0.95, 0.90, 0.92, 0.98, 0.95, 0.35],
      [0.28, 0.90, 0.96, 0.92, 0.88, 0.90, 0.90, 0.88, 0.92, 0.96, 0.90, 0.28],
      [0.12, 0.72, 0.95, 0.94, 0.90, 0.88, 0.88, 0.90, 0.94, 0.95, 0.72, 0.12],
      [0.05, 0.35, 0.85, 0.96, 0.92, 0.90, 0.90, 0.92, 0.96, 0.85, 0.35, 0.05],
      [0.04, 0.10, 0.52, 0.90, 0.96, 0.94, 0.94, 0.96, 0.90, 0.52, 0.10, 0.04],
      [0.04, 0.04, 0.18, 0.65, 0.94, 0.96, 0.96, 0.94, 0.65, 0.18, 0.04, 0.04],
      [0.04, 0.04, 0.05, 0.25, 0.78, 0.95, 0.95, 0.78, 0.25, 0.05, 0.04, 0.04],
      [0.04, 0.04, 0.04, 0.06, 0.38, 0.82, 0.82, 0.38, 0.06, 0.04, 0.04, 0.04],
      [0.04, 0.04, 0.04, 0.04, 0.08, 0.35, 0.35, 0.08, 0.04, 0.04, 0.04, 0.04],
    ],
  },
};

function PixelGridSVG({
  matrix,
  mode = "gray",
  highlight,
}: {
  matrix: number[][];
  mode?: "gray" | "residual";
  highlight?: boolean;
}) {
  const N = matrix.length;
  return (
    <svg
      viewBox={`0 0 ${N} ${N}`}
      className={`block aspect-square w-full overflow-hidden rounded-xl border transition-all ${
        highlight ? "border-accent ring-2 ring-accent/35" : "border-line"
      }`}
    >
      {matrix.map((row, r) =>
        row.map((val, c) => {
          let fill: string;
          if (mode === "gray") {
            const pct = Math.round(clamp(val, 0, 1) * 100);
            fill = `color-mix(in srgb, var(--ink) ${pct}%, var(--paper))`;
          } else {
            const mag = Math.round(clamp(Math.abs(val) * 180, 0, 100));
            const tint = val >= 0 ? "var(--accent)" : "var(--coral)";
            fill = `color-mix(in srgb, ${tint} ${mag}%, var(--paper))`;
          }
          return <rect key={`${r}-${c}`} x={c} y={r} width={1.03} height={1.03} fill={fill} />;
        }),
      )}
    </svg>
  );
}

/* ---------------- Geometry Stage Helper ---------------- */

function GeometryStageSVG({
  title,
  subtitle,
  transformPt,
  vec1,
  vec2,
  highlight,
}: {
  title: string;
  subtitle: string;
  transformPt: (x: number, y: number) => [number, number];
  vec1: [number, number];
  vec2: [number, number];
  highlight?: boolean;
}) {
  const VB = 160;
  const C = VB / 2;
  const SCALE = 24;
  const toSvg = (x: number, y: number): [number, number] => [C + x * SCALE, C - y * SCALE];

  const circlePts = Array.from({ length: 65 }, (_, idx) => {
    const ang = (idx / 64) * Math.PI * 2;
    const [tx, ty] = transformPt(Math.cos(ang), Math.sin(ang));
    const [sx, sy] = toSvg(tx, ty);
    return `${sx.toFixed(1)},${sy.toFixed(1)}`;
  }).join(" ");

  const [v1x, v1y] = toSvg(vec1[0], vec1[1]);
  const [v2x, v2y] = toSvg(vec2[0], vec2[1]);

  return (
    <div
      className={`flex flex-col rounded-2xl border p-2.5 transition-all ${
        highlight ? "border-accent bg-accent-soft/30" : "border-line bg-surface"
      }`}
    >
      <div className="mb-1 flex items-baseline justify-between px-1">
        <span className="text-[12px] font-semibold text-ink">{title}</span>
        <span className="font-mono text-[10px] text-muted">{subtitle}</span>
      </div>
      <svg viewBox={`0 0 ${VB} ${VB}`} className="block aspect-square w-full rounded-xl bg-paper/70">
        {/* Axes */}
        <line x1={8} y1={C} x2={VB - 8} y2={C} stroke="var(--line)" strokeWidth={1} />
        <line x1={C} y1={8} x2={C} y2={VB - 8} stroke="var(--line)" strokeWidth={1} />
        <circle
          cx={C}
          cy={C}
          r={SCALE}
          fill="none"
          stroke="var(--line)"
          strokeWidth={0.9}
          strokeDasharray="3 3"
        />

        {/* Transformed unit circle */}
        <polygon
          points={circlePts}
          fill="var(--accent-soft)"
          stroke="var(--ink)"
          strokeWidth={1.6}
        />

        {/* Principal axis 1 */}
        <line x1={C} y1={C} x2={v1x} y2={v1y} stroke="var(--accent)" strokeWidth={2.4} strokeLinecap="round" />
        <circle cx={v1x} cy={v1y} r={3.2} fill="var(--accent)" />

        {/* Principal axis 2 */}
        <line x1={C} y1={C} x2={v2x} y2={v2y} stroke="var(--coral)" strokeWidth={2.2} strokeLinecap="round" />
        <circle cx={v2x} cy={v2y} r={3.2} fill="var(--coral)" />
      </svg>
    </div>
  );
}

/* ---------------- Dual-mode SVD Lab ---------------- */

function SvdLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [tab, setTab] = useState<"compress" | "geometry">("compress");
  const [pattern, setPattern] = useState<PatternKey>("smiley");
  const [rankK, setRankK] = useState<number>(3);

  // 2×2 matrix for Tab 2
  const [m2, setM2] = useState<[[number, number], [number, number]]>([
    [1.8, 0.9],
    [0.4, 1.2],
  ]);

  const A12 = PATTERNS[pattern].grid;
  const fullSvd12 = useMemo(() => svdJacobi(A12), [A12]);
  const trunc = useMemo(() => truncateSVD(A12, rankK, fullSvd12), [A12, rankK, fullSvd12]);

  const geo = useMemo(() => svd2x2(m2), [m2]);

  useEffect(() => {
    if (tab === "compress") {
      store.setValues({
        k: String(trunc.k),
        r: String(trunc.svd.S.length),
        sigi: `σ₁=${fmt(trunc.svd.S[0] ?? 0, 2)}, σ_${trunc.k}=${fmt(trunc.svd.S[trunc.k - 1] ?? 0, 2)}`,
        errF: fmt(trunc.frobeniusErrorSq, 3),
        energy: `${(trunc.energyRatio * 100).toFixed(1)}%`,
      });
    } else {
      store.setValues({
        k: "2",
        r: "2",
        sigi: `σ₁=${fmt(geo.S[0], 2)}, σ₂=${fmt(geo.S[1], 2)}`,
        errF: "0.000",
        energy: "100.0%",
      });
    }
  }, [store, tab, trunc, geo]);

  const maxSigma = Math.max(0.01, trunc.svd.S[0] ?? 1);

  return (
    <LabShell
      title="Phòng Lab Phân tích Suy biến (SVD)"
      hint={
        tab === "compress"
          ? "Kéo hạng k ∈ [1..12] để quan sát định lý Eckart–Young nén bức ảnh chỉ bằng vài trị suy biến đầu"
          : "Theo dõi đường tròn đơn vị biến thành elip qua 3 phép biến đổi sơ cấp Vᵀ → Σ → U"
      }
      toolbar={
        tab === "compress" ? (
          <>
            {(Object.keys(PATTERNS) as PatternKey[]).map((key) => (
              <LabButton
                key={key}
                variant={pattern === key ? "primary" : "ghost"}
                onClick={() => setPattern(key)}
              >
                {PATTERNS[key].label}
              </LabButton>
            ))}
          </>
        ) : (
          <>
            <LabButton
              onClick={() =>
                setM2([
                  [1.8, 0.9],
                  [0.4, 1.2],
                ])
              }
            >
              Kéo xiên (Shear)
            </LabButton>
            <LabButton
              onClick={() =>
                setM2([
                  [1.6, -1.1],
                  [1.1, 0.8],
                ])
              }
            >
              Xoay + Giãn
            </LabButton>
            <LabButton
              onClick={() =>
                setM2([
                  [1.6, 0.8],
                  [0.8, 0.4],
                ])
              }
            >
              Suy biến hạng 1
            </LabButton>
          </>
        )
      }
      controls={
        <>
          <Segmented
            value={tab}
            onChange={setTab}
            options={[
              { value: "compress", label: "Nén ảnh hạng k" },
              { value: "geometry", label: "Hình học UΣVᵀ" },
            ]}
          />

          {tab === "compress" ? (
            <div className="fade-in flex flex-col gap-2">
              <Slider
                label="Hạng cắt cụt"
                tex="k"
                tok="k"
                value={rankK}
                min={1}
                max={12}
                step={1}
                format={(v) => `${Math.round(v)} / 12`}
                onChange={(v) => setRankK(Math.round(v))}
              />
              <div className="flex flex-wrap gap-1.5 px-1">
                {[1, 2, 3, 5, 12].map((presetK) => (
                  <LabButton
                    key={presetK}
                    variant={rankK === presetK ? "primary" : "ghost"}
                    onClick={() => setRankK(presetK)}
                  >
                    k={presetK}
                  </LabButton>
                ))}
              </div>
              <p className="px-2 text-[12px] leading-relaxed text-muted">
                Lưu ý: khi <Tex>{"k \\ge 6"}</Tex>, số số thực lưu <Tex>{"k(M+N+1)"}</Tex> trên lưới nhỏ{" "}
                <Tex>{"12\\times 12"}</Tex> vượt 144, nhưng trên ảnh lớn <Tex>{"1000\\times 1000"}</Tex> với{" "}
                <Tex>{"k=30"}</Tex>, dung lượng chỉ bằng <strong>6%</strong> ảnh gốc!
              </p>
            </div>
          ) : (
            <div className="fade-in flex flex-col gap-1">
              <Slider
                label="Phần tử a₁₁"
                value={m2[0][0]}
                min={-2.2}
                max={2.2}
                step={0.05}
                onChange={(v) => setM2((prev) => [[v, prev[0][1]], prev[1]])}
              />
              <Slider
                label="Phần tử a₁₂"
                value={m2[0][1]}
                min={-2.2}
                max={2.2}
                step={0.05}
                onChange={(v) => setM2((prev) => [[prev[0][0], v], prev[1]])}
              />
              <Slider
                label="Phần tử a₂₁"
                value={m2[1][0]}
                min={-2.2}
                max={2.2}
                step={0.05}
                onChange={(v) => setM2((prev) => [prev[0], [v, prev[1][1]]])}
              />
              <Slider
                label="Phần tử a₂₂"
                value={m2[1][1]}
                min={-2.2}
                max={2.2}
                step={0.05}
                onChange={(v) => setM2((prev) => [prev[0], [prev[1][0], v]])}
              />
            </div>
          )}
        </>
      }
      stats={
        tab === "compress"
          ? [
              { label: "Hạng xấp xỉ k", value: `${trunc.k} / 12`, tok: "k", color: ACCENT },
              {
                label: "Năng lượng giữ lại",
                value: `${(trunc.energyRatio * 100).toFixed(2)}%`,
                tok: "energy",
                color: GREEN,
              },
              {
                label: "Sai số ‖A − Aₖ‖_F²",
                value: fmt(trunc.frobeniusErrorSq, 3),
                tok: "errF",
                color: CORAL,
              },
              {
                label: "Số tham số k(M+N+1)",
                value: `${trunc.compressedParams} vs ${trunc.originalParams}`,
                color: AMBER,
              },
            ]
          : [
              { label: "Trị suy biến σ₁", value: fmt(geo.S[0], 3), tok: "sigi", color: ACCENT },
              { label: "Trị suy biến σ₂", value: fmt(geo.S[1], 3), tok: "sigi", color: CORAL },
              {
                label: "Định thức |det(A)| = σ₁σ₂",
                value: fmt(geo.S[0] * geo.S[1], 3),
                color: GREEN,
              },
              {
                label: "Số điều kiện σ₁/σ₂",
                value: geo.S[1] > 1e-4 ? fmt(geo.S[0] / geo.S[1], 2) : "∞ (suy biến)",
                color: PURPLE,
              },
            ]
      }
    >
      {tab === "compress" ? (
        <div className="fade-in flex flex-col gap-4 p-4 sm:p-5">
          {/* 3 Image Grids */}
          <div className="grid grid-cols-3 gap-3 sm:gap-4">
            <div>
              <div className="mb-1.5 flex items-center justify-between text-[11.5px]">
                <span className="font-semibold text-ink">Ảnh gốc A</span>
                <span className="font-mono text-[10px] text-muted">12×12</span>
              </div>
              <PixelGridSVG matrix={A12} highlight={active === "A"} />
            </div>

            <div>
              <div className="mb-1.5 flex items-center justify-between text-[11.5px]">
                <span className="font-semibold text-accent">Tái tạo A_{trunc.k}</span>
                <span className="font-mono text-[10px] text-green">
                  {(trunc.energyRatio * 100).toFixed(1)}%
                </span>
              </div>
              <PixelGridSVG matrix={trunc.Ak} highlight={active === "Ak"} />
            </div>

            <div>
              <div className="mb-1.5 flex items-center justify-between text-[11.5px]">
                <span className="font-semibold text-coral">Phần dư A − A_{trunc.k}</span>
                <span className="font-mono text-[10px] text-muted">lỗi còn lại</span>
              </div>
              <PixelGridSVG
                matrix={trunc.residual}
                mode="residual"
                highlight={active === "errF"}
              />
            </div>
          </div>

          {/* Singular Value Bar Chart */}
          <div className="rounded-2xl border border-line bg-surface p-3.5">
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-[12px]">
              <span className="font-semibold text-ink">
                Phổ trị suy biến <Tex>{"\\sigma_1 \\ge \\sigma_2 \\ge \\dots \\ge \\sigma_{12}"}</Tex>
              </span>
              <span className="font-mono text-[11px] text-muted">
                Giữ {trunc.k} thanh xanh · Bỏ {12 - trunc.k} thanh xám
              </span>
            </div>

            <div className="grid grid-cols-12 items-end gap-1.5 pt-2" style={{ height: 108 }}>
              {trunc.svd.S.map((sig, idx) => {
                const kept = idx < trunc.k;
                const hPct = clamp((sig / maxSigma) * 100, 2, 100);
                return (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => setRankK(idx + 1)}
                    title={`σ_${idx + 1} = ${sig.toFixed(3)} (bấm để chọn k = ${idx + 1})`}
                    className="group flex h-full flex-col items-center justify-end"
                  >
                    <span className="mb-1 font-mono text-[9px] text-muted group-hover:text-ink">
                      {sig.toFixed(1)}
                    </span>
                    <div className="flex w-full flex-1 items-end">
                      <div
                        className="w-full rounded-t-md transition-all duration-300"
                        style={{
                          height: `${hPct}%`,
                          background: kept ? ACCENT : "var(--line)",
                        }}
                      />
                    </div>
                    <span
                      className={`mt-1 font-mono text-[9.5px] ${
                        kept ? "font-semibold text-accent" : "text-muted"
                      }`}
                    >
                      σ{idx + 1}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      ) : (
        <div className="fade-in grid gap-3 p-4 sm:grid-cols-2 sm:p-5">
          {/* Stage 0: Unit Circle + V */}
          <GeometryStageSVG
            title="0. Không gian đầu vào x"
            subtitle="Đường tròn ‖x‖₂ = 1 & cột V"
            transformPt={(x, y) => [x, y]}
            vec1={[geo.V[0][0], geo.V[1][0]]}
            vec2={[geo.V[0][1], geo.V[1][1]]}
            highlight={active === "VT" || active === "vi"}
          />

          {/* Stage 1: V^T x */}
          <GeometryStageSVG
            title="1. Sau phép quay/lật Vᵀx"
            subtitle="v₁ ↦ e₁, v₂ ↦ e₂"
            transformPt={(x, y) => [
              geo.V[0][0] * x + geo.V[1][0] * y,
              geo.V[0][1] * x + geo.V[1][1] * y,
            ]}
            vec1={[1, 0]}
            vec2={[0, 1]}
            highlight={active === "VT"}
          />

          {/* Stage 2: Σ V^T x */}
          <GeometryStageSVG
            title="2. Co giãn dọc trục Σ(Vᵀx)"
            subtitle={`σ₁=${fmt(geo.S[0], 2)}, σ₂=${fmt(geo.S[1], 2)}`}
            transformPt={(x, y) => [
              geo.S[0] * (geo.V[0][0] * x + geo.V[1][0] * y),
              geo.S[1] * (geo.V[0][1] * x + geo.V[1][1] * y),
            ]}
            vec1={[geo.S[0], 0]}
            vec2={[0, geo.S[1]]}
            highlight={active === "Sigma" || active === "sigi"}
          />

          {/* Stage 3: U Σ V^T x = A x */}
          <GeometryStageSVG
            title="3. Đầu ra UΣVᵀx = Ax"
            subtitle="Elip xoay theo σ₁u₁, σ₂u₂"
            transformPt={(x, y) => [
              m2[0][0] * x + m2[0][1] * y,
              m2[1][0] * x + m2[1][1] * y,
            ]}
            vec1={[geo.S[0] * geo.U[0][0], geo.S[0] * geo.U[1][0]]}
            vec2={[geo.S[1] * geo.U[0][1], geo.S[1] * geo.U[1][1]]}
            highlight={active === "U" || active === "ui" || active === "A"}
          />
        </div>
      )}
    </LabShell>
  );
}

/* ---------------- Pedagogy Content ---------------- */

const tokens: Record<string, TokenInfo> = {
  A: {
    label: "Ma trận bất kỳ A (m × n)",
    desc: "Mọi ma trận thực chữ nhật (dù không vuông, không đối xứng, suy biến) đều có phân tích SVD!",
    color: ACCENT,
  },
  U: {
    label: "Ma trận trực giao trái U",
    desc: "Các cột uᵢ tạo thành hệ trực chuẩn trong ℝᵐ (trị riêng của AAᵀ).",
    color: ACCENT,
  },
  Sigma: {
    label: "Ma trận đường chéo Σ",
    desc: "Chứa các trị suy biến không âm sắp giảm dần σ₁ ≥ σ₂ ≥ … ≥ 0 trên đường chéo chính.",
    color: GREEN,
  },
  VT: {
    label: "Ma trận trực giao phải Vᵀ",
    desc: "Các cột vᵢ của V tạo thành hệ trực chuẩn trong ℝⁿ (vector riêng của AᵀA).",
    color: PURPLE,
  },
  r: {
    label: "Hạng thực của ma trận r = rank(A)",
    desc: "Số lượng trị suy biến dương chặt (σᵢ > 0) chính bằng hạng đại số của A.",
    live: "r",
    color: AMBER,
  },
  sigi: {
    label: "Trị suy biến thứ i (σᵢ)",
    desc: "Cường độ co giãn dọc theo thành phần hạng-1 thứ i (σᵢ = √λᵢ(AᵀA)).",
    live: "sigi",
    color: GREEN,
  },
  ui: {
    label: "Vector suy biến trái uᵢ",
    desc: "Vector đơn vị cột thứ i của U (cỡ m × 1).",
    color: ACCENT,
  },
  vi: {
    label: "Vector suy biến phải vᵢᵀ",
    desc: "Hàng thứ i của Vᵀ — tích ngoài uᵢvᵢᵀ tạo ra một ma trận cơ sở hạng-1 có chuẩn Frobenius bằng 1.",
    color: PURPLE,
  },
  Ak: {
    label: "Xấp xỉ hạng k tốt nhất Aₖ",
    desc: "Tổng k ma trận hạng-1 lớn nhất đầu tiên.",
    color: ACCENT,
  },
  k: {
    label: "Hạng cắt cụt k",
    desc: "Số lượng trị suy biến giữ lại (1 ≤ k ≤ r).",
    live: "k",
    color: ACCENT,
  },
  errF: {
    label: "Sai số xấp xỉ bình phương ‖A − Aₖ‖_F²",
    desc: "Bằng tổng bình phương các trị suy biến bị cắt bỏ ∑_{i>k} σᵢ².",
    live: "errF",
    color: CORAL,
  },
  energy: {
    label: "Tỉ lệ năng lượng giữ lại η(k)",
    desc: "Phần trăm bình phương chuẩn Frobenius của A được bảo toàn trong Aₖ.",
    live: "energy",
    color: GREEN,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Nếu phải chọn một định lý duy nhất được mệnh danh là <strong>“Viên ngọc quý của Đại số tuyến tính”</strong>{" "}
        trong Khoa học dữ liệu, đó chắc chắn là <strong>Singular Value Decomposition (SVD)</strong> — chủ đề mở màn Phần
        VI (Giảm chiều dữ liệu, Chương 26 sách <em>Machine Learning cơ bản</em>).
      </P>
      <P>
        Phân tích trị riêng (Eigendecomposition) chỉ áp dụng được cho <em>ma trận vuông</em> và thậm chí không phải ma
        trận vuông nào cũng chéo hóa được. Ngược lại, SVD khẳng định <strong>mọi ma trận chữ nhật thực bất kỳ</strong>{" "}
        <Tex>{"\\mathbf{A} \\in \\mathbb{R}^{m\\times n}"}</Tex> đều luôn phân tích được thành 3 phép biến đổi hình học
        thuần khiết: <strong>Quay/Lật (<Tex>{"\\mathbf{V}^T"}</Tex>) → Co giãn dọc trục (<Tex>{"\\boldsymbol{\\Sigma}"}</Tex>) → Quay/Lật (<Tex>{"\\mathbf{U}"}</Tex>)</strong>!
      </P>
      <Callout title="Trực giác phân tách thành tổng các lớp hạng-1 (Rank-1 Layers)">
        Viết dưới dạng tổng tích ngoài <Tex>{"\\mathbf{A} = \\sigma_1\\mathbf{u}_1\\mathbf{v}_1^T + \\sigma_2\\mathbf{u}_2\\mathbf{v}_2^T + \\dots + \\sigma_r\\mathbf{u}_r\\mathbf{v}_r^T"}</Tex>,
        lớp đầu tiên <Tex>{"\\sigma_1\\mathbf{u}_1\\mathbf{v}_1^T"}</Tex> phác họa mảng sáng tối lớn nhất của bức ảnh,
        lớp thứ hai bổ sung đường nét chính, và các lớp cuối nơi <Tex>{"\\sigma_i \\approx 0"}</Tex> chỉ chứa nhiễu li ti
        có thể vứt bỏ không thương tiếc!
      </Callout>
    </>
  ),
  subtopics: [
    {
      title: "Full SVD vs Compact / Economy SVD",
      tex: "\\mathbf{A}_{m\\times n} = \\mathbf{U}_{m\\times r}\\,\\boldsymbol{\\Sigma}_{r\\times r}\\,\\mathbf{V}_{r\\times n}^T \\quad (r = \\operatorname{rank}(\\mathbf{A}))",
      body: "Khi m ≫ n hoặc ma trận suy biến, các cột ứng với σᵢ = 0 nhân với số 0 nên không đóng góp gì vào tích. Compact SVD chỉ giữ r cột khác 0, tiết kiệm khổng lồ bộ nhớ.",
    },
    {
      title: "Liên hệ giữa SVD và Trị riêng của AᵀA, AAᵀ",
      tex: "\\mathbf{A}^T\\mathbf{A}\\mathbf{v}_i = \\sigma_i^2 \\mathbf{v}_i, \\qquad \\mathbf{A}\\mathbf{A}^T\\mathbf{u}_i = \\sigma_i^2 \\mathbf{u}_i",
      body: "AᵀA và AAᵀ luôn đối xứng nửa xác định dương nên có hệ vector riêng trực chuẩn thực V và U, còn các trị suy biến σᵢ chính là căn bậc hai các trị riêng không âm λᵢ!",
    },
    {
      title: "Định lý Eckart–Young–Mirsky",
      tex: "\\mathbf{A}_k = \\arg\\min_{\\operatorname{rank}(\\mathbf{B}) \\le k} \\|\\mathbf{A} - \\mathbf{B}\\|_F",
      body: "Trong TẤT CẢ các ma trận có hạng tối đa k, không một thuật toán nào tìm được xấp xỉ gần A hơn Truncated SVD (theo cả chuẩn Frobenius lẫn chuẩn phổ ℓ₂)!",
    },
    {
      title: "Giả nghịch đảo Moore–Penrose từ SVD",
      tex: "\\mathbf{A}^{\\dagger} = \\mathbf{V}_r \\boldsymbol{\\Sigma}_r^{-1} \\mathbf{U}_r^T = \\sum_{i=1}^{r} \\frac{1}{\\sigma_i}\\mathbf{v}_i\\mathbf{u}_i^T",
      body: "Nhờ SVD, việc lấy giả nghịch đảo trong Hồi quy tuyến tính (Chương 7) chỉ đơn giản là nghịch đảo từng số dương 1/σᵢ trên đường chéo!",
    },
  ],
  formulas: [
    {
      title: "Phân tích Suy biến Đầy đủ & Dạng Tổng Hạng-1",
      caption: "Chuyển sang tab Hình học UΣVᵀ trong Lab để thấy trực tiếp ý nghĩa hình học của U, Σ, Vᵀ",
      tex: "\\tok{A}{\\mathbf{A}_{m\\times n}} = \\tok{U}{\\mathbf{U}}\\,\\tok{Sigma}{\\boldsymbol{\\Sigma}}\\,\\tok{VT}{\\mathbf{V}^T} = \\sum_{i=1}^{\\tok{r}{r}} \\tok{sigi}{\\sigma_i}\\,\\tok{ui}{\\mathbf{u}_i}\\tok{vi}{\\mathbf{v}_i^T}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao tích <Tex>{"\\mathbf{u}_i\\mathbf{v}_i^T"}</Tex> lại là một ma trận chứ không phải một con số vô hướng?
            </>
          ),
          answer: (
            <>
              Đừng nhầm tích vô hướng <Tex>{"\\mathbf{u}^T\\mathbf{v}"}</Tex> (<Tex>{"1\\times 1"}</Tex>) với{" "}
              <strong>tích ngoài (outer product)</strong> <Tex>{"\\mathbf{u}_i\\mathbf{v}_i^T"}</Tex>! Ở đây{" "}
              <Tex>{"\\mathbf{u}_i"}</Tex> cỡ <Tex>{"m\\times 1"}</Tex> nhân với <Tex>{"\\mathbf{v}_i^T"}</Tex> cỡ{" "}
              <Tex>{"1\\times n"}</Tex> sinh ra một ma trận cỡ <Tex>{"m\\times n"}</Tex> mà mọi cột đều tỉ lệ với{" "}
              <Tex>{"\\mathbf{u}_i"}</Tex> — do đó nó có <strong>hạng bằng đúng 1</strong> và chuẩn Frobenius bằng{" "}
              <Tex>{"\\|\\mathbf{u}_i\\|_2\\|\\mathbf{v}_i\\|_2 = 1"}</Tex>!
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao các trị suy biến <Tex>{"\\sigma_i"}</Tex> luôn là số thực không âm?
            </>
          ),
          answer: (
            <>
              Vì <Tex>{"\\sigma_i = \\|\\mathbf{A}\\mathbf{v}_i\\|_2"}</Tex> chính là độ dài Euclid của ảnh vector đơn vị{" "}
              <Tex>{"\\mathbf{v}_i"}</Tex> qua ánh xạ <Tex>{"\\mathbf{A}"}</Tex> (bán trục của siêu elip). Mọi dấu âm nếu
              có đều được hấp thụ gọn vào hướng của <Tex>{"\\mathbf{u}_i"}</Tex>.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tìm SVD bằng tay cho ma trận chữ nhật 2 × 2 đơn giản",
          scenario: (
            <>
              Tìm SVD của ma trận <Tex>{"\\mathbf{A} = \\begin{bmatrix} 3 & 0 \\\\ 0 & -2 \\end{bmatrix}"}</Tex>.
            </>
          ),
          steps: [
            <>
              Vì trị suy biến phải không âm và xếp giảm dần (<Tex>{"\\sigma_1 \\ge \\sigma_2 \\ge 0"}</Tex>), ta có{" "}
              <Tex>{"\\sigma_1 = 3,\\; \\sigma_2 = 2"}</Tex> nên{" "}
              <Tex>{"\\boldsymbol{\\Sigma} = \\operatorname{diag}(3, 2)"}</Tex>.
            </>,
            <>
              Dấu âm của <Tex>{"-2"}</Tex> được chuyển vào cột 2 của <Tex>{"\\mathbf{U}"}</Tex>: chọn{" "}
              <Tex>{"\\mathbf{U} = \\begin{bmatrix} 1 & 0 \\\\ 0 & -1 \\end{bmatrix}"}</Tex> và{" "}
              <Tex>{"\\mathbf{V} = \\mathbf{I}_2"}</Tex>.
            </>,
          ],
          result: (
            <>
              Kiểm tra: <Tex>{"\\mathbf{U}\\boldsymbol{\\Sigma}\\mathbf{V}^T = \\begin{bmatrix}1&0\\\\0&-1\\end{bmatrix}\\begin{bmatrix}3&0\\\\0&2\\end{bmatrix}\\begin{bmatrix}1&0\\\\0&1\\end{bmatrix} = \\mathbf{A}"}</Tex>.
            </>
          ),
        },
        {
          title: "Tính SVD của ma trận hạng 1",
          scenario: (
            <>
              Cho ma trận <Tex>{"\\mathbf{A} = \\begin{bmatrix} 3 & 4 \\\\ 6 & 8 \\end{bmatrix}"}</Tex>. Hãy viết Compact SVD của <Tex>{"\\mathbf{A}"}</Tex>.
            </>
          ),
          steps: [
            <>
              Nhận xét hàng 2 gấp đôi hàng 1: <Tex>{"\\mathbf{A} = \\begin{bmatrix} 1 \\\\ 2 \\end{bmatrix} \\begin{bmatrix} 3 & 4 \\end{bmatrix}"}</Tex>.
            </>,
            <>
              Chuẩn hóa hai vector thành đơn vị: <Tex>{"\\mathbf{u}_1 = \\frac{1}{\\sqrt{5}}[1, 2]^T"}</Tex>,{" "}
              <Tex>{"\\mathbf{v}_1 = \\frac{1}{5}[3, 4]^T"}</Tex>.
            </>,
            <>
              Nhân hai độ dài ra trị suy biến duy nhất: <Tex>{"\\sigma_1 = \\sqrt{5} \\times 5 = 5\\sqrt{5}"}</Tex>.
            </>,
          ],
          result: (
            <>
              <Tex>{"\\mathbf{A} = (5\\sqrt{5})\\,\\mathbf{u}_1\\mathbf{v}_1^T"}</Tex> (<Tex>{"\\sigma_2 = 0"}</Tex>, hạng <Tex>{"r = 1"}</Tex>).
            </>
          ),
        },
      ],
    },
    {
      title: "Truncated SVD, Định lý Eckart–Young & Năng lượng Frobenius",
      caption: "Kéo k trong Lab để kiểm chứng sai số tái tạo bằng đúng tổng bình phương các σᵢ bị cắt bỏ",
      tex: "\\tok{Ak}{\\mathbf{A}_k} = \\sum_{i=1}^{\\tok{k}{k}} \\tok{sigi}{\\sigma_i}\\,\\tok{ui}{\\mathbf{u}_i}\\tok{vi}{\\mathbf{v}_i^T}, \\quad \\tok{errF}{\\|\\mathbf{A}-\\mathbf{A}_k\\|_F^2} = \\sum_{i=\\tok{k}{k}+1}^{\\tok{r}{r}} \\sigma_i^2, \\quad \\tok{energy}{\\eta(k)} = \\frac{\\sum_{i=1}^{\\tok{k}{k}}\\sigma_i^2}{\\sum_{j=1}^{\\tok{r}{r}}\\sigma_j^2}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao <Tex>{"\\|\\mathbf{A}\\|_F^2"}</Tex> lại bằng đúng tổng bình phương các trị suy biến{" "}
              <Tex>{"\\sum_{i=1}^r \\sigma_i^2"}</Tex>?
            </>
          ),
          answer: (
            <>
              Ta có <Tex>{"\\|\\mathbf{A}\\|_F^2 = \\operatorname{tr}(\\mathbf{A}^T\\mathbf{A}) = \\operatorname{tr}(\\mathbf{V}\\boldsymbol{\\Sigma}^T\\mathbf{U}^T\\mathbf{U}\\boldsymbol{\\Sigma}\\mathbf{V}^T)"}</Tex>.
              Vì <Tex>{"\\mathbf{U}^T\\mathbf{U} = \\mathbf{I}"}</Tex> và tính chất hoán vị vòng quanh của vết (
              <Tex>{"\\operatorname{tr}(\\mathbf{V}\\boldsymbol{\\Sigma}^2\\mathbf{V}^T) = \\operatorname{tr}(\\boldsymbol{\\Sigma}^2\\mathbf{V}^T\\mathbf{V}) = \\operatorname{tr}(\\boldsymbol{\\Sigma}^2)"}</Tex>),
              chuẩn Frobenius bất biến dưới phép quay trực giao và bằng đúng <Tex>{"\\sum \\sigma_i^2"}</Tex>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Chọn hạng k nhỏ nhất để giữ tối thiểu 95% năng lượng",
          scenario: (
            <>
              Một bức ảnh có 4 trị suy biến là <Tex>{"\\sigma = [10,\\, 4,\\, 2,\\, 1]"}</Tex>. Cần chọn <Tex>{"k"}</Tex>{" "}
              nhỏ nhất bằng bao nhiêu để giữ được ít nhất 95% năng lượng Frobenius?
            </>
          ),
          steps: [
            <>
              Bình phương từng trị suy biến: <Tex>{"\\sigma^2 = [100,\\, 16,\\, 4,\\, 1]"}</Tex>{" "}
              <Tex>{"\\implies"}</Tex> Tổng năng lượng <Tex>{"E = 121"}</Tex>.
            </>,
            <>
              Với <Tex>{"k = 1"}</Tex>: <Tex>{"\\eta(1) = 100 / 121 \\approx 82.6\\% < 95\\%"}</Tex>.
            </>,
            <>
              Với <Tex>{"k = 2"}</Tex>: <Tex>{"\\eta(2) = (100 + 16) / 121 = 116 / 121 \\approx 95.87\\% \\ge 95\\%"}</Tex>!
            </>,
          ],
          result: (
            <>
              Chỉ cần chọn <strong>k = 2</strong> là giữ được <strong>95.87%</strong> năng lượng, với sai số{" "}
              <Tex>{"\\|\\mathbf{A}-\\mathbf{A}_2\\|_F^2 = 4 + 1 = 5"}</Tex>.
            </>
          ),
        },
        {
          title: "Tính dung lượng nén ảnh thực tế 1000 × 1000",
          scenario: (
            <>
              Nén ảnh xám <Tex>{"1000 \\times 1000"}</Tex> bằng Truncated SVD ở hạng <Tex>{"k = 25"}</Tex>. Tính tỉ lệ
              dung lượng so với ảnh gốc.
            </>
          ),
          steps: [
            <>
              Ảnh gốc lưu <Tex>{"1000 \\times 1000 = 1{,}000{,}000"}</Tex> số.
            </>,
            <>
              Truncated SVD lưu <Tex>{"\\mathbf{U}_k\\;(1000\\times 25)"}</Tex>, <Tex>{"\\boldsymbol{\\sigma}_k\\;(25)"}</Tex>{" "}
              và <Tex>{"\\mathbf{V}_k\\;(1000\\times 25)"}</Tex>: tổng <Tex>{"25(1000 + 1000 + 1) = 50{,}025"}</Tex> số.
            </>,
          ],
          result: (
            <>
              Dung lượng chỉ còn <strong>5.0%</strong> (giảm gần <strong>20 lần</strong>) mà mắt thường hầu như không nhận ra khác biệt!
            </>
          ),
        },
      ],
    },
  ],
  lab: <SvdLab />,
  experiments: [
    <>
      Ở tab <strong>Nén ảnh hạng k</strong>, đặt <Tex>{"k = 1"}</Tex> trên <strong>☺ Mặt cười</strong>: thấy ngay bức ảnh
      được xấp xỉ bởi một ma trận đối xứng lưới sọc chữ thập (tích ngoài 1 cột nhân 1 hàng), rồi tăng lên{" "}
      <Tex>{"k = 3"}</Tex> để thấy đôi mắt và nụ cười hiện ra sắc nét với ~96% năng lượng!
    </>,
    <>
      Đổi sang mẫu <strong>A Chữ cái</strong> và bấm trực tiếp lên các cột của biểu đồ <Tex>{"\\sigma_i"}</Tex>: quan sát
      phần dư <Tex>{"\\mathbf{A} - \\mathbf{A}_k"}</Tex> tối dần về màu nền trung tính khi <Tex>{"k"}</Tex> tăng.
    </>,
    <>
      Chuyển sang tab <strong>Hình học UΣVᵀ</strong> và bấm nút <strong>Suy biến hạng 1</strong>: trị suy biến{" "}
      <Tex>{"\\sigma_2 = 0"}</Tex> ép bẹp hoàn toàn đường tròn đơn vị thành một <strong>đoạn thẳng 1 chiều</strong>!
    </>,
    <>
      Trong tab <strong>Hình học UΣVᵀ</strong>, bấm <strong>Kéo xiên (Shear)</strong>: dù ma trận kéo xiên không hề đối
      xứng, SVD vẫn tìm ra chính xác 2 phương vuông góc <Tex>{"\\mathbf{v}_1 \\perp \\mathbf{v}_2"}</Tex> biến thành 2
      trục vuông góc <Tex>{"\\sigma_1\\mathbf{u}_1 \\perp \\sigma_2\\mathbf{u}_2"}</Tex> của hình elip!
    </>,
  ],
  applications: [
    {
      field: "Xử lý ngôn ngữ & Tìm kiếm",
      title: "Latent Semantic Analysis (LSA / LSI)",
      formulaLink: "\\mathbf{X}_{\\text{term-doc}} \\approx \\mathbf{U}_k\\boldsymbol{\\Sigma}_k\\mathbf{V}_k^T",
      description:
        "Phân tích SVD cắt cụt lên ma trận Từ vựng × Tài liệu giúp máy tìm kiếm hiểu 'ô tô' và 'xe hơi' nằm cùng trục ngữ nghĩa dù câu truy vấn không khớp từ khóa.",
    },
    {
      field: "Khử nhiễu tín hiệu & Thị giác máy tính",
      title: "Nén mô hình sâu & Khử nhiễu ma trận (Denoising)",
      formulaLink: "\\hat{\\mathbf{A}} = \\sum_{\\sigma_i > \\tau} \\sigma_i \\mathbf{u}_i\\mathbf{v}_i^T",
      description:
        "Nhiễu trắng Gauss rải đều năng lượng nhỏ lên mọi trị suy biến cuối, trong khi tín hiệu thật tập trung ở vài σᵢ đầu — cắt ngưỡng τ lọc sạch nhiễu tức thì.",
    },
    {
      field: "Đồ họa 3D & Robotics",
      title: "Bài toán căn chỉnh đám mây điểm Kabsch / Procrustes",
      formulaLink: "\\mathbf{R}^* = \\mathbf{V}\\mathbf{U}^T \\quad (\\text{từ SVD của } \\mathbf{H})",
      description:
        "Thuật toán ICP trong xe tự hành dùng SVD của ma trận tương quan chéo 3×3 để tìm phép quay cứng 3D tối ưu khớp bản đồ LiDAR trong vài micro-giây.",
    },
  ],
  exercises: [
    {
      title: "Mẹo tìm nhanh SVD khi một chiều rất nhỏ (m ≪ n)",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\mathbf{A}\\mathbf{A}^T \\in \\mathbb{R}^{m\\times m} \\;\\text{vs}\\; \\mathbf{A}^T\\mathbf{A} \\in \\mathbb{R}^{n\\times n}",
      sourceNote: "Sách MLCB Chương 26 & Chương 28 (Eigenfaces)",
      problem: (
        <>
          Giả sử ta có <Tex>{"m = 200"}</Tex> bức ảnh khuôn mặt, mỗi ảnh có độ phân giải cao gồm{" "}
          <Tex>{"n = 100{,}000"}</Tex> điểm ảnh, ghép thành ma trận <Tex>{"\\mathbf{A}_{200 \\times 100{,}000}"}</Tex>.
          Nếu muốn tìm Compact SVD của <Tex>{"\\mathbf{A}"}</Tex>, ta nên giải bài toán trị riêng cho{" "}
          <Tex>{"\\mathbf{A}^T\\mathbf{A}"}</Tex> hay <Tex>{"\\mathbf{A}\\mathbf{A}^T"}</Tex>? Từ kết quả đó suy ra nửa
          còn lại bằng công thức nào?
        </>
      ),
      hint: <>So sánh kích thước <Tex>{"200\\times 200"}</Tex> với <Tex>{"100{,}000\\times 100{,}000"}</Tex> và chú ý <Tex>{"\\mathbf{A}^T\\mathbf{u}_i = \\sigma_i\\mathbf{v}_i"}</Tex>.</>,
      solutionSteps: [
        <>
          Ma trận <Tex>{"\\mathbf{A}^T\\mathbf{A}"}</Tex> cỡ <Tex>{"10^5 \\times 10^5"}</Tex> có <Tex>{"10^{10}"}</Tex>{" "}
          phần tử (~80 GB RAM) — không thể phân tích trực tiếp! Ngược lại <Tex>{"\\mathbf{A}\\mathbf{A}^T"}</Tex> chỉ cỡ{" "}
          <Tex>{"200 \\times 200"}</Tex>, giải trị riêng mất chưa tới 1 mili-giây!
        </>,
        <>
          Từ <Tex>{"\\mathbf{A}\\mathbf{A}^T\\mathbf{u}_i = \\lambda_i\\mathbf{u}_i"}</Tex>, ta thu ngay{" "}
          <Tex>{"\\sigma_i = \\sqrt{\\lambda_i}"}</Tex> và các cột <Tex>{"\\mathbf{u}_i"}</Tex>.
        </>,
        <>
          Với mỗi <Tex>{"\\sigma_i > 0"}</Tex>, suy thẳng ra vector suy biến phải mà không cần lập{" "}
          <Tex>{"\\mathbf{A}^T\\mathbf{A}"}</Tex>: <Tex>{"\\mathbf{v}_i = \\frac{1}{\\sigma_i}\\mathbf{A}^T\\mathbf{u}_i"}</Tex>!
        </>,
      ],
      finalAnswer: (
        <>
          Luôn giải trị riêng cho ma trận có kích thước nhỏ hơn <Tex>{"\\mathbf{A}\\mathbf{A}^T\\;(200\\times 200)"}</Tex>,
          sau đó tính <Tex>{"\\mathbf{v}_i = \\sigma_i^{-1}\\mathbf{A}^T\\mathbf{u}_i"}</Tex>.
        </>
      ),
    },
    {
      title: "Chứng minh chuẩn phổ ‖A − Aₖ‖₂ = σₖ₊₁",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\|\\mathbf{A} - \\mathbf{A}_k\\|_2 = \\max_{\\|\\mathbf{x}\\|_2 = 1} \\|(\\mathbf{A} - \\mathbf{A}_k)\\mathbf{x}\\|_2 = \\sigma_{k+1}",
      sourceNote: "Định lý Eckart–Young cho chuẩn bậc 2",
      problem: (
        <>
          Chứng minh rằng sai số của Truncated SVD đo bằng chuẩn ma trận bậc 2 (spectral norm) bằng đúng trị suy biến đầu
          tiên bị cắt bỏ <Tex>{"\\sigma_{k+1}"}</Tex>.
        </>
      ),
      hint: <>Khai triển <Tex>{"\\mathbf{x} = \\sum_{i=1}^n c_i \\mathbf{v}_i"}</Tex> theo cơ sở trực chuẩn <Tex>{"\\{\\mathbf{v}_i\\}"}</Tex> với <Tex>{"\\sum c_i^2 = 1"}</Tex>.</>,
      solutionSteps: [
        <>
          Phần dư là <Tex>{"\\mathbf{E} = \\mathbf{A} - \\mathbf{A}_k = \\sum_{i=k+1}^r \\sigma_i \\mathbf{u}_i\\mathbf{v}_i^T"}</Tex>.
        </>,
        <>
          Với mọi <Tex>{"\\mathbf{x}"}</Tex> có <Tex>{"\\|\\mathbf{x}\\|_2 = 1"}</Tex>, đặt <Tex>{"c_i = \\mathbf{v}_i^T\\mathbf{x}"}</Tex>{" "}
          thì <Tex>{"\\sum_{i=1}^n c_i^2 = 1"}</Tex> và <Tex>{"\\mathbf{E}\\mathbf{x} = \\sum_{i=k+1}^r \\sigma_i c_i \\mathbf{u}_i"}</Tex>.
        </>,
        <>
          Do các <Tex>{"\\mathbf{u}_i"}</Tex> trực chuẩn và <Tex>{"\\sigma_{k+1} \\ge \\sigma_i"}</Tex> với mọi{" "}
          <Tex>{"i \\ge k+1"}</Tex>:{" "}
          <Tex>{"\\|\\mathbf{E}\\mathbf{x}\\|_2^2 = \\sum_{i=k+1}^r \\sigma_i^2 c_i^2 \\le \\sigma_{k+1}^2 \\sum_{i=k+1}^r c_i^2 \\le \\sigma_{k+1}^2"}</Tex>.
          Dấu bằng xảy ra khi chọn <Tex>{"\\mathbf{x} = \\mathbf{v}_{k+1}"}</Tex>!
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\|\\mathbf{A} - \\mathbf{A}_k\\|_2 = \\sigma_{k+1}"}</Tex> (đạt cực đại dọc theo hướng{" "}
          <Tex>{"\\mathbf{v}_{k+1}"}</Tex>).
        </>
      ),
    },
    {
      title: "Tính tay toàn bộ SVD của ma trận 2 × 2 không đối xứng",
      kind: "Tính toán",
      formulaTex: "\\mathbf{A} = \\begin{bmatrix} 1 & 1 \\\\ 0 & 0 \\end{bmatrix}",
      sourceNote: "Bài tập cơ bản Chương 26",
      problem: (
        <>
          Tìm phân tích Full SVD <Tex>{"\\mathbf{A} = \\mathbf{U}\\boldsymbol{\\Sigma}\\mathbf{V}^T"}</Tex> cho ma trận{" "}
          <Tex>{"\\mathbf{A} = \\begin{bmatrix} 1 & 1 \\\\ 0 & 0 \\end{bmatrix}"}</Tex>.
        </>
      ),
      hint: <>Tính <Tex>{"\\mathbf{A}\\mathbf{A}^T"}</Tex> trước vì nó đã ở sẵn dạng đường chéo!</>,
      solutionSteps: [
        <>
          Tính <Tex>{"\\mathbf{A}\\mathbf{A}^T = \\begin{bmatrix} 2 & 0 \\\\ 0 & 0 \\end{bmatrix}"}</Tex>{" "}
          <Tex>{"\\implies \\sigma_1 = \\sqrt{2},\\; \\sigma_2 = 0"}</Tex> và <Tex>{"\\mathbf{U} = \\mathbf{I}_2"}</Tex>.
        </>,
        <>
          Tìm <Tex>{"\\mathbf{v}_1 = \\frac{1}{\\sigma_1}\\mathbf{A}^T\\mathbf{u}_1 = \\frac{1}{\\sqrt{2}}[1,\\, 1]^T"}</Tex>.
        </>,
        <>
          Chọn <Tex>{"\\mathbf{v}_2"}</Tex> đơn vị vuông góc với <Tex>{"\\mathbf{v}_1"}</Tex>:{" "}
          <Tex>{"\\mathbf{v}_2 = \\frac{1}{\\sqrt{2}}[1,\\, -1]^T"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\mathbf{U} = \\mathbf{I}_2,\\; \\boldsymbol{\\Sigma} = \\begin{bmatrix}\\sqrt{2}&0\\\\0&0\\end{bmatrix},\\; \\mathbf{V}^T = \\frac{1}{\\sqrt{2}}\\begin{bmatrix}1 & 1\\\\1 & -1\\end{bmatrix}"}</Tex>.
        </>
      ),
    },
  ],
  takeaways: [
    <>
      Mọi ma trận thực <Tex>{"\\mathbf{A} \\in \\mathbb{R}^{m\\times n}"}</Tex> đều có phân tích{" "}
      <Tex>{"\\mathbf{A} = \\mathbf{U}\\boldsymbol{\\Sigma}\\mathbf{V}^T"}</Tex> với <Tex>{"\\mathbf{U}, \\mathbf{V}"}</Tex>{" "}
      trực giao và <Tex>{"\\sigma_1 \\ge \\sigma_2 \\ge \\dots \\ge 0"}</Tex>.
    </>,
    <>
      Về hình học, <Tex>{"\\mathbf{A}"}</Tex> biến siêu cầu đơn vị thành siêu elip có các bán trục độ dài{" "}
      <Tex>{"\\sigma_i"}</Tex> hướng theo <Tex>{"\\mathbf{u}_i"}</Tex>.
    </>,
    <>
      Định lý Eckart–Young bảo chứng <Tex>{"\\mathbf{A}_k = \\sum_{i=1}^k \\sigma_i\\mathbf{u}_i\\mathbf{v}_i^T"}</Tex> là
      xấp xỉ hạng <Tex>{"k"}</Tex> tối ưu nhất với tỉ lệ năng lượng giữ lại{" "}
      <Tex>{"\\sum_{i \\le k}\\sigma_i^2 / \\sum_j \\sigma_j^2"}</Tex>.
    </>,
    <>
      Khi áp dụng trực tiếp Truncated SVD lên ma trận dữ liệu đã dịch tâm về gốc tọa độ, ta thu được thuật toán giảm
      chiều nổi tiếng nhất lịch sử ML: <strong>PCA</strong> (Chương 27–28)!
    </>,
  ],
};

export default function SvdLesson() {
  return <CompleteLesson data={data} />;
}
