"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider, Toggle } from "@/components/lab/LabShell";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  definiteness2,
  det2,
  eigen2,
  lpNorm,
  mat2Vec,
  normL1,
  normL2,
  normLInf,
  trace2,
  type Mat2,
  type Vec2,
} from "@/lib/ml/g1";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  Ax: {
    label: "Vector biến đổi Ax",
    desc: "Ảnh của vector x sau phép biến đổi tuyến tính A; là tổ hợp tuyến tính các cột của A.",
    live: "Ax",
    color: ACCENT,
  },
  xj: {
    label: "Tọa độ thành phần xⱼ",
    desc: "Trọng số cho biết cần lấy bao nhiêu phần của vector cột thứ j.",
    live: "xvec",
    color: INK,
  },
  aj: {
    label: "Vector cột aⱼ",
    desc: "Cột thứ j của ma trận A — chính là vị trí mới của vector cơ sở chuẩn eⱼ.",
    color: GREEN,
  },
  a1: {
    label: "Cột thứ nhất a₁ = [a, c]ᵀ",
    desc: "Ảnh của vector đơn vị trục hoành e₁ = [1, 0]ᵀ qua ma trận A.",
    live: "a1",
    color: ACCENT,
  },
  a2: {
    label: "Cột thứ hai a₂ = [b, d]ᵀ",
    desc: "Ảnh của vector đơn vị trục tung e₂ = [0, 1]ᵀ qua ma trận A.",
    live: "a2",
    color: CORAL,
  },
  normp: {
    label: "Chuẩn bậc p: ‖x‖ₚ",
    desc: "Độ dài tổng quát của vector x theo chuẩn Minkowski bậc p ≥ 1.",
    live: "normActive",
    color: PURPLE,
  },
  xi: {
    label: "Thành phần xᵢ",
    desc: "Giá trị tọa độ thứ i của vector x.",
    live: "xvec",
    color: INK,
  },
  p: {
    label: "Bậc chuẩn p",
    desc: "p = 1 (hình thoi Manhattan), p = 2 (hình tròn Euclid), p = ∞ (hình vuông Chebyshev).",
    live: "pLabel",
    color: PURPLE,
  },
  norm1: {
    label: "Chuẩn L₁ (Manhattan)",
    desc: "Tổng trị tuyệt đối các tọa độ — tạo nghiệm thưa (sparse) trong Lasso Regression.",
    live: "norm1",
    color: AMBER,
  },
  norminf: {
    label: "Chuẩn L∞ (Chebyshev / Max)",
    desc: "Thành phần có độ lớn tuyệt đối cực đại của vector.",
    live: "normInf",
    color: CORAL,
  },
  Amat: {
    label: "Ma trận vuông A",
    desc: "Biểu diễn ánh xạ tuyến tính 2×2 với định thức det(A) làm hệ số co giãn diện tích có hướng.",
    live: "detA",
    color: INK,
  },
  eigv: {
    label: "Vector riêng v (Eigenvector)",
    desc: "Phương bất biến đặc biệt: sau khi nhân với A, vector v không đổi phương mà chỉ co giãn theo hệ số λ.",
    live: "eigVecs",
    color: GREEN,
  },
  lambda: {
    label: "Trị riêng λ (Eigenvalue)",
    desc: "Hệ số phóng đại (hoặc đảo chiều nếu λ < 0) dọc theo phương của vector riêng tương ứng.",
    live: "eigVals",
    color: GREEN,
  },
  qform: {
    label: "Dạng toàn phương xᵀAx",
    desc: "Nếu xᵀAx > 0 với mọi x ≠ 0, ma trận đối xứng A được gọi là xác định dương (Positive Definite).",
    live: "xTAx",
    color: ACCENT,
  },
};

/* ---------------- Presets & Interactive Lab ---------------- */

type PresetKey = "custom" | "stretch" | "identity" | "rot45" | "shear" | "proj" | "reflect";
type BallKind = "l2" | "l1" | "linf";

const PRESETS: { id: Exclude<PresetKey, "custom">; label: string; mat: Mat2; note: string }[] = [
  {
    id: "stretch",
    label: "Co giãn lệch",
    mat: [
      [1.4, 0.5],
      [0.3, 1.1],
    ],
    note: "Ma trận khả nghịch có 2 trị riêng thực dương (det > 0).",
  },
  {
    id: "identity",
    label: "Đơn vị",
    mat: [
      [1, 0],
      [0, 1],
    ],
    note: "Mọi vector đều giữ nguyên; det(I) = 1, mọi phương đều là vector riêng với λ = 1.",
  },
  {
    id: "rot45",
    label: "Xoay 45°",
    mat: [
      [Math.SQRT1_2, -Math.SQRT1_2],
      [Math.SQRT1_2, Math.SQRT1_2],
    ],
    note: "Ma trận trực giao QᵀQ = I bảo toàn diện tích (det = 1) nhưng không có trị riêng thực!",
  },
  {
    id: "shear",
    label: "Trượt Shear",
    mat: [
      [1, 1.2],
      [0, 1],
    ],
    note: "Trượt ngang giữ nguyên chiều cao và diện tích (det = 1), chỉ có đúng 1 phương riêng [1, 0]ᵀ.",
  },
  {
    id: "proj",
    label: "Phép chiếu suy biến",
    mat: [
      [0.8, 0.4],
      [0.4, 0.2],
    ],
    note: "Ép toàn bộ mặt phẳng 2D xuống 1 đường thẳng: det(A) = 0, trị riêng λ₁ = 1 và λ₂ = 0.",
  },
  {
    id: "reflect",
    label: "Phản xạ",
    mat: [
      [0, 1],
      [1, 0],
    ],
    note: "Lật mặt phẳng qua đường y = x: lật ngược định hướng nên det(A) = −1, λ₁ = 1, λ₂ = −1.",
  },
];

const VB = 460;
const HALF = VB / 2;
const RANGE = 3.4;
const SCALE = (VB - 48) / (2 * RANGE);
const sx = (x: number) => HALF + x * SCALE;
const sy = (y: number) => HALF - y * SCALE;

function sampleUnitBall(kind: BallKind, steps = 96): Vec2[] {
  if (kind === "l1") {
    const corners: Vec2[] = [
      [1, 0],
      [0, 1],
      [-1, 0],
      [0, -1],
    ];
    const pts: Vec2[] = [];
    const perEdge = 16;
    for (let e = 0; e < 4; e++) {
      const p0 = corners[e];
      const p1 = corners[(e + 1) % 4];
      for (let k = 0; k < perEdge; k++) {
        const t = k / perEdge;
        pts.push([p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]);
      }
    }
    return pts;
  }
  if (kind === "linf") {
    const corners: Vec2[] = [
      [1, 1],
      [-1, 1],
      [-1, -1],
      [1, -1],
    ];
    const pts: Vec2[] = [];
    const perEdge = 16;
    for (let e = 0; e < 4; e++) {
      const p0 = corners[e];
      const p1 = corners[(e + 1) % 4];
      for (let k = 0; k < perEdge; k++) {
        const t = k / perEdge;
        pts.push([p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]);
      }
    }
    return pts;
  }
  const pts: Vec2[] = [];
  for (let i = 0; i < steps; i++) {
    const ang = (2 * Math.PI * i) / steps;
    pts.push([Math.cos(ang), Math.sin(ang)]);
  }
  return pts;
}

function polyPath(pts: Vec2[]): string {
  if (pts.length === 0) return "";
  return (
    pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ") + " Z"
  );
}

function LinearAlgebraLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [preset, setPreset] = useState<PresetKey>("stretch");
  const [mat, setMat] = useState<Mat2>(PRESETS[0].mat);
  const [ballKind, setBallKind] = useState<BallKind>("l2");
  const [showEig, setShowEig] = useState(true);
  const [probe, setProbe] = useState<Vec2>([1.0, 0.7]);

  const svgRef = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);

  const a = mat[0][0];
  const b = mat[0][1];
  const c = mat[1][0];
  const d = mat[1][1];

  const determinant = det2(mat);
  const trace = trace2(mat);
  const eig = useMemo(() => eigen2(mat), [mat]);
  const defKind = useMemo(() => definiteness2(mat), [mat]);

  const Ax = mat2Vec(mat, probe);
  const xTAx = probe[0] * Ax[0] + probe[1] * Ax[1];
  const pMap: Record<BallKind, 1 | 2 | "inf"> = { l1: 1, l2: 2, linf: "inf" };
  const pLabelMap: Record<BallKind, string> = { l1: "1", l2: "2", linf: "∞" };

  useEffect(() => {
    store.setValues({
      a1: `[${fmt(a, 2)}, ${fmt(c, 2)}]ᵀ`,
      a2: `[${fmt(b, 2)}, ${fmt(d, 2)}]ᵀ`,
      xvec: `[${fmt(probe[0], 2)}, ${fmt(probe[1], 2)}]ᵀ`,
      Ax: `[${fmt(Ax[0], 2)}, ${fmt(Ax[1], 2)}]ᵀ`,
      detA: fmt(determinant, 3),
      norm1: fmt(normL1(probe), 2),
      normInf: fmt(normLInf(probe), 2),
      normActive: fmt(lpNorm(probe, pMap[ballKind]), 2),
      pLabel: pLabelMap[ballKind],
      eigVals: eig.values ? `${fmt(eig.values[0], 2)}, ${fmt(eig.values[1], 2)}` : "Phức (vô nghiệm thực)",
      eigVecs:
        eig.vectors.length > 0
          ? eig.vectors.map((v) => `[${fmt(v[0], 2)}, ${fmt(v[1], 2)}]ᵀ`).join("; ")
          : "Không có phương thực",
      xTAx: fmt(xTAx, 2),
    });
  });

  const setEntry = (r: 0 | 1, col: 0 | 1, v: number) => {
    setPreset("custom");
    setMat((prev) => {
      const next: Mat2 = [
        [prev[0][0], prev[0][1]],
        [prev[1][0], prev[1][1]],
      ];
      next[r][col] = v;
      return next;
    });
  };

  const applyPreset = (id: Exclude<PresetKey, "custom">) => {
    const found = PRESETS.find((p) => p.id === id)!;
    setPreset(id);
    setMat([
      [found.mat[0][0], found.mat[0][1]],
      [found.mat[1][0], found.mat[1][1]],
    ]);
  };

  const updateProbeFromEvent = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return;
    const px = ((e.clientX - rect.left) / rect.width) * VB;
    const py = ((e.clientY - rect.top) / rect.height) * VB;
    const wx = clamp((px - HALF) / SCALE, -2.5, 2.5);
    const wy = clamp((HALF - py) / SCALE, -2.5, 2.5);
    setProbe([wx, wy]);
  };

  const unitBallPts = useMemo(() => sampleUnitBall(ballKind), [ballKind]);
  const transformedBallPts = useMemo(
    () => unitBallPts.map((pt) => mat2Vec(mat, pt)),
    [unitBallPts, mat],
  );

  const a1Vec: Vec2 = [a, c];
  const a2Vec: Vec2 = [b, d];
  const sumCols: Vec2 = [a + b, c + d];

  const hiCols = active === "a1" || active === "a2" || active === "aj";
  const hiEig = active === "eigv" || active === "lambda";
  const hiBall = active === "normp" || active === "norm1" || active === "norminf" || active === "p";
  const hiAx = active === "Ax" || active === "xj" || active === "qform";

  const defBadgeText: Record<typeof defKind, { text: string; tone: string }> = {
    PD: { text: "Xác định dương (PD)", tone: "bg-green/15 text-green" },
    PSD: { text: "Nửa xác định dương (PSD)", tone: "bg-accent-soft text-accent" },
    ND: { text: "Xác định âm (ND)", tone: "bg-coral-soft text-coral" },
    NSD: { text: "Nửa xác định âm (NSD)", tone: "bg-coral-soft text-coral" },
    indefinite: { text: "Không xác định dấu", tone: "bg-paper-2 text-ink-2" },
  };

  const gridIndices = [-3, -2, -1, 0, 1, 2, 3];

  return (
    <LabShell
      title="Biến đổi Không gian 2D qua Ma trận 2×2"
      badge={
        <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${defBadgeText[defKind].tone}`}>
          {defBadgeText[defKind].text}
        </span>
      }
      hint="Kéo hoặc click lên mặt phẳng để di chuyển vector x · Đổi mẫu ma trận để xem lưới biến dạng"
      toolbar={
        <>
          {PRESETS.map((p) => (
            <LabButton
              key={p.id}
              variant={preset === p.id ? "primary" : "ghost"}
              onClick={() => applyPreset(p.id)}
              title={p.note}
            >
              {p.label}
            </LabButton>
          ))}
        </>
      }
      controls={
        <>
          <div className="rounded-xl border border-line bg-paper/70 px-3 py-2 text-center text-xs text-ink-2">
            <Tex>{`\\mathbf{A} = \\begin{bmatrix} ${fmt(a, 2)} & ${fmt(b, 2)} \\\\ ${fmt(c, 2)} & ${fmt(d, 2)} \\end{bmatrix}`}</Tex>
            {preset !== "custom" && (
              <p className="mt-1 text-[11.5px] leading-snug text-muted">
                {PRESETS.find((p) => p.id === preset)?.note}
              </p>
            )}
          </div>

          <div className="grid grid-cols-2 gap-1">
            <Slider label="a₁₁" tex="a" tok="a1" value={a} min={-2.2} max={2.2} step={0.05} onChange={(v) => setEntry(0, 0, v)} />
            <Slider label="a₁₂" tex="b" tok="a2" value={b} min={-2.2} max={2.2} step={0.05} onChange={(v) => setEntry(0, 1, v)} />
            <Slider label="a₂₁" tex="c" tok="a1" value={c} min={-2.2} max={2.2} step={0.05} onChange={(v) => setEntry(1, 0, v)} />
            <Slider label="a₂₂" tex="d" tok="a2" value={d} min={-2.2} max={2.2} step={0.05} onChange={(v) => setEntry(1, 1, v)} />
          </div>

          <div className="pt-1">
            <div className="mb-1.5 px-1 font-mono text-[11px] uppercase tracking-wider text-muted">
              Quả cầu đơn vị ‖x‖ₚ = 1
            </div>
            <Segmented
              value={ballKind}
              onChange={setBallKind}
              options={[
                { value: "l2", label: "Tròn L₂" },
                { value: "l1", label: "Thoi L₁" },
                { value: "linf", label: "Vuông L∞" },
              ]}
            />
          </div>

          <div className="px-2 pt-1">
            <Toggle label="Hiện phương vector riêng" checked={showEig} onChange={setShowEig} />
          </div>
        </>
      }
      stats={[
        {
          label: "Định thức det(A)",
          value: `${fmt(determinant, 3)} ${determinant < -1e-6 ? "(lật hướng)" : Math.abs(determinant) <= 1e-6 ? "(suy biến)" : ""}`,
          tok: "Amat",
          color: determinant >= 0 ? GREEN : CORAL,
        },
        { label: "Vết tr(A) = a + d", value: fmt(trace, 2) },
        {
          label: "Trị riêng thực λ",
          value: eig.values ? `${fmt(eig.values[0], 2)}, ${fmt(eig.values[1], 2)}` : "Không có (phức)",
          tok: "lambda",
          color: GREEN,
        },
        {
          label: "Vector thử x",
          value: `(${fmt(probe[0], 2)}, ${fmt(probe[1], 2)})`,
          tok: "xj",
          color: INK,
        },
        {
          label: "Ảnh Ax = x₁a₁ + x₂a₂",
          value: `(${fmt(Ax[0], 2)}, ${fmt(Ax[1], 2)})`,
          tok: "Ax",
          color: ACCENT,
        },
        {
          label: `Chuẩn ‖x‖ (L₁ / L₂ / L∞)`,
          value: `${fmt(normL1(probe), 2)} · ${fmt(normL2(probe), 2)} · ${fmt(normLInf(probe), 2)}`,
          tok: "normp",
          color: PURPLE,
        },
        {
          label: "Toàn phương xᵀAx",
          value: fmt(xTAx, 2),
          tok: "qform",
          color: ACCENT,
        },
      ]}
    >
      <svg
        ref={svgRef}
        viewBox={`0 0 ${VB} ${VB}`}
        className="block aspect-square w-full cursor-crosshair touch-none select-none"
        onPointerDown={(e) => {
          dragging.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          updateProbeFromEvent(e);
        }}
        onPointerMove={(e) => {
          if (!dragging.current) return;
          updateProbeFromEvent(e);
        }}
        onPointerUp={() => {
          dragging.current = false;
        }}
        onPointerCancel={() => {
          dragging.current = false;
        }}
      >
        <defs>
          <clipPath id="la-clip">
            <rect x={14} y={14} width={VB - 28} height={VB - 28} rx={12} />
          </clipPath>
          <marker id="arr-a1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--accent)" />
          </marker>
          <marker id="arr-a2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--coral)" />
          </marker>
          <marker id="arr-eig" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--green)" />
          </marker>
          <marker id="arr-ax" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--purple)" />
          </marker>
        </defs>

        <g clipPath="url(#la-clip)">
          {/* Reference Cartesian axes */}
          <line x1={14} y1={HALF} x2={VB - 14} y2={HALF} stroke="var(--line)" strokeWidth={1.2} />
          <line x1={HALF} y1={14} x2={HALF} y2={VB - 14} stroke="var(--line)" strokeWidth={1.2} />

          {/* Transformed grid lines */}
          {gridIndices.map((k) => {
            const vStart = mat2Vec(mat, [k, -4]);
            const vEnd = mat2Vec(mat, [k, 4]);
            const hStart = mat2Vec(mat, [-4, k]);
            const hEnd = mat2Vec(mat, [4, k]);
            return (
              <g key={k} opacity={k === 0 ? 0.65 : 0.34}>
                <line
                  x1={sx(vStart[0])}
                  y1={sy(vStart[1])}
                  x2={sx(vEnd[0])}
                  y2={sy(vEnd[1])}
                  stroke="var(--accent)"
                  strokeWidth={k === 0 ? 1.3 : 0.75}
                />
                <line
                  x1={sx(hStart[0])}
                  y1={sy(hStart[1])}
                  x2={sx(hEnd[0])}
                  y2={sy(hEnd[1])}
                  stroke="var(--coral)"
                  strokeWidth={k === 0 ? 1.3 : 0.75}
                />
              </g>
            );
          })}

          {/* Shaded signed-area parallelogram of unit square [0,1]^2 */}
          <polygon
            points={`${sx(0)},${sy(0)} ${sx(a1Vec[0])},${sy(a1Vec[1])} ${sx(sumCols[0])},${sy(sumCols[1])} ${sx(a2Vec[0])},${sy(a2Vec[1])}`}
            fill={determinant >= 0 ? "var(--accent)" : "var(--coral)"}
            fillOpacity={active === "Amat" ? 0.28 : 0.15}
            stroke={determinant >= 0 ? "var(--accent)" : "var(--coral)"}
            strokeOpacity={0.55}
            strokeWidth={1.2}
          />
          {Math.abs(determinant) > 0.08 && (
            <text
              x={sx(0.5 * sumCols[0])}
              y={sy(0.5 * sumCols[1])}
              textAnchor="middle"
              className="fill-ink font-mono text-[10.5px] font-semibold"
            >
              det = {fmt(determinant, 2)}
            </text>
          )}

          {/* Original Unit Ball (dashed) & Transformed Ball */}
          <path
            d={polyPath(unitBallPts)}
            fill="none"
            stroke="var(--muted)"
            strokeWidth={hiBall ? 1.8 : 1.1}
            strokeDasharray="4 4"
            opacity={0.75}
          />
          <path
            d={polyPath(transformedBallPts)}
            fill="var(--purple)"
            fillOpacity={hiBall ? 0.14 : 0.06}
            stroke="var(--purple)"
            strokeWidth={hiBall ? 2.6 : 1.7}
          />

          {/* Glowing Real Eigenvector Span Lines & Av = λv Arrows */}
          {(showEig || hiEig) &&
            eig.pairs.map((pair, idx) => {
              const vx = pair.vector[0];
              const vy = pair.vector[1];
              const av = mat2Vec(mat, pair.vector);
              return (
                <g key={idx}>
                  <line
                    x1={sx(-4.5 * vx)}
                    y1={sy(-4.5 * vy)}
                    x2={sx(4.5 * vx)}
                    y2={sy(4.5 * vy)}
                    stroke="var(--green)"
                    strokeWidth={hiEig ? 5 : 3.2}
                    opacity={0.18}
                  />
                  <line
                    x1={sx(-4.5 * vx)}
                    y1={sy(-4.5 * vy)}
                    x2={sx(4.5 * vx)}
                    y2={sy(4.5 * vy)}
                    stroke="var(--green)"
                    strokeWidth={1.3}
                    strokeDasharray="6 4"
                    opacity={0.85}
                  />
                  {Math.hypot(av[0], av[1]) > 0.08 && (
                    <line
                      x1={sx(0)}
                      y1={sy(0)}
                      x2={sx(av[0])}
                      y2={sy(av[1])}
                      stroke="var(--green)"
                      strokeWidth={hiEig ? 3 : 2.1}
                      markerEnd="url(#arr-eig)"
                    />
                  )}
                  <text
                    x={sx(1.35 * vx) + 6}
                    y={sy(1.35 * vy) - 6}
                    className="fill-green font-mono text-[10px] font-semibold"
                  >
                    v{idx + 1} (λ={fmt(pair.value, 2)})
                  </text>
                </g>
              );
            })}

          {/* Column vectors a1, a2 */}
          <line
            x1={sx(0)}
            y1={sy(0)}
            x2={sx(a1Vec[0])}
            y2={sy(a1Vec[1])}
            stroke="var(--accent)"
            strokeWidth={hiCols ? 3.4 : 2.5}
            markerEnd="url(#arr-a1)"
          />
          <text x={sx(a1Vec[0]) + 7} y={sy(a1Vec[1]) - 5} className="fill-accent font-mono text-[11px] font-semibold">
            a₁
          </text>

          <line
            x1={sx(0)}
            y1={sy(0)}
            x2={sx(a2Vec[0])}
            y2={sy(a2Vec[1])}
            stroke="var(--coral)"
            strokeWidth={hiCols ? 3.4 : 2.5}
            markerEnd="url(#arr-a2)"
          />
          <text x={sx(a2Vec[0]) + 7} y={sy(a2Vec[1]) + 12} className="fill-coral font-mono text-[11px] font-semibold">
            a₂
          </text>

          {/* Linear combination parallelogram for Ax = x1*a1 + x2*a2 */}
          <line
            x1={sx(probe[0] * a1Vec[0])}
            y1={sy(probe[0] * a1Vec[1])}
            x2={sx(Ax[0])}
            y2={sy(Ax[1])}
            stroke="var(--purple)"
            strokeWidth={1.1}
            strokeDasharray="3 3"
            opacity={hiAx ? 0.85 : 0.4}
          />
          <line
            x1={sx(0)}
            y1={sy(0)}
            x2={sx(Ax[0])}
            y2={sy(Ax[1])}
            stroke="var(--purple)"
            strokeWidth={hiAx ? 3.2 : 2.2}
            markerEnd="url(#arr-ax)"
          />
          <text x={sx(Ax[0]) + 8} y={sy(Ax[1]) - 6} className="fill-purple font-mono text-[11px] font-semibold">
            Ax
          </text>

          {/* Draggable input vector x */}
          <line
            x1={sx(0)}
            y1={sy(0)}
            x2={sx(probe[0])}
            y2={sy(probe[1])}
            stroke="var(--ink)"
            strokeWidth={1.6}
            strokeDasharray="3 2"
          />
          <circle
            cx={sx(probe[0])}
            cy={sy(probe[1])}
            r={6.5}
            fill="var(--ink)"
            stroke="var(--surface)"
            strokeWidth={2.2}
          />
          <text x={sx(probe[0]) - 14} y={sy(probe[1]) - 9} className="fill-ink font-mono text-[11px] font-semibold">
            x
          </text>
        </g>

        {!eig.real && showEig && (
          <g>
            <rect x={16} y={16} width={226} height={26} rx={13} fill="var(--surface)" stroke="var(--line)" />
            <text x={28} y={33} className="fill-amber font-mono text-[10.5px] font-medium">
              Δ &lt; 0: Mọi vector đều bị xoay phương!
            </text>
          </g>
        )}
      </svg>
    </LabShell>
  );
}

/* ---------------- Pedagogical Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Trong <em>Machine Learning cơ bản</em>, một bức ảnh xám <Tex>{"28\\times 28"}</Tex> không còn là tấm hình trên
        màn hình mà là một điểm nằm trong không gian <Tex>{"\\mathbb{R}^{784}"}</Tex>; cả triệu dòng dữ liệu khách hàng
        nằm gọn trong một ma trận <Tex>{"\\mathbf{X} \\in \\mathbb{R}^{N \\times d}"}</Tex>. Đại số tuyến tính không chỉ
        giúp viết công thức ngắn gọn và tính toán song song trên GPU — nó cho ta <strong>con mắt hình học</strong> ở nơi
        mắt thường không vẽ nổi quá 3 chiều.
      </P>
      <P>
        Chìa khóa trực giác quan trọng nhất: đừng chỉ nhìn ma trận <Tex>{"\\mathbf{A}"}</Tex> như một bảng số khô khan
        để nhân hàng với cột. Hãy nhìn <Tex>{"\\mathbf{A}"}</Tex> như một <strong>phép biến dạng không gian</strong> —
        kéo giãn, xoay, trượt hoặc ép phẳng lưới tọa độ — trong đó mỗi cột của <Tex>{"\\mathbf{A}"}</Tex> chính là nơi
        hạ cánh mới của các trục đơn vị ban đầu!
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Tích vô hướng & Độ tương đồng góc (Cosine)",
      tex: "\\mathbf{x}^T\\mathbf{y} = \\sum_{i=1}^d x_i y_i = \\|\\mathbf{x}\\|_2\\|\\mathbf{y}\\|_2\\cos\\theta",
      body: "Tích vô hướng đo mức độ hai vector cùng hướng: dương khi góc nhọn, bằng 0 khi trực giao (vuông góc), và âm khi ngược hướng — nền tảng của Cosine Similarity và cơ chế Attention.",
    },
    {
      title: "Hạng ma trận (Rank), Suy biến & Định thức",
      tex: "\\det(\\mathbf{A}) = 0 \\iff \\operatorname{rank}(\\mathbf{A}) < n \\iff \\mathbf{A}^{-1}\\text{ không tồn tại}",
      body: "Định thức đo hệ số co giãn thể tích có hướng. Khi các cột phụ thuộc tuyến tính, không gian bị ép bẹp mất ít nhất 1 chiều (thể tích bằng 0) nên không thể đảo ngược phép biến đổi.",
    },
    {
      title: "Ma trận trực giao (Orthogonal Matrix)",
      tex: "\\mathbf{Q}^T\\mathbf{Q} = \\mathbf{Q}\\mathbf{Q}^T = \\mathbf{I} \\implies \\|\\mathbf{Q}\\mathbf{x}\\|_2 = \\|\\mathbf{x}\\|_2",
      body: "Các cột của Q đôi một vuông góc và có độ dài bằng 1. Nhân với Q chỉ xoay hoặc phản xạ cứng không gian mà không làm méo khoảng cách hay góc, và nghịch đảo cực rẻ: Q⁻¹ = Qᵀ.",
    },
    {
      title: "Phân rã trị riêng ma trận đối xứng thực",
      tex: "\\mathbf{A} = \\mathbf{A}^T \\implies \\mathbf{A} = \\mathbf{Q}\\boldsymbol{\\Lambda}\\mathbf{Q}^T = \\sum_{i=1}^n \\lambda_i \\mathbf{q}_i \\mathbf{q}_i^T",
      body: "Mọi ma trận đối xứng thực (như ma trận hiệp phương sai Σ hay Hessian ∇²f) đều có toàn bộ trị riêng là số thực và hệ vector riêng trực chuẩn — tách phép biến đổi thành: xoay → kéo giãn dọc trục → xoay trả lại.",
    },
  ],
  formulas: [
    {
      title: "Nhân Ma trận – Vector dưới góc nhìn Tổ hợp tuyến tính các cột",
      caption: "Rê chuột lên a₁, a₂ hoặc xⱼ để thấy cách Ax được dựng từ các cột của A trong Lab",
      tex: "\\tok{Ax}{\\mathbf{A}\\mathbf{x}} = \\sum_{j=1}^{n} \\tok{xj}{x_j}\\,\\tok{aj}{\\mathbf{a}_j} = x_1\\tok{a1}{\\mathbf{a}_1} + x_2\\tok{a2}{\\mathbf{a}_2}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao sách MLCB khuyên nhìn <Tex>{"\\mathbf{A}\\mathbf{x}"}</Tex> như tổ hợp tuyến tính các <em>cột</em>{" "}
              thay vì chỉ nhớ quy tắc “hàng nhân cột”?
            </>
          ),
          answer: (
            <>
              Quy tắc “hàng nhân cột” chỉ giúp tính từng con số lẻ tẻ, còn góc nhìn cột cho biết ngay{" "}
              <strong>không gian đầu ra (Column Space)</strong>: mọi kết quả <Tex>{"\\mathbf{A}\\mathbf{x}"}</Tex> đều
              bắt buộc nằm trong bao tuyến tính của các cột <Tex>{"\\{\\mathbf{a}_1, \\dots, \\mathbf{a}_n\\}"}</Tex>.
              Trong Hồi quy tuyến tính <Tex>{"\\hat{\\mathbf{y}} = \\bar{\\mathbf{X}}\\mathbf{w}"}</Tex>, tìm{" "}
              <Tex>{"\\mathbf{w}"}</Tex> chính là tìm hình chiếu của nhãn <Tex>{"\\mathbf{y}"}</Tex> lên không gian căng
              bởi các cột đặc trưng!
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao cột thứ <Tex>{"j"}</Tex> của ma trận <Tex>{"\\mathbf{A}"}</Tex> lại chính là vị trí mới của vector
              đơn vị <Tex>{"\\mathbf{e}_j"}</Tex>?
            </>
          ),
          answer: (
            <>
              Vì vector cơ sở chuẩn <Tex>{"\\mathbf{e}_1 = [1, 0]^T"}</Tex> có <Tex>{"x_1 = 1, x_2 = 0"}</Tex>. Thay vào
              công thức tổ hợp cột ta được <Tex>{"\\mathbf{A}\\mathbf{e}_1 = 1\\cdot\\mathbf{a}_1 + 0\\cdot\\mathbf{a}_2 = \\mathbf{a}_1"}</Tex>.
              Do đó, chỉ cần biết <Tex>{"\\mathbf{e}_1, \\mathbf{e}_2"}</Tex> đi về đâu là hoàn toàn xác định được ma trận!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính Ax bằng tổ hợp cột và kiểm tra diện tích hình bình hành",
          scenario: (
            <>
              Cho ma trận <Tex>{"\\mathbf{A} = \\begin{bmatrix} 2 & 1 \\\\ -1 & 3 \\end{bmatrix}"}</Tex> và vector{" "}
              <Tex>{"\\mathbf{x} = \\begin{bmatrix} 3 \\\\ -2 \\end{bmatrix}"}</Tex>. Tính <Tex>{"\\mathbf{A}\\mathbf{x}"}</Tex>{" "}
              và định thức <Tex>{"\\det(\\mathbf{A})"}</Tex>.
            </>
          ),
          steps: [
            <>Tách hai cột: <Tex>{"\\mathbf{a}_1 = [2, -1]^T"}</Tex> và <Tex>{"\\mathbf{a}_2 = [1, 3]^T"}</Tex>.</>,
            <>Tổ hợp tuyến tính theo <Tex>{"x_1 = 3,\\, x_2 = -2"}</Tex>: <Tex>{"\\mathbf{A}\\mathbf{x} = 3\\begin{bmatrix}2\\\\-1\\end{bmatrix} - 2\\begin{bmatrix}1\\\\3\\end{bmatrix} = \\begin{bmatrix}6 - 2\\\\ -3 - 6\\end{bmatrix} = \\begin{bmatrix}4\\\\ -9\\end{bmatrix}"}</Tex>.</>,
            <>Tính định thức: <Tex>{"\\det(\\mathbf{A}) = 2\\cdot 3 - 1\\cdot(-1) = 7"}</Tex> (ô vuông đơn vị nở rộng diện tích gấp 7 lần).</>,
          ],
          result: (
            <>
              <Tex>{"\\mathbf{A}\\mathbf{x} = [4, -9]^T"}</Tex> và <Tex>{"\\det(\\mathbf{A}) = 7 > 0"}</Tex> (ma trận khả nghịch, bảo toàn chiều quay).
            </>
          ),
        },
        {
          title: "Nhận diện phép chiếu suy biến có cột phụ thuộc tuyến tính",
          scenario: (
            <>
              Cho <Tex>{"\\mathbf{A} = \\begin{bmatrix} 1 & 2 \\\\ 2 & 4 \\end{bmatrix}"}</Tex>. Hãy tìm tập hợp mọi đầu
              ra <Tex>{"\\mathbf{A}\\mathbf{x}"}</Tex> khi <Tex>{"\\mathbf{x} \\in \\mathbb{R}^2"}</Tex> thay đổi tùy ý.
            </>
          ),
          steps: [
            <>Quan sát hai cột: <Tex>{"\\mathbf{a}_1 = [1, 2]^T"}</Tex> và <Tex>{"\\mathbf{a}_2 = [2, 4]^T = 2\\mathbf{a}_1"}</Tex>.</>,
            <>Mọi tích ma trận–vector rút gọn thành: <Tex>{"\\mathbf{A}\\mathbf{x} = x_1\\mathbf{a}_1 + x_2(2\\mathbf{a}_1) = (x_1 + 2x_2)\\begin{bmatrix}1\\\\2\\end{bmatrix}"}</Tex>.</>,
            <>Định thức <Tex>{"\\det(\\mathbf{A}) = 1\\cdot 4 - 2\\cdot 2 = 0"}</Tex>, hạng <Tex>{"\\operatorname{rank}(\\mathbf{A}) = 1"}</Tex>.</>,
          ],
          result: (
            <>
              Toàn bộ mặt phẳng 2D bị ép bẹp lên đường thẳng <Tex>{"y = 2x"}</Tex>; hệ <Tex>{"\\mathbf{A}\\mathbf{x} = [1, 0]^T"}</Tex> vô nghiệm!
            </>
          ),
        },
      ],
    },
    {
      title: "Họ chuẩn Lp (Vector Norms) & Hình học quả cầu đơn vị",
      caption: "Chuyển đổi giữa Tròn L₂, Thoi L₁ và Vuông L∞ trong Lab để thấy hình dáng quả cầu đơn vị",
      tex: "\\tok{normp}{\\|\\mathbf{x}\\|_p} = \\Big(\\sum_{i=1}^{d} |\\tok{xi}{x_i}|^{\\tok{p}{p}}\\Big)^{1/\\tok{p}{p}}, \\quad \\tok{norm1}{\\|\\mathbf{x}\\|_1} = \\sum_{i=1}^d |x_i|, \\quad \\tok{norminf}{\\|\\mathbf{x}\\|_\\infty} = \\max_{1\\le i\\le d} |x_i|",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao chuẩn <Tex>{"L_1"}</Tex> lại có hình thoi nhọn ở các trục tọa độ và giúp tạo <strong>nghiệm thưa (sparse)</strong>{" "}
              trong Lasso?
            </>
          ),
          answer: (
            <>
              Tập hợp <Tex>{"|x_1| + |x_2| \\le 1"}</Tex> có 4 đỉnh nhọn nằm đúng trên các trục tọa độ{" "}
              <Tex>{"(\\pm 1, 0)"}</Tex> và <Tex>{"(0, \\pm 1)"}</Tex> (nơi tọa độ kia bằng 0 hoàn toàn!). Khi đường đồng
              mức hàm mất mát phình ra chạm vào vùng ràng buộc <Tex>{"L_1"}</Tex>, xác suất cực cao nó sẽ chạm ngay vào{" "}
              <strong>đỉnh nhọn</strong> — triệt tiêu các trọng số dư thừa về đúng số 0. Ngược lại, hình tròn{" "}
              <Tex>{"L_2"}</Tex> trơn đều mọi hướng nên tiếp điểm hiếm khi rơi trúng trục.
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao khi <Tex>{"p \\to \\infty"}</Tex>, biểu thức <Tex>{"(\\sum |x_i|^p)^{1/p}"}</Tex> lại hội tụ về{" "}
              <Tex>{"\\max_i |x_i|"}</Tex>?
            </>
          ),
          answer: (
            <>
              Đặt <Tex>{"M = \\max_i |x_i| > 0"}</Tex> rồi đặt nhân tử chung:{" "}
              <Tex>{"(\\sum |x_i|^p)^{1/p} = M \\big(\\sum (|x_i|/M)^p\\big)^{1/p}"}</Tex>. Mọi tỷ số{" "}
              <Tex>{"|x_i|/M < 1"}</Tex> mũ <Tex>{"p \\to \\infty"}</Tex> đều tắt dần về <Tex>{"0"}</Tex>, chỉ còn số hạng
              lớn nhất bằng <Tex>{"1"}</Tex>, và <Tex>{"k^{1/p} \\to 1"}</Tex> — còn lại đúng <Tex>{"M"}</Tex>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "So sánh ba chuẩn L₁, L₂, L∞ trên cùng một vector",
          scenario: (
            <>
              Tính <Tex>{"\\|\\mathbf{x}\\|_1,\\; \\|\\mathbf{x}\\|_2,\\; \\|\\mathbf{x}\\|_\\infty"}</Tex> cho vector{" "}
              <Tex>{"\\mathbf{x} = [3, -4, 0]^T"}</Tex> và kiểm tra bất đẳng thức thứ tự chuẩn.
            </>
          ),
          steps: [
            <>Chuẩn <Tex>{"L_1"}</Tex>: <Tex>{"\\|\\mathbf{x}\\|_1 = |3| + |-4| + |0| = 7"}</Tex>.</>,
            <>Chuẩn <Tex>{"L_2"}</Tex>: <Tex>{"\\|\\mathbf{x}\\|_2 = \\sqrt{3^2 + (-4)^2 + 0^2} = \\sqrt{25} = 5"}</Tex>.</>,
            <>Chuẩn <Tex>{"L_\\infty"}</Tex>: <Tex>{"\\|\\mathbf{x}\\|_\\infty = \\max(3, 4, 0) = 4"}</Tex>.</>,
          ],
          result: (
            <>
              <Tex>{"\\|\\mathbf{x}\\|_\\infty = 4 \\le \\|\\mathbf{x}\\|_2 = 5 \\le \\|\\mathbf{x}\\|_1 = 7"}</Tex> — luôn thỏa mãn <Tex>{"\\|\\mathbf{x}\\|_\\infty \\le \\|\\mathbf{x}\\|_2 \\le \\|\\mathbf{x}\\|_1 \\le \\sqrt{d}\\|\\mathbf{x}\\|_2"}</Tex>.
            </>
          ),
        },
        {
          title: "Chuẩn Frobenius của ma trận dùng trong Weight Decay",
          scenario: (
            <>
              Tính chuẩn Frobenius <Tex>{"\\|\\mathbf{W}\\|_F = \\sqrt{\\sum_{i,j} w_{ij}^2} = \\sqrt{\\operatorname{tr}(\\mathbf{W}^T\\mathbf{W})}"}</Tex>{" "}
              cho ma trận trọng số <Tex>{"\\mathbf{W} = \\begin{bmatrix} 1 & -2 \\\\ 2 & -4 \\end{bmatrix}"}</Tex>.
            </>
          ),
          steps: [
            <>Tổng bình phương các phần tử: <Tex>{"1^2 + (-2)^2 + 2^2 + (-4)^2 = 1 + 4 + 4 + 16 = 25"}</Tex>.</>,
            <>Kiểm tra qua vết: <Tex>{"\\mathbf{W}^T\\mathbf{W} = \\begin{bmatrix}5 & -10\\\\ -10 & 20\\end{bmatrix}"}</Tex>, có <Tex>{"\\operatorname{tr}(\\mathbf{W}^T\\mathbf{W}) = 5 + 20 = 25"}</Tex>.</>,
          ],
          result: (
            <>
              <Tex>{"\\|\\mathbf{W}\\|_F = \\sqrt{25} = 5"}</Tex> — tương đương chuẩn <Tex>{"L_2"}</Tex> khi trải phẳng ma trận thành vector dài.
            </>
          ),
        },
      ],
    },
    {
      title: "Trị riêng, Vector riêng & Ma trận Xác định dương (Positive Definite)",
      caption: "Các tia màu xanh lá trong Lab chính là các phương bất biến Av = λv của ma trận",
      tex: "\\tok{Amat}{\\mathbf{A}}\\tok{eigv}{\\mathbf{v}} = \\tok{lambda}{\\lambda}\\,\\tok{eigv}{\\mathbf{v}} \\;(\\mathbf{v}\\neq\\mathbf{0}), \\qquad \\tok{qform}{\\mathbf{x}^T\\mathbf{A}\\mathbf{x}} > 0 \\iff \\lambda_i > 0 \\;\\;(\\mathbf{A} = \\mathbf{A}^T)",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao để tìm trị riêng <Tex>{"\\lambda"}</Tex>, ta lại giải phương trình đặc trưng{" "}
              <Tex>{"\\det(\\mathbf{A} - \\lambda\\mathbf{I}) = 0"}</Tex>?
            </>
          ),
          answer: (
            <>
              Viết lại <Tex>{"\\mathbf{A}\\mathbf{v} = \\lambda\\mathbf{v}"}</Tex> thành{" "}
              <Tex>{"(\\mathbf{A} - \\lambda\\mathbf{I})\\mathbf{v} = \\mathbf{0}"}</Tex>. Ta cần tìm vector{" "}
              <Tex>{"\\mathbf{v} \\neq \\mathbf{0}"}</Tex>! Nếu ma trận <Tex>{"(\\mathbf{A} - \\lambda\\mathbf{I})"}</Tex>{" "}
              khả nghịch thì nghiệm duy nhất là tầm thường <Tex>{"\\mathbf{v} = \\mathbf{0}"}</Tex>. Vậy muốn có nghiệm
              khác không, ma trận <Tex>{"(\\mathbf{A} - \\lambda\\mathbf{I})"}</Tex> <strong>bắt buộc phải suy biến</strong>,
              tức định thức của nó phải bằng 0!
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao tính chất <strong>Xác định dương (PD)</strong> và <strong>Nửa xác định dương (PSD)</strong> lại xuất
              hiện dày đặc ở mọi chương của Machine Learning?
            </>
          ),
          answer: (
            <>
              Ba lý do sống còn: (1) Ma trận hiệp phương sai <Tex>{"\\boldsymbol{\\Sigma}"}</Tex> luôn PSD vì phương sai
              theo mọi phương chiếu <Tex>{"\\mathbf{u}^T\\boldsymbol{\\Sigma}\\mathbf{u} \\ge 0"}</Tex>; (2) Hàm mục tiêu
              có Hessian PD thì <strong>lồi chặt</strong> (hình cái bát hướng lên, cực tiểu duy nhất); (3) Cộng thêm{" "}
              <Tex>{"\\lambda\\mathbf{I}"}</Tex> (<Tex>{"\\lambda > 0"}</Tex>) vào ma trận PSD dịch mọi trị riêng lên{" "}
              <Tex>{"\\lambda_i + \\lambda > 0"}</Tex>, biến nó thành khả nghịch chắc chắn (chính là Ridge Regression!).
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tìm trị riêng, vector riêng và kiểm tra tính xác định dương",
          scenario: (
            <>
              Cho ma trận đối xứng <Tex>{"\\mathbf{A} = \\begin{bmatrix} 3 & 1 \\\\ 1 & 3 \\end{bmatrix}"}</Tex>. Tìm các
              cặp <Tex>{"(\\lambda_i, \\mathbf{v}_i)"}</Tex> và xét dấu của <Tex>{"\\mathbf{x}^T\\mathbf{A}\\mathbf{x}"}</Tex>.
            </>
          ),
          steps: [
            <>Giải <Tex>{"\\det(\\mathbf{A}-\\lambda\\mathbf{I}) = (3-\\lambda)^2 - 1 = \\lambda^2 - 6\\lambda + 8 = 0 \\implies \\lambda_1 = 4,\\; \\lambda_2 = 2"}</Tex>.</>,
            <>Với <Tex>{"\\lambda_1 = 4"}</Tex>: <Tex>{"-v_1 + v_2 = 0 \\implies \\mathbf{v}_1 = \\frac{1}{\\sqrt{2}}[1, 1]^T"}</Tex>. Với <Tex>{"\\lambda_2 = 2"}</Tex>: <Tex>{"v_1 + v_2 = 0 \\implies \\mathbf{v}_2 = \\frac{1}{\\sqrt{2}}[1, -1]^T"}</Tex>.</>,
            <>Vì <Tex>{"\\mathbf{A} = \\mathbf{A}^T"}</Tex> và cả hai trị riêng <Tex>{"4 > 0,\\; 2 > 0"}</Tex> nên <Tex>{"\\mathbf{A} \\succ 0"}</Tex> (xác định dương).</>,
          ],
          result: (
            <>
              Trị riêng <Tex>{"\\lambda_1 = 4,\\, \\lambda_2 = 2"}</Tex>; hai vector riêng vuông góc nhau và <Tex>{"\\mathbf{x}^T\\mathbf{A}\\mathbf{x} > 0, \\forall \\mathbf{x} \\neq \\mathbf{0}"}</Tex>.
            </>
          ),
        },
        {
          title: "Tính lũy thừa bậc cao A¹⁰ siêu tốc nhờ chéo hóa",
          scenario: (
            <>
              Vẫn với <Tex>{"\\mathbf{A} = \\begin{bmatrix} 3 & 1 \\\\ 1 & 3 \\end{bmatrix}"}</Tex>, hãy tính{" "}
              <Tex>{"\\mathbf{A}\\mathbf{u}"}</Tex> và <Tex>{"\\mathbf{A}^{10}\\mathbf{u}"}</Tex> cho vector{" "}
              <Tex>{"\\mathbf{u} = [2, 0]^T"}</Tex> mà không cần nhân ma trận 10 lần.
            </>
          ),
          steps: [
            <>Biểu diễn <Tex>{"\\mathbf{u}"}</Tex> qua cơ sở riêng: <Tex>{"[2, 0]^T = [1, 1]^T + [1, -1]^T"}</Tex>.</>,
            <>Mỗi lần nhân <Tex>{"\\mathbf{A}"}</Tex>, thành phần thứ nhất nhân <Tex>{"4"}</Tex>, thành phần thứ hai nhân <Tex>{"2"}</Tex>.</>,
            <>Sau 10 lần: <Tex>{"\\mathbf{A}^{10}\\mathbf{u} = 4^{10}\\begin{bmatrix}1\\\\1\\end{bmatrix} + 2^{10}\\begin{bmatrix}1\\\\-1\\end{bmatrix} = 1{,}048{,}576\\begin{bmatrix}1\\\\1\\end{bmatrix} + 1{,}024\\begin{bmatrix}1\\\\-1\\end{bmatrix}"}</Tex>.</>,
          ],
          result: (
            <>
              <Tex>{"\\mathbf{A}^{10}\\mathbf{u} = [1{,}049{,}600,\\; 1{,}047{,}552]^T"}</Tex> — hướng của kết quả bị hút mạnh về phía vector riêng ứng với trị riêng lớn nhất <Tex>{"\\lambda_1 = 4"}</Tex> (nguyên lý Power Iteration!).
            </>
          ),
        },
      ],
    },
  ],
  lab: <LinearAlgebraLab />,
  experiments: [
    <>Bấm <strong>Xoay 45°</strong>: diện tích hình bình hành vẫn bằng <Tex>{"1.000"}</Tex>, hình tròn <Tex>{"L_2"}</Tex> giữ nguyên hình dáng nhưng 2 tia vector riêng thực biến mất vì mọi vector đều bị xoay hướng.</>,
    <>Bấm <strong>Phép chiếu suy biến</strong>: quan sát toàn bộ lưới 2D và hình bình hành sụp đổ thành 1 đường thẳng duy nhất (<Tex>{"\\det(\\mathbf{A}) = 0"}</Tex>, một trị riêng bằng <Tex>{"0"}</Tex>).</>,
    <>Bấm <strong>Phản xạ</strong>: để ý thứ tự góc giữa <Tex>{"\\mathbf{a}_1"}</Tex> và <Tex>{"\\mathbf{a}_2"}</Tex> bị đảo ngược, hình bình hành đổi sang màu cam với <Tex>{"\\det(\\mathbf{A}) = -1"}</Tex>.</>,
    <>Chuyển quả cầu đơn vị sang <strong>Thoi L₁</strong> rồi kéo vector <Tex>{"\\mathbf{x}"}</Tex> trùng lên một tia vector riêng xanh lá: quan sát mũi tên <Tex>{"\\mathbf{A}\\mathbf{x}"}</Tex> nằm thẳng hàng tuyệt đối với <Tex>{"\\mathbf{x}"}</Tex>!</>,
  ],
  applications: [
    {
      field: "Giảm chiều dữ liệu",
      title: "Phân tích Thành phần Chính (PCA)",
      formulaLink: "\\boldsymbol{\\Sigma}\\mathbf{u}_k = \\lambda_k \\mathbf{u}_k",
      description: "PCA tìm các vector riêng ứng với K trị riêng lớn nhất của ma trận hiệp phương sai để giữ lại nhiều phương sai thông tin nhất khi nén dữ liệu nhiều chiều.",
    },
    {
      field: "Kiểm soát quá khớp",
      title: "Regularization L₂ (Ridge) & L₁ (Lasso)",
      formulaLink: "\\min_{\\mathbf{w}} \\mathcal{L}(\\mathbf{w}) + \\lambda_1\\|\\mathbf{w}\\|_1 + \\lambda_2\\|\\mathbf{w}\\|_2^2",
      description: "Chuẩn L₂ co đều trọng số và biến XᵀX + λI thành ma trận xác định dương khả nghịch, trong khi chuẩn L₁ tận dụng các đỉnh nhọn để lọc bỏ đặc trưng thừa.",
    },
    {
      field: "LLM & Truy vấn Vector",
      title: "Embedding Search & Self-Attention",
      formulaLink: "\\operatorname{Attention}(\\mathbf{Q},\\mathbf{K},\\mathbf{V}) = \\operatorname{softmax}\\!\\left(\\frac{\\mathbf{Q}\\mathbf{K}^T}{\\sqrt{d_k}}\\right)\\mathbf{V}",
      description: "Cả cơ sở dữ liệu Vector Search lẫn tầng Attention trong Transformer đều quy về phép nhân ma trận tốc độ cao đo tích vô hướng giữa hàng nghìn vector ngữ nghĩa.",
    },
  ],
  exercises: [
    {
      title: "Chứng minh XᵀX luôn nửa xác định dương và XᵀX + λI luôn khả nghịch",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\mathbf{z}^T(\\mathbf{X}^T\\mathbf{X} + \\lambda\\mathbf{I})\\mathbf{z} > 0",
      sourceNote: "Nền tảng giải tích của Linear & Ridge Regression (MLCB)",
      problem: (
        <>
          Cho ma trận dữ liệu bất kỳ <Tex>{"\\mathbf{X} \\in \\mathbb{R}^{N\\times d}"}</Tex> (không nhất thiết vuông hay
          đủ hạng) và hằng số <Tex>{"\\lambda > 0"}</Tex>. Chứng minh rằng: (a) <Tex>{"\\mathbf{X}^T\\mathbf{X}"}</Tex>{" "}
          đối xứng nửa xác định dương; (b) <Tex>{"\\mathbf{X}^T\\mathbf{X} + \\lambda\\mathbf{I}"}</Tex> xác định dương
          chặt và do đó luôn khả nghịch.
        </>
      ),
      hint: <>Dùng tính chất chuyển vị của tích <Tex>{"(\\mathbf{A}\\mathbf{B})^T = \\mathbf{B}^T\\mathbf{A}^T"}</Tex> và viết <Tex>{"\\mathbf{z}^T\\mathbf{X}^T\\mathbf{X}\\mathbf{z}"}</Tex> thành bình phương chuẩn <Tex>{"L_2"}</Tex>.</>,
      solutionSteps: [
        <>Kiểm tra đối xứng: <Tex>{"(\\mathbf{X}^T\\mathbf{X})^T = \\mathbf{X}^T(\\mathbf{X}^T)^T = \\mathbf{X}^T\\mathbf{X}"}</Tex>.</>,
        <>Với mọi <Tex>{"\\mathbf{z} \\in \\mathbb{R}^d"}</Tex>, ta có <Tex>{"\\mathbf{z}^T(\\mathbf{X}^T\\mathbf{X})\\mathbf{z} = (\\mathbf{X}\\mathbf{z})^T(\\mathbf{X}\\mathbf{z}) = \\|\\mathbf{X}\\mathbf{z}\\|_2^2 \\ge 0"}</Tex>, suy ra <Tex>{"\\mathbf{X}^T\\mathbf{X} \\succeq 0"}</Tex> (PSD).</>,
        <>Xét <Tex>{"\\mathbf{z} \\neq \\mathbf{0}"}</Tex>: <Tex>{"\\mathbf{z}^T(\\mathbf{X}^T\\mathbf{X} + \\lambda\\mathbf{I})\\mathbf{z} = \\|\\mathbf{X}\\mathbf{z}\\|_2^2 + \\lambda\\|\\mathbf{z}\\|_2^2 \\ge 0 + \\lambda\\|\\mathbf{z}\\|_2^2 > 0"}</Tex> (do <Tex>{"\\lambda > 0"}</Tex> và <Tex>{"\\|\\mathbf{z}\\|_2^2 > 0"}</Tex>).</>,
        <>Vì ma trận xác định dương có mọi trị riêng <Tex>{"\\mu_i \\ge \\lambda > 0"}</Tex>, định thức <Tex>{"\\det = \\prod \\mu_i > 0"}</Tex> nên luôn khả nghịch!</>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\mathbf{X}^T\\mathbf{X} + \\lambda\\mathbf{I} \\succ 0"}</Tex> luôn khả nghịch với mọi <Tex>{"\\lambda > 0"}</Tex> bất kể dữ liệu bị đa cộng tuyến hay <Tex>{"N < d"}</Tex>.
        </>
      ),
    },
    {
      title: "Mẹo tính ma trận khoảng cách Euclid không dùng vòng lặp (Vectorization)",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\|\\mathbf{x}_i - \\mathbf{z}_j\\|_2^2 = \\|\\mathbf{x}_i\\|_2^2 + \\|\\mathbf{z}_j\\|_2^2 - 2\\mathbf{x}_i^T\\mathbf{z}_j",
      sourceNote: "Kỹ thuật kinh điển Chương KNN trên machinelearningcoban.com",
      problem: (
        <>
          Trong thuật toán KNN và K-means, ta cần tính bình phương khoảng cách <Tex>{"L_2"}</Tex> giữa mọi cặp điểm từ{" "}
          <Tex>{"\\mathbf{X} \\in \\mathbb{R}^{N\\times d}"}</Tex> và <Tex>{"\\mathbf{Z} \\in \\mathbb{R}^{M\\times d}"}</Tex>.
          (a) Khai triển hằng đẳng thức tích vô hướng để đưa về phép nhân ma trận <Tex>{"\\mathbf{X}\\mathbf{Z}^T"}</Tex>;
          (b) Giải thích bẫy số học chấm động (floating-point) có thể làm xuất hiện số âm nhỏ như <Tex>{"-10^{-14}"}</Tex>{" "}
          khi lấy căn bậc hai!
        </>
      ),
      hint: <>Viết <Tex>{"\\|\\mathbf{x}-\\mathbf{z}\\|_2^2 = (\\mathbf{x}-\\mathbf{z})^T(\\mathbf{x}-\\mathbf{z})"}</Tex> và xét hai vector giống hệt nhau có tọa độ lớn.</>,
      solutionSteps: [
        <>Khai triển tích vô hướng: <Tex>{"(\\mathbf{x}_i - \\mathbf{z}_j)^T(\\mathbf{x}_i - \\mathbf{z}_j) = \\mathbf{x}_i^T\\mathbf{x}_i + \\mathbf{z}_j^T\\mathbf{z}_j - 2\\mathbf{x}_i^T\\mathbf{z}_j"}</Tex>.</>,
        <>Ở dạng ma trận: toàn bộ tích chéo nằm trong <Tex>{"-2\\mathbf{X}\\mathbf{Z}^T"}</Tex> (chạy BLAS cực nhanh, nhanh hơn 2 vòng for hàng trăm lần).</>,
        <>Bẫy số học: khi <Tex>{"\\mathbf{x}_i = \\mathbf{z}_j"}</Tex> có chuẩn lớn (ví dụ <Tex>{"10^4"}</Tex>), sai số làm tròn dấu phẩy động khiến <Tex>{"\\|\\mathbf{x}_i\\|_2^2 + \\|\\mathbf{z}_j\\|_2^2 - 2\\mathbf{x}_i^T\\mathbf{z}_j \\approx -1.4\\times 10^{-11}"}</Tex>, gọi <Tex>{"\\sqrt{\\cdot}"}</Tex> trực tiếp sẽ trả về <code>NaN</code>!</>,
      ],
      finalAnswer: (
        <>
          Dùng <Tex>{"\\mathbf{D}_{ij}^2 = \\|\\mathbf{x}_i\\|_2^2 + \\|\\mathbf{z}_j\\|_2^2 - 2(\\mathbf{X}\\mathbf{Z}^T)_{ij}"}</Tex> và luôn kẹp <Tex>{"\\max(0, \\cdot)"}</Tex> trước khi khai căn bậc hai.
        </>
      ),
    },
    {
      title: "Tính vết, định thức, trị riêng và nghịch đảo ma trận 2×2",
      kind: "Tính toán",
      formulaTex: "\\lambda_1 + \\lambda_2 = \\operatorname{tr}(\\mathbf{A}),\\; \\lambda_1\\lambda_2 = \\det(\\mathbf{A})",
      sourceNote: "Bài tập Ôn tập Đại số tuyến tính",
      problem: (
        <>
          Cho ma trận <Tex>{"\\mathbf{A} = \\begin{bmatrix} 4 & 2 \\\\ 1 & 3 \\end{bmatrix}"}</Tex>. Hãy tính: (a) Vết{" "}
          <Tex>{"\\operatorname{tr}(\\mathbf{A})"}</Tex> và định thức <Tex>{"\\det(\\mathbf{A})"}</Tex>; (b) Hai trị riêng{" "}
          <Tex>{"\\lambda_1, \\lambda_2"}</Tex> và các vector riêng tương ứng; (c) Ma trận nghịch đảo{" "}
          <Tex>{"\\mathbf{A}^{-1}"}</Tex>.
        </>
      ),
      hint: <>Áp dụng định lý Viète cho phương trình bậc hai <Tex>{"\\lambda^2 - \\operatorname{tr}(\\mathbf{A})\\lambda + \\det(\\mathbf{A}) = 0"}</Tex>.</>,
      solutionSteps: [
        <>Ta có <Tex>{"\\operatorname{tr}(\\mathbf{A}) = 4 + 3 = 7"}</Tex> và <Tex>{"\\det(\\mathbf{A}) = 4\\cdot 3 - 2\\cdot 1 = 10"}</Tex>.</>,
        <>Phương trình đặc trưng: <Tex>{"\\lambda^2 - 7\\lambda + 10 = 0 \\iff (\\lambda - 5)(\\lambda - 2) = 0 \\implies \\lambda_1 = 5,\\; \\lambda_2 = 2"}</Tex>.</>,
        <>Với <Tex>{"\\lambda_1 = 5"}</Tex>: <Tex>{"(4-5)v_1 + 2v_2 = 0 \\implies \\mathbf{v}_1 = [2, 1]^T"}</Tex>. Với <Tex>{"\\lambda_2 = 2"}</Tex>: <Tex>{"(4-2)v_1 + 2v_2 = 0 \\implies \\mathbf{v}_2 = [1, -1]^T"}</Tex>.</>,
        <>Nghịch đảo ma trận <Tex>{"2\\times 2"}</Tex>: <Tex>{"\\mathbf{A}^{-1} = \\frac{1}{\\det(\\mathbf{A})}\\begin{bmatrix} d & -b \\\\ -c & a \\end{bmatrix} = \\frac{1}{10}\\begin{bmatrix} 3 & -2 \\\\ -1 & 4 \\end{bmatrix}"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\operatorname{tr}=7,\\; \\det=10,\\; \\lambda_1=5\\,([2,1]^T),\\; \\lambda_2=2\\,([1,-1]^T)"}</Tex> và <Tex>{"\\mathbf{A}^{-1} = \\begin{bmatrix}0.3 & -0.2\\\\ -0.1 & 0.4\\end{bmatrix}"}</Tex>.
        </>
      ),
    },
    {
      title: "Bẫy đối xứng: Khi xᵀAx > 0 nhưng A không đối xứng!",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\mathbf{x}^T\\mathbf{A}\\mathbf{x} = \\mathbf{x}^T\\Big(\\frac{\\mathbf{A}+\\mathbf{A}^T}{2}\\Big)\\mathbf{x}",
      sourceNote: "Câu hỏi phân loại kinh điển",
      problem: (
        <>
          Xét ma trận không đối xứng <Tex>{"\\mathbf{A} = \\begin{bmatrix} 1 & 2 \\\\ -2 & 1 \\end{bmatrix}"}</Tex>. Hãy
          tính <Tex>{"\\mathbf{x}^T\\mathbf{A}\\mathbf{x}"}</Tex> với mọi <Tex>{"\\mathbf{x} = [x_1, x_2]^T \\neq \\mathbf{0}"}</Tex>,
          đồng thời kiểm tra xem <Tex>{"\\mathbf{A}"}</Tex> có trị riêng thực dương không! Từ đó rút ra lưu ý gì khi nói về
          ma trận xác định dương?
        </>
      ),
      hint: <>Khai triển trực tiếp <Tex>{"[x_1, x_2]\\begin{bmatrix}1&2\\\\-2&1\\end{bmatrix}\\begin{bmatrix}x_1\\\\x_2\\end{bmatrix}"}</Tex> và để ý hai số hạng chéo dấu.</>,
      solutionSteps: [
        <>Khai triển dạng toàn phương: <Tex>{"\\mathbf{x}^T\\mathbf{A}\\mathbf{x} = x_1^2 + 2x_1 x_2 - 2x_2 x_1 + x_2^2 = x_1^2 + x_2^2 > 0"}</Tex> với mọi <Tex>{"\\mathbf{x} \\neq \\mathbf{0}"}</Tex>!</>,
        <>Thế nhưng phương trình đặc trưng của <Tex>{"\\mathbf{A}"}</Tex> là <Tex>{"(1-\\lambda)^2 + 4 = 0 \\implies \\lambda = 1 \\pm 2i"}</Tex> (hoàn toàn không có trị riêng thực!).</>,
        <>Lý do: vì <Tex>{"\\mathbf{x}^T\\mathbf{A}\\mathbf{x}"}</Tex> là một số vô hướng nên bằng chuyển vị của chính nó <Tex>{"\\mathbf{x}^T\\mathbf{A}^T\\mathbf{x}"}</Tex>, suy ra dạng toàn phương chỉ phụ thuộc phần đối xứng <Tex>{"\\mathbf{S} = \\frac{1}{2}(\\mathbf{A}+\\mathbf{A}^T) = \\mathbf{I}"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          Trong Machine Learning, khái niệm Xác định dương <Tex>{"\\mathbf{A} \\succ 0"}</Tex> chuẩn mực luôn gắn kèm điều kiện <strong>A đối xứng</strong> (<Tex>{"\\mathbf{A} = \\mathbf{A}^T"}</Tex>) để tương đương 1–1 với việc mọi trị riêng đều thực dương.
        </>
      ),
    },
  ],
  takeaways: [
    <>Phép nhân <Tex>{"\\mathbf{A}\\mathbf{x}"}</Tex> là tổ hợp tuyến tính các cột của <Tex>{"\\mathbf{A}"}</Tex>; định thức <Tex>{"|\\det(\\mathbf{A})|"}</Tex> đo tỷ lệ co giãn thể tích và bằng <Tex>{"0"}</Tex> khi không gian bị ép suy biến.</>,
    <>Chuẩn <Tex>{"L_2"}</Tex> đo khoảng cách Euclid trơn đều, chuẩn <Tex>{"L_1"}</Tex> có đỉnh nhọn trên trục giúp tạo nghiệm thưa (Lasso), còn <Tex>{"L_\\infty"}</Tex> kiểm soát độ lệch cực đại.</>,
    <>Vector riêng là các trục bất biến chỉ bị co giãn bởi trị riêng <Tex>{"\\lambda"}</Tex>: <Tex>{"\\mathbf{A}\\mathbf{v} = \\lambda\\mathbf{v}"}</Tex>, với <Tex>{"\\operatorname{tr}(\\mathbf{A}) = \\sum \\lambda_i"}</Tex> và <Tex>{"\\det(\\mathbf{A}) = \\prod \\lambda_i"}</Tex>.</>,
    <>Ma trận thực đối xứng xác định dương (<Tex>{"\\mathbf{A} = \\mathbf{A}^T,\\; \\mathbf{x}^T\\mathbf{A}\\mathbf{x} > 0"}</Tex>) có mọi trị riêng dương, luôn khả nghịch và bảo đảm hàm bậc hai lồi chặt.</>,
  ],
};

export default function LinearAlgebraLesson() {
  return <CompleteLesson data={data} />;
}
