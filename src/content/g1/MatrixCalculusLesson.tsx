"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Slider, Toggle } from "@/components/lab/LabShell";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  centralDiffGrad,
  forwardDiffGrad,
  gradL2Error,
  gradRelativeError,
  quadraticForm,
  quadraticGrad,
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
  avec: {
    label: "Vector hệ số tuyến tính b (hoặc a)",
    desc: "Đạo hàm của tích vô hướng bᵀx theo x bằng chính vector cột b (cùng kích thước với x).",
    live: "bvec",
    color: PURPLE,
  },
  xvec: {
    label: "Điểm khảo sát x = [x₁, x₂]ᵀ",
    desc: "Vị trí hiện tại trên mặt phẳng tham số — có thể click hoặc kéo trực tiếp trong Lab.",
    live: "xvec",
    color: INK,
  },
  gradf: {
    label: "Gradient giải tích ∇f(x)",
    desc: "Vector hướng dốc tăng mạnh nhất, luôn vuông góc với đường đồng mức đi qua x.",
    live: "gradAna",
    color: ACCENT,
  },
  Amat: {
    label: "Ma trận bậc hai A",
    desc: "Quyết định độ cong (Hessian) của mặt bậc hai: bát tròn, elip nghiêng hay yên ngựa.",
    live: "Ainfo",
    color: GREEN,
  },
  AT: {
    label: "Ma trận chuyển vị Aᵀ",
    desc: "Khi A không đối xứng, cả A và Aᵀ đều đóng góp vào đạo hàm: ∇(xᵀAx) = (A + Aᵀ)x.",
    live: "symInfo",
    color: GREEN,
  },
  tr: {
    label: "Toán tử Vết tr(·) (Trace)",
    desc: "Tổng các phần tử trên đường chéo chính; bất biến dưới phép hoán vị vòng quanh tr(ABC) = tr(CAB).",
    color: PURPLE,
  },
  numGrad: {
    label: "Gradient xấp xỉ số ∇̂_ε f(x)",
    desc: "Ước lượng đạo hàm bằng sai phân trung tâm để kiểm lỗi (Gradient Checking) code giải tích.",
    live: "gradNum",
    color: CORAL,
  },
  eps: {
    label: "Bước sai phân ε = 10ᵏ",
    desc: "Khoảng dịch thử cực nhỏ; tối ưu quanh 10⁻⁵, quá lớn gây sai số cắt cụt, quá nhỏ gây khử số chấm động!",
    live: "eps",
    color: AMBER,
  },
  trunc: {
    label: "Sai số kiểm tra ‖∇f − ∇̂_ε f‖₂",
    desc: "Khoảng cách Euclid giữa đạo hàm giải tích và đạo hàm số tại điểm x.",
    live: "errL2",
    color: CORAL,
  },
};

/* ---------------- Surface Presets & Marching Squares Contours ---------------- */

type SurfacePreset = {
  id: "bowl" | "ellipse" | "saddle";
  label: string;
  A: Mat2;
  b: Vec2;
  levels: number[];
  note: string;
};

const SURFACES: SurfacePreset[] = [
  {
    id: "bowl",
    label: "Bát tròn",
    A: [
      [2.0, 0.0],
      [0.0, 2.0],
    ],
    b: [-0.8, -0.6],
    levels: [-0.2, 0.2, 0.8, 1.8, 3.2, 5.0, 7.2, 9.8, 12.8],
    note: "A = 2I xác định dương đẳng hướng: mọi vector gradient đều hướng xuyên tâm thẳng góc các vòng tròn.",
  },
  {
    id: "ellipse",
    label: "Elip nghiêng",
    A: [
      [3.0, 1.8],
      [1.0, 1.6],
    ],
    b: [-0.6, 0.4],
    levels: [-0.1, 0.3, 1.0, 2.2, 3.8, 5.8, 8.4, 11.5, 15.0],
    note: "A không đối xứng (a₁₂=1.8 ≠ a₂₁=1.0): gradient giải tích bắt buộc dùng ½(A + Aᵀ)x + b!",
  },
  {
    id: "saddle",
    label: "Yên ngựa",
    A: [
      [2.0, 0.4],
      [0.4, -1.8],
    ],
    b: [0.0, 0.0],
    levels: [-6.5, -4.2, -2.4, -1.0, -0.25, 0, 0.25, 1.0, 2.4, 4.2, 6.5],
    note: "Hai trị riêng trái dấu (λ₁ > 0 > λ₂): đường đồng mức là các nhánh hyperbol ôm quanh điểm dừng yên ngựa.",
  },
];

const VB = 460;
const PAD = 28;
const DOM = 2.8;
const sx = (x: number) => PAD + ((x + DOM) / (2 * DOM)) * (VB - 2 * PAD);
const sy = (y: number) => VB - PAD - ((y + DOM) / (2 * DOM)) * (VB - 2 * PAD);

/** Lightweight marching-squares contour extractor on [-DOM, DOM]^2. */
function buildContourPaths(
  evalFn: (x: number, y: number) => number,
  levels: number[],
  gridN = 44,
): { level: number; d: string }[] {
  const xs = Array.from({ length: gridN + 1 }, (_, i) => -DOM + (2 * DOM * i) / gridN);
  const ys = Array.from({ length: gridN + 1 }, (_, j) => -DOM + (2 * DOM * j) / gridN);
  const vals: number[][] = ys.map((y) => xs.map((x) => evalFn(x, y)));

  const interp = (p1: Vec2, p2: Vec2, v1: number, v2: number, lv: number): Vec2 => {
    const dv = v2 - v1;
    const t = Math.abs(dv) < 1e-12 ? 0.5 : clamp((lv - v1) / dv, 0, 1);
    return [p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t];
  };

  return levels.map((lv) => {
    const segs: string[] = [];
    for (let j = 0; j < gridN; j++) {
      const y0 = ys[j];
      const y1 = ys[j + 1];
      for (let i = 0; i < gridN; i++) {
        const x0 = xs[i];
        const x1 = xs[i + 1];
        const v00 = vals[j][i];
        const v10 = vals[j][i + 1];
        const v11 = vals[j + 1][i + 1];
        const v01 = vals[j + 1][i];

        const idx =
          (v00 >= lv ? 1 : 0) |
          (v10 >= lv ? 2 : 0) |
          (v11 >= lv ? 4 : 0) |
          (v01 >= lv ? 8 : 0);
        if (idx === 0 || idx === 15) continue;

        const bottom = interp([x0, y0], [x1, y0], v00, v10, lv);
        const right = interp([x1, y0], [x1, y1], v10, v11, lv);
        const top = interp([x0, y1], [x1, y1], v01, v11, lv);
        const left = interp([x0, y0], [x0, y1], v00, v01, lv);

        const addSeg = (a: Vec2, b: Vec2) => {
          segs.push(
            `M${sx(a[0]).toFixed(1)},${sy(a[1]).toFixed(1)}L${sx(b[0]).toFixed(1)},${sy(b[1]).toFixed(1)}`,
          );
        };

        switch (idx) {
          case 1:
          case 14:
            addSeg(left, bottom);
            break;
          case 2:
          case 13:
            addSeg(bottom, right);
            break;
          case 3:
          case 12:
            addSeg(left, right);
            break;
          case 4:
          case 11:
            addSeg(right, top);
            break;
          case 5:
            addSeg(left, top);
            addSeg(bottom, right);
            break;
          case 6:
          case 9:
            addSeg(bottom, top);
            break;
          case 7:
          case 8:
            addSeg(left, top);
            break;
          case 10:
            addSeg(left, bottom);
            addSeg(right, top);
            break;
        }
      }
    }
    return { level: lv, d: segs.join("") };
  });
}

function solveStationary(A: Mat2, b: Vec2): Vec2 | null {
  const s00 = A[0][0];
  const s01 = 0.5 * (A[0][1] + A[1][0]);
  const s11 = A[1][1];
  const det = s00 * s11 - s01 * s01;
  if (Math.abs(det) < 1e-8) return null;
  return [
    (-s11 * b[0] + s01 * b[1]) / det,
    (s01 * b[0] - s00 * b[1]) / det,
  ];
}

function MatrixCalculusLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [surfId, setSurfId] = useState<SurfacePreset["id"]>("ellipse");
  const [logEps, setLogEps] = useState<number>(-5);
  const [cubicRipple, setCubicRipple] = useState<boolean>(false);
  const [showField, setShowField] = useState<boolean>(true);
  const [probe, setProbe] = useState<Vec2>([1.35, -1.05]);

  const svgRef = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);

  const surf = SURFACES.find((s) => s.id === surfId)!;
  const eps = 10 ** logEps;

  // Constant offset 1.0 simulates typical non-zero loss baseline in IEEE-754 floating point;
  // optional nonlinear ripple 0.15*(sin(x1) + cos(x2)) exposes O(ε²) truncation error for large ε!
  const evalFn = useMemo(() => {
    return (x: number[]) => {
      const base = 1.0 + quadraticForm(surf.A, surf.b, x);
      if (!cubicRipple) return base;
      return base + 0.22 * (Math.sin(1.6 * x[0]) + Math.cos(1.6 * x[1]));
    };
  }, [surf, cubicRipple]);

  const gradAna = useMemo((): Vec2 => {
    const qg = quadraticGrad(surf.A, surf.b, probe);
    if (!cubicRipple) return qg;
    return [
      qg[0] + 0.22 * 1.6 * Math.cos(1.6 * probe[0]),
      qg[1] - 0.22 * 1.6 * Math.sin(1.6 * probe[1]),
    ];
  }, [surf, probe, cubicRipple]);

  const gradCentral = useMemo(() => centralDiffGrad(evalFn, probe, eps), [evalFn, probe, eps]);
  const gradForward = useMemo(() => forwardDiffGrad(evalFn, probe, eps), [evalFn, probe, eps]);

  const errCentral = gradL2Error(gradAna, gradCentral);
  const relCentral = gradRelativeError(gradAna, gradCentral);
  const errForward = gradL2Error(gradAna, gradForward);
  const fVal = evalFn(probe) - 1.0;

  useEffect(() => {
    const s01 = 0.5 * (surf.A[0][1] + surf.A[1][0]);
    store.setValues({
      xvec: `[${fmt(probe[0], 2)}, ${fmt(probe[1], 2)}]ᵀ`,
      bvec: `[${fmt(surf.b[0], 2)}, ${fmt(surf.b[1], 2)}]ᵀ`,
      Ainfo: `[[${fmt(surf.A[0][0], 1)}, ${fmt(surf.A[0][1], 1)}], [${fmt(surf.A[1][0], 1)}, ${fmt(surf.A[1][1], 1)}]]`,
      symInfo: `½(A+Aᵀ)₁₂ = ${fmt(s01, 2)}`,
      gradAna: `[${fmt(gradAna[0], 4)}, ${fmt(gradAna[1], 4)}]ᵀ`,
      gradNum: `[${fmt(gradCentral[0], 4)}, ${fmt(gradCentral[1], 4)}]ᵀ`,
      eps: eps.toExponential(1),
      errL2: errCentral.toExponential(2),
    });
  });

  const contours = useMemo(
    () => buildContourPaths((x, y) => evalFn([x, y]) - 1.0, surf.levels),
    [evalFn, surf.levels],
  );

  const stationary = useMemo(
    () => (cubicRipple ? null : solveStationary(surf.A, surf.b)),
    [surf, cubicRipple],
  );

  const fieldGrid = useMemo(() => {
    const coords = [-2.2, -1.65, -1.1, -0.55, 0, 0.55, 1.1, 1.65, 2.2];
    const arrows: { x: number; y: number; dx: number; dy: number; mag: number }[] = [];
    for (const y of coords) {
      for (const x of coords) {
        const qg = quadraticGrad(surf.A, surf.b, [x, y]);
        const gx = cubicRipple ? qg[0] + 0.22 * 1.6 * Math.cos(1.6 * x) : qg[0];
        const gy = cubicRipple ? qg[1] - 0.22 * 1.6 * Math.sin(1.6 * y) : qg[1];
        const mag = Math.hypot(gx, gy);
        if (mag < 1e-4) continue;
        const len = clamp(0.12 + 0.045 * mag, 0.12, 0.34);
        arrows.push({ x, y, dx: (gx / mag) * len, dy: (gy / mag) * len, mag });
      }
    }
    return arrows;
  }, [surf, cubicRipple]);

  const moveProbe = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = svgRef.current?.getBoundingClientRect();
    if (!r) return;
    const px = ((e.clientX - r.left) / r.width) * VB;
    const py = ((e.clientY - r.top) / r.height) * VB;
    const wx = clamp(-DOM + ((px - PAD) / (VB - 2 * PAD)) * (2 * DOM), -2.5, 2.5);
    const wy = clamp(-DOM + ((VB - PAD - py) / (VB - 2 * PAD)) * (2 * DOM), -2.5, 2.5);
    setProbe([wx, wy]);
  };

  // Visual scaling for gradient arrows at probe x
  const arrowScale = 0.24;
  const anaTip: Vec2 = [probe[0] + gradAna[0] * arrowScale, probe[1] + gradAna[1] * arrowScale];
  const numTip: Vec2 = [
    clamp(probe[0] + gradCentral[0] * arrowScale, -DOM * 1.2, DOM * 1.2),
    clamp(probe[1] + gradCentral[1] * arrowScale, -DOM * 1.2, DOM * 1.2),
  ];

  // Unit tangent perpendicular to analytical gradient
  const gNorm = Math.hypot(gradAna[0], gradAna[1]);
  const tangUnit: Vec2 = gNorm > 1e-5 ? [-gradAna[1] / gNorm, gradAna[0] / gNorm] : [1, 0];

  const checkVerdict =
    relCentral < 1e-7
      ? { label: "Khớp tuyệt vời (< 10⁻⁷)", tone: "bg-green/15 text-green" }
      : relCentral < 1e-4
        ? { label: "Chấp nhận được (< 10⁻⁴)", tone: "bg-accent-soft text-accent" }
        : { label: "Lệch lớn / Huỷ số!", tone: "bg-coral-soft text-coral" };

  const hiGrad = active === "gradf" || active === "Amat" || active === "AT";
  const hiNum = active === "numGrad" || active === "eps" || active === "trunc";

  return (
    <LabShell
      title="Trường Gradient & Kiểm tra Đạo hàm Số (Gradient Checking)"
      badge={
        <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${checkVerdict.tone}`}>
          {checkVerdict.label}
        </span>
      }
      hint="Kéo điểm x trên mặt đồng mức · Kéo log₁₀(ε) về −15 hoặc −1 để thấy sai số đạo hàm số tăng vọt"
      toolbar={
        <>
          {SURFACES.map((s) => (
            <LabButton
              key={s.id}
              variant={surfId === s.id ? "primary" : "ghost"}
              onClick={() => setSurfId(s.id)}
              title={s.note}
            >
              {s.label}
            </LabButton>
          ))}
        </>
      }
      controls={
        <>
          <div className="rounded-xl border border-line bg-paper/70 px-3 py-2 text-center text-xs text-ink-2">
            <Tex>{"f(\\mathbf{x}) = \\tfrac{1}{2}\\mathbf{x}^T\\mathbf{A}\\mathbf{x} + \\mathbf{b}^T\\mathbf{x}"}</Tex>
            <p className="mt-1 text-[11.5px] leading-snug text-muted">{surf.note}</p>
          </div>

          <Slider
            label="Bước sai phân"
            tex="\log_{10}\epsilon"
            tok="eps"
            value={logEps}
            min={-15}
            max={-0.5}
            step={0.25}
            format={(v) => `10^(${v.toFixed(2)}) ≈ ${(10 ** v).toExponential(1)}`}
            onChange={setLogEps}
          />

          <div className="space-y-2 px-2 pt-1">
            <Toggle label="Hiện lưới trường vector ∇f" checked={showField} onChange={setShowField} />
            <Toggle
              label="Thêm gợn phi tuyến (thấy O(ε²))"
              checked={cubicRipple}
              onChange={setCubicRipple}
            />
          </div>

          {/* Mini error comparison bar */}
          <div className="rounded-xl border border-line bg-paper/70 p-2.5 text-[11.5px]">
            <div className="mb-1 flex items-center justify-between text-muted">
              <span>Sai phân trung tâm O(ε²)</span>
              <span className="font-mono text-ink">{errCentral.toExponential(2)}</span>
            </div>
            <div className="flex items-center justify-between text-muted">
              <span>Sai phân tiến O(ε)</span>
              <span className="font-mono text-coral">{errForward.toExponential(2)}</span>
            </div>
          </div>
        </>
      }
      stats={[
        { label: "Điểm khảo sát x", value: `(${fmt(probe[0], 2)}, ${fmt(probe[1], 2)})`, tok: "xvec" },
        { label: "Giá trị f(x)", value: fmt(fVal, 3) },
        {
          label: "∇f(x) giải tích",
          value: `(${fmt(gradAna[0], 4)}, ${fmt(gradAna[1], 4)})`,
          tok: "gradf",
          color: ACCENT,
        },
        {
          label: "∇̂_ε f(x) trung tâm",
          value: `(${fmt(gradCentral[0], 4)}, ${fmt(gradCentral[1], 4)})`,
          tok: "numGrad",
          color: CORAL,
        },
        {
          label: "Sai số ‖∇f − ∇̂_ε f‖₂",
          value: errCentral.toExponential(2),
          tok: "trunc",
          color: errCentral < 1e-6 ? GREEN : CORAL,
        },
        {
          label: "Sai số tương đối",
          value: relCentral.toExponential(2),
          color: relCentral < 1e-7 ? GREEN : AMBER,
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
          moveProbe(e);
        }}
        onPointerMove={(e) => {
          if (!dragging.current) return;
          moveProbe(e);
        }}
        onPointerUp={() => {
          dragging.current = false;
        }}
        onPointerCancel={() => {
          dragging.current = false;
        }}
      >
        <defs>
          <clipPath id="mc-clip">
            <rect x={PAD} y={PAD} width={VB - 2 * PAD} height={VB - 2 * PAD} rx={10} />
          </clipPath>
          <marker id="mc-field" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.5" markerHeight="4.5" orient="auto">
            <path d="M0,1 L7,4 L0,7 z" fill="var(--muted)" />
          </marker>
          <marker id="mc-ana" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--accent)" />
          </marker>
          <marker id="mc-num" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--coral)" />
          </marker>
        </defs>

        {/* Outer border & axes */}
        <rect x={PAD} y={PAD} width={VB - 2 * PAD} height={VB - 2 * PAD} rx={10} fill="none" stroke="var(--line)" />
        <line x1={PAD} y1={sy(0)} x2={VB - PAD} y2={sy(0)} stroke="var(--line)" strokeWidth={1} />
        <line x1={sx(0)} y1={PAD} x2={sx(0)} y2={VB - PAD} stroke="var(--line)" strokeWidth={1} />

        <g clipPath="url(#mc-clip)">
          {/* Contour lines */}
          {contours.map((c, idx) => (
            <path
              key={`${surfId}-${idx}`}
              d={c.d}
              fill="none"
              stroke={c.level < 0 ? "var(--coral)" : c.level === 0 ? "var(--amber)" : "var(--accent)"}
              strokeOpacity={c.level === 0 ? 0.65 : 0.36}
              strokeWidth={c.level === 0 ? 1.5 : 1.15}
              strokeDasharray={c.level < 0 ? "4 3" : undefined}
            />
          ))}

          {/* Gradient Vector Field */}
          {showField &&
            fieldGrid.map((ar, i) => (
              <line
                key={i}
                x1={sx(ar.x)}
                y1={sy(ar.y)}
                x2={sx(ar.x + ar.dx)}
                y2={sy(ar.y + ar.dy)}
                stroke="var(--muted)"
                strokeOpacity={0.55}
                strokeWidth={1.1}
                markerEnd="url(#mc-field)"
              />
            ))}

          {/* Stationary point x* */}
          {stationary &&
            Math.abs(stationary[0]) <= DOM &&
            Math.abs(stationary[1]) <= DOM && (
              <g>
                <circle
                  cx={sx(stationary[0])}
                  cy={sy(stationary[1])}
                  r={5}
                  fill={surfId === "saddle" ? "var(--amber)" : "var(--green)"}
                  stroke="var(--surface)"
                  strokeWidth={1.8}
                />
                <text
                  x={sx(stationary[0]) + 8}
                  y={sy(stationary[1]) - 7}
                  className="fill-ink-2 font-mono text-[10px] font-medium"
                >
                  {surfId === "saddle" ? "yên ngựa (∇f=0)" : "cực tiểu (∇f=0)"}
                </text>
              </g>
            )}

          {/* Contour tangent line at probe x (showing orthogonality with ∇f) */}
          {gNorm > 1e-3 && (
            <line
              x1={sx(probe[0] - 0.75 * tangUnit[0])}
              y1={sy(probe[1] - 0.75 * tangUnit[1])}
              x2={sx(probe[0] + 0.75 * tangUnit[0])}
              y2={sy(probe[1] + 0.75 * tangUnit[1])}
              stroke="var(--green)"
              strokeWidth={1.4}
              strokeDasharray="4 3"
              opacity={0.85}
            />
          )}

          {/* Analytical Gradient Arrow ∇f(x) */}
          {gNorm > 1e-4 && (
            <line
              x1={sx(probe[0])}
              y1={sy(probe[1])}
              x2={sx(anaTip[0])}
              y2={sy(anaTip[1])}
              stroke="var(--accent)"
              strokeWidth={hiGrad ? 3.8 : 2.8}
              markerEnd="url(#mc-ana)"
            />
          )}

          {/* Numerical Central-Difference Gradient Arrow ∇̂_ε f(x) */}
          {Math.hypot(gradCentral[0], gradCentral[1]) > 1e-4 && (
            <line
              x1={sx(probe[0])}
              y1={sy(probe[1])}
              x2={sx(numTip[0])}
              y2={sy(numTip[1])}
              stroke="var(--coral)"
              strokeWidth={hiNum ? 3.2 : 2.1}
              strokeDasharray="5 3"
              markerEnd="url(#mc-num)"
            />
          )}

          {/* Draggable Probe Point x */}
          <circle
            cx={sx(probe[0])}
            cy={sy(probe[1])}
            r={12}
            fill="var(--accent)"
            fillOpacity={0.14}
          />
          <circle
            cx={sx(probe[0])}
            cy={sy(probe[1])}
            r={6.5}
            fill="var(--ink)"
            stroke="var(--surface)"
            strokeWidth={2.3}
          />
          <text
            x={sx(probe[0]) - 14}
            y={sy(probe[1]) + 16}
            className="fill-ink font-mono text-[11px] font-semibold"
          >
            x
          </text>
        </g>

        {/* Legend pill */}
        <g>
          <rect x={PAD + 8} y={PAD + 8} width={226} height={24} rx={12} fill="var(--surface)" stroke="var(--line)" opacity={0.92} />
          <line x1={PAD + 18} y1={PAD + 20} x2={PAD + 34} y2={PAD + 20} stroke="var(--accent)" strokeWidth={2.5} />
          <text x={PAD + 39} y={PAD + 23.5} className="fill-ink-2 font-mono text-[10px]">∇f giải tích</text>
          <line x1={PAD + 118} y1={PAD + 20} x2={PAD + 136} y2={PAD + 20} stroke="var(--coral)" strokeWidth={2.2} strokeDasharray="4 2" />
          <text x={PAD + 141} y={PAD + 23.5} className="fill-ink-2 font-mono text-[10px]">∇̂_ε số</text>
        </g>
      </svg>
    </LabShell>
  );
}

/* ---------------- Pedagogical Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Hầu hết mọi bài toán học máy đều kết thúc bằng việc tìm bộ trọng số <Tex>{"\\mathbf{w}"}</Tex> sao cho hàm mất
        mát <Tex>{"J(\\mathbf{w})"}</Tex> nhỏ nhất. Nếu phải tách rời hàng triệu biến <Tex>{"w_1, w_2, \\dots, w_d"}</Tex>{" "}
        để lấy đạo hàm riêng từng phần tử rồi ghép lại bằng vòng lặp, ta vừa dễ nhầm dấu vừa đánh mất hoàn toàn sức mạnh
        nhân ma trận song song.
      </P>
      <P>
        <strong>Giải tích ma trận (Matrix Calculus)</strong> cung cấp bộ quy tắc gọn ghẽ để lấy đạo hàm trực tiếp theo
        cả một vector hoặc ma trận chỉ trong 2–3 dòng biến đổi. Đặc biệt, tác giả Vũ Hữu Tiệp nhấn mạnh một “vũ khí sinh
        tồn” khi lập trình ML: luôn kiểm tra công thức đạo hàm giải tích vừa tính tay bằng{" "}
        <strong>xấp xỉ sai phân trung tâm (Numerical Gradient Checking)</strong> trước khi chạy huấn luyện!
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Quy ước chiều Denominator Layout",
      tex: "f: \\mathbb{R}^d \\to \\mathbb{R} \\implies \\nabla_{\\mathbf{x}} f(\\mathbf{x}) \\in \\mathbb{R}^d",
      body: "Trong sách MLCB và tối ưu hóa, đạo hàm của hàm vô hướng theo biến hình dáng nào sẽ giữ nguyên đúng hình dáng đó! Nhờ vậy phép cập nhật w ← w − η∇J(w) luôn khớp kích thước.",
    },
    {
      title: "Gradient luôn vuông góc với Đường đồng mức",
      tex: "df = \\nabla f(\\mathbf{x})^T d\\mathbf{x} = 0 \\implies \\nabla f(\\mathbf{x}) \\perp d\\mathbf{x}",
      body: "Dọc theo đường đồng mức f(x) = c, hàm không đổi (df = 0) nên vector tiếp tuyến dx vuông góc với ∇f(x). Gradient chỉ thẳng hướng dốc lên gắt nhất; đi ngược −∇f là hướng giảm nhanh nhất cục bộ.",
    },
    {
      title: "Ma trận Jacobian & Quy tắc chuỗi (Chain Rule)",
      tex: "\\mathbf{z} = g(\\mathbf{x}) \\implies \\nabla_{\\mathbf{x}} f(\\mathbf{z}) = \\Big(\\frac{\\partial \\mathbf{z}}{\\partial \\mathbf{x}}\\Big)^T \\nabla_{\\mathbf{z}} f(\\mathbf{z})",
      body: "Xương sống của thuật toán Lan truyền ngược (Backpropagation) trong mạng nơ-ron: nhân ngược chuyển vị Jacobian từng tầng từ đầu ra về đầu vào.",
    },
    {
      title: "Ma trận Hessian & Phân loại Điểm dừng",
      tex: "\\mathbf{H}_{ij} = \\frac{\\partial^2 f}{\\partial x_i \\partial x_j}:\\quad \\mathbf{H}\\succ 0\\text{ (cực tiểu)},\\; \\mathbf{H}\\text{ trái dấu (yên ngựa)}",
      body: "Tại điểm ∇f(x*) = 0, dấu các trị riêng của Hessian cho biết bề mặt cong lên mọi hướng (cực tiểu), úp xuống (cực đại) hay cong lên một chiều và chúc xuống chiều kia (điểm yên ngựa).",
    },
  ],
  formulas: [
    {
      title: "Đạo hàm Dạng Tuyến tính & Dạng Toàn phương (Quadratic Form)",
      caption: "Chuyển sang mẫu Elip nghiêng (A ≠ Aᵀ) trong Lab để kiểm chứng vai trò của (A + Aᵀ)",
      tex: "\\nabla_{\\mathbf{x}}\\big(\\tok{avec}{\\mathbf{b}}^T\\tok{xvec}{\\mathbf{x}}\\big) = \\tok{avec}{\\mathbf{b}}, \\qquad \\tok{gradf}{\\nabla_{\\mathbf{x}}\\big(\\mathbf{x}^T\\mathbf{A}\\mathbf{x}\\big)} = \\big(\\tok{Amat}{\\mathbf{A}} + \\tok{AT}{\\mathbf{A}^T}\\big)\\tok{xvec}{\\mathbf{x}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao đạo hàm của <Tex>{"\\mathbf{x}^T\\mathbf{A}\\mathbf{x}"}</Tex> lại là{" "}
              <Tex>{"(\\mathbf{A} + \\mathbf{A}^T)\\mathbf{x}"}</Tex> mà không phải chỉ <Tex>{"2\\mathbf{A}\\mathbf{x}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Khi khai triển tổng kép <Tex>{"\\mathbf{x}^T\\mathbf{A}\\mathbf{x} = \\sum_i \\sum_j a_{ij} x_i x_j"}</Tex>,
              biến <Tex>{"x_k"}</Tex> xuất hiện ở <strong>cả hai vai trò</strong>: làm hàng đầu (<Tex>{"i = k"}</Tex>, đi
              với <Tex>{"a_{kj} x_j"}</Tex>) và làm cột sau (<Tex>{"j = k"}</Tex>, đi với <Tex>{"a_{ik} x_i"}</Tex>). Lấy
              đạo hàm theo <Tex>{"x_k"}</Tex> cộng hai phần lại cho đúng hàng <Tex>{"k"}</Tex> của{" "}
              <Tex>{"\\mathbf{A}\\mathbf{x} + \\mathbf{A}^T\\mathbf{x}"}</Tex>! Chỉ khi{" "}
              <Tex>{"\\mathbf{A} = \\mathbf{A}^T"}</Tex> (ma trận đối xứng) công thức mới rút gọn thành{" "}
              <Tex>{"2\\mathbf{A}\\mathbf{x}"}</Tex>.
            </>
          ),
        },
        {
          question: (
            <>
              Làm sao kiểm tra nhanh chiều (dimension check) để không bao giờ viết nhầm chuyển vị giữa{" "}
              <Tex>{"\\mathbf{A}\\mathbf{x}"}</Tex> và <Tex>{"\\mathbf{x}^T\\mathbf{A}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Hãy nhớ quy tắc vàng: <Tex>{"\\mathbf{x}"}</Tex> là vector cột <Tex>{"d \\times 1"}</Tex>, nên{" "}
              <Tex>{"\\nabla_{\\mathbf{x}} f"}</Tex> cũng bắt buộc phải có cỡ <Tex>{"d \\times 1"}</Tex>! Trong{" "}
              <Tex>{"\\nabla_{\\mathbf{x}}(\\mathbf{x}^T\\mathbf{b})"}</Tex>, dù <Tex>{"\\mathbf{x}^T"}</Tex> nằm ngang,
              kết quả đạo hàm theo cột <Tex>{"\\mathbf{x}"}</Tex> vẫn phải là vector cột <Tex>{"\\mathbf{b}"}</Tex> (cỡ{" "}
              <Tex>{"d \\times 1"}</Tex>) chứ không phải hàng <Tex>{"\\mathbf{b}^T"}</Tex>.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính gradient cho ma trận A không đối xứng",
          scenario: (
            <>
              Cho <Tex>{"f(\\mathbf{x}) = \\mathbf{x}^T \\begin{bmatrix} 2 & 3 \\\\ -1 & 4 \\end{bmatrix} \\mathbf{x}"}</Tex>{" "}
              tại <Tex>{"\\mathbf{x} = [1, 2]^T"}</Tex>. Tính <Tex>{"\\nabla_{\\mathbf{x}} f(\\mathbf{x})"}</Tex> bằng công
              thức ma trận và đối chiếu khai triển giải tích sơ cấp.
            </>
          ),
          steps: [
            <>Tính <Tex>{"\\mathbf{A} + \\mathbf{A}^T = \\begin{bmatrix} 2 & 3 \\\\ -1 & 4 \\end{bmatrix} + \\begin{bmatrix} 2 & -1 \\\\ 3 & 4 \\end{bmatrix} = \\begin{bmatrix} 4 & 2 \\\\ 2 & 8 \\end{bmatrix}"}</Tex>.</>,
            <>Nhân với <Tex>{"\\mathbf{x} = [1, 2]^T"}</Tex>: <Tex>{"\\nabla f = \\begin{bmatrix} 4(1) + 2(2) \\\\ 2(1) + 8(2) \\end{bmatrix} = \\begin{bmatrix} 8 \\\\ 18 \\end{bmatrix}"}</Tex>.</>,
            <>Đối chiếu sơ cấp: <Tex>{"f(x_1, x_2) = 2x_1^2 + 2x_1 x_2 + 4x_2^2 \\implies [\\partial_{x_1}f, \\partial_{x_2}f]^T = [4x_1+2x_2,\\, 2x_1+8x_2]^T = [8, 18]^T"}</Tex> (khớp tuyệt đối! Nếu dùng nhầm <Tex>{"2\\mathbf{A}\\mathbf{x}"}</Tex> sẽ ra <Tex>{"[16, 14]^T"}</Tex> sai hoàn toàn).</>,
          ],
          result: (
            <>
              <Tex>{"\\nabla_{\\mathbf{x}} f(1, 2) = [8, 18]^T"}</Tex>.
            </>
          ),
        },
        {
          title: "Suy ra đạo hàm hàm mất mát Bình phương tối thiểu trong 3 dòng",
          scenario: (
            <>
              Áp dụng công thức F1 để tìm gradient theo <Tex>{"\\mathbf{w}"}</Tex> của{" "}
              <Tex>{"g(\\mathbf{w}) = \\frac{1}{2}\\|\\mathbf{X}\\mathbf{w} - \\mathbf{y}\\|_2^2"}</Tex>.
            </>
          ),
          steps: [
            <>Khai triển chuẩn <Tex>{"L_2"}</Tex>: <Tex>{"g(\\mathbf{w}) = \\frac{1}{2}(\\mathbf{w}^T\\mathbf{X}^T\\mathbf{X}\\mathbf{w} - 2\\mathbf{y}^T\\mathbf{X}\\mathbf{w} + \\mathbf{y}^T\\mathbf{y})"}</Tex>.</>,
            <>Đặt <Tex>{"\\mathbf{A} = \\mathbf{X}^T\\mathbf{X}"}</Tex> (đối xứng nên <Tex>{"\\mathbf{A}+\\mathbf{A}^T = 2\\mathbf{X}^T\\mathbf{X}"}</Tex>) và chú ý <Tex>{"\\mathbf{y}^T\\mathbf{X}\\mathbf{w} = (\\mathbf{X}^T\\mathbf{y})^T\\mathbf{w}"}</Tex>.</>,
            <>Lấy đạo hàm theo <Tex>{"\\mathbf{w}"}</Tex>: <Tex>{"\\nabla_{\\mathbf{w}} g = \\frac{1}{2}(2\\mathbf{X}^T\\mathbf{X}\\mathbf{w}) - \\mathbf{X}^T\\mathbf{y} + \\mathbf{0} = \\mathbf{X}^T(\\mathbf{X}\\mathbf{w} - \\mathbf{y})"}</Tex>.</>,
          ],
          result: (
            <>
              Thu ngay <Tex>{"\\nabla_{\\mathbf{w}} g = \\mathbf{X}^T(\\mathbf{X}\\mathbf{w} - \\mathbf{y})"}</Tex> không cần viết một dấu tổng <Tex>{"\\sum"}</Tex> nào!
            </>
          ),
        },
      ],
    },
    {
      title: "Mẹo Vết Ma trận (Trace Trick) & Đạo hàm theo Ma trận",
      caption: "Mọi số vô hướng xᵀAx đều bằng vết của chính nó — biến phép nhân vector thành phép xoay vòng ma trận",
      tex: "\\tok{tr}{\\operatorname{tr}}(\\mathbf{A}\\mathbf{B}\\mathbf{C}) = \\tok{tr}{\\operatorname{tr}}(\\mathbf{C}\\mathbf{A}\\mathbf{B}) = \\tok{tr}{\\operatorname{tr}}(\\mathbf{B}\\mathbf{C}\\mathbf{A}), \\qquad \\nabla_{\\mathbf{X}}\\operatorname{tr}(\\mathbf{A}\\mathbf{X}) = \\tok{AT}{\\mathbf{A}^T}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao chỉ được phép <strong>hoán vị vòng quanh</strong> <Tex>{"\\operatorname{tr}(\\mathbf{A}\\mathbf{B}\\mathbf{C}) = \\operatorname{tr}(\\mathbf{C}\\mathbf{A}\\mathbf{B})"}</Tex>{" "}
              mà <em>không</em> được đổi chỗ tùy ý thành <Tex>{"\\operatorname{tr}(\\mathbf{A}\\mathbf{C}\\mathbf{B})"}</Tex>?
            </>
          ),
          answer: (
            <>
              Vì nền tảng của nó là <Tex>{"\\operatorname{tr}(\\mathbf{U}\\mathbf{V}) = \\sum_i \\sum_k u_{ik} v_{ki} = \\operatorname{tr}(\\mathbf{V}\\mathbf{U})"}</Tex>{" "}
              khi kích thước nhân khớp nhau! Đặt <Tex>{"\\mathbf{U} = \\mathbf{A}\\mathbf{B}"}</Tex> và{" "}
              <Tex>{"\\mathbf{V} = \\mathbf{C}"}</Tex> cho phép bê nguyên khối <Tex>{"\\mathbf{C}"}</Tex> ra đầu thành{" "}
              <Tex>{"\\operatorname{tr}(\\mathbf{C}\\mathbf{A}\\mathbf{B})"}</Tex>. Ngược lại, đổi chỗ hai ma trận đứng
              cạnh nhau <Tex>{"\\mathbf{B}\\mathbf{C} \\to \\mathbf{C}\\mathbf{B}"}</Tex> vừa có thể sai chiều nhân, vừa
              cho giá trị vết hoàn toàn khác!
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao “Trace Trick” lại cực kỳ lợi hại trong Thống kê nhiều chiều và Deep Learning?
            </>
          ),
          answer: (
            <>
              Vì một số thực <Tex>{"s \\in \\mathbb{R}"}</Tex> coi như ma trận <Tex>{"1\\times 1"}</Tex> có{" "}
              <Tex>{"s = \\operatorname{tr}(s)"}</Tex>! Nhờ đó biểu thức{" "}
              <Tex>{"\\mathbf{x}^T\\boldsymbol{\\Sigma}^{-1}\\mathbf{x} = \\operatorname{tr}(\\mathbf{x}^T\\boldsymbol{\\Sigma}^{-1}\\mathbf{x}) = \\operatorname{tr}(\\boldsymbol{\\Sigma}^{-1}\\mathbf{x}\\mathbf{x}^T)"}</Tex>{" "}
              giúp gom toàn bộ dữ liệu <Tex>{"\\sum_i \\mathbf{x}_i\\mathbf{x}_i^T"}</Tex> tách rời khỏi tham số{" "}
              <Tex>{"\\boldsymbol{\\Sigma}^{-1}"}</Tex> khi ước lượng MLE cho phân phối chuẩn nhiều chiều!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính nhanh vết của ma trận hạng 1 cỡ 1000×1000",
          scenario: (
            <>
              Cho hai vector cột <Tex>{"\\mathbf{u} = [1, 2, -3]^T"}</Tex> và <Tex>{"\\mathbf{v} = [4, -1, 5]^T"}</Tex>.
              Tính <Tex>{"\\operatorname{tr}(\\mathbf{u}\\mathbf{v}^T)"}</Tex> mà không cần nhân tạo ra ma trận{" "}
              <Tex>{"3\\times 3"}</Tex>.
            </>
          ),
          steps: [
            <>Áp dụng tính chất hoán vị vòng quanh cho <Tex>{"\\mathbf{u}"}</Tex> (<Tex>{"3\\times 1"}</Tex>) và <Tex>{"\\mathbf{v}^T"}</Tex> (<Tex>{"1\\times 3"}</Tex>):</>,
            <><Tex>{"\\operatorname{tr}(\\mathbf{u}\\mathbf{v}^T) = \\operatorname{tr}(\\mathbf{v}^T\\mathbf{u}) = \\mathbf{v}^T\\mathbf{u}"}</Tex> (vì <Tex>{"\\mathbf{v}^T\\mathbf{u}"}</Tex> là số vô hướng <Tex>{"1\\times 1"}</Tex>!).</>,
            <>Tính tích vô hướng: <Tex>{"4(1) + (-1)(2) + 5(-3) = 4 - 2 - 15 = -13"}</Tex>.</>,
          ],
          result: (
            <>
              <Tex>{"\\operatorname{tr}(\\mathbf{u}\\mathbf{v}^T) = -13"}</Tex> — giảm độ phức tạp từ <Tex>{"\\mathcal{O}(d^2)"}</Tex> xuống <Tex>{"\\mathcal{O}(d)"}</Tex>!
            </>
          ),
        },
        {
          title: "Đạo hàm chuẩn Frobenius cho tầng Linear Y = WX",
          scenario: (
            <>
              Tìm đạo hàm theo ma trận trọng số <Tex>{"\\mathbf{W}"}</Tex> của hàm mất mát{" "}
              <Tex>{"L(\\mathbf{W}) = \\frac{1}{2}\\|\\mathbf{W}\\mathbf{X} - \\mathbf{Y}\\|_F^2"}</Tex>.
            </>
          ),
          steps: [
            <>Viết qua vết: <Tex>{"L(\\mathbf{W}) = \\frac{1}{2}\\operatorname{tr}\\big((\\mathbf{W}\\mathbf{X}-\\mathbf{Y})^T(\\mathbf{W}\\mathbf{X}-\\mathbf{Y})\\big)"}</Tex>.</>,
            <>Khai triển và dùng <Tex>{"\\nabla_{\\mathbf{W}}\\operatorname{tr}(\\mathbf{W}\\mathbf{X}\\mathbf{Y}^T) = (\\mathbf{X}\\mathbf{Y}^T)^T = \\mathbf{Y}\\mathbf{X}^T"}</Tex> cùng <Tex>{"\\nabla_{\\mathbf{W}}\\operatorname{tr}(\\mathbf{W}\\mathbf{X}\\mathbf{X}^T\\mathbf{W}^T) = 2\\mathbf{W}\\mathbf{X}\\mathbf{X}^T"}</Tex>.</>,
            <>Rút gọn: <Tex>{"\\nabla_{\\mathbf{W}} L = (\\mathbf{W}\\mathbf{X} - \\mathbf{Y})\\mathbf{X}^T"}</Tex>.</>,
          ],
          result: (
            <>
              <Tex>{"\\nabla_{\\mathbf{W}} L = (\\mathbf{W}\\mathbf{X} - \\mathbf{Y})\\mathbf{X}^T"}</Tex> — công thức lan truyền ngược chuẩn mực của tầng Fully-Connected!
            </>
          ),
        },
      ],
    },
    {
      title: "Kiểm tra Đạo hàm bằng Sai phân Trung tâm (Numerical Gradient Checking)",
      caption: "Kéo thanh trượt log₁₀(ε) trong Lab để thấy vùng ngọt ngào ε ≈ 10⁻⁵ và hiện tượng mất chữ số có nghĩa",
      tex: "\\tok{numGrad}{\\hat{\\nabla}_{\\epsilon} f(x_i)} = \\frac{f(x_i + \\tok{eps}{\\epsilon}) - f(x_i - \\tok{eps}{\\epsilon})}{2\\tok{eps}{\\epsilon}} = \\tok{gradf}{\\frac{\\partial f}{\\partial x_i}} + \\tok{trunc}{\\mathcal{O}(\\epsilon^2)}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao sách MLCB khuyên dùng <strong>sai phân trung tâm</strong>{" "}
              <Tex>{"\\frac{f(x+\\epsilon)-f(x-\\epsilon)}{2\\epsilon}"}</Tex> thay vì định nghĩa đạo hàm quen thuộc ở phổ
              thông <Tex>{"\\frac{f(x+\\epsilon)-f(x)}{\\epsilon}"}</Tex> (sai phân tiến)?
            </>
          ),
          answer: (
            <>
              Khai triển Taylor đến bậc 3: <Tex>{"f(x+\\epsilon) = f(x) + \\epsilon f'(x) + \\frac{1}{2}\\epsilon^2 f''(x) + \\frac{1}{6}\\epsilon^3 f'''(x) + \\dots"}</Tex>{" "}
              và <Tex>{"f(x-\\epsilon) = f(x) - \\epsilon f'(x) + \\frac{1}{2}\\epsilon^2 f''(x) - \\frac{1}{6}\\epsilon^3 f'''(x) + \\dots"}</Tex>.
              Khi lấy hiệu hai vế, số hạng bậc chẵn <Tex>{"\\frac{1}{2}\\epsilon^2 f''(x)"}</Tex>{" "}
              <strong>triệt tiêu sạch sẽ</strong>! Chia cho <Tex>{"2\\epsilon"}</Tex> chỉ còn dư sai số{" "}
              <Tex>{"\\mathcal{O}(\\epsilon^2)"}</Tex> вместо <Tex>{"\\mathcal{O}(\\epsilon)"}</Tex>. Với{" "}
              <Tex>{"\\epsilon = 10^{-5}"}</Tex>, sai số giảm từ <Tex>{"10^{-5}"}</Tex> xuống <Tex>{"10^{-10}"}</Tex> —
              chính xác gấp khoảng <strong>100.000 lần</strong>!
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao không chọn <Tex>{"\\epsilon"}</Tex> cực nhỏ như <Tex>{"10^{-15}"}</Tex> để sai số cắt cụt{" "}
              <Tex>{"\\mathcal{O}(\\epsilon^2)"}</Tex> càng gần 0 hơn nữa?
            </>
          ),
          answer: (
            <>
              Vì số thực <code>float64</code> trong máy tính chỉ lưu được khoảng <strong>15–17 chữ số thập phân</strong>{" "}
              có nghĩa (<Tex>{"u \\approx 2.2\\times 10^{-16}"}</Tex>)! Khi <Tex>{"f(x) \\approx 1"}</Tex> và{" "}
              <Tex>{"\\epsilon = 10^{-15}"}</Tex>, hai số <Tex>{"f(x+\\epsilon)"}</Tex> và <Tex>{"f(x-\\epsilon)"}</Tex>{" "}
              giống hệt nhau ở 15 chữ số đầu; phép trừ làm mất sạch chữ số có nghĩa (<em>catastrophic cancellation</em>),
              khiến sai số làm tròn bùng nổ tỷ lệ với <Tex>{"u / \\epsilon"}</Tex>! Chọn{" "}
              <Tex>{"\\epsilon \\in [10^{-6}, 10^{-4}]"}</Tex> cân bằng hoàn hảo hai nguồn sai số này.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Đọ độ chính xác giữa Sai phân tiến và Sai phân trung tâm",
          scenario: (
            <>
              Xét hàm <Tex>{"f(x) = x^3"}</Tex> tại <Tex>{"x = 2"}</Tex> (đạo hàm đúng <Tex>{"f'(2) = 3(2^2) = 12"}</Tex>)
              với bước thử khá thô <Tex>{"\\epsilon = 0.01"}</Tex>.
            </>
          ),
          steps: [
            <>Sai phân tiến: <Tex>{"\\frac{2.01^3 - 2^3}{0.01} = \\frac{8.120601 - 8}{0.01} = 12.0601"}</Tex> (lệch <Tex>{"0.0601 \\approx 6\\epsilon"}</Tex>).</>,
            <>Sai phân trung tâm: <Tex>{"\\frac{2.01^3 - 1.99^3}{0.02} = \\frac{8.120601 - 7.880599}{0.02} = 12.0001"}</Tex> (chỉ lệch <Tex>{"0.0001 = \\epsilon^2"}</Tex>!).</>,
          ],
          result: (
            <>
              Ngay tại <Tex>{"\\epsilon = 0.01"}</Tex>, sai phân trung tâm đã chính xác hơn sai phân tiến <strong>601 lần</strong>!
            </>
          ),
        },
        {
          title: "Tại sao chỉ dùng đạo hàm số để kiểm lỗi (debug), không dùng để huấn luyện?",
          scenario: (
            <>
              Một mạng nơ-ron nhỏ có <Tex>{"d = 1{,}000{,}000"}</Tex> trọng số. So sánh số lượt tính hàm mất mát{" "}
              <Tex>{"J(\\mathbf{w})"}</Tex> trong 1 bước cập nhật giữa Sai phân trung tâm và Backpropagation.
            </>
          ),
          steps: [
            <>Sai phân trung tâm phải dịch riêng từng biến <Tex>{"w_i \\pm \\epsilon"}</Tex>, tốn <Tex>{"2d = 2{,}000{,}000"}</Tex> lần chạy lan truyền tiến (forward pass) chỉ cho 1 bước cập nhật!</>,
            <>Đạo hàm giải tích (Backpropagation) tính toàn bộ vector <Tex>{"\\nabla_{\\mathbf{w}} J"}</Tex> với chi phí chỉ tương đương ~2–3 lần forward pass!</>,
          ],
          result: (
            <>
              Sai phân trung tâm chậm hơn khoảng <strong>1 triệu lần</strong> trên mô hình triệu tham số — chỉ bật trên vài chục chiều ngẫu nhiên khi viết unit test kiểm tra code gradient, rồi tắt đi khi train thật!
            </>
          ),
        },
      ],
    },
  ],
  lab: <MatrixCalculusLab />,
  experiments: [
    <>Chọn <strong>Elip nghiêng</strong> rồi rê điểm <Tex>{"\\mathbf{x}"}</Tex> quanh mặt phẳng: chú ý mũi tên <Tex>{"\\nabla f(\\mathbf{x})"}</Tex> luôn vuông góc <Tex>{"90^\\circ"}</Tex> với đường nét đứt tiếp tuyến màu xanh lá tại mọi vị trí.</>,
    <>Giữ <Tex>{"\\log_{10}\\epsilon = -5"}</Tex>: mũi tên nét đứt <Tex>{"\\hat{\\nabla}_\\epsilon f"}</Tex> đè khít hoàn toàn lên mũi tên giải tích với sai số cỡ <Tex>{"10^{-12}"}</Tex>.</>,
    <>Kéo <Tex>{"\\log_{10}\\epsilon"}</Tex> xuống cực nhỏ (<Tex>{"-14.5"}</Tex> đến <Tex>{"-15"}</Tex>): quan sát mũi tên cam nhảy loạn xạ và huy hiệu báo <strong>Huỷ số!</strong> do tràn giới hạn dấu phẩy động 64-bit.</>,
    <>Bật <strong>Thêm gợn phi tuyến</strong> rồi kéo <Tex>{"\\log_{10}\\epsilon"}</Tex> lên <Tex>{"-1"}</Tex>: nhìn bảng so sánh bên phải để thấy sai số sai phân trung tâm <Tex>{"\\mathcal{O}(\\epsilon^2)"}</Tex> nhỏ hơn hẳn sai phân tiến <Tex>{"\\mathcal{O}(\\epsilon)"}</Tex>.</>,
  ],
  applications: [
    {
      field: "Kiểm thử Deep Learning",
      title: "torch.autograd.gradcheck",
      formulaLink: "\\frac{\\|\\nabla f - \\hat{\\nabla}_\\epsilon f\\|_2}{\\|\\nabla f\\|_2 + \\|\\hat{\\nabla}_\\epsilon f\\|_2} < 10^{-6}",
      description: "Khi tự viết custom CUDA kernel hoặc hàm mất mát mới trong PyTorch/JAX, lập trình viên dùng đúng công thức sai phân trung tâm ở độ chính xác float64 để bắt lỗi đạo hàm.",
    },
    {
      field: "Tối ưu hóa bậc hai",
      title: "Phương pháp Newton & L-BFGS",
      formulaLink: "\\mathbf{x}_{t+1} = \\mathbf{x}_t - \\big(\\nabla^2 f(\\mathbf{x}_t)\\big)^{-1}\\nabla f(\\mathbf{x}_t)",
      description: "Dùng nghịch đảo ma trận Hessian (tương đương A⁻¹ trong mặt bậc hai) để xoay thẳng hướng gradient về tâm elip chỉ sau 1 bước thay vì đi zíc-zắc.",
    },
    {
      field: "Vượt thoát Điểm yên ngựa",
      title: "Hình học Loss Landscape mạng sâu",
      formulaLink: "\\nabla f(\\mathbf{w}^*) = \\mathbf{0}, \\quad \\lambda_{\\min}(\\mathbf{H}) < 0 < \\lambda_{\\max}(\\mathbf{H})",
      description: "Trong không gian hàng triệu chiều của mạng nơ-ron, cực tiểu địa phương xấu rất hiếm gặp mà hầu hết điểm ∇f = 0 là điểm yên ngựa (như mẫu thứ 3 trong Lab).",
    },
  ],
  exercises: [
    {
      title: "Tính gradient và tìm cực tiểu của hàm bậc hai tổng quát",
      kind: "Tính toán",
      formulaTex: "\\nabla_{\\mathbf{x}} f = \\tfrac{1}{2}(\\mathbf{A}+\\mathbf{A}^T)\\mathbf{x} + \\mathbf{b} = \\mathbf{0}",
      sourceNote: "Bài tập Giải tích ma trận sách MLCB",
      problem: (
        <>
          Cho hàm số <Tex>{"f(\\mathbf{x}) = \\frac{1}{2}\\mathbf{x}^T\\mathbf{A}\\mathbf{x} + \\mathbf{b}^T\\mathbf{x}"}</Tex>{" "}
          với <Tex>{"\\mathbf{A} = \\begin{bmatrix} 4 & 1 \\\\ 3 & 2 \\end{bmatrix}"}</Tex> và{" "}
          <Tex>{"\\mathbf{b} = \\begin{bmatrix} -6 \\\\ -5 \\end{bmatrix}"}</Tex>. Hãy: (a) Tìm biểu thức{" "}
          <Tex>{"\\nabla_{\\mathbf{x}} f(\\mathbf{x})"}</Tex> và ma trận Hessian <Tex>{"\\nabla^2 f(\\mathbf{x})"}</Tex>;
          (b) Giải tìm điểm dừng <Tex>{"\\mathbf{x}^*"}</Tex> và chứng minh đó là cực tiểu toàn cục duy nhất.
        </>
      ),
      hint: <>Phần đối xứng hóa <Tex>{"\\mathbf{S} = \\frac{1}{2}(\\mathbf{A}+\\mathbf{A}^T)"}</Tex> chính là ma trận Hessian!</>,
      solutionSteps: [
        <>Tính <Tex>{"\\mathbf{S} = \\frac{1}{2}(\\mathbf{A}+\\mathbf{A}^T) = \\frac{1}{2}\\begin{bmatrix} 8 & 4 \\\\ 4 & 4 \\end{bmatrix} = \\begin{bmatrix} 4 & 2 \\\\ 2 & 2 \\end{bmatrix}"}</Tex>.</>,
        <>Suy ra <Tex>{"\\nabla_{\\mathbf{x}} f(\\mathbf{x}) = \\mathbf{S}\\mathbf{x} + \\mathbf{b} = \\begin{bmatrix} 4x_1 + 2x_2 - 6 \\\\ 2x_1 + 2x_2 - 5 \\end{bmatrix}"}</Tex> và Hessian <Tex>{"\\mathbf{H} = \\mathbf{S}"}</Tex>.</>,
        <>Giải <Tex>{"\\nabla f = \\mathbf{0}"}</Tex>: lấy phương trình (1) trừ (2) được <Tex>{"2x_1 - 1 = 0 \\implies x_1^* = 0.5"}</Tex>, thế lại được <Tex>{"2(0.5) + 2x_2^* = 5 \\implies x_2^* = 2"}</Tex>.</>,
        <>Kiểm tra Hessian <Tex>{"\\mathbf{S}"}</Tex>: <Tex>{"s_{11} = 4 > 0"}</Tex> và <Tex>{"\\det(\\mathbf{S}) = 4(2) - 2^2 = 4 > 0"}</Tex> (tiêu chuẩn Sylvester) nên <Tex>{"\\mathbf{S} \\succ 0"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\mathbf{x}^* = [0.5,\\; 2]^T"}</Tex> là điểm cực tiểu toàn cục duy nhất với <Tex>{"f(\\mathbf{x}^*) = \\frac{1}{2}\\mathbf{b}^T\\mathbf{x}^* = -6.5"}</Tex>.
        </>
      ),
    },
    {
      title: "Đạo hàm hàm Log-Sum-Exp và mối liên hệ với Softmax",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\operatorname{LSE}(\\mathbf{z}) = \\log\\!\\Big(\\sum_{k=1}^C e^{z_k}\\Big)",
      sourceNote: "Nền tảng Softmax Regression trên machinelearningcoban.com",
      problem: (
        <>
          Cho hàm <Tex>{"f(\\mathbf{z}) = \\log\\big(\\sum_{k=1}^C \\exp(z_k)\\big)"}</Tex> với{" "}
          <Tex>{"\\mathbf{z} \\in \\mathbb{R}^C"}</Tex>. Hãy tính vector gradient <Tex>{"\\nabla_{\\mathbf{z}} f(\\mathbf{z})"}</Tex>{" "}
          và ma trận Hessian <Tex>{"\\nabla^2_{\\mathbf{z}} f(\\mathbf{z})"}</Tex>.
        </>
      ),
      hint: <>Lấy đạo hàm riêng theo từng thành phần <Tex>{"z_i"}</Tex> rồi đặt <Tex>{"a_i = \\frac{e^{z_i}}{\\sum_k e^{z_k}}"}</Tex> (vector Softmax <Tex>{"\\mathbf{a}"}</Tex>).</>,
      solutionSteps: [
        <>Đạo hàm bậc nhất theo <Tex>{"z_i"}</Tex>: <Tex>{"\\frac{\\partial f}{\\partial z_i} = \\frac{e^{z_i}}{\\sum_{k=1}^C e^{z_k}} = a_i"}</Tex>. Gộp thành vector: <Tex>{"\\nabla_{\\mathbf{z}} f(\\mathbf{z}) = \\operatorname{softmax}(\\mathbf{z}) = \\mathbf{a}"}</Tex>!</>,
        <>Đạo hàm bậc hai: nếu <Tex>{"j = i"}</Tex>, <Tex>{"\\frac{\\partial a_i}{\\partial z_i} = \\frac{e^{z_i} S - e^{z_i} e^{z_i}}{S^2} = a_i - a_i^2"}</Tex>; nếu <Tex>{"j \\neq i"}</Tex>, <Tex>{"\\frac{\\partial a_i}{\\partial z_j} = -\\frac{e^{z_i} e^{z_j}}{S^2} = -a_i a_j"}</Tex>.</>,
        <>Viết gọn dưới dạng ma trận: <Tex>{"\\nabla^2_{\\mathbf{z}} f(\\mathbf{z}) = \\operatorname{diag}(\\mathbf{a}) - \\mathbf{a}\\mathbf{a}^T"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          Gradient của Log-Sum-Exp chính là hàm <strong>Softmax</strong> <Tex>{"\\mathbf{a}"}</Tex>, còn Hessian là <Tex>{"\\operatorname{diag}(\\mathbf{a}) - \\mathbf{a}\\mathbf{a}^T \\succeq 0"}</Tex> (chứng tỏ Log-Sum-Exp luôn là hàm lồi!).
        </>
      ),
    },
    {
      title: "Chứng minh công thức đạo hàm log-determinant: ∇_X log det(X) = X⁻ᵀ",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\nabla_{\\mathbf{X}} \\log\\det(\\mathbf{X}) = (\\mathbf{X}^{-1})^T",
      sourceNote: "Công thức cốt lõi trong Gaussian MLE & Graphical Lasso",
      problem: (
        <>
          Cho ma trận vuông khả nghịch <Tex>{"\\mathbf{X} \\in \\mathbb{R}^{n\\times n}"}</Tex> có{" "}
          <Tex>{"\\det(\\mathbf{X}) > 0"}</Tex>. Dùng khai triển phần phụ đại số Laplace{" "}
          <Tex>{"\\det(\\mathbf{X}) = \\sum_{j=1}^n x_{ij} C_{ij}"}</Tex> và công thức ma trận nghịch đảo{" "}
          <Tex>{"(\\mathbf{X}^{-1})_{ji} = C_{ij} / \\det(\\mathbf{X})"}</Tex>, hãy chứng minh{" "}
          <Tex>{"\\nabla_{\\mathbf{X}} \\log\\det(\\mathbf{X}) = \\mathbf{X}^{-T}"}</Tex>.
        </>
      ),
      hint: <>Lưu ý phần phụ đại số <Tex>{"C_{ij}"}</Tex> được tính sau khi xóa hàng <Tex>{"i"}</Tex> cột <Tex>{"j"}</Tex> nên hoàn toàn không phụ thuộc vào <Tex>{"x_{ij}"}</Tex>!</>,
      solutionSteps: [
        <>Vì trong tổng <Tex>{"\\det(\\mathbf{X}) = \\sum_{k=1}^n x_{ik} C_{ik}"}</Tex>, các phần phụ <Tex>{"C_{ik}"}</Tex> không chứa bất kỳ phần tử nào của hàng <Tex>{"i"}</Tex>, nên lấy đạo hàm riêng theo <Tex>{"x_{ij}"}</Tex> cho ngay <Tex>{"\\frac{\\partial \\det(\\mathbf{X})}{\\partial x_{ij}} = C_{ij}"}</Tex>.</>,
        <>Áp dụng quy tắc đạo hàm hàm hợp cho <Tex>{"\\log\\det(\\mathbf{X})"}</Tex>: <Tex>{"\\frac{\\partial \\log\\det(\\mathbf{X})}{\\partial x_{ij}} = \\frac{1}{\\det(\\mathbf{X})} C_{ij}"}</Tex>.</>,
        <>Mặt khác, theo công thức ma trận phụ hợp: <Tex>{"\\mathbf{X}^{-1} = \\frac{1}{\\det(\\mathbf{X})}\\mathbf{C}^T \\implies (\\mathbf{X}^{-1})_{ji} = \\frac{C_{ij}}{\\det(\\mathbf{X})}"}</Tex>, hay <Tex>{"(\\mathbf{X}^{-T})_{ij} = \\frac{C_{ij}}{\\det(\\mathbf{X})}"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\nabla_{\\mathbf{X}} \\log\\det(\\mathbf{X}) = \\mathbf{X}^{-T}"}</Tex> (và khi <Tex>{"\\mathbf{X}"}</Tex> đối xứng xác định dương thì rút gọn thành <Tex>{"\\mathbf{X}^{-1}"}</Tex>).
        </>
      ),
    },
    {
      title: "Bẫy kinh điển khi Gradient Checking: Quên float64, Dropout và điểm gãy ReLU",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\operatorname{ReLU}(z) = \\max(0, z)",
      sourceNote: "Kinh nghiệm thực chiến debug mạng nơ-ron",
      problem: (
        <>
          Một bạn sinh viên kiểm tra đạo hàm mạng nơ-ron có tầng Dropout và hàm kích hoạt ReLU ở kiểu dữ liệu mặc định{" "}
          <code>float32</code>, thấy sai số tương đối vọt lên <Tex>{"0.25"}</Tex> dù công thức đạo hàm viết hoàn toàn
          đúng! Hãy chỉ ra <strong>3 nguyên nhân thực tế</strong> gây ra báo động giả này và cách khắc phục.
        </>
      ),
      hint: <>Xét tính ngẫu nhiên giữa hai lần gọi <Tex>{"f(x+\\epsilon)"}</Tex> và <Tex>{"f(x-\\epsilon)"}</Tex>, điểm không khả vi <Tex>{"z = 0"}</Tex> của ReLU, và độ chính xác 7 chữ số của <code>float32</code>.</>,
      solutionSteps: [
        <><strong>Bẫy 1 (Dropout / BatchNorm ngẫu nhiên):</strong> Nếu để Dropout bật, <Tex>{"f(x+\\epsilon)"}</Tex> và <Tex>{"f(x-\\epsilon)"}</Tex> rơi vào hai mặt nạ ngẫu nhiên khác nhau, làm hiệu số hoàn toàn vô nghĩa → Phải tắt Dropout (<code>eval</code> mode) hoặc cố định cùng một seed!</>,
        <><strong>Bẫy 2 (Điểm gãy kink của ReLU / L₁):</strong> Nếu trong khoảng <Tex>{"[x-\\epsilon, x+\\epsilon]"}</Tex> có nơ-ron đổi dấu qua <Tex>{"0"}</Tex>, ReLU gãy khúc nên khai triển Taylor không còn đúng → Khởi tạo điểm kiểm tra tránh xa <Tex>{"z = 0"}</Tex>.</>,
        <><strong>Bẫy 3 (Kiểu <code>float32</code>):</strong> Số thực 32-bit chỉ có ~7 chữ số thập phân (<Tex>{"u \\approx 1.2\\times 10^{-7}"}</Tex>), dùng <Tex>{"\\epsilon = 10^{-5}"}</Tex> mất gần hết độ chính xác → Luôn ép kiểu sang <code>float64</code> (double precision) khi chạy Gradient Check!</>,
      ],
      finalAnswer: (
        <>
          Khi chạy Gradient Checking: (1) Chuyển sang <code>float64</code>; (2) Tắt mọi thành phần ngẫu nhiên như Dropout; (3) Tránh các điểm không khả vi của ReLU / MaxPool / chuẩn <Tex>{"L_1"}</Tex>.
        </>
      ),
    },
  ],
  takeaways: [
    <>Luôn giữ quy ước chiều: đạo hàm hàm vô hướng theo vector/ma trận nào thì có cùng kích thước với vector/ma trận đó.</>,
    <>Ghi nhớ hai công thức nền tảng: <Tex>{"\\nabla_{\\mathbf{x}}(\\mathbf{b}^T\\mathbf{x}) = \\mathbf{b}"}</Tex> và <Tex>{"\\nabla_{\\mathbf{x}}(\\mathbf{x}^T\\mathbf{A}\\mathbf{x}) = (\\mathbf{A}+\\mathbf{A}^T)\\mathbf{x}"}</Tex>.</>,
    <>Vết ma trận cho phép hoán vị vòng quanh <Tex>{"\\operatorname{tr}(\\mathbf{A}\\mathbf{B}\\mathbf{C}) = \\operatorname{tr}(\\mathbf{C}\\mathbf{A}\\mathbf{B})"}</Tex> và gom biểu thức vô hướng bậc hai cực gọn.</>,
    <>Kiểm chứng đạo hàm mới viết bằng sai phân trung tâm <Tex>{"\\frac{f(x+\\epsilon)-f(x-\\epsilon)}{2\\epsilon}"}</Tex> với <Tex>{"\\epsilon \\approx 10^{-5}"}</Tex> ở <code>float64</code> trước khi huấn luyện.</>,
  ],
};

export default function MatrixCalculusLesson() {
  return <CompleteLesson data={data} />;
}
