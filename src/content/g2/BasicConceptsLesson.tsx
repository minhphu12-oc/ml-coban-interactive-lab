"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider } from "@/components/lab/LabShell";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  assignClusters,
  fitPolynomialRidge,
  kmeansObjective,
  polynomialMse,
  predictPolynomial,
  updateCentroids,
  type Point2D,
} from "@/lib/ml/g2";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const CLUSTER_COLORS = ["var(--accent)", "var(--coral)", "var(--green)"];

/* ---------------- Interactive Lab ---------------- */

type SamplePt = {
  id: number;
  x: number;
  y: number;
  cls: 0 | 1;
};

function createInitialSamples(rand: () => number): SamplePt[] {
  const centers = [
    { cx: 2.3, cy: 2.6, cls: 0 as const },
    { cx: 4.8, cy: 6.4, cls: 1 as const },
    { cx: 7.7, cy: 7.2, cls: 1 as const },
  ];
  const pts: SamplePt[] = [];
  let id = 1;
  centers.forEach((c) => {
    for (let i = 0; i < 8; i++) {
      const x = clamp(c.cx + (rand() - 0.5) * 2.3, 0.6, 9.4);
      const y = clamp(c.cy + (rand() - 0.5) * 2.3, 0.6, 9.4);
      const cls: 0 | 1 = y > 0.72 * x + 1.1 ? 1 : c.cls;
      pts.push({ id: id++, x, y, cls });
    }
  });
  return pts;
}

function runKMeansFixed(points: Point2D[], k = 3): { assignments: number[]; centroids: Point2D[]; loss: number } {
  if (points.length === 0) return { assignments: [], centroids: [], loss: 0 };
  let centroids: Point2D[] = Array.from({ length: k }, (_, idx) => {
    const pick = points[Math.floor((idx * points.length) / k)] ?? points[0];
    return { x: pick.x, y: pick.y };
  });
  let assignments = assignClusters(points, centroids);
  for (let it = 0; it < 12; it++) {
    centroids = updateCentroids(points, assignments, centroids);
    assignments = assignClusters(points, centroids);
  }
  return { assignments, centroids, loss: kmeansObjective(points, assignments, centroids) };
}

function BasicConceptsLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [tab, setTab] = useState<"paradigms" | "bv">("paradigms");
  const [taskType, setTaskType] = useState<"regression" | "classification" | "clustering">("regression");
  const [samples, setSamples] = useState<SamplePt[]>(() => createInitialSamples(mulberry32(42)));
  const nextId = useRef(200);
  const svgRef = useRef<SVGSVGElement>(null);

  // Bias-Variance controls
  const [complexity, setComplexity] = useState(4.2);
  const [sigma2, setSigma2] = useState(0.28);

  // Paradigm computations
  const regWeights = useMemo(() => fitPolynomialRidge(samples, 1, 0) ?? [2, 0.6], [samples]);
  const regMse = useMemo(() => polynomialMse(samples, regWeights), [samples, regWeights]);

  // Simple linear discriminant boundary between class 0 and class 1 centroids
  const clfBoundary = useMemo(() => {
    const c0 = samples.filter((s) => s.cls === 0);
    const c1 = samples.filter((s) => s.cls === 1);
    if (c0.length === 0 || c1.length === 0) {
      return { mx: 5, my: 5, nx: -0.6, ny: 0.8, errRate: 0 };
    }
    const m0x = c0.reduce((a, p) => a + p.x, 0) / c0.length;
    const m0y = c0.reduce((a, p) => a + p.y, 0) / c0.length;
    const m1x = c1.reduce((a, p) => a + p.x, 0) / c1.length;
    const m1y = c1.reduce((a, p) => a + p.y, 0) / c1.length;
    const mx = (m0x + m1x) / 2;
    const my = (m0y + m1y) / 2;
    const dx = m1x - m0x;
    const dy = m1y - m0y;
    const len = Math.hypot(dx, dy) || 1;
    const nx = dx / len;
    const ny = dy / len;
    let wrong = 0;
    for (const s of samples) {
      const pred = (s.x - mx) * nx + (s.y - my) * ny >= 0 ? 1 : 0;
      if (pred !== s.cls) wrong++;
    }
    return { mx, my, nx, ny, errRate: wrong / samples.length };
  }, [samples]);

  const clusterFit = useMemo(() => runKMeansFixed(samples, 3), [samples]);

  // Bias-Variance decomposition functions over complexity c in [1, 10]
  const calcBV = (c: number, noise: number) => {
    const bias2 = 2.15 * Math.exp(-0.52 * (c - 1)) + 0.04;
    const variance = 0.045 * Math.exp(0.41 * (c - 1));
    const testErr = bias2 + variance + noise;
    const trainErr = Math.max(0.02, bias2 * 0.82 + noise * Math.exp(-0.28 * (c - 1)));
    return { bias2, variance, testErr, trainErr };
  };

  const curBV = calcBV(complexity, sigma2);

  // Analytical optimum complexity where d/dc (bias2 + variance) = 0
  const optComplexity = useMemo(() => {
    // 2.15 * 0.52 * e^{-0.52(c-1)} = 0.045 * 0.41 * e^{0.41(c-1)}
    const ratio = (2.15 * 0.52) / (0.045 * 0.41);
    return 1 + Math.log(ratio) / (0.52 + 0.41);
  }, []);

  const empRiskDisplay =
    taskType === "regression"
      ? regMse
      : taskType === "classification"
        ? clfBoundary.errRate
        : clusterFit.loss / Math.max(1, samples.length);

  useEffect(() => {
    store.setValues({
      N: String(samples.length),
      empRisk: fmt(empRiskDisplay, 3),
      bias2: fmt(curBV.bias2, 3),
      variance: fmt(curBV.variance, 3),
      sigma2: fmt(sigma2, 3),
      testErr: fmt(curBV.testErr, 3),
    });
  }, [store, samples.length, empRiskDisplay, curBV.bias2, curBV.variance, sigma2, curBV.testErr]);

  const VB = 420;
  const PAD = 38;
  const S = (VB - 2 * PAD) / 10;
  const sx = (x: number) => PAD + x * S;
  const sy = (y: number) => VB - PAD - y * S;

  const onCanvasClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (tab !== "paradigms" || !svgRef.current) return;
    const r = svgRef.current.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * VB;
    const py = ((e.clientY - r.top) / r.height) * VB;
    if (px < PAD || px > VB - PAD || py < PAD || py > VB - PAD) return;
    const x = clamp((px - PAD) / S, 0.3, 9.7);
    const y = clamp((VB - PAD - py) / S, 0.3, 9.7);
    const cls: 0 | 1 = (x - clfBoundary.mx) * clfBoundary.nx + (y - clfBoundary.my) * clfBoundary.ny >= 0 ? 1 : 0;
    setSamples((prev) => [...prev, { id: nextId.current++, x, y, cls }]);
  };

  const regenerateData = () => {
    const fresh = createInitialSamples(Math.random).map((p) => ({
      ...p,
      id: nextId.current++,
    }));
    setSamples(fresh);
  };

  // Line endpoints for linear classifier (x - mx)*nx + (y - my)*ny = 0
  const clfLinePts = useMemo(() => {
    const { mx, my, nx, ny } = clfBoundary;
    if (Math.abs(ny) > 1e-4) {
      const y0 = my - (nx * (0 - mx)) / ny;
      const y10 = my - (nx * (10 - mx)) / ny;
      return { x1: 0, y1: y0, x2: 10, y2: y10 };
    }
    return { x1: mx, y1: 0, x2: mx, y2: 10 };
  }, [clfBoundary]);

  // Bias-Variance chart coordinates
  const bvX = (c: number) => PAD + ((c - 1) / 9) * (VB - 2 * PAD);
  const bvY = (v: number) => VB - PAD - (clamp(v, 0, 3.2) / 3.2) * (VB - 2 * PAD);

  const bvGrid = useMemo(() => {
    const cs = Array.from({ length: 91 }, (_, i) => 1 + i * 0.1);
    const toPath = (fn: (c: number) => number) =>
      cs.map((c, idx) => `${idx === 0 ? "M" : "L"}${bvX(c).toFixed(1)},${bvY(fn(c)).toFixed(1)}`).join(" ");
    return {
      biasPath: toPath((c) => calcBV(c, sigma2).bias2),
      varPath: toPath((c) => calcBV(c, sigma2).variance),
      testPath: toPath((c) => calcBV(c, sigma2).testErr),
      trainPath: toPath((c) => calcBV(c, sigma2).trainErr),
    };
  }, [sigma2]);

  const regime =
    complexity < optComplexity - 0.85
      ? { text: "Underfitting (High Bias)", color: ACCENT }
      : complexity > optComplexity + 0.85
        ? { text: "Overfitting (High Variance)", color: CORAL }
        : { text: "Điểm ngọt tối ưu (Sweet Spot)", color: GREEN };

  return (
    <LabShell
      title="Bản đồ các bài toán ML & Đánh đổi Bias–Variance"
      hint={
        tab === "paradigms"
          ? "Click lên mặt phẳng để thêm mẫu dữ liệu · Đổi bài toán ở cột phải để thấy cùng 1 tập điểm được nhìn theo 3 cách"
          : "Kéo thanh Độ phức tạp mô hình để quan sát tổng lỗi kiểm tra hình chữ U"
      }
      toolbar={
        tab === "paradigms" ? (
          <>
            <LabButton onClick={regenerateData}>↻ Dữ liệu mới</LabButton>
            <LabButton onClick={() => setSamples(createInitialSamples(mulberry32(42)))}>↺ Mặc định</LabButton>
          </>
        ) : (
          <LabButton onClick={() => setComplexity(Number(optComplexity.toFixed(2)))} variant="primary">
            ✦ Nhảy tới điểm ngọt tối ưu
          </LabButton>
        )
      }
      controls={
        <>
          <Segmented
            value={tab}
            onChange={setTab}
            options={[
              { value: "paradigms", label: "3 Bài toán ML" },
              { value: "bv", label: "Bias–Variance" },
            ]}
          />

          {tab === "paradigms" ? (
            <div className="fade-in flex flex-col gap-2.5 pt-1">
              <Segmented
                value={taskType}
                onChange={setTaskType}
                options={[
                  { value: "regression", label: "Hồi quy" },
                  { value: "classification", label: "Phân loại" },
                  { value: "clustering", label: "Phân cụm" },
                ]}
              />
              <div className="rounded-xl border border-line bg-paper/70 px-3 py-2.5 text-[12.5px] leading-relaxed text-ink-2">
                {taskType === "regression" && (
                  <>
                    <strong className="text-ink">Học có giám sát — Hồi quy:</strong> Trục ngang là đặc trưng{" "}
                    <Tex>{"x"}</Tex>, trục tung là nhãn số thực <Tex>{"y \\in \\mathbb{R}"}</Tex>. Mô hình học đường dự
                    báo liên tục <Tex>{"\\hat{y} = f(x)"}</Tex>.
                  </>
                )}
                {taskType === "classification" && (
                  <>
                    <strong className="text-ink">Học có giám sát — Phân loại:</strong> Cả hai trục là đặc trưng{" "}
                    <Tex>{"(x_1, x_2)"}</Tex>, màu sắc là nhãn rời rạc <Tex>{"y \\in \\{0, 1\\}"}</Tex>. Mô hình học
                    đường biên quyết định chia không gian.
                  </>
                )}
                {taskType === "clustering" && (
                  <>
                    <strong className="text-ink">Học không giám sát — Phân cụm:</strong> Hoàn toàn <em>không có nhãn</em>{" "}
                    từ con người! Thuật toán tự gom các điểm gần nhau thành 3 cụm với tâm chữ thập.
                  </>
                )}
              </div>
            </div>
          ) : (
            <div className="fade-in flex flex-col gap-2 pt-1">
              <Slider
                label="Độ phức tạp mô hình"
                tex="d"
                value={complexity}
                min={1}
                max={10}
                step={0.05}
                format={(v) => v.toFixed(2)}
                onChange={setComplexity}
              />
              <Slider
                label="Nhiễu tối thiểu"
                tex="\sigma^2"
                tok="sigma2"
                value={sigma2}
                min={0.08}
                max={0.75}
                step={0.02}
                format={(v) => v.toFixed(2)}
                onChange={setSigma2}
              />
              <div className="rounded-xl border border-line bg-paper/70 px-3 py-2 text-[12px]">
                <span className="text-muted">Trạng thái hiện tại: </span>
                <strong style={{ color: regime.color }}>{regime.text}</strong>
              </div>
            </div>
          )}
        </>
      }
      stats={
        tab === "paradigms"
          ? [
              { label: "Số điểm mẫu N", value: String(samples.length), tok: "N" },
              {
                label: "Nhóm học máy",
                value: taskType === "clustering" ? "Unsupervised" : "Supervised",
                color: taskType === "clustering" ? PURPLE : ACCENT,
              },
              {
                label:
                  taskType === "regression"
                    ? "MSE thực nghiệm"
                    : taskType === "classification"
                      ? "Tỉ lệ phân loại sai"
                      : "Trung bình biến dạng cụm",
                value: fmt(empRiskDisplay, 3),
                tok: "empRisk",
                color: CORAL,
              },
            ]
          : [
              { label: "Độ chệch bình phương Bias²", value: fmt(curBV.bias2, 3), tok: "bias2", color: ACCENT },
              { label: "Phương sai Variance", value: fmt(curBV.variance, 3), tok: "variance", color: PURPLE },
              { label: "Nhiễu bất khả quy σ²", value: fmt(sigma2, 3), tok: "sigma2", color: AMBER },
              { label: "Tổng lỗi Test E[(y − f̂)²]", value: fmt(curBV.testErr, 3), tok: "testErr", color: CORAL },
              { label: "Lỗi Train thực nghiệm", value: fmt(curBV.trainErr, 3), color: GREEN },
            ]
      }
    >
      {tab === "paradigms" ? (
        <svg
          ref={svgRef}
          viewBox={`0 0 ${VB} ${VB}`}
          onClick={onCanvasClick}
          className="block aspect-square w-full cursor-crosshair select-none"
        >
          <defs>
            <clipPath id="g2-basic-clip">
              <rect x={PAD} y={PAD} width={VB - 2 * PAD} height={VB - 2 * PAD} />
            </clipPath>
          </defs>

          {/* Grid */}
          {Array.from({ length: 11 }, (_, i) => (
            <g key={i}>
              <line x1={sx(i)} y1={sy(0)} x2={sx(i)} y2={sy(10)} stroke="var(--line)" strokeWidth={i === 0 ? 1.3 : 0.7} />
              <line x1={sx(0)} y1={sy(i)} x2={sx(10)} y2={sy(i)} stroke="var(--line)" strokeWidth={i === 0 ? 1.3 : 0.7} />
              {i % 2 === 0 && (
                <>
                  <text x={sx(i)} y={sy(0) + 15} textAnchor="middle" className="fill-muted font-mono text-[10px]">
                    {i}
                  </text>
                  <text x={sx(0) - 9} y={sy(i) + 3} textAnchor="end" className="fill-muted font-mono text-[10px]">
                    {i}
                  </text>
                </>
              )}
            </g>
          ))}

          <text x={sx(10)} y={sy(0) - 6} textAnchor="end" className="fill-muted font-mono text-[11px] italic">
            {taskType === "regression" ? "x (đặc trưng)" : "x₁"}
          </text>
          <text x={sx(0) + 6} y={sy(10) + 12} className="fill-muted font-mono text-[11px] italic">
            {taskType === "regression" ? "y (nhãn liên tục)" : "x₂"}
          </text>

          <g clipPath="url(#g2-basic-clip)">
            {/* Classification coarse region tint */}
            {taskType === "classification" &&
              Array.from({ length: 20 }, (_, gx) =>
                Array.from({ length: 20 }, (__, gy) => {
                  const cx = (gx + 0.5) * 0.5;
                  const cy = (gy + 0.5) * 0.5;
                  const side = (cx - clfBoundary.mx) * clfBoundary.nx + (cy - clfBoundary.my) * clfBoundary.ny >= 0;
                  return (
                    <rect
                      key={`${gx}-${gy}`}
                      x={sx(gx * 0.5)}
                      y={sy((gy + 1) * 0.5)}
                      width={0.5 * S + 0.5}
                      height={0.5 * S + 0.5}
                      fill={side ? CORAL : ACCENT}
                      fillOpacity={0.08}
                    />
                  );
                }),
              )}

            {/* Clustering coarse Voronoi tint */}
            {taskType === "clustering" &&
              clusterFit.centroids.length > 0 &&
              Array.from({ length: 20 }, (_, gx) =>
                Array.from({ length: 20 }, (__, gy) => {
                  const cx = (gx + 0.5) * 0.5;
                  const cy = (gy + 0.5) * 0.5;
                  const cIdx = assignClusters([{ x: cx, y: cy }], clusterFit.centroids)[0] ?? 0;
                  return (
                    <rect
                      key={`cl-${gx}-${gy}`}
                      x={sx(gx * 0.5)}
                      y={sy((gy + 1) * 0.5)}
                      width={0.5 * S + 0.5}
                      height={0.5 * S + 0.5}
                      fill={CLUSTER_COLORS[cIdx % CLUSTER_COLORS.length]}
                      fillOpacity={0.09}
                    />
                  );
                }),
              )}

            {/* Regression residuals + line */}
            {taskType === "regression" && (
              <>
                {samples.map((s) => (
                  <line
                    key={`res-${s.id}`}
                    x1={sx(s.x)}
                    y1={sy(s.y)}
                    x2={sx(s.x)}
                    y2={sy(predictPolynomial(regWeights, s.x))}
                    stroke={CORAL}
                    strokeWidth={active === "lossFn" || active === "empRisk" ? 2.3 : 1.2}
                    strokeDasharray="3 3"
                  />
                ))}
                <line
                  x1={sx(0)}
                  y1={sy(predictPolynomial(regWeights, 0))}
                  x2={sx(10)}
                  y2={sy(predictPolynomial(regWeights, 10))}
                  stroke={ACCENT}
                  strokeWidth={active === "fhat" || active === "wStar" ? 3.8 : 2.6}
                />
              </>
            )}

            {/* Classification separating line */}
            {taskType === "classification" && (
              <line
                x1={sx(clfLinePts.x1)}
                y1={sy(clfLinePts.y1)}
                x2={sx(clfLinePts.x2)}
                y2={sy(clfLinePts.y2)}
                stroke={INK}
                strokeWidth={2.2}
                strokeDasharray="6 4"
              />
            )}

            {/* Clustering spokes + centroids */}
            {taskType === "clustering" && (
              <>
                {samples.map((s, idx) => {
                  const cIdx = clusterFit.assignments[idx] ?? 0;
                  const m = clusterFit.centroids[cIdx];
                  if (!m) return null;
                  return (
                    <line
                      key={`sp-${s.id}`}
                      x1={sx(s.x)}
                      y1={sy(s.y)}
                      x2={sx(m.x)}
                      y2={sy(m.y)}
                      stroke={CLUSTER_COLORS[cIdx % CLUSTER_COLORS.length]}
                      strokeOpacity={0.35}
                      strokeWidth={1.1}
                    />
                  );
                })}
                {clusterFit.centroids.map((m, k) => (
                  <g key={`cent-${k}`}>
                    <circle
                      cx={sx(m.x)}
                      cy={sy(m.y)}
                      r={10}
                      fill="var(--surface)"
                      stroke={CLUSTER_COLORS[k % CLUSTER_COLORS.length]}
                      strokeWidth={2.5}
                    />
                    <line
                      x1={sx(m.x) - 5}
                      y1={sy(m.y)}
                      x2={sx(m.x) + 5}
                      y2={sy(m.y)}
                      stroke={CLUSTER_COLORS[k % CLUSTER_COLORS.length]}
                      strokeWidth={2}
                    />
                    <line
                      x1={sx(m.x)}
                      y1={sy(m.y) - 5}
                      x2={sx(m.x)}
                      y2={sy(m.y) + 5}
                      stroke={CLUSTER_COLORS[k % CLUSTER_COLORS.length]}
                      strokeWidth={2}
                    />
                  </g>
                ))}
              </>
            )}

            {/* Points */}
            {samples.map((s, idx) => {
              const fill =
                taskType === "regression"
                  ? INK
                  : taskType === "classification"
                    ? s.cls === 1
                      ? CORAL
                      : ACCENT
                    : CLUSTER_COLORS[(clusterFit.assignments[idx] ?? 0) % CLUSTER_COLORS.length];

              return (
                <circle
                  key={s.id}
                  cx={sx(s.x)}
                  cy={sy(s.y)}
                  r={active === "N" ? 7 : 5.5}
                  fill={fill}
                  stroke="var(--surface)"
                  strokeWidth={1.8}
                  className="transition-all duration-200"
                />
              );
            })}
          </g>
        </svg>
      ) : (
        <svg viewBox={`0 0 ${VB} ${VB}`} className="block aspect-square w-full select-none">
          {/* Grid */}
          {[0, 0.8, 1.6, 2.4, 3.2].map((val, idx) => (
            <g key={idx}>
              <line x1={PAD} y1={bvY(val)} x2={VB - PAD} y2={bvY(val)} stroke="var(--line)" strokeWidth={idx === 0 ? 1.4 : 0.7} />
              <text x={PAD - 8} y={bvY(val) + 3} textAnchor="end" className="fill-muted font-mono text-[10px]">
                {val.toFixed(1)}
              </text>
            </g>
          ))}
          {[1, 3, 5, 7, 9].map((c) => (
            <g key={c}>
              <line x1={bvX(c)} y1={PAD} x2={bvX(c)} y2={VB - PAD} stroke="var(--line)" strokeWidth={c === 1 ? 1.4 : 0.7} />
              <text x={bvX(c)} y={VB - PAD + 16} textAnchor="middle" className="fill-muted font-mono text-[10px]">
                {c}
              </text>
            </g>
          ))}

          <text x={VB / 2} y={VB - 6} textAnchor="middle" className="fill-muted font-mono text-[10.5px]">
            Độ phức tạp mô hình →
          </text>
          <text x={PAD + 6} y={PAD + 12} className="fill-muted font-mono text-[10.5px]">
            Kỳ vọng sai số bình phương
          </text>

          {/* Irreducible noise sigma^2 horizontal line */}
          <line
            x1={PAD}
            y1={bvY(sigma2)}
            x2={VB - PAD}
            y2={bvY(sigma2)}
            stroke={AMBER}
            strokeWidth={active === "sigma2" ? 3.2 : 1.8}
            strokeDasharray="5 4"
          />

          {/* Train Error dashed curve */}
          <path d={bvGrid.trainPath} fill="none" stroke={GREEN} strokeWidth={1.6} strokeDasharray="4 4" opacity={0.8} />

          {/* Bias^2 curve */}
          <path
            d={bvGrid.biasPath}
            fill="none"
            stroke={ACCENT}
            strokeWidth={active === "bias2" ? 3.6 : 2.3}
          />

          {/* Variance curve */}
          <path
            d={bvGrid.varPath}
            fill="none"
            stroke={PURPLE}
            strokeWidth={active === "variance" ? 3.6 : 2.3}
          />

          {/* Total Test Error curve */}
          <path
            d={bvGrid.testPath}
            fill="none"
            stroke={CORAL}
            strokeWidth={active === "testErr" ? 4 : 2.8}
          />

          {/* Sweet spot optimum marker */}
          <circle
            cx={bvX(optComplexity)}
            cy={bvY(calcBV(optComplexity, sigma2).testErr)}
            r={5.5}
            fill={GREEN}
            stroke="var(--surface)"
            strokeWidth={2}
          />
          <text
            x={bvX(optComplexity)}
            y={bvY(calcBV(optComplexity, sigma2).testErr) - 10}
            textAnchor="middle"
            className="fill-ink font-mono text-[10px] font-semibold"
          >
            Tối ưu
          </text>

          {/* Interactive vertical Complexity cursor */}
          <line
            x1={bvX(complexity)}
            y1={PAD}
            x2={bvX(complexity)}
            y2={VB - PAD}
            stroke={INK}
            strokeWidth={1.4}
            strokeDasharray="3 3"
          />
          <circle cx={bvX(complexity)} cy={bvY(curBV.bias2)} r={5} fill={ACCENT} stroke="var(--surface)" strokeWidth={1.8} />
          <circle cx={bvX(complexity)} cy={bvY(curBV.variance)} r={5} fill={PURPLE} stroke="var(--surface)" strokeWidth={1.8} />
          <circle cx={bvX(complexity)} cy={bvY(sigma2)} r={4.5} fill={AMBER} stroke="var(--surface)" strokeWidth={1.8} />
          <circle cx={bvX(complexity)} cy={bvY(curBV.testErr)} r={6.5} fill={CORAL} stroke="var(--surface)" strokeWidth={2} />

          {/* Legend */}
          <g transform={`translate(${VB - PAD - 128}, ${PAD + 8})`}>
            <rect x={0} y={0} width={124} height={84} rx={10} fill="var(--surface)" stroke="var(--line)" opacity={0.94} />
            {[
              { label: "Tổng lỗi Test", color: CORAL },
              { label: "Bias² (Độ chệch)", color: ACCENT },
              { label: "Variance (Phương sai)", color: PURPLE },
              { label: "Nhiễu nền σ²", color: AMBER },
              { label: "Lỗi Train", color: GREEN },
            ].map((item, idx) => (
              <g key={item.label} transform={`translate(10, ${14 + idx * 15})`}>
                <line x1={0} y1={0} x2={14} y2={0} stroke={item.color} strokeWidth={2.4} />
                <text x={20} y={3.5} className="fill-ink-2 font-mono text-[9.5px]">
                  {item.label}
                </text>
              </g>
            ))}
          </g>
        </svg>
      )}
    </LabShell>
  );
}

/* ---------------- Tokens & Complete Lesson Data ---------------- */

const tokens: Record<string, TokenInfo> = {
  wStar: {
    label: "Tham số tối ưu thực nghiệm w*",
    desc: "Bộ tham số làm nhỏ nhất trung bình hàm mất mát trên tập huấn luyện.",
    color: ACCENT,
  },
  empRisk: {
    label: "Rủi ro thực nghiệm R̂_N(w)",
    desc: "Trung bình hàm mất mát tính trên N mẫu quan sát được trong tập Train.",
    live: "empRisk",
    color: CORAL,
  },
  N: {
    label: "Kích thước tập huấn luyện N",
    desc: "Số lượng mẫu dữ liệu dùng để ước lượng tham số mô hình.",
    live: "N",
    color: INK,
  },
  lossFn: {
    label: "Hàm mất mát ℓ(y, ŷ)",
    desc: "Đo mức phạt khi mô hình dự đoán f(x_i; w) lệch khỏi nhãn thực tế y_i.",
    color: CORAL,
  },
  fhat: {
    label: "Hàm dự đoán f(x; w)",
    desc: "Ánh xạ từ không gian đặc trưng đầu vào sang không gian nhãn đầu ra.",
    color: ACCENT,
  },
  testErr: {
    label: "Kỳ vọng lỗi tổng quát E[(y − f̂)²]",
    desc: "Sai số bình phương trung bình trên dữ liệu mới — thước đo năng lực tổng quát hóa thật sự.",
    live: "testErr",
    color: CORAL,
  },
  bias2: {
    label: "Bình phương độ chệch Bias²",
    desc: "Sai lệch có hệ thống giữa dự đoán trung bình của mô hình và hàm chân lý f(x); cao khi mô hình quá đơn giản.",
    live: "bias2",
    color: ACCENT,
  },
  variance: {
    label: "Phương sai mô hình Var(f̂)",
    desc: "Độ nhạy của mô hình khi tập dữ liệu huấn luyện thay đổi; cao khi mô hình quá phức tạp.",
    live: "variance",
    color: PURPLE,
  },
  sigma2: {
    label: "Nhiễu bất khả quy σ²",
    desc: "Phương sai nhiễu nội tại trong dữ liệu đo đạc; không thuật toán nào giảm lỗi Test xuống thấp hơn ngưỡng này.",
    live: "sigma2",
    color: AMBER,
  },
  cvScore: {
    label: "Sai số Kiểm định chéo K-Fold",
    desc: "Trung bình lỗi kiểm định qua K lần luân phiên chia tập dữ liệu.",
    color: GREEN,
  },
  Kfold: {
    label: "Số phần chia K",
    desc: "Số tập con bằng nhau trong K-Fold Cross-Validation (thường chọn K = 5 hoặc K = 10).",
    color: INK,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Lập trình truyền thống yêu cầu con người tự viết từng luật <code>if–else</code> tường minh. Nhưng làm sao viết{" "}
        <code>if–else</code> để phân biệt ảnh mèo với ảnh chó trên hàng triệu pixel, hay nhận diện một email lừa đảo biến
        tướng mỗi ngày? Trong các chương mở đầu của <em>Machine Learning cơ bản</em>, Vũ Hữu Tiệp định nghĩa ngắn gọn:{" "}
        <strong>Machine Learning là tập hợp các thuật toán giúp máy tính tự học quy luật từ dữ liệu quá khứ</strong> thay
        vì phải lập trình cứng từng quy tắc.
      </P>
      <P>
        Để không bị lạc giữa hàng trăm thuật toán, ta luôn nhìn mọi bài toán ML qua hai trục tọa độ: <strong>(1) Cách
        thức học</strong> (có nhãn giám sát hay không có nhãn?) và <strong>(2) Bản chất đầu ra</strong> (dự báo con số
        liên tục hay gán nhãn rời rạc?). Đồng thời, mục tiêu tối thượng của ML <em>không phải</em> là thuộc lòng tập dữ
        liệu đã biết, mà là <strong>tổng quát hóa (generalization)</strong> chính xác trên dữ liệu tương lai chưa từng
        gặp.
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Phân nhóm theo phương thức học (4 nhánh chính)",
      tex: "\\mathcal{D}_{\\text{sup}} = \\{(\\mathbf{x}_i, y_i)\\}_{i=1}^N \\quad\\text{vs}\\quad \\mathcal{D}_{\\text{unsup}} = \\{\\mathbf{x}_i\\}_{i=1}^N",
      body: "Supervised Learning học ánh xạ từ cặp (đầu vào, nhãn thật); Unsupervised Learning tìm cấu trúc ẩn khi không có nhãn; Semi-supervised tận dụng ít mẫu có nhãn + lượng lớn mẫu không nhãn; Reinforcement Learning học chính sách hành động qua phần thưởng/hình phạt.",
    },
    {
      title: "Phân nhóm theo đầu ra: Regression vs Classification",
      tex: "y \\in \\mathbb{R} \\;(\\text{Hồi quy}) \\quad\\text{vs}\\quad y \\in \\{1, 2, \\dots, C\\} \\;(\\text{Phân loại})",
      body: "Dự đoán giá nhà, nhiệt độ hay doanh thu ngày mai là Hồi quy (đầu ra liên tục). Dự đoán email Spam/Ham hay nhận dạng 10 chữ số viết tay MNIST là Phân loại (đầu ra là các lớp rời rạc).",
    },
    {
      title: "Ba tập dữ liệu bất khả xâm phạm: Train – Validation – Test",
      tex: "\\mathcal{D} = \\mathcal{D}_{\\text{train}} \\,\\cup\\, \\mathcal{D}_{\\text{val}} \\,\\cup\\, \\mathcal{D}_{\\text{test}}",
      body: "Tập Train để tối ưu trọng số w; tập Validation để chọn siêu tham số (như K, λ, bậc đa thức); và tập Test phải được niêm phong tới phút cuối cùng để đo năng lực thực chiến khách quan, tránh rò rỉ dữ liệu (Data Leakage).",
    },
    {
      title: "Định lý “Không có bữa trưa miễn phí” (No Free Lunch)",
      tex: "\\forall f_1, f_2:\\; \\mathbb{E}_{p}[\\mathcal{R}(f_1)] = \\mathbb{E}_{p}[\\mathcal{R}(f_2)]",
      body: "Không tồn tại một siêu thuật toán nào tốt nhất cho mọi bài toán! Mọi mô hình thành công đều dựa vào giả định tiên nghiệm (Inductive Bias) phù hợp với cấu trúc bài toán — ví dụ ảnh có tính bất biến tịnh tiến, dữ liệu bảng nhỏ ưu ái cây quyết định hoặc mô hình tuyến tính.",
    },
  ],
  formulas: [
    {
      title: "Tối thiểu hóa Rủi ro Thực nghiệm (Empirical Risk Minimization — ERM)",
      caption: "Khung tối ưu nền tảng đứng sau hầu hết mọi thuật toán Học có giám sát",
      tex: "\\tok{wStar}{\\mathbf{w}^*} = \\arg\\min_{\\mathbf{w}}\\; \\tok{empRisk}{\\frac{1}{\\tok{N}{N}} \\sum_{i=1}^{\\tok{N}{N}} \\tok{lossFn}{\\ell\\big(y_i,\\, \\tok{fhat}{f(\\mathbf{x}_i; \\mathbf{w})}\\big)}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao ta lại tối thiểu hóa trung bình lỗi trên <Tex>{"N"}</Tex> mẫu (<em>Empirical Risk</em>) thay vì tối
              thiểu hóa kỳ vọng lỗi trên toàn bộ thế giới thực (<em>True Risk</em>{" "}
              <Tex>{"\\mathbb{E}_{(\\mathbf{x},y)\\sim p}[\\ell(y, f(\\mathbf{x}))]"}</Tex>)?
            </>
          ),
          answer: (
            <>
              Vì phân phối xác suất thật của thế giới <Tex>{"p(\\mathbf{x}, y)"}</Tex> là <strong>ẩn số không bao giờ biết
              trước</strong>! Ta chỉ nắm trong tay <Tex>{"N"}</Tex> mẫu lấy độc lập cùng phân phối (i.i.d.). Theo Luật số
              lớn, khi <Tex>{"N"}</Tex> đủ lớn thì trung bình mẫu hội tụ về kỳ vọng thật — nhưng khi <Tex>{"N"}</Tex> nhỏ
              mà không gian hàm <Tex>{"f"}</Tex> quá rộng, ERM thuần túy dễ rơi vào bẫy học vẹt (Overfitting).
            </>
          ),
        },
        {
          question: (
            <>
              Trong bài toán Phân loại, mục tiêu cuối cùng là giảm tỉ lệ đoán sai (0–1 Loss{" "}
              <Tex>{"\\mathbb{I}(\\hat{y} \\neq y)"}</Tex>), vậy tại sao không đưa trực tiếp 0–1 Loss vào ERM để chạy
              Gradient Descent?
            </>
          ),
          answer: (
            <>
              Hàm bậc thang 0–1 có đạo hàm <strong>bằng 0 ở khắp mọi nơi</strong> (trừ điểm nhảy bị gián đoạn) và không
              lồi! Tối ưu trực tiếp 0–1 Loss là bài toán NP-hard. Do đó người ta thay nó bằng các hàm mất mát đại diện
              lồi, trơn (<em>surrogate losses</em>) như Cross-Entropy (Logistic/Softmax) hoặc Hinge Loss (SVM).
            </>
          ),
        },
      ],
      examples: [
        {
          title: "So sánh 0–1 Loss, L1 Loss (MAE) và L2 Loss (MSE) trên 4 mẫu",
          scenario: (
            <>
              Cho 4 mẫu thực tế <Tex>{"y = [2,\\, 4,\\, 5,\\, 9]"}</Tex> và một mô hình dự đoán{" "}
              <Tex>{"\\hat{y} = [2,\\, 3,\\, 5,\\, 6]"}</Tex>. Hãy tính rủi ro thực nghiệm theo MAE{" "}
              <Tex>{"\\ell_1 = |y - \\hat{y}|"}</Tex> và MSE <Tex>{"\\ell_2 = (y - \\hat{y})^2"}</Tex>.
            </>
          ),
          steps: [
            <>Vector độ lệch từng điểm: <Tex>{"y - \\hat{y} = [0,\\, 1,\\, 0,\\, 3]"}</Tex>.</>,
            <>Rủi ro thực nghiệm với MAE: <Tex>{"\\hat{R}_{\\text{MAE}} = \\frac{1}{4}(0 + 1 + 0 + 3) = 1.0"}</Tex>.</>,
            <>Rủi ro thực nghiệm với MSE: <Tex>{"\\hat{R}_{\\text{MSE}} = \\frac{1}{4}(0^2 + 1^2 + 0^2 + 3^2) = \\frac{10}{4} = 2.5"}</Tex>.</>,
          ],
          result: (
            <>
              Điểm thứ 4 lệch 3 đơn vị nhưng chiếm tới <strong>90% tổng lỗi MSE</strong> (<Tex>{"9/10"}</Tex>), minh họa
              rõ việc chọn hàm mất mát <Tex>{"\\ell"}</Tex> quyết định tính chất nghiệm!
            </>
          ),
        },
        {
          title: "Chọn ngưỡng phân loại bất đối xứng chi phí (Cost-sensitive Classification)",
          scenario: (
            <>
              Trong chẩn đoán y khoa: bỏ sót ca bệnh thật (<Tex>{"y=1, \\hat{y}=0"}</Tex>) chịu phạt{" "}
              <Tex>{"\\ell(1,0) = 10"}</Tex>, còn báo động nhầm ca khỏe (<Tex>{"y=0, \\hat{y}=1"}</Tex>) chịu phạt{" "}
              <Tex>{"\\ell(0,1) = 1"}</Tex>. Nếu bệnh nhân có xác suất mắc bệnh <Tex>{"p = P(y=1\\mid\\mathbf{x}) = 0.2"}</Tex>,
              nên kết luận <Tex>{"\\hat{y}=1"}</Tex> hay <Tex>{"\\hat{y}=0"}</Tex>?
            </>
          ),
          steps: [
            <>Kỳ vọng phạt nếu dự đoán âm tính (<Tex>{"\\hat{y}=0"}</Tex>): <Tex>{"0.2 \\times 10 + 0.8 \\times 0 = 2.0"}</Tex>.</>,
            <>Kỳ vọng phạt nếu dự đoán dương tính (<Tex>{"\\hat{y}=1"}</Tex>): <Tex>{"0.2 \\times 0 + 0.8 \\times 1 = 0.8"}</Tex>.</>,
            <>So sánh: <Tex>{"0.8 < 2.0"}</Tex> (ngưỡng quyết định tối ưu dịch từ <Tex>{"0.5"}</Tex> xuống <Tex>{"\\frac{1}{1+10} \\approx 0.091"}</Tex>).</>,
          ],
          result: (
            <>
              Cần dự đoán <strong>dương tính (cần xét nghiệm chuyên sâu)</strong> dù xác suất bệnh mới là 20%, giảm kỳ vọng
              thiệt hại từ 2.0 xuống 0.8.
            </>
          ),
        },
      ],
    },
    {
      title: "Phân rã Độ chệch – Phương sai (Bias–Variance Decomposition)",
      caption: "Rê chuột lên từng thành phần để làm sáng đường cong tương ứng trong Tab 2 của Lab",
      tex: "\\tok{testErr}{\\mathbb{E}_{\\mathcal{D},\\varepsilon}\\!\\big[(y - \\hat{f}(\\mathbf{x}))^2\\big]} = \\tok{bias2}{\\big(\\mathbb{E}_{\\mathcal{D}}[\\hat{f}(\\mathbf{x})] - f(\\mathbf{x})\\big)^2} + \\tok{variance}{\\mathbb{E}_{\\mathcal{D}}\\!\\big[\\big(\\hat{f}(\\mathbf{x}) - \\mathbb{E}_{\\mathcal{D}}[\\hat{f}(\\mathbf{x})]\\big)^2\\big]} + \\tok{sigma2}{\\sigma^2}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao khi khai triển <Tex>{"\\mathbb{E}[(y - \\hat{f})^2]"}</Tex>, các tích chéo lại triệt tiêu hết để chỉ
              còn tổng đẹp đẽ của 3 số hạng dương <Tex>{"\\text{Bias}^2 + \\text{Var} + \\sigma^2"}</Tex>?
            </>
          ),
          answer: (
            <>
              Giả sử dữ liệu sinh từ <Tex>{"y = f(\\mathbf{x}) + \\varepsilon"}</Tex> với nhiễu kiểm tra độc lập có{" "}
              <Tex>{"\\mathbb{E}[\\varepsilon] = 0,\\; \\operatorname{Var}(\\varepsilon) = \\sigma^2"}</Tex>. Khi thêm bớt
              hằng số <Tex>{"f(\\mathbf{x})"}</Tex> và <Tex>{"\\bar{f}(\\mathbf{x}) = \\mathbb{E}_{\\mathcal{D}}[\\hat{f}(\\mathbf{x})]"}</Tex>,
              hai tích chéo đều có thừa số <Tex>{"\\mathbb{E}[\\varepsilon] = 0"}</Tex> hoặc{" "}
              <Tex>{"\\mathbb{E}_{\\mathcal{D}}[\\hat{f} - \\bar{f}] = \\bar{f} - \\bar{f} = 0"}</Tex>, nên triệt tiêu
              hoàn toàn!
            </>
          ),
        },
        {
          question: <>Tại sao không thể đồng thời ép cả Bias lẫn Variance về 0 với một tập dữ liệu hữu hạn?</>,
          answer: (
            <>
              Muốn Bias thấp, mô hình phải đủ linh hoạt để uốn theo mọi hình dáng hàm thật <Tex>{"f(\\mathbf{x})"}</Tex>.
              Nhưng chính sự linh hoạt đó khiến mô hình uốn theo cả các hạt nhiễu ngẫu nhiên <Tex>{"\\varepsilon_i"}</Tex>{" "}
              đặc thù của từng tập Train <Tex>{"\\mathcal{D}"}</Tex>, làm <Tex>{"\\hat{f}"}</Tex> nhảy múa mạnh khi đổi tập
              Train — tức là Variance tăng vọt!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính trực tiếp Bias², Variance và Tổng lỗi tại một điểm kiểm tra",
          scenario: (
            <>
              Tại <Tex>{"x_0 = 2"}</Tex>, hàm chân lý là <Tex>{"f(2) = 5.0"}</Tex> với phương sai nhiễu{" "}
              <Tex>{"\\sigma^2 = 0.3"}</Tex>. Ba lần lấy tập Train độc lập cho dự đoán lần lượt là{" "}
              <Tex>{"\\hat{f}^{(1)}(2) = 4.2,\\; \\hat{f}^{(2)}(2) = 4.6,\\; \\hat{f}^{(3)}(2) = 5.0"}</Tex>. Ước lượng các
              thành phần lỗi!
            </>
          ),
          steps: [
            <>Trung bình dự đoán: <Tex>{"\\bar{f}(2) = \\frac{4.2 + 4.6 + 5.0}{3} = 4.6"}</Tex>.</>,
            <>Bình phương độ chệch: <Tex>{"\\text{Bias}^2 = (4.6 - 5.0)^2 = (-0.4)^2 = 0.16"}</Tex>.</>,
            <>Phương sai dự đoán: <Tex>{"\\text{Var} = \\frac{(4.2-4.6)^2 + (4.6-4.6)^2 + (5.0-4.6)^2}{3} = \\frac{0.32}{3} \\approx 0.107"}</Tex>.</>,
            <>Tổng kỳ vọng sai số bình phương: <Tex>{"0.16 + 0.107 + 0.30 = 0.567"}</Tex>.</>,
          ],
          result: (
            <>
              Mô hình có <Tex>{"\\text{Bias}^2 = 0.16"}</Tex>, <Tex>{"\\text{Var} \\approx 0.107"}</Tex>, và tổng lỗi dự
              kiến trên dữ liệu mới là <strong>0.567</strong>.
            </>
          ),
        },
        {
          title: "Chẩn đoán hệ thống từ cặp (Train Error, Validation Error)",
          scenario: (
            <>
              Bài toán nhận dạng chữ viết tay có mức lỗi con người (xấp xỉ <Tex>{"\\sigma^2"}</Tex>) là <strong>1%</strong>.
              Mô hình A đạt lỗi Train 15%, lỗi Val 16%. Mô hình B đạt lỗi Train 1.2%, lỗi Val 14%. Chẩn đoán từng mô hình!
            </>
          ),
          steps: [
            <>Mô hình A: Lỗi Train (15%) cao gấp 15 lần mức nền 1%, trong khi khoảng cách Val − Train chỉ là 1% ⇒ <strong>High Bias (Underfitting)</strong>.</>,
            <>Mô hình B: Lỗi Train (1.2%) sát mức hoàn hảo 1%, nhưng sang tập Val vọt lên 14% (khoảng cách tổng quát hóa 12.8%) ⇒ <strong>High Variance (Overfitting)</strong>.</>,
          ],
          result: (
            <>
              Mô hình A cần <strong>tăng dung lượng / thêm đặc trưng</strong>; còn Mô hình B cần{" "}
              <strong>thêm dữ liệu huấn luyện hoặc tăng điều chuẩn (Regularization)</strong>.
            </>
          ),
        },
      ],
    },
    {
      title: "Kiểm định chéo K-Fold (K-Fold Cross-Validation)",
      caption: "Ước lượng năng lực tổng quát hóa đáng tin cậy khi dữ liệu hạn chế",
      tex: "\\tok{cvScore}{\\text{CV}_{(\\tok{Kfold}{K})}} = \\frac{1}{\\tok{Kfold}{K}} \\sum_{k=1}^{\\tok{Kfold}{K}} \\frac{1}{|\\mathcal{D}_k|} \\sum_{i \\in \\mathcal{D}_k} \\tok{lossFn}{\\ell\\big(y_i,\\, \\hat{f}^{(-k)}(\\mathbf{x}_i)\\big)}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao khi dữ liệu ít (ví dụ <Tex>{"N = 500"}</Tex> bệnh án), người ta dùng K-Fold Cross-Validation thay vì
              chỉ cắt cố định 1 tập Validation duy nhất 20% (<Tex>{"100"}</Tex> mẫu)?
            </>
          ),
          answer: (
            <>
              Một tập Validation chỉ 100 mẫu rất dễ gặp may hoặc xui (chứa nhiều ca dễ hoặc nhiều ca hiếm), làm điểm đánh
              giá dao động mạnh. Chia làm <Tex>{"K = 5"}</Tex> phần giúp <strong>mọi mẫu dữ liệu đều được làm bài kiểm
              tra đúng 1 lần</strong> và làm dữ liệu học <Tex>{"K-1"}</Tex> lần, giảm phương sai của ước lượng đánh giá.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Chọn siêu tham số bằng 5-Fold Cross-Validation",
          scenario: (
            <>
              Trên <Tex>{"N = 200"}</Tex> mẫu chia 5 fold (mỗi fold 40 mẫu), mô hình <Tex>{"M_1"}</Tex> cho lỗi 5 fold là{" "}
              <Tex>{"[0.12, 0.15, 0.11, 0.14, 0.13]"}</Tex>, mô hình <Tex>{"M_2"}</Tex> cho{" "}
              <Tex>{"[0.09, 0.24, 0.08, 0.22, 0.17]"}</Tex>. Chọn mô hình nào?
            </>
          ),
          steps: [
            <>Điểm CV trung bình của <Tex>{"M_1"}</Tex>: <Tex>{"\\text{CV}_1 = \\frac{0.12+0.15+0.11+0.14+0.13}{5} = 0.130"}</Tex>.</>,
            <>Điểm CV trung bình của <Tex>{"M_2"}</Tex>: <Tex>{"\\text{CV}_2 = \\frac{0.09+0.24+0.08+0.22+0.17}{5} = 0.160"}</Tex> (độ lệch chuẩn giữa các fold cũng rất lớn).</>,
            <>Sau khi chọn <Tex>{"M_1"}</Tex>, huấn luyện lại <Tex>{"M_1"}</Tex> trên toàn bộ 200 mẫu rồi mới đánh giá 1 lần cuối trên tập Test độc lập.</>,
          ],
          result: (
            <>
              Chọn <strong>mô hình M₁</strong> vì lỗi CV trung bình thấp hơn (0.130 vs 0.160) và ổn định hơn trên mọi phần
              chia.
            </>
          ),
        },
        {
          title: "Trường hợp giới hạn Leave-One-Out (LOOCV, K = N)",
          scenario: (
            <>
              Với tập dữ liệu cực hiếm gồm <Tex>{"N = 40"}</Tex> mẫu sinh học phân tử, kỹ sư chọn{" "}
              <Tex>{"K = N = 40"}</Tex>. Có bao nhiêu lượt huấn luyện và mỗi lượt dùng bao nhiêu mẫu?
            </>
          ),
          steps: [
            <>Số lượt huấn luyện bằng đúng <Tex>{"K = 40"}</Tex> mô hình.</>,
            <>Mỗi lượt huấn luyện trên <Tex>{"N - 1 = 39"}</Tex> mẫu (gần như 97.5% dữ liệu) và kiểm thử trên 1 mẫu để lại duy nhất.</>,
          ],
          result: (
            <>
              Cần huấn luyện <strong>40 mô hình trên 39 mẫu/lượt</strong> — tận dụng tối đa dữ liệu học nhưng chi phí tính
              toán gấp <Tex>{"N"}</Tex> lần.
            </>
          ),
        },
      ],
    },
  ],
  lab: <BasicConceptsLab />,
  experiments: [
    <>Trong tab <strong>3 Bài toán ML</strong>, giữ nguyên đám mây điểm và bấm chuyển tuần tự <em>Hồi quy → Phân loại → Phân cụm</em>: cùng toạ độ hình học nhưng câu hỏi toán học và hàm mục tiêu thay đổi hoàn toàn.</>,
    <>Click thêm vài điểm mới ở góc trên bên trái trong chế độ <em>Phân cụm</em> để xem các tâm cụm chữ thập tự động dịch chuyển mà không cần bất kỳ nhãn màu nào.</>,
    <>Chuyển sang tab <strong>Bias–Variance</strong>, kéo <em>Độ phức tạp d</em> về sát 1: lỗi Train và lỗi Test đều cao và sát nhau — dấu hiệu kinh điển của <strong>Underfitting</strong>.</>,
    <>Kéo <em>Độ phức tạp d</em> lên 9–10: lỗi Train xanh lá lao xuống gần 0, nhưng đường <em>Variance</em> tím vọt lên kéo tổng lỗi Test cam tăng ngược trở lại (<strong>Overfitting</strong>). Sau đó tăng <Tex>{"\\sigma^2"}</Tex> để thấy toàn bộ đường chữ U bị nâng sàn lên cao.</>,
  ],
  applications: [
    {
      field: "Y tế & Tài chính (Dữ liệu mất cân bằng)",
      title: "Đánh giá bằng Precision, Recall & F1 thay vì Accuracy",
      formulaLink: "F_1 = \\frac{2\\,\\text{Precision}\\cdot\\text{Recall}}{\\text{Precision} + \\text{Recall}}",
      description: "Khi giao dịch gian lận chỉ chiếm 0.1%, một mô hình vô dụng luôn đoán 'Bình thường' vẫn đạt 99.9% Accuracy! Thực tế bắt buộc theo dõi Recall (không bỏ lọt gian lận) và Precision (tránh khóa nhầm thẻ khách thật).",
    },
    {
      field: "Thương mại điện tử & Gợi ý",
      title: "Kết hợp cả Supervised lẫn Unsupervised trong một hệ thống",
      formulaLink: "\\mathbf{x} \\xrightarrow{\\text{Unsup}} \\mathbf{z} \\xrightarrow{\\text{Sup}} \\hat{y}",
      description: "Các sàn TMĐT dùng Phân cụm (Unsupervised) để gom nhóm hành vi người dùng thành phân khúc khách hàng, sau đó đưa mã cụm làm đặc trưng đầu vào cho mô hình Hồi quy/Phân loại dự báo xác suất mua hàng (CTR).",
    },
    {
      field: "Vận hành hệ thống AI (MLOps)",
      title: "Kiểm soát Data Drift & Phân chia theo thời gian (Time-split)",
      formulaLink: "\\mathcal{D}_{\\text{train}}(t < t_0) \\;\\longrightarrow\\; \\mathcal{D}_{\\text{test}}(t \\ge t_0)",
      description: "Với dự báo chứng khoán hay nhu cầu kho vận, chia ngẫu nhiên Train/Test sẽ làm rò rỉ thông tin tương lai về quá khứ. Hệ thống thực tế luôn cắt tập Test theo mốc thời gian sau tập Train.",
    },
  ],
  exercises: [
    {
      title: "Cái bẫy 99% Accuracy trên dữ liệu mất cân bằng (Skewed Classes)",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "F_1 = \\frac{2TP}{2TP + FP + FN}",
      sourceNote: "Bài toán kinh điển Chương Đánh giá hệ thống MLCB",
      problem: (
        <>
          Một bài toán phát hiện tế bào hiếm có 1,000 mẫu kiểm thử (gồm <strong>10 mẫu Dương tính</strong> và{" "}
          <strong>990 mẫu Âm tính</strong>). Mô hình M1 luôn đoán Âm tính cho mọi mẫu. Mô hình M2 đoán đúng 8/10 ca Dương
          tính nhưng báo nhầm 22 ca Âm tính thành Dương tính. Hãy tính Accuracy và <Tex>{"F_1\\text{-score}"}</Tex> của M1
          và M2 để chỉ ra vì sao Accuracy gây hiểu lầm!
        </>
      ),
      hint: <>Lập bảng Confusion Matrix (<Tex>{"TP, FP, FN, TN"}</Tex>) cho từng mô hình rồi tính Precision và Recall.</>,
      solutionSteps: [
        <>Với <strong>M1</strong>: <Tex>{"TP = 0, FP = 0, FN = 10, TN = 990"}</Tex>. Suy ra <Tex>{"\\text{Acc}_{M1} = \\frac{990}{1000} = 99.0\\%"}</Tex>, nhưng <Tex>{"\\text{Recall}_{M1} = 0 \\implies F_1(M1) = 0"}</Tex>!</>,
        <>Với <strong>M2</strong>: <Tex>{"TP = 8,\\; FN = 10 - 8 = 2,\\; FP = 22,\\; TN = 990 - 22 = 968"}</Tex>.</>,
        <>Accuracy của M2: <Tex>{"\\text{Acc}_{M2} = \\frac{8 + 968}{1000} = 97.6\\%"}</Tex> (thấp hơn 99% của M1!).</>,
        <>Nhưng với M2: <Tex>{"\\text{Precision} = \\frac{8}{8+22} = \\frac{8}{30} \\approx 0.267"}</Tex>, <Tex>{"\\text{Recall} = \\frac{8}{8+2} = 0.80"}</Tex>, suy ra <Tex>{"F_1(M2) = \\frac{2 \\times 8}{2\\times 8 + 22 + 2} = \\frac{16}{40} = 0.40"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          M1 đạt Accuracy 99.0% nhưng <Tex>{"F_1 = 0"}</Tex> (bỏ lọt 100% ca bệnh); M2 có Accuracy 97.6% nhưng phát hiện
          được 80% ca bệnh với <Tex>{"F_1 = 0.40"}</Tex> — hữu ích hơn hẳn trong y khoa!
        </>
      ),
    },
    {
      title: "Chứng minh đầy đủ đẳng thức Phân rã Bias–Variance",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\mathbb{E}[(y - \\hat{f})^2] = \\text{Bias}^2 + \\text{Var} + \\sigma^2",
      sourceNote: "Nền tảng lý thuyết thống kê học máy",
      problem: (
        <>
          Giả sử nhãn thực tế sinh bởi <Tex>{"y = f(\\mathbf{x}) + \\varepsilon"}</Tex>, trong đó nhiễu{" "}
          <Tex>{"\\varepsilon"}</Tex> độc lập với tập huấn luyện <Tex>{"\\mathcal{D}"}</Tex>, có{" "}
          <Tex>{"\\mathbb{E}[\\varepsilon] = 0"}</Tex> và <Tex>{"\\mathbb{E}[\\varepsilon^2] = \\sigma^2"}</Tex>. Đặt{" "}
          <Tex>{"\\bar{f} = \\mathbb{E}_{\\mathcal{D}}[\\hat{f}(\\mathbf{x})]"}</Tex>. Hãy chứng minh đẳng thức phân rã
          Bias–Variance tại điểm <Tex>{"\\mathbf{x}"}</Tex>.
        </>
      ),
      hint: <>Viết <Tex>{"y - \\hat{f} = (f - \\hat{f}) + \\varepsilon"}</Tex>, bình phương hai vế trước, sau đó tiếp tục chèn <Tex>{"\\bar{f}"}</Tex> vào <Tex>{"f - \\hat{f} = (f - \\bar{f}) - (\\hat{f} - \\bar{f})"}</Tex>.</>,
      solutionSteps: [
        <>Tách nhiễu: <Tex>{"\\mathbb{E}[(y - \\hat{f})^2] = \\mathbb{E}[(f - \\hat{f} + \\varepsilon)^2] = \\mathbb{E}_{\\mathcal{D}}[(f - \\hat{f})^2] + 2\\mathbb{E}_{\\mathcal{D}}[f - \\hat{f}]\\mathbb{E}[\\varepsilon] + \\mathbb{E}[\\varepsilon^2]"}</Tex>.</>,
        <>Vì <Tex>{"\\varepsilon"}</Tex> độc lập với <Tex>{"\\mathcal{D}"}</Tex> và <Tex>{"\\mathbb{E}[\\varepsilon] = 0"}</Tex>, số hạng giữa bằng 0, còn <Tex>{"\\mathbb{E}[\\varepsilon^2] = \\sigma^2"}</Tex>.</>,
        <>Xét <Tex>{"\\mathbb{E}_{\\mathcal{D}}[(f - \\hat{f})^2] = \\mathbb{E}_{\\mathcal{D}}[((f - \\bar{f}) - (\\hat{f} - \\bar{f}))^2]"}</Tex>. Khai triển hằng đẳng thức, chú ý <Tex>{"f - \\bar{f}"}</Tex> là hằng số đối với <Tex>{"\\mathcal{D}"}</Tex>:</>,
        <>Ta được <Tex>{"(f - \\bar{f})^2 - 2(f - \\bar{f})\\underbrace{\\mathbb{E}_{\\mathcal{D}}[\\hat{f} - \\bar{f}]}_{=\\,\\bar{f} - \\bar{f}\\,=\\,0} + \\mathbb{E}_{\\mathcal{D}}[(\\hat{f} - \\bar{f})^2] = \\text{Bias}^2(\\hat{f}) + \\operatorname{Var}(\\hat{f})"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          Cộng lại ta thu được chính xác{" "}
          <Tex>{"\\mathbb{E}[(y - \\hat{f}(\\mathbf{x}))^2] = (\\bar{f}(\\mathbf{x}) - f(\\mathbf{x}))^2 + \\operatorname{Var}(\\hat{f}(\\mathbf{x})) + \\sigma^2"}</Tex>.
        </>
      ),
    },
    {
      title: "Tính phương sai của mô hình trung bình (Ensemble / Bagging)",
      kind: "Tính toán",
      formulaTex: "\\hat{f}_{\\text{bag}}(\\mathbf{x}) = \\frac{1}{M}\\sum_{m=1}^M \\hat{f}_m(\\mathbf{x})",
      sourceNote: "Liên hệ trực tiếp tới Random Forest",
      problem: (
        <>
          Giả sử ta huấn luyện <Tex>{"M = 9"}</Tex> mô hình độc lập có cùng độ chệch{" "}
          <Tex>{"\\text{Bias}(\\hat{f}_m) = -0.2"}</Tex> và cùng phương sai cao{" "}
          <Tex>{"\\operatorname{Var}(\\hat{f}_m) = 0.90"}</Tex> tại điểm <Tex>{"\\mathbf{x}"}</Tex>, với nhiễu nền{" "}
          <Tex>{"\\sigma^2 = 0.10"}</Tex>. Nếu lấy trung bình cộng dự đoán của 9 mô hình này, tổng kỳ vọng lỗi Test giảm
          từ bao nhiêu xuống bao nhiêu?
        </>
      ),
      hint: <>Trung bình cộng giữ nguyên kỳ vọng (nên Bias không đổi), còn phương sai của trung bình <Tex>{"M"}</Tex> biến ngẫu nhiên độc lập giảm đi <Tex>{"M"}</Tex> lần!</>,
      solutionSteps: [
        <>Lỗi Test của 1 mô hình đơn lẻ: <Tex>{"(-0.2)^2 + 0.90 + 0.10 = 0.04 + 0.90 + 0.10 = 1.04"}</Tex>.</>,
        <>Với mô hình trung bình <Tex>{"\\hat{f}_{\\text{bag}}"}</Tex>: kỳ vọng không đổi nên <Tex>{"\\text{Bias}^2(\\hat{f}_{\\text{bag}}) = (-0.2)^2 = 0.04"}</Tex>.</>,
        <>Vì 9 mô hình độc lập: <Tex>{"\\operatorname{Var}(\\hat{f}_{\\text{bag}}) = \\frac{1}{9^2}\\sum_{m=1}^9 \\operatorname{Var}(\\hat{f}_m) = \\frac{0.90}{9} = 0.10"}</Tex>.</>,
        <>Tổng lỗi Test mới: <Tex>{"0.04 + 0.10 + 0.10 = 0.24"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          Tổng lỗi kiểm tra giảm mạnh từ <strong>1.04 xuống chỉ còn 0.24</strong> (giảm hơn 4 lần nhờ triệt tiêu Variance!).
        </>
      ),
    },
    {
      title: "Phát hiện lỗi Rò rỉ dữ liệu (Data Leakage) trong quy trình chuẩn bị tập Test",
      kind: "Thực hành & Bẫy thường gặp",
      sourceNote: "Lỗi kinh điển số 1 của người mới làm ML",
      problem: (
        <>
          Một sinh viên làm theo quy trình sau trên 1,000 mẫu: <strong>Bước 1:</strong> Chuẩn hóa toàn bộ 1,000 mẫu và chọn
          ra 20 đặc trưng tương quan mạnh nhất với nhãn <Tex>{"y"}</Tex>. <strong>Bước 2:</strong> Chia ngẫu nhiên 800 mẫu
          Train, 200 mẫu Test rồi báo cáo kết quả Test đạt 96%. Quy trình này sai ở đâu và điểm số 96% là cao giả tạo hay
          thấp giả tạo?
        </>
      ),
      hint: <>Hỏi xem nhãn <Tex>{"y"}</Tex> và thống kê của 200 mẫu Test đã tham gia vào bước nào trước khi chia tách?</>,
      solutionSteps: [
        <>Ở Bước 1, việc chọn 20 đặc trưng tương quan mạnh nhất với <Tex>{"y"}</Tex> trên <em>cả 1,000 mẫu</em> đã nhìn trộm nhãn <Tex>{"y_{\\text{test}}"}</Tex> của 200 mẫu kiểm thử!</>,
        <>Ngoài ra, tính trung bình và độ lệch chuẩn trên cả 1,000 mẫu cũng làm rò rỉ phân phối tập Test sang tập Train.</>,
        <>Quy trình đúng bắt buộc: <strong>Chia tách Train / Test ngay từ đầu</strong>; mọi phép chuẩn hóa, chọn lọc đặc trưng hay Cross-Validation chỉ được khớp (<code>fit</code>) trên tập Train, sau đó mới áp công thức đã khóa (<code>transform</code>) lên tập Test.</>,
      ],
      finalAnswer: (
        <>
          Quy trình bị <strong>Data Leakage (rò rỉ dữ liệu kiểm thử)</strong> khiến con số 96% bị{" "}
          <strong>thổi phồng cao giả tạo</strong>; khi đem ra dữ liệu thực tế mới tinh, hiệu năng sẽ sụt giảm nặng nề.
        </>
      ),
    },
  ],
  takeaways: [
    <>Mọi bài toán Học máy đều được định vị bởi phương thức học (Supervised, Unsupervised, Semi-supervised, RL) và dạng đầu ra (Regression liên tục hay Classification rời rạc).</>,
    <>Tối thiểu hóa rủi ro thực nghiệm (ERM) biến việc học từ dữ liệu thành bài toán tối ưu tham số trên hàm mất mát đại diện trơn.</>,
    <>Sai số tổng quát hóa tách thành <Tex>{"\\text{Bias}^2 + \\text{Variance} + \\sigma^2"}</Tex>: mô hình quá đơn giản bị High Bias (Underfitting), quá phức tạp bị High Variance (Overfitting).</>,
    <>Luôn khóa chặt tập Test tới phút đánh giá cuối cùng và dùng Validation / K-Fold Cross-Validation để chọn siêu tham số, kèm thước đo phù hợp (Precision/Recall/F1 khi dữ liệu lệch lớp).</>,
  ],
};

export default function BasicConceptsLesson() {
  return <CompleteLesson data={data} />;
}
