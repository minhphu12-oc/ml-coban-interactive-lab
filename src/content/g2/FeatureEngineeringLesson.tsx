"use client";

import { useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider } from "@/components/lab/LabShell";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  minMaxScale,
  mseLoss2D,
  prepareScaled2DProblem,
  runGd2D,
  zScoreStandardize,
  type Feature2DSample,
  type ScalingMode,
} from "@/lib/ml/g2";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

/* ---------------- Deterministic House Dataset ---------------- */

/**
 * Raw samples represent apartments:
 * - areaM2 in [40, 200] m^2 (fed as x1 in 10 m^2 units: 4.0 .. 20.0 so raw scale is ~4x–6x larger than rooms)
 * - rooms x2 in [1, 5] bedrooms
 * - price y in billion VND
 */
type RawHouse = {
  areaM2: number;
  x1: number;
  x2: number;
  y: number;
};

function makeHouseDataset(rand: () => number, count = 28): RawHouse[] {
  const list: RawHouse[] = [];
  for (let i = 0; i < count; i++) {
    const areaM2 = 42 + rand() * 156; // 42 .. 198 m^2
    const x1 = areaM2 / 10; // 4.2 .. 19.8 (chục m²)
    const x2 = clamp(1 + rand() * 3.9 + (x1 - 12) * 0.04, 1, 5);
    const y = 0.45 + 0.36 * x1 + 0.78 * x2 + (rand() - 0.5) * 0.35;
    list.push({ areaM2, x1, x2, y });
  }
  return list;
}

function buildEllipsePath(
  cx: number,
  cy: number,
  h11: number,
  h12: number,
  h22: number,
  level: number,
  toX: (w1: number) => number,
  toY: (w2: number) => number,
): string {
  const trace = h11 + h22;
  const det = h11 * h22 - h12 * h12;
  const disc = Math.sqrt(Math.max(0, trace * trace - 4 * det));
  const lam1 = Math.max(1e-8, (trace + disc) / 2);
  const lam2 = Math.max(1e-8, (trace - disc) / 2);
  const theta = 0.5 * Math.atan2(2 * h12, h11 - h22);
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);
  const a1 = Math.sqrt((2 * level) / lam1);
  const a2 = Math.sqrt((2 * level) / lam2);

  const steps = 72;
  const pts: string[] = [];
  for (let i = 0; i <= steps; i++) {
    const t = (i / steps) * Math.PI * 2;
    const u = a1 * Math.cos(t);
    const v = a2 * Math.sin(t);
    const w1 = cx + u * cosT - v * sinT;
    const w2 = cy + u * sinT + v * cosT;
    pts.push(`${i === 0 ? "M" : "L"}${toX(w1).toFixed(1)},${toY(w2).toFixed(1)}`);
  }
  return `${pts.join(" ")} Z`;
}

function FeatureEngineeringLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [houses, setHouses] = useState<RawHouse[]>(() => makeHouseDataset(mulberry32(23), 28));
  const [mode, setMode] = useState<ScalingMode>("raw");
  // Relative step size factor in (0, 1.92) where lr = lrRatio / lambda_max
  const [lrRatio, setLrRatio] = useState(1.72);
  const [maxSteps, setMaxSteps] = useState(32);

  const rawSamples: Feature2DSample[] = useMemo(
    () => houses.map((h) => ({ x1: h.x1, x2: h.x2, y: h.y })),
    [houses],
  );

  const z1 = useMemo(() => zScoreStandardize(houses.map((h) => h.areaM2)), [houses]);
  const mm1 = useMemo(() => minMaxScale(houses.map((h) => h.areaM2)), [houses]);

  const problem = useMemo(() => prepareScaled2DProblem(rawSamples, mode), [rawSamples, mode]);

  // Compute lambda_max of Hessian to set stable learning rate lr = lrRatio / lambda_max
  const lamMax = useMemo(() => {
    const [[h11, h12], [, h22]] = problem.hessian;
    const tr = h11 + h22;
    const det = h11 * h22 - h12 * h12;
    const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
    return (tr + disc) / 2;
  }, [problem.hessian]);

  // Choose natural learning rate ratio: for Z-score, lrRatio ~ 0.85 converges in ~7-8 steps;
  // when user drags lrRatio, raw zig-zags at high lrRatio while Z-score stays fast and smooth!
  const effectiveRatio = mode === "zscore" ? Math.min(lrRatio, 0.92) : lrRatio;
  const lr = effectiveRatio / Math.max(1e-8, lamMax);

  const wInit: [number, number] = useMemo(() => {
    const [w1s, w2s] = problem.wStar;
    if (mode === "raw") return [w1s + 0.24, w2s - 0.98];
    if (mode === "minmax") return [w1s + 0.85, w2s - 0.92];
    return [w1s + 0.88, w2s - 0.88];
  }, [problem.wStar, mode]);

  const gd = useMemo(
    () => runGd2D(problem.samples, wInit, lr, maxSteps, problem.wStar, 0.03),
    [problem.samples, wInit, lr, maxSteps, problem.wStar],
  );

  const finalW = gd.path[gd.path.length - 1] ?? wInit;
  const finalLoss = mseLoss2D(problem.samples, finalW[0], finalW[1]);

  useEffect(() => {
    store.setValues({
      mu: `${fmt(z1.mean, 1)} m²`,
      sigma: `${fmt(z1.std, 1)} m²`,
      xmin: `${fmt(mm1.min, 1)} m²`,
      xmax: `${fmt(mm1.max, 1)} m²`,
      kappa: fmt(problem.conditionNumber, 1),
      stepsConv: gd.convergedStep !== null ? `${gd.convergedStep} bước` : `>${maxSteps} bước`,
    });
  }, [store, z1.mean, z1.std, mm1.min, mm1.max, problem.conditionNumber, gd.convergedStep, maxSteps]);

  // SVG layout for side-by-side panels inside a single responsive viewBox 760 x 380
  const W = 760;
  const H = 380;
  const BOX = 296;
  const TOP = 46;
  const L_X0 = 46;
  const R_X0 = 418;

  // Left panel world bounds (equal scale on both axes so aspect distortion is visible!)
  const leftBounds =
    mode === "raw"
      ? { min: -1, max: 21, ticks: [0, 5, 10, 15, 20] }
      : mode === "zscore"
        ? { min: -2.8, max: 2.8, ticks: [-2, -1, 0, 1, 2] }
        : { min: -0.35, max: 1.35, ticks: [0, 0.5, 1.0] };

  const lx = (v: number) => L_X0 + ((v - leftBounds.min) / (leftBounds.max - leftBounds.min)) * BOX;
  const ly = (v: number) => TOP + BOX - ((v - leftBounds.min) / (leftBounds.max - leftBounds.min)) * BOX;

  // Right panel world bounds around wStar with EQUAL scale R on w1 and w2!
  const R_SPAN = 1.25;
  const [w1Star, w2Star] = problem.wStar;
  const rx = (w1: number) => R_X0 + ((w1 - (w1Star - R_SPAN)) / (2 * R_SPAN)) * BOX;
  const ry = (w2: number) => TOP + BOX - ((w2 - (w2Star - R_SPAN)) / (2 * R_SPAN)) * BOX;

  const contourLevels = useMemo(() => {
    const startDelta = Math.max(
      1e-4,
      mseLoss2D(problem.samples, wInit[0], wInit[1]) - mseLoss2D(problem.samples, w1Star, w2Star),
    );
    return [0.04, 0.14, 0.32, 0.62, 1.0, 1.55].map((f) => startDelta * f);
  }, [problem.samples, wInit, w1Star, w2Star]);

  const gdPolyline = gd.path
    .map(([w1, w2], idx) => `${idx === 0 ? "M" : "L"}${rx(w1).toFixed(1)},${ry(w2).toFixed(1)}`)
    .join(" ");

  return (
    <LabShell
      title="Chuẩn hóa Đặc trưng & Địa hình Hội tụ Gradient Descent"
      hint="Trái: Đám mây đặc trưng trên hệ trục đồng tỉ lệ · Phải: Đường đồng mức MSE J(w₁, w₂) và quỹ đạo GD thực tế"
      toolbar={
        <>
          <LabButton
            onClick={() => setHouses(makeHouseDataset(Math.random, 28))}
          >
            ↻ Đám mây mới
          </LabButton>
          <LabButton onClick={() => setHouses(makeHouseDataset(mulberry32(23), 28))}>
            ↺ Mặc định
          </LabButton>
        </>
      }
      controls={
        <>
          <Segmented
            value={mode}
            onChange={setMode}
            options={[
              { value: "raw", label: "Chưa chuẩn hóa" },
              { value: "zscore", label: "Z-score" },
              { value: "minmax", label: "Min-Max" },
            ]}
          />
          <Slider
            label="Hệ số bước nhảy tương đối"
            tex="\eta / \eta_{\max}"
            value={lrRatio}
            min={0.25}
            max={1.9}
            step={0.05}
            format={(v) => `${(v * 50).toFixed(0)}%`}
            onChange={setLrRatio}
          />
          <Slider
            label="Số bước GD tối đa"
            tex="T"
            value={maxSteps}
            min={6}
            max={50}
            step={1}
            format={(v) => String(Math.round(v))}
            onChange={setMaxSteps}
          />
          <div className="rounded-xl border border-line bg-paper/70 px-3 py-2 text-[12px] leading-relaxed text-ink-2">
            {mode === "raw" && (
              <>
                <strong className="text-coral">Hẻm núi dẹt:</strong> Đặc trưng diện tích lớn gấp nhiều lần số phòng làm{" "}
                <Tex>{"J(w_1, w_2)"}</Tex> dốc dựng đứng theo <Tex>{"w_1"}</Tex> nhưng thoải theo <Tex>{"w_2"}</Tex> — GD
                đập tường dích dắc mãi chưa tới đích!
              </>
            )}
            {mode === "zscore" && (
              <>
                <strong className="text-green">Đáy bát tròn trịa:</strong> Đưa cả hai đặc trưng về{" "}
                <Tex>{"\\mu = 0, \\sigma = 1"}</Tex> biến đường đồng mức thành hình tròn — GD lao thẳng vào tâm tối ưu chỉ
                sau ~7–8 bước!
              </>
            )}
            {mode === "minmax" && (
              <>
                <strong className="text-accent">Hộp đơn vị [0, 1]:</strong> Cả hai trục co về{" "}
                <Tex>{"[0, 1]"}</Tex> giúp cân bằng độ lớn, nhưng vì tâm dữ liệu dịch về góc dương <Tex>{"(0.5, 0.5)"}</Tex>{" "}
                nên elip hơi nghiêng và hội tụ sau ~13–15 bước.
              </>
            )}
          </div>
        </>
      }
      stats={[
        {
          label: "Số điều kiện κ(H) = λ_max/λ_min",
          value: fmt(problem.conditionNumber, 2),
          color: problem.conditionNumber > 20 ? CORAL : problem.conditionNumber > 3 ? ACCENT : GREEN,
        },
        {
          label: "Số bước hội tụ (‖w − w*‖ < 0.03)",
          value: gd.convergedStep !== null ? `${gd.convergedStep} bước` : `Chưa hội tụ (${maxSteps})`,
          color: gd.convergedStep !== null && gd.convergedStep <= 10 ? GREEN : CORAL,
        },
        { label: "Trung bình diện tích μ₁", value: `${fmt(z1.mean, 1)} m²`, tok: "mu" },
        { label: "Độ lệch chuẩn σ₁", value: `${fmt(z1.std, 1)} m²`, tok: "sigma" },
        { label: "Loss J(w_T) cuối quỹ đạo", value: fmt(finalLoss, 4), color: PURPLE },
      ]}
    >
      <svg viewBox={`0 0 ${W} ${H}`} className="block w-full select-none">
        <defs>
          <clipPath id="fe-left-clip">
            <rect x={L_X0} y={TOP} width={BOX} height={BOX} rx={8} />
          </clipPath>
          <clipPath id="fe-right-clip">
            <rect x={R_X0} y={TOP} width={BOX} height={BOX} rx={8} />
          </clipPath>
        </defs>

        {/* Panel Titles */}
        <text x={L_X0 + BOX / 2} y={26} textAnchor="middle" className="fill-ink text-[12.5px] font-semibold">
          1. Đám mây đặc trưng {mode === "raw" ? "(x₁: chục m², x₂: phòng)" : "(x̃₁, x̃₂)"}
        </text>
        <text x={R_X0 + BOX / 2} y={26} textAnchor="middle" className="fill-ink text-[12.5px] font-semibold">
          2. Đồng mức MSE J(w₁, w₂) &amp; Quỹ đạo GD
        </text>

        {/* ================= LEFT PANEL: FEATURE CLOUD ================= */}
        <rect x={L_X0} y={TOP} width={BOX} height={BOX} rx={8} fill="var(--surface)" stroke="var(--line)" />

        {leftBounds.ticks.map((tk) => (
          <g key={`lt-${tk}`}>
            <line
              x1={lx(tk)}
              y1={TOP}
              x2={lx(tk)}
              y2={TOP + BOX}
              stroke="var(--line)"
              strokeWidth={tk === 0 ? 1.4 : 0.7}
            />
            <line
              x1={L_X0}
              y1={ly(tk)}
              x2={L_X0 + BOX}
              y2={ly(tk)}
              stroke="var(--line)"
              strokeWidth={tk === 0 ? 1.4 : 0.7}
            />
            <text x={lx(tk)} y={TOP + BOX + 15} textAnchor="middle" className="fill-muted font-mono text-[9.5px]">
              {mode === "raw" ? tk * 10 : tk}
            </text>
            <text x={L_X0 - 7} y={ly(tk) + 3} textAnchor="end" className="fill-muted font-mono text-[9.5px]">
              {tk}
            </text>
          </g>
        ))}

        <g clipPath="url(#fe-left-clip)">
          {/* Reference guide for Z-score (unit circle) or Min-Max ([0,1]^2 box) */}
          {mode === "zscore" && (
            <circle
              cx={lx(0)}
              cy={ly(0)}
              r={Math.abs(lx(1) - lx(0))}
              fill={GREEN}
              fillOpacity={0.07}
              stroke={GREEN}
              strokeDasharray="4 4"
              strokeWidth={1.3}
            />
          )}
          {mode === "minmax" && (
            <rect
              x={lx(0)}
              y={ly(1)}
              width={lx(1) - lx(0)}
              height={ly(0) - ly(1)}
              fill={ACCENT}
              fillOpacity={0.07}
              stroke={ACCENT}
              strokeDasharray="4 4"
              strokeWidth={1.3}
            />
          )}

          {problem.samples.map((s, idx) => (
            <circle
              key={idx}
              cx={lx(s.x1)}
              cy={ly(s.x2)}
              r={active === "xRaw" || active === "xScaled" ? 6 : 4.6}
              fill={mode === "zscore" ? GREEN : ACCENT}
              fillOpacity={0.85}
              stroke="var(--surface)"
              strokeWidth={1.3}
            />
          ))}
        </g>

        <text x={L_X0 + BOX / 2} y={H - 8} textAnchor="middle" className="fill-muted font-mono text-[10px]">
          {mode === "raw" ? "Diện tích căn hộ (40 – 200 m²)" : "Đặc trưng 1 đã chuẩn hóa (x̃₁)"}
        </text>
        <text
          x={14}
          y={TOP + BOX / 2}
          textAnchor="middle"
          transform={`rotate(-90, 14, ${TOP + BOX / 2})`}
          className="fill-muted font-mono text-[10px]"
        >
          {mode === "raw" ? "Số phòng ngủ (1 – 5)" : "Đặc trưng 2 (x̃₂)"}
        </text>

        {/* ================= RIGHT PANEL: LOSS CONTOUR & GD ================= */}
        <rect x={R_X0} y={TOP} width={BOX} height={BOX} rx={8} fill="var(--surface)" stroke="var(--line)" />

        {[-1, -0.5, 0, 0.5, 1].map((delta) => (
          <g key={`rt-${delta}`}>
            <line
              x1={rx(w1Star + delta)}
              y1={TOP}
              x2={rx(w1Star + delta)}
              y2={TOP + BOX}
              stroke="var(--line)"
              strokeWidth={delta === 0 ? 1.2 : 0.6}
            />
            <line
              x1={R_X0}
              y1={ry(w2Star + delta)}
              x2={R_X0 + BOX}
              y2={ry(w2Star + delta)}
              stroke="var(--line)"
              strokeWidth={delta === 0 ? 1.2 : 0.6}
            />
          </g>
        ))}

        <g clipPath="url(#fe-right-clip)">
          {/* Exact analytical MSE ellipses */}
          {contourLevels.map((lvl, idx) => (
            <path
              key={idx}
              d={buildEllipsePath(
                w1Star,
                w2Star,
                problem.hessian[0][0],
                problem.hessian[0][1],
                problem.hessian[1][1],
                lvl,
                rx,
                ry,
              )}
              fill={idx === 0 ? ACCENT : "none"}
              fillOpacity={idx === 0 ? 0.08 : 0}
              stroke={mode === "zscore" ? GREEN : ACCENT}
              strokeOpacity={0.75 - idx * 0.08}
              strokeWidth={idx === 0 ? 1.8 : 1.25}
            />
          ))}

          {/* GD Trajectory */}
          <path d={gdPolyline} fill="none" stroke={CORAL} strokeWidth={2.2} strokeLinejoin="round" />
          {gd.path.slice(0, 26).map(([w1, w2], idx) => (
            <circle
              key={idx}
              cx={rx(w1)}
              cy={ry(w2)}
              r={idx === 0 ? 5.2 : 2.8}
              fill={idx === 0 ? AMBER : CORAL}
              stroke="var(--surface)"
              strokeWidth={idx === 0 ? 1.6 : 0.9}
            />
          ))}

          {/* Global Optimum Bullseye w* */}
          <circle cx={rx(w1Star)} cy={ry(w2Star)} r={6.5} fill={GREEN} stroke="var(--surface)" strokeWidth={2} />
        </g>

        <text x={rx(w1Star) + 9} y={ry(w2Star) - 8} className="fill-ink font-mono text-[10.5px] font-semibold">
          w*
        </text>
        <text x={R_X0 + BOX / 2} y={H - 8} textAnchor="middle" className="fill-muted font-mono text-[10px]">
          Trọng số w₁ (quanh w₁* = {fmt(w1Star, 2)})
        </text>
        <text
          x={R_X0 - 14}
          y={TOP + BOX / 2}
          textAnchor="middle"
          transform={`rotate(-90, ${R_X0 - 14}, ${TOP + BOX / 2})`}
          className="fill-muted font-mono text-[10px]"
        >
          Trọng số w₂ (quanh w₂* = {fmt(w2Star, 2)})
        </text>
      </svg>
    </LabShell>
  );
}

/* ---------------- Tokens & Complete Lesson Data ---------------- */

const tokens: Record<string, TokenInfo> = {
  xScaled: {
    label: "Đặc trưng đã chuẩn hóa x̃",
    desc: "Giá trị không thứ nguyên thu được sau phép biến đổi tuyến tính về thang đo chuẩn.",
    color: GREEN,
  },
  xRaw: {
    label: "Đặc trưng gốc x",
    desc: "Giá trị đo đạc thô ban đầu (ví dụ m², VNĐ, tuổi) có đơn vị và biên độ khác nhau.",
    color: INK,
  },
  mu: {
    label: "Trung bình mẫu μ (trên tập Train)",
    desc: "Tâm của phân phối đặc trưng trên tập huấn luyện; trừ đi μ giúp đưa trung bình về đúng 0.",
    live: "mu",
    color: ACCENT,
  },
  sigma: {
    label: "Độ lệch chuẩn σ (trên tập Train)",
    desc: "Độ trải rộng của đặc trưng; chia cho σ đưa phương sai mọi cột đặc trưng về đúng 1.",
    live: "sigma",
    color: PURPLE,
  },
  xmin: {
    label: "Giá trị nhỏ nhất x_min",
    desc: "Cận dưới quan sát được trên tập Train; sau phép co giãn sẽ ánh xạ về 0.",
    live: "xmin",
    color: ACCENT,
  },
  xmax: {
    label: "Giá trị lớn nhất x_max",
    desc: "Cận trên quan sát được trên tập Train; sau phép co giãn sẽ ánh xạ về 1.",
    live: "xmax",
    color: CORAL,
  },
  tfidf: {
    label: "Trọng số TF-IDF(t, d)",
    desc: "Điểm số phản ánh mức độ đặc trưng của từ t đối với văn bản d trong toàn kho văn bản.",
    color: ACCENT,
  },
  tf: {
    label: "Tần suất từ TF(t, d)",
    desc: "Tỉ lệ xuất hiện của từ t bên trong văn bản d; càng xuất hiện nhiều trong bài thì TF càng lớn.",
    color: GREEN,
  },
  Ndoc: {
    label: "Tổng số văn bản N",
    desc: "Kích thước toàn bộ kho tài liệu (corpus) dùng để thống kê độ hiếm của từ.",
    color: INK,
  },
  dft: {
    label: "Tần suất văn bản df(t)",
    desc: "Số lượng văn bản có chứa ít nhất một lần từ t; từ hư từ như 'là', 'của' có df(t) ≈ N nên IDF ≈ 0.",
    color: CORAL,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Trong thực tế, dữ liệu thô hiếm khi ở dạng các vector số sạch sẽ, đồng đều như trong sách giáo khoa: một bảng hồ
        sơ vay vốn có cột <em>Thu nhập</em> trải từ <code>5,000,000</code> đến <code>100,000,000</code> VNĐ bên cạnh cột{" "}
        <em>Số người phụ thuộc</em> chỉ từ <code>0</code> đến <code>4</code>, kèm cột chữ <em>Nghề nghiệp</em> và{" "}
        <em>Mô tả mục đích vay</em>. Trong Phần III của <em>Machine Learning cơ bản</em>, Vũ Hữu Tiệp nhấn mạnh:{" "}
        <strong>chất lượng trích chọn và chuẩn hóa đặc trưng (Feature Engineering) thường quyết định thành bại của hệ
        thống nhiều hơn cả việc đổi thuật toán</strong>.
      </P>
      <P>
        Đặc biệt về mặt hình học tối ưu: khi các đặc trưng lệch thang đo hàng trăm lần, bề mặt hàm mất mát biến thành một{" "}
        <strong>hẻm núi cực hẹp và dốc</strong> khiến Gradient Descent bật nảy dích dắc hàng nghìn bước, đồng thời làm
        các thuật toán dựa trên khoảng cách (KNN, K-Means, SVM) bị cột số lớn độc chiếm hoàn toàn!
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Khi nào bắt buộc Scaling, khi nào không cần?",
      tex: "\\text{GD, KNN, K-Means, SVM, PCA, Ridge/Lasso} \\;\\neq\\; \\text{Decision Tree, Random Forest, XGBoost}",
      body: "Mọi thuật toán dùng Gradient Descent, khoảng cách Euclid hoặc điều chuẩn L1/L2 đều cực nhạy với thang đo. Ngược lại, các mô hình Cây quyết định chỉ cắt ngưỡng từng cột độc lập (x_j > t) nên bất biến với phép co giãn đơn điệu!",
    },
    {
      title: "Mã hóa biến phân loại & Túi từ: One-Hot & Bag-of-Words",
      tex: "\\text{Hà Nội} \\mapsto [1, 0, 0]^T,\\quad \\text{Đà Nẵng} \\mapsto [0, 1, 0]^T,\\quad \\text{TP.HCM} \\mapsto [0, 0, 1]^T",
      body: "Nếu gán Hà Nội = 1, Đà Nẵng = 2, TP.HCM = 3 thì mô hình tuyến tính sẽ hiểu nhầm 'trung bình của Hà Nội và TP.HCM là Đà Nẵng'! One-Hot Encoding đặt mỗi phạm trù lên một trục trực giao; mở rộng cho văn bản chính là Bag-of-Words đếm tần suất từ vựng.",
    },
    {
      title: "Chuẩn hóa vector đơn vị L₂ (Unit-Length Normalization)",
      tex: "\\tilde{\\mathbf{x}} = \\frac{\\mathbf{x}}{\\|\\mathbf{x}\\|_2} \\implies \\|\\tilde{\\mathbf{x}} - \\tilde{\\mathbf{z}}\\|_2^2 = 2\\big(1 - \\cos(\\mathbf{x}, \\mathbf{z})\\big)",
      body: "Hai bài báo cùng chủ đề thể thao nhưng bài dài 2,000 từ sẽ có vector đếm từ gấp 10 lần bài tóm tắt 200 từ. Đưa mọi vector về mặt cầu đơn vị ‖x̃‖₂ = 1 giúp khoảng cách chỉ đo góc nội dung (Cosine Similarity) thay vì độ dài văn bản.",
    },
    {
      title: "Quy tắc sống còn: Chỉ khớp (fit) bộ chuẩn hóa trên tập Train",
      tex: "\\tilde{\\mathbf{x}}_{\\text{test}} = \\frac{\\mathbf{x}_{\\text{test}} - \\boldsymbol{\\mu}_{\\text{train}}}{\\boldsymbol{\\sigma}_{\\text{train}}}",
      body: "Tuyệt đối không tính μ, σ hay x_min, x_max trên tập Test (hoặc gộp cả Train + Test)! Tập Test mô phỏng dữ liệu tương lai đến từng mẫu một — phải lưu đúng μ_train và σ_train từ lúc huấn luyện để biến đổi dữ liệu mới.",
    },
  ],
  formulas: [
    {
      title: "Chuẩn hóa Z-score (Standardization)",
      caption: "Đưa mọi đặc trưng về kỳ vọng 0 và phương sai đơn vị — tiêu chuẩn vàng cho Gradient Descent, SVM, PCA",
      tex: "\\tok{xScaled}{\\tilde{x}_j} = \\frac{\\tok{xRaw}{x_j} - \\tok{mu}{\\mu_j}}{\\tok{sigma}{\\sigma_j}}, \\qquad \\tok{mu}{\\mu_j} = \\frac{1}{N}\\sum_{i=1}^N x_{ij}, \\quad \\tok{sigma}{\\sigma_j} = \\sqrt{\\frac{1}{N}\\sum_{i=1}^N (x_{ij} - \\mu_j)^2}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao Z-score làm cho các đường đồng mức hàm mất mát biến từ hình elip dẹt thành hình tròn và tăng tốc
              Gradient Descent gấp hàng chục lần?
            </>
          ),
          answer: (
            <>
              Độ cong của hàm mất mát bình phương theo hướng <Tex>{"w_j"}</Tex> tỉ lệ với phần tử đường chéo ma trận
              Hessian <Tex>{"H_{jj} = \\frac{1}{N}\\sum_i \\tilde{x}_{ij}^2"}</Tex>. Sau Z-score,{" "}
              <Tex>{"\\mu_j = 0"}</Tex> và <Tex>{"\\sigma_j = 1"}</Tex> nên mọi cột đều có{" "}
              <Tex>{"H_{jj} = 1"}</Tex>! Khi các đặc trưng ít tương quan, <Tex>{"\\mathbf{H} \\approx \\mathbf{I}"}</Tex>,
              số điều kiện <Tex>{"\\kappa(\\mathbf{H}) = \\lambda_{\\max}/\\lambda_{\\min} \\approx 1"}</Tex>, vector âm
              gradient chỉ thẳng vào tâm cực tiểu <Tex>{"\\mathbf{w}^*"}</Tex>!
            </>
          ),
        },
        {
          question: <>Tại sao trước khi áp dụng Ridge/Lasso Regularization hay PCA, bắt buộc phải chuẩn hóa Z-score?</>,
          answer: (
            <>
              Ridge phạt <Tex>{"\\lambda \\sum w_j^2"}</Tex> bình đẳng lên mọi trọng số. Nếu đổi đơn vị chiều cao từ mét
              sang milimét (<Tex>{"x_1"}</Tex> tăng 1000 lần), trọng số <Tex>{"w_1"}</Tex> tự thu nhỏ 1000 lần và hoàn toàn
              né được hình phạt <Tex>{"\\lambda w_1^2"}</Tex>! Z-score loại bỏ đơn vị đo để hình phạt điều chuẩn công bằng
              trên mọi đặc trưng.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính tay Z-score trên tập Train và biến đổi 1 mẫu Test mới",
          scenario: (
            <>
              Cho 4 căn hộ trong tập Train có diện tích <Tex>{"x = [50,\\, 70,\\, 90,\\, 110]"}</Tex> m². Hãy chuẩn hóa tập
              Train và tính giá trị chuẩn hóa cho căn hộ Test mới rộng <Tex>{"x_{\\text{test}} = 100"}</Tex> m².
            </>
          ),
          steps: [
            <>Trung bình tập Train: <Tex>{"\\mu = \\frac{50 + 70 + 90 + 110}{4} = 80"}</Tex> m².</>,
            <>Phương sai tập Train: <Tex>{"\\sigma^2 = \\frac{(-30)^2 + (-10)^2 + 10^2 + 30^2}{4} = \\frac{2000}{4} = 500 \\implies \\sigma = \\sqrt{500} \\approx 22.36"}</Tex> m².</>,
            <>Tập Train sau chuẩn hóa: <Tex>{"\\tilde{x} \\approx [-1.34,\\, -0.45,\\, +0.45,\\, +1.34]"}</Tex>.</>,
            <>Áp đúng <Tex>{"(\\mu, \\sigma)"}</Tex> của Train cho mẫu Test: <Tex>{"\\tilde{x}_{\\text{test}} = \\frac{100 - 80}{22.36} \\approx +0.894"}</Tex>.</>,
          ],
          result: (
            <>
              Căn hộ Test 100 m² mang giá trị chuẩn hóa <strong>+0.894</strong> (cao hơn trung bình tập Train 0.894 độ lệch
              chuẩn).
            </>
          ),
        },
        {
          title: "So sánh tỷ số bước nhảy tối đa của Gradient Descent trước và sau Z-score",
          scenario: (
            <>
              Giả sử hai đặc trưng độc lập có phương sai <Tex>{"\\sigma_1^2 = 2500"}</Tex> và{" "}
              <Tex>{"\\sigma_2^2 = 1"}</Tex>. Cần bao nhiêu bước GD để giảm sai số theo cả hai hướng đi 99%?
            </>
          ),
          steps: [
            <>Trước Z-score: Số điều kiện <Tex>{"\\kappa = \\frac{2500}{1} = 2500"}</Tex>. Với learning rate ổn định tối ưu <Tex>{"\\eta = \\frac{2}{\\lambda_{\\max} + \\lambda_{\\min}}"}</Tex>, hệ số co mỗi bước là <Tex>{"\\frac{\\kappa - 1}{\\kappa + 1} = \\frac{2499}{2501} \\approx 0.9992"}</Tex>, cần tới <Tex>{"\\approx 5{,}750"}</Tex> bước!</>,
            <>Sau Z-score: <Tex>{"\\tilde{\\sigma}_1^2 = \\tilde{\\sigma}_2^2 = 1 \\implies \\kappa = 1"}</Tex>. Với <Tex>{"\\eta = 1"}</Tex>, hệ số co bằng <Tex>{"0"}</Tex> — hội tụ chỉ trong <strong>1 bước duy nhất</strong>!</>,
          ],
          result: (
            <>
              Chỉ một phép trừ <Tex>{"\\mu"}</Tex> và chia <Tex>{"\\sigma"}</Tex> giúp cắt giảm từ{" "}
              <strong>5,750 bước xuống 1 bước</strong> trên mô hình cầu lý tưởng!
            </>
          ),
        },
      ],
    },
    {
      title: "Co giãn Min–Max (Min–Max Scaling)",
      caption: "Ánh xạ bảo toàn thứ tự toàn bộ khoảng giá trị vào đoạn cố định [0, 1]",
      tex: "\\tok{xScaled}{\\tilde{x}_j} = \\frac{\\tok{xRaw}{x_j} - \\tok{xmin}{x_{j,\\min}}}{\\tok{xmax}{x_{j,\\max}} - \\tok{xmin}{x_{j,\\min}}}",
      tokens,
      why: [
        {
          question: <>Khi nào nên chọn Min–Max Scaling thay vì Z-score, và nhược điểm chí mạng của Min–Max là gì?</>,
          answer: (
            <>
              Min–Max rất hữu ích khi đặc trưng có <strong>biên độ vật lý cố định</strong> (như cường độ điểm ảnh RGB từ{" "}
              <Tex>{"0\\text{–}255"}</Tex> chia <Tex>{"255"}</Tex> về <Tex>{"[0, 1]"}</Tex>) hoặc cần giữ tính thưa không
              âm. Tuy nhiên, nếu dữ liệu có <strong>1 điểm ngoại lai (outlier)</strong> cực lớn, <Tex>{"x_{\\max}"}</Tex> bị
              kéo vọt lên làm 99% điểm bình thường bị ép bẹp dúm sát số 0!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Chuẩn hóa điểm ảnh xám 8-bit và thang điểm đánh giá",
          scenario: (
            <>
              Đưa giá trị pixel <Tex>{"p = 192"}</Tex> (trên thang <Tex>{"[0, 255]"}</Tex>) về đoạn <Tex>{"[0, 1]"}</Tex>{" "}
              và về đoạn đối xứng <Tex>{"[-1, 1]"}</Tex> (chuẩn đầu vào của mạng sinh ảnh GAN/Diffusion).
            </>
          ),
          steps: [
            <>Về đoạn <Tex>{"[0, 1]"}</Tex>: <Tex>{"\\tilde{p}_{[0,1]} = \\frac{192 - 0}{255 - 0} \\approx 0.753"}</Tex>.</>,
            <>Chuyển tiếp sang <Tex>{"[-1, 1]"}</Tex> theo công thức <Tex>{"2\\tilde{p}_{[0,1]} - 1"}</Tex>: <Tex>{"2(0.753) - 1 = +0.506"}</Tex>.</>,
          ],
          result: (
            <>
              Điểm ảnh 192 tương ứng với <strong>0.753</strong> trên <Tex>{"[0, 1]"}</Tex> và <strong>+0.506</strong> trên{" "}
              <Tex>{"[-1, 1]"}</Tex>.
            </>
          ),
        },
        {
          title: "Hiện tượng 'ép dẹp' của Min–Max khi dính 1 điểm ngoại lai",
          scenario: (
            <>
              Xét 5 mức lương (triệu đồng): <Tex>{"[10,\\, 12,\\, 15,\\, 18,\\, 510]"}</Tex> (số 510 là lương CEO hoặc nhập
              thừa số 0). Hãy tính Min–Max cho 4 nhân viên đầu!
            </>
          ),
          steps: [
            <>Ta có <Tex>{"x_{\\min} = 10,\\; x_{\\max} = 510 \\implies x_{\\max} - x_{\\min} = 500"}</Tex>.</>,
            <>Áp dụng công thức: <Tex>{"\\tilde{x} = [0,\\; 0.004,\\; 0.010,\\; 0.016,\\; 1.000]"}</Tex>.</>,
          ],
          result: (
            <>
              Bốn nhân viên chênh nhau gần gấp đôi lương nhưng sau Min–Max bị ép nằm gọn trong đoạn siêu hẹp{" "}
              <strong>[0, 0.016]</strong> — trường hợp này cần dùng <strong>Robust Scaler (theo trung vị &amp; IQR)</strong>{" "}
              hoặc lấy <Tex>{"\\log(x)"}</Tex> trước!
            </>
          ),
        },
      ],
    },
    {
      title: "Biểu diễn đặc trưng văn bản TF–IDF",
      caption: "Tôn vinh từ khóa mang thông tin phân biệt cao và tự động triệt tiêu hư từ xuất hiện tràn lan",
      tex: "\\tok{tfidf}{\\operatorname{tfidf}(t, d, \\mathcal{D})} = \\tok{tf}{\\frac{f_{t,d}}{\\sum_{t' \\in d} f_{t',d}}} \\cdot \\ln\\!\\left(\\frac{\\tok{Ndoc}{N}}{\\tok{dft}{\\operatorname{df}(t)}}\\right)",
      tokens,
      why: [
        {
          question: <>Tại sao chỉ đếm số lần từ xuất hiện (Bag-of-Words / TF thuần túy) lại thất bại khi tìm kiếm văn bản?</>,
          answer: (
            <>
              Trong tiếng Việt, các hư từ như <em>“là”, “của”, “và”, “những”</em> xuất hiện hàng chục lần trong mọi văn bản
              nên luôn chiếm tần suất TF cao nhất, lấn át các từ khóa chuyên ngành như <em>“lượng_tử”</em> hay{" "}
              <em>“kháng_sinh”</em>! Thừa số <Tex>{"\\ln(N / \\operatorname{df}(t))"}</Tex> bằng <Tex>{"\\ln(1) = 0"}</Tex>{" "}
              với từ xuất hiện ở mọi bài, tự động lọc sạch nhiễu mà không cần danh sách từ dừng thủ công.
            </>
          ),
        },
        {
          question: <>Tại sao IDF lại lấy hàm <Tex>{"\\ln(N / \\operatorname{df}(t))"}</Tex> chứ không dùng tỉ số thẳng <Tex>{"N / \\operatorname{df}(t)"}</Tex>?</>,
          answer: (
            <>
              Trong kho <Tex>{"N = 1{,}000{,}000"}</Tex> bài báo, một từ gõ sai chính tả chỉ xuất hiện ở{" "}
              <Tex>{"\\operatorname{df} = 1"}</Tex> bài sẽ có tỉ số thẳng <Tex>{"N/\\operatorname{df} = 10^6"}</Tex>, lớn
              gấp vạn lần một từ chuyên ngành xuất hiện ở <Tex>{"100"}</Tex> bài! Hàm logarit nén thang đo (theo lý thuyết
              thông tin Shannon <Tex>{"-\\log P(t)"}</Tex>): <Tex>{"\\ln(10^6) \\approx 13.8"}</Tex> so với{" "}
              <Tex>{"\\ln(10^4) \\approx 9.2"}</Tex>, giữ trọng số cân đối và mượt mà.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "So sánh TF–IDF của hư từ 'là' và từ khóa 'gradient'",
          scenario: (
            <>
              Trong kho <Tex>{"N = 1{,}000"}</Tex> bài viết, bài <Tex>{"d"}</Tex> dài 100 từ có từ <code>&quot;là&quot;</code>{" "}
              lặp 8 lần (xuất hiện ở toàn bộ <Tex>{"1{,}000"}</Tex> bài) và từ <code>&quot;gradient&quot;</code> lặp 3 lần
              (chỉ xuất hiện ở <Tex>{"10"}</Tex> bài). Tính TF–IDF của hai từ!
            </>
          ),
          steps: [
            <>Với từ <code>&quot;là&quot;</code>: <Tex>{"\\operatorname{tf} = \\frac{8}{100} = 0.08"}</Tex>, nhưng <Tex>{"\\operatorname{idf} = \\ln\\frac{1000}{1000} = \\ln 1 = 0 \\implies \\operatorname{tfidf} = 0"}</Tex>.</>,
            <>Với từ <code>&quot;gradient&quot;</code>: <Tex>{"\\operatorname{tf} = \\frac{3}{100} = 0.03"}</Tex>, <Tex>{"\\operatorname{idf} = \\ln\\frac{1000}{10} = \\ln 100 \\approx 4.605"}</Tex>.</>,
            <>Nhân lại: <Tex>{"\\operatorname{tfidf}(\\text{gradient}, d) = 0.03 \\times 4.605 \\approx 0.138"}</Tex>.</>,
          ],
          result: (
            <>
              Dù xuất hiện ít lần hơn trong bài, <code>&quot;gradient&quot;</code> đạt trọng số <strong>0.138</strong> trong
              khi hư từ <code>&quot;là&quot;</code> bị triệt tiêu về đúng <strong>0</strong>!
            </>
          ),
        },
        {
          title: "Biến thể làm trơn IDF trong thư viện scikit-learn để tránh chia cho 0",
          scenario: (
            <>
              Khi gặp từ mới trong tập kiểm thử có <Tex>{"\\operatorname{df}(t) = 0"}</Tex> hoặc từ phổ biến có{" "}
              <Tex>{"\\operatorname{df}(t) = N = 4"}</Tex>, công thức mặc định của <code>TfidfTransformer</code>{" "}
              <Tex>{"\\operatorname{idf}(t) = \\ln\\frac{1 + N}{1 + \\operatorname{df}(t)} + 1"}</Tex> cho giá trị bao
              nhiêu?
            </>
          ),
          steps: [
            <>Khi <Tex>{"\\operatorname{df}(t) = 0"}</Tex> (từ chưa từng gặp): <Tex>{"\\operatorname{idf} = \\ln\\frac{5}{1} + 1 \\approx 1.609 + 1 = 2.609"}</Tex> (không bị lỗi chia 0!).</>,
            <>Khi <Tex>{"\\operatorname{df}(t) = 4 = N"}</Tex> (xuất hiện ở mọi văn bản): <Tex>{"\\operatorname{idf} = \\ln\\frac{5}{5} + 1 = 1.0"}</Tex> (giữ lại một lượng nhỏ tần suất TF thay vì xóa trắng hoàn toàn).</>,
          ],
          result: (
            <>
              Biến thể làm trơn cho <Tex>{"\\operatorname{idf} \\in [1.0,\\, 2.609]"}</Tex>, đảm bảo an toàn số học tuyệt
              đối trong sản xuất.
            </>
          ),
        },
      ],
    },
  ],
  lab: <FeatureEngineeringLab />,
  experiments: [
    <>Để mặc định ở chế độ <strong>Chưa chuẩn hóa</strong>: quan sát đám mây bên trái dẹt ngang, còn đồng mức bên phải dẹt dọc như khe vực — quỹ đạo GD màu cam đập qua lại hai vách hơn 30 bước vẫn chưa tới tâm <Tex>{"\\mathbf{w}^*"}</Tex>.</>,
    <>Bấm chuyển sang <strong>Z-score</strong>: ngay lập tức số điều kiện <Tex>{"\\kappa(\\mathbf{H})"}</Tex> sụt từ hơn 100 xuống sát 1, các đường đồng mức nở tròn và GD hội tụ trúng hồng tâm chỉ sau <strong>~7–8 bước</strong>!</>,
    <>Chuyển sang <strong>Min–Max</strong>: đám mây nằm gọn trong ô vuông <Tex>{"[0, 1]^2"}</Tex>; elip hơi nghiêng chéo (vì dữ liệu chưa trừ trung bình về gốc 0) và hội tụ sau khoảng 13–15 bước.</>,
    <>Quay lại <strong>Chưa chuẩn hóa</strong> và kéo <em>Hệ số bước nhảy</em> lên sát 95%: đường dích dắc mở rộng biên độ suýt văng khỏi thung lũng — minh chứng trực quan vì sao không thể tăng learning rate khi chưa chuẩn hóa!</>,
  ],
  applications: [
    {
      field: "Deep Learning & Kiến trúc Transformer",
      title: "Batch Normalization, LayerNorm & RMSNorm",
      formulaLink: "\\operatorname{LayerNorm}(\\mathbf{h}) = \\boldsymbol{\\gamma} \\odot \\frac{\\mathbf{h} - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} + \\boldsymbol{\\beta}",
      description: "Mọi mô hình ngôn ngữ lớn (GPT, Gemini, Llama) đều nhúng trực tiếp phép chuẩn hóa Z-score ngay giữa từng tầng ẩn (LayerNorm/RMSNorm) để giữ phân phối kích hoạt ổn định xuyên suốt hàng trăm tầng sâu.",
    },
    {
      field: "Tìm kiếm Thông tin & Hệ thống RAG",
      title: "BM25, TF–IDF & Chuẩn hóa L₂ Vector Embedding",
      formulaLink: "\\operatorname{sim}(\\mathbf{q}, \\mathbf{d}) = \\tilde{\\mathbf{q}}^T \\tilde{\\mathbf{d}}, \\quad \\|\\tilde{\\mathbf{q}}\\|_2 = \\|\\tilde{\\mathbf{d}}\\|_2 = 1",
      description: "Các hệ thống Retrieval-Augmented Generation hiện đại kết hợp tìm kiếm từ khóa BM25 (hậu duệ trực tiếp của TF–IDF) với tìm kiếm ngữ nghĩa trên các vector embedding đã chuẩn hóa chuẩn L₂ bằng 1.",
    },
    {
      field: "Tài chính & Dự báo Bất động sản",
      title: "Biến đổi Logarit cho phân phối lệch đuôi dài (Power-law)",
      formulaLink: "\\tilde{x} = \\ln(1 + x)",
      description: "Thu nhập, giá nhà, lượt xem video luôn tuân theo phân phối lệch phải cực mạnh. Lấy logarit ln(1 + x) trước khi chuẩn hóa Z-score giúp kéo các giá trị ngoại lai hàng tỷ về phân phối hình chuông cân đối.",
    },
  ],
  exercises: [
    {
      title: "Chứng minh tính bất biến của Hồi quy tuyến tính (không điều chuẩn) và tính nhạy của KNN với phép co giãn",
      kind: "Bản chất & Chứng minh",
      formulaTex: "d(\\mathbf{x}, \\mathbf{z})^2 = \\sum_{j=1}^d (x_j - z_j)^2",
      sourceNote: "Câu hỏi bản chất Chương Feature Engineering MLCB",
      problem: (
        <>
          Giả sử ta đổi đơn vị đặc trưng thứ nhất từ mét sang centimét (<Tex>{"x'_1 = 100 x_1"}</Tex>, các cột khác giữ
          nguyên). (a) Dự đoán tối ưu <Tex>{"\\hat{y}"}</Tex> của Hồi quy tuyến tính thường (nghiệm đóng không điều chuẩn)
          có thay đổi không? (b) Kết quả láng giềng gần nhất của KNN dùng khoảng cách Euclid có thay đổi không? Giải thích!
        </>
      ),
      hint: <>So sánh <Tex>{"w'_1 x'_1"}</Tex> với <Tex>{"w_1 x_1"}</Tex> trong Hồi quy, và so sánh số hạng <Tex>{"(x'_1 - z'_1)^2"}</Tex> trong khoảng cách Euclid.</>,
      solutionSteps: [
        <>(a) Với Hồi quy tuyến tính không điều chuẩn: nếu <Tex>{"\\mathbf{w}^* = [w_0^*, w_1^*, \\dots, w_d^*]^T"}</Tex> là nghiệm tối ưu cũ, thì đặt <Tex>{"w'^*_1 = w_1^* / 100"}</Tex> sẽ cho <Tex>{"w'^*_1 x'_1 = (w_1^*/100)(100 x_1) = w_1^* x_1"}</Tex> y hệt tại mọi điểm! Vậy dự đoán <Tex>{"\\hat{y}"}</Tex> <strong>không đổi</strong> (tuy nhiên tốc độ hội tụ nếu giải bằng GD sẽ chậm đi tới <Tex>{"100^2 = 10{,}000"}</Tex> lần!).</>,
        <>(b) Với KNN: khoảng cách bình phương mới là <Tex>{"10{,}000(x_1 - z_1)^2 + \\sum_{j=2}^d (x_j - z_j)^2"}</Tex>. Chênh lệch 1 cm ở cột 1 bị phóng đại gấp 10,000 lần, nuốt trọn mọi đặc trưng còn lại ⇒ thứ tự láng giềng gần nhất <strong>thay đổi hoàn toàn</strong>!</>,
      ],
      finalAnswer: (
        <>
          Nghiệm chính xác của Hồi quy tuyến tính thường cho dự đoán <Tex>{"\\hat{y}"}</Tex> không đổi (chỉ làm chậm GD),
          còn KNN (cũng như K-Means, SVM, Ridge) <strong>thay đổi hẳn nghiệm</strong> nếu không chuẩn hóa đặc trưng!
        </>
      ),
    },
    {
      title: "Tính toán chuẩn hóa L₂ và tương đồng Cosine giữa hai văn bản",
      kind: "Tính toán",
      formulaTex: "\\tilde{\\mathbf{x}} = \\frac{\\mathbf{x}}{\\|\\mathbf{x}\\|_2}",
      sourceNote: "Bài tập chuẩn hóa túi từ Bag-of-Words",
      problem: (
        <>
          Trên từ điển 3 từ <code>[AI, bóng_đá, cổ_phiếu]</code>, ba bài báo có vector đếm từ:{" "}
          <Tex>{"\\mathbf{d}_1 = [3, 4, 0]^T"}</Tex> (tin ngắn), <Tex>{"\\mathbf{d}_2 = [6, 8, 0]^T"}</Tex> (bài phân tích
          dài gấp đôi <Tex>{"\\mathbf{d}_1"}</Tex> cùng chủ đề), và <Tex>{"\\mathbf{d}_3 = [3, 0, 4]^T"}</Tex> (chủ đề
          khác). Hãy tính khoảng cách Euclid giữa <Tex>{"(\\mathbf{d}_1, \\mathbf{d}_2)"}</Tex> và{" "}
          <Tex>{"(\\mathbf{d}_1, \\mathbf{d}_3)"}</Tex> <strong>trước</strong> và <strong>sau</strong> chuẩn hóa đơn vị{" "}
          <Tex>{"L_2"}</Tex>!
        </>
      ),
      hint: <>Tính <Tex>{"\\|\\mathbf{d}_1\\|_2 = 5,\\; \\|\\mathbf{d}_2\\|_2 = 10,\\; \\|\\mathbf{d}_3\\|_2 = 5"}</Tex>.</>,
      solutionSteps: [
        <><strong>Trước chuẩn hóa:</strong> <Tex>{"\\|\\mathbf{d}_1 - \\mathbf{d}_2\\|_2 = \\sqrt{(3-6)^2 + (4-8)^2 + 0} = 5.0"}</Tex>, còn <Tex>{"\\|\\mathbf{d}_1 - \\mathbf{d}_3\\|_2 = \\sqrt{0 + 4^2 + (-4)^2} = \\sqrt{32} \\approx 5.66"}</Tex> (gần như ngang nhau dù <Tex>{"\\mathbf{d}_1, \\mathbf{d}_2"}</Tex> cùng hệt tỷ lệ chủ đề!).</>,
        <><strong>Chuẩn hóa L₂:</strong> Chia cho độ dài từng vector: <Tex>{"\\tilde{\\mathbf{d}}_1 = [0.6, 0.8, 0]^T"}</Tex>, <Tex>{"\\tilde{\\mathbf{d}}_2 = [0.6, 0.8, 0]^T"}</Tex>, <Tex>{"\\tilde{\\mathbf{d}}_3 = [0.6, 0, 0.8]^T"}</Tex>.</>,
        <><strong>Sau chuẩn hóa:</strong> <Tex>{"\\|\\tilde{\\mathbf{d}}_1 - \\tilde{\\mathbf{d}}_2\\|_2 = 0"}</Tex> (trùng khít!), còn <Tex>{"\\|\\tilde{\\mathbf{d}}_1 - \\tilde{\\mathbf{d}}_3\\|_2 = \\sqrt{0 + 0.8^2 + 0.8^2} = \\sqrt{1.28} \\approx 1.131"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          Sau chuẩn hóa <Tex>{"L_2"}</Tex>, khoảng cách giữa hai bài cùng chủ đề khác độ dài giảm từ{" "}
          <strong>5.0 về đúng 0</strong>, tách biệt hoàn toàn với bài khác chủ đề (<strong>1.131</strong>).
        </>
      ),
    },
    {
      title: "Bẫy Đa cộng tuyến giả (Dummy Variable Trap) khi mã hóa One-Hot",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "x_{\\text{one-hot}, 1} + x_{\\text{one-hot}, 2} + x_{\\text{one-hot}, 3} = 1 = x_0",
      sourceNote: "Tình huống thực tế khi kết hợp One-Hot với cột Bias",
      problem: (
        <>
          Một bảng dữ liệu có cột <em>Mùa</em> gồm 4 giá trị (Xuân, Hạ, Thu, Đông). Kỹ sư mã hóa thành 4 cột One-Hot{" "}
          <Tex>{"[s_1, s_2, s_3, s_4]"}</Tex> rồi ghép thêm cột toàn số 1 của hệ số chặn <Tex>{"w_0"}</Tex> để giải Phương
          trình chuẩn <Tex>{"(\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}})^{-1}\\bar{\\mathbf{X}}^T\\mathbf{y}"}</Tex>. Điều gì
          xảy ra và khắc phục thế nào?
        </>
      ),
      hint: <>Cộng 4 cột <Tex>{"s_1 + s_2 + s_3 + s_4"}</Tex> trên mọi hàng dữ liệu xem bằng bao nhiêu?</>,
      solutionSteps: [
        <>Mỗi mẫu chỉ thuộc đúng 1 trong 4 mùa, nên với mọi hàng <Tex>{"i"}</Tex>: <Tex>{"s_{i1} + s_{i2} + s_{i3} + s_{i4} = 1"}</Tex>, bằng đúng cột đầu tiên của hệ số chặn <Tex>{"w_0"}</Tex>!</>,
        <>Các cột của <Tex>{"\\bar{\\mathbf{X}}"}</Tex> phụ thuộc tuyến tính hoàn hảo <Tex>{"\\implies \\det(\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}}) = 0"}</Tex> (không khả nghịch — gọi là <strong>Dummy Variable Trap</strong>).</>,
        <>Cách xử lý: hoặc bỏ bớt 1 cột tham chiếu (<code>drop=&apos;first&apos;</code>, chỉ giữ 3 cột cho 4 mùa), hoặc dùng điều chuẩn Ridge (<Tex>{"\\lambda > 0"}</Tex> tự động phá suy biến).</>,
      ],
      finalAnswer: (
        <>
          Tổng 4 cột One-Hot trùng khít cột Bias toàn số 1 gây suy biến ma trận; cần{" "}
          <strong>bỏ 1 cột tham chiếu (giữ C − 1 cột)</strong> hoặc dùng <strong>Ridge Regularization</strong>.
        </>
      ),
    },
  ],
  takeaways: [
    <>Đặc trưng lệch thang đo biến hàm mất mát thành hẻm núi hẹp số điều kiện lớn (<Tex>{"\\kappa \\gg 1"}</Tex>), làm Gradient Descent dích dắc chậm chạp và bóp méo khoảng cách Euclid.</>,
    <>Chuẩn hóa Z-score (<Tex>{"\\mu = 0, \\sigma = 1"}</Tex>) xoay tròn bề mặt mất mát để hội tụ nhanh và đảm bảo công bằng cho điều chuẩn Ridge/Lasso.</>,
    <>Biến phân loại không thứ tự phải mã hóa One-Hot; văn bản dùng TF–IDF kết hợp chuẩn hóa đơn vị <Tex>{"L_2"}</Tex> để lọc hư từ và khử ảnh hưởng độ dài bài viết.</>,
    <>Mọi thống kê chuẩn hóa (<Tex>{"\\mu, \\sigma, x_{\\min}, x_{\\max}, \\operatorname{idf}"}</Tex>) bắt buộc chỉ được tính trên tập Train rồi áp cố định sang Validation/Test.</>,
  ],
};

export default function FeatureEngineeringLesson() {
  return <CompleteLesson data={data} />;
}
