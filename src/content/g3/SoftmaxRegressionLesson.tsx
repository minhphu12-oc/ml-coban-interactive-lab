"use client";

import { useEffect, useMemo, useReducer } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  categoricalCrossEntropy,
  makeSoftmax3ClassDataset,
  softmax,
  softmaxLoss,
  softmaxPredictProbs,
  softmaxRegressionStep,
  type Softmax2DSample,
} from "@/lib/ml/g3";
import type { Matrix } from "@/lib/ml/matrix";
import { fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const CLASS_COLORS_4 = [ACCENT, CORAL, GREEN, PURPLE];
const CLASS_NAMES_4 = ["Lớp 1 (Mèo)", "Lớp 2 (Chó)", "Lớp 3 (Chim)", "Lớp 4 (Cá)"];
const CLASS_COLORS_3 = [ACCENT, CORAL, GREEN];

const tokens: Record<string, TokenInfo> = {
  ai: {
    label: "Xác suất sau Softmax aᵢ ∈ (0, 1)",
    desc: "Phân phối xác suất chuẩn hóa: mọi aᵢ > 0 và tổng ∑ aᵢ = 1.",
    live: "probs",
    color: ACCENT,
  },
  zi: {
    label: "Điểm số chưa chuẩn hóa zᵢ (Logit)",
    desc: "Đầu ra tuyến tính z = Wᵀx có thể âm hoặc dương tùy ý trước khi qua hàm mũ.",
    live: "logits",
    color: INK,
  },
  c: {
    label: "Hằng số dịch chuyển c = max_j z_j",
    desc: "Trừ đi giá trị lớn nhất giúp mọi số mũ ≤ 0, triệt tiêu hoàn toàn nguy cơ tràn số exp(+1000) = Infinity!",
    live: "maxC",
    color: AMBER,
  },
  tau: {
    label: "Nhiệt độ Softmax τ (Temperature)",
    desc: "τ → 0 ép phân phối nhọn về one-hot (argmax); τ lớn san phẳng phân phối về đồng đều 1/C.",
    live: "tau",
    color: PURPLE,
  },
  loss: {
    label: "Multi-class Cross-Entropy J(W)",
    desc: "Trung bình −log(a_{n, y_n}): chỉ nhìn vào xác suất mà mô hình gán cho đúng lớp thật y_n.",
    live: "loss",
    color: CORAL,
  },
  N: {
    label: "Số lượng mẫu N",
    desc: "Tổng số điểm dữ liệu trong tập huấn luyện.",
    live: "N",
    color: INK,
  },
  ync: {
    label: "Mã hóa One-hot y_{n,c} ∈ {0, 1}",
    desc: "Vector chỉ có đúng một số 1 tại vị trí lớp thật của mẫu n, các vị trí còn lại bằng 0.",
    live: "targetOneHot",
    color: GREEN,
  },
  anc: {
    label: "Xác suất dự đoán lớp c của mẫu n",
    desc: "Phần tử (c, n) trong ma trận xác suất dự đoán A.",
    live: "probs",
    color: ACCENT,
  },
  gradW: {
    label: "Ma trận Gradient ∇_W J",
    desc: "Có cùng kích thước (d+1) × C với ma trận trọng số W.",
    live: "gradNorm",
    color: CORAL,
  },
  X: {
    label: "Ma trận dữ liệu cột X ∈ ℝ^{(d+1)×N}",
    desc: "Theo ký hiệu sách MLCB, mỗi cột là một mẫu mở rộng x̄_n.",
    color: INK,
  },
  A: {
    label: "Ma trận xác suất dự đoán A ∈ ℝ^{C×N}",
    desc: "Cột thứ n chứa phân phối Softmax a_n của mẫu thứ n.",
    color: ACCENT,
  },
  Y: {
    label: "Ma trận nhãn One-hot Y ∈ ℝ^{C×N}",
    desc: "Hiệu (A − Y) đo độ lệch xác suất trực tiếp trên từng lớp của từng mẫu.",
    color: GREEN,
  },
};

/* ---------------- Lab State ---------------- */

type TabMode = "bars" | "boundary";

type SoftState = {
  tab: TabMode;
  logits: [number, number, number, number];
  shiftOffset: number;
  tau: number;
  targetIdx: number;
  // Tab 2: 3-class 2D classifier
  seed: number;
  samples: Softmax2DSample[];
  W: Matrix; // 3 x 3: row 0 bias, row 1 x1, row 2 x2; cols 0..2 classes
  eta: number;
  steps: number;
  playing: boolean;
};

type SoftAction =
  | { type: "tab"; t: TabMode }
  | { type: "logit"; idx: number; v: number }
  | { type: "tau"; v: number }
  | { type: "target"; idx: number }
  | { type: "shiftDemo" }
  | { type: "resetBars" }
  | { type: "eta"; v: number }
  | { type: "step3"; count: number }
  | { type: "play" }
  | { type: "pause" }
  | { type: "newData" }
  | { type: "resetW" };

const INIT_W3: Matrix = [
  [0.05, -0.05, 0.0],
  [-0.35, 0.25, 0.1],
  [0.2, 0.15, -0.35],
];

function initSoftState(): SoftState {
  return {
    tab: "bars",
    logits: [2.4, 1.1, -0.3, 0.5],
    shiftOffset: 0,
    tau: 1.0,
    targetIdx: 0,
    seed: 37,
    samples: makeSoftmax3ClassDataset(37, 16),
    W: INIT_W3.map((r) => [...r]),
    eta: 0.45,
    steps: 0,
    playing: false,
  };
}

function softReducer(s: SoftState, a: SoftAction): SoftState {
  switch (a.type) {
    case "tab":
      return { ...s, tab: a.t, playing: false };
    case "logit": {
      const next: [number, number, number, number] = [...s.logits];
      next[a.idx] = a.v;
      return { ...s, logits: next };
    }
    case "tau":
      return { ...s, tau: a.v };
    case "target":
      return { ...s, targetIdx: a.idx };
    case "shiftDemo":
      return { ...s, shiftOffset: s.shiftOffset === 0 ? 800 : 0 };
    case "resetBars":
      return { ...s, logits: [2.4, 1.1, -0.3, 0.5], shiftOffset: 0, tau: 1.0, targetIdx: 0 };
    case "eta":
      return { ...s, eta: a.v };
    case "play":
      return { ...s, playing: true };
    case "pause":
      return { ...s, playing: false };
    case "resetW":
      return { ...s, W: INIT_W3.map((r) => [...r]), steps: 0, playing: false };
    case "newData": {
      const nextSeed = s.seed + 23;
      return {
        ...s,
        seed: nextSeed,
        samples: makeSoftmax3ClassDataset(nextSeed, 16),
        W: INIT_W3.map((r) => [...r]),
        steps: 0,
        playing: false,
      };
    }
    case "step3": {
      const X = s.samples.map((d) => [d.x1, d.x2]);
      const y = s.samples.map((d) => d.y);
      let curW = s.W;
      let gNorm = 0;
      for (let k = 0; k < a.count; k++) {
        const res = softmaxRegressionStep(X, y, curW, s.eta, 0.002);
        curW = res.W;
        gNorm = Math.sqrt(res.gradW.flat().reduce((acc, v) => acc + v * v, 0));
      }
      const nextSteps = s.steps + a.count;
      return {
        ...s,
        W: curW,
        steps: nextSteps,
        playing: s.playing && gNorm > 0.004 && nextSteps < 450,
      };
    }
  }
}

const W_SVG = 640;
const H_SVG = 400;

function SoftmaxLab() {
  const [s, dispatch] = useReducer(softReducer, undefined, initSoftState);
  const store = useLiveStore();
  const active = useActiveToken();

  useEffect(() => {
    if (!s.playing || s.tab !== "boundary") return;
    const id = setInterval(() => dispatch({ type: "step3", count: 2 }), 65);
    return () => clearInterval(id);
  }, [s.playing, s.tab]);

  const effectiveLogits = useMemo(
    () => s.logits.map((z) => z + s.shiftOffset),
    [s.logits, s.shiftOffset],
  );
  const maxC = useMemo(() => Math.max(...effectiveLogits), [effectiveLogits]);
  const probs4 = useMemo(() => softmax(effectiveLogits, s.tau), [effectiveLogits, s.tau]);
  const singleCE = useMemo(
    () => categoricalCrossEntropy(probs4, s.targetIdx),
    [probs4, s.targetIdx],
  );
  const entropy = useMemo(
    () => -probs4.reduce((acc, p) => acc + (p > 1e-12 ? p * Math.log(p) : 0), 0),
    [probs4],
  );

  const metrics3 = useMemo(() => {
    const X = s.samples.map((d) => [d.x1, d.x2]);
    const y = s.samples.map((d) => d.y);
    const probs = softmaxPredictProbs(X, s.W, 1);
    const loss = softmaxLoss(X, y, s.W, 0.002);
    const step0 = softmaxRegressionStep(X, y, s.W, 0, 0.002);
    const gNorm = Math.sqrt(step0.gradW.flat().reduce((acc, v) => acc + v * v, 0));
    let correct = 0;
    for (let i = 0; i < s.samples.length; i++) {
      let arg = 0;
      if (probs[i][1] > probs[i][arg]) arg = 1;
      if (probs[i][2] > probs[i][arg]) arg = 2;
      if (arg === s.samples[i].y) correct++;
    }
    return {
      loss,
      acc: correct / Math.max(s.samples.length, 1),
      gNorm,
    };
  }, [s.samples, s.W]);

  useEffect(() => {
    const oneHot = [0, 1, 2, 3].map((i) => (i === s.targetIdx ? "1" : "0")).join(", ");
    store.setValues({
      logits: `[${effectiveLogits.map((z) => fmt(z, 1)).join(", ")}]`,
      maxC: fmt(maxC, 2),
      tau: fmt(s.tau, 2),
      probs: `[${probs4.map((p) => fmt(p, 2)).join(", ")}]`,
      targetOneHot: `[${oneHot}]`,
      loss: s.tab === "bars" ? fmt(singleCE, 3) : fmt(metrics3.loss, 3),
      N: s.tab === "bars" ? "1" : String(s.samples.length),
      gradNorm: `‖∇W‖ = ${fmt(metrics3.gNorm, 3)}`,
    });
  });

  return (
    <LabShell
      title="Softmax Ổn định Số học, Nhiệt độ τ & Ranh giới 3 Lớp"
      hint={
        s.tab === "bars"
          ? "Click vào cột xác suất bất kỳ để chọn lớp thật y và xem Cross-Entropy −log(a_y)"
          : "Ba đường phân cách tuyến tính cắt nhau đồng quy tại đúng một điểm cân bằng xác suất (1/3, 1/3, 1/3)"
      }
      badge={
        s.tab === "bars" ? (
          <span className="rounded-full bg-paper-2 px-2.5 py-0.5 font-mono text-[11px] text-ink-2">
            c = max z = {fmt(maxC, 1)}
          </span>
        ) : (
          <span className="rounded-full bg-green/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-green">
            Acc: {(metrics3.acc * 100).toFixed(0)}%
          </span>
        )
      }
      toolbar={
        s.tab === "bars" ? (
          <>
            <LabButton
              variant={s.shiftOffset > 0 ? "primary" : "ghost"}
              onClick={() => dispatch({ type: "shiftDemo" })}
            >
              {s.shiftOffset > 0 ? "✓ Đang cộng +800 (Bất biến!)" : "+800 vào mọi zᵢ"}
            </LabButton>
            <LabButton onClick={() => dispatch({ type: "resetBars" })}>↺ Đặt lại</LabButton>
          </>
        ) : (
          <>
            {s.playing ? (
              <LabButton variant="primary" onClick={() => dispatch({ type: "pause" })}>
                ❚❚ Tạm dừng
              </LabButton>
            ) : (
              <LabButton variant="primary" onClick={() => dispatch({ type: "play" })}>
                ▶ Huấn luyện GD
              </LabButton>
            )}
            <LabButton onClick={() => dispatch({ type: "step3", count: 5 })}>+5 bước</LabButton>
            <LabButton onClick={() => dispatch({ type: "newData" })}>↻ Dữ liệu mới</LabButton>
            <LabButton onClick={() => dispatch({ type: "resetW" })}>↺ Đặt lại</LabButton>
          </>
        )
      }
      controls={
        <>
          <Segmented
            value={s.tab}
            onChange={(t) => dispatch({ type: "tab", t })}
            options={[
              { value: "bars", label: "Biểu đồ Softmax & τ" },
              { value: "boundary", label: "Ranh giới 3 Lớp 2D" },
            ]}
          />

          {s.tab === "bars" ? (
            <>
              {[0, 1, 2, 3].map((idx) => (
                <Slider
                  key={idx}
                  label={`Logit lớp ${idx + 1}`}
                  tex={`z_${idx + 1}`}
                  tok="zi"
                  value={s.logits[idx]}
                  min={-4}
                  max={5}
                  step={0.1}
                  format={(v) => fmt(v + s.shiftOffset, 1)}
                  onChange={(v) => dispatch({ type: "logit", idx, v })}
                />
              ))}
              <Slider
                label="Nhiệt độ (Temperature)"
                tex="\tau"
                tok="tau"
                value={s.tau}
                min={0.2}
                max={3.0}
                step={0.05}
                format={(v) => v.toFixed(2)}
                onChange={(v) => dispatch({ type: "tau", v })}
              />
            </>
          ) : (
            <>
              <div className="rounded-xl border border-line bg-paper/70 px-3 py-2.5 text-[12px] leading-relaxed text-ink-2">
                Ma trận trọng số <Tex>{"\\mathbf{W} \\in \\mathbb{R}^{3 \\times 3}"}</Tex> học đồng thời 3 lớp bằng{" "}
                <strong>Softmax + Cross-Entropy</strong>, xóa bỏ hoàn toàn vùng mù hòa phiếu của OvR/OvO!
              </div>
              <Slider
                label="Tốc độ học GD"
                tex="\eta"
                value={s.eta}
                min={0.05}
                max={1.2}
                step={0.05}
                onChange={(v) => dispatch({ type: "eta", v })}
              />
            </>
          )}
        </>
      }
      stats={
        s.tab === "bars"
          ? [
              { label: "Dịch đỉnh c = max zⱼ", value: fmt(maxC, 2), tok: "c", color: AMBER },
              { label: "Nhiệt độ τ", value: fmt(s.tau, 2), tok: "tau", color: PURPLE },
              {
                label: `Lớp thật đang chọn (y=${s.targetIdx + 1})`,
                value: `${(probs4[s.targetIdx] * 100).toFixed(1)}%`,
                tok: "ai",
                color: CLASS_COLORS_4[s.targetIdx],
              },
              {
                label: "Cross-Entropy −log(a_y)",
                value: fmt(singleCE, 3),
                tok: "loss",
                color: CORAL,
              },
              { label: "Entropy H(a)", value: `${fmt(entropy, 3)} nats` },
            ]
          : [
              { label: "Bước huấn luyện", value: String(s.steps) },
              {
                label: "Cross-Entropy J(W)",
                value: fmt(metrics3.loss, 3),
                tok: "loss",
                color: CORAL,
              },
              {
                label: "Chuẩn Gradient ‖∇W‖",
                value: fmt(metrics3.gNorm, 3),
                tok: "gradW",
                color: CORAL,
              },
              {
                label: "Độ chính xác 3 lớp",
                value: `${(metrics3.acc * 100).toFixed(1)}%`,
                color: GREEN,
              },
            ]
      }
    >
      {s.tab === "bars" ? (
        <SoftmaxBarsSvg
          logits={effectiveLogits}
          maxC={maxC}
          tau={s.tau}
          probs={probs4}
          targetIdx={s.targetIdx}
          active={active}
          onSelectTarget={(idx) => dispatch({ type: "target", idx })}
        />
      ) : (
        <Softmax3ClassSvg W={s.W} samples={s.samples} />
      )}
    </LabShell>
  );
}

/* ---------------- Tab 1 SVG: Animated Softmax Bar Chart + Max-Shift Readout ---------------- */

function SoftmaxBarsSvg({
  logits,
  maxC,
  tau,
  probs,
  targetIdx,
  active,
  onSelectTarget,
}: {
  logits: number[];
  maxC: number;
  tau: number;
  probs: number[];
  targetIdx: number;
  active: string | null;
  onSelectTarget: (i: number) => void;
}) {
  const baseY = 278;
  const maxBarH = 198;
  const colW = 104;
  const gap = 36;
  const startX = (W_SVG - (4 * colW + 3 * gap)) / 2;

  return (
    <svg viewBox={`0 0 ${W_SVG} ${H_SVG}`} className="block w-full select-none">
      {/* Horizontal probability grid lines */}
      {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
        const y = baseY - tick * maxBarH;
        return (
          <g key={tick}>
            <line
              x1={44}
              y1={y}
              x2={W_SVG - 28}
              y2={y}
              stroke="var(--line)"
              strokeDasharray={tick === 0 ? undefined : "3 4"}
            />
            <text
              x={36}
              y={y + 3.5}
              textAnchor="end"
              className="fill-muted font-mono text-[10px]"
            >
              {(tick * 100).toFixed(0)}%
            </text>
          </g>
        );
      })}

      {/* 4 Animated Probability Bars */}
      {probs.map((p, idx) => {
        const x = startX + idx * (colW + gap);
        const h = Math.max(p * maxBarH, 3);
        const y = baseY - h;
        const shifted = logits[idx] - maxC;
        const expVal = Math.exp(shifted / tau);
        const isTarget = idx === targetIdx;
        const color = CLASS_COLORS_4[idx];

        return (
          <g
            key={idx}
            className="cursor-pointer"
            onClick={() => onSelectTarget(idx)}
          >
            {/* Target highlight halo */}
            {isTarget && (
              <rect
                x={x - 6}
                y={baseY - maxBarH - 14}
                width={colW + 12}
                height={maxBarH + 40}
                rx={14}
                fill={color}
                fillOpacity={0.07}
                stroke={color}
                strokeOpacity={0.45}
                strokeDasharray="4 3"
              />
            )}

            {/* Bar */}
            <rect
              x={x}
              y={y}
              width={colW}
              height={h}
              rx={10}
              fill={color}
              fillOpacity={isTarget ? 0.92 : 0.72}
              style={{ transition: "all 0.28s var(--ease-out)" }}
            />

            {/* Percentage readout on top */}
            <text
              x={x + colW / 2}
              y={y - 8}
              textAnchor="middle"
              className="fill-ink font-mono text-[12.5px] font-semibold"
              style={{ transition: "all 0.28s var(--ease-out)" }}
            >
              {(p * 100).toFixed(1)}%
            </text>

            {/* Class name */}
            <text
              x={x + colW / 2}
              y={baseY + 18}
              textAnchor="middle"
              className="fill-ink text-[11.5px] font-medium"
            >
              {CLASS_NAMES_4[idx]}
            </text>

            {isTarget && (
              <text
                x={x + colW / 2}
                y={baseY - maxBarH - 20}
                textAnchor="middle"
                className="fill-green font-mono text-[10px] font-semibold"
              >
                ★ Nhãn thật y = {idx + 1}
              </text>
            )}

            {/* Max-shift numerical readout table row per column */}
            <g transform={`translate(${x + colW / 2}, 322)`}>
              <rect
                x={-colW / 2}
                y={-12}
                width={colW}
                height={58}
                rx={9}
                fill="var(--surface)"
                stroke={active === "c" ? AMBER : "var(--line)"}
                strokeWidth={active === "c" ? 1.6 : 1}
              />
              <text y={3} textAnchor="middle" className="fill-muted font-mono text-[9.8px]">
                z = {fmt(logits[idx], 1)}
              </text>
              <text y={19} textAnchor="middle" className="fill-ink-2 font-mono text-[9.8px]">
                z−c = {fmt(shifted, 1)}
              </text>
              <text y={36} textAnchor="middle" className="fill-accent font-mono text-[9.8px] font-semibold">
                e^((z−c)/τ)={fmt(expVal, 2)}
              </text>
            </g>
          </g>
        );
      })}
    </svg>
  );
}

/* ---------------- Tab 2 SVG: 2D 3-Class Softmax Decision Regions ---------------- */

const X_MIN = -3.0;
const X_MAX = 3.0;
const Y_MIN = -2.4;
const Y_MAX = 2.4;

function pairLine(W: Matrix, a: number, b: number): [[number, number], [number, number]] | null {
  const w0 = W[0][a] - W[0][b];
  const w1 = W[1][a] - W[1][b];
  const w2 = W[2][a] - W[2][b];
  if (Math.hypot(w1, w2) < 1e-6) return null;
  const pts: [number, number][] = [];
  if (Math.abs(w2) > 1e-6) {
    const yl = -(w0 + w1 * X_MIN) / w2;
    if (yl >= Y_MIN && yl <= Y_MAX) pts.push([X_MIN, yl]);
    const yr = -(w0 + w1 * X_MAX) / w2;
    if (yr >= Y_MIN && yr <= Y_MAX) pts.push([X_MAX, yr]);
  }
  if (Math.abs(w1) > 1e-6) {
    const xb = -(w0 + w2 * Y_MIN) / w1;
    if (xb > X_MIN && xb < X_MAX) pts.push([xb, Y_MIN]);
    const xt = -(w0 + w2 * Y_MAX) / w1;
    if (xt > X_MIN && xt < X_MAX) pts.push([xt, Y_MAX]);
  }
  return pts.length >= 2 ? [pts[0], pts[1]] : null;
}

function Softmax3ClassSvg({ W, samples }: { W: Matrix; samples: Softmax2DSample[] }) {
  const sx = (x: number) => ((x - X_MIN) / (X_MAX - X_MIN)) * W_SVG;
  const sy = (y: number) => H_SVG - ((y - Y_MIN) / (Y_MAX - Y_MIN)) * H_SVG;

  const cells = useMemo(() => {
    const cols = 36;
    const rows = 24;
    const cw = W_SVG / cols;
    const ch = H_SVG / rows;
    const out: { x: number; y: number; w: number; h: number; cls: number; conf: number }[] = [];
    for (let r = 0; r < rows; r++) {
      const yVal = Y_MAX - ((r + 0.5) / rows) * (Y_MAX - Y_MIN);
      for (let c = 0; c < cols; c++) {
        const xVal = X_MIN + ((c + 0.5) / cols) * (X_MAX - X_MIN);
        const logits = [
          W[0][0] + W[1][0] * xVal + W[2][0] * yVal,
          W[0][1] + W[1][1] * xVal + W[2][1] * yVal,
          W[0][2] + W[1][2] * xVal + W[2][2] * yVal,
        ];
        const p = softmax(logits, 1);
        let best = 0;
        if (p[1] > p[best]) best = 1;
        if (p[2] > p[best]) best = 2;
        out.push({
          x: c * cw,
          y: r * ch,
          w: cw + 0.6,
          h: ch + 0.6,
          cls: best,
          conf: (p[best] - 1 / 3) / (2 / 3),
        });
      }
    }
    return out;
  }, [W]);

  // Half-ray boundaries only where the pair of classes actually tie for first place!
  const boundaryRays = useMemo(() => {
    const pairs: [number, number][] = [
      [0, 1],
      [1, 2],
      [0, 2],
    ];
    const segs: { x1: number; y1: number; x2: number; y2: number }[] = [];
    for (const [a, b] of pairs) {
      const third = 3 - a - b;
      const full = pairLine(W, a, b);
      if (!full) continue;
      // Sample 80 segments along the line and keep portions where score(a)==score(b) >= score(third)
      const n = 80;
      let prev: [number, number] | null = null;
      for (let i = 0; i <= n; i++) {
        const t = i / n;
        const px = full[0][0] + t * (full[1][0] - full[0][0]);
        const py = full[0][1] + t * (full[1][1] - full[0][1]);
        const sa = W[0][a] + W[1][a] * px + W[2][a] * py;
        const sc = W[0][third] + W[1][third] * px + W[2][third] * py;
        if (sa >= sc - 1e-3) {
          if (prev) {
            segs.push({ x1: sx(prev[0]), y1: sy(prev[1]), x2: sx(px), y2: sy(py) });
          }
          prev = [px, py];
        } else {
          prev = null;
        }
      }
    }
    return segs;
  }, [W]);

  return (
    <svg viewBox={`0 0 ${W_SVG} ${H_SVG}`} className="block w-full select-none">
      {cells.map((c, idx) => (
        <rect
          key={idx}
          x={c.x}
          y={c.y}
          width={c.w}
          height={c.h}
          fill={CLASS_COLORS_3[c.cls]}
          fillOpacity={0.05 + 0.24 * c.conf}
        />
      ))}

      {/* Axes */}
      <line x1={0} y1={sy(0)} x2={W_SVG} y2={sy(0)} stroke="var(--line)" strokeDasharray="3 3" />
      <line x1={sx(0)} y1={0} x2={sx(0)} y2={H_SVG} stroke="var(--line)" strokeDasharray="3 3" />

      {/* Active Voronoi-like 3-class linear boundary rays */}
      {boundaryRays.map((seg, idx) => (
        <line
          key={idx}
          x1={seg.x1}
          y1={seg.y1}
          x2={seg.x2}
          y2={seg.y2}
          stroke="var(--ink)"
          strokeWidth={2.2}
          strokeLinecap="round"
        />
      ))}

      {/* 3-class data points */}
      {samples.map((pt, idx) => (
        <circle
          key={idx}
          cx={sx(pt.x1)}
          cy={sy(pt.x2)}
          r={5.5}
          fill={CLASS_COLORS_3[pt.y]}
          stroke="var(--surface)"
          strokeWidth={2}
        />
      ))}

      <g transform="translate(12, 12)">
        <rect
          width={226}
          height={28}
          rx={14}
          fill="var(--surface)"
          fillOpacity={0.9}
          stroke="var(--line)"
        />
        {[0, 1, 2].map((c) => (
          <g key={c} transform={`translate(${18 + c * 70}, 14)`}>
            <circle r={4.5} fill={CLASS_COLORS_3[c]} />
            <text x={9} y={3.5} className="fill-ink font-mono text-[10px] font-medium">
              Lớp {c + 1}
            </text>
          </g>
        ))}
      </g>
    </svg>
  );
}

/* ---------------- Complete Lesson Data ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Khi bài toán có <Tex>{"C > 2"}</Tex> lớp loại trừ lẫn nhau — từ phân loại 10 chữ số MNIST, 1,000 loài vật
        ImageNet cho đến việc một Mô hình Ngôn ngữ Lớn (LLM) chọn từ tiếp theo trong bộ từ vựng 128,000 token —{" "}
        <strong>Softmax Regression</strong> (còn gọi là <em>Multinomial Logistic Regression</em>) là sự tổng quát hóa tự
        nhiên và chuẩn mực nhất của Hồi quy Logistic.
      </P>
      <P>
        Thay vì huấn luyện rời rạc nhiều bộ phân lớp nhị phân chắp vá (như One-vs-Rest hay One-vs-One), mô hình tính{" "}
        <Tex>{"C"}</Tex> điểm số tuyến tính <Tex>{"z_c = \\mathbf{w}_c^T\\bar{\\mathbf{x}}"}</Tex> (gọi là{" "}
        <strong>logits</strong>), dùng hàm mũ <Tex>{"\\exp(z_c)"}</Tex> để biến mọi số thành dương rồi chia cho tổng để
        thu được phân phối xác suất chuẩn hóa <Tex>{"\\sum_{c=1}^C a_c = 1"}</Tex>.
      </P>
      <Callout title="Tại sao gọi là “Soft-max” (Cực đại mềm)?">
        Hàm <Tex>{"\\arg\\max"}</Tex> cứng trả về vector one-hot <Tex>{"[0, 1, 0, 0]^T"}</Tex> không khả vi nên mạng
        neural không thể học qua đó. Hàm mũ <Tex>{"e^{z_i / \\tau}"}</Tex> phóng đại khoảng cách giữa số lớn nhất và phần
        còn lại một cách <strong>trơn và khả vi hoàn toàn</strong>: điểm cao nhất chiếm phần lớn xác suất, nhưng các lớp
        còn lại vẫn giữ xác suất dương nhỏ để truyền ngược đạo hàm!
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Bất biến Tịnh tiến & Thủ thuật Chống tràn số (Subtract Max)",
      tex: "\\operatorname{softmax}(\\mathbf{z} - c\\mathbf{1}) = \\operatorname{softmax}(\\mathbf{z}), \\qquad c = \\max_j z_j",
      body: "Cộng hoặc trừ cùng một hằng số c vào mọi z_i chỉ nhân tử và mẫu với e^{−c} nên kết quả toán học không đổi. Chọn c = max_j z_j ép mọi số mũ ≤ 0, ngăn chặn tuyệt đối lỗi exp(1000) = Infinity → NaN khi lập trình!",
    },
    {
      title: "Tham số Nhiệt độ τ (Softmax Temperature)",
      tex: "\\tau \\to 0^+ \\implies \\text{one-hot (argmax)}, \\qquad \\tau \\to +\\infty \\implies [1/C, \\dots, 1/C]^T",
      body: "Nhiệt độ τ điều khiển độ sắc nhọn của phân phối xác suất. Trong sinh văn bản ChatGPT/Gemini hoặc Chưng cất tri thức (Knowledge Distillation), hạ thấp τ giúp câu trả lời chắc chắn, nâng cao τ khuyến khích sáng tạo đa dạng.",
    },
    {
      title: "Mã hóa One-hot & Khoảng cách Kullback–Leibler (KL)",
      tex: "D_{\\text{KL}}(\\mathbf{y} \\,\\|\\, \\mathbf{a}) = \\sum_{c=1}^C y_c\\log\\frac{y_c}{a_c} = -\\sum_{c=1}^C y_c\\log a_c = \\text{Cross-Entropy}",
      body: "Vì phân phối đích one-hot y có entropy bằng 0 (0 log 0 = 0, 1 log 1 = 0), việc cực tiểu hóa Cross-Entropy hoàn toàn tương đương với cực tiểu hóa phân kỳ KL kéo phân phối dự đoán a sát về phân phối thật y!",
    },
    {
      title: "Dư thừa Tham số (Overparameterization) & Liên hệ Logistic",
      tex: "C = 2: \\quad P(y=1\\mid\\mathbf{x}) = \\frac{e^{\\mathbf{w}_1^T\\bar{\\mathbf{x}}}}{e^{\\mathbf{w}_0^T\\bar{\\mathbf{x}}} + e^{\\mathbf{w}_1^T\\bar{\\mathbf{x}}}} = \\sigma\\big((\\mathbf{w}_1 - \\mathbf{w}_0)^T\\bar{\\mathbf{x}}\\big)",
      body: "Khi C = 2, Softmax chỉ phụ thuộc vào hiệu w = w₁ − w₀ nên quy gọn chính xác về Sigmoid của Logistic Regression! Cũng vì chỉ hiệu giữa các cột mới quyết định xác suất, L2 Regularization giúp cố định nghiệm duy nhất tại ∑_c w_c = 0.",
    },
  ],

  formulas: [
    {
      title: "Hàm Softmax Ổn định Số học với Nhiệt độ τ",
      caption: "Trừ đi c = max zⱼ trước khi lấy hàm mũ để đảm bảo không bao giờ tràn số",
      tex: "\\tok{ai}{a_i} = \\frac{\\exp\\!\\big((\\tok{zi}{z_i} - \\tok{c}{c}) / \\tok{tau}{\\tau}\\big)}{\\sum_{j=1}^{C} \\exp\\!\\big((z_j - \\tok{c}{c}) / \\tok{tau}{\\tau}\\big)}, \\qquad \\tok{c}{c} = \\max_{1 \\le j \\le C} z_j",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao mọi thư viện học sâu thực tế (PyTorch, JAX, NumPy) đều <strong>bắt buộc</strong> trừ đi{" "}
              <Tex>{"c = \\max_j z_j"}</Tex> thay vì viết thẳng <Tex>{"e^{z_i} / \\sum e^{z_j}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Kiểu <code>float64</code> tràn ra <code>Infinity</code> ngay khi <Tex>{"z_i > 709.78"}</Tex> (với{" "}
              <code>float16</code> trên GPU còn tràn ngay từ <Tex>{"z_i > 11.09"}</Tex>!), dẫn tới phép chia vô định{" "}
              <code>Infinity / Infinity = NaN</code> làm hỏng toàn bộ mạng! Khi trừ <Tex>{"c = \\max_j z_j"}</Tex>:
              (1) mọi số mũ <Tex>{"(z_i - c)/\\tau \\le 0"}</Tex> nên <Tex>{"\\exp(\\cdot) \\in (0, 1]"}</Tex> không bao
              giờ tràn trên; và (2) tồn tại ít nhất một phần tử đạt <Tex>{"z_{j^*} - c = 0 \\implies e^0 = 1"}</Tex>, nên
              mẫu số luôn <Tex>{"\\ge 1"}</Tex> — không bao giờ chia cho 0 do tràn dưới (underflow)!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính Softmax an toàn khi các Logit cực lớn [1000, 1001, 999] (Ví dụ sách MLCB)",
          scenario: (
            <>
              Cho vector điểm số <Tex>{"\\mathbf{z} = [1000,\\, 1001,\\, 999]^T"}</Tex> với nhiệt độ chuẩn{" "}
              <Tex>{"\\tau = 1"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tìm cực đại <Tex>{"c = \\max(1000, 1001, 999) = 1001"}</Tex>.
            </>,
            <>
              Trừ <Tex>{"c"}</Tex>: <Tex>{"\\mathbf{z} - c\\mathbf{1} = [-1,\\, 0,\\, -2]^T"}</Tex>.
            </>,
            <>
              Lấy mũ: <Tex>{"[e^{-1},\\, e^0,\\, e^{-2}] \\approx [0.3679,\\, 1.0000,\\, 0.1353]"}</Tex>, tổng mẫu số{" "}
              <Tex>{"S \\approx 1.5032"}</Tex>.
            </>,
            <>
              Chia cho tổng: <Tex>{"\\mathbf{a} \\approx [0.2447,\\, 0.6652,\\, 0.0900]^T"}</Tex>.
            </>,
          ],
          result: (
            <>
              Thay vì nổ <code>NaN</code>, phép dịch <Tex>{"c = 1001"}</Tex> tính mượt mà phân phối{" "}
              <strong>[24.5%, 66.5%, 9.0%]</strong>.
            </>
          ),
        },
        {
          title: "Ảnh hưởng của Nhiệt độ τ lên cùng một bộ Logit [2, 1, 0]",
          scenario: (
            <>
              So sánh phân phối xác suất đầu ra của <Tex>{"\\mathbf{z} = [2, 1, 0]^T"}</Tex> ở nhiệt độ thấp{" "}
              <Tex>{"\\tau = 0.5"}</Tex> và nhiệt độ cao <Tex>{"\\tau = 2.0"}</Tex>.
            </>
          ),
          steps: [
            <>
              Khi <Tex>{"\\tau = 0.5"}</Tex> (lạnh/sắc nhọn): chia cho <Tex>{"0.5"}</Tex> nhân đôi khoảng cách thành{" "}
              <Tex>{"[4, 2, 0]"}</Tex> <Tex>{"\\implies \\mathbf{a} \\approx [0.867,\\, 0.117,\\, 0.016]^T"}</Tex>.
            </>,
            <>
              Khi <Tex>{"\\tau = 2.0"}</Tex> (nóng/phẳng): chia cho <Tex>{"2"}</Tex> thu hẹp thành{" "}
              <Tex>{"[1, 0.5, 0]"}</Tex> <Tex>{"\\implies \\mathbf{a} \\approx [0.506,\\, 0.307,\\, 0.186]^T"}</Tex>.
            </>,
          ],
          result: (
            <>
              Giảm <Tex>{"\\tau"}</Tex> từ <Tex>{"2.0"}</Tex> xuống <Tex>{"0.5"}</Tex> tập trung xác suất đỉnh từ{" "}
              <strong>50.6%</strong> vọt lên <strong>86.7%</strong> mà không làm thay đổi thứ tự xếp hạng các lớp!
            </>
          ),
        },
      ],
    },
    {
      title: "Hàm mất mát Multi-class Cross-Entropy",
      caption: "Vector one-hot y lọc ra duy nhất logarit xác suất của lớp thật y_n",
      tex: "\\tok{loss}{J(\\mathbf{W})} = -\\frac{1}{\\tok{N}{N}}\\sum_{n=1}^{\\tok{N}{N}}\\sum_{c=1}^{C} \\tok{ync}{y_{n,c}}\\log \\tok{anc}{a_{n,c}} = -\\frac{1}{\\tok{N}{N}}\\sum_{n=1}^{\\tok{N}{N}} \\log a_{n,\\,y_n}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao dù chỉ có duy nhất 1 hạng tử <Tex>{"-\\log a_{n,\\,y_n}"}</Tex> khác 0 trong tổng Cross-Entropy,
              việc giảm lỗi ấy vẫn tự động đẩy xác suất tất cả <Tex>{"C - 1"}</Tex> lớp sai đi xuống?
            </>
          ),
          answer: (
            <>
              Bởi vì <Tex>{"a_{n,\\,y_n} = \\frac{e^{z_{y_n}}}{\\sum_{j=1}^C e^{z_j}}"}</Tex> chứa{" "}
              <strong>mọi logit <Tex>{"z_j"}</Tex> ở mẫu số</strong>! Viết tường minh:{" "}
              <Tex>{"-\\log a_{n,\\,y_n} = -z_{y_n} + \\log\\sum_{j=1}^C e^{z_j}"}</Tex>. Để giảm biểu thức này, tối ưu
              hóa buộc phải đồng thời <strong>kéo <Tex>{"z_{y_n}"}</Tex> lên cao</strong> VÀ{" "}
              <strong>ép các <Tex>{"z_j"}</Tex> (<Tex>{"j \\neq y_n"}</Tex>) trong tổng Log-Sum-Exp xuống thấp</strong>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính Cross-Entropy và Perplexity cho dự đoán từ tiếp theo",
          scenario: (
            <>
              Một mô hình ngôn ngữ phân loại 4 từ ứng viên, từ đúng thật là lớp 2 (<Tex>{"\\mathbf{y} = [0, 1, 0, 0]^T"}</Tex>),
              xác suất dự đoán <Tex>{"\\mathbf{a} = [0.10,\\, 0.50,\\, 0.25,\\, 0.15]^T"}</Tex>.
            </>
          ),
          steps: [
            <>
              Nhân từng phần tử với one-hot <Tex>{"\\mathbf{y}"}</Tex> chỉ giữ lại lớp 2:{" "}
              <Tex>{"\\ell = -\\ln(0.50) = \\ln 2 \\approx 0.6931\\text{ nats}"}</Tex>.
            </>,
            <>
              Độ bối rối (Perplexity) được định nghĩa là <Tex>{"\\text{PPL} = e^{\\ell} = e^{\\ln 2} = 2.0"}</Tex> (tương đương
              mức độ phân vân chọn ngẫu nhiên đều giữa đúng 2 phương án).
            </>,
          ],
          result: (
            <>
              Mất mát Cross-Entropy bằng <strong>0.693 nats</strong> (ứng với Perplexity = <strong>2</strong>).
            </>
          ),
        },
        {
          title: "Giá trị kỳ vọng của Cross-Entropy ở bước khởi tạo trọng số bằng 0",
          scenario: (
            <>
              Huấn luyện bộ phân lớp ảnh trên <Tex>{"C = 10"}</Tex> lớp (như CIFAR-10 / MNIST). Ở bước đầu tiên khi trọng
              số khởi tạo rất nhỏ quanh <Tex>{"0"}</Tex>, giá trị <Tex>{"J(\\mathbf{W}_0)"}</Tex> phải xấp xỉ bao nhiêu?
            </>
          ),
          steps: [
            <>
              Khi <Tex>{"\\mathbf{z} \\approx \\mathbf{0}"}</Tex>, Softmax gán xác suất đều{" "}
              <Tex>{"a_c \\approx 1/10 = 0.1"}</Tex> cho mọi lớp.
            </>,
            <>
              Do đó mất mát trung bình ban đầu phải bằng <Tex>{"-\\ln(1/10) = \\ln(10) \\approx 2.3026"}</Tex>.
            </>,
          ],
          result: (
            <>
              Kiểm tra <code>initial_loss ≈ ln(C)</code> (<Tex>{"2.30"}</Tex> cho 10 lớp, <Tex>{"6.91"}</Tex> cho 1000
              lớp) là mẹo kiểm tra lỗi code (sanity check) kinh điển nhất của kỹ sư Deep Learning!
            </>
          ),
        },
      ],
    },
    {
      title: "Ma trận Gradient của Softmax Regression (Bài 13 MLCB)",
      caption: "Cột thứ c của ∇_W J đẩy w_c về phía mẫu thuộc lớp c và đẩy ra xa mẫu lớp khác",
      tex: "\\tok{gradW}{\\nabla_{\\mathbf{W}} J} = \\frac{1}{\\tok{N}{N}}\\,\\tok{X}{\\bar{\\mathbf{X}}}\\big(\\tok{A}{\\mathbf{A}} - \\tok{Y}{\\mathbf{Y}}\\big)^T",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao đạo hàm của tổ hợp phức tạp <em>Softmax + Cross-Entropy</em> theo logit <Tex>{"\\mathbf{z}"}</Tex>{" "}
              lại rút gọn thành hiệu cực kỳ đơn giản <Tex>{"\\mathbf{a} - \\mathbf{y}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Xét một mẫu với <Tex>{"\\ell = -z_{y} + \\ln\\sum_{j=1}^C e^{z_j}"}</Tex>. Lấy đạo hàm riêng theo{" "}
              <Tex>{"z_c"}</Tex>: hạng tử thứ hai luôn cho <Tex>{"\\frac{e^{z_c}}{\\sum_j e^{z_j}} = a_c"}</Tex>; hạng tử
              thứ nhất cho <Tex>{"-1"}</Tex> nếu <Tex>{"c = y"}</Tex> và <Tex>{"0"}</Tex> nếu <Tex>{"c \\neq y"}</Tex>{" "}
              (chính là <Tex>{"-y_c"}</Tex>)! Ghép lại: <Tex>{"\\frac{\\partial \\ell}{\\partial z_c} = a_c - y_c"}</Tex>{" "}
              cho mọi <Tex>{"c = 1..C"}</Tex>, rồi nhân chuỗi với <Tex>{"\\bar{\\mathbf{x}}_n"}</Tex> thu được{" "}
              <Tex>{"\\frac{1}{N}\\bar{\\mathbf{X}}(\\mathbf{A} - \\mathbf{Y})^T"}</Tex>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Kiểm tra khớp chiều ma trận trong công thức ∇_W J = (1/N) X̄ (A − Y)ᵀ",
          scenario: (
            <>
              Cho <Tex>{"N = 100"}</Tex> mẫu, số chiều đặc trưng mở rộng <Tex>{"\\bar{d} = 4"}</Tex>, số lớp{" "}
              <Tex>{"C = 3"}</Tex> (sắp cột theo quy ước sách MLCB).
            </>
          ),
          steps: [
            <>
              Ma trận dữ liệu <Tex>{"\\bar{\\mathbf{X}} \\in \\mathbb{R}^{4 \\times 100}"}</Tex>, trọng số{" "}
              <Tex>{"\\mathbf{W} \\in \\mathbb{R}^{4 \\times 3}"}</Tex> cho <Tex>{"\\mathbf{Z} = \\mathbf{W}^T\\bar{\\mathbf{X}} \\in \\mathbb{R}^{3 \\times 100}"}</Tex>.
            </>,
            <>
              Hai ma trận xác suất và nhãn <Tex>{"\\mathbf{A}, \\mathbf{Y} \\in \\mathbb{R}^{3 \\times 100} \\implies (\\mathbf{A} - \\mathbf{Y})^T \\in \\mathbb{R}^{100 \\times 3}"}</Tex>.
            </>,
            <>
              Nhân ma trận: <Tex>{"(4 \\times 100) \\cdot (100 \\times 3) = (4 \\times 3)"}</Tex> — khớp chính xác kích
              thước của <Tex>{"\\mathbf{W}"}</Tex>!
            </>,
          ],
          result: (
            <>
              Lưu ý nếu lưu dữ liệu theo hàng như NumPy/PyTorch (<Tex>{"\\bar{\\mathbf{X}}_{\\text{row}} \\in \\mathbb{R}^{N \\times \\bar{d}}"}</Tex>,{" "}
              <Tex>{"\\mathbf{A}_{\\text{row}} \\in \\mathbb{R}^{N \\times C}"}</Tex>), công thức viết thành{" "}
              <Tex>{"\\frac{1}{N}\\bar{\\mathbf{X}}_{\\text{row}}^T(\\mathbf{A}_{\\text{row}} - \\mathbf{Y}_{\\text{row}})"}</Tex>.
            </>
          ),
        },
        {
          title: "Trực giác kéo – đẩy trên một mẫu đơn lẻ",
          scenario: (
            <>
              Một mẫu thuộc lớp 1 (<Tex>{"\\mathbf{y} = [1, 0, 0]^T"}</Tex>) có dự đoán hiện tại{" "}
              <Tex>{"\\mathbf{a} = [0.4, 0.5, 0.1]^T"}</Tex>. Xem hướng cập nhật <Tex>{"-\\eta\\nabla_{\\mathbf{w}_c}\\ell"}</Tex>{" "}
              cho từng cột trọng số.
            </>
          ),
          steps: [
            <>
              Sai số <Tex>{"\\mathbf{a} - \\mathbf{y} = [-0.6,\\, +0.5,\\, +0.1]^T"}</Tex>.
            </>,
            <>
              Cột lớp thật 1: <Tex>{"\\mathbf{w}_1 \\leftarrow \\mathbf{w}_1 + 0.6\\eta\\bar{\\mathbf{x}}"}</Tex> (kéo{" "}
              <Tex>{"\\mathbf{w}_1"}</Tex> lại gần <Tex>{"\\bar{\\mathbf{x}}"}</Tex> để tăng tích vô hướng).
            </>,
            <>
              Cột lớp nhầm 2 & 3: <Tex>{"\\mathbf{w}_2 \\leftarrow \\mathbf{w}_2 - 0.5\\eta\\bar{\\mathbf{x}}"}</Tex>,{" "}
              <Tex>{"\\mathbf{w}_3 \\leftarrow \\mathbf{w}_3 - 0.1\\eta\\bar{\\mathbf{x}}"}</Tex> (đẩy ra xa, lớp nào đang
              lấn át mạnh hơn bị đẩy lùi mạnh hơn!).
            </>,
          ],
          result: (
            <>
              Cơ chế cập nhật hoàn toàn giống PLA đa lớp mềm mại có trọng số tỷ lệ với mức độ nhầm lẫn!
            </>
          ),
        },
      ],
    },
  ],

  lab: <SoftmaxLab />,

  experiments: [
    <>
      Trong tab <strong>Biểu đồ Softmax & τ</strong>, bấm nút <strong>+800 vào mọi zᵢ</strong>: quan sát bảng số phía
      dưới tự động nâng <Tex>{"c = \\max z_j"}</Tex> lên thêm 800 khiến hiệu <Tex>{"z_i - c"}</Tex> và toàn bộ 4 cột phần
      trăm giữ nguyên không sai một chữ số thập phân!
    </>,
    <>
      Kéo thanh <strong>Nhiệt độ τ</strong> về sát <Tex>{"0.20"}</Tex> để xem cột cao nhất nuốt trọn ~99% xác suất
      (tiệm cận argmax), rồi kéo lên <Tex>{"3.00"}</Tex> để thấy cả 4 lớp dàn phẳng gần mức 25% và Entropy tăng cao.
    </>,
    <>
      Click lần lượt vào 4 cột để đổi lớp thật <Tex>{"y"}</Tex>: khi click vào lớp có xác suất thấp nhất (Lớp 3), giá
      trị <strong>Cross-Entropy −log(a_y)</strong> lập tức tăng vọt cảnh báo sai lầm nghiêm trọng.
    </>,
    <>
      Chuyển sang tab <strong>Ranh giới 3 Lớp 2D</strong> và bấm <strong>▶ Huấn luyện GD</strong>: xem 3 nửa đường thẳng
      phân cách tự động xoay về vị trí chia đều 3 cụm điểm mà không hề có tam giác mù ở giao điểm trung tâm!
    </>,
  ],

  applications: [
    {
      field: "Mô hình Ngôn ngữ Lớn & Dịch máy",
      title: "Tầng LM Head + Temperature Sampling trong GPT / Gemini",
      formulaLink: "P(w_t \\mid w_{<t}) = \\operatorname{softmax}\\!\\left(\\frac{\\mathbf{W}_{\\text{vocab}}\\mathbf{h}_t}{\\tau}\\right)",
      description:
        "Ở bước cuối cùng của mọi LLM, vector ẩn h_t nhân với ma trận từ vựng kích thước V ≈ 100,000+ rồi đi qua Softmax có nhiệt độ τ để sinh phân phối xác suất cho token kế tiếp.",
    },
    {
      field: "Kiến trúc Transformer",
      title: "Scaled Dot-Product Attention",
      formulaLink: "\\operatorname{Attention}(\\mathbf{Q},\\mathbf{K},\\mathbf{V}) = \\operatorname{softmax}\\!\\left(\\frac{\\mathbf{Q}\\mathbf{K}^T}{\\sqrt{d_k}}\\right)\\mathbf{V}",
      description:
        "Trái tim của Transformer chính là phép Softmax với nhiệt độ τ = √d_k biến ma trận độ tương đồng giữa các từ thành trọng số chú ý mềm có tổng bằng 1.",
    },
    {
      field: "Nén Mô hình (Model Compression)",
      title: "Chưng cất Tri thức (Knowledge Distillation — Hinton et al.)",
      formulaLink: "\\mathcal{L}_{\\text{KD}} = \\tau^2 \\, D_{\\text{KL}}\\big(\\operatorname{softmax}(\\mathbf{z}_T/\\tau) \\,\\|\\, \\operatorname{softmax}(\\mathbf{z}_S/\\tau)\\big)",
      description:
        "Nâng nhiệt độ τ ≈ 4 làm lộ ra 'nhãn mềm' của mô hình Thầy (ví dụ ảnh BMW có 1% giống xe tải, 0.0001% giống cà rốt), giúp mô hình Trò nhỏ gọn học được cấu trúc tương đồng ngữ nghĩa.",
    },
  ],

  exercises: [
    {
      title: "Tính Ma trận Đạo hàm Jacobian của hàm Softmax a = softmax(z)",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\frac{\\partial a_i}{\\partial z_j} = a_i(\\delta_{ij} - a_j)",
      sourceNote: "Bài 13: Softmax Regression — machinelearningcoban.com",
      problem: (
        <>
          Với <Tex>{"a_i = \\frac{e^{z_i}}{\\sum_{k=1}^C e^{z_k}}"}</Tex> (<Tex>{"\\tau = 1"}</Tex>), hãy tính đạo hàm
          riêng <Tex>{"\\frac{\\partial a_i}{\\partial z_j}"}</Tex> trong cả hai trường hợp <Tex>{"i = j"}</Tex> và{" "}
          <Tex>{"i \\neq j"}</Tex>, sau đó viết gọn toàn bộ ma trận Jacobian <Tex>{"\\frac{\\partial \\mathbf{a}}{\\partial \\mathbf{z}}"}</Tex>.
        </>
      ),
      hint: (
        <>
          Áp dụng quy tắc đạo hàm thương <Tex>{"(u/v)' = (u'v - uv')/v^2"}</Tex> với <Tex>{"S = \\sum_k e^{z_k}"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Đặt <Tex>{"S = \\sum_{k=1}^C e^{z_k}"}</Tex>, khi đó <Tex>{"\\frac{\\partial S}{\\partial z_j} = e^{z_j}"}</Tex>.
        </>,
        <>
          <strong>Trường hợp <Tex>{"i = j"}</Tex>:</strong>{" "}
          <Tex>{"\\frac{\\partial a_i}{\\partial z_i} = \\frac{e^{z_i} S - e^{z_i} e^{z_i}}{S^2} = \\frac{e^{z_i}}{S}\\left(1 - \\frac{e^{z_i}}{S}\\right) = a_i(1 - a_i)"}</Tex>.
        </>,
        <>
          <strong>Trường hợp <Tex>{"i \\neq j"}</Tex>:</strong> tử số <Tex>{"e^{z_i}"}</Tex> không phụ thuộc{" "}
          <Tex>{"z_j"}</Tex>, nên <Tex>{"\\frac{\\partial a_i}{\\partial z_j} = \\frac{0 \\cdot S - e^{z_i} e^{z_j}}{S^2} = -a_i a_j"}</Tex>.
        </>,
        <>
          Gộp bằng ký hiệu Kronecker <Tex>{"\\delta_{ij}"}</Tex>:{" "}
          <Tex>{"\\frac{\\partial a_i}{\\partial z_j} = a_i(\\delta_{ij} - a_j)"}</Tex>, hay dạng ma trận{" "}
          <Tex>{"\\mathbf{J}_{\\text{softmax}} = \\operatorname{diag}(\\mathbf{a}) - \\mathbf{a}\\mathbf{a}^T"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\dfrac{\\partial \\mathbf{a}}{\\partial \\mathbf{z}} = \\operatorname{diag}(\\mathbf{a}) - \\mathbf{a}\\mathbf{a}^T"}</Tex>{" "}
          (tăng <Tex>{"z_i"}</Tex> làm tăng <Tex>{"a_i"}</Tex> nhưng đồng thời kéo giảm mọi <Tex>{"a_j"}</Tex> khác!).
        </>
      ),
    },
    {
      title: "Chứng minh hình dạng ranh giới quyết định của Softmax Regression vẫn là tuyến tính",
      kind: "Tính toán",
      formulaTex: "\\arg\\max_c a_c = \\arg\\max_c \\mathbf{w}_c^T\\bar{\\mathbf{x}}",
      sourceNote: "Liên hệ trực tiếp tab Ranh giới 3 Lớp 2D",
      problem: (
        <>
          Mặc dù hàm Softmax chứa hàm mũ phi tuyến <Tex>{"\\exp(\\cdot)"}</Tex>, tại sao các đường ranh giới phân chia 3
          miền quyết định trong Lab 2D lại đều là các nửa đường thẳng phẳng? Viết phương trình đường phân cách giữa lớp{" "}
          <Tex>{"p"}</Tex> và lớp <Tex>{"q"}</Tex>.
        </>
      ),
      hint: (
        <>
          So sánh <Tex>{"a_p \\ge a_q"}</Tex> khi mẫu số dương giống hệt nhau và hàm <Tex>{"\\exp"}</Tex> đồng biến nghiêm ngặt.
        </>
      ),
      solutionSteps: [
        <>
          Mẫu số <Tex>{"\\sum_{j=1}^C e^{z_j} > 0"}</Tex> là chung cho mọi lớp trên cùng một điểm <Tex>{"\\mathbf{x}"}</Tex>.
        </>,
        <>
          Do hàm <Tex>{"\\exp"}</Tex> tăng nghiêm ngặt: <Tex>{"a_p = a_q \\iff e^{z_p} = e^{z_q} \\iff z_p = z_q"}</Tex>.
        </>,
        <>
          Thay <Tex>{"z_c = \\mathbf{w}_c^T\\bar{\\mathbf{x}}"}</Tex> cho ta phương trình siêu phẳng tuyến tính:{" "}
          <Tex>{"(\\mathbf{w}_p - \\mathbf{w}_q)^T\\bar{\\mathbf{x}} = 0"}</Tex> (kèm điều kiện{" "}
          <Tex>{"z_p \\ge z_r"}</Tex> với các lớp <Tex>{"r"}</Tex> còn lại, tạo thành các đa diện lồi Voronoi suy rộng).
        </>,
      ],
      finalAnswer: (
        <>
          Ranh giới giữa hai lớp <Tex>{"p, q"}</Tex> thuộc siêu phẳng tuyến tính{" "}
          <Tex>{"(\\mathbf{w}_p - \\mathbf{w}_q)^T\\bar{\\mathbf{x}} = 0"}</Tex>; muốn có ranh giới cong phải thêm lớp
          ẩn phi tuyến (MLP)!
        </>
      ),
    },
    {
      title: "Bẫy thực hành: Dùng Softmax + Cross-Entropy cho bài toán Đa nhãn (Multi-label)!",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\sum_{c=1}^C a_c = 1 \\;(\\text{Softmax}) \\quad\\neq\\quad a_c = \\sigma(z_c) \\in (0, 1) \\;(\\text{Độc lập})",
      sourceNote: "Phân biệt Multi-class vs Multi-label",
      problem: (
        <>
          Một bài toán gắn thẻ ảnh mà một bức ảnh có thể <em>vừa có Người, vừa có Chó, vừa ở Bãi biển</em> cùng lúc (ví
          dụ <Tex>{"\\mathbf{y} = [1, 1, 1, 0]^T"}</Tex>). Điều gì xảy ra nếu lập trình viên đặt tầng cuối là{" "}
          <strong>Softmax</strong> thay vì <strong>C hàm Sigmoid độc lập</strong>?
        </>
      ),
      hint: (
        <>
          Tổng xác suất của Softmax bị khóa cứng bằng 1, vậy khi cả 3 nhãn đều đúng thì mỗi nhãn tối đa nhận được bao nhiêu?
        </>
      ),
      solutionSteps: [
        <>
          Softmax ép <Tex>{"a_1 + a_2 + a_3 + a_4 = 1"}</Tex>, tức các lớp <strong>cạnh tranh loại trừ lẫn nhau</strong>{" "}
          (tăng xác suất “Chó” bắt buộc làm giảm xác suất “Người”!).
        </>,
        <>
          Trên bức ảnh có cả 3 đối tượng, mô hình giỏi nhất cũng chỉ gán được tối đa{" "}
          <Tex>{"[0.33, 0.33, 0.33, 0]"}</Tex> — nếu ngưỡng phát hiện là <Tex>{"0.5"}</Tex> thì mô hình bỏ sót sạch cả 3!
        </>,
        <>
          Với bài toán <strong>Multi-label</strong> (nhiều nhãn đồng xuất hiện), phải dùng{" "}
          <strong><Tex>{"C"}</Tex> đầu ra Sigmoid độc lập + tổng Binary Cross-Entropy</strong> để mỗi nhãn tự do tiến tới 99%.
        </>,
      ],
      finalAnswer: (
        <>
          Chỉ dùng <strong>Softmax</strong> khi các lớp <strong>loại trừ đôi một</strong> (đúng 1 nhãn đúng); khi một mẫu
          mang nhiều nhãn đồng thời, phải dùng <strong>Sigmoid + BCE độc lập trên từng đầu ra</strong>!
        </>
      ),
    },
  ],

  takeaways: [
    <>
      Softmax biến vector điểm thực <Tex>{"\\mathbf{z} \\in \\mathbb{R}^C"}</Tex> thành phân phối xác suất dương có tổng
      bằng 1; luôn trừ <Tex>{"c = \\max_j z_j"}</Tex> trước khi lấy mũ để chống tràn số.
    </>,
    <>
      Nhiệt độ <Tex>{"\\tau"}</Tex> điều tiết độ tự tin: <Tex>{"\\tau"}</Tex> nhỏ ép phân phối nhọn về argmax,{" "}
      <Tex>{"\\tau"}</Tex> lớn trải đều phân phối.
    </>,
    <>
      Ghép đôi Softmax với Multi-class Cross-Entropy cho ma trận gradient thanh thoát{" "}
      <Tex>{"\\nabla_{\\mathbf{W}} J = \\frac{1}{N}\\bar{\\mathbf{X}}(\\mathbf{A} - \\mathbf{Y})^T"}</Tex>.
    </>,
    <>
      Softmax Regression tạo ra các miền phân lớp đa diện lồi có ranh giới phẳng; để uốn cong ranh giới phân lớp, ta bước
      sang <strong>Multi-layer Perceptron (MLP)</strong> ở chương kế tiếp!
    </>,
  ],
};

export default function SoftmaxRegressionLesson() {
  return <CompleteLesson data={data} />;
}
