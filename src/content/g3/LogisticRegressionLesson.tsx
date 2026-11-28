"use client";

import { useEffect, useMemo, useReducer } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  STUDY_HOURS_1D,
  binaryCrossEntropy,
  logisticPredictProbs,
  logisticRegressionStep,
  makeLogistic2DDataset,
  sigmoid,
  type Logistic2DSample,
} from "@/lib/ml/g3";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  s: {
    label: "Điểm tuyến tính s = wᵀx̄ (Log-odds / Logit)",
    desc: "Tổng trọng số trước khi nén qua hàm Sigmoid; s = 0 ứng với ngưỡng xác suất 0.5.",
    live: "sSample",
    color: PURPLE,
  },
  z: {
    label: "Xác suất dự đoán z = σ(s) ∈ (0, 1)",
    desc: "Ước lượng P(y = 1 | x) sau khi nén qua đường cong chữ S.",
    live: "zSample",
    color: ACCENT,
  },
  loss: {
    label: "Hàm mất mát Binary Cross-Entropy J(w)",
    desc: "Trung bình −[y log z + (1−y) log(1−z)] trên toàn tập huấn luyện; lồi toàn cục theo w.",
    live: "loss",
    color: CORAL,
  },
  N: {
    label: "Kích thước tập mẫu N",
    desc: "Tổng số điểm dữ liệu dùng tính trung bình mất mát và gradient.",
    live: "N",
    color: INK,
  },
  y: {
    label: "Nhãn nhị phân yᵢ ∈ {0, 1}",
    desc: "1 cho lớp dương (Đậu / Xanh) và 0 cho lớp âm (Trượt / Cam).",
    color: GREEN,
  },
  grad: {
    label: "Vector đạo hàm ∇_w J(w)",
    desc: "Tích trung bình giữa sai số xác suất (zᵢ − yᵢ) và đặc trưng x̄ᵢ.",
    live: "grad",
    color: CORAL,
  },
  X: {
    label: "Ma trận đặc trưng mở rộng X̄",
    desc: "Mỗi hàng là [1, x₁, …] giúp tính đồng thời đạo hàm theo cả w₀ và các trọng số đặc trưng.",
    color: INK,
  },
};

/* ---------------- Dual-Mode Logistic Regression Lab ---------------- */

type Mode = "1d" | "2d";

type LogState = {
  mode: Mode;
  eta: number;
  // 1D parameters [w0, w1]
  w1d: [number, number];
  steps1d: number;
  // 2D dataset & parameters [w0, w1, w2]
  seed2d: number;
  data2d: Logistic2DSample[];
  w2d: [number, number, number];
  steps2d: number;
  playing: boolean;
};

type LogAction =
  | { type: "mode"; m: Mode }
  | { type: "eta"; v: number }
  | { type: "w0_1d"; v: number }
  | { type: "w1_1d"; v: number }
  | { type: "step" }
  | { type: "play" }
  | { type: "pause" }
  | { type: "reset" }
  | { type: "new2d" }
  | { type: "add2d"; pt: Logistic2DSample };

const INIT_W1D: [number, number] = [-2.2, 0.85];
const INIT_W2D: [number, number, number] = [0.1, -0.6, 0.9];

function initLogState(): LogState {
  return {
    mode: "1d",
    eta: 0.35,
    w1d: [...INIT_W1D],
    steps1d: 0,
    seed2d: 23,
    data2d: makeLogistic2DDataset(23, 18),
    w2d: [...INIT_W2D],
    steps2d: 0,
    playing: false,
  };
}

function logReducer(s: LogState, a: LogAction): LogState {
  switch (a.type) {
    case "mode":
      return { ...s, mode: a.m, playing: false };
    case "eta":
      return { ...s, eta: a.v };
    case "w0_1d":
      return { ...s, w1d: [a.v, s.w1d[1]], playing: false };
    case "w1_1d":
      return { ...s, w1d: [s.w1d[0], a.v], playing: false };
    case "play":
      return { ...s, playing: true };
    case "pause":
      return { ...s, playing: false };
    case "reset":
      if (s.mode === "1d") {
        return { ...s, w1d: [...INIT_W1D], steps1d: 0, playing: false };
      }
      return { ...s, w2d: [...INIT_W2D], steps2d: 0, playing: false };
    case "new2d": {
      const nextSeed = s.seed2d + 19;
      return {
        ...s,
        seed2d: nextSeed,
        data2d: makeLogistic2DDataset(nextSeed, 18),
        w2d: [...INIT_W2D],
        steps2d: 0,
        playing: false,
      };
    }
    case "add2d":
      return { ...s, data2d: [...s.data2d, a.pt] };
    case "step": {
      if (s.mode === "1d") {
        const X = STUDY_HOURS_1D.map((d) => [d.x]);
        const y = STUDY_HOURS_1D.map((d) => d.y);
        const res = logisticRegressionStep(X, y, s.w1d, s.eta);
        const nextSteps = s.steps1d + 1;
        const gradNorm = Math.hypot(res.grad[0], res.grad[1]);
        return {
          ...s,
          w1d: [clamp(res.w[0], -10, 6), clamp(res.w[1], -4, 5)],
          steps1d: nextSteps,
          playing: s.playing && gradNorm > 0.004 && nextSteps < 400,
        };
      } else {
        const X = s.data2d.map((d) => [d.x1, d.x2]);
        const y = s.data2d.map((d) => d.y);
        const res = logisticRegressionStep(X, y, s.w2d, s.eta, 0.005);
        const nextSteps = s.steps2d + 1;
        const gradNorm = Math.hypot(res.grad[0], res.grad[1], res.grad[2]);
        return {
          ...s,
          w2d: [res.w[0], res.w[1], res.w[2]],
          steps2d: nextSteps,
          playing: s.playing && gradNorm > 0.005 && nextSteps < 400,
        };
      }
    }
  }
}

const W = 640;
const H = 400;

function LogisticDualLab() {
  const [s, dispatch] = useReducer(logReducer, undefined, initLogState);
  const store = useLiveStore();
  const active = useActiveToken();

  useEffect(() => {
    if (!s.playing) return;
    const id = setInterval(() => dispatch({ type: "step" }), 65);
    return () => clearInterval(id);
  }, [s.playing]);

  const metrics = useMemo(() => {
    if (s.mode === "1d") {
      const X = STUDY_HOURS_1D.map((d) => [d.x]);
      const y = STUDY_HOURS_1D.map((d) => d.y);
      const probs = logisticPredictProbs(X, s.w1d);
      const loss = binaryCrossEntropy(y, probs);
      const stepInfo = logisticRegressionStep(X, y, s.w1d, 0);
      const acc =
        STUDY_HOURS_1D.filter((d, i) => (probs[i] >= 0.5 ? 1 : 0) === d.y).length /
        STUDY_HOURS_1D.length;
      const sMid = s.w1d[0] + s.w1d[1] * 3.0;
      return {
        N: STUDY_HOURS_1D.length,
        loss,
        acc,
        gradStr: `[${fmt(stepInfo.grad[0], 2)}, ${fmt(stepInfo.grad[1], 2)}]`,
        sSample: fmt(sMid, 2),
        zSample: fmt(sigmoid(sMid), 3),
        probs1d: probs,
      };
    } else {
      const X = s.data2d.map((d) => [d.x1, d.x2]);
      const y = s.data2d.map((d) => d.y);
      const probs = logisticPredictProbs(X, s.w2d);
      const loss = binaryCrossEntropy(y, probs);
      const stepInfo = logisticRegressionStep(X, y, s.w2d, 0, 0.005);
      const acc =
        s.data2d.filter((d, i) => (probs[i] >= 0.5 ? 1 : 0) === d.y).length /
        Math.max(s.data2d.length, 1);
      const sMid = s.w2d[0] + s.w2d[1] * 1.0 + s.w2d[2] * 1.0;
      return {
        N: s.data2d.length,
        loss,
        acc,
        gradStr: `[${stepInfo.grad.map((g) => fmt(g, 2)).join(", ")}]`,
        sSample: fmt(sMid, 2),
        zSample: fmt(sigmoid(sMid), 3),
        probs1d: [] as number[],
      };
    }
  }, [s.mode, s.w1d, s.w2d, s.data2d]);

  useEffect(() => {
    store.setValues({
      N: String(metrics.N),
      loss: fmt(metrics.loss, 3),
      grad: metrics.gradStr,
      sSample: metrics.sSample,
      zSample: metrics.zSample,
    });
  });

  return (
    <LabShell
      title="Hồi quy Logistic: Đường cong Sigmoid 1D & Bản đồ Xác suất 2D"
      hint={
        s.mode === "1d"
          ? "Thanh dọc màu cam biểu diễn độ lớn Log-Loss từng mẫu −log P(yᵢ | xᵢ)"
          : "Click chuột trái để thêm mẫu y=1 (Xanh), giữ Shift + Click để thêm mẫu y=0 (Cam)"
      }
      badge={
        <span className="rounded-full bg-green/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-green">
          Acc: {(metrics.acc * 100).toFixed(0)}%
        </span>
      }
      toolbar={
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
          <LabButton onClick={() => dispatch({ type: "step" })}>+1 bước</LabButton>
          {s.mode === "2d" && (
            <LabButton onClick={() => dispatch({ type: "new2d" })}>↻ Dữ liệu mới</LabButton>
          )}
          <LabButton onClick={() => dispatch({ type: "reset" })}>↺ Đặt lại</LabButton>
        </>
      }
      controls={
        <>
          <Segmented
            value={s.mode}
            onChange={(m) => dispatch({ type: "mode", m })}
            options={[
              { value: "1d", label: "1D Đường cong Sigmoid" },
              { value: "2d", label: "2D Bản đồ Xác suất" },
            ]}
          />

          {s.mode === "1d" ? (
            <>
              <Slider
                label="Hệ số chệch"
                tex="w_0"
                value={s.w1d[0]}
                min={-9}
                max={4}
                step={0.05}
                onChange={(v) => dispatch({ type: "w0_1d", v })}
              />
              <Slider
                label="Độ dốc Sigmoid"
                tex="w_1"
                value={s.w1d[1]}
                min={-2.5}
                max={4.5}
                step={0.05}
                onChange={(v) => dispatch({ type: "w1_1d", v })}
              />
            </>
          ) : (
            <div className="rounded-xl border border-line bg-paper/70 px-3 py-2 text-[12px] leading-relaxed text-ink-2">
              Đường liền nét là ranh giới <Tex>{"P(y=1\\mid\\mathbf{x}) = 0.5"}</Tex>, hai đường đứt nét là{" "}
              <Tex>{"P = 0.25"}</Tex> và <Tex>{"P = 0.75"}</Tex>.
            </div>
          )}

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
      }
      stats={[
        {
          label: "Bước GD",
          value: String(s.mode === "1d" ? s.steps1d : s.steps2d),
        },
        {
          label: s.mode === "1d" ? "Trọng số [w₀, w₁]" : "Trọng số [w₀, w₁, w₂]",
          value:
            s.mode === "1d"
              ? `[${fmt(s.w1d[0], 2)}, ${fmt(s.w1d[1], 2)}]`
              : `[${s.w2d.map((v) => fmt(v, 2)).join(", ")}]`,
          color: ACCENT,
        },
        {
          label: "BCE Loss J(w)",
          value: fmt(metrics.loss, 3),
          tok: "loss",
          color: CORAL,
        },
        {
          label: "∇_w J(w)",
          value: metrics.gradStr,
          tok: "grad",
          color: CORAL,
        },
        {
          label: s.mode === "1d" ? "Ngưỡng x* (P=0.5)" : "P(y=1 | (1, 1))",
          value:
            s.mode === "1d"
              ? Math.abs(s.w1d[1]) > 0.05
                ? `${fmt(-s.w1d[0] / s.w1d[1], 2)} giờ`
                : "—"
              : metrics.zSample,
          tok: "z",
          color: GREEN,
        },
      ]}
    >
      {s.mode === "1d" ? (
        <Sigmoid1DView w={s.w1d} probs={metrics.probs1d} active={active} />
      ) : (
        <ProbHeatmap2DView
          w={s.w2d}
          samples={s.data2d}
          active={active}
          onAdd={(pt) => dispatch({ type: "add2d", pt })}
        />
      )}
    </LabShell>
  );
}

/* ---------------- 1D Sigmoid & Log-Loss Plot ---------------- */

function Sigmoid1DView({
  w,
  probs,
  active,
}: {
  w: [number, number];
  probs: number[];
  active: string | null;
}) {
  const padL = 48;
  const padR = 26;
  const padT = 28;
  const padB = 38;
  const xMin = 0;
  const xMax = 6;

  const sx = (x: number) => padL + ((x - xMin) / (xMax - xMin)) * (W - padL - padR);
  const sy = (p: number) => H - padB - p * (H - padT - padB);

  const curveD = useMemo(() => {
    const n = 160;
    let d = "";
    for (let i = 0; i <= n; i++) {
      const x = xMin + ((xMax - xMin) * i) / n;
      const p = sigmoid(w[0] + w[1] * x);
      d += `${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(p).toFixed(1)}`;
    }
    return d;
  }, [w]);

  const xStar = Math.abs(w[1]) > 1e-3 ? -w[0] / w[1] : null;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full select-none">
      {/* Horizontal probability reference lines: 0, 0.5, 1 */}
      {[0, 0.5, 1].map((pv) => (
        <g key={pv}>
          <line
            x1={padL}
            y1={sy(pv)}
            x2={W - padR}
            y2={sy(pv)}
            stroke="var(--line)"
            strokeWidth={pv === 0.5 ? 1.2 : 1}
            strokeDasharray={pv === 0.5 ? "5 4" : undefined}
          />
          <text
            x={padL - 8}
            y={sy(pv) + 3.5}
            textAnchor="end"
            className="fill-muted font-mono text-[10px]"
          >
            {pv.toFixed(1)}
          </text>
        </g>
      ))}

      {/* X-axis ticks (study hours) */}
      {[0, 1, 2, 3, 4, 5, 6].map((xv) => (
        <g key={xv}>
          <line
            x1={sx(xv)}
            y1={sy(0)}
            x2={sx(xv)}
            y2={sy(0) + 5}
            stroke="var(--muted)"
          />
          <text
            x={sx(xv)}
            y={H - 12}
            textAnchor="middle"
            className="fill-muted font-mono text-[10px]"
          >
            {xv}h
          </text>
        </g>
      ))}

      {/* Threshold x* vertical marker */}
      {xStar !== null && xStar >= xMin && xStar <= xMax && (
        <g>
          <line
            x1={sx(xStar)}
            y1={padT}
            x2={sx(xStar)}
            y2={sy(0)}
            stroke={GREEN}
            strokeWidth={1.5}
            strokeDasharray="4 3"
          />
          <circle cx={sx(xStar)} cy={sy(0.5)} r={5} fill={GREEN} />
          <text
            x={sx(xStar) + 7}
            y={sy(0.5) - 8}
            className="fill-ink font-mono text-[10.5px] font-semibold"
          >
            x* = {fmt(xStar, 2)}h (P=0.5)
          </text>
        </g>
      )}

      {/* Vertical Log-Loss residual bars */}
      {STUDY_HOURS_1D.map((d, idx) => {
        const p = probs[idx] ?? sigmoid(w[0] + w[1] * d.x);
        const err = Math.abs(d.y - p);
        return (
          <line
            key={`bar-${idx}`}
            x1={sx(d.x)}
            y1={sy(d.y)}
            x2={sx(d.x)}
            y2={sy(p)}
            stroke={CORAL}
            strokeWidth={active === "loss" || active === "grad" ? 2.8 : 1.8}
            opacity={0.2 + 0.65 * err}
          />
        );
      })}

      {/* Sigmoid S-curve */}
      <path
        d={curveD}
        fill="none"
        stroke={ACCENT}
        strokeWidth={active === "z" ? 3.6 : 2.6}
        strokeLinecap="round"
      />

      {/* Binary samples at y = 0 and y = 1 */}
      {STUDY_HOURS_1D.map((d, idx) => (
        <circle
          key={`pt-${idx}`}
          cx={sx(d.x)}
          cy={sy(d.y)}
          r={5}
          fill={d.y === 1 ? ACCENT : CORAL}
          stroke="var(--surface)"
          strokeWidth={1.8}
        />
      ))}

      <text x={W - padR} y={20} textAnchor="end" className="fill-muted font-mono text-[10.5px]">
        Số giờ ôn thi (x) → Xác suất thi đậu σ(w₀ + w₁x)
      </text>
    </svg>
  );
}

/* ---------------- 2D Probability Heatmap & Boundary Plot ---------------- */

const X2_MIN = -3.0;
const X2_MAX = 3.0;
const Y2_MIN = -2.5;
const Y2_MAX = 2.5;

function isoLineInBox(
  w0: number,
  w1: number,
  w2: number,
  targetLogit: number,
): [[number, number], [number, number]] | null {
  // Solve w0 + w1*x + w2*y = targetLogit inside [X2_MIN, X2_MAX] x [Y2_MIN, Y2_MAX]
  const c = w0 - targetLogit;
  if (Math.hypot(w1, w2) < 1e-6) return null;
  const pts: [number, number][] = [];
  if (Math.abs(w2) > 1e-6) {
    const yAtLeft = -(c + w1 * X2_MIN) / w2;
    if (yAtLeft >= Y2_MIN && yAtLeft <= Y2_MAX) pts.push([X2_MIN, yAtLeft]);
    const yAtRight = -(c + w1 * X2_MAX) / w2;
    if (yAtRight >= Y2_MIN && yAtRight <= Y2_MAX) pts.push([X2_MAX, yAtRight]);
  }
  if (Math.abs(w1) > 1e-6) {
    const xAtBot = -(c + w2 * Y2_MIN) / w1;
    if (xAtBot > X2_MIN && xAtBot < X2_MAX) pts.push([xAtBot, Y2_MIN]);
    const xAtTop = -(c + w2 * Y2_MAX) / w1;
    if (xAtTop > X2_MIN && xAtTop < X2_MAX) pts.push([xAtTop, Y2_MAX]);
  }
  if (pts.length < 2) return null;
  return [pts[0], pts[1]];
}

function ProbHeatmap2DView({
  w,
  samples,
  active,
  onAdd,
}: {
  w: [number, number, number];
  samples: Logistic2DSample[];
  active: string | null;
  onAdd: (pt: Logistic2DSample) => void;
}) {
  const sx = (x: number) => ((x - X2_MIN) / (X2_MAX - X2_MIN)) * W;
  const sy = (y: number) => H - ((y - Y2_MIN) / (Y2_MAX - Y2_MIN)) * H;

  const cells = useMemo(() => {
    const cols = 32;
    const rows = 20;
    const cw = W / cols;
    const ch = H / rows;
    const list: { x: number; y: number; w: number; h: number; p: number }[] = [];
    for (let r = 0; r < rows; r++) {
      const yVal = Y2_MAX - ((r + 0.5) / rows) * (Y2_MAX - Y2_MIN);
      for (let c = 0; c < cols; c++) {
        const xVal = X2_MIN + ((c + 0.5) / cols) * (X2_MAX - X2_MIN);
        const p = sigmoid(w[0] + w[1] * xVal + w[2] * yVal);
        list.push({ x: c * cw, y: r * ch, w: cw + 0.6, h: ch + 0.6, p });
      }
    }
    return list;
  }, [w]);

  const line50 = useMemo(() => isoLineInBox(w[0], w[1], w[2], 0), [w]);
  const line25 = useMemo(() => isoLineInBox(w[0], w[1], w[2], -Math.log(3)), [w]);
  const line75 = useMemo(() => isoLineInBox(w[0], w[1], w[2], Math.log(3)), [w]);

  const handleClick = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    const py = ((e.clientY - rect.top) / rect.height) * H;
    const x1 = clamp(X2_MIN + (px / W) * (X2_MAX - X2_MIN), X2_MIN + 0.1, X2_MAX - 0.1);
    const x2 = clamp(Y2_MIN + ((H - py) / H) * (Y2_MAX - Y2_MIN), Y2_MIN + 0.1, Y2_MAX - 0.1);
    onAdd({
      x1: Number(x1.toFixed(2)),
      x2: Number(x2.toFixed(2)),
      y: e.shiftKey ? 0 : 1,
    });
  };

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="block w-full cursor-crosshair touch-none select-none"
      onPointerDown={handleClick}
    >
      {/* Smooth Probability Heatmap Cells */}
      {cells.map((c, idx) => {
        const dist = Math.abs(c.p - 0.5) * 2; // 0 at boundary, 1 at extremes
        return (
          <rect
            key={idx}
            x={c.x}
            y={c.y}
            width={c.w}
            height={c.h}
            fill={c.p >= 0.5 ? ACCENT : CORAL}
            fillOpacity={0.03 + 0.28 * dist}
          />
        );
      })}

      {/* Axes */}
      <line x1={0} y1={sy(0)} x2={W} y2={sy(0)} stroke="var(--line)" strokeDasharray="3 3" />
      <line x1={sx(0)} y1={0} x2={sx(0)} y2={H} stroke="var(--line)" strokeDasharray="3 3" />

      {/* P = 0.25 and P = 0.75 contours */}
      {line25 && (
        <line
          x1={sx(line25[0][0])}
          y1={sy(line25[0][1])}
          x2={sx(line25[1][0])}
          y2={sy(line25[1][1])}
          stroke={CORAL}
          strokeWidth={1.3}
          strokeDasharray="5 4"
          opacity={0.75}
        />
      )}
      {line75 && (
        <line
          x1={sx(line75[0][0])}
          y1={sy(line75[0][1])}
          x2={sx(line75[1][0])}
          y2={sy(line75[1][1])}
          stroke={ACCENT}
          strokeWidth={1.3}
          strokeDasharray="5 4"
          opacity={0.75}
        />
      )}

      {/* Decision Boundary P(y=1|x) = 0.5 */}
      {line50 && (
        <line
          x1={sx(line50[0][0])}
          y1={sy(line50[0][1])}
          x2={sx(line50[1][0])}
          y2={sy(line50[1][1])}
          stroke="var(--ink)"
          strokeWidth={active === "z" || active === "s" ? 3.2 : 2.3}
        />
      )}

      {/* 2D Binary Point Cloud */}
      {samples.map((pt, idx) => (
        <circle
          key={idx}
          cx={sx(pt.x1)}
          cy={sy(pt.x2)}
          r={5.5}
          fill={pt.y === 1 ? ACCENT : CORAL}
          stroke="var(--surface)"
          strokeWidth={2}
        />
      ))}

      {/* Probability scale legend */}
      <g transform="translate(12, 12)">
        <rect
          width={256}
          height={28}
          rx={14}
          fill="var(--surface)"
          fillOpacity={0.9}
          stroke="var(--line)"
        />
        <text x={14} y={18} className="fill-coral font-mono text-[10px] font-semibold">
          P → 0 (Lớp 0)
        </text>
        <text x={108} y={18} className="fill-ink font-mono text-[10px] font-semibold">
          | P = 0.5 |
        </text>
        <text x={174} y={18} className="fill-accent font-mono text-[10px] font-semibold">
          P → 1 (Lớp 1)
        </text>
      </g>
    </svg>
  );
}

/* ---------------- Complete Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Dù mang chữ “Regression” (Hồi quy) trong tên gọi lịch sử, <strong>Logistic Regression</strong> thực chất là
        thuật toán <strong>phân lớp nhị phân có xác suất</strong> nền tảng nhất của Học máy. Thay vì chỉ trả lời cứng
        nhắc “Đậu hay Trượt” như Perceptron, mô hình trả về một <strong>xác suất hiệu chỉnh mượt</strong>{" "}
        <Tex>{"P(y = 1 \\mid \\mathbf{x}) \\in (0, 1)"}</Tex> — chẳng hạn <em>“học 3.5 giờ có 78% khả năng qua môn”</em>{" "}
        hoặc <em>“khối u có 92% nguy cơ ác tính”</em>.
      </P>
      <P>
        Để biến tổng tuyến tính <Tex>{"s = \\mathbf{w}^T\\bar{\\mathbf{x}} \\in (-\\infty, +\\infty)"}</Tex> thành xác
        suất nằm gọn trong <Tex>{"(0, 1)"}</Tex>, ta nén nó qua đường cong chữ S mang tên{" "}
        <strong>hàm Sigmoid <Tex>{"\\sigma(s) = \\frac{1}{1 + e^{-s}}"}</Tex></strong>, rồi ước lượng trọng số bằng{" "}
        <strong>Hợp lý cực đại (Maximum Likelihood Estimation)</strong> — dẫn trực tiếp tới hàm mất mát{" "}
        <strong>Binary Cross-Entropy</strong>.
      </P>
      <Callout title="Sự ăn khớp toán học hoàn hảo giữa Sigmoid và Cross-Entropy">
        Nếu kết hợp Sigmoid với bình phương sai số MSE, mặt hàm mất mát trở nên <strong>không lồi</strong> và bị tê liệt
        đạo hàm ở hai đầu bão hòa. Khi ghép Sigmoid với <strong>Binary Cross-Entropy</strong>, thừa số đạo hàm{" "}
        <Tex>{"\\sigma(s)(1-\\sigma(s))"}</Tex> tự triệt tiêu sạch sẽ, biến bài toán thành <strong>hàm lồi toàn cục</strong>{" "}
        với công thức gradient đẹp như Hồi quy tuyến tính!
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Từ Tỷ số Cược (Odds) đến Tuyến tính Log-Odds (Logit)",
      tex: "\\log\\frac{P(y=1\\mid\\mathbf{x})}{1 - P(y=1\\mid\\mathbf{x})} = \\mathbf{w}^T\\bar{\\mathbf{x}}",
      body: "Nếu xác suất thắng là p thì tỷ số cược (odds) là p/(1−p) ∈ (0, +∞), và logarit của nó (logit) trải đều trên (−∞, +∞). Giả thiết log-odds tuyến tính theo x chính là định nghĩa gốc sinh ra hàm ngược Sigmoid!",
    },
    {
      title: "Ước lượng Hợp lý Cực đại (MLE) trên phân phối Bernoulli",
      tex: "P(y_i \\mid \\mathbf{x}_i; \\mathbf{w}) = z_i^{y_i}(1 - z_i)^{1 - y_i} \\implies -\\log L(\\mathbf{w}) = \\text{BCE}",
      body: "Gộp chung hai trường hợp y_i = 1 (xác suất z_i) và y_i = 0 (xác suất 1 − z_i) thành biểu thức mũ duy nhất z_i^{y_i}(1−z_i)^{1−y_i}. Lấy đối số âm của log-likelihood trung bình chính là hàm mất mát Binary Cross-Entropy!",
    },
    {
      title: "Ranh giới Quyết định Tuyến tính theo Ngưỡng τ",
      tex: "\\sigma(\\mathbf{w}^T\\bar{\\mathbf{x}}) \\ge \\tau \\iff \\mathbf{w}^T\\bar{\\mathbf{x}} \\ge \\log\\frac{\\tau}{1-\\tau}",
      body: "Với ngưỡng mặc định τ = 0.5, log(0.5/0.5) = 0 nên ranh giới là siêu phẳng wᵀx̄ = 0. Trong chẩn đoán y tế cần độ nhạy cao, chỉ cần hạ τ = 0.2 là ranh giới tịnh tiến sang wᵀx̄ = −1.386 mà không phải huấn luyện lại mô hình!",
    },
    {
      title: "Tính Lồi Chặt & Hiện tượng Trọng số Nổ khi Khả tách Tuyến tính",
      tex: "\\nabla^2 J(\\mathbf{w}) = \\frac{1}{N}\\bar{\\mathbf{X}}^T\\mathbf{D}\\bar{\\mathbf{X}} \\succeq \\mathbf{0}, \\quad D_{ii} = z_i(1-z_i) > 0",
      body: "Ma trận Hessian luôn nửa xác định dương nên mọi cực tiểu đều là cực tiểu toàn cục. Tuy nhiên nếu 2 lớp tách rời hoàn toàn, mô hình sẽ đẩy ‖w‖ → ∞ để ép Sigmoid thành hàm bậc thang — do đó thực tế luôn kèm L2 Regularization!",
    },
  ],

  formulas: [
    {
      title: "Hàm Sigmoid (Logistic) & Đạo hàm tự biểu diễn",
      caption: "Nén mọi số thực s ∈ ℝ vào khoảng xác suất (0, 1) với tâm đối xứng (0, 0.5)",
      tex: "\\tok{z}{\\sigma(s)} = \\frac{1}{1 + e^{-\\tok{s}{s}}}, \\qquad \\sigma'(\\tok{s}{s}) = \\tok{z}{\\sigma(s)}\\big(1 - \\tok{z}{\\sigma(s)}\\big)",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao đạo hàm <Tex>{"\\sigma'(s)"}</Tex> lại viết được gọn chỉ theo chính giá trị đầu ra{" "}
              <Tex>{"z = \\sigma(s)"}</Tex> mà không cần tính lại hàm mũ <Tex>{"e^{-s}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Lấy đạo hàm phân thức:{" "}
              <Tex>{"\\sigma'(s) = \\frac{e^{-s}}{(1+e^{-s})^2} = \\frac{1}{1+e^{-s}} \\cdot \\frac{(1+e^{-s}) - 1}{1+e^{-s}} = \\sigma(s)\\big(1 - \\sigma(s)\\big)"}</Tex>.
              Trong lan truyền ngược mạng neural, ta chỉ cần lưu đầu ra <Tex>{"z"}</Tex> ở lượt truyền thẳng là tính
              ngay được đạo hàm chỉ bằng 1 phép trừ và 1 phép nhân! Hơn nữa, theo bất đẳng thức Cauchy,{" "}
              <Tex>{"0 < \\sigma'(s) \\le 0.25"}</Tex> (đạt cực đại <Tex>{"0.25"}</Tex> tại <Tex>{"s = 0"}</Tex>).
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Dự đoán xác suất thi đậu theo số giờ ôn tập (Bài 10 sách MLCB)",
          scenario: (
            <>
              Sau khi huấn luyện trên bộ dữ liệu 20 sinh viên trong Lab 1D, ta thu được{" "}
              <Tex>{"w_0 = -4.08,\\, w_1 = 1.50"}</Tex>. Tính xác suất đậu khi học <Tex>{"x = 2\\text{h}"}</Tex> và{" "}
              <Tex>{"x = 4\\text{h}"}</Tex>.
            </>
          ),
          steps: [
            <>
              Với <Tex>{"x = 2\\text{h}"}</Tex>: <Tex>{"s = -4.08 + 1.50(2) = -1.08 \\implies P(\\text{Đậu}) = \\frac{1}{1+e^{1.08}} \\approx 0.253"}</Tex> (25.3%).
            </>,
            <>
              Với <Tex>{"x = 4\\text{h}"}</Tex>: <Tex>{"s = -4.08 + 1.50(4) = +1.92 \\implies P(\\text{Đậu}) = \\frac{1}{1+e^{-1.92}} \\approx 0.872"}</Tex> (87.2%).
            </>,
            <>
              Ngưỡng hòa vốn 50% ứng với <Tex>{"s = 0 \\implies x^* = 4.08 / 1.50 = 2.72"}</Tex> giờ.
            </>,
          ],
          result: (
            <>
              Thêm 2 giờ ôn tập từ 2h lên 4h nâng xác suất qua môn từ <strong>25.3%</strong> vọt lên{" "}
              <strong>87.2%</strong>.
            </>
          ),
        },
        {
          title: "Cài đặt Sigmoid chống tràn số dấu phẩy động (Overflow-safe Sigmoid)",
          scenario: (
            <>
              Điều gì xảy ra trong JavaScript / Python nếu tính ngây thơ <code>1 / (1 + Math.exp(-s))</code> khi{" "}
              <Tex>{"s = -1000"}</Tex>?
            </>
          ),
          steps: [
            <>
              Khi <Tex>{"s = -1000"}</Tex>, <code>Math.exp(1000)</code> vượt trần <Tex>{"1.79 \\times 10^{308}"}</Tex>{" "}
              của chuẩn IEEE-754 và trả về <code>Infinity</code> (trong NumPy còn gây cảnh báo tràn số).
            </>,
            <>
              Tách 2 nhánh tương đương đại số: nếu <Tex>{"s \\ge 0"}</Tex> tính <Tex>{"\\frac{1}{1 + e^{-s}}"}</Tex>;
              nếu <Tex>{"s < 0"}</Tex> nhân cả tử và mẫu với <Tex>{"e^s"}</Tex> để tính <Tex>{"\\frac{e^s}{1 + e^s}"}</Tex>.
            </>,
          ],
          result: (
            <>
              Số mũ truyền vào hàm <code>exp</code> luôn <Tex>{"\\le 0"}</Tex>, đảm bảo kết quả nằm trong{" "}
              <Tex>{"[0, 1]"}</Tex> tuyệt đối an toàn với mọi <Tex>{"s \\in \\mathbb{R}"}</Tex>!
            </>
          ),
        },
      ],
    },
    {
      title: "Hàm mất mát Binary Cross-Entropy (BCE)",
      caption: "Phạt nặng theo hàm mũ −log(z) khi mô hình tự tin sai lầm",
      tex: "\\tok{loss}{J(\\mathbf{w})} = -\\frac{1}{\\tok{N}{N}}\\sum_{i=1}^{\\tok{N}{N}} \\Big(\\tok{y}{y_i}\\log \\tok{z}{z_i} + (1 - \\tok{y}{y_i})\\log(1 - \\tok{z}{z_i})\\Big)",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao KHÔNG dùng hàm bình phương sai số MSE <Tex>{"\\frac{1}{2}(z_i - y_i)^2"}</Tex> đi kèm Sigmoid, mà
              bắt buộc phải dùng Binary Cross-Entropy?
            </>
          ),
          answer: (
            <>
              Có <strong>hai lý do sống còn</strong>:
              <br />
              1) <strong>Triệt tiêu đạo hàm khi sai nặng (Vanishing Gradient):</strong> Với MSE, đạo hàm theo{" "}
              <Tex>{"\\mathbf{w}"}</Tex> là <Tex>{"(z_i - y_i)\\,z_i(1 - z_i)\\bar{\\mathbf{x}}_i"}</Tex>. Giả sử nhãn
              thật <Tex>{"y_i = 1"}</Tex> nhưng mô hình dự đoán sai thảm hại <Tex>{"z_i = 0.0001"}</Tex>: thừa số{" "}
              <Tex>{"z_i(1-z_i) \\approx 10^{-4} \\approx 0"}</Tex> làm gradient gần như bằng 0 ngay lúc cần sửa sai
              mạnh nhất!
              <br />
              2) <strong>Mất tính lồi (Non-convexity):</strong> Hợp hàm bình phương với Sigmoid tạo ra mặt mất mát lồi
              lõm có cao nguyên phẳng, trong khi BCE + Sigmoid là <strong>hàm lồi chặt toàn cục</strong>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "So sánh mức phạt BCE giữa dự đoán dè dặt và dự đoán tự tin sai",
          scenario: (
            <>
              Với một mẫu dương thật sự <Tex>{"y_i = 1"}</Tex>, tính lỗi tức thời <Tex>{"\\ell_i = -\\ln z_i"}</Tex> tại
              3 mức dự đoán: <Tex>{"z_i = 0.90"}</Tex>, <Tex>{"z_i = 0.50"}</Tex> và <Tex>{"z_i = 0.01"}</Tex>.
            </>
          ),
          steps: [
            <>
              Khi <Tex>{"z_i = 0.90"}</Tex> (đúng & tự tin): <Tex>{"\\ell_i = -\\ln(0.90) \\approx 0.105"}</Tex>.
            </>,
            <>
              Khi <Tex>{"z_i = 0.50"}</Tex> (phân vân 50/50): <Tex>{"\\ell_i = -\\ln(0.50) \\approx 0.693"}</Tex>.
            </>,
            <>
              Khi <Tex>{"z_i = 0.01"}</Tex> (tự tin 99% vào lớp sai!): <Tex>{"\\ell_i = -\\ln(0.01) \\approx 4.605"}</Tex>{" "}
              (nếu MSE thì chỉ phạt tối đa <Tex>{"0.5"}</Tex>!).
            </>,
          ],
          result: (
            <>
              BCE trừng phạt sự <strong>tự tin sai lầm</strong> tới vô cùng (<Tex>{"-\\ln z \\to +\\infty"}</Tex> khi{" "}
              <Tex>{"z \\to 0"}</Tex>), buộc mô hình hiệu chỉnh xác suất trung thực.
            </>
          ),
        },
        {
          title: "Biểu diễn BCE gọn trực tiếp theo điểm tuyến tính sᵢ (Log-Sum-Exp form)",
          scenario: (
            <>
              Thay <Tex>{"z_i = \\frac{1}{1+e^{-s_i}}"}</Tex> vào biểu thức{" "}
              <Tex>{"\\ell_i = -y_i\\ln z_i - (1-y_i)\\ln(1-z_i)"}</Tex> để khử phép tính trung gian gây mất chính xác.
            </>
          ),
          steps: [
            <>
              Ta có <Tex>{"-\\ln z_i = \\ln(1 + e^{-s_i})"}</Tex> và{" "}
              <Tex>{"-\\ln(1 - z_i) = -\\ln\\frac{e^{-s_i}}{1+e^{-s_i}} = s_i + \\ln(1 + e^{-s_i})"}</Tex>.
            </>,
            <>
              Thay vào: <Tex>{"\\ell_i = y_i\\ln(1+e^{-s_i}) + (1-y_i)\\big(s_i + \\ln(1+e^{-s_i})\\big) = (1 - y_i)s_i + \\ln(1 + e^{-s_i})"}</Tex>,
              hay tương đương <Tex>{"\\ln(1 + e^{s_i}) - y_i s_i"}</Tex>.
            </>,
          ],
          result: (
            <>
              Đây chính là lý do PyTorch khuyên dùng <code>BCEWithLogitsLoss</code> nhận trực tiếp <Tex>{"s_i"}</Tex>{" "}
              thay vì tách rời <code>Sigmoid</code> + <code>BCELoss</code>!
            </>
          ),
        },
      ],
    },
    {
      title: "Gradient Dạng Ma trận cho Hồi quy Logistic",
      caption: "Sự giản ước kỳ diệu đưa đạo hàm về đúng tích của sai số (z − y) với đặc trưng X̄",
      tex: "\\tok{grad}{\\nabla_{\\mathbf{w}} J(\\mathbf{w})} = \\frac{1}{\\tok{N}{N}}\\,\\tok{X}{\\bar{\\mathbf{X}}}^T\\big(\\tok{z}{\\mathbf{z}} - \\tok{y}{\\mathbf{y}}\\big)",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao công thức đạo hàm của Hồi quy Logistic lại có hình thức giống hệt Hồi quy Tuyến tính{" "}
              <Tex>{"\\frac{1}{N}\\bar{\\mathbf{X}}^T(\\hat{\\mathbf{y}} - \\mathbf{y})"}</Tex>?
            </>
          ),
          answer: (
            <>
              Áp dụng quy tắc dây chuyền cho từng mẫu:{" "}
              <Tex>{"\\frac{\\partial \\ell_i}{\\partial \\mathbf{w}} = \\frac{\\partial \\ell_i}{\\partial z_i} \\cdot \\frac{\\partial z_i}{\\partial s_i} \\cdot \\frac{\\partial s_i}{\\partial \\mathbf{w}}"}</Tex>.
              Ta có <Tex>{"\\frac{\\partial \\ell_i}{\\partial z_i} = \\frac{z_i - y_i}{z_i(1-z_i)}"}</Tex> nhân với{" "}
              <Tex>{"\\frac{\\partial z_i}{\\partial s_i} = z_i(1-z_i)"}</Tex> — hai thừa số phi tuyến{" "}
              <strong>triệt tiêu nhau hoàn toàn</strong>, chỉ để lại <Tex>{"(z_i - y_i)\\bar{\\mathbf{x}}_i"}</Tex>! Hơn
              nữa đây là tính chất tổng quát của mọi <em>Mô hình Tuyến tính Tổng quát (GLM)</em> thuộc họ phân phối mũ.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính tay 1 bước cập nhật Gradient Descent cho Logistic Regression",
          scenario: (
            <>
              Cho 2 mẫu 1 chiều: <Tex>{"(x_1=1, y_1=0)"}</Tex> và <Tex>{"(x_2=3, y_2=1)"}</Tex>. Từ{" "}
              <Tex>{"\\mathbf{w}_0 = [0, 0]^T"}</Tex> và <Tex>{"\\eta = 0.5"}</Tex>, tính <Tex>{"\\mathbf{w}_1"}</Tex>.
            </>
          ),
          steps: [
            <>
              Với <Tex>{"\\mathbf{w}_0 = [0, 0]^T"}</Tex>, mọi điểm đều có <Tex>{"s_i = 0 \\implies z_1 = z_2 = 0.5"}</Tex>.
            </>,
            <>
              Sai số dự đoán: <Tex>{"z_1 - y_1 = +0.5"}</Tex>, <Tex>{"z_2 - y_2 = -0.5"}</Tex>.
            </>,
            <>
              Gradient trung bình:{" "}
              <Tex>{"\\nabla J = \\frac{1}{2}\\big(0.5[1, 1]^T - 0.5[1, 3]^T\\big) = \\frac{1}{2}[0, -1]^T = [0,\\, -0.5]^T"}</Tex>.
            </>,
            <>
              Cập nhật: <Tex>{"\\mathbf{w}_1 = [0, 0]^T - 0.5[0, -0.5]^T = [0,\\, +0.25]^T"}</Tex> (độ dốc <Tex>{"w_1"}</Tex> lập tức dương!).
            </>,
          ],
          result: (
            <>
              Ngay sau bước đầu tiên, <Tex>{"w_1 = +0.25 > 0"}</Tex> nghiêng đường Sigmoid đi lên đúng chiều dữ liệu.
            </>
          ),
        },
        {
          title: "Tại sao phương trình ∇J(w) = 0 không giải được bằng công thức đóng như OLS?",
          scenario: (
            <>
              Trong Hồi quy Tuyến tính, <Tex>{"\\bar{\\mathbf{X}}^T(\\bar{\\mathbf{X}}\\mathbf{w} - \\mathbf{y}) = \\mathbf{0}"}</Tex>{" "}
              cho nghiệm đóng <Tex>{"(\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}})^{-1}\\bar{\\mathbf{X}}^T\\mathbf{y}"}</Tex>.
              Tại sao Logistic Regression không rút <Tex>{"\\mathbf{w}"}</Tex> ra được?
            </>
          ),
          steps: [
            <>
              Phương trình điểm dừng của Logistic Regression là{" "}
              <Tex>{"\\sum_{i=1}^N \\left(\\frac{1}{1 + e^{-\\mathbf{w}^T\\bar{\\mathbf{x}}_i}} - y_i\\right)\\bar{\\mathbf{x}}_i = \\mathbf{0}"}</Tex>.
            </>,
            <>
              Đây là hệ phương trình siêu việt chứa tổng của nhiều phân thức mũ khác cơ số nên không thể cô lập tuyến
              tính <Tex>{"\\mathbf{w}"}</Tex> bằng phép nghịch đảo ma trận.
            </>,
          ],
          result: (
            <>
              Phải dùng các thuật toán tối ưu lặp như <strong>Gradient Descent</strong>, <strong>L-BFGS</strong> hoặc{" "}
              <strong>Newton-Raphson (IRLS)</strong> để hội tụ về nghiệm toàn cục duy nhất.
            </>
          ),
        },
      ],
    },
  ],

  lab: <LogisticDualLab />,

  experiments: [
    <>
      Ở chế độ <strong>1D Đường cong Sigmoid</strong>, kéo thanh trượt <Tex>{"w_1"}</Tex> sang âm (<Tex>{"w_1 = -1.5"}</Tex>)
      để thấy các thanh cam Log-Loss dài vọt lên vì đường cong dự đoán ngược chiều dữ liệu; sau đó bấm{" "}
      <strong>▶ Huấn luyện GD</strong> để xem đường chữ S tự lật lại và khớp ngưỡng <Tex>{"x^* \\approx 2.7\\text{h}"}</Tex>!
    </>,
    <>
      Giữ nguyên vị trí tâm <Tex>{"x^* = -w_0/w_1 \\approx 2.7"}</Tex> nhưng nhân đôi cả <Tex>{"w_0"}</Tex> lẫn{" "}
      <Tex>{"w_1"}</Tex> (ví dụ từ <Tex>{"(-2.7, 1)"}</Tex> lên <Tex>{"(-8.1, 3)"}</Tex>): đường chữ S dựng đứng tiến sát
      hàm bước nhảy Perceptron!
    </>,
    <>
      Chuyển sang tab <strong>2D Bản đồ Xác suất</strong> và bấm <strong>▶ Huấn luyện GD</strong>: quan sát dải chuyển
      tiếp xác suất giữa <Tex>{"P = 0.25"}</Tex> và <Tex>{"P = 0.75"}</Tex> thu hẹp dần khi mô hình ngày càng tự tin.
    </>,
    <>
      Trên bản đồ 2D, giữ <strong>Shift + Click</strong> để thả vài điểm lớp 0 sang góc trên phải rồi huấn luyện tiếp:
      nhờ xác suất trơn, ranh giới xoay mượt mà đạt điểm cân bằng hợp lý cực đại mà không bị giật cục như PLA!
    </>,
  ],

  applications: [
    {
      field: "Quảng cáo Trực tuyến & Thương mại Điện tử",
      title: "Dự đoán tỷ lệ nhấp chuột (CTR Prediction) quy mô tỷ lượt xem",
      formulaLink: "\\text{eCPM} = P(\\text{click} \\mid \\mathbf{x}) \\times \\text{Bid}",
      description:
        "Trong đấu giá quảng cáo thời gian thực (RTB), hệ thống cần xác suất chính xác tới từng phần nghìn để nhân với giá thầu. Tính hiệu chỉnh xác suất tự nhiên (well-calibrated probabilities) khiến Logistic Regression + L1/L2 vẫn là chuẩn mực.",
    },
    {
      field: "Tài chính & Ngân hàng",
      title: "Chấm điểm tín dụng (Credit Scoring) & Thẻ điểm rủi ro",
      formulaLink: "\\text{Score} = A - B \\cdot \\log\\frac{p_{\\text{default}}}{1 - p_{\\text{default}}}",
      description:
        "Các ngân hàng thương mại bắt buộc giải trình minh bạch từng yếu tố từ chối khoản vay theo quy định Basel; mỗi hệ số w_j của Hồi quy Logistic cho biết chính xác tỷ số rủi ro vỡ nợ nhân lên e^{w_j} lần.",
    },
    {
      field: "Y sinh & Dịch tễ học",
      title: "Phân tích yếu tố nguy cơ bệnh lý (Odds Ratio Analysis)",
      formulaLink: "\\text{OR}_j = \\exp(w_j)",
      description:
        "Từ nghiên cứu bệnh tim Framingham đến sàng lọc ung thư sớm, Logistic Regression định lượng tỷ số chênh (Odds Ratio) độc lập của từng chỉ số xét nghiệm khi đã kiểm soát các biến nhiễu.",
    },
  ],

  exercises: [
    {
      title: "Chứng minh Ma trận Hessian của BCE + Sigmoid luôn nửa xác định dương",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\nabla^2 J(\\mathbf{w}) = \\frac{1}{N}\\bar{\\mathbf{X}}^T\\mathbf{D}\\bar{\\mathbf{X}}",
      sourceNote: "Bài 10: Logistic Regression — machinelearningcoban.com",
      problem: (
        <>
          Từ biểu thức gradient <Tex>{"\\nabla_{\\mathbf{w}} J(\\mathbf{w}) = \\frac{1}{N}\\sum_{i=1}^N (z_i - y_i)\\bar{\\mathbf{x}}_i"}</Tex>{" "}
          với <Tex>{"z_i = \\sigma(\\mathbf{w}^T\\bar{\\mathbf{x}}_i)"}</Tex>, hãy tính ma trận đạo hàm bậc hai{" "}
          <Tex>{"\\nabla^2 J(\\mathbf{w})"}</Tex> và chứng minh <Tex>{"\\mathbf{u}^T \\nabla^2 J(\\mathbf{w}) \\mathbf{u} \\ge 0"}</Tex>{" "}
          với mọi vector <Tex>{"\\mathbf{u} \\in \\mathbb{R}^{d+1}"}</Tex>.
        </>
      ),
      hint: (
        <>
          Sử dụng <Tex>{"\\frac{\\partial z_i}{\\partial \\mathbf{w}} = z_i(1-z_i)\\bar{\\mathbf{x}}_i^T"}</Tex> và xét dấu của <Tex>{"z_i(1-z_i)"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Lấy đạo hàm của <Tex>{"\\nabla J(\\mathbf{w})"}</Tex> theo <Tex>{"\\mathbf{w}^T"}</Tex> (<Tex>{"y_i"}</Tex> là hằng số nên đạo hàm bằng 0):{" "}
          <Tex>{"\\nabla^2 J(\\mathbf{w}) = \\frac{1}{N}\\sum_{i=1}^N z_i(1 - z_i)\\bar{\\mathbf{x}}_i\\bar{\\mathbf{x}}_i^T = \\frac{1}{N}\\bar{\\mathbf{X}}^T\\mathbf{D}\\bar{\\mathbf{X}}"}</Tex>,
          trong đó <Tex>{"\\mathbf{D} = \\operatorname{diag}\\big(z_1(1-z_1), \\dots, z_N(1-z_N)\\big)"}</Tex>.
        </>,
        <>
          Với mọi <Tex>{"\\mathbf{u} \\in \\mathbb{R}^{d+1}"}</Tex>, xét dạng toàn phương:{" "}
          <Tex>{"\\mathbf{u}^T\\nabla^2 J(\\mathbf{w})\\mathbf{u} = \\frac{1}{N}\\sum_{i=1}^N z_i(1 - z_i)\\,(\\bar{\\mathbf{x}}_i^T\\mathbf{u})^2"}</Tex>.
        </>,
        <>
          Vì <Tex>{"z_i \\in (0, 1)"}</Tex> nghiêm ngặt nên <Tex>{"z_i(1-z_i) > 0"}</Tex>, và bình phương{" "}
          <Tex>{"(\\bar{\\mathbf{x}}_i^T\\mathbf{u})^2 \\ge 0"}</Tex> với mọi <Tex>{"i"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\mathbf{u}^T\\nabla^2 J(\\mathbf{w})\\mathbf{u} \\ge 0, \\; \\forall \\mathbf{u}"}</Tex> — hàm mất mát{" "}
          <Tex>{"J(\\mathbf{w})"}</Tex> là <strong>hàm lồi toàn cục</strong> (và lồi chặt ngay khi{" "}
          <Tex>{"\\bar{\\mathbf{X}}"}</Tex> đủ hạng cột hoặc cộng thêm L2 regularization <Tex>{"\\lambda\\mathbf{I}"}</Tex>).
        </>
      ),
    },
    {
      title: "Giải thích ý nghĩa Odds Ratio khi tăng đặc trưng thêm 1 đơn vị",
      kind: "Tính toán",
      formulaTex: "\\text{Odds}(\\mathbf{x}) = \\frac{P(y=1\\mid\\mathbf{x})}{P(y=0\\mid\\mathbf{x})} = e^{\\mathbf{w}^T\\bar{\\mathbf{x}}}",
      sourceNote: "Bài toán giải thích mô hình thực tế",
      problem: (
        <>
          Trong mô hình dự đoán nguy cơ bệnh tim, hệ số ứng với biến <em>số bao thuốc hút mỗi ngày</em>{" "}
          <Tex>{"x_1"}</Tex> học được là <Tex>{"w_1 = 0.693"}</Tex>. Nếu mọi chỉ số khác giữ nguyên và một người tăng{" "}
          <Tex>{"x_1"}</Tex> thêm <Tex>{"1"}</Tex> đơn vị, tỷ số cược (Odds) mắc bệnh thay đổi như thế nào?
        </>
      ),
      hint: (
        <>
          Lập tỷ số <Tex>{"\\text{Odds}(x_1 + 1) / \\text{Odds}(x_1)"}</Tex> và nhớ <Tex>{"\\ln 2 \\approx 0.693"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Từ <Tex>{"P(y=1\\mid\\mathbf{x}) = \\frac{1}{1+e^{-s}}"}</Tex> và{" "}
          <Tex>{"P(y=0\\mid\\mathbf{x}) = \\frac{e^{-s}}{1+e^{-s}}"}</Tex>, suy ra{" "}
          <Tex>{"\\text{Odds}(\\mathbf{x}) = e^s = e^{w_0 + w_1 x_1 + \\dots}"}</Tex>.
        </>,
        <>
          Khi tăng <Tex>{"x_1 \\to x_1 + 1"}</Tex>, điểm tuyến tính tăng thành <Tex>{"s + w_1"}</Tex>.
        </>,
        <>
          Do đó <Tex>{"\\frac{\\text{Odds}(x_1 + 1)}{\\text{Odds}(x_1)} = \\frac{e^{s + w_1}}{e^s} = e^{w_1} = e^{0.693} \\approx 2.00"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          Tỷ số cược (Odds) mắc bệnh <strong>tăng gấp đôi (<Tex>{"2.0"}</Tex> lần)</strong> cho mỗi bao thuốc tăng thêm!
        </>
      ),
    },
    {
      title: "Bẫy thực hành: Dữ liệu khả tách hoàn hảo khiến trọng số ‖w‖ → +∞!",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "y_i(\\mathbf{w}^T\\bar{\\mathbf{x}}_i) > 0,\\; \\forall i \\implies \\inf_{\\mathbf{w}} J(\\mathbf{w}) = 0 \\text{ tại } \\|\\mathbf{w}\\| = \\infty",
      sourceNote: "Hiện tượng Complete Separation trong Logistic Regression",
      problem: (
        <>
          Giả sử tất cả sinh viên học dưới 2 giờ đều trượt (<Tex>{"y=0"}</Tex>) và tất cả sinh viên học trên 3 giờ đều
          đậu (<Tex>{"y=1"}</Tex>) không có bất kỳ mẫu chồng lấn nào. Điều gì xảy ra nếu chạy Logistic Regression không
          có điều chuẩn (unregularized) tới hàng vạn bước lặp?
        </>
      ),
      hint: (
        <>
          Xét xem <Tex>{"J(k\\mathbf{w}^*)"}</Tex> thay đổi thế nào khi nhân một siêu phẳng phân tách đúng{" "}
          <Tex>{"\\mathbf{w}^*"}</Tex> với <Tex>{"k \\to +\\infty"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Vì tồn tại <Tex>{"\\mathbf{w}^*"}</Tex> phân tách đúng mọi điểm (<Tex>{"s_i > 0"}</Tex> cho lớp 1 và{" "}
          <Tex>{"s_i < 0"}</Tex> cho lớp 0), khi nhân <Tex>{"k\\mathbf{w}^*"}</Tex> với <Tex>{"k \\to +\\infty"}</Tex>,
          tất cả xác suất tiến tới <Tex>{"1"}</Tex> và <Tex>{"0"}</Tex> làm <Tex>{"J(k\\mathbf{w}^*) \\to 0"}</Tex>.
        </>,
        <>
          Nhưng vì hàm Sigmoid không bao giờ chạm hẳn <Tex>{"0"}</Tex> hay <Tex>{"1"}</Tex> tại điểm hữu hạn, giá trị{" "}
          <Tex>{"J = 0"}</Tex> không đạt được tại bất kỳ <Tex>{"\\mathbf{w}"}</Tex> hữu hạn nào — trọng số phình to mãi
          mãi gây <strong>overfitting cực đoan</strong> (xác suất nhảy bậc cứng 0% sang 100%).
        </>,
        <>
          Khắc phục chuẩn (mặc định trong <code>sklearn.linear_model.LogisticRegression(C=1.0)</code>): cộng phạt L2{" "}
          <Tex>{"\\frac{\\lambda}{2}\\|\\mathbf{w}_{1:d}\\|_2^2"}</Tex> để ghìm độ dốc hữu hạn và giữ xác suất mượt.
        </>,
      ],
      finalAnswer: (
        <>
          Khi dữ liệu khả tách tuyến tính, Logistic Regression không điều chuẩn không có nghiệm hữu hạn (<Tex>{"\\|\\mathbf{w}\\| \\to \\infty"}</Tex>);{" "}
          <strong>luôn bật L2 Regularization</strong> trong thực tế!
        </>
      ),
    },
  ],

  takeaways: [
    <>
      Hồi quy Logistic ước lượng xác suất lớp dương bằng hàm Sigmoid{" "}
      <Tex>{"P(y=1\\mid\\mathbf{x}) = \\sigma(\\mathbf{w}^T\\bar{\\mathbf{x}}) = \\frac{1}{1+e^{-\\mathbf{w}^T\\bar{\\mathbf{x}}}}"}</Tex>.
    </>,
    <>
      Kết hợp Sigmoid với <strong>Binary Cross-Entropy</strong> triệt tiêu thừa số bão hòa <Tex>{"z(1-z)"}</Tex>, cho mặt
      mất mát <strong>lồi toàn cục</strong> và đạo hàm sạch <Tex>{"\\frac{1}{N}\\bar{\\mathbf{X}}^T(\\mathbf{z} - \\mathbf{y})"}</Tex>.
    </>,
    <>
      Ranh giới quyết định tại mọi ngưỡng xác suất <Tex>{"\\tau \\in (0, 1)"}</Tex> vẫn là một <strong>siêu phẳng tuyến tính</strong>.
    </>,
    <>
      Luôn cài đặt Sigmoid/BCE theo dạng ổn định số học (<code>BCEWithLogits</code>) và kèm điều chuẩn L2 để ngăn trọng số nổ trên dữ liệu tách rời.
    </>,
  ],
};

export default function LogisticRegressionLesson() {
  return <CompleteLesson data={data} />;
}
