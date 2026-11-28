"use client";

import { useEffect, useMemo, useReducer, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  initMlp,
  makeMlpDataset,
  mlpBackprop,
  mlpForward,
  mlpPredictProb,
  mlpTrainSteps,
  type MlpActivation,
  type MlpDatasetKind,
  type MlpParams,
  type MlpSample,
} from "@/lib/ml/g3";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  zL: {
    label: "Tổ hợp tuyến tính tầng l: z⁽ˡ⁾",
    desc: "Vector tổng có trọng số trước khi đi qua hàm kích hoạt phi tuyến.",
    live: "z1Sample",
    color: INK,
  },
  WL: {
    label: "Ma trận trọng số W⁽ˡ⁾",
    desc: "Trên sơ đồ mạng bên phải: cạnh xanh dương là trọng số dương (+), cạnh cam là trọng số âm (−), nét càng dày trị tuyệt đối càng lớn.",
    live: "maxW",
    color: ACCENT,
  },
  aPrev: {
    label: "Đầu ra tầng trước a⁽ˡ⁻¹⁾",
    desc: "Với l = 1 thì a⁽⁰⁾ = x = [x₁, x₂]ᵀ; với l = 2 là biểu diễn ẩn a⁽¹⁾ ∈ ℝᴴ.",
    live: "a1Sample",
    color: GREEN,
  },
  bL: {
    label: "Vector hệ số chệch b⁽ˡ⁾ (Bias)",
    desc: "Dịch chuyển ngưỡng bật/tắt của từng neuron ẩn để cắt qua các vị trí khác nhau trên mặt phẳng 2D.",
    live: "b2Val",
    color: PURPLE,
  },
  aL: {
    label: "Kích hoạt đầu ra a⁽ˡ⁾ = f(z⁽ˡ⁾)",
    desc: "Biểu diễn phi tuyến giúp mạng uốn cong và gấp khúc không gian đặc trưng.",
    live: "yHatSample",
    color: ACCENT,
  },
  fAct: {
    label: "Hàm kích hoạt phi tuyến f(·)",
    desc: "Đang chọn tanh(z) ∈ (−1, 1) hoặc ReLU max(0, z) cho tầng ẩn.",
    live: "actName",
    color: PURPLE,
  },
  eL: {
    label: "Tín hiệu lỗi tầng ẩn e⁽ˡ⁾ = ∂J/∂z⁽ˡ⁾",
    desc: "Độ nhạy của hàm mất mát đối với đầu vào tuyến tính của mỗi neuron tại tầng l.",
    live: "meanE1",
    color: CORAL,
  },
  WNext: {
    label: "Trọng số tầng kế tiếp W⁽ˡ⁺¹⁾",
    desc: "Truyền ngược trách nhiệm sai số từ tầng sau quay về tầng trước tỷ lệ với độ mạnh liên kết!",
    live: "maxW",
    color: ACCENT,
  },
  eNext: {
    label: "Tín hiệu lỗi tầng sau e⁽ˡ⁺¹⁾",
    desc: "Ở tầng cuối (Sigmoid + BCE), e⁽²⁾ = ŷ − y cực kỳ gọn nhẹ.",
    live: "meanE2",
    color: CORAL,
  },
  fPrime: {
    label: "Đạo hàm hàm kích hoạt f'(z⁽ˡ⁾)",
    desc: "Cổng điều tiết dòng chảy đạo hàm: với tanh là (1 − a²), với ReLU là 1 khi z > 0 và 0 khi z ≤ 0.",
    live: "actName",
    color: AMBER,
  },
  dWL: {
    label: "Ma trận đạo hàm ∂J/∂W⁽ˡ⁾",
    desc: "Tích ngoài giữa tín hiệu đi tới a⁽ˡ⁻¹⁾ và tín hiệu lỗi quay lui e⁽ˡ⁾ᵀ.",
    live: "gradNorm",
    color: CORAL,
  },
};

/* ---------------- Playground State ---------------- */

type MlpLabState = {
  datasetKind: MlpDatasetKind;
  hidden: number;
  activation: MlpActivation;
  eta: number;
  seed: number;
  samples: MlpSample[];
  net: MlpParams;
  epoch: number;
  playing: boolean;
};

type MlpLabAction =
  | { type: "dataset"; kind: MlpDatasetKind }
  | { type: "hidden"; h: number }
  | { type: "activation"; act: MlpActivation }
  | { type: "eta"; v: number }
  | { type: "train"; steps: number }
  | { type: "play" }
  | { type: "pause" }
  | { type: "reinit" };

function buildMlpState(
  datasetKind: MlpDatasetKind,
  hidden: number,
  activation: MlpActivation,
  eta: number,
  seed: number,
): MlpLabState {
  return {
    datasetKind,
    hidden,
    activation,
    eta,
    seed,
    samples: makeMlpDataset(datasetKind, 53 + (seed % 7) * 11, 88),
    net: initMlp(hidden, activation, seed),
    epoch: 0,
    playing: false,
  };
}

function initPlayground(): MlpLabState {
  return buildMlpState("xor", 4, "tanh", 0.45, 101);
}

const MAX_EPOCHS = 1200;

function mlpReducer(s: MlpLabState, a: MlpLabAction): MlpLabState {
  switch (a.type) {
    case "dataset":
      return buildMlpState(a.kind, s.hidden, s.activation, s.eta, s.seed);
    case "hidden":
      return buildMlpState(s.datasetKind, a.h, s.activation, s.eta, s.seed);
    case "activation":
      return buildMlpState(s.datasetKind, s.hidden, a.act, s.eta, s.seed);
    case "eta":
      return { ...s, eta: a.v };
    case "reinit":
      return buildMlpState(s.datasetKind, s.hidden, s.activation, s.eta, s.seed + 29);
    case "play":
      return { ...s, playing: true };
    case "pause":
      return { ...s, playing: false };
    case "train": {
      const res = mlpTrainSteps(s.net, s.samples, s.eta, a.steps, 1e-4);
      const nextEpoch = s.epoch + a.steps;
      const done = nextEpoch >= MAX_EPOCHS || res.loss < 0.018;
      return {
        ...s,
        net: res.net,
        epoch: nextEpoch,
        playing: s.playing && !done,
      };
    }
  }
}

/* ---------------- Marching Squares P = 0.5 Curve ---------------- */

function buildHalfContourPath(
  net: MlpParams,
  x0: number,
  y0: number,
  size: number,
  domMin: number,
  domMax: number,
): string {
  const n = 28;
  const grid: number[][] = Array.from({ length: n + 1 }, (_, r) => {
    const py = domMin + ((domMax - domMin) * r) / n;
    return Array.from({ length: n + 1 }, (__, c) => {
      const px = domMin + ((domMax - domMin) * c) / n;
      return mlpPredictProb(net, px, py);
    });
  });

  const sx = (x: number) => x0 + ((x - domMin) / (domMax - domMin)) * size;
  const sy = (y: number) => y0 + size - ((y - domMin) / (domMax - domMin)) * size;
  const level = 0.5;
  const interp = (v1: number, v2: number) => {
    const d = v2 - v1;
    return Math.abs(d) < 1e-9 ? 0.5 : clamp((level - v1) / d, 0, 1);
  };

  let path = "";
  for (let r = 0; r < n; r++) {
    const ya = domMin + ((domMax - domMin) * r) / n;
    const yb = domMin + ((domMax - domMin) * (r + 1)) / n;
    for (let c = 0; c < n; c++) {
      const xa = domMin + ((domMax - domMin) * c) / n;
      const xb = domMin + ((domMax - domMin) * (c + 1)) / n;

      const v00 = grid[r][c];
      const v10 = grid[r][c + 1];
      const v11 = grid[r + 1][c + 1];
      const v01 = grid[r + 1][c];

      const mask =
        (v00 >= level ? 1 : 0) |
        (v10 >= level ? 2 : 0) |
        (v11 >= level ? 4 : 0) |
        (v01 >= level ? 8 : 0);

      if (mask === 0 || mask === 15) continue;

      const bot: [number, number] = [xa + interp(v00, v10) * (xb - xa), ya];
      const rgt: [number, number] = [xb, ya + interp(v10, v11) * (yb - ya)];
      const top: [number, number] = [xa + interp(v01, v11) * (xb - xa), yb];
      const lft: [number, number] = [xa, ya + interp(v00, v01) * (yb - ya)];

      const seg = (p: [number, number], q: [number, number]) => {
        path += `M${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}L${sx(q[0]).toFixed(1)},${sy(q[1]).toFixed(1)}`;
      };

      switch (mask) {
        case 1:
        case 14:
          seg(lft, bot);
          break;
        case 2:
        case 13:
          seg(bot, rgt);
          break;
        case 3:
        case 12:
          seg(lft, rgt);
          break;
        case 4:
        case 11:
          seg(rgt, top);
          break;
        case 5:
          seg(lft, top);
          seg(bot, rgt);
          break;
        case 6:
        case 9:
          seg(bot, top);
          break;
        case 7:
        case 8:
          seg(lft, top);
          break;
        case 10:
          seg(lft, bot);
          seg(rgt, top);
          break;
      }
    }
  }
  return path;
}

/* ---------------- Neural Network Playground Lab Component ---------------- */

const W_SVG = 660;
const H_SVG = 410;
const PLOT_X = 16;
const PLOT_Y = 24;
const PLOT_SIZE = 352;
const DOM_MIN = -2.0;
const DOM_MAX = 2.0;

function MlpPlaygroundLab() {
  const [s, dispatch] = useReducer(mlpReducer, undefined, initPlayground);
  const [hoverNeuron, setHoverNeuron] = useState<number | null>(null);
  const store = useLiveStore();
  const active = useActiveToken();

  useEffect(() => {
    if (!s.playing) return;
    const id = setInterval(() => dispatch({ type: "train", steps: 8 }), 60);
    return () => clearInterval(id);
  }, [s.playing]);

  const evalInfo = useMemo(() => mlpBackprop(s.net, s.samples, 1e-4), [s.net, s.samples]);
  const probe = useMemo(() => mlpForward(s.net, [1.0, -1.0]), [s.net]);

  const maxAbsWeight = useMemo(() => {
    const all = [...s.net.W1[0], ...s.net.W1[1], ...s.net.w2].map(Math.abs);
    return Math.max(...all, 0.25);
  }, [s.net]);

  const gradNorm = useMemo(() => {
    const { dW1, db1, dw2, db2 } = evalInfo.grads;
    const all = [...dW1[0], ...dW1[1], ...db1, ...dw2, db2];
    return Math.sqrt(all.reduce((acc, v) => acc + v * v, 0));
  }, [evalInfo.grads]);

  useEffect(() => {
    store.setValues({
      actName: s.activation === "tanh" ? "tanh(z)" : "ReLU(z)",
      z1Sample: `[${probe.z1.slice(0, 3).map((v) => fmt(v, 2)).join(", ")}${probe.z1.length > 3 ? ", …" : ""}]`,
      a1Sample: `[${probe.a1.slice(0, 3).map((v) => fmt(v, 2)).join(", ")}${probe.a1.length > 3 ? ", …" : ""}]`,
      yHatSample: fmt(probe.yHat, 3),
      b2Val: fmt(s.net.b2, 2),
      maxW: `max|w| = ${fmt(maxAbsWeight, 2)}`,
      meanE1: fmt(evalInfo.meanAbsE1, 3),
      meanE2: fmt(evalInfo.meanAbsE2, 3),
      gradNorm: `‖∇J‖ = ${fmt(gradNorm, 3)}`,
    });
  });

  // 2D decision heatmap cells inside [PLOT_X, PLOT_Y, PLOT_SIZE]
  const gridCells = useMemo(() => {
    const g = 26;
    const cs = PLOT_SIZE / g;
    const cells: { x: number; y: number; size: number; p: number }[] = [];
    for (let r = 0; r < g; r++) {
      const py = DOM_MAX - ((r + 0.5) / g) * (DOM_MAX - DOM_MIN);
      for (let c = 0; c < g; c++) {
        const px = DOM_MIN + ((c + 0.5) / g) * (DOM_MAX - DOM_MIN);
        cells.push({
          x: PLOT_X + c * cs,
          y: PLOT_Y + r * cs,
          size: cs + 0.6,
          p: mlpPredictProb(s.net, px, py),
        });
      }
    }
    return cells;
  }, [s.net]);

  const contourD = useMemo(
    () => buildHalfContourPath(s.net, PLOT_X, PLOT_Y, PLOT_SIZE, DOM_MIN, DOM_MAX),
    [s.net],
  );

  const sx = (x: number) => PLOT_X + ((x - DOM_MIN) / (DOM_MAX - DOM_MIN)) * PLOT_SIZE;
  const sy = (y: number) => PLOT_Y + PLOT_SIZE - ((y - DOM_MIN) / (DOM_MAX - DOM_MIN)) * PLOT_SIZE;

  // Optional hyperplane line of hovered hidden neuron j: W1[0][j]*x1 + W1[1][j]*x2 + b1[j] = 0
  const hoveredLine = useMemo(() => {
    if (hoverNeuron === null || hoverNeuron >= s.net.b1.length) return null;
    const w1 = s.net.W1[0][hoverNeuron];
    const w2 = s.net.W1[1][hoverNeuron];
    const b = s.net.b1[hoverNeuron];
    if (Math.hypot(w1, w2) < 1e-5) return null;
    const pts: [number, number][] = [];
    if (Math.abs(w2) > 1e-5) {
      const yl = -(b + w1 * DOM_MIN) / w2;
      if (yl >= DOM_MIN && yl <= DOM_MAX) pts.push([DOM_MIN, yl]);
      const yr = -(b + w1 * DOM_MAX) / w2;
      if (yr >= DOM_MIN && yr <= DOM_MAX) pts.push([DOM_MAX, yr]);
    }
    if (Math.abs(w1) > 1e-5) {
      const xb = -(b + w2 * DOM_MIN) / w1;
      if (xb > DOM_MIN && xb < DOM_MAX) pts.push([xb, DOM_MIN]);
      const xt = -(b + w2 * DOM_MAX) / w1;
      if (xt > DOM_MIN && xt < DOM_MAX) pts.push([xt, DOM_MAX]);
    }
    return pts.length >= 2 ? [pts[0], pts[1]] : null;
  }, [hoverNeuron, s.net]);

  // Network diagram coordinates on the right side [392 .. 644]
  const inX = 412;
  const hidX = 524;
  const outX = 626;
  const inNodes: [number, number][] = [
    [inX, 148],
    [inX, 266],
  ];
  const hidCount = s.net.b1.length;
  const hidSpan = Math.min(300, Math.max(150, (hidCount - 1) * 44));
  const hidStartY = H_SVG / 2 - hidSpan / 2;
  const hidNodes: [number, number][] = Array.from({ length: hidCount }, (_, j) => [
    hidX,
    hidCount === 1 ? H_SVG / 2 : hidStartY + (j * hidSpan) / (hidCount - 1),
  ]);
  const outNode: [number, number] = [outX, H_SVG / 2];

  const edgeWidth = (w: number) => 0.9 + 4.2 * clamp(Math.abs(w) / maxAbsWeight, 0, 1);
  const edgeOpacity = (w: number) => 0.25 + 0.7 * clamp(Math.abs(w) / maxAbsWeight, 0, 1);

  return (
    <LabShell
      title="Sân chơi Mạng Neural 2 Lớp (2 → H → 1) & Lan truyền Ngược"
      hint="Rê chuột vào từng neuron ẩn hⱼ bên phải để soi nhát cắt tuyến tính riêng của neuron đó!"
      badge={
        <span className="rounded-full bg-green/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-green">
          Acc: {(evalInfo.accuracy * 100).toFixed(0)}% · Epoch {s.epoch}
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
              ▶ Huấn luyện
            </LabButton>
          )}
          <LabButton onClick={() => dispatch({ type: "train", steps: 20 })}>+20 bước</LabButton>
          <LabButton onClick={() => dispatch({ type: "reinit" })}>↺ Khởi tạo lại</LabButton>
        </>
      }
      controls={
        <>
          <div className="text-[12px] font-medium text-ink-2">Bộ dữ liệu phi tuyến:</div>
          <Segmented
            value={s.datasetKind}
            onChange={(kind) => dispatch({ type: "dataset", kind })}
            options={[
              { value: "xor", label: "XOR" },
              { value: "circles", label: "Vòng tròn" },
              { value: "moons", label: "Hai vầng trăng" },
            ]}
          />

          <div className="pt-1 text-[12px] font-medium text-ink-2">Hàm kích hoạt tầng ẩn:</div>
          <Segmented
            value={s.activation}
            onChange={(act) => dispatch({ type: "activation", act })}
            options={[
              { value: "tanh", label: "tanh(z)" },
              { value: "relu", label: "ReLU max(0, z)" },
            ]}
          />

          <Slider
            label="Số neuron ẩn"
            tex="H"
            value={s.hidden}
            min={2}
            max={8}
            step={1}
            format={(v) => `${Math.round(v)} neuron`}
            onChange={(v) => dispatch({ type: "hidden", h: Math.round(v) })}
          />
          <Slider
            label="Learning rate"
            tex="\eta"
            value={s.eta}
            min={0.05}
            max={1.2}
            step={0.05}
            format={(v) => v.toFixed(2)}
            onChange={(v) => dispatch({ type: "eta", v })}
          />
        </>
      }
      stats={[
        {
          label: "Kiến trúc mạng",
          value: `2 → ${s.hidden} (${s.activation}) → 1`,
          tok: "fAct",
          color: PURPLE,
        },
        {
          label: "Tổng số tham số",
          value: `${2 * s.hidden + s.hidden + s.hidden + 1}`,
          tok: "WL",
        },
        {
          label: "BCE Loss J(W, b)",
          value: fmt(evalInfo.loss, 3),
          color: CORAL,
        },
        {
          label: "Tín hiệu lỗi |e⁽¹⁾| TB",
          value: fmt(evalInfo.meanAbsE1, 3),
          tok: "eL",
          color: CORAL,
        },
        {
          label: "Chuẩn Gradient ‖∇J‖",
          value: fmt(gradNorm, 3),
          tok: "dWL",
          color: ACCENT,
        },
      ]}
    >
      <svg viewBox={`0 0 ${W_SVG} ${H_SVG}`} className="block w-full select-none">
        <defs>
          <clipPath id="mlp-plot-clip">
            <rect x={PLOT_X} y={PLOT_Y} width={PLOT_SIZE} height={PLOT_SIZE} rx={16} />
          </clipPath>
        </defs>

        {/* ============ LEFT: 2D Non-linear Decision Boundary Grid ============ */}
        <g clipPath="url(#mlp-plot-clip)">
          {gridCells.map((c, idx) => {
            const conf = Math.abs(c.p - 0.5) * 2;
            return (
              <rect
                key={idx}
                x={c.x}
                y={c.y}
                width={c.size}
                height={c.size}
                fill={c.p >= 0.5 ? ACCENT : CORAL}
                fillOpacity={0.04 + 0.3 * conf}
              />
            );
          })}

          {/* Axes */}
          <line
            x1={PLOT_X}
            y1={sy(0)}
            x2={PLOT_X + PLOT_SIZE}
            y2={sy(0)}
            stroke="var(--line)"
            strokeDasharray="3 3"
          />
          <line
            x1={sx(0)}
            y1={PLOT_Y}
            x2={sx(0)}
            y2={PLOT_Y + PLOT_SIZE}
            stroke="var(--line)"
            strokeDasharray="3 3"
          />

          {/* Non-linear P = 0.5 boundary curve */}
          <path d={contourD} fill="none" stroke="var(--ink)" strokeWidth={2.2} />

          {/* Hovered hidden neuron's linear fold line */}
          {hoveredLine && (
            <line
              x1={sx(hoveredLine[0][0])}
              y1={sy(hoveredLine[0][1])}
              x2={sx(hoveredLine[1][0])}
              y2={sy(hoveredLine[1][1])}
              stroke={PURPLE}
              strokeWidth={2.4}
              strokeDasharray="6 4"
            />
          )}

          {/* Dataset scatter points */}
          {s.samples.map((pt, idx) => (
            <circle
              key={idx}
              cx={sx(pt.x1)}
              cy={sy(pt.x2)}
              r={4.6}
              fill={pt.y === 1 ? ACCENT : CORAL}
              stroke="var(--surface)"
              strokeWidth={1.6}
            />
          ))}
        </g>

        {/* Plot border */}
        <rect
          x={PLOT_X}
          y={PLOT_Y}
          width={PLOT_SIZE}
          height={PLOT_SIZE}
          rx={16}
          fill="none"
          stroke="var(--line)"
        />
        <text
          x={PLOT_X + PLOT_SIZE / 2}
          y={PLOT_Y + PLOT_SIZE + 19}
          textAnchor="middle"
          className="fill-muted font-mono text-[10.5px]"
        >
          Miền quyết định phi tuyến P(ŷ=1 | x) = 0.5
        </text>

        {/* ============ RIGHT: Live Neural Network Weight Diagram ============ */}
        <text
          x={(inX + outX) / 2}
          y={20}
          textAnchor="middle"
          className="fill-muted font-mono text-[10.5px]"
        >
          Trọng số trực tiếp: Xanh (+) · Cam (−)
        </text>

        {/* Layer 1 Edges: Input i → Hidden j */}
        {inNodes.map(([ix, iy], i) =>
          hidNodes.map(([hx, hy], j) => {
            const w = s.net.W1[i][j];
            const isHovered = hoverNeuron === j;
            return (
              <line
                key={`w1-${i}-${j}`}
                x1={ix}
                y1={iy}
                x2={hx}
                y2={hy}
                stroke={w >= 0 ? ACCENT : CORAL}
                strokeWidth={isHovered || active === "WL" ? edgeWidth(w) + 1.2 : edgeWidth(w)}
                strokeOpacity={
                  hoverNeuron !== null && !isHovered ? 0.14 : edgeOpacity(w)
                }
                strokeLinecap="round"
              />
            );
          }),
        )}

        {/* Layer 2 Edges: Hidden j → Output */}
        {hidNodes.map(([hx, hy], j) => {
          const w = s.net.w2[j];
          const isHovered = hoverNeuron === j;
          return (
            <line
              key={`w2-${j}`}
              x1={hx}
              y1={hy}
              x2={outNode[0]}
              y2={outNode[1]}
              stroke={w >= 0 ? ACCENT : CORAL}
              strokeWidth={
                isHovered || active === "WL" || active === "WNext"
                  ? edgeWidth(w) + 1.2
                  : edgeWidth(w)
              }
              strokeOpacity={hoverNeuron !== null && !isHovered ? 0.14 : edgeOpacity(w)}
              strokeLinecap="round"
            />
          );
        })}

        {/* Input Nodes x1, x2 */}
        {inNodes.map(([ix, iy], i) => (
          <g key={`in-${i}`} transform={`translate(${ix}, ${iy})`}>
            <circle r={16} fill="var(--surface)" stroke="var(--ink)" strokeWidth={1.8} />
            <text y={4} textAnchor="middle" className="fill-ink font-mono text-[11px] font-semibold">
              x{i + 1}
            </text>
          </g>
        ))}

        {/* Hidden Nodes h_1 .. h_H */}
        {hidNodes.map(([hx, hy], j) => {
          const isHovered = hoverNeuron === j;
          const b = s.net.b1[j];
          return (
            <g
              key={`hid-${j}`}
              transform={`translate(${hx}, ${hy})`}
              className="cursor-pointer"
              onMouseEnter={() => setHoverNeuron(j)}
              onMouseLeave={() => setHoverNeuron(null)}
            >
              {isHovered && <circle r={20} fill={PURPLE} opacity={0.18} />}
              <circle
                r={14.5}
                fill="var(--surface)"
                stroke={isHovered || active === "eL" ? PURPLE : b >= 0 ? ACCENT : CORAL}
                strokeWidth={isHovered ? 2.6 : 2}
              />
              <text
                y={3.8}
                textAnchor="middle"
                className="fill-ink font-mono text-[10.5px] font-semibold"
              >
                h{j + 1}
              </text>
            </g>
          );
        })}

        {/* Output Node y_hat */}
        <g transform={`translate(${outNode[0]}, ${outNode[1]})`}>
          <circle
            r={17}
            fill="var(--surface)"
            stroke={active === "eNext" ? CORAL : GREEN}
            strokeWidth={2.3}
          />
          <text y={4} textAnchor="middle" className="fill-ink font-mono text-[11.5px] font-semibold">
            ŷ
          </text>
        </g>

        {/* Layer labels at bottom right */}
        <text x={inX} y={PLOT_Y + PLOT_SIZE + 19} textAnchor="middle" className="fill-muted font-mono text-[10px]">
          Đầu vào
        </text>
        <text x={hidX} y={PLOT_Y + PLOT_SIZE + 19} textAnchor="middle" className="fill-muted font-mono text-[10px]">
          Ẩn ({s.hidden})
        </text>
        <text x={outX} y={PLOT_Y + PLOT_SIZE + 19} textAnchor="middle" className="fill-muted font-mono text-[10px]">
          Sigmoid
        </text>
      </svg>
    </LabShell>
  );
}

/* ---------------- Complete Lesson Data ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Ở ba chương trước, cả Perceptron, Logistic Regression lẫn Softmax Regression đều bị đóng khung trong{" "}
        <strong>ranh giới phẳng</strong>: chúng hoàn toàn bất lực trước những cấu trúc dữ liệu đan cài phi tuyến như{" "}
        <strong>cổng XOR</strong>, <strong>hai vòng tròn đồng tâm</strong> hay <strong>hai vầng trăng khuyết</strong>.
      </P>
      <P>
        <strong>Multi-layer Perceptron (MLP)</strong> phá vỡ giới hạn đó bằng cách chèn một hoặc nhiều{" "}
        <strong>tầng ẩn (hidden layers)</strong> đi kèm hàm kích hoạt phi tuyến (<Tex>{"\\tanh"}</Tex>,{" "}
        <Tex>{"\\text{ReLU}"}</Tex>). Mỗi neuron ẩn tự học một nhát cắt siêu phẳng riêng; sau đó tầng đầu ra tổ hợp các
        nhát cắt ấy để <strong>uốn cong, gấp khúc không gian</strong> thành bất kỳ hình dạng miền quyết định nào!
      </P>
      <Callout title="Lan truyền ngược (Backpropagation) — Động cơ của kỷ nguyên Deep Learning">
        Làm sao huấn luyện hàng triệu trọng số nằm sâu bên trong mạng khi không có nhãn “đúng/sai” trực tiếp cho từng
        neuron ẩn? Thuật toán <strong>Backpropagation</strong> (Rumelhart, Hinton & Williams, 1986) áp dụng quy tắc đạo
        hàm hàm hợp theo chiều ngược từ đầu ra về đầu vào, phân bổ chính xác “trách nhiệm sai số”{" "}
        <Tex>{"\\mathbf{e}^{(l)}"}</Tex> cho từng liên kết chỉ trong một lượt quét ngược duy nhất!
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Định lý Xấp xỉ Phổ quát (Universal Approximation Theorem)",
      tex: "\\forall g \\in C([a,b]^d),\\; \\forall \\varepsilon > 0,\\; \\exists H:\\; \\|\\hat{g}_{\\text{MLP}} - g\\|_\\infty < \\varepsilon",
      body: "Định lý Cybenko–Hornik khẳng định chỉ cần 1 tầng ẩn duy nhất với đủ số neuron H và hàm kích hoạt phi tuyến không phải đa thức, MLP có thể xấp xỉ bất kỳ hàm liên tục nào trên miền đóng với độ chính xác tùy ý!",
    },
    {
      title: "Lựa chọn Hàm Kích hoạt: Sigmoid vs tanh vs ReLU",
      tex: "\\tanh(z) \\in (-1, 1), \\qquad \\operatorname{ReLU}(z) = \\max(0, z)",
      body: "Sigmoid bị lệch tâm dương và đạo hàm tối đa chỉ 0.25 gây triệt tiêu gradient. Hàm tanh đối xứng quanh 0 (đạo hàm đạt 1 tại 0) mượt mà cho mạng nhỏ; còn ReLU có đạo hàm bằng 1 suốt miền dương nên không bão hòa và tính toán cực nhanh.",
    },
    {
      title: "Phá vỡ Đối xứng (Symmetry Breaking) & Khởi tạo Xavier / He",
      tex: "W_{ij} \\sim \\mathcal{N}\\!\\left(0,\\, \\frac{1}{d_{\\text{in}}}\\right) \\;(\\text{Xavier}) \\quad\\text{vs}\\quad \\mathcal{N}\\!\\left(0,\\, \\frac{2}{d_{\\text{in}}}\\right) \\;(\\text{He - ReLU})",
      body: "Khác hẳn Logistic Regression (khởi tạo w = 0 vẫn chạy tốt), nếu khởi tạo W = 0 trong MLP thì mọi neuron ẩn sẽ học giống hệt nhau mãi mãi! Khởi tạo phương sai chuẩn hóa theo số đầu vào giữ biên độ tín hiệu ổn định qua nhiều lớp.",
    },
    {
      title: "Kiểm tra Đạo hàm Số học (Numerical Gradient Checking)",
      tex: "\\frac{\\partial J}{\\partial \\theta_k} \\approx \\frac{J(\\theta + \\varepsilon\\mathbf{e}_k) - J(\\theta - \\varepsilon\\mathbf{e}_k)}{2\\varepsilon} \\quad (\\varepsilon = 10^{-5})",
      body: "Sai phân trung tâm tốn O(M²) nên không thể dùng để huấn luyện, nhưng có sai số bậc O(ε²) cực nhỏ — là bài test vàng (Bài 14 sách MLCB) để xác minh code Backpropagation viết tay không bị sai dấu hay lệch chiều ma trận!",
    },
  ],

  formulas: [
    {
      title: "Lan truyền thẳng qua từng tầng (Forward Propagation)",
      caption: "Biến đổi tuần tự từ dữ liệu thô a⁽⁰⁾ = x sang biểu diễn ẩn phi tuyến rồi tới dự đoán cuối",
      tex: "\\tok{zL}{\\mathbf{z}^{(l)}} = \\tok{WL}{\\mathbf{W}^{(l)T}}\\tok{aPrev}{\\mathbf{a}^{(l-1)}} + \\tok{bL}{\\mathbf{b}^{(l)}}, \\qquad \\tok{aL}{\\mathbf{a}^{(l)}} = \\tok{fAct}{f}\\big(\\tok{zL}{\\mathbf{z}^{(l)}}\\big)",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao nếu bỏ hàm kích hoạt phi tuyến <Tex>{"f(\\cdot)"}</Tex> (hoặc dùng hàm tuyến tính{" "}
              <Tex>{"f(z) = z"}</Tex>), một mạng sâu 50 tầng lại sụp đổ về đúng 1 tầng tuyến tính duy nhất?
            </>
          ),
          answer: (
            <>
              Giả sử <Tex>{"\\mathbf{a}^{(1)} = \\mathbf{W}^{(1)T}\\mathbf{x} + \\mathbf{b}^{(1)}"}</Tex> không qua hàm
              phi tuyến, khi đưa tiếp vào tầng 2 ta có:{" "}
              <Tex>{"\\mathbf{z}^{(2)} = \\mathbf{W}^{(2)T}(\\mathbf{W}^{(1)T}\\mathbf{x} + \\mathbf{b}^{(1)}) + \\mathbf{b}^{(2)} = (\\mathbf{W}^{(1)}\\mathbf{W}^{(2)})^T\\mathbf{x} + (\\mathbf{W}^{(2)T}\\mathbf{b}^{(1)} + \\mathbf{b}^{(2)})"}</Tex>.
              Tích của bao nhiêu ma trận vẫn chỉ là <strong>một ma trận duy nhất <Tex>{"\\tilde{\\mathbf{W}}"}</Tex></strong>!
              Chính hàm phi tuyến <Tex>{"f"}</Tex> bẻ gãy tính kết hợp đại số tuyến tính để tạo ra ranh giới cong.
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao trong quá trình truyền thẳng khi huấn luyện, mạng bắt buộc phải tốn RAM/VRAM để lưu giữ các
              vector trung gian <Tex>{"\\mathbf{z}^{(l)}, \\mathbf{a}^{(l)}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Vì ở lượt truyền ngược ngay sau đó, đạo hàm tầng <Tex>{"l"}</Tex> cần trực tiếp{" "}
              <Tex>{"f'(\\mathbf{z}^{(l)})"}</Tex> và <Tex>{"\\mathbf{a}^{(l-1)}"}</Tex>! Đó là lý do huấn luyện{" "}
              (<code>model.train()</code>) luôn tốn bộ nhớ GPU gấp nhiều lần lúc suy luận (<code>torch.no_grad()</code>).
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Giải hoàn chỉnh cổng XOR bằng mạng 2 → 2 (ReLU) → 1 tính nhẩm bằng tay!",
          scenario: (
            <>
              Xây dựng tường minh trọng số của MLP 2 neuron ẩn ReLU giải đúng 100% cả 4 điểm{" "}
              <Tex>{"(0,0)\\to 0,\\; (1,1)\\to 0,\\; (1,0)\\to 1,\\; (0,1)\\to 1"}</Tex>.
            </>
          ),
          steps: [
            <>
              Chọn <Tex>{"h_1 = \\operatorname{ReLU}(x_1 + x_2 - 0)"}</Tex> và{" "}
              <Tex>{"h_2 = \\operatorname{ReLU}(x_1 + x_2 - 1)"}</Tex>.
            </>,
            <>
              Tính cặp <Tex>{"(h_1, h_2)"}</Tex> cho 4 điểm: tại <Tex>{"(0,0) \\to (0, 0)"}</Tex>; tại{" "}
              <Tex>{"(1,0)"}</Tex> và <Tex>{"(0,1) \\to (1, 0)"}</Tex>; tại <Tex>{"(1,1) \\to (2, 1)"}</Tex>!
            </>,
            <>
              Tầng ra lấy tổ hợp <Tex>{"z^{(2)} = h_1 - 2h_2"}</Tex>: hai điểm <Tex>{"(0,0)"}</Tex> và{" "}
              <Tex>{"(1,1)"}</Tex> cùng cho <Tex>{"z^{(2)} = 0"}</Tex>, còn <Tex>{"(1,0)"}</Tex> và{" "}
              <Tex>{"(0,1)"}</Tex> cùng cho <Tex>{"z^{(2)} = +1"}</Tex> — đã tách rời tuyến tính hoàn toàn!
            </>,
          ],
          result: (
            <>
              Tầng ẩn gấp đôi không gian làm điểm <Tex>{"(1,1)"}</Tex> gập chồng về mức <Tex>{"0"}</Tex>, giúp tầng đầu
              ra phân tách dễ dàng!
            </>
          ),
        },
        {
          title: "Truyền thẳng số thực trên mạng 2 → 2 (tanh) → 1 (Sigmoid)",
          scenario: (
            <>
              Cho <Tex>{"\\mathbf{x} = [1, -1]^T"}</Tex>,{" "}
              <Tex>{"\\mathbf{W}^{(1)} = \\begin{bmatrix}1 & -1\\\\ -1 & 1\\end{bmatrix},\\; \\mathbf{b}^{(1)} = [0, 0]^T"}</Tex>,{" "}
              <Tex>{"\\mathbf{w}^{(2)} = [2, 2]^T,\\; b^{(2)} = -1"}</Tex>.
            </>
          ),
          steps: [
            <>
              <Tex>{"\\mathbf{z}^{(1)} = \\mathbf{W}^{(1)T}\\mathbf{x} = [2,\\, -2]^T"}</Tex>.
            </>,
            <>
              Qua <Tex>{"\\tanh"}</Tex>: <Tex>{"\\mathbf{a}^{(1)} = [\\tanh(2),\\, \\tanh(-2)]^T \\approx [0.964,\\, -0.964]^T"}</Tex>.
            </>,
            <>
              Tầng ra: <Tex>{"z^{(2)} = 2(0.964) + 2(-0.964) - 1 = -1 \\implies \\hat{y} = \\sigma(-1) \\approx 0.269"}</Tex>.
            </>,
          ],
          result: (
            <>
              Mạng xuất xác suất dự đoán <Tex>{"\\hat{y} \\approx 0.269"}</Tex> (nghiêng về lớp 0).
            </>
          ),
        },
      ],
    },
    {
      title: "Tín hiệu lỗi Lan truyền ngược (Backpropagation Error Signal)",
      caption: "Truyền ngược sai số qua ma trận chuyển vị W⁽ˡ⁺¹⁾ rồi nhân từng phần tử với đạo hàm kích hoạt f'",
      tex: "\\tok{eL}{\\mathbf{e}^{(l)}} = \\big(\\tok{WNext}{\\mathbf{W}^{(l+1)}}\\tok{eNext}{\\mathbf{e}^{(l+1)}}\\big) \\odot \\tok{fPrime}{f'\\big(\\mathbf{z}^{(l)}\\big)}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao ở lượt truyền thẳng ta nhân với <Tex>{"\\mathbf{W}^{(l+1)T}"}</Tex>, còn ở lượt truyền ngược lỗi
              ta lại nhân với chính <Tex>{"\\mathbf{W}^{(l+1)}"}</Tex> (không chuyển vị)?
            </>
          ),
          answer: (
            <>
              Vì ở lượt đi xuôi, neuron ẩn <Tex>{"i"}</Tex> gửi tín hiệu sang mọi neuron đầu ra <Tex>{"k"}</Tex> qua các
              trọng số <Tex>{"w_{ik}^{(l+1)}"}</Tex> (<Tex>{"z_k^{(l+1)} = \\sum_i w_{ik}^{(l+1)} a_i^{(l)} + b_k"}</Tex>).
              Theo quy tắc dây chuyền đa biến, tổng trách nhiệm sai số đổ ngược về <Tex>{"a_i^{(l)}"}</Tex> bằng tổng có
              trọng số của mọi lỗi đầu ra mà nó gây ra:{" "}
              <Tex>{"\\frac{\\partial J}{\\partial a_i^{(l)}} = \\sum_k w_{ik}^{(l+1)} e_k^{(l+1)}"}</Tex> — viết dưới
              dạng ma trận chính xác là tích với <Tex>{"\\mathbf{W}^{(l+1)}"}</Tex>! Cuối cùng nhân Hadamard{" "}
              <Tex>{"\\odot f'(\\mathbf{z}^{(l)})"}</Tex> để đi xuyên ngược qua cổng kích hoạt về <Tex>{"\\mathbf{z}^{(l)}"}</Tex>.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính tay tín hiệu lỗi ngược từ đầu ra về 2 neuron ẩn",
          scenario: (
            <>
              Giả sử mẫu có nhãn thật <Tex>{"y = 1"}</Tex>, đầu ra mạng đạt <Tex>{"\\hat{y} = 0.8"}</Tex>, trọng số tầng
              2 là <Tex>{"\\mathbf{w}^{(2)} = [1.5,\\, -2.0]^T"}</Tex>, và tầng ẩn <Tex>{"\\tanh"}</Tex> đang có{" "}
              <Tex>{"\\mathbf{a}^{(1)} = [0.6,\\, 0.0]^T"}</Tex>.
            </>
          ),
          steps: [
            <>
              Lỗi tại tầng ra (Sigmoid + BCE): <Tex>{"e^{(2)} = \\hat{y} - y = 0.8 - 1.0 = -0.2"}</Tex>.
            </>,
            <>
              Đạo hàm <Tex>{"\\tanh'(z_j) = 1 - (a_j^{(1)})^2"}</Tex> cho vector{" "}
              <Tex>{"f'(\\mathbf{z}^{(1)}) = [1 - 0.36,\\; 1 - 0] = [0.64,\\; 1.00]^T"}</Tex>.
            </>,
            <>
              Nhân ngược và nhân từng phần tử:{" "}
              <Tex>{"\\mathbf{e}^{(1)} = \\big([1.5,\\, -2.0]^T \\cdot (-0.2)\\big) \\odot [0.64,\\, 1.00]^T = [-0.30 \\times 0.64,\\; +0.40 \\times 1.00]^T = [-0.192,\\; +0.400]^T"}</Tex>.
            </>,
          ],
          result: (
            <>
              Neuron ẩn 1 có trọng số dương vào đầu ra nên cần <strong>tăng</strong> (<Tex>{"e_1 < 0"}</Tex>), còn neuron
              ẩn 2 có trọng số âm nên cần <strong>giảm</strong> (<Tex>{"e_2 > 0"}</Tex>) để đẩy <Tex>{"\\hat{y}"}</Tex>{" "}
              lên sát <Tex>{"1"}</Tex>!
            </>
          ),
        },
        {
          title: "Thấy tận mắt hiện tượng Neuron Chết (Dying ReLU) qua công thức e⁽ˡ⁾",
          scenario: (
            <>
              Một bước cập nhật với tốc độ học <Tex>{"\\eta"}</Tex> quá lớn lỡ đẩy hệ số chệch <Tex>{"b_j^{(1)} = -50"}</Tex>{" "}
              khiến <Tex>{"z_j^{(1)} < 0"}</Tex> trên toàn bộ mọi mẫu huấn luyện. Chuyện gì xảy ra ở mọi epoch tiếp theo?
            </>
          ),
          steps: [
            <>
              Vì <Tex>{"z_j^{(1)} < 0"}</Tex> với mọi mẫu nên <Tex>{"\\operatorname{ReLU}'(z_j^{(1)}) = 0"}</Tex> tuyệt đối.
            </>,
            <>
              Suy ra <Tex>{"e_j^{(1)} = (\\dots) \\times 0 = 0"}</Tex> trên mọi mẫu → đạo hàm của mọi trọng số đi vào
              neuron <Tex>{"j"}</Tex> bằng <Tex>{"0"}</Tex> vĩnh viễn!
            </>,
          ],
          result: (
            <>
              Neuron đó bị “chết lâm sàng” không bao giờ tỉnh lại được; khắc phục bằng Learning Rate vừa phải, khởi tạo
              He hoặc dùng <strong>Leaky ReLU / GELU</strong> (<Tex>{"f'(z) \\neq 0"}</Tex> khi <Tex>{"z < 0"}</Tex>).
            </>
          ),
        },
      ],
    },
    {
      title: "Đạo hàm theo Ma trận Trọng số & Bias (Bài 14 MLCB)",
      caption: "Mỗi cạnh trọng số wᵢⱼ cập nhật dựa hoàn toàn vào hai đầu mút cục bộ: tín hiệu đi aᵢ nhân lỗi về eⱼ",
      tex: "\\tok{dWL}{\\frac{\\partial J}{\\partial \\mathbf{W}^{(l)}}} = \\tok{aPrev}{\\mathbf{a}^{(l-1)}}\\tok{eL}{\\mathbf{e}^{(l)T}}, \\qquad \\frac{\\partial J}{\\partial \\tok{bL}{\\mathbf{b}^{(l)}}} = \\tok{eL}{\\mathbf{e}^{(l)}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao công thức tích ngoài <Tex>{"\\mathbf{a}^{(l-1)}\\mathbf{e}^{(l)T}"}</Tex> lại cực kỳ thân thiện
              với phần cứng nhân ma trận song song (GPU / TPU)?
            </>
          ),
          answer: (
            <>
              Khi gộp một Mini-batch gồm <Tex>{"B"}</Tex> mẫu thành ma trận kích hoạt{" "}
              <Tex>{"\\mathbf{A}^{(l-1)} \\in \\mathbb{R}^{d_{l-1} \\times B}"}</Tex> và ma trận lỗi{" "}
              <Tex>{"\\mathbf{E}^{(l)} \\in \\mathbb{R}^{d_l \\times B}"}</Tex>, trung bình đạo hàm trên cả lô quy gọn
              thành <strong>đúng một phép nhân ma trận GEMM duy nhất</strong>:{" "}
              <Tex>{"\\frac{1}{B}\\mathbf{A}^{(l-1)}\\mathbf{E}^{(l)T}"}</Tex> — tận dụng gần 100% công suất Tensor
              Cores của GPU!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính ma trận cập nhật ∂J/∂W⁽¹⁾ từ tích ngoài trên 1 mẫu",
          scenario: (
            <>
              Tiếp nối ví dụ trên với đầu vào <Tex>{"\\mathbf{a}^{(0)} = \\mathbf{x} = [2.0,\\, -1.0]^T"}</Tex> và lỗi
              tầng ẩn vừa tìm được <Tex>{"\\mathbf{e}^{(1)} = [-0.192,\\, +0.400]^T"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tích ngoài cột nhân hàng <Tex>{"(2 \\times 1) \\cdot (1 \\times 2)"}</Tex>:{" "}
              <Tex>{"\\frac{\\partial \\ell}{\\partial \\mathbf{W}^{(1)}} = \\begin{bmatrix}2.0\\\\ -1.0\\end{bmatrix}\\begin{bmatrix}-0.192 & 0.400\\end{bmatrix} = \\begin{bmatrix}-0.384 & +0.800\\\\ +0.192 & -0.400\\end{bmatrix}"}</Tex>.
            </>,
            <>
              Đạo hàm theo bias: <Tex>{"\\frac{\\partial \\ell}{\\partial \\mathbf{b}^{(1)}} = \\mathbf{e}^{(1)} = [-0.192,\\, +0.400]^T"}</Tex>.
            </>,
          ],
          result: (
            <>
              Cả 4 trọng số và 2 hệ số chệch của tầng ẩn được định lượng chính xác để giảm trực tiếp lỗi đầu ra!
            </>
          ),
        },
        {
          title: "So sánh chi phí tính toán: Sai phân số học vs Backpropagation trên mạng 1 triệu tham số",
          scenario: (
            <>
              Mạng có <Tex>{"M = 10^6"}</Tex> trọng số. Mỗi lượt truyền thẳng tốn <Tex>{"1\\text{ ms}"}</Tex>. So sánh
              thời gian tính <strong>1 bước gradient</strong> bằng sai phân số học và bằng Backpropagation.
            </>
          ),
          steps: [
            <>
              <strong>Sai phân trung tâm:</strong> phải nhích từng trọng số một nên cần <Tex>{"2M = 2{,}000{,}000"}</Tex>{" "}
              lượt truyền thẳng <Tex>{"\\implies 2{,}000\\text{ giây} \\approx 33.3\\text{ phút}"}</Tex> chỉ cho{" "}
              <strong>1 bước lặp</strong>!
            </>,
            <>
              <strong>Backpropagation:</strong> tốn 1 lượt đi xuôi + 1 lượt đi ngược tương đương (~2× truyền thẳng) ={" "}
              <strong><Tex>{"3\\text{ ms}"}</Tex></strong> cho toàn bộ <Tex>{"10^6"}</Tex> đạo hàm!
            </>,
          ],
          result: (
            <>
              Backpropagation nhanh hơn xấp xỉ <strong>tỷ lệ thuận với số tham số <Tex>{"M"}</Tex></strong> (hơn{" "}
              <strong>600,000 lần</strong> trên mạng 1 triệu tham số) — biến việc huấn luyện mạng tỷ tham số thành khả thi!
            </>
          ),
        },
      ],
    },
  ],

  lab: <MlpPlaygroundLab />,

  experiments: [
    <>
      Trên dữ liệu <strong>XOR</strong> với <Tex>{"H = 4"}</Tex> và <code>tanh(z)</code>, bấm{" "}
      <strong>▶ Huấn luyện</strong>: quan sát hai dải chéo dần khép lại tạo thành miền quyết định cong tách hoàn hảo 4
      góc phần tư với độ chính xác <strong>100%</strong>!
    </>,
    <>
      Rê chuột lần lượt lên từng nút tròn <strong>h₁, h₂, h₃, h₄</strong> ở sơ đồ mạng bên phải: đường đứt nét tím hiện
      lên trên đồ thị bên trái cho bạn thấy <em>chính xác nhát cắt phẳng</em> mà từng neuron ẩn đang đảm nhiệm!
    </>,
    <>
      Đổi bộ dữ liệu sang <strong>Vòng tròn đồng tâm</strong>: thử đặt <Tex>{"H = 2"}</Tex> neuron ẩn rồi huấn luyện! Bạn
      sẽ thấy 2 đường thẳng không thể vây kín một hình tròn (tối đa chỉ hở 1 phía), nhưng nâng lên{" "}
      <Tex>{"H = 4"}</Tex> hoặc <Tex>{"H = 6"}</Tex> lập tức tạo thành đa giác khép kín bao trọn tâm!
    </>,
    <>
      Chọn <strong>Hai vầng trăng</strong> và chuyển đổi qua lại giữa <code>tanh(z)</code> (đường phân cách uốn lượn chữ
      S trơn mượt) và <code>ReLU</code> (đường phân cách ghép từ các đoạn gấp khúc đa giác sắc nét)!
    </>,
  ],

  applications: [
    {
      field: "Khối Xây dựng Cốt lõi của Transformer",
      title: "Position-wise Feed-Forward Network (FFN / SwiGLU MLP)",
      formulaLink: "\\operatorname{FFN}(\\mathbf{x}) = \\mathbf{W}_2\\,\\operatorname{GELU}(\\mathbf{W}_1\\mathbf{x} + \\mathbf{b}_1) + \\mathbf{b}_2",
      description:
        "Trong mọi mô hình GPT, Claude và Gemini, hơn 2/3 tổng số tham số nằm ở các khối MLP 2 lớp đặt xen kẽ sau mỗi tầng Attention, đóng vai trò như bộ nhớ khóa–giá trị lưu trữ tri thức thế giới.",
    },
    {
      field: "Đồ họa Máy tính & Vật lý Lượng tử",
      title: "Biểu diễn Hàm Ẩn (Implicit Neural Representations / SIREN / NeRF)",
      formulaLink: "(\\mathbf{x}, \\mathbf{d}) \\xrightarrow{\\text{MLP 8 lớp}} (\\text{RGB},\\, \\sigma)",
      description:
        "Một mạng MLP thuần túy nhận đầu vào là tọa độ không gian 3D (x, y, z) có thể mã hóa liên tục toàn bộ bức tượng, trường âm thanh hay nghiệm phương trình vi phân đạo hàm riêng (PINNs).",
    },
    {
      field: "Dữ liệu Bảng & Hệ thống Gợi ý",
      title: "Wide & Deep / DeepFM trong xếp hạng YouTube & Thương mại điện tử",
      formulaLink: "\\hat{y} = \\sigma\\big(\\mathbf{w}_{\\text{wide}}^T\\mathbf{x} + \\mathbf{w}_{\\text{deep}}^T \\mathbf{a}^{(L)}_{\\text{MLP}}\\big)",
      description:
        "Kết hợp nhánh tuyến tính ghi nhớ tương tác đặc trưng cụ thể với nhánh MLP nhiều lớp học tổ hợp phi tuyến bậc cao giữa hồ sơ người dùng và ngữ cảnh sản phẩm.",
    },
  ],

  exercises: [
    {
      title: "Bẫy kinh điển: Chứng minh khởi tạo toàn bộ trọng số bằng 0 làm hỏng MLP!",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\mathbf{W}^{(1)} = \\mathbf{0},\\; \\mathbf{w}^{(2)} = \\mathbf{0} \\implies h_1(t) = h_2(t) = \\dots = h_H(t),\\; \\forall t",
      sourceNote: "Bài 14: Multi-layer Perceptron — machinelearningcoban.com",
      problem: (
        <>
          Trong Logistic Regression, khởi tạo <Tex>{"\\mathbf{w}_0 = \\mathbf{0}"}</Tex> hoạt động hoàn hảo. Hãy chứng
          minh nếu khởi tạo <Tex>{"\\mathbf{W}^{(1)} = \\mathbf{0}"}</Tex>, <Tex>{"\\mathbf{b}^{(1)} = \\mathbf{0}"}</Tex>{" "}
          và <Tex>{"\\mathbf{w}^{(2)} = \\mathbf{0}"}</Tex> (hoặc thậm chí <Tex>{"\\mathbf{w}^{(2)} = c\\mathbf{1}"}</Tex>{" "}
          bằng nhau khác 0) trong mạng MLP có hàm kích hoạt <Tex>{"\\tanh"}</Tex>, mạng sẽ không bao giờ học được XOR!
        </>
      ),
      hint: (
        <>
          Tính <Tex>{"\\mathbf{a}^{(1)}"}</Tex> ở bước 1 và so sánh đạo hàm nhận được của mọi neuron ẩn <Tex>{"j = 1..H"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          <strong>Trường hợp 1 (<Tex>{"\\mathbf{W}^{(1)} = \\mathbf{0}, \\mathbf{w}^{(2)} = \\mathbf{0}"}</Tex>):</strong>{" "}
          ở bước đầu, <Tex>{"\\mathbf{z}^{(1)} = \\mathbf{0} \\implies \\mathbf{a}^{(1)} = \\tanh(\\mathbf{0}) = \\mathbf{0}"}</Tex>.
          Khi đó <Tex>{"\\frac{\\partial J}{\\partial \\mathbf{w}^{(2)}} = e^{(2)}\\mathbf{a}^{(1)} = \\mathbf{0}"}</Tex>{" "}
          và <Tex>{"\\mathbf{e}^{(1)} = (\\mathbf{w}^{(2)} e^{(2)}) \\odot f'(\\mathbf{0}) = \\mathbf{0}"}</Tex> — chỉ
          có duy nhất <Tex>{"b^{(2)}"}</Tex> thay đổi, toàn bộ mạng kẹt cứng ở 0 mãi mãi!
        </>,
        <>
          <strong>Trường hợp 2 (khởi tạo mọi cột của <Tex>{"\\mathbf{W}^{(1)}"}</Tex> bằng cùng hằng số <Tex>{"c \\neq 0"}</Tex>):</strong>{" "}
          mọi neuron ẩn tính ra cùng <Tex>{"a_1^{(1)} = \\dots = a_H^{(1)}"}</Tex> và nhận cùng lỗi ngược{" "}
          <Tex>{"e_1^{(1)} = \\dots = e_H^{(1)}"}</Tex>.
        </>,
        <>
          Do đó sau mọi bước lặp <Tex>{"t"}</Tex>, tất cả <Tex>{"H"}</Tex> neuron ẩn giữ nguyên trọng số giống hệt nhau —
          mạng <Tex>{"H"}</Tex> neuron suy biến về <strong>đúng 1 neuron tuyến tính</strong> và thất bại trên XOR!
        </>,
      ],
      finalAnswer: (
        <>
          Bắt buộc khởi tạo trọng số ngẫu nhiên độc lập (Xavier / He Initialization) để <strong>phá vỡ đối xứng</strong>{" "}
          giữa các neuron ẩn (riêng vector bias <Tex>{"\\mathbf{b}^{(l)}"}</Tex> vẫn khởi tạo bằng <Tex>{"\\mathbf{0}"}</Tex> an toàn).
        </>
      ),
    },
    {
      title: "Số cạnh ít nhất cần để vây kín một cụm điểm nằm lọt giữa không gian d chiều",
      kind: "Bản chất & Chứng minh",
      formulaTex: "H_{\\min}(\\mathbb{R}^2) = 3 \\;(\\text{tam giác}), \\qquad H_{\\min}(\\mathbb{R}^d) = d + 1 \\;(\\text{đơn hình})",
      sourceNote: "Liên hệ thí nghiệm Vòng tròn đồng tâm trong Lab",
      problem: (
        <>
          Trong thí nghiệm <strong>Vòng tròn đồng tâm</strong> trên mặt phẳng <Tex>{"\\mathbb{R}^2"}</Tex>, lớp 1 nằm gọn
          quanh gốc tọa độ và bị bao quanh mọi phía bởi lớp 0. Giải thích về mặt hình học tại sao mạng MLP 1 tầng ẩn với{" "}
          <Tex>{"H = 2"}</Tex> neuron không bao giờ tạo được miền quyết định bị chặn khép kín, mà tối thiểu phải cần{" "}
          <Tex>{"H \\ge 3"}</Tex>!
        </>
      ),
      hint: (
        <>
          Mỗi neuron ẩn tương ứng một đường thẳng trên mặt phẳng; hai đường thẳng trên <Tex>{"\\mathbb{R}^2"}</Tex> có
          thể tạo ra đa giác đóng không?
        </>
      ),
      solutionSteps: [
        <>
          Tầng đầu ra của MLP phân lớp tuyến tính trên không gian đặc trưng ẩn <Tex>{"\\mathbf{a}^{(1)} \\in \\mathbb{R}^H"}</Tex>.
          Tập hợp các điểm mà một neuron ẩn bật/tắt tương ứng với một nửa mặt phẳng trong <Tex>{"\\mathbb{R}^2"}</Tex>.
        </>,
        <>
          Với <Tex>{"H = 2"}</Tex> đường thẳng trên mặt phẳng, dù song song (tạo dải băng hở 2 đầu) hay cắt nhau (tạo 4
          góc nhọn kéo dài ra vô cực), <strong>mọi miền giao tạo thành đều không bị chặn (unbounded)</strong> — luôn rò
          rỉ ra vòng tròn ngoài!
        </>,
        <>
          Với <Tex>{"H = 3"}</Tex> đường thẳng ở vị trí tổng quát, giao của 3 nửa mặt phẳng tạo thành một{" "}
          <strong>tam giác khép kín</strong> ôm trọn cụm tâm bên trong! Tổng quát trên <Tex>{"\\mathbb{R}^d"}</Tex> cần
          ít nhất <Tex>{"d + 1"}</Tex> siêu phẳng (một đơn hình — simplex).
        </>,
      ],
      finalAnswer: (
        <>
          Cần tối thiểu <Tex>{"H = 3"}</Tex> neuron ẩn trên <Tex>{"\\mathbb{R}^2"}</Tex> (và{" "}
          <Tex>{"H = d + 1"}</Tex> trên <Tex>{"\\mathbb{R}^d"}</Tex>) để khép kín một miền quyết định bị chặn!
        </>
      ),
    },
    {
      title: "Đếm chính xác số lượng tham số khả huấn luyện (Trainable Parameters) của MLP",
      kind: "Tính toán",
      formulaTex: "P = \\sum_{l=1}^{L} (d_{l-1} + 1)\\, d_l",
      sourceNote: "Bài tập cơ bản khi thiết kế kiến trúc mạng",
      problem: (
        <>
          Một mạng MLP phân loại ảnh chữ số MNIST (ảnh xám <Tex>{"28 \\times 28"}</Tex> duỗi phẳng thành vector{" "}
          <Tex>{"784"}</Tex> chiều) có kiến trúc 2 tầng ẩn: <Tex>{"784 \\to 256 \\to 64 \\to 10"}</Tex> (đầu ra Softmax
          10 lớp, mọi tầng đều có bias). Tính tổng số tham số trọng số và hệ số chệch của mạng.
        </>
      ),
      hint: (
        <>
          Tầng nối từ <Tex>{"d_{\\text{in}}"}</Tex> sang <Tex>{"d_{\\text{out}}"}</Tex> có ma trận{" "}
          <Tex>{"d_{\\text{in}} \\times d_{\\text{out}}"}</Tex> cộng thêm vector bias <Tex>{"d_{\\text{out}}"}</Tex> phần tử.
        </>
      ),
      solutionSteps: [
        <>
          Tầng 1 (<Tex>{"784 \\to 256"}</Tex>): <Tex>{"784 \\times 256 + 256 = 200{,}704 + 256 = 200{,}960"}</Tex> tham số.
        </>,
        <>
          Tầng 2 (<Tex>{"256 \\to 64"}</Tex>): <Tex>{"256 \\times 64 + 64 = 16{,}384 + 64 = 16{,}448"}</Tex> tham số.
        </>,
        <>
          Tầng 3 (<Tex>{"64 \\to 10"}</Tex>): <Tex>{"64 \\times 10 + 10 = 640 + 10 = 650"}</Tex> tham số.
        </>,
        <>
          Cộng toàn mạng: <Tex>{"200{,}960 + 16{,}448 + 650 = 218{,}058"}</Tex> tham số (nhận xét: riêng tầng đầu tiên
          chiếm tới ~92% số tham số — động lực ra đời của mạng Tích chập CNN chia sẻ trọng số!).
        </>,
      ],
      finalAnswer: (
        <>
          Tổng cộng <strong>218,058 tham số</strong> khả huấn luyện.
        </>
      ),
    },
  ],

  takeaways: [
    <>
      MLP xếp chồng phép chiếu tuyến tính với <strong>hàm kích hoạt phi tuyến</strong> (<Tex>{"\\tanh"}</Tex>,{" "}
      <Tex>{"\\text{ReLU}"}</Tex>) để uốn cong không gian, giải quyết trọn vẹn các bài toán không khả tách tuyến tính như XOR.
    </>,
    <>
      <strong>Lan truyền thẳng</strong> tính và lưu tạm các trạng thái <Tex>{"\\mathbf{z}^{(l)}, \\mathbf{a}^{(l)}"}</Tex>;{" "}
      <strong>Lan truyền ngược (Backpropagation)</strong> truyền tín hiệu lỗi{" "}
      <Tex>{"\\mathbf{e}^{(l)} = (\\mathbf{W}^{(l+1)}\\mathbf{e}^{(l+1)}) \\odot f'(\\mathbf{z}^{(l)})"}</Tex> từ cuối
      về đầu.
    </>,
    <>
      Đạo hàm của mỗi ma trận trọng số chỉ là tích ngoài cục bộ{" "}
      <Tex>{"\\frac{\\partial J}{\\partial \\mathbf{W}^{(l)}} = \\mathbf{a}^{(l-1)}\\mathbf{e}^{(l)T}"}</Tex>.
    </>,
    <>
      Luôn khởi tạo trọng số ngẫu nhiên (Xavier / He) để phá vỡ đối xứng và kiểm chứng công thức đạo hàm trên lô nhỏ bằng{" "}
      <strong>Numerical Gradient Checking</strong>.
    </>,
  ],
};

export default function MlpBackpropLesson() {
  return <CompleteLesson data={data} />;
}
