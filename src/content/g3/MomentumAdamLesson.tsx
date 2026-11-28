"use client";

import { useEffect, useMemo, useReducer } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  SURFACES_2D,
  getSurface2D,
  initRacerState,
  stepRacerState,
  type OptimizerKind,
  type SingleRacerState,
  type Surface2D,
  type SurfaceId,
} from "@/lib/ml/g3";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const PURPLE = "var(--purple)";
const MUTED = "var(--muted)";
const GREEN = "var(--green)";
const INK = "var(--ink)";

const OPTIMIZER_META: {
  kind: OptimizerKind;
  label: string;
  color: string;
  shortDesc: string;
}[] = [
  { kind: "sgd", label: "SGD", color: MUTED, shortDesc: "Chỉ nhìn độ dốc tức thời" },
  { kind: "momentum", label: "Momentum", color: CORAL, shortDesc: "Quán tính tại vị trí cũ" },
  { kind: "nag", label: "NAG", color: PURPLE, shortDesc: "Nhìn trước rồi mới phanh" },
  { kind: "adam", label: "Adam", color: ACCENT, shortDesc: "Moment bậc 1 & 2 + hiệu chỉnh chệch" },
];

/* ---------------- Interactive Formula Tokens ---------------- */

const tokens: Record<string, TokenInfo> = {
  vNag: {
    label: "Vận tốc Nesterov vₜ",
    desc: "Vector bước nhảy tích lũy sau khi đã tính đạo hàm tại điểm nhìn trước.",
    live: "vNag",
    color: PURPLE,
  },
  gamma: {
    label: "Hệ số quán tính γ",
    desc: "Tỉ lệ giữ lại đà chuyển động cũ (thường chọn 0.85 – 0.95).",
    live: "gamma",
    color: CORAL,
  },
  eta: {
    label: "Tốc độ học η (Learning rate)",
    desc: "Hệ số bước nhảy cơ sở điều khiển cả 4 thuật toán trên đường đua.",
    live: "eta",
    color: ACCENT,
  },
  theta: {
    label: "Tham số hiện tại θ",
    desc: "Tọa độ (x, y) hiện tại của Adam trên mặt hàm mất mát 2D.",
    live: "theta",
    color: INK,
  },
  g: {
    label: "Gradient gₜ = ∇J(θₜ)",
    desc: "Vector đạo hàm riêng theo từng chiều tham số tại bước t.",
    live: "grad",
    color: CORAL,
  },
  v2: {
    label: "Trung bình bình phương gradient vₜ",
    desc: "Ước lượng trượt mũ của phương sai đạo hàm theo từng tọa độ riêng biệt.",
    live: "vRaw",
    color: PURPLE,
  },
  mHat: {
    label: "Moment bậc 1 đã hiệu chỉnh m̂ₜ",
    desc: "Ước lượng không chệch của kỳ vọng gradient E[g], chia cho (1 − β₁ᵗ).",
    live: "mHat",
    color: ACCENT,
  },
  vHat: {
    label: "Moment bậc 2 đã hiệu chỉnh v̂ₜ",
    desc: "Ước lượng không chệch của E[g²], chia cho (1 − β₂ᵗ) để tránh sụp về 0 lúc đầu.",
    live: "vHat",
    color: GREEN,
  },
  beta1: {
    label: "Hệ số suy giảm bậc nhất β₁",
    desc: "Trọng số trung bình trượt cho hướng vận tốc (mặc định chuẩn 0.9).",
    live: "beta1",
    color: CORAL,
  },
  beta2: {
    label: "Hệ số suy giảm bậc hai β₂",
    desc: "Trọng số trung bình trượt cho bình phương đạo hàm (mặc định chuẩn 0.999).",
    live: "beta2",
    color: PURPLE,
  },
  t: {
    label: "Bước thời gian t",
    desc: "Số mũ t trong (1 − βᵗ): nhỏ ở vài bước đầu để hiệu chỉnh mạnh, tiến dần về 0 khi t lớn.",
    live: "t",
    color: INK,
  },
  eps: {
    label: "Hằng số ổn định số học ε",
    desc: "Số dương rất nhỏ (10⁻⁸) ngăn phép chia cho 0 khi v̂ₜ = 0.",
    color: MUTED,
  },
};

/* ---------------- Marching Squares Contour Builder ---------------- */

function buildMarchingContours(surface: Surface2D, width: number, height: number): string[] {
  const [[xMin, xMax], [yMin, yMax]] = surface.domain;
  const nx = 48;
  const ny = 32;
  const grid: number[][] = Array.from({ length: ny + 1 }, (_, iy) => {
    const y = yMin + ((yMax - yMin) * iy) / ny;
    return Array.from({ length: nx + 1 }, (__, ix) => {
      const x = xMin + ((xMax - xMin) * ix) / nx;
      return surface.f([x, y]);
    });
  });

  const sx = (x: number) => ((x - xMin) / (xMax - xMin)) * width;
  const sy = (y: number) => height - ((y - yMin) / (yMax - yMin)) * height;

  const interp = (v1: number, v2: number, level: number) => {
    const denom = v2 - v1;
    if (Math.abs(denom) < 1e-9) return 0.5;
    return clamp((level - v1) / denom, 0, 1);
  };

  return surface.contours.map((level) => {
    let d = "";
    for (let iy = 0; iy < ny; iy++) {
      const y0 = yMin + ((yMax - yMin) * iy) / ny;
      const y1 = yMin + ((yMax - yMin) * (iy + 1)) / ny;
      for (let ix = 0; ix < nx; ix++) {
        const x0 = xMin + ((xMax - xMin) * ix) / nx;
        const x1 = xMin + ((xMax - xMin) * (ix + 1)) / nx;

        const v00 = grid[iy][ix];
        const v10 = grid[iy][ix + 1];
        const v11 = grid[iy + 1][ix + 1];
        const v01 = grid[iy + 1][ix];

        const mask =
          (v00 >= level ? 1 : 0) |
          (v10 >= level ? 2 : 0) |
          (v11 >= level ? 4 : 0) |
          (v01 >= level ? 8 : 0);

        if (mask === 0 || mask === 15) continue;

        const bottom: [number, number] = [x0 + interp(v00, v10, level) * (x1 - x0), y0];
        const right: [number, number] = [x1, y0 + interp(v10, v11, level) * (y1 - y0)];
        const top: [number, number] = [x0 + interp(v01, v11, level) * (x1 - x0), y1];
        const left: [number, number] = [x0, y0 + interp(v00, v01, level) * (y1 - y0)];

        const seg = (a: [number, number], b: [number, number]) => {
          d += `M${sx(a[0]).toFixed(1)},${sy(a[1]).toFixed(1)}L${sx(b[0]).toFixed(1)},${sy(b[1]).toFixed(1)}`;
        };

        switch (mask) {
          case 1:
          case 14:
            seg(left, bottom);
            break;
          case 2:
          case 13:
            seg(bottom, right);
            break;
          case 3:
          case 12:
            seg(left, right);
            break;
          case 4:
          case 11:
            seg(right, top);
            break;
          case 5:
            seg(left, top);
            seg(bottom, right);
            break;
          case 6:
          case 9:
            seg(bottom, top);
            break;
          case 7:
          case 8:
            seg(left, top);
            break;
          case 10:
            seg(left, bottom);
            seg(right, top);
            break;
        }
      }
    }
    return d;
  });
}

/* ---------------- 4-Optimizer Race Lab State ---------------- */

type RaceState = {
  surfaceId: SurfaceId;
  eta: number;
  gamma: number;
  start: [number, number];
  racers: Record<OptimizerKind, SingleRacerState>;
  visible: Record<OptimizerKind, boolean>;
  stepCount: number;
  playing: boolean;
};

type RaceAction =
  | { type: "surface"; id: SurfaceId }
  | { type: "eta"; v: number }
  | { type: "gamma"; v: number }
  | { type: "start"; pt: [number, number] }
  | { type: "step" }
  | { type: "play" }
  | { type: "pause" }
  | { type: "reset" }
  | { type: "toggleVis"; kind: OptimizerKind };

function buildFreshRacers(start: [number, number]): Record<OptimizerKind, SingleRacerState> {
  return {
    sgd: initRacerState("sgd", start),
    momentum: initRacerState("momentum", start),
    nag: initRacerState("nag", start),
    adam: initRacerState("adam", start),
  };
}

function initRaceState(surfaceId: SurfaceId): RaceState {
  const s = getSurface2D(surfaceId);
  return {
    surfaceId,
    eta: s.defaultEta,
    gamma: 0.88,
    start: s.defaultStart,
    racers: buildFreshRacers(s.defaultStart),
    visible: { sgd: true, momentum: true, nag: true, adam: true },
    stepCount: 0,
    playing: false,
  };
}

const MAX_RACE_STEPS = 160;

function raceReducer(state: RaceState, action: RaceAction): RaceState {
  switch (action.type) {
    case "surface": {
      const s = getSurface2D(action.id);
      return {
        ...state,
        surfaceId: action.id,
        eta: s.defaultEta,
        start: s.defaultStart,
        racers: buildFreshRacers(s.defaultStart),
        stepCount: 0,
        playing: false,
      };
    }
    case "eta":
      return {
        ...state,
        eta: action.v,
        racers: buildFreshRacers(state.start),
        stepCount: 0,
        playing: false,
      };
    case "gamma":
      return {
        ...state,
        gamma: action.v,
        racers: buildFreshRacers(state.start),
        stepCount: 0,
        playing: false,
      };
    case "start":
      return {
        ...state,
        start: action.pt,
        racers: buildFreshRacers(action.pt),
        stepCount: 0,
        playing: false,
      };
    case "reset":
      return {
        ...state,
        racers: buildFreshRacers(state.start),
        stepCount: 0,
        playing: false,
      };
    case "play":
      if (state.stepCount >= MAX_RACE_STEPS) {
        return {
          ...state,
          racers: buildFreshRacers(state.start),
          stepCount: 0,
          playing: true,
        };
      }
      return { ...state, playing: true };
    case "pause":
      return { ...state, playing: false };
    case "toggleVis":
      return {
        ...state,
        visible: { ...state.visible, [action.kind]: !state.visible[action.kind] },
      };
    case "step": {
      if (state.stepCount >= MAX_RACE_STEPS) {
        return { ...state, playing: false };
      }
      const surface = getSurface2D(state.surfaceId);
      const params = { eta: state.eta, gamma: state.gamma, beta1: 0.9, beta2: 0.999, eps: 1e-8 };
      const nextStepCount = state.stepCount + 1;
      return {
        ...state,
        stepCount: nextStepCount,
        playing: state.playing && nextStepCount < MAX_RACE_STEPS,
        racers: {
          sgd: stepRacerState(state.racers.sgd, surface, params),
          momentum: stepRacerState(state.racers.momentum, surface, params),
          nag: stepRacerState(state.racers.nag, surface, params),
          adam: stepRacerState(state.racers.adam, surface, params),
        },
      };
    }
  }
}

/* ---------------- Lab Component ---------------- */

const W = 640;
const H = 400;

function OptimizerRaceLab() {
  const [s, dispatch] = useReducer(raceReducer, "bowl", initRaceState);
  const store = useLiveStore();
  const active = useActiveToken();
  const surface = getSurface2D(s.surfaceId);

  useEffect(() => {
    if (!s.playing) return;
    const id = setInterval(() => dispatch({ type: "step" }), 75);
    return () => clearInterval(id);
  }, [s.playing]);

  const contourPaths = useMemo(() => buildMarchingContours(surface, W, H), [surface]);

  const heatCells = useMemo(() => {
    const [[xMin, xMax], [yMin, yMax]] = surface.domain;
    const cols = 28;
    const rows = 18;
    const cw = W / cols;
    const ch = H / rows;
    const vals: { x: number; y: number; v: number }[] = [];
    let lo = Infinity;
    let hi = -Infinity;
    for (let r = 0; r < rows; r++) {
      const py = yMax - ((r + 0.5) / rows) * (yMax - yMin);
      for (let c = 0; c < cols; c++) {
        const px = xMin + ((c + 0.5) / cols) * (xMax - xMin);
        const v = Math.log1p(Math.max(0, surface.f([px, py]) + 0.5));
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        vals.push({ x: c * cw, y: r * ch, v });
      }
    }
    const span = Math.max(hi - lo, 1e-6);
    return vals.map((cell) => ({
      x: cell.x,
      y: cell.y,
      w: cw + 0.6,
      h: ch + 0.6,
      alpha: 0.02 + 0.14 * (1 - (cell.v - lo) / span),
    }));
  }, [surface]);

  const adamCur = s.racers.adam.path[s.racers.adam.path.length - 1];
  const nagV = s.racers.nag.v;
  const adamGrad = surface.grad(adamCur);
  const vec2 = (v: number[]) => `(${fmt(v[0], 2)}, ${fmt(v[1], 2)})`;

  useEffect(() => {
    store.setValues({
      t: String(Math.max(s.stepCount, 1)),
      eta: fmt(s.eta, 3),
      gamma: fmt(s.gamma, 2),
      beta1: "0.90",
      beta2: "0.999",
      theta: vec2(adamCur),
      grad: vec2(adamGrad),
      vNag: vec2(nagV),
      vRaw: vec2(s.racers.adam.adam.v),
      mHat: vec2(s.racers.adam.adam.mHat),
      vHat: vec2(s.racers.adam.adam.vHat),
    });
  });

  const [[xMin, xMax], [yMin, yMax]] = surface.domain;
  const sx = (x: number) => ((x - xMin) / (xMax - xMin)) * W;
  const sy = (y: number) => H - ((y - yMin) / (yMax - yMin)) * H;

  const onPickStart = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    const py = ((e.clientY - rect.top) / rect.height) * H;
    const x = clamp(xMin + (px / W) * (xMax - xMin), xMin + 0.1, xMax - 0.1);
    const y = clamp(yMin + ((H - py) / H) * (yMax - yMin), yMin + 0.1, yMax - 0.1);
    dispatch({ type: "start", pt: [Number(x.toFixed(2)), Number(y.toFixed(2))] });
  };

  const lossOf = (r: SingleRacerState) => {
    if (r.diverged) return "Phân kỳ";
    const last = r.path[r.path.length - 1];
    return fmt(surface.f(last), 3);
  };

  return (
    <LabShell
      title="Đường đua 4 Thuật toán Tối ưu (SGD · Momentum · NAG · Adam)"
      hint="Click bất kỳ đâu trên bản đồ đồng mức để đổi điểm xuất phát θ₀"
      badge={
        <span className="rounded-full bg-paper-2 px-2.5 py-0.5 font-mono text-[11px] text-ink-2">
          t = {s.stepCount}/{MAX_RACE_STEPS}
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
              ▶ Chạy đua
            </LabButton>
          )}
          <LabButton
            onClick={() => dispatch({ type: "step" })}
            disabled={s.stepCount >= MAX_RACE_STEPS}
          >
            +1 bước
          </LabButton>
          <LabButton onClick={() => dispatch({ type: "reset" })}>↺ Đặt lại</LabButton>
        </>
      }
      controls={
        <>
          <Segmented
            value={s.surfaceId}
            onChange={(id) => dispatch({ type: "surface", id })}
            options={SURFACES_2D.map((sf) => ({
              value: sf.id,
              label:
                sf.id === "bowl"
                  ? "Thung lũng"
                  : sf.id === "saddle"
                    ? "Yên ngựa"
                    : "Rosenbrock",
            }))}
          />
          <div className="rounded-xl border border-line bg-paper/70 px-3 py-2 text-center">
            <div className="text-xs">
              <Tex>{surface.tex}</Tex>
            </div>
            <p className="mt-1 text-[11.5px] leading-snug text-muted">{surface.note}</p>
          </div>

          <Slider
            label="Learning rate"
            tex="\eta"
            tok="eta"
            log
            value={s.eta}
            min={0.003}
            max={0.45}
            format={(v) => v.toFixed(3)}
            onChange={(v) => dispatch({ type: "eta", v })}
          />
          <Slider
            label="Quán tính (Mom / NAG)"
            tex="\gamma"
            tok="gamma"
            value={s.gamma}
            min={0.5}
            max={0.97}
            step={0.01}
            format={(v) => v.toFixed(2)}
            onChange={(v) => dispatch({ type: "gamma", v })}
          />

          <div className="grid grid-cols-2 gap-1.5 pt-1">
            {OPTIMIZER_META.map((opt) => {
              const on = s.visible[opt.kind];
              return (
                <button
                  key={opt.kind}
                  type="button"
                  onClick={() => dispatch({ type: "toggleVis", kind: opt.kind })}
                  className={`flex items-center gap-2 rounded-xl border px-2.5 py-1.5 text-left text-[12px] font-medium transition-all ${
                    on
                      ? "border-line bg-surface text-ink shadow-2xs"
                      : "border-transparent bg-paper-2/60 text-muted opacity-55"
                  }`}
                >
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-full"
                    style={{ background: opt.color }}
                  />
                  <span>{opt.label}</span>
                </button>
              );
            })}
          </div>
        </>
      }
      stats={[
        { label: "Điểm xuất phát θ₀", value: vec2(s.start) },
        {
          label: "J — SGD",
          value: lossOf(s.racers.sgd),
          color: MUTED,
        },
        {
          label: "J — Momentum",
          value: lossOf(s.racers.momentum),
          tok: "gamma",
          color: CORAL,
        },
        {
          label: "J — Nesterov (NAG)",
          value: lossOf(s.racers.nag),
          tok: "vNag",
          color: PURPLE,
        },
        {
          label: "J — Adam",
          value: lossOf(s.racers.adam),
          tok: "mHat",
          color: ACCENT,
        },
      ]}
    >
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="block w-full cursor-crosshair touch-none select-none"
        onPointerDown={onPickStart}
      >
        {/* Subtle elevation field */}
        {heatCells.map((c, idx) => (
          <rect
            key={idx}
            x={c.x}
            y={c.y}
            width={c.w}
            height={c.h}
            fill="var(--accent)"
            fillOpacity={c.alpha}
          />
        ))}

        {/* Coordinate axes */}
        <line x1={0} y1={sy(0)} x2={W} y2={sy(0)} stroke="var(--line)" strokeDasharray="3 3" />
        <line x1={sx(0)} y1={0} x2={sx(0)} y2={H} stroke="var(--line)" strokeDasharray="3 3" />

        {/* Marching squares iso-contours */}
        {contourPaths.map((d, idx) => (
          <path
            key={idx}
            d={d}
            fill="none"
            stroke="var(--ink)"
            strokeOpacity={0.11 + idx * 0.012}
            strokeWidth={1}
          />
        ))}

        {/* Saddle point marker when on saddle surface */}
        {surface.id === "saddle" && (
          <g>
            <circle
              cx={sx(0)}
              cy={sy(0)}
              r={5}
              fill="var(--surface)"
              stroke="var(--amber)"
              strokeWidth={2}
            />
            <text
              x={sx(0) + 9}
              y={sy(0) - 7}
              className="fill-ink-2 font-mono text-[10px]"
            >
              Yên ngựa (0, 0)
            </text>
            <circle cx={sx(0)} cy={sy(-1.479)} r={4.5} fill={GREEN} />
          </g>
        )}

        {/* Global / target minimum marker */}
        <g>
          <circle
            cx={sx(surface.target[0])}
            cy={sy(surface.target[1])}
            r={9}
            fill={GREEN}
            opacity={0.18}
          />
          <circle
            cx={sx(surface.target[0])}
            cy={sy(surface.target[1])}
            r={4.5}
            fill={GREEN}
            stroke="var(--surface)"
            strokeWidth={1.5}
          />
          <text
            x={sx(surface.target[0]) + 10}
            y={sy(surface.target[1]) + 4}
            className="fill-ink font-mono text-[10.5px] font-semibold"
          >
            {surface.targetLabel}
          </text>
        </g>

        {/* Start marker */}
        <circle
          cx={sx(s.start[0])}
          cy={sy(s.start[1])}
          r={5}
          fill="var(--surface)"
          stroke="var(--ink)"
          strokeWidth={1.8}
        />

        {/* 4 Optimizer Trajectories & Racer Heads */}
        {OPTIMIZER_META.map((opt) => {
          if (!s.visible[opt.kind]) return null;
          const r = s.racers[opt.kind];
          const pts = r.path
            .map((p) => `${sx(clamp(p[0], xMin - 2, xMax + 2)).toFixed(1)},${sy(clamp(p[1], yMin - 2, yMax + 2)).toFixed(1)}`)
            .join(" ");
          const head = r.path[r.path.length - 1];
          const hx = sx(clamp(head[0], xMin, xMax));
          const hy = sy(clamp(head[1], yMin, yMax));

          const highlight =
            (opt.kind === "nag" && active === "vNag") ||
            (opt.kind === "momentum" && active === "gamma") ||
            (opt.kind === "adam" && (active === "mHat" || active === "vHat"));

          return (
            <g key={opt.kind}>
              {r.path.length > 1 && (
                <polyline
                  points={pts}
                  fill="none"
                  stroke={opt.color}
                  strokeWidth={highlight ? 3.2 : 2.1}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  opacity={r.diverged ? 0.45 : 0.92}
                />
              )}
              <g transform={`translate(${hx.toFixed(1)}, ${hy.toFixed(1)})`}>
                <circle r={highlight ? 12 : 9} fill={opt.color} opacity={0.18} />
                <circle
                  r={5.5}
                  fill={opt.color}
                  stroke="var(--surface)"
                  strokeWidth={2}
                />
              </g>
            </g>
          );
        })}

        {/* Top-left Legend Pill */}
        <g transform="translate(12, 12)">
          <rect
            width={238}
            height={30}
            rx={15}
            fill="var(--surface)"
            fillOpacity={0.9}
            stroke="var(--line)"
          />
          {OPTIMIZER_META.map((opt, idx) => (
            <g key={opt.kind} transform={`translate(${14 + idx * 56}, 15)`}>
              <circle r={4} fill={opt.color} />
              <text x={8} y={3.5} className="fill-ink font-mono text-[10px] font-medium">
                {opt.label}
              </text>
            </g>
          ))}
        </g>
      </svg>
    </LabShell>
  );
}

/* ---------------- Complete Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Trong không gian hàng triệu chiều của mạng neural hiện đại, mặt hàm mất mát hiếm khi giống một chiếc bát tròn
        đối xứng. Thay vào đó là những <strong>hẻm núi hẹp dốc đứng</strong> (ill-conditioned ravines), những{" "}
        <strong>cao nguyên phẳng lì</strong> và vô số <strong>điểm yên ngựa</strong> (saddle points) nơi đạo hàm bằng{" "}
        <Tex>{"\\mathbf{0}"}</Tex> nhưng không phải cực tiểu.
      </P>
      <P>
        Gradient Descent thuần túy (SGD) gặp hai điểm mù lớn: (1) nó dùng <em>cùng một tốc độ học</em>{" "}
        <Tex>{"\\eta"}</Tex> cho mọi chiều dù chiều này dốc gấp trăm lần chiều kia, và (2) nó không có trí nhớ về các
        bước trước. Bốn cột mốc tiến hóa — <strong>Momentum</strong>, <strong>Nesterov (NAG)</strong>,{" "}
        <strong>RMSprop</strong> và <strong>Adam</strong> — giải quyết trọn vẹn cả quán tính hướng đi lẫn bước nhảy
        thích nghi theo từng tham số.
      </P>
      <Callout title="Trực giác quả bóng lăn & người trượt tuyết thông minh">
        Nếu <strong>Momentum</strong> giống một quả bi sắt nặng cứ lao theo quán tính rồi mới xem độ dốc ở nơi vừa rơi
        tới, thì <strong>Nesterov (NAG)</strong> giống người trượt tuyết <em>nhìn trước vị trí mình sắp trôi tới</em>{" "}
        để chủ động bẻ ván phanh sớm trước khi vọt lên vách núi đối diện. Còn <strong>Adam</strong> trang bị thêm bộ
        giảm xóc riêng cho từng trục tọa độ!
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Momentum vs Nesterov (NAG): Quán tính mù vs Nhìn trước",
      tex: "\\tilde{\\theta} = \\theta_{t-1} - \\gamma\\mathbf{v}_{t-1} \\implies \\nabla J(\\tilde{\\theta})",
      body: "Momentum tính đạo hàm tại vị trí hiện tại rồi cộng với đà cũ nên dễ vọt lố đáy. NAG bước thử theo đà cũ tới điểm nhìn trước θ̃ rồi mới đo đạo hàm tại đó, giúp giảm tốc kịp thời ngay khi thấy sườn bên kia bắt đầu dốc ngược.",
    },
    {
      title: "AdaGrad & RMSprop: Co giãn tốc độ học từng tọa độ",
      tex: "\\eta_{\\text{eff},\\,i} = \\dfrac{\\eta}{\\sqrt{v_{t,i}} + \\epsilon}",
      body: "Chiều nào có đạo hàm lớn liên tục sẽ tích lũy v_{t,i} lớn → bước nhảy tự thu nhỏ để không nổ tung. Chiều nào đạo hàm nhỏ li ti (như phương thoát khỏi yên ngựa) có v_{t,i} rất nhỏ → bước nhảy được phóng đại mạnh mẽ.",
    },
    {
      title: "Adam (Adaptive Moment Estimation)",
      tex: "\\text{Adam} = \\text{Momentum (bậc 1)} + \\text{RMSprop (bậc 2)} + \\text{Bias Correction}",
      body: "Kết hợp trung bình trượt của chính gradient (m_t — giữ hướng quán tính) và trung bình trượt của bình phương gradient (v_t — chuẩn hóa biên độ), tạo thành bộ tối ưu mặc định phổ biến nhất trong Deep Learning.",
    },
    {
      title: "AdamW & Tách biệt Weight Decay",
      tex: "\\theta_t = (1 - \\eta\\lambda)\\theta_{t-1} - \\eta\\dfrac{\\hat{\\mathbf{m}}_t}{\\sqrt{\\hat{\\mathbf{v}}_t}+\\epsilon}",
      body: "Nếu cộng trực tiếp L2 regularization λθ vào gradient trong Adam, lực phạt sẽ bị chia cho √v̂_t khiến các trọng số có gradient lớn ít bị phạt hơn. AdamW tách riêng bước co trọng số, trở thành chuẩn huấn luyện Transformer/LLM.",
    },
  ],

  formulas: [
    {
      title: "Nesterov Accelerated Gradient (NAG)",
      caption: "Đo độ dốc tại điểm nhìn trước (θ − γv) để phanh sớm trước khi vọt qua đáy",
      tex: "\\tok{vNag}{\\mathbf{v}_t} = \\tok{gamma}{\\gamma}\\mathbf{v}_{t-1} + \\tok{eta}{\\eta}\\nabla J\\big(\\tok{theta}{\\theta_{t-1}} - \\tok{gamma}{\\gamma}\\mathbf{v}_{t-1}\\big), \\qquad \\theta_t = \\tok{theta}{\\theta_{t-1}} - \\tok{vNag}{\\mathbf{v}_t}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao chỉ thay <Tex>{"\\nabla J(\\theta_{t-1})"}</Tex> bằng đạo hàm nhìn trước{" "}
              <Tex>{"\\nabla J(\\theta_{t-1} - \\gamma\\mathbf{v}_{t-1})"}</Tex> lại giúp NAG phanh sớm hơn hẳn
              Momentum chuẩn?
            </>
          ),
          answer: (
            <>
              Dù thích hay không, thành phần quán tính chắc chắn sẽ đẩy ta đi một đoạn{" "}
              <Tex>{"-\\gamma\\mathbf{v}_{t-1}"}</Tex>. Giả sử đoạn quán tính này đã đưa ta <em>vượt qua đáy thung lũng</em>{" "}
              sang sườn dốc đối diện: Momentum chuẩn vẫn đo đạo hàm ở sườn cũ nên tiếp tục tăng ga cùng chiều và vọt
              rất xa! Ngược lại, NAG đo đạo hàm ngay tại điểm nhìn trước{" "}
              <Tex>{"\\tilde{\\theta} = \\theta_{t-1} - \\gamma\\mathbf{v}_{t-1}"}</Tex> ở sườn đối diện — nơi đạo hàm đã{" "}
              <strong>đổi dấu ngược lại</strong> — nên kéo phanh ngay trong cùng bước cập nhật đó!
            </>
          ),
        },
        {
          question: (
            <>
              Về mặt tốc độ hội tụ lý thuyết, NAG vượt trội hơn GD chuẩn như thế nào?
            </>
          ),
          answer: (
            <>
              Yurii Nesterov (1983) chứng minh rằng trên lớp hàm lồi có đạo hàm Lipschitz, GD chuẩn chỉ giảm sai số
              theo tốc độ <Tex>{"\\mathcal{O}(1/t)"}</Tex>, trong khi cơ chế nhìn trước đạt tốc độ{" "}
              <Tex>{"\\mathcal{O}(1/t^2)"}</Tex> — chạm ngưỡng tối ưu bậc nhất mà bất kỳ thuật toán nào chỉ dùng thông
              tin gradient có thể đạt được!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Đối chiếu trực tiếp lực phanh của NAG so với Momentum khi sắp vọt đáy",
          scenario: (
            <>
              Xét hàm <Tex>{"J(\\theta) = 5\\theta^2"}</Tex> (<Tex>{"J'(\\theta) = 10\\theta"}</Tex>, đáy tại{" "}
              <Tex>{"0"}</Tex>). Đang ở <Tex>{"\\theta_1 = 0.2"}</Tex> nhưng có đà lao về trái rất mạnh{" "}
              <Tex>{"v_1 = 0.8"}</Tex> (<Tex>{"\\gamma = 0.9,\\, \\eta = 0.05"}</Tex>).
            </>
          ),
          steps: [
            <>
              <strong>Momentum chuẩn:</strong> đo <Tex>{"J'(0.2) = +2"}</Tex> (vẫn tưởng đang cần đi sang trái!), nên{" "}
              <Tex>{"v_2 = 0.9(0.8) + 0.05(2) = 0.82"}</Tex> <Tex>{"\\implies \\theta_2 = 0.2 - 0.82 = -0.62"}</Tex> (vọt xa khỏi đáy).
            </>,
            <>
              <strong>NAG:</strong> nhìn trước tại <Tex>{"\\tilde{\\theta} = 0.2 - 0.9(0.8) = -0.52"}</Tex> (đã thấy sườn bên kia!), đo{" "}
              <Tex>{"J'(-0.52) = -5.2"}</Tex>.
            </>,
            <>
              Cập nhật NAG: <Tex>{"v_2 = 0.9(0.8) + 0.05(-5.2) = 0.72 - 0.26 = 0.46"}</Tex>{" "}
              <Tex>{"\\implies \\theta_2 = 0.2 - 0.46 = -0.26"}</Tex>.
            </>,
          ],
          result: (
            <>
              NAG chỉ lệch đáy <strong>0.26</strong> thay vì <strong>0.62</strong> như Momentum — giảm hơn một nửa biên
              độ vọt lố chỉ trong 1 bước!
            </>
          ),
        },
        {
          title: "Đổi biến để cài đặt NAG trong PyTorch mà không cần tính đạo hàm 2 lần",
          scenario: (
            <>
              Trong mạng sâu, mỗi lần gọi <code>backward()</code> chỉ tính đạo hàm tại tham số hiện hành của mô hình.
              Làm sao cài NAG mà không tốn gấp đôi chi phí tính toán?
            </>
          ),
          steps: [
            <>
              Đặt biến dịch chuyển chính là điểm nhìn trước: <Tex>{"\\phi_t = \\theta_t - \\gamma\\mathbf{v}_t"}</Tex>.
            </>,
            <>
              Khi đó ở bước kế tiếp, đạo hàm cần tính chính là <Tex>{"\\mathbf{g}_t = \\nabla J(\\phi_t)"}</Tex> ngay tại trọng số đang lưu!
            </>,
            <>
              Cập nhật <Tex>{"\\mathbf{v}_{t+1} = \\gamma\\mathbf{v}_t + \\eta\\mathbf{g}_t"}</Tex> rồi suy ra{" "}
              <Tex>{"\\phi_{t+1} = \\phi_t - \\mathbf{v}_{t+1} - \\gamma(\\mathbf{v}_{t+1} - \\mathbf{v}_t) = \\phi_t - (1+\\gamma)\\eta\\mathbf{g}_t - \\gamma^2\\mathbf{v}_t + \\gamma\\mathbf{v}_t"}</Tex>.
            </>,
          ],
          result: (
            <>
              Chỉ cần <strong>đúng 1 lần lan truyền ngược</strong> mỗi bước lặp như SGD thông thường!
            </>
          ),
        },
      ],
    },
    {
      title: "RMSprop — Chuẩn hóa bước nhảy theo bình phương Gradient",
      caption: "Chia cho căn bậc hai trung bình trượt của g² để tự cân bằng độ dốc giữa các chiều",
      tex: "\\tok{v2}{\\mathbf{v}_t} = \\tok{beta2}{\\beta_2}\\mathbf{v}_{t-1} + (1 - \\tok{beta2}{\\beta_2})\\,\\tok{g}{\\mathbf{g}_t} \\odot \\tok{g}{\\mathbf{g}_t}, \\qquad \\theta_t = \\tok{theta}{\\theta_{t-1}} - \\frac{\\tok{eta}{\\eta}}{\\sqrt{\\tok{v2}{\\mathbf{v}_t}} + \\tok{eps}{\\epsilon}} \\odot \\tok{g}{\\mathbf{g}_t}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao phép chia từng phần tử cho <Tex>{"\\sqrt{\\mathbf{v}_t}"}</Tex> lại giúp thuật toán thoát khỏi
              điểm yên ngựa cực nhanh?
            </>
          ),
          answer: (
            <>
              Gần điểm yên ngựa (như mặt phẳng <Tex>{"0.4x^2 - 0.35y^2 + \\dots"}</Tex> trong Lab), đạo hàm theo phương
              thoát <Tex>{"y"}</Tex> nhỏ li ti (ví dụ <Tex>{"g_y = -0.035"}</Tex>). Với SGD, bước đi chỉ bằng{" "}
              <Tex>{"0.12 \\times 0.035 = 0.0042"}</Tex> nên đứng chôn chân. Ngược lại, khi chia cho{" "}
              <Tex>{"\\sqrt{v_{t,y}} \\approx |g_y|"}</Tex>, tỉ số <Tex>{"g_y / \\sqrt{v_{t,y}} \\approx \\pm 1"}</Tex>{" "}
              biến bước nhảy thực tế thành xấp xỉ <Tex>{"\\pm \\eta = \\pm 0.12"}</Tex> — phóng đại tốc độ thoát lên gần{" "}
              <strong>30 lần</strong>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Cân bằng bước đi trên thung lũng lệch tỷ lệ 100 lần",
          scenario: (
            <>
              Giả sử theo phương thoải <Tex>{"x"}</Tex> có <Tex>{"g_x \\approx 0.1"}</Tex> ổn định, còn phương vách dựng{" "}
              <Tex>{"y"}</Tex> có <Tex>{"g_y \\approx 10"}</Tex> ổn định. Cho <Tex>{"\\eta = 0.05"}</Tex>.
            </>
          ),
          steps: [
            <>
              Ở trạng thái dừng trung bình trượt: <Tex>{"v_x \\approx 0.1^2 = 0.01 \\implies \\sqrt{v_x} = 0.1"}</Tex>;{" "}
              <Tex>{"v_y \\approx 10^2 = 100 \\implies \\sqrt{v_y} = 10"}</Tex>.
            </>,
            <>
              Bước nhảy hiệu dụng theo <Tex>{"x"}</Tex>: <Tex>{"\\Delta x \\approx -0.05 \\cdot \\frac{0.1}{0.1} = -0.05"}</Tex>.
            </>,
            <>
              Bước nhảy hiệu dụng theo <Tex>{"y"}</Tex>: <Tex>{"\\Delta y \\approx -0.05 \\cdot \\frac{10}{10} = -0.05"}</Tex>.
            </>,
          ],
          result: (
            <>
              Dù độ dốc hai trục chênh nhau <strong>100 lần</strong>, bước nhảy thực tế được cân bằng đều đặn về{" "}
              <strong>0.05</strong> theo đường chéo thẳng về đáy!
            </>
          ),
        },
        {
          title: "Khắc phục nhược điểm tắt dần tốc độ học của AdaGrad",
          scenario: (
            <>
              AdaGrad cộng dồn <Tex>{"G_t = \\sum_{\\tau=1}^t g_\\tau^2"}</Tex> không suy giảm. Sau{" "}
              <Tex>{"t = 10{,}000"}</Tex> bước với <Tex>{"|g_\\tau| \\approx 2"}</Tex>, so sánh mẫu số của AdaGrad và
              RMSprop (<Tex>{"\\beta_2 = 0.99"}</Tex>).
            </>
          ),
          steps: [
            <>
              <strong>AdaGrad:</strong> <Tex>{"G_{10000} = 10{,}000 \\times 4 = 40{,}000 \\implies \\sqrt{G_t} = 200"}</Tex>{" "}
              (tốc độ học bị bóp nghẹt nhỏ đi 200 lần và tiến dần tới 0).
            </>,
            <>
              <strong>RMSprop:</strong> trung bình trượt hội tụ về kỳ vọng <Tex>{"v_{10000} \\approx 4 \\implies \\sqrt{v_t} = 2"}</Tex>.
            </>,
          ],
          result: (
            <>
              RMSprop giữ cửa sổ nhớ hữu hạn khoảng <Tex>{"1/(1-\\beta_2) = 100"}</Tex> bước gần nhất nên không bị
              đóng băng ở giai đoạn sau của quá trình huấn luyện.
            </>
          ),
        },
      ],
    },
    {
      title: "Adam & Hiệu chỉnh độ chệch (Bias Correction)",
      caption: "Hiệu chỉnh m̂ₜ, v̂ₜ giải cứu những bước lặp đầu tiên khỏi sự sụp đổ về 0",
      tex: "\\tok{mHat}{\\hat{\\mathbf{m}}_t} = \\frac{\\mathbf{m}_t}{1 - \\tok{beta1}{\\beta_1}^{\\tok{t}{t}}}, \\quad \\tok{vHat}{\\hat{\\mathbf{v}}_t} = \\frac{\\mathbf{v}_t}{1 - \\tok{beta2}{\\beta_2}^{\\tok{t}{t}}}, \\quad \\theta_t = \\tok{theta}{\\theta_{t-1}} - \\tok{eta}{\\eta}\\frac{\\tok{mHat}{\\hat{\\mathbf{m}}_t}}{\\sqrt{\\tok{vHat}{\\hat{\\mathbf{v}}_t}} + \\tok{eps}{\\epsilon}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao nếu bỏ phép chia cho <Tex>{"1 - \\beta^t"}</Tex>, các ước lượng moment{" "}
              <Tex>{"\\mathbf{m}_t, \\mathbf{v}_t"}</Tex> ở những bước đầu tiên lại bị kéo sụp về sát <Tex>{"0"}</Tex> —
              và điều đó gây hại thế nào?
            </>
          ),
          answer: (
            <>
              Vì ta khởi tạo <Tex>{"\\mathbf{m}_0 = \\mathbf{0},\\, \\mathbf{v}_0 = \\mathbf{0}"}</Tex> và đặt{" "}
              <Tex>{"\\beta_1 = 0.9,\\, \\beta_2 = 0.999"}</Tex>. Ngay ở bước <Tex>{"t = 1"}</Tex>,{" "}
              <Tex>{"\\mathbf{m}_1 = 0.1\\mathbf{g}_1"}</Tex> (bị hụt mất 90% về phía 0) còn{" "}
              <Tex>{"\\mathbf{v}_1 = 0.001\\mathbf{g}_1^2"}</Tex> (bị hụt tới <strong>99.9%</strong> về phía 0!). Tổng
              quát, khai triển quy nạp cho thấy{" "}
              <Tex>{"\\mathbb{E}[\\mathbf{v}_t] = \\mathbb{E}[\\mathbf{g}^2](1 - \\beta_2^t)"}</Tex>. Nếu không chia
              cho <Tex>{"1 - \\beta^t"}</Tex>, ước lượng phương sai ở mẫu số sụp sát <Tex>{"0"}</Tex> mạnh hơn tử số (
              <Tex>{"0.1 / \\sqrt{0.001} \\approx 3.16"}</Tex>), khiến vài bước đầu tiên bị mất chuẩn và giật cục dữ
              dội! Chia cho <Tex>{"1 - \\beta^t"}</Tex> khôi phục ước lượng <strong>không chệch</strong> ngay từ{" "}
              <Tex>{"t = 1"}</Tex>, rồi tự động triệt tiêu (<Tex>{"\\beta^t \\to 0"}</Tex>) khi <Tex>{"t"}</Tex> lớn.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính tay bước t = 1 của Adam: Có vs Không có Bias Correction",
          scenario: (
            <>
              Cho 1 tham số với <Tex>{"g_1 = 4.0"}</Tex>, cấu hình chuẩn{" "}
              <Tex>{"\\beta_1 = 0.9,\\, \\beta_2 = 0.999,\\, \\eta = 0.1,\\, \\epsilon = 10^{-8}"}</Tex>.
            </>
          ),
          steps: [
            <>
              Moment thô: <Tex>{"m_1 = 0.1 \\times 4 = 0.4"}</Tex>;{" "}
              <Tex>{"v_1 = 0.001 \\times 16 = 0.016"}</Tex> (cả hai bị kéo sát 0 so với <Tex>{"4"}</Tex> và <Tex>{"16"}</Tex>).
            </>,
            <>
              <strong>Nếu quên hiệu chỉnh chệch:</strong>{" "}
              <Tex>{"\\Delta\\theta_{\\text{sai}} = -0.1 \\times \\frac{0.4}{\\sqrt{0.016}} = -0.1 \\times \\frac{0.4}{0.1265} \\approx -0.316"}</Tex>{" "}
              (lớn gấp hơn 3 lần tốc độ học <Tex>{"\\eta"}</Tex> đặt ra!).
            </>,
            <>
              <strong>Có Bias Correction chuẩn:</strong>{" "}
              <Tex>{"\\hat{m}_1 = \\frac{0.4}{1-0.9} = 4.0"}</Tex>,{" "}
              <Tex>{"\\hat{v}_1 = \\frac{0.016}{1-0.999} = 16.0"}</Tex>{" "}
              <Tex>{"\\implies \\Delta\\theta_{\\text{Adam}} = -0.1 \\times \\frac{4.0}{\\sqrt{16.0}} = -0.100"}</Tex>.
            </>,
          ],
          result: (
            <>
              Nhờ hiệu chỉnh độ chệch, bước nhảy đầu tiên của Adam luôn có độ lớn đúng bằng{" "}
              <Tex>{"\\eta = 0.100"}</Tex> bất chấp độ lớn thang đo của gradient!
            </>
          ),
        },
        {
          title: "Sự tự tắt dần của hệ số hiệu chỉnh (1 − β₂ᵗ) theo thời gian",
          scenario: (
            <>
              Với <Tex>{"\\beta_2 = 0.999"}</Tex>, kiểm tra mẫu số hiệu chỉnh <Tex>{"1 - 0.999^t"}</Tex> tại{" "}
              <Tex>{"t = 1,\\, 100,\\, 1000,\\, 5000"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tại <Tex>{"t = 1"}</Tex>: <Tex>{"1 - 0.999^1 = 0.001"}</Tex> (nhân bù gấp <strong>1,000 lần</strong>).
            </>,
            <>
              Tại <Tex>{"t = 100"}</Tex>: <Tex>{"1 - 0.999^{100} \\approx 0.0952"}</Tex> (nhân bù ~10.5 lần); tại{" "}
              <Tex>{"t = 1000"}</Tex>: <Tex>{"1 - 0.999^{1000} \\approx 0.632"}</Tex>.
            </>,
            <>
              Tại <Tex>{"t = 5000"}</Tex>: <Tex>{"1 - 0.999^{5000} \\approx 0.9933 \\approx 1"}</Tex> (hiệu chỉnh tự động biến mất).
            </>,
          ],
          result: (
            <>
              Công thức duy nhất <Tex>{"1 - \\beta^t"}</Tex> bảo vệ chính xác giai đoạn khởi động rồi mượt mà nhường
              chỗ cho trung bình trượt dài hạn.
            </>
          ),
        },
      ],
    },
  ],

  lab: <OptimizerRaceLab />,

  experiments: [
    <>
      Trên <strong>Thung lũng hẹp</strong>, bấm <strong>▶ Chạy đua</strong> với <Tex>{"\\eta = 0.14"}</Tex>: quan sát
      Momentum (cam) vọt lố qua trục ngang rồi lượn vòng, trong khi <strong>NAG (tím)</strong> phanh gọn hơn và{" "}
      <strong>Adam (xanh)</strong> đi chéo mượt về <Tex>{"(0, 0)"}</Tex>.
    </>,
    <>
      Chuyển sang <strong>Điểm yên ngựa</strong> (mặc định xuất phát sát sống lưng <Tex>{"(-2.7, 0.05)"}</Tex>): xem{" "}
      <strong>SGD (xám)</strong> bị cầm chân rất lâu gần gốc <Tex>{"(0, 0)"}</Tex>, còn <strong>Adam</strong> bẻ góc
      thoát thẳng xuống hố cực tiểu <Tex>{"(0, 1.48)"}</Tex> nhờ phóng đại đạo hàm nhỏ theo <Tex>{"y"}</Tex>.
    </>,
    <>
      Chọn <strong>Khe cong Rosenbrock</strong> và click thử lên góc trên trái <Tex>{"(-1.6, 2.5)"}</Tex>: theo dõi cách
      4 thuật toán đổ dốc xuống đáy khe parabol <Tex>{"y = x^2"}</Tex> rồi rẽ cua về <Tex>{"(1, 1)"}</Tex>.
    </>,
    <>
      Tăng <Tex>{"\\eta"}</Tex> lên vùng <Tex>{"0.18 \\to 0.25"}</Tex> trên Thung lũng hẹp để thấy SGD/Momentum bắt đầu
      dao động mạnh hoặc phân kỳ theo trục dốc <Tex>{"y"}</Tex>, trong khi Adam vẫn giữ quỹ đạo ổn định.
    </>,
  ],

  applications: [
    {
      field: "Mô hình Ngôn ngữ Lớn (LLMs)",
      title: "AdamW huấn luyện GPT, Llama & Gemini",
      formulaLink: "\\beta_1 = 0.9,\\; \\beta_2 = 0.95,\\; \\text{weight\\_decay} = 0.1",
      description:
        "Trong Transformer, lớp Embedding có gradient thưa còn lớp Attention/MLP có phương sai đạo hàm khác nhau hàng bậc độ lớn; SGD thuần thất bại nặng nề, còn AdamW hội tụ ổn định.",
    },
    {
      field: "Thị giác Máy tính (CNNs)",
      title: "SGD + Nesterov Momentum cho ResNet / ConvNeXt",
      formulaLink: "\\mathbf{v}_t = 0.9\\mathbf{v}_{t-1} + \\eta\\nabla J(\\theta - 0.9\\mathbf{v}_{t-1})",
      description:
        "Với mạng tích chập kinh điển kết hợp chuẩn hóa lô (BatchNorm) và lịch giảm cosine annealing, SGD + Nesterov thường tìm được đáy phẳng hơn (flat minima) giúp khái quát hóa tốt trên tập test.",
    },
    {
      field: "Học Tăng cường & Diffusion",
      title: "Thích nghi với nhiễu gradient biến thiên theo bước khử nhiễu",
      formulaLink: "\\hat{\\mathbf{v}}_t \\text{ tự động cân bằng biên độ nhiễu } t \\in [1, T]",
      description:
        "Trong mô hình khuếch tán sinh ảnh (Stable Diffusion / Flux) hoặc PPO, độ lớn gradient thay đổi mạnh theo mức nhiễu thời gian; bộ chia √v̂_t của Adam giữ kích thước bước cập nhật ổn định.",
    },
  ],

  exercises: [
    {
      title: "Chứng minh kỳ vọng E[vₜ] bị chệch hệ số (1 − β₂ᵗ)",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\mathbf{v}_t = \\beta_2\\mathbf{v}_{t-1} + (1-\\beta_2)\\mathbf{g}_t^2",
      sourceNote: "Bài toán gốc trong bài báo Adam — Kingma & Ba (2015)",
      problem: (
        <>
          Giả sử khởi tạo <Tex>{"\\mathbf{v}_0 = \\mathbf{0}"}</Tex> và các vector bình phương gradient{" "}
          <Tex>{"\\mathbf{g}_1^2, \\dots, \\mathbf{g}_t^2"}</Tex> đến từ phân phối dừng có kỳ vọng{" "}
          <Tex>{"\\mathbb{E}[\\mathbf{g}_k^2] = \\boldsymbol{\\sigma}^2"}</Tex>. Hãy khai triển{" "}
          <Tex>{"\\mathbf{v}_t"}</Tex> theo chuỗi tổng và chứng minh{" "}
          <Tex>{"\\mathbb{E}[\\mathbf{v}_t] = \\boldsymbol{\\sigma}^2(1 - \\beta_2^t)"}</Tex>.
        </>
      ),
      hint: (
        <>
          Viết quy nạp <Tex>{"\\mathbf{v}_t = (1-\\beta_2)\\sum_{k=1}^t \\beta_2^{t-k}\\mathbf{g}_k^2"}</Tex> rồi áp
          dụng công thức tổng cấp số nhân.
        </>
      ),
      solutionSteps: [
        <>
          Bằng quy nạp từ <Tex>{"\\mathbf{v}_0 = \\mathbf{0}"}</Tex>, ta khai triển được:{" "}
          <Tex>{"\\mathbf{v}_t = (1 - \\beta_2)\\sum_{k=1}^t \\beta_2^{t-k}\\mathbf{g}_k^2"}</Tex>.
        </>,
        <>
          Lấy kỳ vọng hai vế và đưa hằng số ra ngoài:{" "}
          <Tex>{"\\mathbb{E}[\\mathbf{v}_t] = (1 - \\beta_2)\\sum_{k=1}^t \\beta_2^{t-k}\\mathbb{E}[\\mathbf{g}_k^2] = \\boldsymbol{\\sigma}^2(1 - \\beta_2)\\sum_{j=0}^{t-1}\\beta_2^j"}</Tex>.
        </>,
        <>
          Tổng cấp số nhân <Tex>{"\\sum_{j=0}^{t-1}\\beta_2^j = \\frac{1 - \\beta_2^t}{1 - \\beta_2}"}</Tex>. Triệt tiêu{" "}
          <Tex>{"(1 - \\beta_2)"}</Tex> cho ta <Tex>{"\\mathbb{E}[\\mathbf{v}_t] = \\boldsymbol{\\sigma}^2(1 - \\beta_2^t)"}</Tex>.
        </>,
        <>
          Do đó chia <Tex>{"\\mathbf{v}_t"}</Tex> cho <Tex>{"1 - \\beta_2^t"}</Tex> cho ước lượng không chệch{" "}
          <Tex>{"\\mathbb{E}[\\hat{\\mathbf{v}}_t] = \\boldsymbol{\\sigma}^2"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\mathbb{E}[\\mathbf{v}_t] = \\boldsymbol{\\sigma}^2(1 - \\beta_2^t)"}</Tex>, khẳng định hệ số hiệu
          chỉnh chính xác là <Tex>{"\\dfrac{1}{1 - \\beta_2^t}"}</Tex>.
        </>
      ),
    },
    {
      title: "Tìm tọa độ điểm yên ngựa và các điểm cực tiểu của mặt Saddle trong Lab",
      kind: "Tính toán",
      formulaTex: "J(x, y) = 0.4x^2 - 0.35y^2 + 0.08(x^4 + y^4)",
      sourceNote: "Liên hệ trực tiếp mặt Điểm yên ngựa trong Phòng Lab",
      problem: (
        <>
          Giải hệ phương trình điểm dừng <Tex>{"\\nabla J(x, y) = \\mathbf{0}"}</Tex> của hàm mặt yên ngựa trong Lab,
          lập ma trận Hessian tại từng nghiệm để phân loại điểm yên ngựa và cực tiểu toàn cục.
        </>
      ),
      hint: (
        <>
          Tách biến: đạo hàm theo <Tex>{"x"}</Tex> chỉ phụ thuộc <Tex>{"x"}</Tex>, đạo hàm theo <Tex>{"y"}</Tex> chỉ
          phụ thuộc <Tex>{"y"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Tính đạo hàm riêng: <Tex>{"\\frac{\\partial J}{\\partial x} = 0.8x + 0.32x^3 = x(0.8 + 0.32x^2) = 0 \\iff x = 0"}</Tex>.
        </>,
        <>
          Theo <Tex>{"y"}</Tex>: <Tex>{"\\frac{\\partial J}{\\partial y} = -0.70y + 0.32y^3 = y(0.32y^2 - 0.70) = 0 \\iff y = 0"}</Tex>{" "}
          hoặc <Tex>{"y = \\pm\\sqrt{0.70 / 0.32} = \\pm\\sqrt{2.1875} \\approx \\pm 1.479"}</Tex>.
        </>,
        <>
          Ma trận Hessian <Tex>{"\\mathbf{H}(x, y) = \\operatorname{diag}(0.8 + 0.96x^2,\\; -0.70 + 0.96y^2)"}</Tex>.
          Tại <Tex>{"(0, 0)"}</Tex>, hai trị riêng là <Tex>{"+0.8 > 0"}</Tex> và <Tex>{"-0.70 < 0"}</Tex> →{" "}
          <strong>điểm yên ngựa</strong>.
        </>,
        <>
          Tại <Tex>{"(0, \\pm 1.479)"}</Tex>, <Tex>{"-0.70 + 0.96(2.1875) = +1.40 > 0"}</Tex> nên cả hai trị riêng đều
          dương → <strong>hai điểm cực tiểu toàn cục đối xứng</strong>.
        </>,
      ],
      finalAnswer: (
        <>
          Điểm yên ngựa tại <Tex>{"(0, 0)"}</Tex> và hai cực tiểu toàn cục tại{" "}
          <Tex>{"(0,\\, \\pm 1.479)"}</Tex> với <Tex>{"J_{\\min} \\approx -0.383"}</Tex>.
        </>
      ),
    },
    {
      title: "Bẫy thực hành: Dùng cùng Learning Rate η = 0.1 của SGD cho Adam!",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "|\\Delta \\theta_{t,i}| \\approx \\eta \\quad (\\text{trong Adam})",
      sourceNote: "Kinh nghiệm tinh chỉnh siêu tham số thực tế",
      problem: (
        <>
          Một kỹ sư đang huấn luyện mạng ResNet bằng SGD (<Tex>{"\\eta = 0.1"}</Tex>) tốt, sau đó đổi dòng khai báo bộ
          tối ưu sang <code>Adam(lr=0.1)</code> mà giữ nguyên <Tex>{"\\eta = 0.1"}</Tex>, khiến loss dao động hỗn loạn
          không hội tụ. Tại sao thang đo <Tex>{"\\eta"}</Tex> của Adam khác hẳn SGD?
        </>
      ),
      hint: (
        <>
          Xem độ lớn tỉ số <Tex>{"|\\hat{m}_{t,i}| / \\sqrt{\\hat{v}_{t,i}}"}</Tex> khi gradient của một trọng số mạng
          sâu chỉ cỡ <Tex>{"10^{-3}"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Trong mạng nhiều lớp, gradient từng trọng số thường rất nhỏ, ví dụ <Tex>{"|g_i| \\approx 10^{-3}"}</Tex>. Với
          SGD (<Tex>{"\\eta = 0.1"}</Tex>), mỗi trọng số chỉ dịch chuyển nhẹ{" "}
          <Tex>{"0.1 \\times 10^{-3} = 10^{-4}"}</Tex>.
        </>,
        <>
          Nhưng trong Adam, tử số <Tex>{"\\hat{m}_i \\sim 10^{-3}"}</Tex> chia cho mẫu số{" "}
          <Tex>{"\\sqrt{\\hat{v}_i} \\sim 10^{-3}"}</Tex> chuẩn hóa tỉ số về cỡ <Tex>{"\\approx 1"}</Tex>!
        </>,
        <>
          Do đó nếu đặt <code>lr=0.1</code> cho Adam, <em>mọi trọng số trong mạng</em> (vốn có độ lớn chỉ khoảng{" "}
          <Tex>{"\\pm 0.05"}</Tex>) bị quăng quật một lượng <Tex>{"\\pm 0.1"}</Tex> sau mỗi bước, phá nát toàn bộ biểu
          diễn của mạng!
        </>,
      ],
      finalAnswer: (
        <>
          Adam chuẩn hóa độ lớn bước nhảy về <Tex>{"\\mathcal{O}(\\eta)"}</Tex> độc lập với độ lớn gradient; giá trị
          mặc định chuẩn của Adam là <Tex>{"\\eta \\in [10^{-4},\\, 10^{-3}]"}</Tex> (nhỏ hơn SGD khoảng 100 lần).
        </>
      ),
    },
  ],

  takeaways: [
    <>
      <strong>Nesterov (NAG)</strong> đo gradient tại điểm nhìn trước <Tex>{"\\theta - \\gamma\\mathbf{v}"}</Tex>, giúp
      phát hiện sườn dốc ngược và phanh sớm hơn Momentum cổ điển.
    </>,
    <>
      <strong>RMSprop</strong> chia bước nhảy cho <Tex>{"\\sqrt{\\mathbf{v}_t}+\\epsilon"}</Tex> để kìm hãm chiều dốc
      đứng và khuếch đại chiều phẳng / phương thoát điểm yên ngựa.
    </>,
    <>
      <strong>Adam</strong> kết hợp cả moment bậc nhất (quán tính) và moment bậc hai (co giãn theo phương sai), đi kèm{" "}
      <strong>hiệu chỉnh độ chệch <Tex>{"1 - \\beta^t"}</Tex></strong> bắt buộc để tránh sụp ước lượng về 0 ở những bước đầu.
    </>,
    <>
      Trong thực tế: ưu tiên khởi đầu với <strong>Adam / AdamW</strong> (<Tex>{"\\eta \\approx 10^{-3}"}</Tex>,{" "}
      <Tex>{"\\beta_1 = 0.9,\\, \\beta_2 = 0.999"}</Tex>) để có đường cơ sở hội tụ nhanh và bền vững.
    </>,
  ],
};

export default function MomentumAdamLesson() {
  return <CompleteLesson data={data} />;
}
