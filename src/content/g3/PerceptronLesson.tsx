"use client";

import { useEffect, useMemo, useReducer } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Toggle } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  findMisclassified,
  makePlaDataset,
  perceptronLoss,
  plaScore,
  plaStep,
  type PlaPoint,
} from "@/lib/ml/g3";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  w: {
    label: "Vector trọng số mở rộng w",
    desc: "w = [w₀, w₁, w₂]ᵀ gồm hệ số chệch w₀ và pháp tuyến (w₁, w₂) vuông góc với đường phân cách.",
    live: "w",
    color: ACCENT,
  },
  wNext: {
    label: "Trọng số sau cập nhật w_mới",
    desc: "Vector pháp tuyến mới vừa xoay về phía điểm bị phân lớp sai.",
    live: "w",
    color: GREEN,
  },
  w0: {
    label: "Hệ số chệch w₀ (Bias)",
    desc: "Dịch chuyển siêu phẳng khỏi gốc tọa độ (0, 0).",
    live: "w0",
    color: PURPLE,
  },
  xbar: {
    label: "Điểm dữ liệu mở rộng x̄ᵢ",
    desc: "Ghép thêm số 1 ở đầu: x̄ᵢ = [1, xᵢ₁, xᵢ₂]ᵀ để gộp phép cộng bias thành tích vô hướng wᵀx̄ᵢ.",
    live: "sampleX",
    color: INK,
  },
  yi: {
    label: "Nhãn lớp thật yᵢ ∈ {−1, +1}",
    desc: "+1 cho lớp xanh dương và −1 cho lớp cam.",
    live: "sampleY",
    color: CORAL,
  },
  M: {
    label: "Tập điểm bị phân lớp sai 𝓜",
    desc: "Tất cả các mẫu hiện đang có yᵢ(wᵀx̄ᵢ) ≤ 0 (được khoanh vòng đỏ nhấp nháy trên Lab).",
    live: "misCount",
    color: CORAL,
  },
  loss: {
    label: "Hàm mất mát Perceptron 𝓛(w)",
    desc: "Tổng khoảng cách đại số không âm của các điểm nằm sai phía siêu phẳng; đạt 0 khi phân tách hoàn toàn.",
    live: "loss",
    color: CORAL,
  },
};

/* ---------------- Viewport Polygon Clipping Helper ---------------- */

type Pt2 = [number, number];

function clipPositiveHalfplane(
  w: number[],
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number,
): { poly: Pt2[]; lineSeg: [Pt2, Pt2] | null } {
  const nrm2 = w[1] * w[1] + w[2] * w[2];
  if (nrm2 < 1e-10) {
    return { poly: w[0] >= 0 ? [[xMin, yMin], [xMax, yMin], [xMax, yMax], [xMin, yMax]] : [], lineSeg: null };
  }

  const evalS = (p: Pt2) => w[0] + w[1] * p[0] + w[2] * p[1];
  const rect: Pt2[] = [
    [xMin, yMin],
    [xMax, yMin],
    [xMax, yMax],
    [xMin, yMax],
  ];

  const out: Pt2[] = [];
  const boundaryPts: Pt2[] = [];

  for (let i = 0; i < rect.length; i++) {
    const a = rect[i];
    const b = rect[(i + 1) % rect.length];
    const sa = evalS(a);
    const sb = evalS(b);
    const inA = sa >= 0;
    const inB = sb >= 0;

    if (inA) out.push(a);
    if (Math.abs(sa) < 1e-9) {
      boundaryPts.push(a);
    } else if (inA !== inB) {
      const t = sa / (sa - sb);
      const inter: Pt2 = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
      out.push(inter);
      boundaryPts.push(inter);
    }
  }

  // Deduplicate boundary intersections to get the segment
  const unique: Pt2[] = [];
  for (const p of boundaryPts) {
    if (!unique.some((q) => Math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-4)) {
      unique.push(p);
    }
  }

  return {
    poly: out,
    lineSeg: unique.length >= 2 ? [unique[0], unique[1]] : null,
  };
}

/* ---------------- PLA Lab State ---------------- */

type PlaState = {
  seed: number;
  points: PlaPoint[];
  w: number[];
  pocketW: number[];
  pocketErrors: number;
  usePocket: boolean;
  addLabel: 1 | -1;
  cursor: number;
  steps: number;
  lastUpdatedIdx: number | null;
  playing: boolean;
};

type PlaAction =
  | { type: "step" }
  | { type: "play" }
  | { type: "pause" }
  | { type: "newData" }
  | { type: "resetW" }
  | { type: "setAddLabel"; y: 1 | -1 }
  | { type: "togglePocket"; v: boolean }
  | { type: "addPoint"; pt: PlaPoint };

const INIT_W = [0.15, -0.8, 1.1];

function createPlaState(seed: number): PlaState {
  const points = makePlaDataset(seed, 9);
  const errs = findMisclassified(points, INIT_W).length;
  return {
    seed,
    points,
    w: [...INIT_W],
    pocketW: [...INIT_W],
    pocketErrors: errs,
    usePocket: false,
    addLabel: 1,
    cursor: 0,
    steps: 0,
    lastUpdatedIdx: null,
    playing: false,
  };
}

function plaReducer(s: PlaState, a: PlaAction): PlaState {
  switch (a.type) {
    case "newData":
      return createPlaState(s.seed + 17);
    case "resetW": {
      const errs = findMisclassified(s.points, INIT_W).length;
      return {
        ...s,
        w: [...INIT_W],
        pocketW: [...INIT_W],
        pocketErrors: errs,
        cursor: 0,
        steps: 0,
        lastUpdatedIdx: null,
        playing: false,
      };
    }
    case "setAddLabel":
      return { ...s, addLabel: a.y };
    case "togglePocket":
      return { ...s, usePocket: a.v };
    case "addPoint": {
      const points = [...s.points, a.pt];
      const pocketErrors = findMisclassified(points, s.pocketW).length;
      const curErrors = findMisclassified(points, s.w).length;
      const bestPocket = curErrors < pocketErrors ? [...s.w] : s.pocketW;
      return {
        ...s,
        points,
        pocketW: bestPocket,
        pocketErrors: Math.min(pocketErrors, curErrors),
        playing: false,
      };
    }
    case "play":
      return { ...s, playing: true };
    case "pause":
      return { ...s, playing: false };
    case "step": {
      const res = plaStep(s.points, s.w, s.cursor);
      if (res.updatedIndex === null) {
        return { ...s, playing: false, lastUpdatedIdx: null };
      }
      const nextErrCount = res.misclassifiedAfter.length;
      const improved = nextErrCount <= s.pocketErrors;
      const nextSteps = s.steps + 1;
      return {
        ...s,
        w: res.w,
        pocketW: improved ? res.w : s.pocketW,
        pocketErrors: improved ? nextErrCount : s.pocketErrors,
        cursor: res.nextCursor,
        steps: nextSteps,
        lastUpdatedIdx: res.updatedIndex,
        playing: s.playing && nextErrCount > 0 && nextSteps < 250,
      };
    }
  }
}

/* ---------------- PLA Interactive Lab ---------------- */

const W = 640;
const H = 400;
const X_MIN = -3.2;
const X_MAX = 3.2;
const Y_MIN = -2.5;
const Y_MAX = 2.5;

function PlaInteractiveLab() {
  const [s, dispatch] = useReducer(plaReducer, 11, createPlaState);
  const store = useLiveStore();
  const active = useActiveToken();

  const activeW = s.usePocket ? s.pocketW : s.w;
  const misIndices = useMemo(() => findMisclassified(s.points, activeW), [s.points, activeW]);
  const misSet = useMemo(() => new Set(misIndices), [misIndices]);
  const rawMisIndices = useMemo(() => findMisclassified(s.points, s.w), [s.points, s.w]);
  const loss = useMemo(() => perceptronLoss(s.points, activeW), [s.points, activeW]);

  useEffect(() => {
    if (!s.playing) return;
    if (rawMisIndices.length === 0) return;
    const id = setInterval(() => dispatch({ type: "step" }), 340);
    return () => clearInterval(id);
  }, [s.playing, rawMisIndices.length]);

  const focusSample =
    s.lastUpdatedIdx !== null && s.points[s.lastUpdatedIdx]
      ? s.points[s.lastUpdatedIdx]
      : misIndices.length > 0
        ? s.points[misIndices[0]]
        : s.points[0];

  useEffect(() => {
    store.setValues({
      w: `[${activeW.map((v) => fmt(v, 2)).join(", ")}]`,
      w0: fmt(activeW[0], 2),
      sampleX: focusSample ? `[1, ${fmt(focusSample.x1, 2)}, ${fmt(focusSample.x2, 2)}]` : "—",
      sampleY: focusSample ? (focusSample.y === 1 ? "+1" : "−1") : "—",
      misCount: `${misIndices.length} điểm`,
      loss: fmt(loss, 3),
    });
  });

  const sx = (x: number) => ((x - X_MIN) / (X_MAX - X_MIN)) * W;
  const sy = (y: number) => H - ((y - Y_MIN) / (Y_MAX - Y_MIN)) * H;

  const { poly, lineSeg } = useMemo(
    () => clipPositiveHalfplane(activeW, X_MIN, X_MAX, Y_MIN, Y_MAX),
    [activeW],
  );

  // Normal vector arrow anchored at midpoint of visible hyperplane segment
  const normalArrow = useMemo(() => {
    if (!lineSeg) return null;
    const nrm = Math.hypot(activeW[1], activeW[2]);
    if (nrm < 1e-6) return null;
    const mx = 0.5 * (lineSeg[0][0] + lineSeg[1][0]);
    const my = 0.5 * (lineSeg[0][1] + lineSeg[1][1]);
    const ux = activeW[1] / nrm;
    const uy = activeW[2] / nrm;
    return {
      x1: sx(mx),
      y1: sy(my),
      x2: sx(mx + ux * 0.72),
      y2: sy(my + uy * 0.72),
    };
  }, [lineSeg, activeW]);

  const onCanvasClick = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    const py = ((e.clientY - rect.top) / rect.height) * H;
    const x1 = clamp(X_MIN + (px / W) * (X_MAX - X_MIN), X_MIN + 0.15, X_MAX - 0.15);
    const x2 = clamp(Y_MIN + ((H - py) / H) * (Y_MAX - Y_MIN), Y_MIN + 0.15, Y_MAX - 0.15);
    dispatch({
      type: "addPoint",
      pt: { x1: Number(x1.toFixed(2)), x2: Number(x2.toFixed(2)), y: s.addLabel },
    });
  };

  const converged = rawMisIndices.length === 0;

  return (
    <LabShell
      title="Perceptron Learning Algorithm (PLA) Từng bước"
      hint="Click lên mặt phẳng để thêm điểm +1 hoặc −1 mới (thử tạo điểm nhiễu trái dấu!)"
      badge={
        converged ? (
          <span className="fade-in rounded-full bg-green/15 px-2.5 py-0.5 text-[11px] font-semibold text-green">
            Hội tụ 100% ({s.steps} bước)
          </span>
        ) : (
          <span className="rounded-full bg-coral-soft px-2.5 py-0.5 text-[11px] font-semibold text-coral">
            Còn {misIndices.length} điểm sai
          </span>
        )
      }
      toolbar={
        <>
          <LabButton
            variant="primary"
            onClick={() => dispatch({ type: "step" })}
            disabled={converged}
          >
            +1 bước cập nhật
          </LabButton>
          {s.playing ? (
            <LabButton onClick={() => dispatch({ type: "pause" })}>❚❚ Tạm dừng</LabButton>
          ) : (
            <LabButton onClick={() => dispatch({ type: "play" })} disabled={converged}>
              ▶ Tự động
            </LabButton>
          )}
          <LabButton onClick={() => dispatch({ type: "newData" })}>↻ Dữ liệu mới</LabButton>
        </>
      }
      controls={
        <>
          <div className="text-[12px] font-medium text-ink-2">Nhãn khi click thêm điểm:</div>
          <Segmented
            value={s.addLabel === 1 ? "pos" : "neg"}
            onChange={(v) => dispatch({ type: "setAddLabel", y: v === "pos" ? 1 : -1 })}
            options={[
              { value: "pos", label: "+ Lớp +1 (Xanh)" },
              { value: "neg", label: "− Lớp −1 (Cam)" },
            ]}
          />

          <div className="rounded-xl border border-line bg-paper/70 px-3 py-2.5">
            <Toggle
              label={
                <span>
                  Chế độ <strong>Pocket PLA</strong> (giữ nghiệm ít lỗi nhất)
                </span>
              }
              checked={s.usePocket}
              onChange={(v) => dispatch({ type: "togglePocket", v })}
            />
            <p className="mt-1.5 text-[11.5px] leading-snug text-muted">
              Khi bạn click thêm điểm nhiễu khiến 2 lớp không còn khả tách tuyến tính, Pocket PLA luôn giữ lại siêu
              phẳng tốt nhất từng gặp ({s.pocketErrors} lỗi).
            </p>
          </div>

          <LabButton onClick={() => dispatch({ type: "resetW" })}>↺ Đặt lại đường thẳng w₀</LabButton>
        </>
      }
      stats={[
        { label: "Số bước cập nhật", value: String(s.steps) },
        {
          label: "Trọng số [w₀, w₁, w₂]",
          value: `[${activeW.map((v) => fmt(v, 2)).join(", ")}]`,
          tok: "w",
          color: ACCENT,
        },
        {
          label: "Số điểm sai |𝓜|",
          value: `${misIndices.length} / ${s.points.length}`,
          tok: "M",
          color: CORAL,
        },
        {
          label: "Perceptron Loss 𝓛(w)",
          value: fmt(loss, 3),
          tok: "loss",
          color: CORAL,
        },
        {
          label: "Kỷ lục Pocket",
          value: `${s.pocketErrors} lỗi`,
          color: GREEN,
        },
      ]}
    >
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="block w-full cursor-crosshair touch-none select-none"
        onPointerDown={onCanvasClick}
      >
        <defs>
          <marker
            id="pla-norm-arrow"
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6.5"
            markerHeight="6.5"
            orient="auto-start-reverse"
          >
            <path d="M0,0 L10,5 L0,10 z" fill={ACCENT} />
          </marker>
        </defs>

        {/* Negative background tint */}
        <rect x={0} y={0} width={W} height={H} fill={CORAL} fillOpacity={0.045} />

        {/* Positive half-plane polygon */}
        {poly.length >= 3 && (
          <polygon
            points={poly.map((p) => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ")}
            fill={ACCENT}
            fillOpacity={0.09}
          />
        )}

        {/* Grid & Axes */}
        {[-2, -1, 0, 1, 2].map((gx) => (
          <line
            key={`gx-${gx}`}
            x1={sx(gx)}
            y1={0}
            x2={sx(gx)}
            y2={H}
            stroke="var(--line)"
            strokeWidth={gx === 0 ? 1.3 : 0.7}
            strokeDasharray={gx === 0 ? undefined : "3 4"}
          />
        ))}
        {[-2, -1, 0, 1, 2].map((gy) => (
          <line
            key={`gy-${gy}`}
            x1={0}
            y1={sy(gy)}
            x2={W}
            y2={sy(gy)}
            stroke="var(--line)"
            strokeWidth={gy === 0 ? 1.3 : 0.7}
            strokeDasharray={gy === 0 ? undefined : "3 4"}
          />
        ))}

        {/* Hyperplane w^T x_bar = 0 */}
        {lineSeg && (
          <line
            x1={sx(lineSeg[0][0])}
            y1={sy(lineSeg[0][1])}
            x2={sx(lineSeg[1][0])}
            y2={sy(lineSeg[1][1])}
            stroke="var(--ink)"
            strokeWidth={active === "w" || active === "wNext" ? 3.2 : 2.2}
          />
        )}

        {/* Normal vector arrow w = [w1, w2]^T */}
        {normalArrow && (
          <g>
            <line
              x1={normalArrow.x1}
              y1={normalArrow.y1}
              x2={normalArrow.x2}
              y2={normalArrow.y2}
              stroke={ACCENT}
              strokeWidth={active === "w" ? 3.4 : 2.4}
              markerEnd="url(#pla-norm-arrow)"
            />
            <text
              x={normalArrow.x2 + 8}
              y={normalArrow.y2 - 6}
              className="fill-ink font-mono text-[11px] font-semibold"
            >
              w (+1)
            </text>
          </g>
        )}

        {/* Data points +1 and -1 with pulsing coral rings on misclassified points */}
        {s.points.map((pt, idx) => {
          const cx = sx(pt.x1);
          const cy = sy(pt.x2);
          const isMis = misSet.has(idx);
          const isJustUpdated = s.lastUpdatedIdx === idx;
          const color = pt.y === 1 ? ACCENT : CORAL;

          return (
            <g key={idx} transform={`translate(${cx.toFixed(1)}, ${cy.toFixed(1)})`}>
              {isMis && (
                <>
                  <circle
                    r={14}
                    fill="none"
                    stroke={CORAL}
                    strokeWidth={1.8}
                    opacity={0.75}
                    className="animate-ping"
                  />
                  <circle
                    r={11.5}
                    fill="none"
                    stroke={CORAL}
                    strokeWidth={active === "M" || active === "loss" ? 2.6 : 1.8}
                    strokeDasharray="3 2"
                  />
                </>
              )}
              {isJustUpdated && !isMis && (
                <circle r={12} fill="none" stroke={GREEN} strokeWidth={2} opacity={0.85} />
              )}

              {pt.y === 1 ? (
                <circle r={6.2} fill={color} stroke="var(--surface)" strokeWidth={2} />
              ) : (
                <rect
                  x={-5.5}
                  y={-5.5}
                  width={11}
                  height={11}
                  rx={2.5}
                  fill={color}
                  stroke="var(--surface)"
                  strokeWidth={2}
                />
              )}

              {/* Subtle score tooltip when hovering M or loss */}
              {isMis && (active === "M" || active === "loss") && (
                <text
                  y={-15}
                  textAnchor="middle"
                  className="fill-coral font-mono text-[10px] font-semibold"
                >
                  {fmt(-pt.y * plaScore(activeW, pt.x1, pt.x2), 2)}
                </text>
              )}
            </g>
          );
        })}

        {/* Legend pill */}
        <g transform="translate(12, 12)">
          <rect
            width={270}
            height={30}
            rx={15}
            fill="var(--surface)"
            fillOpacity={0.9}
            stroke="var(--line)"
          />
          <g transform="translate(16, 15)">
            <circle r={4.5} fill={ACCENT} />
            <text x={9} y={3.5} className="fill-ink font-mono text-[10px]">
              y = +1
            </text>
          </g>
          <g transform="translate(88, 15)">
            <rect x={-4.5} y={-4.5} width={9} height={9} rx={2} fill={CORAL} />
            <text x={9} y={3.5} className="fill-ink font-mono text-[10px]">
              y = −1
            </text>
          </g>
          <g transform="translate(162, 15)">
            <circle r={6} fill="none" stroke={CORAL} strokeWidth={1.5} strokeDasharray="2 2" />
            <text x={10} y={3.5} className="fill-coral font-mono text-[10px] font-semibold">
              Điểm sai (𝓜)
            </text>
          </g>
        </g>
      </svg>
    </LabShell>
  );
}

/* ---------------- Lesson Data ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Ra đời từ năm 1957 bởi Frank Rosenblatt, <strong>Perceptron Learning Algorithm (PLA)</strong> là viên gạch đầu
        tiên đặt nền móng cho cả Phân lớp tuyến tính (Linear Classification) lẫn Mạng Neural nhân tạo hiện đại. Bài
        toán cực kỳ trực quan: cho hai đám mây điểm mang nhãn <Tex>{"+1"}</Tex> và <Tex>{"-1"}</Tex>, làm sao tự động
        xoay và tịnh tiến một <strong>siêu phẳng phẳng</strong> <Tex>{"\\mathbf{w}^T\\bar{\\mathbf{x}} = 0"}</Tex> sao
        cho hai lớp nằm trọn về hai phía?
      </P>
      <P>
        Ý tưởng thiên tài của PLA nằm ở sự tối giản: nếu một điểm đã nằm đúng phía rồi thì <em>để yên không làm gì</em>;
        nếu phát hiện một điểm <Tex>{"(\\bar{\\mathbf{x}}_i, y_i)"}</Tex> nằm sai phía, ta chỉ việc{" "}
        <strong>kéo nhẹ vector pháp tuyến <Tex>{"\\mathbf{w}"}</Tex> về phía <Tex>{"y_i\\bar{\\mathbf{x}}_i"}</Tex></strong>.
        Định lý hội tụ Perceptron khẳng định rằng nếu dữ liệu khả tách tuyến tính, quy tắc cộng giản dị ấy{" "}
        <strong>chắc chắn dừng lại sau hữu hạn bước</strong>!
      </P>
      <Callout title="Từ bộ phân lớp nhị phân đến phân lớp đa lớp (Bài 9 & Bài 12 — machinelearningcoban.com)">
        Bản thân Perceptron (cũng như SVM nhị phân hay Logistic Regression) chỉ chia không gian thành 2 nửa. Để phân
        loại <Tex>{"C > 2"}</Tex> lớp (như nhận diện 10 chữ số viết tay <Tex>{"0..9"}</Tex>), thực tế công nghiệp ghép
        nhiều bộ phân lớp nhị phân theo hai chiến lược kinh điển: <strong>One-vs-Rest (OvR)</strong> và{" "}
        <strong>One-vs-One (OvO)</strong>.
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Ý nghĩa hình học của Pháp tuyến w & Biên có dấu",
      tex: "y_i(\\mathbf{w}^T\\bar{\\mathbf{x}}_i) > 0 \\iff \\text{đúng phía}, \\qquad y_i(\\mathbf{w}^T\\bar{\\mathbf{x}}_i) \\le 0 \\iff i \\in \\mathcal{M}",
      body: "Vector [w₁, …, w_d]ᵀ vuông góc với siêu phẳng và luôn chỉ thẳng vào miền dự đoán +1. Tích y_i(wᵀx̄_i) dương nghĩa là nhãn thật và dự đoán cùng dấu; âm hoặc bằng 0 nghĩa là điểm bị phân lớp sai.",
    },
    {
      title: "Định lý hội tụ Novikoff & Giới hạn bài toán XOR",
      tex: "T_{\\max} \\le \\left(\\dfrac{R}{\\gamma}\\right)^2, \\quad R = \\max_i \\|\\bar{\\mathbf{x}}_i\\|_2",
      body: "Nếu hai lớp cách nhau một khoảng lề dương γ > 0, PLA chắc chắn hội tụ 100% sau không quá (R/γ)² lần cập nhật. Ngược lại, nếu dữ liệu không khả tách tuyến tính (như cổng XOR), PLA chuẩn sẽ lặp vô tận không bao giờ dừng!",
    },
    {
      title: "Pocket Algorithm — Giữ nghiệm tốt nhất trong túi",
      tex: "\\mathbf{w}_{\\text{pocket}} = \\arg\\min_{\\mathbf{w}_t} |\\mathcal{M}(\\mathbf{w}_t)|",
      body: "Trong dữ liệu thực tế luôn có nhiễu/ngoại lai khiến không tồn tại đường thẳng đúng 100%. Pocket PLA vừa chạy cập nhật ngẫu nhiên vừa cất giữ trong 'túi áo' vector w_pocket có tổng số điểm lỗi ít nhất từng thấy.",
    },
    {
      title: "Mở rộng đa lớp (Bài 12 MLCB): One-vs-Rest vs One-vs-One",
      tex: "\\text{OvR: } C \\text{ bộ phân lớp} \\quad\\text{vs}\\quad \\text{OvO: } \\dfrac{C(C-1)}{2} \\text{ bộ phân lớp}",
      body: "One-vs-Rest huấn luyện C siêu phẳng (lớp c đối đầu toàn bộ C−1 lớp còn lại, chọn max w_c^T x̄), dễ bị mất cân bằng mẫu 1:(C−1). One-vs-One huấn luyện từng cặp lớp riêng lẻ rồi bỏ phiếu đa số — tổng số mô hình nhiều hơn nhưng mỗi mô hình chỉ học trên dữ liệu của 2 lớp nên cực nhanh!",
    },
  ],

  formulas: [
    {
      title: "Bộ phân lớp tuyến tính dấu (Linear Sign Classifier)",
      caption: "Mọi điểm nằm phía mũi tên pháp tuyến nhận nhãn +1, phía ngược lại nhận −1",
      tex: "\\hat{y} = \\operatorname{sgn}\\big(\\tok{w}{\\mathbf{w}}^T\\tok{xbar}{\\bar{\\mathbf{x}}}\\big) = \\operatorname{sgn}\\big(\\tok{w0}{w_0} + w_1 x_1 + \\dots + w_d x_d\\big)",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao ta ghép thêm số <Tex>{"1"}</Tex> vào đầu vector đặc trưng thành{" "}
              <Tex>{"\\bar{\\mathbf{x}} = [1, x_1, \\dots, x_d]^T"}</Tex> (thủ thuật Bias Trick)?
            </>
          ),
          answer: (
            <>
              Nếu không có <Tex>{"w_0"}</Tex>, phương trình <Tex>{"w_1 x_1 + w_2 x_2 = 0"}</Tex> bị ép phải đi qua gốc
              tọa độ <Tex>{"(0, 0)"}</Tex> nên mất hoàn toàn khả năng tịnh tiến! Ghép số <Tex>{"1"}</Tex> giúp gộp gọn{" "}
              <Tex>{"\\mathbf{w}_{1:d}^T\\mathbf{x} + w_0"}</Tex> thành một tích vô hướng duy nhất{" "}
              <Tex>{"\\mathbf{w}^T\\bar{\\mathbf{x}}"}</Tex>, nhờ đó cả góc xoay lẫn độ tịnh tiến đều được cập nhật bằng
              cùng một công thức vector đồng nhất.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Kiểm tra phân lớp và khoảng cách hình học tới siêu phẳng",
          scenario: (
            <>
              Cho siêu phẳng 2D có <Tex>{"\\mathbf{w} = [-2,\\, 3,\\, 4]^T"}</Tex> (<Tex>{"3x_1 + 4x_2 - 2 = 0"}</Tex>)
              và điểm <Tex>{"\\mathbf{x} = (2, 1)"}</Tex> mang nhãn thật <Tex>{"y = +1"}</Tex>.
            </>
          ),
          steps: [
            <>
              Vector mở rộng <Tex>{"\\bar{\\mathbf{x}} = [1, 2, 1]^T"}</Tex>. Tính điểm số:{" "}
              <Tex>{"\\mathbf{w}^T\\bar{\\mathbf{x}} = -2(1) + 3(2) + 4(1) = +8 > 0"}</Tex>.
            </>,
            <>
              Dự đoán <Tex>{"\\hat{y} = \\operatorname{sgn}(+8) = +1 = y"}</Tex> (phân lớp đúng!).
            </>,
            <>
              Khoảng cách Euclid từ điểm tới đường thẳng là{" "}
              <Tex>{"\\frac{|\\mathbf{w}^T\\bar{\\mathbf{x}}|}{\\sqrt{w_1^2+w_2^2}} = \\frac{8}{\\sqrt{3^2+4^2}} = \\frac{8}{5} = 1.6"}</Tex>.
            </>,
          ],
          result: (
            <>
              Điểm <Tex>{"(2, 1)"}</Tex> nằm đúng bên nửa mặt phẳng dương và cách ranh giới quyết định <strong>1.6</strong> đơn vị.
            </>
          ),
        },
        {
          title: "Suy luận đa lớp One-vs-Rest từ điểm số tuyến tính (Bài 12 MLCB)",
          scenario: (
            <>
              Có 3 lớp dùng chiến lược One-vs-Rest với 3 siêu phẳng đạt điểm số trên mẫu <Tex>{"\\bar{\\mathbf{x}}"}</Tex>{" "}
              lần lượt là <Tex>{"s_1 = -0.4,\\; s_2 = +1.8,\\; s_3 = +0.5"}</Tex>. Nếu cả <Tex>{"s_2"}</Tex> và{" "}
              <Tex>{"s_3"}</Tex> đều dương (vùng chồng lấn), ta gán nhãn nào?
            </>
          ),
          steps: [
            <>
              Hàm <Tex>{"\\operatorname{sgn}"}</Tex> cứng sẽ bối rối khi cả lớp 2 lẫn lớp 3 đều nhận{" "}
              <Tex>{"+1"}</Tex> (hoặc cả 3 đều nhận <Tex>{"-1"}</Tex>).
            </>,
            <>
              Trong OvR thực tế, ta so sánh <strong>độ tự tin đại số</strong> (đã chuẩn hóa độ dài pháp tuyến) và chọn{" "}
              <Tex>{"\\hat{c} = \\arg\\max_{c} \\frac{\\mathbf{w}_c^T\\bar{\\mathbf{x}}}{\\|\\mathbf{w}_{c,1:d}\\|_2}"}</Tex>.
            </>,
          ],
          result: (
            <>
              Giả sử các pháp tuyến đã chuẩn hóa đơn vị, mẫu được phân về <strong>lớp 2</strong> vì có lề dương lớn nhất (<Tex>{"+1.8"}</Tex>).
            </>
          ),
        },
      ],
    },
    {
      title: "Hàm mất mát Perceptron (Perceptron Criterion)",
      caption: "Hàm liên tục từng khúc trơn hơn hàm đếm lỗi 0–1 để dẫn đường cho SGD",
      tex: "\\tok{loss}{\\mathcal{L}(\\mathbf{w})} = \\sum_{i \\in \\tok{M}{\\mathcal{M}}} \\big(-\\tok{yi}{y_i}\\,\\tok{w}{\\mathbf{w}}^T\\tok{xbar}{\\bar{\\mathbf{x}}_i}\\big)",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao không tối ưu trực tiếp hàm đếm số điểm sai{" "}
              <Tex>{"\\mathcal{L}_{0/1}(\\mathbf{w}) = \\sum_{i \\in \\mathcal{M}} 1"}</Tex> bằng Gradient Descent?
            </>
          ),
          answer: (
            <>
              Hàm đếm lỗi 0–1 là hàm bậc thang rời rạc: khi nhích nhẹ <Tex>{"\\mathbf{w}"}</Tex> mà chưa vượt qua điểm
              nào thì số lỗi giữ nguyên không đổi, dẫn tới <strong>đạo hàm bằng <Tex>{"\\mathbf{0}"}</Tex> ở hầu khắp
              mọi nơi</strong> và không xác định tại chỗ nhảy bậc — Gradient Descent hoàn toàn mù phương hướng! Thay{" "}
              <Tex>{"1"}</Tex> bằng độ lệch đại số <Tex>{"-y_i\\mathbf{w}^T\\bar{\\mathbf{x}}_i > 0"}</Tex> biến hàm mục
              tiêu thành hàm tuyến tính từng khúc có đạo hàm khác không <Tex>{"-y_i\\bar{\\mathbf{x}}_i"}</Tex> dẫn
              thẳng về phía giảm lỗi!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính giá trị hàm mất mát Perceptron trên 3 mẫu",
          scenario: (
            <>
              Cho <Tex>{"\\mathbf{w} = [0, 1, -1]^T"}</Tex> và 3 điểm: <Tex>{"A(2, 1, y=+1)"}</Tex>,{" "}
              <Tex>{"B(1, 3, y=+1)"}</Tex>, <Tex>{"C(-1, -2, y=-1)"}</Tex>.
            </>
          ),
          steps: [
            <>
              Điểm A: <Tex>{"y_A(\\mathbf{w}^T\\bar{\\mathbf{x}}_A) = +1(2 - 1) = +1 > 0"}</Tex> (đúng → đóng góp lỗi <Tex>{"0"}</Tex>).
            </>,
            <>
              Điểm B: <Tex>{"y_B(\\mathbf{w}^T\\bar{\\mathbf{x}}_B) = +1(1 - 3) = -2 \\le 0 \\implies B \\in \\mathcal{M}"}</Tex>{" "}
              (đóng góp lỗi <Tex>{"+2"}</Tex>).
            </>,
            <>
              Điểm C: <Tex>{"y_C(\\mathbf{w}^T\\bar{\\mathbf{x}}_C) = -1(-1 - (-2)) = -1 \\le 0 \\implies C \\in \\mathcal{M}"}</Tex>{" "}
              (đóng góp lỗi <Tex>{"+1"}</Tex>).
            </>,
          ],
          result: (
            <>
              Tập điểm sai là <Tex>{"\\mathcal{M} = \\{B, C\\}"}</Tex> và tổng mất mát{" "}
              <Tex>{"\\mathcal{L}(\\mathbf{w}) = 2 + 1 = 3"}</Tex>.
            </>
          ),
        },
        {
          title: "Viết lại dưới dạng tổng toàn tập giống Hinge Loss của SVM",
          scenario: (
            <>
              Biểu diễn <Tex>{"\\mathcal{L}(\\mathbf{w})"}</Tex> trên toàn bộ <Tex>{"N"}</Tex> điểm mà không cần ký hiệu
              tập con <Tex>{"\\mathcal{M}"}</Tex> phụ thuộc vào <Tex>{"\\mathbf{w}"}</Tex>.
            </>
          ),
          steps: [
            <>
              Với điểm đúng (<Tex>{"-y_i\\mathbf{w}^T\\bar{\\mathbf{x}}_i < 0"}</Tex>) ta lấy <Tex>{"0"}</Tex>; với điểm sai ta lấy{" "}
              <Tex>{"-y_i\\mathbf{w}^T\\bar{\\mathbf{x}}_i"}</Tex>.
            </>,
            <>
              Vậy <Tex>{"\\mathcal{L}(\\mathbf{w}) = \\sum_{i=1}^N \\max\\big(0,\\; -y_i\\mathbf{w}^T\\bar{\\mathbf{x}}_i\\big)"}</Tex>.
            </>,
          ],
          result: (
            <>
              So với Hinge Loss của SVM <Tex>{"\\max(0,\\; 1 - y_i\\mathbf{w}^T\\bar{\\mathbf{x}}_i)"}</Tex>, Perceptron
              chỉ đòi lề vượt qua <Tex>{"0"}</Tex> thay vì đòi lề an toàn bằng <Tex>{"1"}</Tex> — đó là lý do PLA dừng
              ngay ở siêu phẳng đầu tiên tách được dữ liệu chứ không tìm lề cực đại!
            </>
          ),
        },
      ],
    },
    {
      title: "Quy tắc cập nhật PLA (SGD với η = 1 trên từng điểm sai)",
      caption: "Cộng yᵢx̄ᵢ xoay trực tiếp pháp tuyến w về phía làm điểm thứ i bớt sai hơn",
      tex: "\\tok{wNext}{\\mathbf{w}} \\leftarrow \\tok{w}{\\mathbf{w}} + \\tok{yi}{y_i}\\tok{xbar}{\\bar{\\mathbf{x}}_i} \\qquad (\\forall i \\in \\tok{M}{\\mathcal{M}})",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao trong PLA ta có thể bỏ qua hằng số tốc độ học <Tex>{"\\eta"}</Tex> (tức chọn luôn{" "}
              <Tex>{"\\eta = 1"}</Tex>) mà không sợ vọt lố mất hội tụ?
            </>
          ),
          answer: (
            <>
              Nếu khởi tạo <Tex>{"\\mathbf{w}_0 = \\mathbf{0}"}</Tex>, việc nhân <Tex>{"\\eta > 0"}</Tex> vào mọi bước
              cập nhật chỉ phóng đại toàn bộ vector <Tex>{"\\mathbf{w}_t"}</Tex> lên cùng một hằng số dương{" "}
              <Tex>{"\\eta"}</Tex>! Mà phương trình siêu phẳng <Tex>{"(\\eta\\mathbf{w})^T\\bar{\\mathbf{x}} = 0"}</Tex>{" "}
              và dấu <Tex>{"\\operatorname{sgn}(\\eta\\mathbf{w}^T\\bar{\\mathbf{x}})"}</Tex>{" "}
              <strong>bất biến hoàn toàn với phép nhân số dương</strong>, nên <Tex>{"\\eta = 1"}</Tex> hay{" "}
              <Tex>{"\\eta = 0.01"}</Tex> tạo ra chính xác cùng một dãy siêu phẳng hình học!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Chứng minh điểm sai chắc chắn tiến gần (hoặc vượt sang) phía đúng sau 1 bước",
          scenario: (
            <>
              Giả sử mẫu <Tex>{"(\\bar{\\mathbf{x}}_i, y_i)"}</Tex> đang bị sai:{" "}
              <Tex>{"y_i(\\mathbf{w}_{\\text{cũ}}^T\\bar{\\mathbf{x}}_i) \\le 0"}</Tex>. Tính tích có dấu mới sau khi cập
              nhật <Tex>{"\\mathbf{w}_{\\text{mới}} = \\mathbf{w}_{\\text{cũ}} + y_i\\bar{\\mathbf{x}}_i"}</Tex>.
            </>
          ),
          steps: [
            <>
              Nhân vô hướng hai vế với <Tex>{"y_i\\bar{\\mathbf{x}}_i"}</Tex>:{" "}
              <Tex>{"y_i(\\mathbf{w}_{\\text{mới}}^T\\bar{\\mathbf{x}}_i) = y_i(\\mathbf{w}_{\\text{cũ}}^T\\bar{\\mathbf{x}}_i) + y_i^2\\|\\bar{\\mathbf{x}}_i\\|_2^2"}</Tex>.
            </>,
            <>
              Vì <Tex>{"y_i \\in \\{-1, +1\\} \\implies y_i^2 = 1"}</Tex> và{" "}
              <Tex>{"\\|\\bar{\\mathbf{x}}_i\\|_2^2 = 1 + \\|\\mathbf{x}_i\\|_2^2 \\ge 1 > 0"}</Tex>.
            </>,
          ],
          result: (
            <>
              Biên đúng dấu <Tex>{"y_i(\\mathbf{w}^T\\bar{\\mathbf{x}}_i)"}</Tex> luôn <strong>tăng nghiêm ngặt thêm một lượng{" "}
              <Tex>{"\\|\\bar{\\mathbf{x}}_i\\|_2^2 \\ge 1"}</Tex></strong> sau bước cập nhật!
            </>
          ),
        },
        {
          title: "Chạy tay 2 bước PLA từ gốc w₀ = [0, 0, 0]ᵀ",
          scenario: (
            <>
              Cho 2 điểm: <Tex>{"\\mathbf{x}_1 = (2, 1),\\, y_1 = +1"}</Tex> và{" "}
              <Tex>{"\\mathbf{x}_2 = (1, 3),\\, y_2 = -1"}</Tex>. Khởi tạo <Tex>{"\\mathbf{w}_0 = [0, 0, 0]^T"}</Tex>.
            </>
          ),
          steps: [
            <>
              Xét mẫu 1: <Tex>{"y_1(\\mathbf{w}_0^T\\bar{\\mathbf{x}}_1) = 0 \\le 0"}</Tex> (sai) →{" "}
              <Tex>{"\\mathbf{w}_1 = [0,0,0]^T + (+1)[1, 2, 1]^T = [1, 2, 1]^T"}</Tex>.
            </>,
            <>
              Xét mẫu 2 với <Tex>{"\\mathbf{w}_1"}</Tex>:{" "}
              <Tex>{"y_2(\\mathbf{w}_1^T\\bar{\\mathbf{x}}_2) = -1(1 + 2(1) + 1(3)) = -6 \\le 0"}</Tex> (sai) →{" "}
              <Tex>{"\\mathbf{w}_2 = [1, 2, 1]^T + (-1)[1, 1, 3]^T = [0, 1, -2]^T"}</Tex>.
            </>,
            <>
              Kiểm tra lại với <Tex>{"\\mathbf{w}_2 = [0, 1, -2]^T"}</Tex> (đường <Tex>{"x_1 - 2x_2 = 0"}</Tex>): mẫu 1 cho{" "}
              <Tex>{"+1(2 - 2) = 0"}</Tex> → thêm 1 nhịp nữa <Tex>{"\\mathbf{w}_3 = [1, 3, -1]^T"}</Tex> tách đúng cả hai (<Tex>{"+6 > 0"}</Tex> và <Tex>{"-1 < 0"}</Tex>)!
            </>,
          ],
          result: (
            <>
              Sau 3 phép cộng vector số nguyên cực gọn, <Tex>{"\\mathbf{w}_3 = [1, 3, -1]^T"}</Tex> phân tách hoàn hảo
              hai điểm.
            </>
          ),
        },
      ],
    },
  ],

  lab: <PlaInteractiveLab />,

  experiments: [
    <>
      Bấm <strong>+1 bước cập nhật</strong> liên tiếp để quan sát vòng tròn đỏ nhấp nháy trên một điểm sai khiến mũi tên
      pháp tuyến <Tex>{"\\mathbf{w}"}</Tex> xoay từng nấc cho tới khi báo <strong>Hội tụ 100%</strong>.
    </>,
    <>
      Sau khi đã hội tụ, chọn <strong>− Lớp −1 (Cam)</strong> rồi click thả một điểm cam nằm sâu bên trong đám mây xanh
      dương: dữ liệu trở nên không khả tách tuyến tính! Bấm <strong>▶ Tự động</strong> để thấy PLA thuần bị giật qua lại.
    </>,
    <>
      Ngay trên tập nhiễu đó, gạt bật <strong>Pocket PLA</strong>: đường thẳng hiển thị lập tức khóa vào kỷ lục ít lỗi
      nhất (<Tex>{"1"}</Tex> lỗi ngoại lai duy nhất) thay vì chao đảo theo bước lặp cuối.
    </>,
    <>
      Bấm <strong>↻ Dữ liệu mới</strong> vài lần để thử các góc nghiêng đám mây dữ liệu khác nhau: khi khe hở giữa hai
      lớp hẹp, số bước cập nhật cần thiết tăng vọt đúng theo định lý <Tex>{"(R/\\gamma)^2"}</Tex>!
    </>,
  ],

  applications: [
    {
      field: "Phân loại Văn bản Dữ liệu Lớn",
      title: "Online Passive-Aggressive & Averaged Perceptron",
      formulaLink: "\\mathbf{w}_{\\text{avg}} = \\frac{1}{T}\\sum_{t=1}^T \\mathbf{w}_t",
      description:
        "Trong gắn nhãn từ loại (POS Tagging) và lọc thư rác trực tuyến với hàng triệu đặc trưng n-gram thưa, Averaged Perceptron đạt độ chính xác sát SVM nhưng tốc độ huấn luyện chỉ tốn vài mili-giây mỗi nghìn câu.",
    },
    {
      field: "Phân lớp Đa lớp Công nghiệp",
      title: "Chiến lược OvO & OvR trong Scikit-learn / LIBSVM",
      formulaLink: "\\text{LinearSVC} \\to \\text{OvR}, \\qquad \\text{SVC(kernel='rbf')} \\to \\text{OvO}",
      description:
        "Khi số mẫu N lớn và dùng bộ phân lớp phi tuyến bậc O(N²–N³), LIBSVM mặc định dùng One-vs-One vì mỗi bài toán con chỉ chứa 2N/C mẫu, thực tế chạy nhanh hơn One-vs-Rest gấp nhiều lần!",
    },
    {
      field: "Lịch sử & Kiến trúc Phần cứng AI",
      title: "Tiền thân trực tiếp của Lớp Tuyến tính (Dense / Linear Layer)",
      formulaLink: "a = f\\!\\left(\\sum_{j=1}^d w_j x_j + b\\right)",
      description:
        "Thay hàm bước nhảy cứng sgn(·) không khả vi của Perceptron bằng các hàm kích hoạt trơn (Sigmoid, ReLU, GELU) và xếp chồng nhiều lớp chính là cách nhân loại tiến từ PLA 1957 tới Deep Learning.",
    },
  ],

  exercises: [
    {
      title: "So sánh chi phí tính toán One-vs-Rest (OvR) và One-vs-One (OvO) — Bài 12 MLCB",
      kind: "Tính toán",
      formulaTex: "C \\text{ mô hình cỡ } N \\quad\\text{vs}\\quad \\tfrac{C(C-1)}{2} \\text{ mô hình cỡ } \\tfrac{2N}{C}",
      sourceNote: "Bài 12: Binary Classifiers for Multi-class — machinelearningcoban.com",
      problem: (
        <>
          Xét tập ảnh chữ số MNIST có <Tex>{"N = 60{,}000"}</Tex> mẫu chia đều cho <Tex>{"C = 10"}</Tex> lớp (mỗi lớp{" "}
          <Tex>{"6{,}000"}</Tex> mẫu). Giả sử thời gian huấn luyện một bộ phân lớp nhị phân trên <Tex>{"m"}</Tex> mẫu tỷ
          lệ với <Tex>{"m^2"}</Tex> (điển hình của Kernel SVM). Hãy tính: (a) số bộ phân lớp phải huấn luyện, (b) số mẫu
          mỗi bộ phân lớp học, và (c) tỷ số tổng thời gian huấn luyện giữa OvR và OvO!
        </>
      ),
      hint: (
        <>
          Tổng chi phí bằng <em>(số lượng bộ phân lớp) × (số mẫu mỗi bộ)²</em>.
        </>
      ),
      solutionSteps: [
        <>
          <strong>One-vs-Rest (OvR):</strong> huấn luyện <Tex>{"C = 10"}</Tex> bộ phân lớp; mỗi bộ học trên toàn bộ{" "}
          <Tex>{"m_{\\text{OvR}} = 60{,}000"}</Tex> mẫu (gồm 6,000 dương và 54,000 âm — lệch 1:9). Tổng chi phí tỷ lệ
          với <Tex>{"10 \\times (60{,}000)^2 = 3.6 \\times 10^{10}"}</Tex>.
        </>,
        <>
          <strong>One-vs-One (OvO):</strong> huấn luyện <Tex>{"\\frac{10 \\times 9}{2} = 45"}</Tex> bộ phân lớp; nhưng
          mỗi bộ chỉ học trên 2 lớp tức <Tex>{"m_{\\text{OvO}} = 12{,}000"}</Tex> mẫu cân bằng 1:1!
        </>,
        <>
          Tổng chi phí của OvO tỷ lệ với <Tex>{"45 \\times (12{,}000)^2 = 6.48 \\times 10^9"}</Tex>.
        </>,
        <>
          Lập tỷ số: <Tex>{"\\frac{T_{\\text{OvR}}}{T_{\\text{OvO}}} = \\frac{3.6 \\times 10^{10}}{6.48 \\times 10^9} = \\frac{50}{9} \\approx 5.56"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          Dù phải huấn luyện <strong>45 mô hình</strong> thay vì <strong>10 mô hình</strong>, <strong>One-vs-One</strong>{" "}
          vẫn <strong>nhanh gấp ~5.56 lần</strong> One-vs-Rest khi thuật toán cơ sở có độ phức tạp bậc hai{" "}
          <Tex>{"\\mathcal{O}(m^2)"}</Tex>!
        </>
      ),
    },
    {
      title: "Chứng minh Perceptron đơn lẻ không thể biểu diễn hàm cổng XOR",
      kind: "Bản chất & Chứng minh",
      formulaTex: "y(0,0)=-1,\\; y(1,1)=-1,\\; y(0,1)=+1,\\; y(1,0)=+1",
      sourceNote: "Định lý Minsky & Papert (1969) — Sách MLCB",
      problem: (
        <>
          Chứng minh bằng đại số sơ cấp rằng không tồn tại bất kỳ bộ ba số thực{" "}
          <Tex>{"(w_0, w_1, w_2)"}</Tex> nào thỏa mãn đồng thời 4 bất đẳng thức phân lớp đúng của bài toán XOR trên 4
          đỉnh hình vuông đơn vị.
        </>
      ),
      hint: (
        <>
          Viết 4 bất đẳng thức nghiêm ngặt cho 4 điểm rồi cộng hai cặp chéo nhau lại.
        </>
      ),
      solutionSteps: [
        <>
          Giả sử phản chứng tồn tại <Tex>{"(w_0, w_1, w_2)"}</Tex> phân tách đúng cả 4 đỉnh:
          tại <Tex>{"(0,0)"}</Tex>: <Tex>{"w_0 < 0"}</Tex> (1); tại <Tex>{"(1,1)"}</Tex>:{" "}
          <Tex>{"w_0 + w_1 + w_2 < 0"}</Tex> (2).
        </>,
        <>
          Tại hai điểm dương <Tex>{"(1,0)"}</Tex> và <Tex>{"(0,1)"}</Tex>:{" "}
          <Tex>{"w_0 + w_1 > 0"}</Tex> (3) và <Tex>{"w_0 + w_2 > 0"}</Tex> (4).
        </>,
        <>
          Cộng vế theo vế (1) và (2) được: <Tex>{"2w_0 + w_1 + w_2 < 0"}</Tex>.
        </>,
        <>
          Nhưng cộng vế theo vế (3) và (4) lại được: <Tex>{"2w_0 + w_1 + w_2 > 0"}</Tex> — mâu thuẫn trực tiếp!
        </>,
      ],
      finalAnswer: (
        <>
          Hệ 4 bất đẳng thức tuyến tính vô nghiệm, chứng tỏ XOR không khả tách tuyến tính và đòi hỏi mạng nhiều lớp
          (MLP) hoặc biến đổi đặc trưng phi tuyến.
        </>
      ),
    },
    {
      title: "Bẫy thực hành: Vùng mù biểu quyết hòa phiếu (Voting Tie) trong One-vs-One",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "1 \\succ 2,\\quad 2 \\succ 3,\\quad 3 \\succ 1 \\implies \\text{1 phiếu mỗi lớp!}",
      sourceNote: "Bài 12: Multi-class Classification — machinelearningcoban.com",
      problem: (
        <>
          Với <Tex>{"C = 3"}</Tex> lớp, phương pháp One-vs-One dựng 3 đường phân cách cho 3 cặp{" "}
          <Tex>{"(1,2),\\, (2,3),\\, (3,1)"}</Tex>. Điều gì xảy ra tại vùng tam giác nhỏ ở trung tâm nơi bộ (1 vs 2)
          chọn lớp 1, bộ (2 vs 3) chọn lớp 2, còn bộ (3 vs 1) lại chọn lớp 3? Làm sao phá thế hòa phiếu này?
        </>
      ),
      hint: (
        <>
          Thay vì chỉ cộng phiếu cứng <Tex>{"\\{0, 1\\}"}</Tex>, hãy tận dụng độ lớn khoảng cách có dấu hoặc xác suất dự đoán.
        </>
      ),
      solutionSteps: [
        <>
          Mỗi lớp trong 3 lớp đều nhận đúng <strong>1 phiếu bầu</strong> (nghịch lý Condorcet giống trò Kéo–Búa–Bao), tạo
          ra một đa giác mơ hồ ở giao vùng trung tâm không phân định được lớp thắng.
        </>,
        <>
          Cách xử lý chuẩn trong thực tế (như <code>decision_function_shape=&apos;ovr&apos;</code> của scikit-learn): bên
          cạnh số phiếu thắng nguyên, cộng tổng điểm tự tin chuẩn hóa (hoặc xác suất Platt scaling) của từng cặp để phân
          định thắng thua mượt mà.
        </>,
        <>
          Một lựa chọn triệt để hơn khi muốn huấn luyện đầu-cuối nhất quán là dùng <strong>Softmax Regression</strong>{" "}
          để học đồng thời cả <Tex>{"C"}</Tex> vector trọng số trong một hàm mục tiêu lồi duy nhất.
        </>,
      ],
      finalAnswer: (
        <>
          Biểu quyết cứng trong OvO lẫn ngưỡng cứng trong OvR đều sinh ra <strong>vùng nhập nhằng (ambiguous regions)</strong>;
          cần dùng điểm tự tin liên tục hoặc chuyển sang <strong>Softmax Regression</strong>.
        </>
      ),
    },
  ],

  takeaways: [
    <>
      Perceptron phân lớp bằng dấu <Tex>{"\\hat{y} = \\operatorname{sgn}(\\mathbf{w}^T\\bar{\\mathbf{x}})"}</Tex> và cập
      nhật cực gọn <Tex>{"\\mathbf{w} \\leftarrow \\mathbf{w} + y_i\\bar{\\mathbf{x}}_i"}</Tex> trên từng điểm bị sai.
    </>,
    <>
      Định lý Novikoff đảm bảo PLA dừng sau hữu hạn bước khi dữ liệu khả tách tuyến tính, nhưng lặp vô tận nếu có nhiễu
      hoặc cấu trúc phi tuyến (như XOR).
    </>,
    <>
      <strong>Pocket Algorithm</strong> khắc phục nhiễu bằng cách lưu giữ vector trọng số đạt ít lỗi nhất từng xuất hiện.
    </>,
    <>
      Để mở rộng bộ phân lớp nhị phân sang <Tex>{"C"}</Tex> lớp: <strong>One-vs-Rest</strong> dùng <Tex>{"C"}</Tex> mô
      hình trên toàn tập, còn <strong>One-vs-One</strong> dùng <Tex>{"C(C-1)/2"}</Tex> mô hình nhỏ theo từng cặp lớp.
    </>,
  ],
};

export default function PerceptronLesson() {
  return <CompleteLesson data={data} />;
}
