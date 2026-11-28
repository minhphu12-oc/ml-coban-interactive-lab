"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Slider, Toggle } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  CONVEX_PRESETS,
  evaluateFirstOrderBound,
  evaluateJensen,
  type ConvexPresetId,
} from "@/lib/ml/g5";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  theta: {
    label: "Hệ số nội suy θ ∈ [0, 1]",
    desc: "Tỷ trọng pha trộn giữa hai đầu mút x và y trên đoạn thẳng nối chúng.",
    live: "theta",
    color: PURPLE,
  },
  x: {
    label: "Điểm đầu mút x",
    desc: "Hoành độ điểm neo thứ nhất (cũng là điểm tiếp xúc khi bật tiếp tuyến bậc nhất).",
    live: "x",
    color: ACCENT,
  },
  y: {
    label: "Điểm đầu mút y",
    desc: "Hoành độ điểm neo thứ hai để tạo dây cung hoặc kiểm tra cận dưới tiếp tuyến.",
    live: "y",
    color: AMBER,
  },
  xtheta: {
    label: "Tổ hợp lồi x_θ = θx + (1−θ)y",
    desc: "Điểm nằm trên đoạn thẳng nối x và y theo tỷ lệ θ.",
    live: "xtheta",
    color: PURPLE,
  },
  fxtheta: {
    label: "Giá trị hàm f(x_θ)",
    desc: "Tung độ thực tế trên đường cong tại điểm tổ hợp lồi x_θ.",
    live: "fxtheta",
    color: GREEN,
  },
  chord: {
    label: "Tung độ dây cung θf(x) + (1−θ)f(y)",
    desc: "Độ cao của đoạn thẳng nối (x, f(x)) và (y, f(y)) ngay phía trên/dưới x_θ.",
    live: "chord",
    color: CORAL,
  },
  fx: {
    label: "Giá trị gốc f(x)",
    desc: "Tung độ tại điểm tiếp xúc x của xấp xỉ tuyến tính bậc nhất.",
    live: "fx",
    color: ACCENT,
  },
  fy: {
    label: "Giá trị đích f(y)",
    desc: "Tung độ thực tế của hàm tại y — với hàm lồi, luôn nằm từ đường tiếp tuyến trở lên.",
    live: "fy",
    color: GREEN,
  },
  grad: {
    label: "Đạo hàm / Gradient ∇f(x)",
    desc: "Độ dốc của siêu phẳng tiếp tuyến tại x.",
    live: "grad",
    color: PURPLE,
  },
  tangent: {
    label: "Cận dưới bậc nhất f(x) + ∇f(x)ᵀ(y−x)",
    desc: "Giá trị của tiếp tuyến tại hoành độ y — đóng vai trò sàn đỡ toàn cục cho mọi hàm lồi khả vi.",
    live: "tangent",
    color: CORAL,
  },
  hess: {
    label: "Đạo hàm bậc hai / Hessian ∇²f(x)",
    desc: "Độ cong cục bộ tại x_θ; không âm (⪰ 0) ở mọi nơi khi và chỉ khi hàm lồi.",
    live: "hess",
    color: GREEN,
  },
  quadform: {
    label: "Dạng toàn phương vᵀ∇²f(x)v",
    desc: "Độ cong theo hướng vector v bất kỳ; dấu ≥ 0 bảo đảm đồ thị luôn uốn cong hướng lên.",
    color: ACCENT,
  },
  v: {
    label: "Vector hướng thử v ∈ ℝᵈ",
    desc: "Mọi hướng dịch chuyển khả dĩ trong không gian đặc trưng.",
    color: INK,
  },
};

/* ---------------- Interactive Lab ---------------- */

const W = 500;
const H = 390;
const PAD_L = 44;
const PAD_R = 24;
const PAD_T = 24;
const PAD_B = 36;

function JensenEpigraphLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [presetId, setPresetId] = useState<ConvexPresetId>("quad");
  const [xVal, setXVal] = useState<number>(-1.55);
  const [yVal, setYVal] = useState<number>(1.85);
  const [theta, setTheta] = useState<number>(0.45);
  const [showTangent, setShowTangent] = useState<boolean>(false);

  const svgRef = useRef<SVGSVGElement>(null);
  const dragTarget = useRef<"x" | "y" | null>(null);

  const preset = CONVEX_PRESETS[presetId];
  const [domMin, domMax] = preset.domain;
  const [yMin, yMax] = preset.yRange;

  const xClamped = clamp(xVal, domMin, domMax);
  const yClamped = clamp(yVal, domMin, domMax);

  const jensen = useMemo(
    () => evaluateJensen(preset.f, xClamped, yClamped, theta),
    [preset, xClamped, yClamped, theta],
  );

  const firstOrder = useMemo(
    () => evaluateFirstOrderBound(preset.f, preset.df, xClamped, yClamped),
    [preset, xClamped, yClamped],
  );

  const hessAtXTheta = useMemo(() => preset.d2f(jensen.xTheta), [preset, jensen.xTheta]);

  useEffect(() => {
    store.setValues({
      theta: fmt(jensen.theta, 2),
      x: fmt(xClamped, 2),
      y: fmt(yClamped, 2),
      xtheta: fmt(jensen.xTheta, 2),
      fxtheta: fmt(jensen.fxTheta, 3),
      chord: fmt(jensen.chordValue, 3),
      fx: fmt(jensen.fx, 3),
      fy: fmt(jensen.fy, 3),
      grad: fmt(firstOrder.dfx0, 3),
      tangent: fmt(firstOrder.tangentY, 3),
      hess: fmt(hessAtXTheta, 3),
    });
  }, [store, jensen, firstOrder, xClamped, yClamped, hessAtXTheta]);

  const sx = (u: number) => PAD_L + ((u - domMin) / (domMax - domMin)) * (W - PAD_L - PAD_R);
  const sy = (v: number) => H - PAD_B - ((v - yMin) / (yMax - yMin)) * (H - PAD_T - PAD_B);

  const { curvePath, epigraphPath } = useMemo(() => {
    const steps = 160;
    const pts: string[] = [];
    for (let i = 0; i <= steps; i++) {
      const u = domMin + (i / steps) * (domMax - domMin);
      const v = preset.f(u);
      pts.push(`${i === 0 ? "M" : "L"}${sx(u).toFixed(2)},${sy(v).toFixed(2)}`);
    }
    const cPath = pts.join(" ");
    const ePath = `${cPath} L${sx(domMax).toFixed(2)},${PAD_T} L${sx(domMin).toFixed(2)},${PAD_T} Z`;
    return { curvePath: cPath, epigraphPath: ePath };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [presetId, domMin, domMax, yMin, yMax]);

  const toDomainX = (e: React.PointerEvent) => {
    const rect = svgRef.current!.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    const raw = domMin + ((px - PAD_L) / (W - PAD_L - PAD_R)) * (domMax - domMin);
    return clamp(raw, domMin, domMax);
  };

  const onPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    const targetAttr = (e.target as Element).getAttribute("data-handle");
    if (targetAttr === "x" || targetAttr === "y") {
      dragTarget.current = targetAttr;
      svgRef.current!.setPointerCapture(e.pointerId);
    }
  };

  const onPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!dragTarget.current) return;
    const u = toDomainX(e);
    if (dragTarget.current === "x") setXVal(u);
    else setYVal(u);
  };

  const onPointerUp = () => {
    dragTarget.current = null;
  };

  const tangentVisible = showTangent || active === "tangent" || active === "grad";
  const gapColor = jensen.holds ? GREEN : CORAL;
  const hiChord = active === "chord" || active === "theta";
  const hiCurve = active === "fxtheta" || active === "hess";

  const tanLeftY = jensen.fx + firstOrder.dfx0 * (domMin - xClamped);
  const tanRightY = jensen.fx + firstOrder.dfx0 * (domMax - xClamped);

  const presetButtons: { id: ConvexPresetId; short: string }[] = [
    { id: "quad", short: "x²" },
    { id: "exp", short: "e^{0.6x}" },
    { id: "neglog", short: "−ln(x+3)" },
    { id: "nonconvex", short: "sin(1.8x)+0.15x²" },
  ];

  const xTicks = [-2, -1, 0, 1, 2];
  const yStep = yMax - yMin > 5 ? 2 : 1;
  const yTicks: number[] = [];
  for (let v = Math.ceil(yMin); v <= Math.floor(yMax); v += yStep) {
    yTicks.push(v);
  }

  return (
    <LabShell
      title="Bất đẳng thức Jensen & Miền trên đồ thị (Epigraph)"
      hint="Kéo trực tiếp điểm x hoặc y trên đồ thị · Đổi hàm không lồi để thấy dây cung cắt ra ngoài epigraph"
      badge={
        <span
          className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
            jensen.holds ? "bg-green/15 text-green" : "bg-coral-soft text-coral"
          }`}
        >
          {jensen.holds ? "Jensen đúng (Δ ≥ 0)" : "Vi phạm Jensen (Δ < 0)"}
        </span>
      }
      toolbar={
        <>
          {presetButtons.map((b) => (
            <LabButton
              key={b.id}
              variant={presetId === b.id ? "primary" : "ghost"}
              onClick={() => {
                setPresetId(b.id);
                if (b.id === "nonconvex") {
                  setXVal(-0.35);
                  setYVal(1.95);
                  setTheta(0.52);
                } else if (b.id === "neglog") {
                  setXVal(-1.9);
                  setYVal(1.8);
                  setTheta(0.5);
                }
              }}
            >
              {b.short}
            </LabButton>
          ))}
        </>
      }
      controls={
        <>
          <Slider
            label="Điểm đầu mút"
            tex="x"
            tok="x"
            value={xClamped}
            min={domMin}
            max={domMax}
            step={0.02}
            onChange={setXVal}
          />
          <Slider
            label="Điểm đầu mút"
            tex="y"
            tok="y"
            value={yClamped}
            min={domMin}
            max={domMax}
            step={0.02}
            onChange={setYVal}
          />
          <Slider
            label="Tỷ lệ nội suy"
            tex="\theta"
            tok="theta"
            value={theta}
            min={0}
            max={1}
            step={0.01}
            onChange={setTheta}
          />
          <div className="px-2 pt-1">
            <Toggle
              label="Cận dưới tiếp tuyến bậc 1 tại x"
              checked={showTangent}
              onChange={setShowTangent}
            />
          </div>
          {presetId === "nonconvex" && jensen.holds && (
            <LabButton
              onClick={() => {
                setXVal(-0.2);
                setYVal(1.85);
                setTheta(0.52);
              }}
            >
              ⚡ Nhảy tới cặp (x, y) vi phạm
            </LabButton>
          )}
        </>
      }
      stats={[
        { label: "x_θ = θx + (1−θ)y", value: fmt(jensen.xTheta, 2), tok: "xtheta", color: PURPLE },
        { label: "Dây cung θf(x)+(1−θ)f(y)", value: fmt(jensen.chordValue, 3), tok: "chord", color: CORAL },
        { label: "Giá trị hàm f(x_θ)", value: fmt(jensen.fxTheta, 3), tok: "fxtheta", color: GREEN },
        {
          label: "Độ chênh Jensen Δ",
          value: `${jensen.gap >= 0 ? "+" : ""}${fmt(jensen.gap, 3)}`,
          color: gapColor,
        },
        {
          label: "Độ cong f″(x_θ)",
          value: fmt(hessAtXTheta, 3),
          tok: "hess",
          color: hessAtXTheta >= -1e-9 ? GREEN : CORAL,
        },
      ]}
    >
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="block w-full touch-none select-none"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      >
        <defs>
          <clipPath id="g5-jensen-clip">
            <rect x={PAD_L} y={PAD_T} width={W - PAD_L - PAD_R} height={H - PAD_T - PAD_B} />
          </clipPath>
        </defs>

        {/* Grid & Axes */}
        <g>
          {xTicks.map((tx) => (
            <g key={`gx-${tx}`}>
              <line
                x1={sx(tx)}
                y1={PAD_T}
                x2={sx(tx)}
                y2={H - PAD_B}
                stroke="var(--line)"
                strokeWidth={tx === 0 ? 1.3 : 0.7}
              />
              <text
                x={sx(tx)}
                y={H - PAD_B + 16}
                textAnchor="middle"
                className="fill-muted font-mono text-[10px]"
              >
                {tx}
              </text>
            </g>
          ))}
          {yTicks.map((ty) => (
            <g key={`gy-${ty}`}>
              <line
                x1={PAD_L}
                y1={sy(ty)}
                x2={W - PAD_R}
                y2={sy(ty)}
                stroke="var(--line)"
                strokeWidth={ty === 0 ? 1.3 : 0.7}
              />
              <text
                x={PAD_L - 8}
                y={sy(ty) + 3}
                textAnchor="end"
                className="fill-muted font-mono text-[10px]"
              >
                {ty}
              </text>
            </g>
          ))}
        </g>

        <g clipPath="url(#g5-jensen-clip)">
          {/* Shaded Epigraph epi(f) */}
          <path
            d={epigraphPath}
            fill={preset.isConvex ? "var(--accent)" : "var(--amber)"}
            fillOpacity={0.09}
          />
          <text
            x={PAD_L + 12}
            y={PAD_T + 18}
            className="fill-muted font-mono text-[10.5px]"
          >
            epi(f) = &#123;(u, t) : t ≥ f(u)&#125;
          </text>

          {/* First-order tangent line */}
          {tangentVisible && (
            <g className="fade-in">
              <line
                x1={sx(domMin)}
                y1={sy(tanLeftY)}
                x2={sx(domMax)}
                y2={sy(tanRightY)}
                stroke={PURPLE}
                strokeWidth={1.8}
                strokeDasharray="6 4"
              />
              <line
                x1={sx(yClamped)}
                y1={sy(firstOrder.tangentY)}
                x2={sx(yClamped)}
                y2={sy(firstOrder.fy)}
                stroke={firstOrder.holds ? GREEN : CORAL}
                strokeWidth={2.2}
                strokeDasharray="3 3"
              />
              <circle
                cx={sx(yClamped)}
                cy={sy(firstOrder.tangentY)}
                r={4.2}
                fill={PURPLE}
                stroke="var(--surface)"
                strokeWidth={1.5}
              />
            </g>
          )}

          {/* Function curve f(u) */}
          <path
            d={curvePath}
            fill="none"
            stroke="var(--ink)"
            strokeWidth={hiCurve ? 3.4 : 2.3}
            strokeLinecap="round"
          />

          {/* Vertical projection dashed guide at x_theta */}
          <line
            x1={sx(jensen.xTheta)}
            y1={sy(yMin)}
            x2={sx(jensen.xTheta)}
            y2={Math.min(sy(jensen.chordValue), sy(jensen.fxTheta))}
            stroke="var(--line)"
            strokeWidth={1.1}
            strokeDasharray="3 3"
          />

          {/* Secant chord connecting (x, f(x)) and (y, f(y)) */}
          <line
            x1={sx(xClamped)}
            y1={sy(jensen.fx)}
            x2={sx(yClamped)}
            y2={sy(jensen.fy)}
            stroke={jensen.holds ? ACCENT : CORAL}
            strokeWidth={hiChord ? 3.4 : 2.2}
          />

          {/* Vertical Jensen Gap segment between chord and f(x_theta) */}
          <line
            x1={sx(jensen.xTheta)}
            y1={sy(jensen.fxTheta)}
            x2={sx(jensen.xTheta)}
            y2={sy(jensen.chordValue)}
            stroke={gapColor}
            strokeWidth={3.4}
            strokeLinecap="round"
          />

          {/* Chord point and Curve point at x_theta */}
          <circle
            cx={sx(jensen.xTheta)}
            cy={sy(jensen.chordValue)}
            r={5}
            fill={CORAL}
            stroke="var(--surface)"
            strokeWidth={1.8}
          />
          <circle
            cx={sx(jensen.xTheta)}
            cy={sy(jensen.fxTheta)}
            r={5.5}
            fill={GREEN}
            stroke="var(--surface)"
            strokeWidth={1.8}
          />

          {/* Gap readout badge near midpoint */}
          {Math.abs(jensen.gap) > 0.03 && (
            <text
              x={sx(jensen.xTheta) + 9}
              y={(sy(jensen.chordValue) + sy(jensen.fxTheta)) / 2 + 3}
              fill={gapColor}
              className="font-mono text-[10.5px] font-semibold"
            >
              Δ={fmt(jensen.gap, 2)}
            </text>
          )}

          {/* Draggable anchor (x, f(x)) */}
          <g>
            <circle
              data-handle="x"
              cx={sx(xClamped)}
              cy={sy(jensen.fx)}
              r={7.5}
              fill={ACCENT}
              stroke="var(--surface)"
              strokeWidth={2.2}
              className="cursor-ew-resize"
            />
            <text
              x={sx(xClamped)}
              y={sy(jensen.fx) - 12}
              textAnchor="middle"
              fill={ACCENT}
              className="font-mono text-[11px] font-semibold"
            >
              x
            </text>
          </g>

          {/* Draggable anchor (y, f(y)) */}
          <g>
            <circle
              data-handle="y"
              cx={sx(yClamped)}
              cy={sy(jensen.fy)}
              r={7.5}
              fill={AMBER}
              stroke="var(--surface)"
              strokeWidth={2.2}
              className="cursor-ew-resize"
            />
            <text
              x={sx(yClamped)}
              y={sy(jensen.fy) - 12}
              textAnchor="middle"
              fill={AMBER}
              className="font-mono text-[11px] font-semibold"
            >
              y
            </text>
          </g>
        </g>
      </svg>
    </LabShell>
  );
}

/* ---------------- Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Trong phần lớn các chương trước (Hồi quy tuyến tính, Hồi quy Logistic, Softmax), ta may mắn gặp những hàm mất
        mát có hình dạng giống một <strong>chiếc bát nhẵn hướng lên trên</strong>: thả viên bi từ bất kỳ đâu theo hướng
        ngược đạo hàm, viên bi cũng lăn thẳng về đúng đáy thấp nhất toàn cục mà không bao giờ mắc kẹt ở hố phụ. Tính
        chất kỳ diệu đó mang tên <strong>tính lồi (Convexity)</strong>.
      </P>
      <P>
        Chương mở đầu Phần VII của cuốn <em>Machine Learning cơ bản</em> xây dựng nền móng hình học cho toàn bộ Lý thuyết
        Tối ưu lồi và thuật toán Support Vector Machine (SVM): khi nào một miền nghiệm là <strong>tập lồi</strong>, khi
        nào một hàm mục tiêu là <strong>hàm lồi</strong>, và ba dấu hiệu nhận biết tương đương thông qua dây cung
        Jensen, siêu phẳng tiếp tuyến bậc nhất và ma trận Hessian bậc hai.
      </P>
      <Callout title="Trực giác cốt lõi bằng một câu">
        Một tập hợp là <strong>lồi</strong> nếu đứng ở bất kỳ điểm nào trong tập, bạn đều “nhìn thấy” mọi điểm khác theo
        đường thẳng mà không bị vách ngăn che khuất; một hàm số là <strong>lồi</strong> nếu phần không gian nằm phía
        trên đồ thị của nó (<em>epigraph</em>) là một tập lồi.
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Tập lồi (Convex Set) & Tổ hợp lồi",
      tex: "\\theta_1\\mathbf{x}_1 + \\dots + \\theta_k\\mathbf{x}_k \\in \\mathcal{C},\\quad \\sum_{i=1}^k \\theta_i = 1,\\; \\theta_i \\ge 0",
      body: "Tập C là tập lồi nếu đoạn thẳng nối hai điểm bất kỳ trong C luôn nằm trọn trong C. Hình cầu, siêu phẳng, nửa không gian và đa diện (giao các nửa không gian) đều là tập lồi; hình vành khăn hay ngôi sao 5 cánh thì không.",
    },
    {
      title: "Trên đồ thị — Epigraph gắn kết Hàm & Tập",
      tex: "\\operatorname{epi}(f) = \\big\\{(\\mathbf{x}, t) \\in \\operatorname{dom}(f)\\times\\mathbb{R} : t \\ge f(\\mathbf{x})\\big\\}",
      body: "Hàm f là hàm lồi khi và chỉ khi tập các điểm nằm từ đồ thị trở lên — gọi là epigraph — là một tập lồi. Nhờ cầu nối này, mọi định lý hình học của tập lồi (như siêu phẳng phân cách) chuyển thẳng sang giải tích hàm lồi.",
    },
    {
      title: "Lồi chặt (Strict Convexity) & Nghiệm duy nhất",
      tex: "f(\\theta\\mathbf{x} + (1-\\theta)\\mathbf{y}) < \\theta f(\\mathbf{x}) + (1-\\theta)f(\\mathbf{y}),\\quad \\forall \\mathbf{x}\\ne\\mathbf{y},\\; \\theta\\in(0,1)",
      body: "Nếu dấu ≤ trong bất đẳng thức Jensen là dấu < thực sự (ví dụ x², hay MSE + điều chuẩn Ridge λ‖w‖₂²), đáy bát không có đoạn phẳng nào — nên nếu tồn tại cực tiểu toàn cục trên tập lồi thì nghiệm đó là DUY NHẤT.",
    },
    {
      title: "Các phép toán bảo toàn tính lồi",
      tex: "h(\\mathbf{x}) = \\sum_{i=1}^m w_i f_i(\\mathbf{x})\\;(w_i \\ge 0),\\quad g(\\mathbf{x}) = \\sup_{\\alpha \\in \\mathcal{A}} f_{\\alpha}(\\mathbf{x})",
      body: "Thay vì tính đạo hàm bậc hai phức tạp, ta kiểm tra tính lồi bằng quy tắc lắp ghép: tổng trọng số không âm của các hàm lồi là lồi; hợp với biến đổi affine f(Ax + b) là lồi; và GTLN từng điểm của họ vô hạn hàm lồi vẫn là hàm lồi!",
    },
  ],

  formulas: [
    {
      title: "Định nghĩa Hàm lồi & Bất đẳng thức Jensen",
      caption: "Rê chuột lên dây cung và f(x_θ) để quan sát khoảng cách thẳng đứng ngay trong Lab",
      tex: "\\tok{fxtheta}{f\\big(\\tok{xtheta}{\\tok{theta}{\\theta}\\tok{x}{\\mathbf{x}} + (1-\\tok{theta}{\\theta})\\tok{y}{\\mathbf{y}}}\\big)} \\;\\le\\; \\tok{chord}{\\tok{theta}{\\theta} f(\\tok{x}{\\mathbf{x}}) + (1-\\tok{theta}{\\theta}) f(\\tok{y}{\\mathbf{y}})}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao định nghĩa hàm lồi lại yêu cầu thêm rằng miền xác định <Tex>{"\\operatorname{dom}(f)"}</Tex> phải
              là một <strong>tập lồi</strong> trước tiên?
            </>
          ),
          answer: (
            <>
              Nếu <Tex>{"\\operatorname{dom}(f)"}</Tex> bị thủng lỗ ở giữa (không lồi), điểm trung gian{" "}
              <Tex>{"\\theta\\mathbf{x} + (1-\\theta)\\mathbf{y}"}</Tex> có thể rơi ra ngoài miền xác định khiến biểu
              thức <Tex>{"f(\\theta\\mathbf{x} + (1-\\theta)\\mathbf{y})"}</Tex> vô nghĩa! Ví dụ hàm{" "}
              <Tex>{"f(x) = 1/x^2"}</Tex> có <Tex>{"f''(x) = 6/x^4 > 0"}</Tex> tại mọi <Tex>{"x \\ne 0"}</Tex>, nhưng{" "}
              <strong>không phải hàm lồi trên <Tex>{"\\mathbb{R}\\setminus\\{0\\}"}</Tex></strong> vì đoạn nối{" "}
              <Tex>{"x=-1"}</Tex> và <Tex>{"y=1"}</Tex> đi qua điểm suy biến <Tex>{"0"}</Tex>.
            </>
          ),
        },
        {
          question: (
            <>
              Hình học của vế phải <Tex>{"\\theta f(\\mathbf{x}) + (1-\\theta)f(\\mathbf{y})"}</Tex> là gì và liên hệ thế
              nào tới xác suất thống kê?
            </>
          ),
          answer: (
            <>
              Hai điểm <Tex>{"(\\mathbf{x}, f(\\mathbf{x}))"}</Tex> và <Tex>{"(\\mathbf{y}, f(\\mathbf{y}))"}</Tex> tạo
              thành một dây cung thẳng; tại hoành độ <Tex>{"\\mathbf{x}_\\theta"}</Tex>, vế phải chính là độ cao dây
              cung nên đồ thị hàm lồi luôn võng xuống dưới dây cung. Tổng quát hóa cho biến ngẫu nhiên{" "}
              <Tex>{"X"}</Tex>, ta thu được <strong>Bất đẳng thức Jensen kỳ vọng</strong>:{" "}
              <Tex>{"f(\\mathbb{E}[X]) \\le \\mathbb{E}[f(X)]"}</Tex> — chìa khóa chứng minh độ phân kỳ KL luôn không âm{" "}
              <Tex>{"D_{\\mathrm{KL}}(P\\|Q) \\ge 0"}</Tex>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Kiểm chứng độ hụt Jensen cho hàm bình phương f(x) = x²",
          scenario: (
            <>
              Cho <Tex>{"f(x) = x^2"}</Tex>, lấy hai đầu mút <Tex>{"x = -1,\\; y = 3"}</Tex> và hệ số pha trộn{" "}
              <Tex>{"\\theta = 0.25"}</Tex>. Tính giá trị hàm tại điểm nội suy và độ cao dây cung.
            </>
          ),
          steps: [
            <>
              Điểm tổ hợp lồi: <Tex>{"x_\\theta = 0.25(-1) + 0.75(3) = -0.25 + 2.25 = 2.0"}</Tex>.
            </>,
            <>
              Tung độ trên đồ thị: <Tex>{"f(x_\\theta) = 2.0^2 = 4.0"}</Tex>.
            </>,
            <>
              Tung độ trên dây cung:{" "}
              <Tex>{"\\theta f(-1) + (1-\\theta)f(3) = 0.25(1) + 0.75(9) = 0.25 + 6.75 = 7.0"}</Tex>.
            </>,
          ],
          result: (
            <>
              Ta thấy <Tex>{"4.0 \\le 7.0"}</Tex> (độ chênh Jensen <Tex>{"\\Delta = 3.0 > 0"}</Tex>), đúng công thức
              tổng quát <Tex>{"\\Delta = \\theta(1-\\theta)(x-y)^2 = 0.25 \\cdot 0.75 \\cdot 16 = 3"}</Tex>.
            </>
          ),
        },
        {
          title: "Chứng minh phương sai Var(X) ≥ 0 chỉ bằng một dòng Jensen",
          scenario: (
            <>
              Áp dụng bất đẳng thức Jensen cho hàm lồi <Tex>{"f(u) = u^2"}</Tex> với biến ngẫu nhiên rời rạc nhận hai
              giá trị <Tex>{"x_1 = 2"}</Tex> (xác suất <Tex>{"0.4"}</Tex>) và <Tex>{"x_2 = 7"}</Tex> (xác suất{" "}
              <Tex>{"0.6"}</Tex>).
            </>
          ),
          steps: [
            <>
              Kỳ vọng: <Tex>{"\\mathbb{E}[X] = 0.4(2) + 0.6(7) = 5.0 \\implies f(\\mathbb{E}[X]) = 25"}</Tex>.
            </>,
            <>
              Trung bình bình phương:{" "}
              <Tex>{"\\mathbb{E}[X^2] = 0.4(2^2) + 0.6(7^2) = 1.6 + 29.4 = 31.0"}</Tex>.
            </>,
            <>
              Hiệu số hai vế chính là phương sai:{" "}
              <Tex>{"\\operatorname{Var}(X) = \\mathbb{E}[X^2] - (\\mathbb{E}[X])^2 = 31 - 25 = 6 \\ge 0"}</Tex>.
            </>,
          ],
          result: (
            <>
              Phương sai luôn không âm thực chất chính là khoảng hở thẳng đứng giữa dây cung và parabol{" "}
              <Tex>{"u^2"}</Tex>!
            </>
          ),
        },
      ],
    },
    {
      title: "Điều kiện khả vi Bậc nhất (Siêu phẳng Tiếp tuyến Đỡ dưới)",
      caption: "Bật công tắc 'Cận dưới tiếp tuyến bậc 1' trong Lab để thấy tiếp tuyến luôn nằm dưới đồ thị",
      tex: "\\tok{fy}{f(\\tok{y}{\\mathbf{y}})} \\;\\ge\\; \\tok{tangent}{\\tok{fx}{f(\\tok{x}{\\mathbf{x}})} + \\tok{grad}{\\nabla f(\\tok{x}{\\mathbf{x}})}^T(\\tok{y}{\\mathbf{y}} - \\tok{x}{\\mathbf{x}})}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao bất đẳng thức bậc nhất này lại chứng minh ngay lập tức rằng{" "}
              <Tex>{"\\nabla f(\\mathbf{x}^*) = \\mathbf{0}"}</Tex> là <strong>cực tiểu toàn cục</strong>?
            </>
          ),
          answer: (
            <>
              Chỉ cần thay <Tex>{"\\mathbf{x} = \\mathbf{x}^*"}</Tex> vào công thức! Nếu{" "}
              <Tex>{"\\nabla f(\\mathbf{x}^*) = \\mathbf{0}"}</Tex>, hạng tử tích vô hướng biến mất hoàn toàn, để lại{" "}
              <Tex>{"f(\\mathbf{y}) \\ge f(\\mathbf{x}^*) + 0 = f(\\mathbf{x}^*)"}</Tex> với{" "}
              <strong>mọi <Tex>{"\\mathbf{y}"}</Tex> thuộc miền xác định</strong>! Không cần xét thêm đạo hàm cấp cao:
              tiếp tuyến nằm ngang đã đỡ toàn bộ đồ thị từ bên dưới.
            </>
          ),
        },
        {
          question: (
            <>
              Với các hàm lồi không trơn như chuẩn <Tex>{"\\ell_1"}</Tex> hay Hinge Loss của SVM, không có đạo hàm tại
              điểm gấp khúc thì điều kiện này biến thành gì?
            </>
          ),
          answer: (
            <>
              Ta thay gradient duy nhất bằng một <strong>dưới vi phân (Subgradient)</strong> <Tex>{"\\mathbf{g}"}</Tex>{" "}
              — tức bất kỳ vector độ dốc nào tạo ra siêu phẳng đỡ dưới{" "}
              <Tex>{"f(\\mathbf{y}) \\ge f(\\mathbf{x}) + \\mathbf{g}^T(\\mathbf{y}-\\mathbf{x})"}</Tex> với mọi{" "}
              <Tex>{"\\mathbf{y}"}</Tex>. Ví dụ tại <Tex>{"x=0"}</Tex> của <Tex>{"|x|"}</Tex>, mọi số{" "}
              <Tex>{"g \\in [-1, 1]"}</Tex> đều là subgradient hợp lệ!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Xây dựng cận dưới tuyến tính cho f(x) = e^{0.6x}",
          scenario: (
            <>
              Cho <Tex>{"f(x) = e^{0.6x}"}</Tex>. Viết phương trình tiếp tuyến tại <Tex>{"x = 0"}</Tex> và kiểm tra cận
              dưới tại <Tex>{"y = 2"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tính giá trị và đạo hàm tại <Tex>{"x = 0"}</Tex>: <Tex>{"f(0) = e^0 = 1"}</Tex> và{" "}
              <Tex>{"f'(0) = 0.6 e^0 = 0.6"}</Tex>.
            </>,
            <>
              Phương trình tiếp tuyến đỡ dưới: <Tex>{"L(y) = 1 + 0.6(y - 0) = 1 + 0.6y"}</Tex>.
            </>,
            <>
              Tại <Tex>{"y = 2"}</Tex>: tiếp tuyến cho <Tex>{"L(2) = 2.2"}</Tex>, trong khi giá trị thật{" "}
              <Tex>{"f(2) = e^{1.2} \\approx 3.320"}</Tex>.
            </>,
          ],
          result: (
            <>
              Bất đẳng thức nổi tiếng <Tex>{"e^u \\ge 1 + u"}</Tex> với mọi <Tex>{"u \\in \\mathbb{R}"}</Tex> chính là
              điều kiện lồi bậc nhất của hàm mũ tại gốc tọa độ!
            </>
          ),
        },
        {
          title: "Chứng minh bất đẳng thức ln(y) ≤ y − 1 cho hàm lồi −ln(y)",
          scenario: (
            <>
              Xét hàm lồi <Tex>{"f(y) = -\\ln(y)"}</Tex> trên <Tex>{"\\operatorname{dom}(f) = (0, +\\infty)"}</Tex> tại
              điểm neo <Tex>{"x = 1"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tính <Tex>{"f(1) = -\\ln(1) = 0"}</Tex> và đạo hàm <Tex>{"f'(x) = -1/x \\implies f'(1) = -1"}</Tex>.
            </>,
            <>
              Áp dụng điều kiện bậc nhất: <Tex>{"-\\ln(y) \\ge 0 + (-1)(y - 1) = 1 - y"}</Tex> với mọi{" "}
              <Tex>{"y > 0"}</Tex>.
            </>,
            <>
              Nhân hai vế với <Tex>{"-1"}</Tex> (đổi chiều bất đẳng thức): <Tex>{"\\ln(y) \\le y - 1"}</Tex>.
            </>,
          ],
          result: (
            <>
              Đẳng thức xảy ra khi và chỉ khi <Tex>{"y = 1"}</Tex> — nền tảng trực tiếp để chứng minh Cross-Entropy đạt
              cực tiểu khi phân phối dự đoán trùng phân phối thật!
            </>
          ),
        },
      ],
    },
    {
      title: "Điều kiện khả vi Bậc hai (Ma trận Hessian Nửa xác định dương)",
      caption: "Công cụ đại số tuyến tính mạnh nhất để chứng minh hàm nhiều biến trong ML là hàm lồi",
      tex: "\\tok{hess}{\\nabla^2 f(\\mathbf{x})} \\succeq 0 \\;\\Longleftrightarrow\\; \\tok{quadform}{\\tok{v}{\\mathbf{v}}^T \\tok{hess}{\\nabla^2 f(\\mathbf{x})}\\, \\tok{v}{\\mathbf{v}}} \\ge 0,\\quad \\forall \\tok{v}{\\mathbf{v}} \\in \\mathbb{R}^d",
      tokens,
      why: [
        {
          question: (
            <>
              Ký hiệu cong <Tex>{"\\nabla^2 f(\\mathbf{x}) \\succeq 0"}</Tex> khác gì với việc từng phần tử trong ma
              trận Hessian đều <Tex>{"\\ge 0"}</Tex>?
            </>
          ),
          answer: (
            <>
              Rất dễ nhầm! <Tex>{"\\mathbf{H} \\succeq 0"}</Tex> (nửa xác định dương — PSD) có nghĩa là{" "}
              <strong>mọi trị riêng của <Tex>{"\\mathbf{H}"}</Tex> đều không âm</strong> (tương đương dạng toàn phương{" "}
              <Tex>{"\\mathbf{v}^T\\mathbf{H}\\mathbf{v} \\ge 0"}</Tex>), <em>không phải</em> từng ô{" "}
              <Tex>{"H_{ij} \\ge 0"}</Tex>! Chẳng hạn ma trận <Tex>{"\\begin{bmatrix}1 & 2\\\\ 2 & 1\\end{bmatrix}"}</Tex>{" "}
              có toàn số dương nhưng định thức bằng <Tex>{"1 - 4 = -3 < 0"}</Tex> nên có trị riêng âm (điểm yên ngựa,
              không lồi); ngược lại <Tex>{"\\begin{bmatrix}2 & -1\\\\ -1 & 2\\end{bmatrix}"}</Tex> có phần tử âm nhưng
              trị riêng là <Tex>{"1, 3 > 0"}</Tex> nên xác định dương chặt!
            </>
          ),
        },
        {
          question: (
            <>
              Nếu <Tex>{"\\nabla^2 f(\\mathbf{x}) \\succ 0"}</Tex> (xác định dương chặt tại mọi nơi) thì có suy ra hàm
              lồi chặt không, và chiều ngược lại có đúng không?
            </>
          ),
          answer: (
            <>
              Chiều thuận <strong>đúng</strong>: <Tex>{"\\nabla^2 f(\\mathbf{x}) \\succ 0"}</Tex> suy ra{" "}
              <Tex>{"f"}</Tex> lồi chặt. Nhưng chiều ngược lại <strong>không bắt buộc</strong>: ví dụ hàm{" "}
              <Tex>{"f(x) = x^4"}</Tex> lồi chặt trên toàn <Tex>{"\\mathbb{R}"}</Tex> dù tại riêng một điểm{" "}
              <Tex>{"x = 0"}</Tex> đạo hàm cấp hai <Tex>{"f''(0) = 12x^2|_{x=0} = 0"}</Tex>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Kiểm tra tính lồi của dạng toàn phương 2 biến bằng Hessian",
          scenario: (
            <>
              Xét hàm hai biến <Tex>{"f(x_1, x_2) = x_1^2 - 2x_1 x_2 + 3x_2^2 + 4x_1 - 5"}</Tex>. Hàm này có lồi không?
            </>
          ),
          steps: [
            <>
              Tính đạo hàm riêng cấp một: <Tex>{"\\nabla f = [2x_1 - 2x_2 + 4,\\; -2x_1 + 6x_2]^T"}</Tex>.
            </>,
            <>
              Lập ma trận Hessian:{" "}
              <Tex>{"\\nabla^2 f = \\begin{bmatrix} 2 & -2 \\\\ -2 & 6 \\end{bmatrix}"}</Tex>.
            </>,
            <>
              Kiểm tra tiêu chuẩn Sylvester: định thức con cấp 1 là <Tex>{"2 > 0"}</Tex>; định thức cấp 2 là{" "}
              <Tex>{"2\\cdot 6 - (-2)^2 = 8 > 0"}</Tex> (hoặc{" "}
              <Tex>{"\\mathbf{v}^T\\nabla^2 f\\,\\mathbf{v} = 2(v_1 - v_2)^2 + 4v_2^2 \\ge 0"}</Tex>).
            </>,
          ],
          result: (
            <>
              Vì <Tex>{"\\nabla^2 f \\succ 0"}</Tex> mọi nơi trên <Tex>{"\\mathbb{R}^2"}</Tex>, hàm số{" "}
              <strong>lồi chặt</strong> và có cực tiểu toàn cục duy nhất.
            </>
          ),
        },
        {
          title: "Chứng minh hàm mất mát Logistic Regression là hàm lồi",
          scenario: (
            <>
              Kiểm tra đạo hàm cấp hai của hàm Softplus <Tex>{"\\ell(z) = \\ln(1 + e^{-z})"}</Tex> trên{" "}
              <Tex>{"\\mathbb{R}"}</Tex>.
            </>
          ),
          steps: [
            <>
              Đạo hàm cấp một: <Tex>{"\\ell'(z) = \\frac{-e^{-z}}{1 + e^{-z}} = \\sigma(z) - 1"}</Tex> với{" "}
              <Tex>{"\\sigma(z) = \\frac{1}{1+e^{-z}} \\in (0, 1)"}</Tex>.
            </>,
            <>
              Đạo hàm cấp hai: <Tex>{"\\ell''(z) = \\sigma'(z) = \\sigma(z)\\big(1 - \\sigma(z)\\big) > 0"}</Tex> với
              mọi <Tex>{"z \\in \\mathbb{R}"}</Tex>.
            </>,
            <>
              Khi đặt <Tex>{"z = y_n \\mathbf{w}^T\\mathbf{x}_n"}</Tex> (biến đổi tuyến tính theo{" "}
              <Tex>{"\\mathbf{w}"}</Tex>), tổng các hàm lồi <Tex>{"\\sum_n \\ln(1 + e^{-y_n\\mathbf{w}^T\\mathbf{x}_n})"}</Tex>{" "}
              bảo toàn tính lồi!
            </>,
          ],
          result: (
            <>
              Hàm mất mát Hồi quy Logistic là <strong>hàm lồi trên toàn <Tex>{"\\mathbb{R}^d"}</Tex></strong>, bảo đảm
              Gradient Descent luôn hội tụ về cực tiểu toàn cục.
            </>
          ),
        },
      ],
    },
  ],

  lab: <JensenEpigraphLab />,

  experiments: [
    <>
      Chọn hàm <Tex>{"x^2"}</Tex> hoặc <Tex>{"e^{0.6x}"}</Tex>, kéo thanh <Tex>{"\\theta"}</Tex> quét hết từ{" "}
      <Tex>{"0"}</Tex> tới <Tex>{"1"}</Tex>: điểm đỏ trên dây cung luôn cao hơn điểm xanh trên đồ thị (
      <Tex>{"\\Delta \\ge 0"}</Tex>).
    </>,
    <>
      Chuyển sang hàm <strong>không lồi</strong> <Tex>{"\\sin(1.8x) + 0.15x^2"}</Tex>: ngay lập tức đoạn thẳng nối{" "}
      <Tex>{"x"}</Tex> và <Tex>{"y"}</Tex> cắt xuyên ra ngoài vùng tô màu epigraph và thanh <Tex>{"\\Delta"}</Tex> hóa đỏ
      (<Tex>{"\\Delta < 0"}</Tex>).
    </>,
    <>
      Bật <strong>Cận dưới tiếp tuyến bậc 1 tại x</strong>: kéo <Tex>{"x"}</Tex> đi khắp đường cong lồi — đường nét đứt
      tím đóng vai trò như tấm ván cứng đỡ toàn bộ đồ thị phía trên nó; chuyển sang hàm không lồi thì tấm ván lập tức đâm
      xuyên qua đồ thị!
    </>,
    <>
      Trên hàm không lồi, thử kéo hai mút <Tex>{"x, y"}</Tex> lại thật gần nhau quanh vùng đáy lồi (<Tex>{"x \\approx -1"}</Tex>{" "}
      nơi <Tex>{"f'' > 0"}</Tex>): Jensen lại tạm đúng cục bộ! Điều này nhắc ta rằng hàm lồi đòi hỏi bất đẳng thức phải
      đúng với <strong>MỌI cặp <Tex>{"(x, y)"}</Tex></strong> trên toàn miền.
    </>,
  ],

  applications: [
    {
      field: "Phân loại & Xác suất",
      title: "Cross-Entropy & Hàm Log-Sum-Exp trong Softmax",
      formulaLink: "\\operatorname{LSE}(\\mathbf{z}) = \\ln\\!\\left(\\sum_{c=1}^C e^{z_c}\\right)",
      description:
        "Hàm Log-Sum-Exp trong tầng Softmax là hàm lồi trơn xấp xỉ hàm max(z₁,…,z_C). Nhờ đó bài toán Softmax Regression có bề mặt mất mát lồi toàn cục không có điểm bẫy cực tiểu giả.",
    },
    {
      field: "Chọn lọc đặc trưng (Sparsity)",
      title: "Thư giãn lồi từ chuẩn ℓ₀ sang chuẩn ℓ₁ (Lasso)",
      formulaLink: "\\|\\mathbf{w}\\|_0 \\;\\xrightarrow{\\text{convex envelope}}\\; \\|\\mathbf{w}\\|_1 = \\sum_{j=1}^d |w_j|",
      description:
        "Đếm số trọng số khác không ‖w‖₀ là bài toán tổ hợp NP-hard không lồi. Chuẩn ℓ₁ là bao lồi chặt nhất (convex envelope) của ‖w‖₀ trên hình cầu đơn vị, vừa giữ tính thưa ở góc nhọn vừa giải được trong thời gian đa thức.",
    },
    {
      field: "Mô hình sinh & Suy luận biến phân",
      title: "Bất đẳng thức Jensen trong EM & VAE (ELBO)",
      formulaLink: "\\ln p(\\mathbf{x}) = \\ln \\mathbb{E}_{q}\\!\\left[\\frac{p(\\mathbf{x},\\mathbf{z})}{q(\\mathbf{z})}\\right] \\ge \\mathbb{E}_{q}\\!\\left[\\ln\\frac{p(\\mathbf{x},\\mathbf{z})}{q(\\mathbf{z})}\\right]",
      description:
        "Vì hàm ln(·) là hàm lõm (−ln là hàm lồi), áp dụng trực tiếp bất đẳng thức Jensen rút ra cận dưới bằng chứng ELBO — công thức nền tảng huấn luyện Gaussian Mixture Models (EM) và Variational Autoencoders.",
    },
  ],

  exercises: [
    {
      title: "Chứng minh hàm Log-Sum-Exp hai biến là hàm lồi bằng Hessian",
      kind: "Bản chất & Chứng minh",
      formulaTex: "f(x_1, x_2) = \\ln(e^{x_1} + e^{x_2})",
      sourceNote: "Bài tập kinh điển sách MLCB Chương 16",
      problem: (
        <>
          Chứng minh hàm <Tex>{"f(x_1, x_2) = \\ln(e^{x_1} + e^{x_2})"}</Tex> là hàm lồi trên{" "}
          <Tex>{"\\mathbb{R}^2"}</Tex> bằng cách tính ma trận đạo hàm bậc hai <Tex>{"\\nabla^2 f"}</Tex> và kiểm tra
          dạng toàn phương <Tex>{"\\mathbf{v}^T\\nabla^2 f\\,\\mathbf{v}"}</Tex>.
        </>
      ),
      hint: (
        <>
          Đặt <Tex>{"p_1 = \\frac{e^{x_1}}{e^{x_1}+e^{x_2}}"}</Tex> và{" "}
          <Tex>{"p_2 = \\frac{e^{x_2}}{e^{x_1}+e^{x_2}} = 1 - p_1"}</Tex> để rút gọn đạo hàm cực gọn!
        </>
      ),
      solutionSteps: [
        <>
          Miền xác định <Tex>{"\\operatorname{dom}(f) = \\mathbb{R}^2"}</Tex> là tập lồi. Tính gradient:{" "}
          <Tex>{"\\nabla f = \\frac{1}{e^{x_1}+e^{x_2}}[e^{x_1},\\, e^{x_2}]^T = [p_1,\\, p_2]^T"}</Tex> với{" "}
          <Tex>{"p_1, p_2 > 0,\\; p_1 + p_2 = 1"}</Tex>.
        </>,
        <>
          Lấy đạo hàm lần nữa: <Tex>{"\\frac{\\partial p_1}{\\partial x_1} = p_1(1 - p_1) = p_1 p_2"}</Tex> và{" "}
          <Tex>{"\\frac{\\partial p_1}{\\partial x_2} = -p_1 p_2"}</Tex>. Vậy{" "}
          <Tex>{"\\nabla^2 f = p_1 p_2 \\begin{bmatrix} 1 & -1 \\\\ -1 & 1 \\end{bmatrix}"}</Tex>.
        </>,
        <>
          Với mọi <Tex>{"\\mathbf{v} = [v_1, v_2]^T \\in \\mathbb{R}^2"}</Tex>:{" "}
          <Tex>{"\\mathbf{v}^T \\nabla^2 f\\,\\mathbf{v} = p_1 p_2 (v_1^2 - 2v_1 v_2 + v_2^2) = p_1 p_2 (v_1 - v_2)^2 \\ge 0"}</Tex>{" "}
          vì <Tex>{"p_1, p_2 > 0"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          Vì <Tex>{"\\nabla^2 f(\\mathbf{x}) \\succeq 0"}</Tex> với mọi <Tex>{"\\mathbf{x} \\in \\mathbb{R}^2"}</Tex>,
          hàm Log-Sum-Exp là <strong>hàm lồi</strong> (nhưng <em>không lồi chặt</em> dọc theo hướng{" "}
          <Tex>{"v_1 = v_2"}</Tex>).
        </>
      ),
    },
    {
      title: "Tính tay độ hụt Jensen & Cận dưới tiếp tuyến cho hàm Entropy âm",
      kind: "Tính toán",
      formulaTex: "f(x) = x\\ln x,\\quad x > 0",
      sourceNote: "Ứng dụng hàm thông tin Shannon",
      problem: (
        <>
          Xét hàm <Tex>{"f(x) = x\\ln x"}</Tex> trên <Tex>{"(0, +\\infty)"}</Tex>. (a) Chứng minh <Tex>{"f"}</Tex> lồi
          chặt. (b) Tính độ chênh Jensen tại <Tex>{"x = 1,\\; y = e^2,\\; \\theta = 0.5"}</Tex> (lấy{" "}
          <Tex>{"e^2 \\approx 7.389"}</Tex>).
        </>
      ),
      hint: (
        <>
          Tính <Tex>{"f'(x) = \\ln x + 1"}</Tex> và <Tex>{"f''(x) = 1/x"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Trên miền lồi <Tex>{"(0, +\\infty)"}</Tex>, ta có <Tex>{"f'(x) = \\ln x + 1"}</Tex> và{" "}
          <Tex>{"f''(x) = \\frac{1}{x} > 0"}</Tex> với mọi <Tex>{"x > 0"}</Tex>, suy ra <Tex>{"f"}</Tex> lồi chặt.
        </>,
        <>
          Tại <Tex>{"x = 1"}</Tex>: <Tex>{"f(1) = 1\\ln 1 = 0"}</Tex>. Tại <Tex>{"y = e^2"}</Tex>:{" "}
          <Tex>{"f(e^2) = e^2 \\cdot 2 = 2e^2 \\approx 14.778"}</Tex>. Trung điểm dây cung có độ cao{" "}
          <Tex>{"0.5(0) + 0.5(2e^2) = e^2 \\approx 7.389"}</Tex>.
        </>,
        <>
          Hoành độ trung điểm <Tex>{"x_{0.5} = \\frac{1 + e^2}{2} \\approx 4.1945"}</Tex>, cho giá trị hàm{" "}
          <Tex>{"f(4.1945) = 4.1945 \\ln(4.1945) \\approx 4.1945 \\times 1.4338 \\approx 6.014"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"f(x_{0.5}) \\approx 6.014 < 7.389"}</Tex>, tức độ chênh Jensen{" "}
          <Tex>{"\\Delta \\approx 1.375 > 0"}</Tex>.
        </>
      ),
    },
    {
      title: "Chứng minh: Cực tiểu cục bộ của hàm lồi bắt buộc là Cực tiểu toàn cục",
      kind: "Bản chất & Chứng minh",
      formulaTex: "f(\\mathbf{x}^*) \\le f(\\mathbf{y}),\\; \\forall \\mathbf{y}\\in\\mathcal{C}",
      sourceNote: "Định lý nền tảng Tối ưu lồi — MLCB Chương 16",
      problem: (
        <>
          Giả sử <Tex>{"\\mathbf{x}^*"}</Tex> là một cực tiểu cục bộ của hàm lồi <Tex>{"f"}</Tex> trên tập lồi{" "}
          <Tex>{"\\mathcal{C}"}</Tex> (nghĩa là tồn tại bán kính <Tex>{"R > 0"}</Tex> sao cho{" "}
          <Tex>{"f(\\mathbf{x}^*) \\le f(\\mathbf{z})"}</Tex> với mọi{" "}
          <Tex>{"\\mathbf{z} \\in \\mathcal{C},\\; \\|\\mathbf{z} - \\mathbf{x}^*\\|_2 \\le R"}</Tex>). Dùng phản chứng
          và bất đẳng thức Jensen để chứng minh <Tex>{"\\mathbf{x}^*"}</Tex> cũng là cực tiểu toàn cục trên toàn{" "}
          <Tex>{"\\mathcal{C}"}</Tex>.
        </>
      ),
      hint: (
        <>
          Giả sử có <Tex>{"\\mathbf{y} \\in \\mathcal{C}"}</Tex> ở xa mà <Tex>{"f(\\mathbf{y}) < f(\\mathbf{x}^*)"}</Tex>,
          hãy kéo một điểm <Tex>{"\\mathbf{z}"}</Tex> trên đoạn thẳng nối <Tex>{"\\mathbf{x}^*, \\mathbf{y}"}</Tex> vào
          bên trong hình cầu bán kính <Tex>{"R"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Giả sử phản chứng tồn tại <Tex>{"\\mathbf{y} \\in \\mathcal{C}"}</Tex> sao cho{" "}
          <Tex>{"f(\\mathbf{y}) < f(\\mathbf{x}^*)"}</Tex>.
        </>,
        <>
          Chọn <Tex>{"\\lambda \\in (0, 1)"}</Tex> đủ nhỏ sao cho{" "}
          <Tex>{"\\lambda \\|\\mathbf{y} - \\mathbf{x}^*\\|_2 \\le R"}</Tex>, rồi đặt{" "}
          <Tex>{"\\mathbf{z} = (1-\\lambda)\\mathbf{x}^* + \\lambda\\mathbf{y}"}</Tex>. Vì <Tex>{"\\mathcal{C}"}</Tex>{" "}
          là tập lồi nên <Tex>{"\\mathbf{z} \\in \\mathcal{C}"}</Tex> và{" "}
          <Tex>{"\\|\\mathbf{z} - \\mathbf{x}^*\\|_2 = \\lambda\\|\\mathbf{y}-\\mathbf{x}^*\\|_2 \\le R"}</Tex>.
        </>,
        <>
          Áp dụng bất đẳng thức Jensen cho hàm lồi <Tex>{"f"}</Tex>:{" "}
          <Tex>{"f(\\mathbf{z}) \\le (1-\\lambda)f(\\mathbf{x}^*) + \\lambda f(\\mathbf{y}) < (1-\\lambda)f(\\mathbf{x}^*) + \\lambda f(\\mathbf{x}^*) = f(\\mathbf{x}^*)"}</Tex>.
        </>,
        <>
          Điều này mâu thuẫn trực tiếp với giả thiết <Tex>{"\\mathbf{x}^*"}</Tex> là cực tiểu cục bộ trong hình cầu bán
          kính <Tex>{"R"}</Tex>!
        </>,
      ],
      finalAnswer: (
        <>
          Không thể tồn tại điểm <Tex>{"\\mathbf{y} \\in \\mathcal{C}"}</Tex> nào có giá trị nhỏ hơn{" "}
          <Tex>{"f(\\mathbf{x}^*)"}</Tex>; mọi cực tiểu cục bộ của bài toán lồi đều là cực tiểu toàn cục.
        </>
      ),
    },
    {
      title: "Bẫy nhận diện: “Hàm chỉ có đúng 1 cực tiểu duy nhất thì chắc chắn là hàm lồi?”",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "f(x) = 1 - e^{-x^2}\\quad \\text{hoặc}\\quad \\ell_{\\sigma}(z) = \\big(\\sigma(z) - 1\\big)^2",
      sourceNote: "Sai lầm kinh điển khi chọn hàm mất mát cho phân loại",
      problem: (
        <>
          Xét hàm <Tex>{"f(x) = 1 - e^{-x^2}"}</Tex> (hoặc dùng MSE kết hợp hàm Sigmoid{" "}
          <Tex>{"(\\sigma(w x) - y)^2"}</Tex> thay vì Cross-Entropy). Đồ thị <Tex>{"f(x)"}</Tex> chỉ có duy nhất một đáy
          toàn cục tại <Tex>{"x = 0"}</Tex> và không có đáy phụ nào khác. Hỏi <Tex>{"f(x)"}</Tex> có phải hàm lồi không,
          và chuyện gì xảy ra khi chạy Gradient Descent từ <Tex>{"x_0 = 4"}</Tex>?
        </>
      ),
      hint: (
        <>
          Tính đạo hàm cấp hai <Tex>{"f''(x)"}</Tex> khi <Tex>{"|x| > 1/\\sqrt{2}"}</Tex> và độ lớn gradient ở{" "}
          <Tex>{"x = 4"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Ta tính <Tex>{"f'(x) = 2x e^{-x^2}"}</Tex> và <Tex>{"f''(x) = (2 - 4x^2)e^{-x^2}"}</Tex>.
        </>,
        <>
          Khi <Tex>{"|x| > \\frac{1}{\\sqrt{2}} \\approx 0.707"}</Tex>, đạo hàm cấp hai{" "}
          <Tex>{"f''(x) < 0"}</Tex> — đồ thị uốn cong lồi lên trên (lõm) tạo thành hai “bờ phẳng” ở hai bên! Do đó{" "}
          <Tex>{"f(x)"}</Tex> chỉ là hàm <strong>tựa lồi (quasiconvex / unimodal)</strong> chứ{" "}
          <strong>KHÔNG phải hàm lồi</strong>!
        </>,
        <>
          Tại <Tex>{"x_0 = 4"}</Tex>, gradient bằng{" "}
          <Tex>{"f'(4) = 8 e^{-16} \\approx 9 \\times 10^{-7} \\approx 0"}</Tex> (hiện tượng bão hòa đạo hàm — vanishing
          gradient), khiến Gradient Descent gần như đứng im dù còn cách rất xa nghiệm <Tex>{"x^* = 0"}</Tex>!
        </>,
      ],
      finalAnswer: (
        <>
          Chỉ có một đáy duy nhất (unimodal/quasiconvex) <strong>không đủ</strong> để là hàm lồi! Đây chính là lý do
          Logistic Regression phải dùng hàm lồi Cross-Entropy <Tex>{"-\\ln\\sigma(z)"}</Tex> thay vì bình phương sai số{" "}
          <Tex>{"(\\sigma(z)-1)^2"}</Tex>.
        </>
      ),
    },
  ],

  takeaways: [
    <>
      Tập <Tex>{"\\mathcal{C}"}</Tex> là <strong>tập lồi</strong> nếu đoạn thẳng nối hai điểm bất kỳ luôn nằm trọn trong{" "}
      <Tex>{"\\mathcal{C}"}</Tex>; hàm <Tex>{"f"}</Tex> là <strong>hàm lồi</strong> khi{" "}
      <Tex>{"\\operatorname{dom}(f)"}</Tex> lồi và thỏa bất đẳng thức Jensen{" "}
      <Tex>{"f(\\theta\\mathbf{x}+(1-\\theta)\\mathbf{y}) \\le \\theta f(\\mathbf{x})+(1-\\theta)f(\\mathbf{y})"}</Tex>.
    </>,
    <>
      Về hình học, <Tex>{"f"}</Tex> lồi khi và chỉ khi <strong>miền trên đồ thị (epigraph)</strong> của nó là tập lồi;
      khi khả vi bậc nhất, mọi siêu phẳng tiếp tuyến đều nằm từ đồ thị trở xuống.
    </>,
    <>
      Khi khả vi bậc hai trên miền mở lồi, <Tex>{"f"}</Tex> lồi <Tex>{"\\iff \\nabla^2 f(\\mathbf{x}) \\succeq 0"}</Tex>{" "}
      (mọi trị riêng không âm).
    </>,
    <>
      Đặc quyền lớn nhất của hàm lồi: <strong>mọi cực tiểu cục bộ đều là cực tiểu toàn cục</strong>, và nếu hàm lồi chặt
      thì nghiệm tối ưu (nếu có) là <strong>duy nhất</strong>.
    </>,
  ],
};

export default function ConvexSetsFunctionsLesson() {
  return <CompleteLesson data={data} />;
}
