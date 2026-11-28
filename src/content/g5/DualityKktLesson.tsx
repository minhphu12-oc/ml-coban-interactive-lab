"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Slider } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  analyze1DLagrangian,
  evalDual1D,
  evalLagrangian1D,
  evalPrimal1D,
} from "@/lib/ml/g5";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const X0 = 2.2;

const tokens: Record<string, TokenInfo> = {
  glam: {
    label: "Hàm đối ngẫu Lagrange g(λ)",
    desc: "Cực tiểu không ràng buộc theo x của hàm Lagrange L(x, λ) — luôn là hàm lõm và cho cận dưới của p*.",
    live: "glam",
    color: PURPLE,
  },
  lagr: {
    label: "Hàm Lagrange L(x, λ, ν)",
    desc: "Cộng hàm mục tiêu gốc với tổng có trọng số của các hàm ràng buộc.",
    color: ACCENT,
  },
  f0: {
    label: "Hàm mục tiêu gốc f₀(x)",
    desc: "Trong Lab: parabol lồi (x − 2.2)².",
    live: "pstar",
    color: INK,
  },
  lam: {
    label: "Nhân tử Lagrange λ ≥ 0",
    desc: "Đơn giá phạt khi vi phạm bất đẳng thức fᵢ(x) ≤ 0; điều chỉnh trực tiếp bằng thanh trượt.",
    live: "lam",
    color: PURPLE,
  },
  fi: {
    label: "Độ lệch ràng buộc f₁(x*) = x* − b",
    desc: "Âm khi nghiệm nằm sâu trong miền, bằng 0 khi nghiệm chạm sát tường chắn x = b.",
    live: "f1opt",
    color: CORAL,
  },
  nu: {
    label: "Nhân tử đẳng thức ν ∈ ℝ",
    desc: "Nhân tử gắn với ràng buộc đẳng thức h_j(x) = 0 — không bị ràng buộc dấu!",
    color: AMBER,
  },
  dstar: {
    label: "Giá trị tối ưu đối ngẫu d*",
    desc: "Đỉnh cao nhất của đường cong lõm g(λ) trên miền λ ≥ 0.",
    live: "dstar",
    color: GREEN,
  },
  pstar: {
    label: "Giá trị tối ưu bài toán gốc p*",
    desc: "Giá trị nhỏ nhất của f₀(x) trong miền chấp nhận được x ≤ b.",
    live: "pstar",
    color: ACCENT,
  },
  lamstar: {
    label: "Nhân tử tối ưu λ*",
    desc: "Giá trị λ làm g(λ) đạt đỉnh d* = p*; bằng max(0, 2(2.2 − b)).",
    live: "lamstar",
    color: GREEN,
  },
  xstar: {
    label: "Nghiệm tối ưu gốc x*",
    desc: "Trong Lab: x* = min(2.2, b).",
    live: "xstar",
    color: GREEN,
  },
  stat: {
    label: "Điều kiện dừng ∇ₓL(x*, λ*) = 0",
    desc: "Đạo hàm của hàm Lagrange tại nghiệm tối ưu bằng 0.",
    live: "stat",
    color: ACCENT,
  },
  slack: {
    label: "Độ bù trừ KKT λ*(x* − b) = 0",
    desc: "Hoặc λ* = 0 (tường không chạm), hoặc x* − b = 0 (tường chạm chặt) — tích của chúng luôn bằng 0!",
    live: "slack",
    color: AMBER,
  },
};

/* ---------------- Interactive Primal-Dual & KKT Lab ---------------- */

const W = 500;
const H = 450;
const PAD_L = 44;
const PAD_R = 22;

// Top plot: Primal & Lagrangian over x in [-2.0, 4.0], y in [-4.5, 11.5]
const TOP_T = 20;
const TOP_B = 212;
const X_MIN = -2.0;
const X_MAX = 4.0;
const Y1_MIN = -4.5;
const Y1_MAX = 11.5;

// Bottom plot: Dual g(lambda) over lambda in [0, 6.5], y in [-5.5, 11.5]
const BOT_T = 252;
const BOT_B = 422;
const LAM_MIN = 0;
const LAM_MAX = 6.5;
const Y2_MIN = -5.5;
const Y2_MAX = 11.5;

const sxTop = (x: number) => PAD_L + ((x - X_MIN) / (X_MAX - X_MIN)) * (W - PAD_L - PAD_R);
const syTop = (y: number) => TOP_B - ((y - Y1_MIN) / (Y1_MAX - Y1_MIN)) * (TOP_B - TOP_T);

const sxBot = (lam: number) => PAD_L + ((lam - LAM_MIN) / (LAM_MAX - LAM_MIN)) * (W - PAD_L - PAD_R);
const syBot = (y: number) => BOT_B - ((y - Y2_MIN) / (Y2_MAX - Y2_MIN)) * (BOT_B - BOT_T);

function DualityKktLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [lambda, setLambda] = useState<number>(1.2);
  const [bBound, setBBound] = useState<number>(0.8);

  const svgRef = useRef<SVGSVGElement>(null);
  const draggingDual = useRef<boolean>(false);

  const kkt = useMemo(() => analyze1DLagrangian(X0, bBound, lambda), [bBound, lambda]);

  useEffect(() => {
    store.setValues({
      lam: fmt(kkt.lambda, 2),
      lamstar: fmt(kkt.lambdaStar, 2),
      xstar: fmt(kkt.xStar, 2),
      pstar: fmt(kkt.pStar, 3),
      dstar: fmt(kkt.dStar, 3),
      glam: fmt(kkt.gLambda, 3),
      f1opt: fmt(kkt.primalConstraintAtOpt, 2),
      slack: fmt(Math.abs(kkt.complementarySlackness) < 1e-9 ? 0 : kkt.complementarySlackness, 3),
      stat: fmt(kkt.stationarityResidual, 2),
    });
  }, [store, kkt]);

  const primalCurve = useMemo(() => {
    const pts: string[] = [];
    const steps = 120;
    for (let i = 0; i <= steps; i++) {
      const x = X_MIN + (i / steps) * (X_MAX - X_MIN);
      const y = evalPrimal1D(x, X0);
      pts.push(`${i === 0 ? "M" : "L"}${sxTop(x).toFixed(2)},${syTop(y).toFixed(2)}`);
    }
    return pts.join(" ");
  }, []);

  const lagrangianCurve = useMemo(() => {
    const pts: string[] = [];
    const steps = 120;
    for (let i = 0; i <= steps; i++) {
      const x = X_MIN + (i / steps) * (X_MAX - X_MIN);
      const y = evalLagrangian1D(x, kkt.lambda, X0, bBound);
      pts.push(`${i === 0 ? "M" : "L"}${sxTop(x).toFixed(2)},${syTop(y).toFixed(2)}`);
    }
    return pts.join(" ");
  }, [kkt.lambda, bBound]);

  const dualCurve = useMemo(() => {
    const pts: string[] = [];
    const steps = 120;
    for (let i = 0; i <= steps; i++) {
      const l = LAM_MIN + (i / steps) * (LAM_MAX - LAM_MIN);
      const y = evalDual1D(l, X0, bBound);
      pts.push(`${i === 0 ? "M" : "L"}${sxBot(l).toFixed(2)},${syBot(y).toFixed(2)}`);
    }
    return pts.join(" ");
  }, [bBound]);

  const updateLamFromPointer = (e: React.PointerEvent) => {
    const rect = svgRef.current!.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    const raw = LAM_MIN + ((px - PAD_L) / (W - PAD_L - PAD_R)) * (LAM_MAX - LAM_MIN);
    setLambda(clamp(raw, 0, 6.5));
  };

  const onDown = (e: React.PointerEvent<SVGSVGElement>) => {
    const rect = svgRef.current!.getBoundingClientRect();
    const py = ((e.clientY - rect.top) / rect.height) * H;
    if (py >= BOT_T - 12 && py <= BOT_B + 16) {
      draggingDual.current = true;
      svgRef.current!.setPointerCapture(e.pointerId);
      updateLamFromPointer(e);
    }
  };

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingDual.current) return;
    updateLamFromPointer(e);
  };

  const onUp = () => {
    draggingDual.current = false;
  };

  const atOptLambda = Math.abs(kkt.lambda - kkt.lambdaStar) < 0.04;
  const hiDual = active === "glam" || active === "dstar" || active === "lam";
  const hiLagr = active === "lagr" || active === "stat";

  return (
    <LabShell
      title="Đối ngẫu Lagrange & Điều kiện KKT trên min (x − 2.2)² s.t. x ≤ b"
      hint="Trên: Hàm gốc f₀(x) & Parabola Lagrange L(x, λ) · Dưới: Kéo chuột dọc đồ thị lõm g(λ) để đổi λ"
      badge={
        <span
          className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
            kkt.constraintActive ? "bg-coral-soft text-coral" : "bg-green/15 text-green"
          }`}
        >
          {kkt.constraintActive
            ? `Ràng buộc chặt (b < 2.2 ⇒ λ* = ${fmt(kkt.lambdaStar, 2)} > 0)`
            : "Ràng buộc dư (b ≥ 2.2 ⇒ λ* = 0)"}
        </span>
      }
      toolbar={
        <>
          <LabButton
            variant={atOptLambda ? "primary" : "ghost"}
            onClick={() => setLambda(kkt.lambdaStar)}
          >
            ✦ Nhảy tới λ* tối ưu
          </LabButton>
          <LabButton
            onClick={() => {
              setBBound(0.8);
              setLambda(1.2);
            }}
          >
            Chặt (b = 0.8)
          </LabButton>
          <LabButton
            onClick={() => {
              setBBound(3.0);
              setLambda(1.5);
            }}
          >
            Lỏng (b = 3.0)
          </LabButton>
        </>
      }
      controls={
        <>
          <Slider
            label="Nhân tử Lagrange"
            tex="\lambda"
            tok="lam"
            value={lambda}
            min={0}
            max={6.5}
            step={0.02}
            onChange={setLambda}
          />
          <Slider
            label="Ngưỡng ràng buộc"
            tex="b"
            tok="fi"
            value={bBound}
            min={-1.0}
            max={3.5}
            step={0.05}
            onChange={setBBound}
          />
          <LabButton variant="primary" onClick={() => setLambda(kkt.lambdaStar)}>
            ✦ Nhảy tới λ* = {fmt(kkt.lambdaStar, 2)} (Gap = 0)
          </LabButton>
          <div className="rounded-xl border border-line bg-paper/70 px-3 py-2.5 text-[12px] leading-relaxed text-ink-2">
            <div className="font-mono text-[10.5px] uppercase tracking-wider text-muted">
              Kiểm chứng Bù trừ KKT tại (x*, λ*)
            </div>
            <div className="mt-1 font-mono text-[12px] text-ink">
              λ*·(x* − b) = {fmt(kkt.lambdaStar, 2)} × ({fmt(kkt.primalConstraintAtOpt, 2)}) ={" "}
              <span className="font-semibold text-green">0.000</span>
            </div>
          </div>
        </>
      }
      stats={[
        { label: "Nghiệm gốc x* & p*", value: `x*=${fmt(kkt.xStar, 2)}, p*=${fmt(kkt.pStar, 2)}`, tok: "pstar", color: ACCENT },
        { label: "Đáy L(x,λ): x_λ & g(λ)", value: `x_λ=${fmt(kkt.xLambda, 2)}, g=${fmt(kkt.gLambda, 2)}`, tok: "glam", color: PURPLE },
        { label: "Độ hở p* − g(λ) hiện tại", value: fmt(Math.max(0, kkt.currentGap), 3), color: atOptLambda ? GREEN : CORAL },
        { label: "Đỉnh đối ngẫu (λ*, d*)", value: `λ*=${fmt(kkt.lambdaStar, 2)}, d*=${fmt(kkt.dStar, 2)}`, tok: "dstar", color: GREEN },
        { label: "Bù trừ λ*(x* − b)", value: "0.000", tok: "slack", color: AMBER },
      ]}
    >
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="block w-full touch-none select-none"
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
      >
        <defs>
          <clipPath id="g5-kkt-top">
            <rect x={PAD_L} y={TOP_T} width={W - PAD_L - PAD_R} height={TOP_B - TOP_T} />
          </clipPath>
          <clipPath id="g5-kkt-bot">
            <rect x={PAD_L} y={BOT_T} width={W - PAD_L - PAD_R} height={BOT_B - BOT_T} />
          </clipPath>
        </defs>

        {/* ===================== TOP PANEL: PRIMAL & LAGRANGIAN ===================== */}
        <text x={PAD_L} y={TOP_T - 6} className="fill-muted font-mono text-[10.5px] uppercase tracking-wider">
          1. Không gian gốc (Primal): f₀(x) = (x − 2.2)² &amp; L(x, λ) = f₀(x) + λ(x − b)
        </text>

        {/* Top grid */}
        {[-2, -1, 0, 1, 2, 3, 4].map((tx) => (
          <g key={`tx-${tx}`}>
            <line x1={sxTop(tx)} y1={TOP_T} x2={sxTop(tx)} y2={TOP_B} stroke="var(--line)" strokeWidth={tx === 0 ? 1.2 : 0.6} />
            <text x={sxTop(tx)} y={TOP_B + 13} textAnchor="middle" className="fill-muted font-mono text-[9.5px]">
              {tx}
            </text>
          </g>
        ))}
        {[-4, 0, 4, 8].map((ty) => (
          <g key={`ty-${ty}`}>
            <line x1={PAD_L} y1={syTop(ty)} x2={W - PAD_R} y2={syTop(ty)} stroke="var(--line)" strokeWidth={ty === 0 ? 1.2 : 0.6} />
            <text x={PAD_L - 7} y={syTop(ty) + 3} textAnchor="end" className="fill-muted font-mono text-[9.5px]">
              {ty}
            </text>
          </g>
        ))}

        <g clipPath="url(#g5-kkt-top)">
          {/* Feasible region x <= b (green tint) & Infeasible region x > b (coral tint) */}
          <rect
            x={sxTop(X_MIN)}
            y={TOP_T}
            width={Math.max(0, sxTop(bBound) - sxTop(X_MIN))}
            height={TOP_B - TOP_T}
            fill={GREEN}
            fillOpacity={0.07}
          />
          <rect
            x={sxTop(bBound)}
            y={TOP_T}
            width={Math.max(0, sxTop(X_MAX) - sxTop(bBound))}
            height={TOP_B - TOP_T}
            fill={CORAL}
            fillOpacity={0.06}
          />

          {/* Constraint wall x = b */}
          <line
            x1={sxTop(bBound)}
            y1={TOP_T}
            x2={sxTop(bBound)}
            y2={TOP_B}
            stroke={CORAL}
            strokeWidth={1.8}
            strokeDasharray="5 3"
          />
          <text x={sxTop(bBound) - 5} y={TOP_T + 14} textAnchor="end" fill={CORAL} className="font-mono text-[10px] font-semibold">
            x ≤ b={fmt(bBound, 1)}
          </text>

          {/* Horizontal levels for p* and g(lambda) */}
          <line
            x1={PAD_L}
            y1={syTop(kkt.pStar)}
            x2={W - PAD_R}
            y2={syTop(kkt.pStar)}
            stroke={ACCENT}
            strokeWidth={1.1}
            strokeDasharray="3 4"
          />
          <line
            x1={PAD_L}
            y1={syTop(kkt.gLambda)}
            x2={W - PAD_R}
            y2={syTop(kkt.gLambda)}
            stroke={PURPLE}
            strokeWidth={1.1}
            strokeDasharray="3 4"
          />

          {/* Primal curve f0(x) */}
          <path d={primalCurve} fill="none" stroke="var(--ink)" strokeWidth={2.2} />

          {/* Current Lagrangian curve L(x, lambda) */}
          <path
            d={lagrangianCurve}
            fill="none"
            stroke={PURPLE}
            strokeWidth={hiLagr ? 3.2 : 2.2}
            strokeDasharray="6 3"
          />

          {/* Unconstrained minimum of L(x, lambda): (x_lambda, g(lambda)) */}
          <circle
            cx={sxTop(kkt.xLambda)}
            cy={syTop(kkt.gLambda)}
            r={5.5}
            fill={PURPLE}
            stroke="var(--surface)"
            strokeWidth={1.8}
          />
          <text
            x={sxTop(kkt.xLambda)}
            y={syTop(kkt.gLambda) + 15}
            textAnchor="middle"
            fill={PURPLE}
            className="font-mono text-[10px] font-semibold"
          >
            g(λ)={fmt(kkt.gLambda, 2)}
          </text>

          {/* Primal optimum (x*, p*) */}
          <circle
            cx={sxTop(kkt.xStar)}
            cy={syTop(kkt.pStar)}
            r={6.2}
            fill={GREEN}
            stroke="var(--surface)"
            strokeWidth={2}
          />
          <text
            x={sxTop(kkt.xStar) + 8}
            y={syTop(kkt.pStar) - 8}
            fill={GREEN}
            className="font-mono text-[10.5px] font-semibold"
          >
            (x*, p*={fmt(kkt.pStar, 2)})
          </text>
        </g>

        {/* ===================== BOTTOM PANEL: CONCAVE DUAL g(lambda) ===================== */}
        <text x={PAD_L} y={BOT_T - 8} className="fill-muted font-mono text-[10.5px] uppercase tracking-wider">
          2. Không gian đối ngẫu (Dual): g(λ) = −λ²/4 + λ(2.2 − b) ≤ p* (hàm luôn lõm)
        </text>

        {/* Bottom grid */}
        {[0, 1, 2, 3, 4, 5, 6].map((tl) => (
          <g key={`bl-${tl}`}>
            <line x1={sxBot(tl)} y1={BOT_T} x2={sxBot(tl)} y2={BOT_B} stroke="var(--line)" strokeWidth={tl === 0 ? 1.2 : 0.6} />
            <text x={sxBot(tl)} y={BOT_B + 14} textAnchor="middle" className="fill-muted font-mono text-[9.5px]">
              λ={tl}
            </text>
          </g>
        ))}
        {[-4, 0, 4, 8].map((ty) => (
          <g key={`by-${ty}`}>
            <line x1={PAD_L} y1={syBot(ty)} x2={W - PAD_R} y2={syBot(ty)} stroke="var(--line)" strokeWidth={ty === 0 ? 1.2 : 0.6} />
            <text x={PAD_L - 7} y={syBot(ty) + 3} textAnchor="end" className="fill-muted font-mono text-[9.5px]">
              {ty}
            </text>
          </g>
        ))}

        <g clipPath="url(#g5-kkt-bot)">
          {/* Horizontal ceiling p* */}
          <line
            x1={PAD_L}
            y1={syBot(kkt.pStar)}
            x2={W - PAD_R}
            y2={syBot(kkt.pStar)}
            stroke={ACCENT}
            strokeWidth={1.6}
            strokeDasharray="5 4"
          />
          <text x={W - PAD_R - 4} y={syBot(kkt.pStar) - 5} textAnchor="end" fill={ACCENT} className="font-mono text-[10px] font-semibold">
            Trần p* = d* = {fmt(kkt.pStar, 2)}
          </text>

          {/* Concave dual curve g(lambda) */}
          <path
            d={dualCurve}
            fill="none"
            stroke={PURPLE}
            strokeWidth={hiDual ? 3.4 : 2.4}
            strokeLinecap="round"
          />

          {/* Vertical duality gap bar at current lambda */}
          <line
            x1={sxBot(kkt.lambda)}
            y1={syBot(kkt.gLambda)}
            x2={sxBot(kkt.lambda)}
            y2={syBot(kkt.pStar)}
            stroke={atOptLambda ? GREEN : CORAL}
            strokeWidth={3}
          />

          {/* Optimal dual peak (lambda*, d*) */}
          <circle
            cx={sxBot(kkt.lambdaStar)}
            cy={syBot(kkt.dStar)}
            r={6.5}
            fill={GREEN}
            stroke="var(--surface)"
            strokeWidth={2}
          />
          <text
            x={clamp(sxBot(kkt.lambdaStar), PAD_L + 35, W - PAD_R - 45)}
            y={syBot(kkt.dStar) - 10}
            textAnchor="middle"
            fill={GREEN}
            className="font-mono text-[10px] font-semibold"
          >
            λ*={fmt(kkt.lambdaStar, 2)}
          </text>

          {/* Current selected (lambda, g(lambda)) */}
          <circle
            cx={sxBot(kkt.lambda)}
            cy={syBot(kkt.gLambda)}
            r={6}
            fill={PURPLE}
            stroke="var(--surface)"
            strokeWidth={2}
            className="cursor-ew-resize"
          />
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
        Làm thế nào để biến một bài toán <strong>có hàng rào ràng buộc cứng</strong>{" "}
        <Tex>{"f_i(\\mathbf{x}) \\le 0"}</Tex> thành bài toán <strong>không ràng buộc</strong> để lấy đạo hàm bằng 0? Ý
        tưởng thiên tài của Joseph-Louis Lagrange là thay bức tường cứng bằng một{" "}
        <strong>biểu phí phạt mềm</strong>: cứ mỗi đơn vị vượt rào <Tex>{"f_i(\\mathbf{x}) > 0"}</Tex>, bạn bị thu phạt{" "}
        <Tex>{"\\lambda_i \\ge 0"}</Tex> đồng; ngược lại nếu đứng ngoan ngoãn bên trong rào (<Tex>{"f_i(\\mathbf{x}) < 0"}</Tex>),
        bạn còn được thưởng <Tex>{"\\lambda_i |f_i(\\mathbf{x})|"}</Tex>!
      </P>
      <P>
        Với mỗi mức giá phạt <Tex>{"\\boldsymbol{\\lambda} \\succeq \\mathbf{0}"}</Tex>, giá trị thấp nhất có thể đạt được
        của tổng chi phí <Tex>{"\\mathcal{L}(\\mathbf{x}, \\boldsymbol{\\lambda})"}</Tex> tạo nên{" "}
        <strong>hàm đối ngẫu <Tex>{"g(\\boldsymbol{\\lambda})"}</Tex></strong> — luôn là một cận dưới không thể chối cãi
        của nghiệm gốc <Tex>{"p^*"}</Tex>. Và khi bài toán gốc lồi kèm điều kiện Slater, việc tìm mức giá phạt tốt nhất{" "}
        <Tex>{"\\boldsymbol{\\lambda}^*"}</Tex> đẩy cận dưới chạm khít vào đúng <Tex>{"p^*"}</Tex> (
        <Tex>{"d^* = p^*"}</Tex>), mở đường thẳng tiến tới <strong>hệ điều kiện KKT</strong> và bài toán đối ngẫu SVM!
      </P>
      <Callout title="Tại sao phải đi đường vòng sang Bài toán Đối ngẫu?">
        Trong Support Vector Machine (hai chương kế tiếp), vector trọng số <Tex>{"\\mathbf{w}"}</Tex> có thể nằm trong
        không gian đặc trưng hàng triệu hoặc <strong>vô hạn chiều</strong>, nhưng khi chuyển sang bài toán đối ngẫu
        Lagrange, ẩn số chỉ còn là <Tex>{"N"}</Tex> nhân tử <Tex>{"\\alpha_1, \\dots, \\alpha_N"}</Tex> gắn với từng mẫu
        dữ liệu và các điểm chỉ xuất hiện dưới dạng tích vô hướng <Tex>{"\\mathbf{x}_n^T\\mathbf{x}_m"}</Tex> (Kernel
        Trick)!
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Hàm Lagrange — Đưa ràng buộc vào hàm mục tiêu",
      tex: "\\mathcal{L}(\\mathbf{x},\\boldsymbol{\\lambda},\\boldsymbol{\\nu}) = f_0(\\mathbf{x}) + \\sum_{i=1}^m \\lambda_i f_i(\\mathbf{x}) + \\sum_{j=1}^p \\nu_j h_j(\\mathbf{x})",
      body: "Mỗi bất đẳng thức fᵢ(x) ≤ 0 đi kèm một nhân tử không âm λᵢ ≥ 0; mỗi đẳng thức h_j(x) = 0 đi kèm một nhân tử tự do dấu ν_j ∈ ℝ.",
    },
    {
      title: "Phép màu giải tích: g(λ, ν) luôn là Hàm lõm!",
      tex: "g(\\boldsymbol{\\lambda},\\boldsymbol{\\nu}) = \\inf_{\\mathbf{x}\\in\\mathcal{D}} \\mathcal{L}(\\mathbf{x},\\boldsymbol{\\lambda},\\boldsymbol{\\nu})",
      body: "Dù hàm f₀ và fᵢ của bài toán gốc có gập ghềnh KHÔNG LỒI đến đâu, với mỗi x cố định thì L(x, λ, ν) là hàm bậc nhất (affine) theo (λ, ν). Cận dưới từng điểm (infimum) của một họ các hàm affine LUÔN LUÔN là hàm lõm!",
    },
    {
      title: "Đối ngẫu Yếu vs Mạnh & Điều kiện chuẩn Slater",
      tex: "d^* \\le p^*\\;(\\text{luôn đúng}),\\qquad \\exists \\hat{\\mathbf{x}}: f_i(\\hat{\\mathbf{x}}) < 0 \\implies d^* = p^*",
      body: "Đối ngẫu yếu d* ≤ p* đúng cho mọi bài toán tối ưu. Khi bài toán gốc là lồi và tồn tại ít nhất một điểm chấp nhận chặt nằm hẳn bên trong các bất đẳng thức (Slater), độ lệch đối ngẫu p* − d* bằng đúng 0!",
    },
    {
      title: "Điều kiện bù trừ (Complementary Slackness)",
      tex: "\\lambda_i^* f_i(\\mathbf{x}^*) = 0,\\quad \\forall i = 1,\\dots,m",
      body: "Tại nghiệm tối ưu: nếu bức tường thứ i không bị chạm tới (fᵢ(x*) < 0), nhân tử của nó bắt buộc bằng 0 (λᵢ* = 0); ngược lại nếu nhân tử dương (λᵢ* > 0), nghiệm bắt buộc phải nằm dính sát trên bức tường đó (fᵢ(x*) = 0).",
    },
  ],

  formulas: [
    {
      title: "Hàm Lagrange & Hàm Đối ngẫu Lõm (Lagrange Dual Function)",
      caption: "Rê chuột lên g(λ) để làm nổi bật đường cong đối ngẫu ở nửa dưới Lab",
      tex: "\\tok{glam}{g(\\tok{lam}{\\boldsymbol{\\lambda}}, \\tok{nu}{\\boldsymbol{\\nu}})} = \\inf_{\\mathbf{x} \\in \\mathcal{D}} \\tok{lagr}{\\Big( \\tok{f0}{f_0(\\mathbf{x})} + \\sum_{i=1}^m \\tok{lam}{\\lambda_i}\\,\\tok{fi}{f_i(\\mathbf{x})} + \\sum_{j=1}^p \\tok{nu}{\\nu_j}\\,h_j(\\mathbf{x}) \\Big)}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao nhân tử bất đẳng thức <Tex>{"\\lambda_i"}</Tex> bắt buộc phải <Tex>{"\\ge 0"}</Tex> để tạo cận
              dưới, còn nhân tử đẳng thức <Tex>{"\\nu_j"}</Tex> lại mang dấu âm hay dương tùy ý?
            </>
          ),
          answer: (
            <>
              Xét bất kỳ điểm chấp nhận được <Tex>{"\\tilde{\\mathbf{x}}"}</Tex> nào của bài toán gốc: ta có{" "}
              <Tex>{"f_i(\\tilde{\\mathbf{x}}) \\le 0"}</Tex> và <Tex>{"h_j(\\tilde{\\mathbf{x}}) = 0"}</Tex>. Với{" "}
              <Tex>{"h_j(\\tilde{\\mathbf{x}}) = 0"}</Tex>, nhân với số <Tex>{"\\nu_j"}</Tex> âm hay dương thì tích{" "}
              <Tex>{"\\nu_j \\cdot 0"}</Tex> vẫn bằng <Tex>{"0"}</Tex>! Nhưng với{" "}
              <Tex>{"f_i(\\tilde{\\mathbf{x}}) \\le 0"}</Tex>, ta <strong>bắt buộc cần <Tex>{"\\lambda_i \\ge 0"}</Tex></strong>{" "}
              để bảo đảm tích <Tex>{"\\lambda_i f_i(\\tilde{\\mathbf{x}}) \\le 0"}</Tex>, từ đó suy ra{" "}
              <Tex>{"g(\\boldsymbol{\\lambda},\\boldsymbol{\\nu}) \\le \\mathcal{L}(\\tilde{\\mathbf{x}},\\boldsymbol{\\lambda},\\boldsymbol{\\nu}) \\le f_0(\\tilde{\\mathbf{x}})"}</Tex>!
            </>
          ),
        },
        {
          question: (
            <>
              Chuyện gì xảy ra nếu với một giá trị <Tex>{"\\boldsymbol{\\lambda}"}</Tex> nào đó, hàm{" "}
              <Tex>{"\\mathcal{L}(\\mathbf{x},\\boldsymbol{\\lambda},\\boldsymbol{\\nu})"}</Tex> trôi tuột xuống{" "}
              <Tex>{"-\\infty"}</Tex> khi lấy <Tex>{"\\inf_{\\mathbf{x}}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Khi đó <Tex>{"g(\\boldsymbol{\\lambda},\\boldsymbol{\\nu}) = -\\infty"}</Tex> — bất đẳng thức cận dưới{" "}
              <Tex>{"-\\infty \\le p^*"}</Tex> vẫn đúng một cách tầm thường nhưng vô ích! Vì bài toán đối ngẫu cần{" "}
              <strong>cực đại hóa <Tex>{"g"}</Tex></strong>, ta tự động loại các bộ <Tex>{"(\\boldsymbol{\\lambda},\\boldsymbol{\\nu})"}</Tex>{" "}
              cho <Tex>{"-\\infty"}</Tex> thành các <em>ràng buộc ẩn</em> của bài toán đối ngẫu (chính là lý do xuất
              hiện điều kiện <Tex>{"\\sum_{n=1}^N \\alpha_n y_n = 0"}</Tex> khi khử <Tex>{"b"}</Tex> trong SVM!).
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Rút gọn tường minh hàm đối ngẫu g(λ) của bài toán trong Lab",
          scenario: (
            <>
              Tìm công thức đóng của <Tex>{"g(\\lambda) = \\inf_x \\big[(x - x_0)^2 + \\lambda(x - b)\\big]"}</Tex> với{" "}
              <Tex>{"\\lambda \\ge 0"}</Tex>.
            </>
          ),
          steps: [
            <>
              Với <Tex>{"\\lambda"}</Tex> cố định, <Tex>{"\\mathcal{L}(x, \\lambda)"}</Tex> là parabol lồi theo{" "}
              <Tex>{"x"}</Tex>. Lấy đạo hàm theo <Tex>{"x"}</Tex> bằng 0:{" "}
              <Tex>{"2(x - x_0) + \\lambda = 0 \\implies x_\\lambda = x_0 - \\frac{\\lambda}{2}"}</Tex>.
            </>,
            <>
              Thay <Tex>{"x_\\lambda"}</Tex> ngược vào <Tex>{"\\mathcal{L}"}</Tex>:{" "}
              <Tex>{"g(\\lambda) = \\left(-\\frac{\\lambda}{2}\\right)^2 + \\lambda\\left(x_0 - \\frac{\\lambda}{2} - b\\right) = -\\frac{\\lambda^2}{4} + \\lambda(x_0 - b)"}</Tex>.
            </>,
          ],
          result: (
            <>
              Hàm đối ngẫu <Tex>{"g(\\lambda) = -\\frac{1}{4}\\lambda^2 + (x_0 - b)\\lambda"}</Tex> có đạo hàm cấp hai{" "}
              <Tex>{"g''(\\lambda) = -\\frac{1}{2} < 0"}</Tex> (parabol úp lõm chặt!).
            </>
          ),
        },
        {
          title: "Xuất hiện ràng buộc ẩn khi tìm hàm đối ngẫu của LP",
          scenario: (
            <>
              Tìm hàm đối ngẫu của bài toán tuyến tính <Tex>{"\\min_{\\mathbf{x}} \\mathbf{c}^T\\mathbf{x}"}</Tex> thỏa{" "}
              <Tex>{"\\mathbf{A}\\mathbf{x} = \\mathbf{b}"}</Tex> và <Tex>{"\\mathbf{x} \\succeq \\mathbf{0}"}</Tex>{" "}
              (tức <Tex>{"-\\mathbf{x} \\preceq \\mathbf{0}"}</Tex>).
            </>
          ),
          steps: [
            <>
              Lập hàm Lagrange với <Tex>{"\\boldsymbol{\\lambda} \\succeq \\mathbf{0}"}</Tex> và{" "}
              <Tex>{"\\boldsymbol{\\nu} \\in \\mathbb{R}^p"}</Tex>:{" "}
              <Tex>{"\\mathcal{L}(\\mathbf{x},\\boldsymbol{\\lambda},\\boldsymbol{\\nu}) = \\mathbf{c}^T\\mathbf{x} - \\boldsymbol{\\lambda}^T\\mathbf{x} + \\boldsymbol{\\nu}^T(\\mathbf{A}\\mathbf{x}-\\mathbf{b}) = -\\mathbf{b}^T\\boldsymbol{\\nu} + (\\mathbf{c} - \\boldsymbol{\\lambda} + \\mathbf{A}^T\\boldsymbol{\\nu})^T\\mathbf{x}"}</Tex>.
            </>,
            <>
              Hàm tuyến tính <Tex>{"\\mathbf{r}^T\\mathbf{x}"}</Tex> trên toàn <Tex>{"\\mathbb{R}^d"}</Tex> có{" "}
              <Tex>{"\\inf_{\\mathbf{x}} = -\\infty"}</Tex> trừ khi vector hệ số bằng đúng <Tex>{"\\mathbf{0}"}</Tex>!
            </>,
          ],
          result: (
            <>
              <Tex>{"g(\\boldsymbol{\\lambda},\\boldsymbol{\\nu}) = -\\mathbf{b}^T\\boldsymbol{\\nu}"}</Tex> khi{" "}
              <Tex>{"\\mathbf{A}^T\\boldsymbol{\\nu} - \\boldsymbol{\\lambda} + \\mathbf{c} = \\mathbf{0}"}</Tex> (tức{" "}
              <Tex>{"\\mathbf{A}^T\\boldsymbol{\\nu} + \\mathbf{c} \\succeq \\mathbf{0}"}</Tex>), và bằng{" "}
              <Tex>{"-\\infty"}</Tex> nếu ngược lại!
            </>
          ),
        },
      ],
    },
    {
      title: "Bài toán Đối ngẫu, Đối ngẫu Mạnh & Điều kiện Slater",
      caption: "Tại đỉnh λ*, giá trị đối ngẫu d* chạm khít trần p* mà không còn kẽ hở nào",
      tex: "\\tok{dstar}{d^*} = \\max_{\\tok{lam}{\\boldsymbol{\\lambda}} \\succeq \\mathbf{0},\\, \\tok{nu}{\\boldsymbol{\\nu}}} \\tok{glam}{g(\\boldsymbol{\\lambda}, \\boldsymbol{\\nu})} \\;\\le\\; \\tok{pstar}{p^*}, \\qquad \\text{Lồi + Slater} \\;\\Longrightarrow\\; \\tok{dstar}{d^*} = \\tok{pstar}{p^*}",
      tokens,
      why: [
        {
          question: (
            <>
              Điều kiện Slater phát biểu chính xác thế nào và khi các ràng buộc đều là tuyến tính (như trong QP của SVM)
              thì có cần điểm nằm sâu bên trong không?
            </>
          ),
          answer: (
            <>
              Slater chuẩn yêu cầu tồn tại điểm <Tex>{"\\hat{\\mathbf{x}}"}</Tex> sao cho{" "}
              <Tex>{"\\mathbf{A}\\hat{\\mathbf{x}} = \\mathbf{b}"}</Tex> và mọi ràng buộc phi tuyến thỏa{" "}
              <strong>ngặt</strong> <Tex>{"f_i(\\hat{\\mathbf{x}}) < 0"}</Tex>. Đặc biệt hơn (<em>Refined Slater</em>):
              nếu các hàm bất đẳng thức <Tex>{"f_i"}</Tex> đều là <strong>tuyến tính / affine</strong> (như toàn bộ LP và
              QP của SVM!), ta chỉ cần tồn tại điểm chấp nhận được <Tex>{"f_i(\\hat{\\mathbf{x}}) \\le 0"}</Tex> là đã
              đảm bảo <strong>Đối ngẫu Mạnh <Tex>{"d^* = p^*"}</Tex> 100%</strong>!
            </>
          ),
        },
        {
          question: (
            <>
              Trong các bộ giải tối ưu hiện đại, hiệu số <Tex>{"f_0(\\mathbf{x}^{(k)}) - g(\\boldsymbol{\\lambda}^{(k)})"}</Tex>{" "}
              được dùng làm gì?
            </>
          ),
          answer: (
            <>
              Vì <Tex>{"g(\\boldsymbol{\\lambda}^{(k)}) \\le p^* \\le f_0(\\mathbf{x}^{(k)})"}</Tex> với mọi cặp chấp nhận
              được, khoảng cách từ nghiệm hiện tại tới nghiệm tối ưu thực sự không vượt quá{" "}
              <Tex>{"\\eta^{(k)} = f_0(\\mathbf{x}^{(k)}) - g(\\boldsymbol{\\lambda}^{(k)})"}</Tex>! Nhờ đó thuật toán biết
              chắc chắn 100% lúc nào sai số đã nhỏ hơn <Tex>{"10^{-6}"}</Tex> để dừng lại mà không cần biết trước{" "}
              <Tex>{"p^*"}</Tex>.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Kiểm chứng Đối ngẫu Mạnh d* = p* cho cả 2 chế độ của Lab",
          scenario: (
            <>
              Với <Tex>{"x_0 = 2.2"}</Tex> và <Tex>{"g(\\lambda) = -\\lambda^2/4 + \\lambda(2.2 - b)"}</Tex>, so sánh{" "}
              <Tex>{"d^*"}</Tex> và <Tex>{"p^*"}</Tex> tại (a) <Tex>{"b = 0.8"}</Tex> và (b) <Tex>{"b = 3.0"}</Tex>.
            </>
          ),
          steps: [
            <>
              Khi <Tex>{"b = 0.8 < 2.2"}</Tex>: <Tex>{"x^* = 0.8 \\implies p^* = (0.8 - 2.2)^2 = 1.96"}</Tex>. Bên đối
              ngẫu: <Tex>{"g'(\\lambda) = -\\lambda/2 + 1.4 = 0 \\implies \\lambda^* = 2.8 > 0"}</Tex>, cho{" "}
              <Tex>{"d^* = -2.8^2/4 + 2.8(1.4) = -1.96 + 3.92 = 1.96 = p^*"}</Tex>!
            </>,
            <>
              Khi <Tex>{"b = 3.0 > 2.2"}</Tex>: <Tex>{"x^* = 2.2 \\implies p^* = 0"}</Tex>. Bên đối ngẫu:{" "}
              <Tex>{"g(\\lambda) = -\\lambda^2/4 - 0.8\\lambda"}</Tex> giảm nghiêm ngặt trên{" "}
              <Tex>{"\\lambda \\ge 0"}</Tex>, nên đạt GTLN tại biên <Tex>{"\\lambda^* = 0 \\implies d^* = g(0) = 0 = p^*"}</Tex>!
            </>,
          ],
          result: (
            <>
              Cả hai trường hợp đều đạt đối ngẫu mạnh tuyệt đối <Tex>{"d^* = p^*"}</Tex>.
            </>
          ),
        },
        {
          title: "Đối ngẫu của bài toán Nghiệm chuẩn nhỏ nhất min ½‖x‖₂² s.t. Ax = b",
          scenario: (
            <>
              Tìm <Tex>{"g(\\boldsymbol{\\nu})"}</Tex>, nghiệm đối ngẫu <Tex>{"\\boldsymbol{\\nu}^*"}</Tex> và khôi phục{" "}
              <Tex>{"\\mathbf{x}^*"}</Tex> khi <Tex>{"\\mathbf{A}\\mathbf{A}^T"}</Tex> khả nghịch (sách MLCB Ch. 18).
            </>
          ),
          steps: [
            <>
              <Tex>{"\\mathcal{L}(\\mathbf{x},\\boldsymbol{\\nu}) = \\frac{1}{2}\\mathbf{x}^T\\mathbf{x} + \\boldsymbol{\\nu}^T(\\mathbf{A}\\mathbf{x}-\\mathbf{b})"}</Tex>;
              cho <Tex>{"\\nabla_{\\mathbf{x}}\\mathcal{L} = \\mathbf{x} + \\mathbf{A}^T\\boldsymbol{\\nu} = \\mathbf{0} \\implies \\mathbf{x} = -\\mathbf{A}^T\\boldsymbol{\\nu}"}</Tex>.
            </>,
            <>
              Thay vào <Tex>{"\\mathcal{L}"}</Tex>:{" "}
              <Tex>{"g(\\boldsymbol{\\nu}) = -\\frac{1}{2}\\boldsymbol{\\nu}^T\\mathbf{A}\\mathbf{A}^T\\boldsymbol{\\nu} - \\mathbf{b}^T\\boldsymbol{\\nu}"}</Tex>.
            </>,
            <>
              Cho <Tex>{"\\nabla_{\\boldsymbol{\\nu}} g = -\\mathbf{A}\\mathbf{A}^T\\boldsymbol{\\nu} - \\mathbf{b} = \\mathbf{0} \\implies \\boldsymbol{\\nu}^* = -(\\mathbf{A}\\mathbf{A}^T)^{-1}\\mathbf{b}"}</Tex>.
            </>,
          ],
          result: (
            <>
              Suy ra ngay nghiệm giả nghịch đảo nổi tiếng{" "}
              <Tex>{"\\mathbf{x}^* = -\\mathbf{A}^T\\boldsymbol{\\nu}^* = \\mathbf{A}^T(\\mathbf{A}\\mathbf{A}^T)^{-1}\\mathbf{b}"}</Tex>!
            </>
          ),
        },
      ],
    },
    {
      title: "Hệ 4 Điều kiện Tối ưu Karush–Kuhn–Tucker (KKT)",
      caption: "Điều kiện cần và đủ cho nghiệm tối ưu của mọi bài toán lồi thỏa Slater",
      tex: "\\tok{stat}{\\nabla_{\\mathbf{x}}\\mathcal{L}(\\tok{xstar}{\\mathbf{x}^*},\\tok{lamstar}{\\boldsymbol{\\lambda}^*},\\boldsymbol{\\nu}^*) = \\mathbf{0}},\\quad \\tok{fi}{f_i(\\tok{xstar}{\\mathbf{x}^*}) \\le 0},\\quad \\tok{lamstar}{\\lambda_i^* \\ge 0},\\quad \\tok{slack}{\\lambda_i^* f_i(\\tok{xstar}{\\mathbf{x}^*}) = 0}",
      tokens,
      why: [
        {
          question: (
            <>
              Bốn phương trình KKT từ đâu mà chui ra — tại sao <Tex>{"d^* = p^*"}</Tex> lại ép buộc{" "}
              <Tex>{"\\lambda_i^* f_i(\\mathbf{x}^*) = 0"}</Tex>?
            </>
          ),
          answer: (
            <>
              Chứng minh chỉ dài đúng <strong>một chuỗi bất đẳng thức kẹp</strong>! Khi <Tex>{"d^* = p^*"}</Tex>, ta có:{" "}
              <Tex>{"f_0(\\mathbf{x}^*) = g(\\boldsymbol{\\lambda}^*,\\boldsymbol{\\nu}^*) = \\inf_{\\mathbf{x}}\\mathcal{L}(\\mathbf{x},\\boldsymbol{\\lambda}^*,\\boldsymbol{\\nu}^*) \\le \\mathcal{L}(\\mathbf{x}^*,\\boldsymbol{\\lambda}^*,\\boldsymbol{\\nu}^*) = f_0(\\mathbf{x}^*) + \\sum_{i=1}^m \\underbrace{\\lambda_i^* f_i(\\mathbf{x}^*)}_{\\le 0} \\le f_0(\\mathbf{x}^*)"}</Tex>.
              Vì hai đầu chuỗi cùng bằng <Tex>{"f_0(\\mathbf{x}^*)"}</Tex>, mọi dấu <Tex>{"\\le"}</Tex> ở giữa buộc phải
              là dấu <Tex>{"="}</Tex>! Điều này đồng thời suy ra <Tex>{"\\mathbf{x}^*"}</Tex> cực tiểu hóa{" "}
              <Tex>{"\\mathcal{L}"}</Tex> (<Tex>{"\\nabla_{\\mathbf{x}}\\mathcal{L} = \\mathbf{0}"}</Tex>) VÀ tổng các số
              không dương <Tex>{"\\sum \\lambda_i^* f_i(\\mathbf{x}^*) = 0 \\implies"}</Tex> từng số hạng{" "}
              <Tex>{"\\lambda_i^* f_i(\\mathbf{x}^*) = 0"}</Tex>!
            </>
          ),
        },
        {
          question: (
            <>
              Phương trình dừng <Tex>{"\\nabla f_0(\\mathbf{x}^*) + \\sum_{i \\in \\mathcal{A}} \\lambda_i^* \\nabla f_i(\\mathbf{x}^*) = \\mathbf{0}"}</Tex>{" "}
              nói lên điều gì về các vector pháp tuyến tại biên?
            </>
          ),
          answer: (
            <>
              Chuyển vế ta được <Tex>{"-\\nabla f_0(\\mathbf{x}^*) = \\sum_{i \\in \\mathcal{A}} \\lambda_i^* \\nabla f_i(\\mathbf{x}^*)"}</Tex>{" "}
              với <Tex>{"\\lambda_i^* \\ge 0"}</Tex>: lực kéo đi xuống của hàm mục tiêu{" "}
              <Tex>{"-\\nabla f_0(\\mathbf{x}^*)"}</Tex> bị cân bằng trọn vẹn bởi tổ hợp tuyến tính không âm (nón pháp
              tuyến) của các vách ngăn đang chạm vào <Tex>{"\\mathbf{x}^*"}</Tex>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Giải hệ KKT bằng xét 2 trường hợp (Active / Inactive)",
          scenario: (
            <>
              Giải bài toán <Tex>{"\\min_{x_1, x_2} \\big[(x_1 - 2)^2 + (x_2 - 2)^2\\big]"}</Tex> với điều kiện{" "}
              <Tex>{"x_1 + x_2 - 2 \\le 0"}</Tex>.
            </>
          ),
          steps: [
            <>
              Lập <Tex>{"\\mathcal{L} = (x_1-2)^2 + (x_2-2)^2 + \\lambda(x_1 + x_2 - 2)"}</Tex>. Đạo hàm bằng 0 cho{" "}
              <Tex>{"2(x_1 - 2) + \\lambda = 0 \\implies x_1 = 2 - \\lambda/2"}</Tex>, tương tự{" "}
              <Tex>{"x_2 = 2 - \\lambda/2"}</Tex>.
            </>,
            <>
              <strong>TH1 (<Tex>{"\\lambda = 0"}</Tex>):</strong> <Tex>{"(x_1, x_2) = (2, 2)"}</Tex>, kiểm tra ràng buộc{" "}
              <Tex>{"2 + 2 - 2 = 2 > 0"}</Tex> (vi phạm <Tex>{"f_1 \\le 0"}</Tex> — loại!).
            </>,
            <>
              <strong>TH2 (<Tex>{"\\lambda > 0 \\implies x_1 + x_2 = 2"}</Tex>):</strong> thay vào được{" "}
              <Tex>{"(2 - \\lambda/2) + (2 - \\lambda/2) = 2 \\implies 4 - \\lambda = 2 \\implies \\lambda^* = 2 > 0"}</Tex>{" "}
              (hợp lệ!).
            </>,
          ],
          result: (
            <>
              Nghiệm KKT duy nhất là <Tex>{"\\mathbf{x}^* = (1, 1)"}</Tex>, nhân tử{" "}
              <Tex>{"\\lambda^* = 2"}</Tex> và <Tex>{"p^* = d^* = 2"}</Tex>.
            </>
          ),
        },
        {
          title: "Thấy ngay cấu trúc thưa của SVM từ điều kiện KKT",
          scenario: (
            <>
              Trong Hard-Margin SVM, ràng buộc thứ <Tex>{"n"}</Tex> là{" "}
              <Tex>{"f_n(\\mathbf{w}, b) = 1 - y_n(\\mathbf{w}^T\\mathbf{x}_n + b) \\le 0"}</Tex> với nhân tử{" "}
              <Tex>{"\\alpha_n \\ge 0"}</Tex>. Điều kiện bù trừ KKT khẳng định điều gì?
            </>
          ),
          steps: [
            <>
              Điều kiện dừng theo <Tex>{"\\mathbf{w}"}</Tex> cho{" "}
              <Tex>{"\\mathbf{w}^* = \\sum_{n=1}^N \\alpha_n^* y_n \\mathbf{x}_n"}</Tex>.
            </>,
            <>
              Điều kiện bù trừ yêu cầu <Tex>{"\\alpha_n^* \\big(1 - y_n(\\mathbf{w}^{*T}\\mathbf{x}_n + b^*)\\big) = 0"}</Tex>{" "}
              với mọi <Tex>{"n = 1, \\dots, N"}</Tex>.
            </>,
          ],
          result: (
            <>
              Mọi điểm nằm sâu phía trong lề (<Tex>{"y_n(\\mathbf{w}^{*T}\\mathbf{x}_n + b^*) > 1"}</Tex>) bắt buộc có{" "}
              <strong><Tex>{"\\alpha_n^* = 0"}</Tex></strong>! Chỉ những điểm nằm đúng trên biên lề{" "}
              <Tex>{"\\pm 1"}</Tex> mới có <Tex>{"\\alpha_n^* > 0"}</Tex> để quyết định <Tex>{"\\mathbf{w}^*"}</Tex>!
            </>
          ),
        },
      ],
    },
  ],

  lab: <DualityKktLab />,

  experiments: [
    <>
      Đặt <strong>Chặt (b = 0.8)</strong> và kéo thanh <Tex>{"\\lambda"}</Tex> từ <Tex>{"0"}</Tex> lên{" "}
      <Tex>{"2.8"}</Tex>: đáy parabol nét đứt tím <Tex>{"\\mathcal{L}(x, \\lambda)"}</Tex> nâng dần lên cho tới khi chạm
      đúng điểm xanh <Tex>{"(x^*, p^*) = (0.8, 1.96)"}</Tex> rồi mới tụt xuống lại khi <Tex>{"\\lambda > 2.8"}</Tex>!
    </>,
    <>
      Bấm <strong>Lỏng (b = 3.0)</strong>: vì đáy tự do <Tex>{"x_0 = 2.2"}</Tex> đã nằm sẵn bên trái tường chắn{" "}
      <Tex>{"b = 3.0"}</Tex>, mọi <Tex>{"\\lambda > 0"}</Tex> đều làm <Tex>{"g(\\lambda) < 0"}</Tex>; đỉnh đối ngẫu nằm
      ngay tại biên <Tex>{"\\lambda^* = 0"}</Tex> và bù trừ KKT thỏa mãn dạng <Tex>{"0 \\times (-0.8) = 0"}</Tex>.
    </>,
    <>
      Quan sát khung số liệu <strong>Kiểm chứng Bù trừ KKT</strong> trong khi kéo liên tục thanh <Tex>{"b"}</Tex> băng
      ngang qua mốc <Tex>{"2.2"}</Tex>: hai thừa số <Tex>{"\\lambda^*"}</Tex> và <Tex>{"(x^* - b)"}</Tex> thay phiên nhau
      bằng <Tex>{"0"}</Tex>, giữ tích số bất biến tại <Tex>{"0.000"}</Tex>!
    </>,
    <>
      Rê chuột lên ký hiệu <Tex>{"\\lambda^* f_i(\\mathbf{x}^*) = 0"}</Tex> và <Tex>{"g(\\boldsymbol{\\lambda})"}</Tex>{" "}
      trong công thức để đối chiếu trực tiếp từng giá trị đang chạy trong Lab.
    </>,
  ],

  applications: [
    {
      field: "Support Vector Machines",
      title: "Đối ngẫu hóa QP để kích hoạt Kernel Trick",
      formulaLink: "\\mathbf{w}^* = \\sum_{n \\in \\mathcal{S}} \\alpha_n^* y_n \\phi(\\mathbf{x}_n)",
      description:
        "Nhờ đối ngẫu mạnh d* = p* và điều kiện dừng KKT, SVM không bao giờ cần tính tọa độ tường minh trong không gian vô hạn chiều φ(x) mà chỉ tính hàm nhân K(x_n, x_m) = φ(x_n)ᵀφ(x_m).",
    },
    {
      field: "Viễn thông & Lý thuyết thông tin",
      title: "Thuật toán Đổ nước (Water-Filling) trên kênh truyền",
      formulaLink: "x_i^* = \\max\\!\\left(0,\\; \\frac{1}{\\nu^*} - \\alpha_i\\right)",
      description:
        "Phân bổ tổng công suất phát cố định ∑x_i = 1 qua các kênh nhiễu α_i để cực đại hóa dung lượng Shannon ∑log(α_i + x_i): hệ KKT cho nghiệm y hệt việc rót nước vào bình có đáy cao thấp α_i!",
    },
    {
      field: "Kinh tế học & Vận trù học",
      title: "Độ nhạy & Giá bóng tài nguyên (Shadow Price)",
      formulaLink: "\\frac{\\partial p^*(b)}{\\partial b_i} = -\\lambda_i^*",
      description:
        "Nhân tử tối ưu λ_i* cho biết chính xác nếu nới rộng giới hạn tài nguyên thứ i thêm 1 đơn vị thì chi phí tối ưu p* sẽ giảm đi bao nhiêu — công cụ định giá điện năng và chuỗi cung ứng toàn cầu.",
    },
  ],

  exercises: [
    {
      title: "Bài toán kinh điển Water-Filling (Đổ nước) bằng hệ điều kiện KKT",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\min_{\\mathbf{x}} -\\sum_{i=1}^n \\ln(\\alpha_i + x_i) \\quad \\text{s.t.} \\quad \\mathbf{x} \\succeq \\mathbf{0},\\; \\mathbf{1}^T\\mathbf{x} = 1",
      sourceNote: "Ví dụ nổi tiếng nhất sách MLCB Chương 18 & Boyd Ch. 5",
      problem: (
        <>
          Cho các hằng số nhiễu nền <Tex>{"\\alpha_i > 0"}</Tex> (<Tex>{"i=1,\\dots,n"}</Tex>). Lập hàm Lagrange với nhân
          tử bất đẳng thức <Tex>{"\\boldsymbol{\\lambda} \\succeq \\mathbf{0}"}</Tex> (cho <Tex>{"-x_i \\le 0"}</Tex>) và
          nhân tử đẳng thức <Tex>{"\\nu \\in \\mathbb{R}"}</Tex> (cho <Tex>{"\\sum x_i - 1 = 0"}</Tex>), sau đó giải hệ
          KKT để biểu diễn <Tex>{"x_i^*"}</Tex> theo mức nước <Tex>{"1/\\nu^*"}</Tex>.
        </>
      ),
      hint: (
        <>
          Từ <Tex>{"\\frac{\\partial \\mathcal{L}}{\\partial x_i} = 0"}</Tex> rút <Tex>{"\\lambda_i^*"}</Tex> theo{" "}
          <Tex>{"\\nu^*, x_i^*"}</Tex> rồi xét hai trường hợp <Tex>{"x_i^* > 0"}</Tex> và <Tex>{"x_i^* = 0"}</Tex> nhờ
          điều kiện bù trừ <Tex>{"\\lambda_i^* x_i^* = 0"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Bài toán lồi và thỏa Slater (chọn <Tex>{"x_i = 1/n > 0"}</Tex>). Lập{" "}
          <Tex>{"\\mathcal{L}(\\mathbf{x},\\boldsymbol{\\lambda},\\nu) = -\\sum_{i=1}^n \\ln(\\alpha_i + x_i) - \\boldsymbol{\\lambda}^T\\mathbf{x} + \\nu(\\mathbf{1}^T\\mathbf{x} - 1)"}</Tex>.
        </>,
        <>
          Hệ KKT gồm: <Tex>{"x_i^* \\ge 0"}</Tex>, <Tex>{"\\sum x_i^* = 1"}</Tex>, <Tex>{"\\lambda_i^* \\ge 0"}</Tex>,{" "}
          <Tex>{"\\lambda_i^* x_i^* = 0"}</Tex>, và đạo hàm bằng 0:{" "}
          <Tex>{"-\\frac{1}{\\alpha_i + x_i^*} - \\lambda_i^* + \\nu^* = 0 \\iff \\lambda_i^* = \\nu^* - \\frac{1}{\\alpha_i + x_i^*}"}</Tex>.
        </>,
        <>
          Nếu <Tex>{"\\nu^* < 1/\\alpha_i"}</Tex>: vì <Tex>{"\\lambda_i^* \\ge 0"}</Tex>, bắt buộc{" "}
          <Tex>{"x_i^* > 0"}</Tex>; theo bù trừ KKT suy ra <Tex>{"\\lambda_i^* = 0 \\implies x_i^* = \\frac{1}{\\nu^*} - \\alpha_i"}</Tex>.
          Ngược lại nếu <Tex>{"\\nu^* \\ge 1/\\alpha_i"}</Tex>: không thể có <Tex>{"x_i^* > 0"}</Tex> (vì sẽ làm{" "}
          <Tex>{"\\lambda_i^* > 0"}</Tex> mâu thuẫn bù trừ), nên <Tex>{"x_i^* = 0"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"x_i^* = \\max\\!\\big(0,\\, \\frac{1}{\\nu^*} - \\alpha_i\\big)"}</Tex>, trong đó mực nước chung{" "}
          <Tex>{"w = 1/\\nu^*"}</Tex> được xác định duy nhất từ phương trình tổng lượng nước{" "}
          <Tex>{"\\sum_{i=1}^n \\max(0,\\, w - \\alpha_i) = 1"}</Tex>.
        </>
      ),
    },
    {
      title: "Giải chi tiết hệ KKT với 2 bất đẳng thức cạnh tranh",
      kind: "Tính toán",
      formulaTex: "\\min_{x_1, x_2} \\; x_1^2 + x_2^2 \\quad \\text{s.t.} \\quad x_1 + 2x_2 \\ge 5,\\; x_1 \\ge 2",
      sourceNote: "Bài tập luyện kỹ năng phân nhánh KKT",
      problem: (
        <>
          Đưa bài toán trên về dạng chuẩn <Tex>{"f_i(\\mathbf{x}) \\le 0"}</Tex> và tìm nghiệm tối ưu{" "}
          <Tex>{"(x_1^*, x_2^*)"}</Tex> cùng các nhân tử KKT <Tex>{"(\\lambda_1^*, \\lambda_2^*)"}</Tex>.
        </>
      ),
      hint: (
        <>
          Viết <Tex>{"f_1 = 5 - x_1 - 2x_2 \\le 0"}</Tex> và <Tex>{"f_2 = 2 - x_1 \\le 0"}</Tex>. Thử nghiệm khi chỉ{" "}
          <Tex>{"f_1"}</Tex> chặt trước, nếu vi phạm <Tex>{"f_2"}</Tex> thì kích hoạt cả hai!
        </>
      ),
      solutionSteps: [
        <>
          <Tex>{"\\mathcal{L} = x_1^2 + x_2^2 + \\lambda_1(5 - x_1 - 2x_2) + \\lambda_2(2 - x_1)"}</Tex>. Cho gradient
          bằng 0: <Tex>{"2x_1 - \\lambda_1 - \\lambda_2 = 0"}</Tex> và <Tex>{"2x_2 - 2\\lambda_1 = 0 \\implies x_2 = \\lambda_1"}</Tex>.
        </>,
        <>
          Thử <Tex>{"\\lambda_2 = 0,\\; \\lambda_1 > 0"}</Tex> (<Tex>{"x_1 + 2x_2 = 5"}</Tex>): khi đó{" "}
          <Tex>{"x_1 = \\lambda_1 / 2"}</Tex> và <Tex>{"x_2 = \\lambda_1"}</Tex>, thay vào được{" "}
          <Tex>{"2.5\\lambda_1 = 5 \\implies \\lambda_1 = 2 \\implies (x_1, x_2) = (1, 2)"}</Tex>. Nhưng{" "}
          <Tex>{"x_1 = 1 < 2"}</Tex> vi phạm ràng buộc thứ hai!
        </>,
        <>
          Kích hoạt đồng thời cả hai ràng buộc (<Tex>{"x_1 = 2"}</Tex> và <Tex>{"x_1 + 2x_2 = 5"}</Tex>): suy ra{" "}
          <Tex>{"x_2^* = 1.5"}</Tex>. Từ phương trình dừng: <Tex>{"\\lambda_1^* = x_2^* = 1.5 > 0"}</Tex> và{" "}
          <Tex>{"\\lambda_2^* = 2x_1^* - \\lambda_1^* = 4 - 1.5 = 2.5 > 0"}</Tex>. Mọi điều kiện KKT đều thỏa mãn!
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\mathbf{x}^* = (2,\\; 1.5)"}</Tex>, các nhân tử tối ưu{" "}
          <Tex>{"(\\lambda_1^*, \\lambda_2^*) = (1.5,\\; 2.5)"}</Tex> và <Tex>{"p^* = 4 + 2.25 = 6.25"}</Tex>.
        </>
      ),
    },
    {
      title: "Tính chất Lõm của g(λ) ngay cả trên bài toán gốc KHÔNG LỒI",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\min_x \\; (x^2 - 1)^2 \\quad \\text{s.t.} \\quad x^2 \\le 0",
      sourceNote: "Minh họa Đối ngẫu Yếu vs Khoảng cách đối ngẫu",
      problem: (
        <>
          Chứng minh tổng quát rằng với bất kỳ họ hàm số <Tex>{"f_0, f_1, \\dots, f_m"}</Tex> (không cần lồi, không cần
          khả vi!), hàm đối ngẫu <Tex>{"g(\\boldsymbol{\\lambda}) = \\inf_{\\mathbf{x}\\in\\mathcal{D}} \\mathcal{L}(\\mathbf{x}, \\boldsymbol{\\lambda})"}</Tex>{" "}
          luôn là hàm lõm theo <Tex>{"\\boldsymbol{\\lambda}"}</Tex>.
        </>
      ),
      hint: (
        <>
          Xét <Tex>{"\\boldsymbol{\\lambda}_\\theta = \\theta\\boldsymbol{\\lambda}_1 + (1-\\theta)\\boldsymbol{\\lambda}_2"}</Tex>{" "}
          và dùng bất đẳng thức <Tex>{"\\inf_{\\mathbf{x}}(A(\\mathbf{x}) + B(\\mathbf{x})) \\ge \\inf_{\\mathbf{x}} A(\\mathbf{x}) + \\inf_{\\mathbf{x}} B(\\mathbf{x})"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Với mỗi <Tex>{"\\mathbf{x} \\in \\mathcal{D}"}</Tex> cố định, biểu thức{" "}
          <Tex>{"\\mathcal{L}(\\mathbf{x}, \\boldsymbol{\\lambda}) = f_0(\\mathbf{x}) + \\sum_i \\lambda_i f_i(\\mathbf{x})"}</Tex>{" "}
          là hàm bậc nhất theo <Tex>{"\\boldsymbol{\\lambda}"}</Tex>, nên{" "}
          <Tex>{"\\mathcal{L}(\\mathbf{x}, \\theta\\boldsymbol{\\lambda}_1 + (1-\\theta)\\boldsymbol{\\lambda}_2) = \\theta\\mathcal{L}(\\mathbf{x}, \\boldsymbol{\\lambda}_1) + (1-\\theta)\\mathcal{L}(\\mathbf{x}, \\boldsymbol{\\lambda}_2)"}</Tex>.
        </>,
        <>
          Lấy <Tex>{"\\inf_{\\mathbf{x}\\in\\mathcal{D}}"}</Tex> cả hai vế và áp dụng tính chất infimum của tổng:{" "}
          <Tex>{"g(\\theta\\boldsymbol{\\lambda}_1 + (1-\\theta)\\boldsymbol{\\lambda}_2) \\ge \\theta \\inf_{\\mathbf{x}}\\mathcal{L}(\\mathbf{x},\\boldsymbol{\\lambda}_1) + (1-\\theta)\\inf_{\\mathbf{x}}\\mathcal{L}(\\mathbf{x},\\boldsymbol{\\lambda}_2)"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          Ta thu được <Tex>{"g(\\theta\\boldsymbol{\\lambda}_1 + (1-\\theta)\\boldsymbol{\\lambda}_2) \\ge \\theta g(\\boldsymbol{\\lambda}_1) + (1-\\theta)g(\\boldsymbol{\\lambda}_2)"}</Tex>{" "}
          với mọi <Tex>{"\\theta \\in [0, 1]"}</Tex> — bài toán đối ngẫu <strong>luôn là bài toán tối ưu lồi</strong>!
        </>
      ),
    },
    {
      title: "Bẫy kinh điển khi giải tay KKT: Giải phương trình bằng 0 nhưng quên kiểm tra λ* ≥ 0!",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\lambda^* < 0 \\implies \\text{Nghiệm giả (Spurious Lagrange Solution)!}",
      sourceNote: "Lỗi mất điểm phổ biến nhất trong các đề thi Tối ưu & ML",
      problem: (
        <>
          Một sinh viên giải bài toán <Tex>{"\\min_x (x - 1)^2 \\text{ s.t. } x \\le 3"}</Tex> bằng cách viết phương
          trình nhân tử Lagrange như giải tích cổ điển: cho <Tex>{"x = 3"}</Tex> và{" "}
          <Tex>{"2(x - 1) + \\lambda = 0"}</Tex>, tìm được <Tex>{"x = 3,\\; \\lambda = -4"}</Tex> rồi kết luận{" "}
          <Tex>{"p^* = 4"}</Tex>. Chỉ rõ sai lầm chết người ở đâu!
        </>
      ),
      hint: (
        <>
          Phân biệt phương pháp nhân tử Lagrange cho đẳng thức <Tex>{"x = 3"}</Tex> và KKT cho bất đẳng thức{" "}
          <Tex>{"x \\le 3"}</Tex>!
        </>
      ),
      solutionSteps: [
        <>
          Với bất đẳng thức <Tex>{"x - 3 \\le 0"}</Tex>, điều kiện khả thi đối ngẫu bắt buộc{" "}
          <strong><Tex>{"\\lambda^* \\ge 0"}</Tex></strong>! Kết quả <Tex>{"\\lambda = -4 < 0"}</Tex> có nghĩa là bức
          tường <Tex>{"x \\le 3"}</Tex> đang <em>hút giữ</em> viên bi vào tường thay vì ngăn cản viên bi (viên bi thực sự
          muốn lăn về phía trái tới <Tex>{"x = 1 < 3"}</Tex>).
        </>,
        <>
          Xét nhánh đúng <Tex>{"\\lambda^* = 0"}</Tex>: từ <Tex>{"2(x^* - 1) + 0 = 0 \\implies x^* = 1"}</Tex>, kiểm tra{" "}
          <Tex>{"1 - 3 = -2 \\le 0"}</Tex> (thỏa mãn!).
        </>,
      ],
      finalAnswer: (
        <>
          Nghiệm thật sự là <Tex>{"x^* = 1,\\; \\lambda^* = 0,\\; p^* = 0"}</Tex>. Luôn nhớ kiểm tra đủ cả hai dấu{" "}
          <Tex>{"f_i(\\mathbf{x}^*) \\le 0"}</Tex> VÀ <Tex>{"\\lambda_i^* \\ge 0"}</Tex>!
        </>
      ),
    },
  ],

  takeaways: [
    <>
      Hàm đối ngẫu Lagrange <Tex>{"g(\\boldsymbol{\\lambda}, \\boldsymbol{\\nu}) = \\inf_{\\mathbf{x}} \\mathcal{L}(\\mathbf{x}, \\boldsymbol{\\lambda}, \\boldsymbol{\\nu})"}</Tex>{" "}
      luôn là hàm lõm và thỏa <strong>Đối ngẫu yếu</strong> <Tex>{"d^* \\le p^*"}</Tex> với mọi{" "}
      <Tex>{"\\boldsymbol{\\lambda} \\succeq \\mathbf{0}"}</Tex>.
    </>,
    <>
      Khi bài toán gốc là bài toán tối ưu lồi và thỏa điều kiện chuẩn Slater, <strong>Đối ngẫu mạnh</strong>{" "}
      <Tex>{"d^* = p^*"}</Tex> xảy ra (độ hở đối ngẫu bằng 0).
    </>,
    <>
      Bốn điều kiện KKT (Dừng <Tex>{"\\nabla_{\\mathbf{x}}\\mathcal{L}=\\mathbf{0}"}</Tex>, Chấp nhận gốc{" "}
      <Tex>{"f_i \\le 0"}</Tex>, Chấp nhận đối ngẫu <Tex>{"\\lambda_i \\ge 0"}</Tex>, và Bù trừ{" "}
      <Tex>{"\\lambda_i f_i = 0"}</Tex>) là điều kiện <strong>cần và đủ</strong> cho nghiệm tối ưu lồi.
    </>,
    <>
      Điều kiện bù trừ <Tex>{"\\lambda_i^* f_i(\\mathbf{x}^*) = 0"}</Tex> chính là chiếc chìa khóa giải thích vì sao
      siêu phẳng SVM chỉ phụ thuộc vào một vài điểm biên (Support Vectors).
    </>,
  ],
};

export default function DualityKktLesson() {
  return <CompleteLesson data={data} />;
}
