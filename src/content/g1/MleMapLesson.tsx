"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Slider } from "@/components/lab/LabShell";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  bernoulliMap,
  bernoulliMle,
  betaPdf,
  betaPosteriorPdf,
  scaledBernoulliLikelihood,
} from "@/lib/ml/g1";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  mle: {
    label: "Ước lượng Hợp lý Cực đại θ_MLE",
    desc: "Đỉnh của đường cong Likelihood — chỉ tin tuyệt đối vào tỷ lệ mẫu k/N quan sát được.",
    live: "mle",
    color: CORAL,
  },
  map: {
    label: "Ước lượng Hậu nghiệm Cực đại θ_MAP",
    desc: "Đỉnh của đường cong Posterior — dung hòa giữa dữ liệu thực tế và niềm tin tiên nghiệm Beta(α, β).",
    live: "map",
    color: ACCENT,
  },
  N: {
    label: "Tổng số lần tung N",
    desc: "Kích thước mẫu quan sát được; khi N càng lớn, đường cong Posterior càng nhọn và θ_MAP càng tiến sát θ_MLE.",
    live: "N",
    color: INK,
  },
  k: {
    label: "Số lần mặt Ngửa k",
    desc: "Số biến cố thành công (xᵢ = 1) đếm được trong N phép thử Bernoulli độc lập.",
    live: "k",
    color: GREEN,
  },
  ll: {
    label: "Hàm Log-Likelihood ∑ log p(xᵢ | θ)",
    desc: "Tổng log xác suất sinh ra dữ liệu; biến phép nhân N số nhỏ thành phép cộng dễ lấy đạo hàm.",
    live: "likPeak",
    color: CORAL,
  },
  lprior: {
    label: "Log Tiên nghiệm log p(θ)",
    desc: "Đóng vai trò hệt như số hạng điều chuẩn (Regularization) kìm hãm mô hình không quá khớp khi N nhỏ!",
    live: "priorMode",
    color: PURPLE,
  },
  alpha: {
    label: "Siêu tham số α (Beta Prior)",
    desc: "Đóng góp (α − 1) lần Ngửa giả định (pseudo-counts) trước khi tung đồng xu thật.",
    live: "alpha",
    color: PURPLE,
  },
  beta: {
    label: "Siêu tham số β (Beta Prior)",
    desc: "Đóng góp (β − 1) lần Sấp giả định (pseudo-counts) trước khi tung đồng xu thật.",
    live: "beta",
    color: AMBER,
  },
};

/* ---------------- Beta–Binomial Coin Lab ---------------- */

const W = 540;
const H = 390;
const PAD_L = 44;
const PAD_R = 22;
const PAD_T = 32;
const PAD_B = 42;

function MleMapLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  // Start with an evocative small-sample scenario: 3 Heads in 3 tosses!
  // MLE naively claims 100% Heads, while Beta(4, 4) prior pulls MAP to 66.7%.
  const [k, setK] = useState<number>(3);
  const [N, setN] = useState<number>(3);
  const [alpha, setAlpha] = useState<number>(4);
  const [beta, setBeta] = useState<number>(4);
  const [trueBias, setTrueBias] = useState<number>(0.7);
  const [history, setHistory] = useState<("H" | "T")[]>(["H", "H", "H"]);
  const rngStep = useRef<number>(101);

  const thetaMle = useMemo(() => bernoulliMle(k, N), [k, N]);
  const thetaMap = useMemo(() => bernoulliMap(k, N, alpha, beta), [k, N, alpha, beta]);
  const postMean = (k + alpha) / (N + alpha + beta);
  const priorMode = useMemo(() => bernoulliMap(0, 0, alpha, beta), [alpha, beta]);

  useEffect(() => {
    store.setValues({
      k: String(k),
      N: String(N),
      alpha: fmt(alpha, 1),
      beta: fmt(beta, 1),
      mle: Number.isFinite(thetaMle) ? fmt(thetaMle, 3) : "Chưa xác định (N=0)",
      map: fmt(thetaMap, 3),
      priorMode: fmt(priorMode, 3),
      likPeak: N > 0 ? `k/N = ${k}/${N}` : "Phẳng (N=0)",
    });
  });

  const addHead = () => {
    setK((v) => v + 1);
    setN((v) => v + 1);
    setHistory((h) => [...h.slice(-23), "H"]);
  };

  const addTail = () => {
    setN((v) => v + 1);
    setHistory((h) => [...h.slice(-23), "T"]);
  };

  const tossTenRandom = () => {
    const rand = mulberry32(rngStep.current++);
    let heads = 0;
    const batch: ("H" | "T")[] = [];
    for (let i = 0; i < 10; i++) {
      const isH = rand() < trueBias;
      if (isH) heads++;
      batch.push(isH ? "H" : "T");
    }
    setK((v) => v + heads);
    setN((v) => v + 10);
    setHistory((h) => [...h, ...batch].slice(-24));
  };

  const resetZero = () => {
    setK(0);
    setN(0);
    setHistory([]);
  };

  // Sample curves on θ ∈ [0, 1] avoiding exact 0/1 singularities if α,β=1 boundary
  const curves = useMemo(() => {
    const M = 200;
    const thetas = Array.from({ length: M + 1 }, (_, i) => clamp(i / M, 0.001, 0.999));
    thetas[0] = 0.0005;
    thetas[M] = 0.9995;

    const priorVals = thetas.map((t) => betaPdf(t, alpha, beta));
    const likVals = thetas.map((t) => scaledBernoulliLikelihood(t, k, N));
    const postVals = thetas.map((t) => betaPosteriorPdf(t, k, N, alpha, beta));

    const maxDensity = Math.max(
      2.5,
      ...priorVals.filter(Number.isFinite),
      ...likVals.filter(Number.isFinite),
      ...postVals.filter(Number.isFinite),
    );
    const yMax = Math.min(22, maxDensity * 1.12);

    return { thetas, priorVals, likVals, postVals, yMax };
  }, [k, N, alpha, beta]);

  const sx = (theta: number) => PAD_L + theta * (W - PAD_L - PAD_R);
  const sy = (dens: number) =>
    H - PAD_B - (clamp(dens, 0, curves.yMax) / curves.yMax) * (H - PAD_T - PAD_B);

  const buildPath = (ys: number[]) =>
    curves.thetas
      .map((t, i) => `${i === 0 ? "M" : "L"}${sx(t).toFixed(1)},${sy(ys[i]).toFixed(1)}`)
      .join(" ");

  const priorPath = buildPath(curves.priorVals);
  const likPath = buildPath(curves.likVals);
  const postPath = buildPath(curves.postVals);
  const postFillPath = `${postPath} L${sx(0.9995).toFixed(1)},${(H - PAD_B).toFixed(1)} L${sx(0.0005).toFixed(1)},${(H - PAD_B).toFixed(1)} Z`;

  const hiPrior = active === "lprior" || active === "alpha" || active === "beta";
  const hiLik = active === "mle" || active === "ll";
  const hiPost = active === "map";

  const yTicks = [0, Math.round((curves.yMax / 2) * 10) / 10, Math.round(curves.yMax * 10) / 10];

  return (
    <LabShell
      title="Ước lượng Đồng xu Beta–Binomial: Prior · Likelihood · Posterior"
      badge={
        <span className="rounded-full bg-accent-soft px-2.5 py-0.5 font-mono text-[11px] font-semibold text-accent">
          |θ_MAP − θ_MLE| = {Number.isFinite(thetaMle) ? fmt(Math.abs(thetaMap - thetaMle), 3) : "—"}
        </span>
      }
      hint="Tung thêm đồng xu để xem đường Posterior (Xanh) hẹp lại và kéo θ_MAP hội tụ dần về θ_MLE"
      toolbar={
        <>
          <LabButton variant="primary" onClick={addHead}>
            +1 Ngửa
          </LabButton>
          <LabButton onClick={addTail}>+1 Sấp</LabButton>
          <LabButton onClick={tossTenRandom} title={`Tung 10 lần với xác suất Ngửa ẩn p = ${trueBias.toFixed(2)}`}>
            +10 Tung ngẫu nhiên
          </LabButton>
          <LabButton onClick={resetZero}>↺ Đặt lại</LabButton>
        </>
      }
      controls={
        <>
          <div className="rounded-xl border border-line bg-paper/70 px-3 py-2 text-center text-xs text-ink-2">
            <Tex>{`\\text{Posterior} = \\operatorname{Beta}(\\theta;\\, ${fmt(alpha + k, 1)},\\, ${fmt(beta + N - k, 1)})`}</Tex>
            <p className="mt-1 text-[11.5px] leading-snug text-muted">
              Khi α = β = 1, tiên nghiệm Beta(1, 1) phẳng đều nên θ_MAP trùng khít tuyệt đối với θ_MLE!
            </p>
          </div>

          <Slider
            label="Tiên nghiệm Ngửa giả"
            tex="\alpha"
            tok="alpha"
            value={alpha}
            min={1}
            max={15}
            step={0.5}
            format={(v) => v.toFixed(1)}
            onChange={setAlpha}
          />
          <Slider
            label="Tiên nghiệm Sấp giả"
            tex="\beta"
            tok="beta"
            value={beta}
            min={1}
            max={15}
            step={0.5}
            format={(v) => v.toFixed(1)}
            onChange={setBeta}
          />
          <Slider
            label="Xác suất thật (cho nút +10)"
            tex="\theta_{\text{thật}}"
            value={trueBias}
            min={0.1}
            max={0.9}
            step={0.05}
            format={(v) => v.toFixed(2)}
            onChange={setTrueBias}
          />

          {/* Recent coin chips */}
          <div className="rounded-xl border border-line bg-paper/70 px-2.5 py-2">
            <div className="mb-1 flex items-center justify-between font-mono text-[10.5px] text-muted">
              <span>Chuỗi tung gần nhất</span>
              <span>
                {k} Ngửa / {N - k} Sấp
              </span>
            </div>
            <div className="flex min-h-[22px] flex-wrap gap-1">
              {history.length === 0 ? (
                <span className="text-[11px] text-muted">Chưa có mẫu dữ liệu nào (N = 0)</span>
              ) : (
                history.map((c, idx) => (
                  <span
                    key={idx}
                    className={`grid h-5 w-5 place-items-center rounded-full font-mono text-[10px] font-bold ${
                      c === "H" ? "bg-green/20 text-green" : "bg-paper-2 text-muted"
                    }`}
                  >
                    {c === "H" ? "N" : "S"}
                  </span>
                ))
              )}
            </div>
          </div>
        </>
      }
      stats={[
        { label: "Dữ liệu (k / N)", value: `${k} / ${N}`, tok: "N" },
        {
          label: "θ_MLE = k / N",
          value: Number.isFinite(thetaMle) ? fmt(thetaMle, 3) : "— (N=0)",
          tok: "mle",
          color: CORAL,
        },
        {
          label: "θ_MAP (đỉnh Hậu nghiệm)",
          value: fmt(thetaMap, 3),
          tok: "map",
          color: ACCENT,
        },
        {
          label: "E[θ | D] (trung bình Bayes)",
          value: fmt(postMean, 3),
          color: GREEN,
        },
        {
          label: "Đỉnh Tiên nghiệm Prior",
          value: alpha === 1 && beta === 1 ? "Phẳng [0,1]" : fmt(priorMode, 3),
          tok: "lprior",
          color: PURPLE,
        },
      ]}
    >
      <svg viewBox={`0 0 ${W} ${H}`} className="block w-full select-none">
        {/* Horizontal grid lines */}
        {yTicks.map((yt, idx) => (
          <g key={idx}>
            <line x1={PAD_L} y1={sy(yt)} x2={W - PAD_R} y2={sy(yt)} stroke="var(--line)" strokeWidth={0.8} />
            <text x={PAD_L - 8} y={sy(yt) + 3.5} textAnchor="end" className="fill-muted font-mono text-[10px]">
              {yt.toFixed(1)}
            </text>
          </g>
        ))}

        {/* X axis ticks θ ∈ [0, 1] */}
        {[0, 0.25, 0.5, 0.75, 1].map((xt) => (
          <g key={xt}>
            <line x1={sx(xt)} y1={H - PAD_B} x2={sx(xt)} y2={H - PAD_B + 5} stroke="var(--muted)" />
            <text x={sx(xt)} y={H - PAD_B + 18} textAnchor="middle" className="fill-muted font-mono text-[10px]">
              {xt.toFixed(2)}
            </text>
          </g>
        ))}
        <text x={(PAD_L + W - PAD_R) / 2} y={H - 6} textAnchor="middle" className="fill-ink-2 font-mono text-[11px]">
          Tham số xác suất mặt Ngửa θ ∈ [0, 1]
        </text>

        {/* Shaded Posterior Fill */}
        <path d={postFillPath} fill="var(--accent)" fillOpacity={hiPost ? 0.2 : 0.1} />

        {/* Prior Curve p(θ) */}
        <path
          d={priorPath}
          fill="none"
          stroke="var(--purple)"
          strokeWidth={hiPrior ? 3 : 1.8}
          strokeDasharray="6 4"
          opacity={0.9}
        />

        {/* Scaled Likelihood Curve L(θ) */}
        <path
          d={likPath}
          fill="none"
          stroke="var(--coral)"
          strokeWidth={hiLik ? 3 : 1.9}
          strokeDasharray="3 3"
          opacity={N === 0 ? 0.45 : 0.92}
        />

        {/* Posterior Curve p(θ | D) */}
        <path
          d={postPath}
          fill="none"
          stroke="var(--accent)"
          strokeWidth={hiPost ? 3.6 : 2.6}
          strokeLinejoin="round"
        />

        {/* Vertical Line for θ_MLE */}
        {Number.isFinite(thetaMle) && (
          <g>
            <line
              x1={sx(thetaMle)}
              y1={PAD_T + 8}
              x2={sx(thetaMle)}
              y2={H - PAD_B}
              stroke="var(--coral)"
              strokeWidth={hiLik ? 2.6 : 1.7}
              strokeDasharray="4 3"
            />
            <circle cx={sx(thetaMle)} cy={H - PAD_B} r={4.5} fill="var(--coral)" />
            <text
              x={clamp(sx(thetaMle), PAD_L + 36, W - PAD_R - 36)}
              y={PAD_T + 4}
              textAnchor="middle"
              className="fill-coral font-mono text-[10.5px] font-bold"
            >
              MLE={fmt(thetaMle, 2)}
            </text>
          </g>
        )}

        {/* Vertical Line for θ_MAP */}
        <g>
          <line
            x1={sx(thetaMap)}
            y1={PAD_T + 20}
            x2={sx(thetaMap)}
            y2={H - PAD_B}
            stroke="var(--accent)"
            strokeWidth={hiPost ? 2.8 : 2}
          />
          <circle cx={sx(thetaMap)} cy={H - PAD_B} r={5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={1.5} />
          <text
            x={clamp(sx(thetaMap), PAD_L + 38, W - PAD_R - 38)}
            y={PAD_T + 18}
            textAnchor="middle"
            className="fill-accent font-mono text-[10.5px] font-bold"
          >
            MAP={fmt(thetaMap, 2)}
          </text>
        </g>

        {/* Legend box */}
        <g transform={`translate(${PAD_L + 10}, ${PAD_T + 26})`}>
          <rect x={0} y={0} width={154} height={60} rx={10} fill="var(--surface)" stroke="var(--line)" opacity={0.92} />
          <line x1={10} y1={15} x2={28} y2={15} stroke="var(--purple)" strokeWidth={2} strokeDasharray="4 3" />
          <text x={34} y={18.5} className="fill-ink-2 font-mono text-[10px]">Prior Beta(α, β)</text>

          <line x1={10} y1={32} x2={28} y2={32} stroke="var(--coral)" strokeWidth={2} strokeDasharray="2 2" />
          <text x={34} y={35.5} className="fill-ink-2 font-mono text-[10px]">Likelihood L(θ)</text>

          <line x1={10} y1={49} x2={28} y2={49} stroke="var(--accent)" strokeWidth={2.5} />
          <text x={34} y={52.5} className="fill-ink-2 font-mono text-[10px]">Posterior p(θ | D)</text>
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
        Ở bài Xác suất, ta giả sử <em>đã biết tham số</em> (ví dụ đồng xu có xác suất ngửa <Tex>{"\\theta = 0.65"}</Tex>)
        rồi tính khả năng xuất hiện dữ liệu. Nhưng bài toán cốt lõi của <strong>Machine Learning</strong> lại đi theo
        chiều ngược lại: ta chỉ nhìn thấy tập dữ liệu <Tex>{"\\mathcal{D} = \\{x_1, \\dots, x_N\\}"}</Tex> và phải{" "}
        <strong>ước lượng ngược ra bộ tham số <Tex>{"\\theta"}</Tex></strong> hợp lý nhất đã sinh ra chúng!
      </P>
      <P>
        Chương cuối Phần I trong <em>Machine Learning cơ bản</em> giới thiệu hai triết lý ước lượng kinh điển đứng đằng
        sau gần như mọi hàm mất mát hiện đại: <strong>MLE (Maximum Likelihood Estimation)</strong> — hoàn toàn để dữ liệu
        lên tiếng, và <strong>MAP (Maximum A Posteriori)</strong> — kết hợp dữ liệu với kiến thức tiên nghiệm để chống
        quá khớp khi ít mẫu!
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Mẹo lấy Logarit (Log-Likelihood Trick)",
      tex: "\\arg\\max_{\\theta} \\prod_{i=1}^N p(x_i\\mid\\theta) = \\arg\\max_{\\theta} \\sum_{i=1}^N \\log p(x_i\\mid\\theta)",
      body: "Vì hàm ln(u) đồng biến thực sự trên (0, +∞), cực đại hóa f(θ) và ln f(θ) cho cùng một nghiệm θ*! Lấy log vừa biến tích thành tổng dễ tính đạo hàm, vừa triệt tiêu lỗi tràn số dưới.",
    },
    {
      title: "Tiên nghiệm Liên hợp (Conjugate Prior)",
      tex: "p(\\theta) = \\operatorname{Beta}(\\alpha,\\beta) \\xrightarrow{+k\\text{ ngửa},\\, (N-k)\\text{ sấp}} p(\\theta\\mid\\mathcal{D}) = \\operatorname{Beta}(\\alpha+k,\\, \\beta+N-k)",
      body: "Khi Prior và Posterior thuộc cùng một họ phân phối xác suất, phép cập nhật Bayes rút gọn thành phép cộng đại số siêu tham số — không cần tính tích phân mẫu số phức tạp!",
    },
    {
      title: "Chiếc cầu nối Vàng: MAP chính là Regularization!",
      tex: "\\min_{\\mathbf{w}}\\big(-\\log p(\\mathcal{D}\\mid\\mathbf{w}) - \\log p(\\mathbf{w})\\big) \\iff \\text{Loss}(\\mathbf{w}) + \\lambda R(\\mathbf{w})",
      body: "Đặt tiên nghiệm Gauss N(0, σ₀²I) lên trọng số w cho đúng hàm phạt Ridge L₂ (‖w‖₂²); còn đặt tiên nghiệm Laplace cho đúng hàm phạt Lasso L₁ (‖w‖₁)!",
    },
    {
      title: "Sự hội tụ Tiệm cận khi Dữ liệu lớn (N → ∞)",
      tex: "\\lim_{N \\to \\infty} \\theta_{\\text{MAP}} = \\lim_{N \\to \\infty} \\frac{k + \\alpha - 1}{N + \\alpha + \\beta - 2} = \\frac{k}{N} = \\theta_{\\text{MLE}}",
      body: "Khi mẫu ít, tiên nghiệm giữ cho mô hình không kết luận vội vã; khi N tăng lên hàng nghìn mẫu, hằng số (α − 1) trở nên không đáng kể và dữ liệu thực tế hoàn toàn dẫn dắt nghiệm.",
    },
  ],
  formulas: [
    {
      title: "Ước lượng Hợp lý Cực đại (Maximum Likelihood Estimation — MLE)",
      caption: "Tìm tham số θ khiến tập dữ liệu đã quan sát được trở nên hợp lý (có khả năng xảy ra cao) nhất",
      tex: "\\tok{mle}{\\theta_{\\text{MLE}}} = \\arg\\max_{\\theta} \\prod_{i=1}^{\\tok{N}{N}} p(x_i \\mid \\theta) = \\arg\\max_{\\theta} \\sum_{i=1}^{\\tok{N}{N}} \\tok{ll}{\\log p(x_i \\mid \\theta)}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao lại viết xác suất dưới dạng tích <Tex>{"\\prod_{i=1}^N p(x_i \\mid \\theta)"}</Tex>? Giả định ẩn
              đằng sau dấu tích này là gì?
            </>
          ),
          answer: (
            <>
              Đó chính là giả định <strong>i.i.d. (độc lập và cùng phân phối — independent and identically distributed)</strong>{" "}
              khi biết <Tex>{"\\theta"}</Tex>! Nhờ các lần lấy mẫu độc lập có điều kiện với nhau, xác suất đồng thời sinh
              ra cả tập dữ liệu <Tex>{"p(x_1, \\dots, x_N \\mid \\theta)"}</Tex> mới tách được thành tích của{" "}
              <Tex>{"N"}</Tex> mật độ riêng lẻ.
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao trong thực tế học sâu (Deep Learning), ta không cực đại hóa Log-Likelihood mà lại đi{" "}
              <strong>cực tiểu hóa Negative Log-Likelihood (NLL)</strong>?
            </>
          ),
          answer: (
            <>
              Chỉ đơn giản là đổi dấu <Tex>{"\\max \\ell(\\theta) \\iff \\min -\\ell(\\theta)"}</Tex> để thống nhất với
              quy ước <em>“hạ đồi hàm mất mát” (Gradient Descent)</em>! Hàm <strong>Binary Cross-Entropy</strong> trong
              Logistic Regression và <strong>Categorical Cross-Entropy</strong> trong mạng phân loại ảnh thực chất 100%
              chính là hàm Negative Log-Likelihood!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Chứng minh MLE của đồng xu Bernoulli từ gốc đạo hàm",
          scenario: (
            <>
              Tung đồng xu <Tex>{"N = 10"}</Tex> lần thu được <Tex>{"k = 7"}</Tex> lần Ngửa (<Tex>{"x_i = 1"}</Tex>) và{" "}
              <Tex>{"3"}</Tex> lần Sấp (<Tex>{"x_i = 0"}</Tex>). Tìm <Tex>{"\\theta_{\\text{MLE}}"}</Tex> bằng giải tích.
            </>
          ),
          steps: [
            <>Viết hàm hợp lý cho từng mẫu <Tex>{"p(x_i\\mid\\theta) = \\theta^{x_i}(1-\\theta)^{1-x_i}"}</Tex>, suy ra tổng log-likelihood: <Tex>{"\\ell(\\theta) = k\\ln\\theta + (N-k)\\ln(1-\\theta)"}</Tex>.</>,
            <>Lấy đạo hàm theo <Tex>{"\\theta"}</Tex> và cho bằng 0: <Tex>{"\\frac{d\\ell}{d\\theta} = \\frac{k}{\\theta} - \\frac{N-k}{1-\\theta} = 0 \\iff k(1-\\theta) = (N-k)\\theta"}</Tex>.</>,
            <>Rút gọn: <Tex>{"k = N\\theta \\implies \\theta_{\\text{MLE}} = \\frac{k}{N} = \\frac{7}{10} = 0.7"}</Tex>.</>,
          ],
          result: (
            <>
              <Tex>{"\\theta_{\\text{MLE}} = 0.7"}</Tex> — công thức tỷ lệ tần suất quen thuộc hóa ra là nghiệm cực đại của Log-Likelihood!
            </>
          ),
        },
        {
          title: "Bẫy kinh điển của MLE khi cỡ mẫu quá nhỏ!",
          scenario: (
            <>
              Bạn rút một đồng xu bình thường từ trong túi ra và mới tung thử đúng <Tex>{"N = 3"}</Tex> lần, tình cờ cả 3
              lần đều ra mặt Ngửa (<Tex>{"k = 3"}</Tex>). Hỏi <Tex>{"\\theta_{\\text{MLE}}"}</Tex> kết luận điều gì?
            </>
          ),
          steps: [
            <>Áp dụng công thức: <Tex>{"\\theta_{\\text{MLE}} = \\frac{3}{3} = 1.0"}</Tex>.</>,
            <>Điều này đồng nghĩa mô hình dự đoán xác suất ra mặt Sấp ở lần thứ 4 là <Tex>{"1 - \\theta_{\\text{MLE}} = 0\\%"}</Tex> (tuyệt đối không thể xảy ra!).</>,
          ],
          result: (
            <>
              MLE bị <strong>quá khớp dữ liệu nhỏ (Overfitting)</strong> nghiêm trọng — đây là động lực trực tiếp sinh ra ước lượng MAP!
            </>
          ),
        },
      ],
    },
    {
      title: "Ước lượng Hậu nghiệm Cực đại (Maximum A Posteriori — MAP)",
      caption: "Thêm thành phần log p(θ) để ghìm nghiệm về vùng hợp lý khi dữ liệu còn ít",
      tex: "\\tok{map}{\\theta_{\\text{MAP}}} = \\arg\\max_{\\theta} p(\\theta \\mid \\mathcal{D}) = \\arg\\max_{\\theta}\\Big(\\sum_{i=1}^{\\tok{N}{N}} \\tok{ll}{\\log p(x_i \\mid \\theta)} + \\tok{lprior}{\\log p(\\theta)}\\Big)",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao trong công thức <Tex>{"\\theta_{\\text{MAP}}"}</Tex>, mẫu số <Tex>{"p(\\mathcal{D})"}</Tex> của định
              lý Bayes lại biến mất hoàn toàn?
            </>
          ),
          answer: (
            <>
              Theo định lý Bayes: <Tex>{"p(\\theta \\mid \\mathcal{D}) = \\frac{p(\\mathcal{D}\\mid\\theta)p(\\theta)}{p(\\mathcal{D})}"}</Tex>.
              Khi lấy <Tex>{"\\log"}</Tex> ta được <Tex>{"\\log p(\\mathcal{D}\\mid\\theta) + \\log p(\\theta) - \\log p(\\mathcal{D})"}</Tex>.
              Vì <Tex>{"\\log p(\\mathcal{D})"}</Tex> là một hằng số <strong>không chứa biến <Tex>{"\\theta"}</Tex></strong>,
              đạo hàm của nó theo <Tex>{"\\theta"}</Tex> bằng <Tex>{"0"}</Tex> — ta bỏ nó đi mà không làm thay đổi vị trí
              đỉnh cực đại <Tex>{"\\theta_{\\text{MAP}}"}</Tex>!
            </>
          ),
        },
        {
          question: (
            <>
              Sự khác biệt giữa <strong>ước lượng điểm MAP</strong> và <strong>Suy diễn Bayes đầy đủ (Full Bayesian)</strong>{" "}
              là gì?
            </>
          ),
          answer: (
            <>
              MAP vẫn rút gọn cả phân phối hậu nghiệm thành <em>một con số duy nhất</em> (đỉnh cao nhất — mode của đường
              cong Posterior). Trong khi đó, Full Bayesian giữ lại <strong>toàn bộ đường cong Posterior</strong> và lấy
              tích phân kỳ vọng <Tex>{"\\mathbb{E}[\\theta \\mid \\mathcal{D}] = \\frac{k+\\alpha}{N+\\alpha+\\beta}"}</Tex>{" "}
              khi dự đoán — rất hữu ích khi Posterior lệch hoặc có 2 đỉnh!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Từ MAP với Tiên nghiệm Gauss suy ra chuẩn xác Ridge Regression!",
          scenario: (
            <>
              Giả sử <Tex>{"y_i = \\mathbf{x}_i^T\\mathbf{w} + \\epsilon_i"}</Tex> với nhiễu{" "}
              <Tex>{"\\epsilon_i \\sim \\mathcal{N}(0, \\sigma^2)"}</Tex> và ta đặt tiên nghiệm trọng số{" "}
              <Tex>{"\\mathbf{w} \\sim \\mathcal{N}(\\mathbf{0}, \\sigma_0^2\\mathbf{I})"}</Tex>. Viết bài toán tối ưu MAP.
            </>
          ),
          steps: [
            <>Log-likelihood: <Tex>{"\\log p(\\mathbf{y}\\mid\\mathbf{X},\\mathbf{w}) = -\\frac{1}{2\\sigma^2}\\|\\mathbf{y} - \\mathbf{X}\\mathbf{w}\\|_2^2 + \\text{const}"}</Tex>.</>,
            <>Log-prior: <Tex>{"\\log p(\\mathbf{w}) = -\\frac{1}{2\\sigma_0^2}\\|\\mathbf{w}\\|_2^2 + \\text{const}"}</Tex>.</>,
            <>Đổi dấu thành bài toán <Tex>{"\\min"}</Tex> và nhân với <Tex>{"\\sigma^2"}</Tex>: <Tex>{"\\min_{\\mathbf{w}} \\frac{1}{2}\\|\\mathbf{y} - \\mathbf{X}\\mathbf{w}\\|_2^2 + \\frac{\\sigma^2}{2\\sigma_0^2}\\|\\mathbf{w}\\|_2^2"}</Tex>.</>,
          ],
          result: (
            <>
              Đặt <Tex>{"\\lambda = \\sigma^2 / \\sigma_0^2"}</Tex>: <strong>Ridge Regression chính là ước lượng MAP</strong> với tiên nghiệm trọng số chuẩn Gauss quanh 0!
            </>
          ),
        },
        {
          title: "Khi nào MAP suy biến về đúng MLE?",
          scenario: (
            <>
              Xét bài toán ước lượng <Tex>{"\\theta \\in [0, 1]"}</Tex> khi người nghiên cứu hoàn toàn không có thông tin
              gì trước, nên chọn tiên nghiệm đều <Tex>{"p(\\theta) = \\operatorname{Beta}(1, 1) = 1"}</Tex> trên{" "}
              <Tex>{"[0, 1]"}</Tex>.
            </>
          ),
          steps: [
            <>Vì <Tex>{"p(\\theta) = 1"}</Tex> mọi nơi trên <Tex>{"[0, 1]"}</Tex>, nên <Tex>{"\\log p(\\theta) = \\log 1 = 0"}</Tex>.</>,
            <>Biểu thức mục tiêu MAP trở thành <Tex>{"\\sum_{i=1}^N \\log p(x_i\\mid\\theta) + 0"}</Tex> — trùng khít công thức MLE!</>,
          ],
          result: (
            <>
              <strong>MLE là trường hợp riêng của MAP</strong> khi phân phối tiên nghiệm phẳng đều (Uniform Prior)!
            </>
          ),
        },
      ],
    },
    {
      title: "Nghiệm Đóng Bernoulli–Beta & Ý nghĩa Đếm Giả (Pseudo-counts)",
      caption: "Thử kéo α = β = 4 khi k = 3, N = 3 trong Lab để thấy hiệu ứng cộng thêm mẫu ảo",
      tex: "\\tok{mle}{\\theta_{\\text{MLE}}} = \\frac{\\tok{k}{k}}{\\tok{N}{N}}, \\qquad \\tok{map}{\\theta_{\\text{MAP}}} = \\frac{\\tok{k}{k} + \\tok{alpha}{\\alpha} - 1}{\\tok{N}{N} + \\tok{alpha}{\\alpha} + \\tok{beta}{\\beta} - 2}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao các đại lượng <Tex>{"(\\alpha - 1)"}</Tex> và <Tex>{"(\\beta - 1)"}</Tex> lại được gọi bằng cái tên
              trực giác tuyệt hay là <strong>số lần đếm giả (pseudo-counts / mẫu ảo)</strong>?
            </>
          ),
          answer: (
            <>
              Nhìn thẳng vào phân số <Tex>{"\\frac{k + (\\alpha - 1)}{N + (\\alpha - 1) + (\\beta - 1)}"}</Tex>: chọn tiên
              nghiệm <Tex>{"\\operatorname{Beta}(4, 4)"}</Tex> có tác dụng toán học <strong>giống hệt</strong> như việc
              trước khi làm thí nghiệm thật, bạn đã âm thầm “ứng trước” vào sổ ghi chép <Tex>{"4 - 1 = 3"}</Tex> lần Ngửa
              và <Tex>{"4 - 1 = 3"}</Tex> lần Sấp! Nhờ 6 lần tung “vốn liếng” cân bằng đó, dù tung thật 3 lần đầu toàn
              Ngửa thì kết quả cũng chỉ lên <Tex>{"(3+3)/(3+6) = 6/9 \\approx 66.7\\%"}</Tex> chứ không bị vọt lên 100%!
            </>
          ),
        },
        {
          question: (
            <>
              Chuyện gì xảy ra với công thức <Tex>{"\\frac{k+\\alpha-1}{N+\\alpha+\\beta-2}"}</Tex> nếu người dùng chọn{" "}
              <Tex>{"\\alpha < 1"}</Tex> hoặc <Tex>{"\\beta < 1"}</Tex>?
            </>
          ),
          answer: (
            <>
              Khi <Tex>{"\\alpha, \\beta < 1"}</Tex> (ví dụ tiên nghiệm chữ U Jeffreys <Tex>{"\\operatorname{Beta}(0.5, 0.5)"}</Tex>{" "}
              tin rằng đồng xu bị gian lận mạnh về 1 trong 2 mặt), mật độ tiến tới <Tex>{"+\\infty"}</Tex> ở hai biên{" "}
              <Tex>{"\\theta = 0"}</Tex> và <Tex>{"\\theta = 1"}</Tex>! Khi <Tex>{"k = 0"}</Tex> thì{" "}
              <Tex>{"k + \\alpha - 1 < 0"}</Tex>, đạo hàm không đổi dấu trong <Tex>{"(0, 1)"}</Tex> nên cực đại nằm ngay
              trên biên <Tex>{"\\theta_{\\text{MAP}} = 0"}</Tex> (hoặc <Tex>{"1"}</Tex>) — do đó trong lập trình phải kiểm
              tra dấu tử số và kẹp biên <Tex>{"[0, 1]"}</Tex>.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Giải bài toán 3 lần Ngửa liên tiếp với tiên nghiệm Beta(4, 4)",
          scenario: (
            <>
              Tung 1 đồng xu <Tex>{"N = 3"}</Tex> lần thấy cả <Tex>{"k = 3"}</Tex> lần Ngửa. So sánh{" "}
              <Tex>{"\\theta_{\\text{MLE}}"}</Tex>, <Tex>{"\\theta_{\\text{MAP}}"}</Tex> và trung bình hậu nghiệm{" "}
              <Tex>{"\\mathbb{E}[\\theta\\mid\\mathcal{D}]"}</Tex> dưới tiên nghiệm <Tex>{"\\operatorname{Beta}(4, 4)"}</Tex>.
            </>
          ),
          steps: [
            <>MLE: <Tex>{"\\theta_{\\text{MLE}} = \\frac{3}{3} = 1.000"}</Tex>.</>,
            <>MAP: <Tex>{"\\theta_{\\text{MAP}} = \\frac{3 + 4 - 1}{3 + 4 + 4 - 2} = \\frac{6}{9} \\approx 0.667"}</Tex>.</>,
            <>Kỳ vọng hậu nghiệm (Laplace rule): <Tex>{"\\mathbb{E}[\\theta\\mid\\mathcal{D}] = \\frac{3 + 4}{3 + 4 + 4} = \\frac{7}{11} \\approx 0.636"}</Tex>.</>,
          ],
          result: (
            <>
              Tiên nghiệm kéo ước lượng quá khích <Tex>{"1.000"}</Tex> về mức điềm tĩnh hợp lý <strong>0.667</strong>!
            </>
          ),
        },
        {
          title: "Kiểm chứng sự hội tụ khi tăng mẫu gấp 100 lần (N = 300, k = 210)",
          scenario: (
            <>
              Vẫn tiên nghiệm <Tex>{"\\operatorname{Beta}(4, 4)"}</Tex>, nhưng nay ta kiên nhẫn tung tiếp tới{" "}
              <Tex>{"N = 300"}</Tex> lần và thu được <Tex>{"k = 210"}</Tex> lần Ngửa.
            </>
          ),
          steps: [
            <>MLE: <Tex>{"\\theta_{\\text{MLE}} = \\frac{210}{300} = 0.7000"}</Tex>.</>,
            <>MAP: <Tex>{"\\theta_{\\text{MAP}} = \\frac{210 + 3}{300 + 6} = \\frac{213}{306} \\approx 0.6961"}</Tex>.</>,
          ],
          result: (
            <>
              Chênh lệch giữa MAP và MLE thu hẹp từ <Tex>{"0.333"}</Tex> xuống chỉ còn <strong>0.0039</strong> — bằng chứng thực nghiệm đã lên tiếng quyết định!
            </>
          ),
        },
      ],
    },
  ],
  lab: <MleMapLab />,
  experiments: [
    <>Ở trạng thái mở đầu (<Tex>{"k=3, N=3,\\; \\alpha=\\beta=4"}</Tex>), quan sát vạch <Tex>{"\\text{MLE} = 1.00"}</Tex> dính sát mép phải, trong khi đỉnh đường cong xanh <Tex>{"\\text{MAP} = 0.67"}</Tex> nằm cân bằng giữa Prior (tím) và Likelihood (cam).</>,
    <>Kéo cả hai thanh trượt về <Tex>{"\\alpha = 1,\\; \\beta = 1"}</Tex>: đường Prior tím biến thành đường thẳng nằm ngang ở độ cao <Tex>{"1.0"}</Tex>, và vạch <Tex>{"\\text{MAP}"}</Tex> nhảy chập khít lên vạch <Tex>{"\\text{MLE}"}</Tex>!</>,
    <>Đặt lại <Tex>{"\\alpha = \\beta = 8"}</Tex> (niềm tin rất mạnh đồng xu cân bằng) rồi bấm liên tục <strong>+10 Tung ngẫu nhiên</strong> 5–6 lần: xem đường Posterior cao vút nhọn hoắt lên và từ từ dịch sang <Tex>{"\\theta_{\\text{thật}} = 0.70"}</Tex>.</>,
    <>Bấm <strong>↺ Đặt lại</strong> về <Tex>{"N = 0"}</Tex>: trong khi <Tex>{"\\theta_{\\text{MLE}} = 0/0"}</Tex> hoàn toàn tê liệt không xác định, <Tex>{"\\theta_{\\text{MAP}}"}</Tex> vẫn cho dự đoán an toàn ngay từ tiên nghiệm!</>,
  ],
  applications: [
    {
      field: "NLP & Naive Bayes",
      title: "Làm trơn Laplace / Lidstone (Additive Smoothing)",
      formulaLink: "\\hat{\\theta}_{w} = \\frac{\\operatorname{count}(w) + \\alpha}{N + \\alpha |V|}",
      description: "Ngăn một từ vựng mới chưa từng gặp trong tập train làm sập tích xác suất về 0 — tương đương chính xác ước lượng hậu nghiệm với tiên nghiệm Dirichlet đối xứng!",
    },
    {
      field: "Huấn luyện Mạng Sâu",
      title: "Weight Decay trong AdamW / SGD",
      formulaLink: "\\mathbf{w}_{t+1} = (1 - \\eta\\lambda)\\mathbf{w}_t - \\eta\\nabla \\mathcal{L}(\\mathbf{w}_t)",
      description: "Hệ số suy giảm trọng số Weight Decay trong mọi mô hình Transformer/LLM chính là lực kéo tiên nghiệm Gauss MAP ngăn trọng số phình to vô hạn.",
    },
    {
      field: "Thương mại điện tử & IMDb",
      title: "Xếp hạng Sao kiểu Bayes (Bayesian Average Rating)",
      formulaLink: "R_{\\text{Bayes}} = \\frac{v\\cdot R + m\\cdot C}{v + m}",
      description: "Giúp sàn TMĐT và Top 250 IMDb không xếp một quán mới có 1 đánh giá 5.0 sao lên trên quán uy tín có 2.000 đánh giá 4.8 sao nhờ cộng thêm m đánh giá nền trung bình C!",
    },
  ],
  exercises: [
    {
      title: "Tìm ước lượng MLE cho trung bình μ và phương sai σ² của Phân phối Chuẩn",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\mu_{\\text{MLE}} = \\frac{1}{N}\\sum_{i=1}^N x_i, \\quad \\sigma^2_{\\text{MLE}} = \\frac{1}{N}\\sum_{i=1}^N (x_i - \\mu_{\\text{MLE}})^2",
      sourceNote: "Ví dụ trọng tâm Chương 4 sách Machine Learning cơ bản",
      problem: (
        <>
          Cho <Tex>{"N"}</Tex> mẫu độc lập <Tex>{"x_1, \\dots, x_N \\sim \\mathcal{N}(\\mu, \\sigma^2)"}</Tex> với hàm
          mật độ <Tex>{"p(x\\mid\\mu,\\sigma^2) = \\frac{1}{\\sqrt{2\\pi\\sigma^2}}\\exp\\big(-\\frac{(x-\\mu)^2}{2\\sigma^2}\\big)"}</Tex>.
          Hãy lập hàm log-likelihood <Tex>{"\\ell(\\mu, \\sigma^2)"}</Tex> và giải hệ đạo hàm bằng 0 để tìm{" "}
          <Tex>{"\\mu_{\\text{MLE}}"}</Tex> và <Tex>{"\\sigma^2_{\\text{MLE}}"}</Tex>.
        </>
      ),
      hint: <>Đặt <Tex>{"v = \\sigma^2"}</Tex> làm biến độc lập khi lấy đạo hàm sẽ nhanh và gọn hơn lấy đạo hàm theo <Tex>{"\\sigma"}</Tex>!</>,
      solutionSteps: [
        <>Viết Log-Likelihood: <Tex>{"\\ell(\\mu, v) = \\sum_{i=1}^N \\Big(-\\frac{1}{2}\\ln(2\\pi) - \\frac{1}{2}\\ln v - \\frac{(x_i - \\mu)^2}{2v}\\Big) = -\\frac{N}{2}\\ln(2\\pi v) - \\frac{1}{2v}\\sum_{i=1}^N (x_i - \\mu)^2"}</Tex>.</>,
        <>Đạo hàm theo <Tex>{"\\mu"}</Tex>: <Tex>{"\\frac{\\partial \\ell}{\\partial \\mu} = \\frac{1}{v}\\sum_{i=1}^N (x_i - \\mu) = 0 \\implies \\mu_{\\text{MLE}} = \\frac{1}{N}\\sum_{i=1}^N x_i"}</Tex>.</>,
        <>Thay <Tex>{"\\mu_{\\text{MLE}}"}</Tex> vào và lấy đạo hàm theo <Tex>{"v = \\sigma^2"}</Tex>: <Tex>{"\\frac{\\partial \\ell}{\\partial v} = -\\frac{N}{2v} + \\frac{1}{2v^2}\\sum_{i=1}^N (x_i - \\mu_{\\text{MLE}})^2 = 0"}</Tex>.</>,
        <>Nhân hai vế với <Tex>{"2v^2 / N"}</Tex>: <Tex>{"v_{\\text{MLE}} = \\frac{1}{N}\\sum_{i=1}^N (x_i - \\mu_{\\text{MLE}})^2"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\mu_{\\text{MLE}} = \\bar{x}"}</Tex> và <Tex>{"\\sigma^2_{\\text{MLE}} = \\frac{1}{N}\\sum_{i=1}^N (x_i - \\bar{x})^2"}</Tex> (lưu ý: <Tex>{"\\sigma^2_{\\text{MLE}}"}</Tex> chia cho <Tex>{"N"}</Tex> nên là ước lượng chệch nhẹ khi <Tex>{"N"}</Tex> nhỏ, nhưng tiệm cận không chệch khi <Tex>{"N\\to\\infty"}</Tex>).
        </>
      ),
    },
    {
      title: "Chứng minh Tiên nghiệm Laplace dẫn tới chuẩn L₁ (Lasso Regularization)",
      kind: "Bản chất & Chứng minh",
      formulaTex: "p(w_j) = \\frac{1}{2b}\\exp\\!\\Big(-\\frac{|w_j|}{b}\\Big) \\implies -\\log p(\\mathbf{w}) = \\frac{1}{b}\\|\\mathbf{w}\\|_1 + C",
      sourceNote: "Liên hệ MAP & Sparsity trong sách MLCB",
      problem: (
        <>
          Giả sử các trọng số <Tex>{"w_1, \\dots, w_d"}</Tex> độc lập tiên nghiệm theo phân phối Laplace tâm 0 với tham
          số thang đo <Tex>{"b > 0"}</Tex>: <Tex>{"p(w_j) = \\frac{1}{2b}\\exp(-|w_j|/b)"}</Tex>, còn nhãn{" "}
          <Tex>{"y_i \\mid \\mathbf{x}_i, \\mathbf{w} \\sim \\mathcal{N}(\\mathbf{x}_i^T\\mathbf{w}, \\sigma^2)"}</Tex>.
          Hãy rút ra hàm mục tiêu tối ưu MAP theo <Tex>{"\\mathbf{w}"}</Tex>.
        </>
      ),
      hint: <>Tính <Tex>{"\\log p(\\mathbf{w}) = \\sum_{j=1}^d \\log p(w_j)"}</Tex> và gom các hằng số không phụ thuộc <Tex>{"\\mathbf{w}"}</Tex>.</>,
      solutionSteps: [
        <>Tiên nghiệm đồng thời: <Tex>{"\\log p(\\mathbf{w}) = \\sum_{j=1}^d \\big(-\\ln(2b) - \\frac{|w_j|}{b}\\big) = -\\frac{1}{b}\\sum_{j=1}^d |w_j| - d\\ln(2b) = -\\frac{1}{b}\\|\\mathbf{w}\\|_1 + C_1"}</Tex>.</>,
        <>Log-likelihood nhiễu chuẩn: <Tex>{"\\log p(\\mathbf{y}\\mid\\mathbf{X},\\mathbf{w}) = -\\frac{1}{2\\sigma^2}\\|\\mathbf{y} - \\mathbf{X}\\mathbf{w}\\|_2^2 + C_2"}</Tex>.</>,
        <>Cực đại hóa tổng <Tex>{"\\iff"}</Tex> cực tiểu hóa tổng đổi dấu (nhân với <Tex>{"\\sigma^2"}</Tex>): <Tex>{"\\min_{\\mathbf{w}} \\frac{1}{2}\\|\\mathbf{y} - \\mathbf{X}\\mathbf{w}\\|_2^2 + \\frac{\\sigma^2}{b}\\|\\mathbf{w}\\|_1"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          Với <Tex>{"\\lambda = \\sigma^2 / b"}</Tex>, bài toán MAP trùng khít <strong>Lasso Regression</strong> — đỉnh nhọn của mật độ Laplace tại <Tex>{"w_j = 0"}</Tex> chính là nguồn gốc tạo nghiệm thưa!
        </>
      ),
    },
    {
      title: "Tính toán cụ thể Ước lượng Tỷ lệ Nhấp chuột Quảng cáo (CTR Estimation)",
      kind: "Tính toán",
      formulaTex: "\\theta_{\\text{MAP}} = \\dfrac{k + \\alpha - 1}{N + \\alpha + \\beta - 2}",
      sourceNote: "Bài toán thực tế gợi ý quảng cáo (AdTech)",
      problem: (
        <>
          Trên hệ thống quảng cáo, tỷ lệ click trung bình lịch sử khoảng <Tex>{"10\\%"}</Tex>, kỹ sư mã hóa kiến thức này
          bằng tiên nghiệm <Tex>{"\\operatorname{Beta}(\\alpha = 3,\\; \\beta = 20)"}</Tex>. Một mẫu banner mới vừa hiển
          thị <Tex>{"N = 5"}</Tex> lần và nhận được <Tex>{"k = 2"}</Tex> lượt click. Tính{" "}
          <Tex>{"\\theta_{\\text{MLE}}"}</Tex> và <Tex>{"\\theta_{\\text{MAP}}"}</Tex>.
        </>
      ),
      hint: <>Thay trực tiếp <Tex>{"k=2, N=5, \\alpha=3, \\beta=20"}</Tex> vào hai công thức đóng.</>,
      solutionSteps: [
        <>Ước lượng MLE chỉ nhìn 5 lượt đầu: <Tex>{"\\theta_{\\text{MLE}} = \\frac{2}{5} = 0.40 = 40\\%"}</Tex> (quá lạc quan vì mẫu quá nhỏ).</>,
        <>Đỉnh của riêng tiên nghiệm <Tex>{"\\operatorname{Beta}(3, 20)"}</Tex> là <Tex>{"\\frac{3-1}{3+20-2} = \\frac{2}{21} \\approx 9.52\\%"}</Tex>.</>,
        <>Ước lượng MAP kết hợp cả hai: <Tex>{"\\theta_{\\text{MAP}} = \\frac{2 + 3 - 1}{5 + 3 + 20 - 2} = \\frac{4}{26} = \\frac{2}{13} \\approx 15.38\\%"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\theta_{\\text{MLE}} = 40\\%"}</Tex>, trong khi <Tex>{"\\theta_{\\text{MAP}} \\approx 15.38\\%"}</Tex> — vừa ghi nhận tín hiệu tích cực ban đầu, vừa không đấu thầu lố ngân sách!
        </>
      ),
    },
    {
      title: "Bẫy Bất biến Tham số hóa: Tại sao MAP đổi nghiệm khi đổi biến phi tuyến, còn MLE thì không?",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "p_\\phi(\\phi) = p_\\theta\\big(g^{-1}(\\phi)\\big)\\cdot\\Big|\\frac{dg^{-1}(\\phi)}{d\\phi}\\Big|",
      sourceNote: "Điểm tinh tế nâng cao giữa MLE và MAP",
      problem: (
        <>
          Giả sử <Tex>{"\\phi = g(\\theta)"}</Tex> là một phép đổi biến 1–1 trơn phi tuyến (ví dụ ước lượng độ lệch chuẩn{" "}
          <Tex>{"\\sigma"}</Tex> so với phương sai <Tex>{"v = \\sigma^2"}</Tex>, hay log-odds{" "}
          <Tex>{"\\phi = \\ln\\frac{\\theta}{1-\\theta}"}</Tex>). Hỏi <Tex>{"\\phi_{\\text{MLE}}"}</Tex> có luôn bằng{" "}
          <Tex>{"g(\\theta_{\\text{MLE}})"}</Tex> không? Còn <Tex>{"\\phi_{\\text{MAP}}"}</Tex> có bằng{" "}
          <Tex>{"g(\\theta_{\\text{MAP}})"}</Tex> không? Giải thích tại sao!
        </>
      ),
      hint: <>Hàm hợp lý <Tex>{"L(\\theta)"}</Tex> là hàm điểm thông thường, còn hàm mật độ tiên nghiệm <Tex>{"p(\\theta)"}</Tex> khi đổi biến phải nhân thêm định thức Jacobian!</>,
      solutionSteps: [
        <><strong>Với MLE (Bất biến hoàn toàn):</strong> Vì <Tex>{"L_\\phi(\\phi) = p(\\mathcal{D} \\mid \\theta = g^{-1}(\\phi))"}</Tex> chỉ là phép thế biến, giá trị cực đại của hàm số giữ nguyên nên luôn có <Tex>{"\\phi_{\\text{MLE}} = g(\\theta_{\\text{MLE}})"}</Tex>!</>,
        <><strong>Với MAP (Không bất biến!):</strong> Khi đổi biến cho mật độ xác suất liên tục, quy tắc vi phân bắt buộc <Tex>{"p_\\phi(\\phi)\\,d\\phi = p_\\theta(\\theta)\\,d\\theta \\implies p_\\phi(\\phi) = p_\\theta(g^{-1}(\\phi))\\cdot |\\frac{d\\theta}{d\\phi}|"}</Tex>.</>,
        <>Thừa số co giãn Jacobian <Tex>{"|\\frac{d\\theta}{d\\phi}|"}</Tex> phụ thuộc vào <Tex>{"\\phi"}</Tex> nên làm lệch vị trí cực đại! Ví dụ: tiên nghiệm đều <Tex>{"\\operatorname{Beta}(1,1)"}</Tex> trên <Tex>{"\\theta"}</Tex> khi đổi sang biến logit <Tex>{"\\phi"}</Tex> lại biến thành hình chuông <Tex>{"\\sigma(\\phi)(1-\\sigma(\\phi))"}</Tex> có đỉnh tại <Tex>{"\\phi = 0"}</Tex> (<Tex>{"\\theta = 0.5"}</Tex>)!</>,
      ],
      finalAnswer: (
        <>
          MLE bất biến với mọi phép đổi biến 1–1 (<Tex>{"\\phi_{\\text{MLE}} = g(\\theta_{\\text{MLE}})"}</Tex>), còn MAP phụ thuộc vào hệ tọa độ tham số hóa do thừa số Jacobian của hàm mật độ tiên nghiệm!
        </>
      ),
    },
  ],
  takeaways: [
    <>MLE tìm tham số cực đại hóa tổng Log-Likelihood <Tex>{"\\sum_i \\log p(x_i\\mid\\theta)"}</Tex> — nền tảng trực tiếp của hàm mất mát MSE (nhiễu Gauss) và Cross-Entropy (phân lớp).</>,
    <>MAP cộng thêm log tiên nghiệm <Tex>{"\\log p(\\theta)"}</Tex>, đóng vai trò y hệt Regularization (<Tex>{"L_2"}</Tex> ứng với Gauss, <Tex>{"L_1"}</Tex> ứng với Laplace) để chống quá khớp khi ít dữ liệu.</>,
    <>Trong cặp liên hợp Beta–Bernoulli, <Tex>{"\\theta_{\\text{MAP}} = \\frac{k+\\alpha-1}{N+\\alpha+\\beta-2}"}</Tex> mang ý nghĩa cộng thêm <Tex>{"(\\alpha-1)"}</Tex> lần Ngửa và <Tex>{"(\\beta-1)"}</Tex> lần Sấp giả định.</>,
    <>Khi kích thước tập dữ liệu <Tex>{"N \\to \\infty"}</Tex>, ảnh hưởng của tiên nghiệm mờ dần và nghiệm MAP luôn hội tụ về nghiệm MLE.</>,
  ],
};

export default function MleMapLesson() {
  return <CompleteLesson data={data} />;
}
