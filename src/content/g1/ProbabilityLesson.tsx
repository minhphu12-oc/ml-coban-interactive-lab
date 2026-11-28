"use client";

import { useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider } from "@/components/lab/LabShell";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import { bayesJointBreakdown, bayesPosterior, runningMeans } from "@/lib/ml/g1";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  joint: {
    label: "Xác suất đồng thời P(X=1, Y=1)",
    desc: "Diện tích ô Dương tính thật (True Positive): cả hai biến cố Y=1 và X=1 cùng xảy ra.",
    live: "tpArea",
    color: GREEN,
  },
  lik: {
    label: "Độ nhạy / Hợp lý P(X=1 | Y=1)",
    desc: "Xác suất xét nghiệm báo dương tính khi người đó thực sự mắc bệnh (True Positive Rate).",
    live: "sens",
    color: ACCENT,
  },
  prior: {
    label: "Tiên nghiệm P(Y=1) (Prior / Base Rate)",
    desc: "Tỷ lệ lưu hành ban đầu của biến cố Y=1 trong quần thể trước khi quan sát bằng chứng X.",
    live: "prior",
    color: PURPLE,
  },
  marg: {
    label: "Xác suất biên P(X=1) (Evidence)",
    desc: "Tổng diện tích mọi trường hợp dương tính: P(X=1, Y=1) + P(X=1, Y=0) (Quy tắc tổng).",
    live: "evidence",
    color: AMBER,
  },
  post: {
    label: "Hậu nghiệm P(Y=1 | X=1) (Posterior)",
    desc: "Xác suất thực sự mắc bệnh sau khi cầm tờ kết quả dương tính trên tay!",
    live: "posterior",
    color: GREEN,
  },
  exp: {
    label: "Kỳ vọng toán học E[·]",
    desc: "Trung bình có trọng số xác suất; trung bình mẫu 1/n ∑ Xᵢ hội tụ về giá trị này khi n → ∞.",
    live: "mcMean",
    color: ACCENT,
  },
  mu: {
    label: "Vector trung bình μ = E[x]",
    desc: "Tâm trọng lực của phân phối xác suất nhiều chiều.",
    live: "trueMu",
    color: INK,
  },
  cov: {
    label: "Ma trận hiệp phương sai Σ",
    desc: "Đường chéo chứa phương sai từng biến, ngoài đường chéo đo xu hướng biến thiên cùng chiều hay ngược chiều.",
    color: PURPLE,
  },
};

/* ---------------- Presets & Deterministic Monte Carlo Generator ---------------- */

type BayesPreset = {
  id: "rare" | "spam" | "fraud";
  label: string;
  prior: number;
  sens: number;
  fpr: number;
  note: string;
};

const BAYES_PRESETS: BayesPreset[] = [
  {
    id: "rare",
    label: "Bệnh hiếm (1%)",
    prior: 0.01,
    sens: 0.99,
    fpr: 0.01,
    note: "Nghịch lý kinh điển: xét nghiệm chính xác 99% cả hai chiều trên bệnh hiếm 1% chỉ cho hậu nghiệm đúng 50%!",
  },
  {
    id: "spam",
    label: "Lọc Spam (25%)",
    prior: 0.25,
    sens: 0.95,
    fpr: 0.02,
    note: "Khi tỷ lệ thư rác nền cao (25%) và báo nhầm thấp (2%), cảnh báo Spam đáng tin tới 94.1%.",
  },
  {
    id: "fraud",
    label: "Gian lận thẻ (0.2%)",
    prior: 0.002,
    sens: 0.98,
    fpr: 0.01,
    note: "Giao dịch gian lận cực hiếm (2/1000): dù bắt trúng 98% gian lận, hơn 83% cảnh báo vẫn là báo động giả!",
  },
];

const MAX_MC = 300;

function generateMcSamples(seed: number, kind: "coin" | "dice"): number[] {
  const rand = mulberry32(seed);
  const out = new Array<number>(MAX_MC);
  for (let i = 0; i < MAX_MC; i++) {
    if (kind === "coin") {
      out[i] = rand() < 0.65 ? 1 : 0;
    } else {
      out[i] = 1 + Math.floor(rand() * 6);
    }
  }
  return out;
}

function ProbabilityLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [tab, setTab] = useState<"bayes" | "mc">("bayes");
  const [presetId, setPresetId] = useState<BayesPreset["id"] | "custom">("rare");
  const [prior, setPrior] = useState(0.01);
  const [sens, setSens] = useState(0.99);
  const [fpr, setFpr] = useState(0.01);

  // Monte Carlo state (100% deterministic initial seed)
  const [mcKind, setMcKind] = useState<"coin" | "dice">("coin");
  const [mcSeed, setMcSeed] = useState<number>(42);
  const [mcCount, setMcCount] = useState<number>(80);

  const bd = useMemo(() => bayesJointBreakdown(prior, sens, fpr), [prior, sens, fpr]);
  const post = useMemo(() => bayesPosterior(prior, sens, fpr), [prior, sens, fpr]);

  const allMcSamples = useMemo(() => generateMcSamples(mcSeed, mcKind), [mcSeed, mcKind]);
  const visibleSamples = useMemo(() => allMcSamples.slice(0, mcCount), [allMcSamples, mcCount]);
  const means = useMemo(() => runningMeans(visibleSamples), [visibleSamples]);

  const trueMean = mcKind === "coin" ? 0.65 : 3.5;
  const trueStd = mcKind === "coin" ? Math.sqrt(0.65 * 0.35) : Math.sqrt(35 / 12);
  const currentSampleMean = means[means.length - 1] ?? trueMean;

  useEffect(() => {
    store.setValues({
      prior: `${(prior * 100).toFixed(1)}%`,
      sens: `${(sens * 100).toFixed(1)}%`,
      tpArea: fmt(bd.tp, 4),
      evidence: `${(bd.marginalPos * 100).toFixed(2)}%`,
      posterior: `${(post * 100).toFixed(1)}%`,
      mcMean: fmt(currentSampleMean, 3),
      trueMu: fmt(trueMean, 2),
    });
  });

  const applyBayesPreset = (p: BayesPreset) => {
    setPresetId(p.id);
    setPrior(p.prior);
    setSens(p.sens);
    setFpr(p.fpr);
  };

  return (
    <LabShell
      title={tab === "bayes" ? "Hình vuông Đơn vị Bayes 1×1" : "Hội tụ Trung bình Mẫu (Monte Carlo)"}
      badge={
        tab === "bayes" ? (
          <span className="rounded-full bg-green/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-green">
            P(Y=1 | X=1) = {(post * 100).toFixed(1)}%
          </span>
        ) : (
          <span className="rounded-full bg-accent-soft px-2.5 py-0.5 font-mono text-[11px] font-semibold text-accent">
            x̄_{mcCount} = {fmt(currentSampleMean, 3)}
          </span>
        )
      }
      hint={
        tab === "bayes"
          ? "So sánh diện tích dải Xanh lá (Dương tính thật) và dải Cam (Dương tính giả) trong hình vuông 1×1"
          : "Tăng số lần thử N để thấy trung bình mẫu chụm dần vào kỳ vọng lý thuyết E[X]"
      }
      toolbar={
        tab === "bayes" ? (
          <>
            {BAYES_PRESETS.map((p) => (
              <LabButton
                key={p.id}
                variant={presetId === p.id ? "primary" : "ghost"}
                onClick={() => applyBayesPreset(p)}
                title={p.note}
              >
                {p.label}
              </LabButton>
            ))}
          </>
        ) : (
          <>
            <LabButton onClick={() => setMcCount((n) => Math.min(MAX_MC, n + 1))} disabled={mcCount >= MAX_MC}>
              +1 mẫu
            </LabButton>
            <LabButton onClick={() => setMcCount((n) => Math.min(MAX_MC, n + 30))} disabled={mcCount >= MAX_MC}>
              +30 mẫu
            </LabButton>
            <LabButton variant="primary" onClick={() => setMcSeed((s) => s + 17)}>
              ↻ Chuỗi ngẫu nhiên mới
            </LabButton>
          </>
        )
      }
      controls={
        <>
          <Segmented
            value={tab}
            onChange={setTab}
            options={[
              { value: "bayes", label: "Hình học Bayes" },
              { value: "mc", label: "Luật số lớn (MC)" },
            ]}
          />

          {tab === "bayes" ? (
            <div className="fade-in flex flex-col gap-1.5 pt-1">
              {presetId !== "custom" && (
                <p className="rounded-xl border border-line bg-paper/70 px-3 py-2 text-[11.5px] leading-snug text-muted">
                  {BAYES_PRESETS.find((p) => p.id === presetId)?.note}
                </p>
              )}
              <Slider
                label="Tiên nghiệm"
                tex="P(Y{=}1)"
                tok="prior"
                value={prior}
                min={0.002}
                max={0.8}
                step={0.002}
                format={(v) => `${(v * 100).toFixed(1)}%`}
                onChange={(v) => {
                  setPresetId("custom");
                  setPrior(v);
                }}
              />
              <Slider
                label="Độ nhạy (TPR)"
                tex="P(X{=}1\mid Y{=}1)"
                tok="lik"
                value={sens}
                min={0.5}
                max={0.999}
                step={0.005}
                format={(v) => `${(v * 100).toFixed(1)}%`}
                onChange={(v) => {
                  setPresetId("custom");
                  setSens(v);
                }}
              />
              <Slider
                label="Báo động giả (FPR)"
                tex="P(X{=}1\mid Y{=}0)"
                value={fpr}
                min={0.001}
                max={0.35}
                step={0.002}
                format={(v) => `${(v * 100).toFixed(1)}%`}
                onChange={(v) => {
                  setPresetId("custom");
                  setFpr(v);
                }}
              />
            </div>
          ) : (
            <div className="fade-in flex flex-col gap-2 pt-1">
              <Segmented
                value={mcKind}
                onChange={(k) => setMcKind(k)}
                options={[
                  { value: "coin", label: "Đồng xu (p=0.65)" },
                  { value: "dice", label: "Xúc xắc 6 mặt" },
                ]}
              />
              <Slider
                label="Số phép thử"
                tex="N"
                tok="exp"
                value={mcCount}
                min={5}
                max={MAX_MC}
                step={1}
                format={(v) => `${Math.round(v)} lần`}
                onChange={(v) => setMcCount(Math.round(v))}
              />
              <p className="px-2 text-[11.5px] leading-relaxed text-muted">
                Dải phễu nét đứt biểu diễn khoảng dao động lý thuyết <Tex>{"\\mu \\pm 1.96\\sigma/\\sqrt{n}"}</Tex> thu
                hẹp dần theo căn bậc hai cỡ mẫu.
              </p>
            </div>
          )}
        </>
      }
      stats={
        tab === "bayes"
          ? [
              { label: "Dương tính thật P(X=1, Y=1)", value: `${(bd.tp * 100).toFixed(2)}%`, tok: "joint", color: GREEN },
              { label: "Dương tính giả P(X=1, Y=0)", value: `${(bd.fp * 100).toFixed(2)}%`, color: CORAL },
              { label: "Tổng dương tính P(X=1)", value: `${(bd.marginalPos * 100).toFixed(2)}%`, tok: "marg", color: AMBER },
              { label: "Hậu nghiệm P(Y=1 | X=1)", value: `${(post * 100).toFixed(1)}%`, tok: "post", color: GREEN },
              { label: "Âm tính thật P(Y=0 | X=0)", value: `${(bd.posteriorNegGivenNeg * 100).toFixed(2)}%` },
            ]
          : [
              { label: "Số mẫu quan sát N", value: String(mcCount) },
              { label: "Kỳ vọng lý thuyết E[X]", value: fmt(trueMean, 3), tok: "mu", color: GREEN },
              { label: "Trung bình mẫu x̄_N", value: fmt(currentSampleMean, 3), tok: "exp", color: ACCENT },
              { label: "Độ lệch |x̄_N − E[X]|", value: fmt(Math.abs(currentSampleMean - trueMean), 4), color: CORAL },
            ]
      }
    >
      {tab === "bayes" ? (
        <BayesUnitSquareSvg prior={prior} sens={sens} fpr={fpr} bd={bd} post={post} active={active} />
      ) : (
        <MonteCarloSvg means={means} trueMean={trueMean} trueStd={trueStd} kind={mcKind} />
      )}
    </LabShell>
  );
}

/* ---------------- Sub-Visualizers ---------------- */

function BayesUnitSquareSvg({
  prior,
  sens,
  fpr,
  bd,
  post,
  active,
}: {
  prior: number;
  sens: number;
  fpr: number;
  bd: ReturnType<typeof bayesJointBreakdown>;
  post: number;
  active: string | null;
}) {
  const W = 500;
  const H = 450;
  const sqX = 58;
  const sqY = 34;
  const sqS = 290;

  // Ensure ultra-small priors remain at least 4px wide visually only on stroke, while keeping true geometric split
  const splitX = sqX + prior * sqS;
  const col1W = prior * sqS;
  const col0W = (1 - prior) * sqS;

  const tpH = sens * sqS;
  const fpH = fpr * sqS;

  // Bottom comparison bar comparing TP vs FP side-by-side (= Posterior visual ratio!)
  const barY = 368;
  const barH = 34;
  const barW = sqS + 80;
  const barX = sqX;
  const tpRatio = post;

  const hiTP = active === "joint" || active === "lik" || active === "post";
  const hiMarg = active === "marg";
  const hiPrior = active === "prior";

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full select-none">
      {/* Title label */}
      <text x={sqX} y={20} className="fill-muted font-mono text-[10.5px] uppercase">
        Không gian mẫu 1 × 1 (Tổng diện tích = 100%)
      </text>

      {/* Background TN & FN regions */}
      <rect x={sqX} y={sqY} width={sqS} height={sqS} fill="var(--surface)" stroke="var(--line)" strokeWidth={1.5} />

      {/* Y=1 False Negative (top-left) */}
      <rect
        x={sqX}
        y={sqY}
        width={col1W}
        height={sqS - tpH}
        fill="var(--purple)"
        fillOpacity={hiPrior ? 0.18 : 0.07}
      />

      {/* Y=1 True Positive (bottom-left): width = P(Y=1), height = P(X=1|Y=1) */}
      <rect
        x={sqX}
        y={sqY + sqS - tpH}
        width={Math.max(col1W, 1.5)}
        height={tpH}
        fill="var(--green)"
        fillOpacity={hiTP || hiMarg ? 0.82 : 0.65}
        stroke="var(--green)"
        strokeWidth={hiTP ? 2 : 1}
      />

      {/* Y=0 False Positive (bottom-right): width = P(Y=0), height = P(X=1|Y=0) */}
      <rect
        x={splitX}
        y={sqY + sqS - fpH}
        width={col0W}
        height={Math.max(fpH, 1.5)}
        fill="var(--coral)"
        fillOpacity={hiMarg ? 0.82 : 0.62}
        stroke="var(--coral)"
        strokeWidth={hiMarg ? 2 : 1}
      />

      {/* Vertical partition line at P(Y=1) */}
      <line
        x1={splitX}
        y1={sqY - 6}
        x2={splitX}
        y2={sqY + sqS + 6}
        stroke="var(--ink)"
        strokeWidth={hiPrior ? 2.2 : 1.3}
        strokeDasharray="4 3"
      />

      {/* Width annotations along bottom of square */}
      <text
        x={clamp(sqX + col1W / 2, sqX + 18, sqX + sqS - 80)}
        y={sqY + sqS + 18}
        textAnchor="middle"
        className="fill-green font-mono text-[10px] font-semibold"
      >
        Y=1 ({(prior * 100).toFixed(1)}%)
      </text>
      <text
        x={splitX + col0W / 2}
        y={sqY + sqS + 18}
        textAnchor="middle"
        className="fill-muted font-mono text-[10px]"
      >
        Y=0 ({((1 - prior) * 100).toFixed(1)}%)
      </text>

      {/* Right-side callout annotations */}
      <g transform={`translate(${sqX + sqS + 16}, ${sqY + 24})`}>
        <rect x={0} y={0} width={122} height={58} rx={10} fill="var(--surface)" stroke="var(--line)" />
        <circle cx={12} cy={18} r={4.5} fill="var(--green)" />
        <text x={22} y={21} className="fill-ink font-mono text-[10px] font-semibold">
          TP: {(bd.tp * 100).toFixed(2)}%
        </text>
        <circle cx={12} cy={40} r={4.5} fill="var(--coral)" />
        <text x={22} y={43} className="fill-ink font-mono text-[10px] font-semibold">
          FP: {(bd.fp * 100).toFixed(2)}%
        </text>
      </g>

      {/* Left-axis Sensitivity label */}
      <text
        x={sqX - 8}
        y={sqY + sqS - tpH / 2 + 3}
        textAnchor="end"
        className="fill-green font-mono text-[9.5px]"
      >
        TPR {(sens * 100).toFixed(0)}%
      </text>

      {/* Stacked Posterior Evidence Strip: zooming into X = 1 */}
      <text x={barX} y={barY - 8} className="fill-ink-2 font-mono text-[10.5px] font-semibold">
        Chỉ xét nhóm Dương tính X=1 ⇒ Tỷ trọng Hậu nghiệm P(Y=1 | X=1):
      </text>
      <rect x={barX} y={barY} width={barW} height={barH} rx={8} fill="var(--paper-2)" stroke="var(--line)" />
      <rect
        x={barX}
        y={barY}
        width={Math.max(0, tpRatio * barW)}
        height={barH}
        rx={6}
        fill="var(--green)"
        fillOpacity={0.78}
      />
      <rect
        x={barX + tpRatio * barW}
        y={barY}
        width={Math.max(0, (1 - tpRatio) * barW)}
        height={barH}
        rx={6}
        fill="var(--coral)"
        fillOpacity={0.68}
      />
      {tpRatio > 0.14 && (
        <text
          x={barX + (tpRatio * barW) / 2}
          y={barY + 21}
          textAnchor="middle"
          className="fill-surface font-mono text-[11px] font-bold"
        >
          Thật: {(tpRatio * 100).toFixed(1)}%
        </text>
      )}
      {1 - tpRatio > 0.16 && (
        <text
          x={barX + tpRatio * barW + ((1 - tpRatio) * barW) / 2}
          y={barY + 21}
          textAnchor="middle"
          className="fill-surface font-mono text-[11px] font-bold"
        >
          Báo giả: {((1 - tpRatio) * 100).toFixed(1)}%
        </text>
      )}

      <text x={barX} y={barY + barH + 18} className="fill-muted font-mono text-[10px]">
        P(Y=1|X=1) = TP / (TP + FP) = {fmt(bd.tp, 4)} / ({fmt(bd.tp, 4)} + {fmt(bd.fp, 4)}) = {(post * 100).toFixed(1)}%
      </text>
    </svg>
  );
}

function MonteCarloSvg({
  means,
  trueMean,
  trueStd,
  kind,
}: {
  means: number[];
  trueMean: number;
  trueStd: number;
  kind: "coin" | "dice";
}) {
  const W = 500;
  const H = 420;
  const padL = 46;
  const padR = 22;
  const padT = 28;
  const padB = 38;

  const yMin = kind === "coin" ? 0 : 1;
  const yMax = kind === "coin" ? 1 : 6;
  const N = Math.max(2, means.length);

  const sx = (i: number) => padL + (i / (N - 1)) * (W - padL - padR);
  const sy = (v: number) => H - padB - ((clamp(v, yMin, yMax) - yMin) / (yMax - yMin)) * (H - padT - padB);

  const linePath = means
    .map((m, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(m).toFixed(1)}`)
    .join(" ");

  const upperPts: string[] = [];
  const lowerPts: string[] = [];
  for (let i = 0; i < N; i++) {
    const se = (1.96 * trueStd) / Math.sqrt(i + 1);
    upperPts.push(`${sx(i).toFixed(1)},${sy(trueMean + se).toFixed(1)}`);
    lowerPts.unshift(`${sx(i).toFixed(1)},${sy(trueMean - se).toFixed(1)}`);
  }
  const bandPath = `M${upperPts.join(" L")} L${lowerPts.join(" L")} Z`;

  const ticks = kind === "coin" ? [0, 0.25, 0.5, 0.65, 1.0] : [1, 2, 3, 3.5, 5, 6];

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full select-none">
      {/* Grid & Y ticks */}
      {ticks.map((t) => (
        <g key={t}>
          <line x1={padL} y1={sy(t)} x2={W - padR} y2={sy(t)} stroke="var(--line)" strokeWidth={0.8} />
          <text x={padL - 8} y={sy(t) + 3.5} textAnchor="end" className="fill-muted font-mono text-[10px]">
            {t}
          </text>
        </g>
      ))}

      {/* 95% theoretical funnel */}
      <path d={bandPath} fill="var(--green)" fillOpacity={0.11} stroke="var(--green)" strokeOpacity={0.35} strokeDasharray="4 3" />

      {/* True expectation E[X] */}
      <line x1={padL} y1={sy(trueMean)} x2={W - padR} y2={sy(trueMean)} stroke="var(--green)" strokeWidth={1.8} strokeDasharray="6 4" />
      <text x={W - padR - 4} y={sy(trueMean) - 7} textAnchor="end" className="fill-green font-mono text-[10.5px] font-semibold">
        E[X] = {trueMean}
      </text>

      {/* Running sample mean path */}
      <path d={linePath} fill="none" stroke="var(--accent)" strokeWidth={2.2} strokeLinejoin="round" />
      <circle cx={sx(N - 1)} cy={sy(means[N - 1])} r={5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />

      {/* X axis labels */}
      <line x1={padL} y1={H - padB} x2={W - padR} y2={H - padB} stroke="var(--line)" strokeWidth={1.2} />
      <text x={padL} y={H - 14} className="fill-muted font-mono text-[10px]">n = 1</text>
      <text x={W - padR} y={H - 14} textAnchor="end" className="fill-muted font-mono text-[10px]">n = {N}</text>
    </svg>
  );
}

/* ---------------- Pedagogical Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Dữ liệu thực tế không bao giờ hoàn hảo tất định: hai căn nhà cùng diện tích vẫn lệch giá vài trăm triệu, cùng
        một triệu chứng lâm sàng có thể đến từ nhiều căn bệnh khác nhau. <strong>Lý thuyết Xác suất</strong> chính là
        ngôn ngữ toán học chuẩn xác nhất để định lượng <em>sự bất định (uncertainty)</em> và cập nhật niềm tin khi có dữ
        liệu mới.
      </P>
      <P>
        Trong chương ôn tập nền tảng của <em>Machine Learning cơ bản</em>, toàn bộ thế giới xác suất xoay quanh hai quy
        tắc cực kỳ giản dị — <strong>Quy tắc Tổng</strong> và <strong>Quy tắc Nhân</strong> — từ đó nở ra Định lý Bayes,
        Kỳ vọng, Ma trận hiệp phương sai và Phân phối chuẩn nhiều chiều xuyên suốt các mô hình học máy hiện đại.
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Biến ngẫu nhiên Rời rạc (PMF) vs Liên tục (PDF)",
      tex: "\\sum_{x} P(X=x) = 1, \\qquad \\int_{-\\infty}^{+\\infty} p(x)\\,dx = 1",
      body: "Với biến rời rạc, P(X=x) ∈ [0, 1] là xác suất tại một điểm. Với biến liên tục, p(x) là mật độ xác suất — bản thân p(x) có thể lớn hơn 1, chỉ tích phân diện tích p(x)dx trên một khoảng mới là xác suất!",
    },
    {
      title: "Độc lập vs Độc lập có điều kiện",
      tex: "P(X_1, X_2 \\mid Y) = P(X_1 \\mid Y)\\,P(X_2 \\mid Y) \\;\\not\\!\\!\\iff\\; P(X_1, X_2) = P(X_1)P(X_2)",
      body: "Hai biến có thể phụ thuộc nhau ngoài đời, nhưng lại độc lập khi đã biết nguyên nhân chung Y — đây chính là giả định vàng giúp bộ phân loại Naive Bayes nhân xác suất hàng vạn từ vựng siêu nhanh.",
    },
    {
      title: "Hiệp phương sai & Không tương quan ≠ Độc lập",
      tex: "\\operatorname{Cov}(X, Y) = \\mathbb{E}[(X-\\mu_X)(Y-\\mu_Y)] = \\mathbb{E}[XY] - \\mathbb{E}[X]\\mathbb{E}[Y]",
      body: "Nếu X, Y độc lập thì Cov(X, Y) = 0; nhưng chiều ngược lại KHÔNG đúng! Hiệp phương sai chỉ đo quan hệ tuyến tính — ví dụ Y = X² với X đối xứng quanh 0 có Cov = 0 dù Y phụ thuộc hoàn toàn vào X.",
    },
    {
      title: "Phân phối Chuẩn Nhiều chiều (Multivariate Gaussian)",
      tex: "\\mathcal{N}(\\mathbf{x}\\mid\\boldsymbol{\\mu},\\boldsymbol{\\Sigma}) = \\frac{1}{(2\\pi)^{d/2}|\\boldsymbol{\\Sigma}|^{1/2}}\\exp\\!\\Big(-\\tfrac{1}{2}(\\mathbf{x}-\\boldsymbol{\\mu})^T\\boldsymbol{\\Sigma}^{-1}(\\mathbf{x}-\\boldsymbol{\\mu})\\Big)",
      body: "Đám mây dữ liệu có mặt đồng mức là các siêu elip định hình bởi Σ⁻¹; đại lượng trong mũ chính là bình phương khoảng cách Mahalanobis có xét đến phương sai và độ tương quan.",
    },
  ],
  formulas: [
    {
      title: "Quy tắc Nhân (Product Rule) & Quy tắc Tổng / Biên hóa (Sum Rule)",
      caption: "Hai viên gạch xây nên toàn bộ xác suất thống kê và mô hình sinh (Generative Models)",
      tex: "\\tok{joint}{P(X, Y)} = \\tok{lik}{P(X \\mid Y)}\\,\\tok{prior}{P(Y)}, \\qquad \\tok{marg}{P(X)} = \\sum_{y} \\tok{joint}{P(X, Y{=}y)} = \\sum_{y} \\tok{lik}{P(X \\mid Y{=}y)}\\,\\tok{prior}{P(Y{=}y)}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao thao tác lấy tổng <Tex>{"P(X) = \\sum_y P(X, Y=y)"}</Tex> lại được gọi là{" "}
              <strong>biên hóa (marginalization — xác suất biên)</strong>?
            </>
          ),
          answer: (
            <>
              Tên gọi xuất phát từ các bảng thống kê 2 chiều truyền thống: các ô bên trong bảng ghi xác suất đồng thời{" "}
              <Tex>{"P(X=x_i, Y=y_j)"}</Tex>, còn tổng của từng hàng và từng cột được viết ở <strong>lề giấy (margin)</strong>!
              Trong Machine Learning, biên hóa là công cụ để “tích phân khử bỏ” các biến ẩn (latent variables) chưa biết.
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao <Tex>{"P(X \\mid Y)"}</Tex> và <Tex>{"P(X, Y)"}</Tex> nhìn gần giống nhau nhưng bản chất hoàn toàn
              khác biệt?
            </>
          ),
          answer: (
            <>
              <Tex>{"P(X, Y)"}</Tex> đo tỷ lệ trên <strong>toàn bộ không gian mẫu ban đầu</strong> (hình vuông{" "}
              <Tex>{"1\\times 1"}</Tex>), còn <Tex>{"P(X \\mid Y)"}</Tex> đã <em>thu hẹp vũ trụ quan sát</em> về riêng cột{" "}
              <Tex>{"Y"}</Tex> rồi mới đo tỷ lệ phần <Tex>{"X"}</Tex> bên trong cột đó:{" "}
              <Tex>{"P(X\\mid Y) = \\frac{\\text{diện tích }(X \\cap Y)}{\\text{diện tích }Y}"}</Tex>.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính bảng xác suất đồng thời và xác suất biên cho lọc thư rác",
          scenario: (
            <>
              Trong hộp thư có <Tex>{"30\\%"}</Tex> là Spam (<Tex>{"Y=1"}</Tex>). Từ khóa <em>“trúng thưởng”</em> (
              <Tex>{"X=1"}</Tex>) xuất hiện trong <Tex>{"80\\%"}</Tex> thư Spam nhưng chỉ xuất hiện trong{" "}
              <Tex>{"5\\%"}</Tex> thư thường (<Tex>{"Y=0"}</Tex>). Tính <Tex>{"P(X=1)"}</Tex>.
            </>
          ),
          steps: [
            <>Dùng quy tắc nhân cho nhánh Spam: <Tex>{"P(X=1, Y=1) = 0.80 \\times 0.30 = 0.24"}</Tex>.</>,
            <>Dùng quy tắc nhân cho nhánh thư thường: <Tex>{"P(X=1, Y=0) = 0.05 \\times 0.70 = 0.035"}</Tex>.</>,
            <>Dùng quy tắc tổng (biên hóa theo <Tex>{"Y"}</Tex>): <Tex>{"P(X=1) = 0.24 + 0.035 = 0.275"}</Tex>.</>,
          ],
          result: (
            <>
              Có tổng cộng <strong>27.5%</strong> email trong hộp thư chứa từ khóa <em>“trúng thưởng”</em>.
            </>
          ),
        },
        {
          title: "Biên hóa trên hàm mật độ liên tục 2 biến",
          scenario: (
            <>
              Cho mật độ đồng thời đều trên tam giác <Tex>{"p(x, y) = 2"}</Tex> với <Tex>{"0 \\le y \\le x \\le 1"}</Tex>{" "}
              (và bằng 0 ở nơi khác). Tìm mật độ biên <Tex>{"p_X(x)"}</Tex> và mật độ có điều kiện <Tex>{"p(y \\mid x)"}</Tex>.
            </>
          ),
          steps: [
            <>Tích phân theo <Tex>{"y"}</Tex> từ <Tex>{"0"}</Tex> đến <Tex>{"x"}</Tex>: <Tex>{"p_X(x) = \\int_0^x 2\\,dy = 2x"}</Tex> với <Tex>{"x \\in [0, 1]"}</Tex> (kiểm tra <Tex>{"\\int_0^1 2x\\,dx = 1"}</Tex>).</>,
            <>Chia đồng thời cho biên: <Tex>{"p(y \\mid x) = \\frac{p(x, y)}{p_X(x)} = \\frac{2}{2x} = \\frac{1}{x}"}</Tex> với <Tex>{"y \\in [0, x]"}</Tex>.</>,
          ],
          result: (
            <>
              <Tex>{"p_X(x) = 2x"}</Tex>, còn khi đã cố định <Tex>{"x"}</Tex> thì <Tex>{"Y \\mid X=x"}</Tex> phân phối đều trên đoạn <Tex>{"[0, x]"}</Tex>!
            </>
          ),
        },
      ],
    },
    {
      title: "Định lý Bayes — Đảo ngược Nhân quả từ Bằng chứng về Giả thuyết",
      caption: "Rê chuột lên từng thành phần để làm sáng vùng diện tích tương ứng trên Hình vuông Đơn vị trong Lab",
      tex: "\\tok{post}{P(Y \\mid X)} = \\frac{\\tok{lik}{P(X \\mid Y)}\\,\\tok{prior}{P(Y)}}{\\tok{marg}{\\sum_{y'} P(X \\mid y')\\,P(y')}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao một xét nghiệm chính xác tới <Tex>{"99\\%"}</Tex> trên căn bệnh hiếm <Tex>{"1\\%"}</Tex> lại chỉ cho
              xác suất mắc bệnh thật là <Tex>{"50\\%"}</Tex> khi dương tính (<strong>Base-Rate Fallacy</strong>)?
            </>
          ),
          answer: (
            <>
              Hãy đếm trực tiếp trên <strong>10.000 người</strong>: chỉ có <Tex>{"100"}</Tex> người thực sự có bệnh (
              <Tex>{"1\\%"}</Tex>) → xét nghiệm bắt đúng <Tex>{"99"}</Tex> ca dương tính thật. Nhưng có tới{" "}
              <strong>9.900 người khỏe mạnh</strong> (<Tex>{"99\\%"}</Tex>) → tỷ lệ báo nhầm <Tex>{"1\\%"}</Tex> trên đám
              đông khổng lồ này sinh ra đúng <Tex>{"99"}</Tex> ca dương tính giả! Vậy trong <Tex>{"99 + 99 = 198"}</Tex>{" "}
              người cầm giấy dương tính, chỉ một nửa thực sự mang bệnh!
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao khi phân loại nhãn <Tex>{"y^* = \\arg\\max_y P(Y=y \\mid X)"}</Tex>, người ta thường bỏ luôn mẫu số{" "}
              <Tex>{"P(X)"}</Tex>?
            </>
          ),
          answer: (
            <>
              Vì mẫu số <Tex>{"P(X)"}</Tex> hoàn toàn <strong>không phụ thuộc vào nhãn <Tex>{"y"}</Tex></strong> đang đem
              so sánh — nó chỉ là hằng số chuẩn hóa để tổng các xác suất hậu nghiệm cộng lại bằng <Tex>{"1"}</Tex>! Khi chỉ
              cần tìm lớp thắng cuộc lớn nhất, so sánh tử số <Tex>{"P(X\\mid y)P(y)"}</Tex> là đủ; nhưng nếu cần con số %
              độ tự tin thực tế (calibration) thì bắt buộc phải tính mẫu số.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Xét nghiệm lần thứ 2 độc lập giúp đẩy độ tin cậy từ 50% lên 99%!",
          scenario: (
            <>
              Tiếp tục bài toán bệnh hiếm <Tex>{"1\\%"}</Tex> (độ nhạy <Tex>{"99\\%"}</Tex>, dương tính giả{" "}
              <Tex>{"1\\%"}</Tex>): bệnh nhân vừa có kết quả lần 1 dương tính (<Tex>{"P_1 = 0.5"}</Tex>) được bác sĩ cho
              làm <strong>xét nghiệm độc lập lần 2</strong> và tiếp tục dương tính. Hỏi xác suất mắc bệnh lúc này?
            </>
          ),
          steps: [
            <>Hậu nghiệm của lần 1 trở thành <strong>tiên nghiệm mới</strong> cho lần 2: <Tex>{"P_{\\text{mới}}(Y=1) = 0.5"}</Tex> và <Tex>{"P_{\\text{mới}}(Y=0) = 0.5"}</Tex>!</>,
            <>Áp dụng Bayes cho lần 2: <Tex>{"P(Y=1 \\mid X_1=1, X_2=1) = \\frac{0.99 \\times 0.5}{0.99 \\times 0.5 + 0.01 \\times 0.5} = \\frac{0.99}{1.00} = 0.99"}</Tex>.</>,
          ],
          result: (
            <>
              Nhờ cập nhật tuần tự Bayes, kết quả dương tính lần 2 đẩy xác suất mắc bệnh thực sự từ <strong>50% vọt lên 99%</strong>!
            </>
          ),
        },
        {
          title: "Quyết định phân loại Spam từ bài toán Ví dụ 1",
          scenario: (
            <>
              Từ số liệu Ví dụ 1 (<Tex>{"P(Y=1)=0.3,\\; P(X=1\\mid Y=1)=0.8,\\; P(X=1\\mid Y=0)=0.05"}</Tex>), tính xác suất
              thư chứa chữ <em>“trúng thưởng”</em> là Spam.
            </>
          ),
          steps: [
            <>Tử số <Tex>{"P(X=1, Y=1) = 0.24"}</Tex>; mẫu số đã tính ở F1 là <Tex>{"P(X=1) = 0.275"}</Tex>.</>,
            <>Chia tỉ số: <Tex>{"P(Y=1 \\mid X=1) = \\frac{0.24}{0.275} = \\frac{48}{55} \\approx 0.8727"}</Tex>.</>,
          ],
          result: (
            <>
              Xác suất thư đó là Spam tăng từ 30% (trước khi đọc) lên <strong>87.3%</strong> (sau khi thấy từ khóa).
            </>
          ),
        },
      ],
    },
    {
      title: "Kỳ vọng (Expectation) & Ma trận Hiệp phương sai (Covariance Matrix)",
      caption: "Chuyển sang tab Luật số lớn (MC) trong Lab để xem trung bình mẫu hội tụ về kỳ vọng E[X]",
      tex: "\\tok{mu}{\\boldsymbol{\\mu}} = \\tok{exp}{\\mathbb{E}[\\mathbf{x}]}, \\qquad \\tok{cov}{\\boldsymbol{\\Sigma}} = \\tok{exp}{\\mathbb{E}}\\!\\big[(\\mathbf{x}-\\tok{mu}{\\boldsymbol{\\mu}})(\\mathbf{x}-\\tok{mu}{\\boldsymbol{\\mu}})^T\\big] = \\tok{exp}{\\mathbb{E}}[\\mathbf{x}\\mathbf{x}^T] - \\tok{mu}{\\boldsymbol{\\mu}}\\tok{mu}{\\boldsymbol{\\mu}}^T",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao công thức ma trận hiệp phương sai lại dùng <strong>tích ngoài (outer product)</strong>{" "}
              <Tex>{"(\\mathbf{x}-\\boldsymbol{\\mu})(\\mathbf{x}-\\boldsymbol{\\mu})^T"}</Tex> chứ không phải tích trong{" "}
              <Tex>{"(\\mathbf{x}-\\boldsymbol{\\mu})^T(\\mathbf{x}-\\boldsymbol{\\mu})"}</Tex>?
            </>
          ),
          answer: (
            <>
              Tích trong <Tex>{"(\\mathbf{x}-\\boldsymbol{\\mu})^T(\\mathbf{x}-\\boldsymbol{\\mu})"}</Tex> gộp tất cả thành
              một con số vô hướng duy nhất (tổng phương sai các chiều, làm mất hết mối liên hệ chéo!). Trong khi đó, tích
              ngoài của cột <Tex>{"d\\times 1"}</Tex> với hàng <Tex>{"1\\times d"}</Tex> tạo ra ma trận{" "}
              <Tex>{"d\\times d"}</Tex> lưu trọn vẹn mọi cặp hiệp phương sai{" "}
              <Tex>{"\\Sigma_{ij} = \\mathbb{E}[(x_i - \\mu_i)(x_j - \\mu_j)]"}</Tex>!
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao kỳ vọng có tính tuyến tính <Tex>{"\\mathbb{E}[aX + bY] = a\\mathbb{E}[X] + b\\mathbb{E}[Y]"}</Tex>{" "}
              ngay cả khi <Tex>{"X, Y"}</Tex> phụ thuộc chặt vào nhau, còn phương sai thì không?
            </>
          ),
          answer: (
            <>
              Vì kỳ vọng chỉ là phép lấy tổng/tích phân bậc nhất nên luôn tách tổng trực tiếp không cần điều kiện độc lập!
              Ngược lại, phương sai chứa bình phương:{" "}
              <Tex>{"\\operatorname{Var}(X+Y) = \\operatorname{Var}(X) + \\operatorname{Var}(Y) + 2\\operatorname{Cov}(X,Y)"}</Tex>{" "}
              — số hạng hiệp phương sai <Tex>{"2\\operatorname{Cov}(X,Y)"}</Tex> chỉ biến mất khi hai biến không tương quan.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính vector trung bình và ma trận hiệp phương sai của 3 điểm 2D",
          scenario: (
            <>
              Cho phân phối rời rạc đều trên 3 điểm dữ liệu:{" "}
              <Tex>{"\\mathbf{x}_1 = [1, 2]^T,\\; \\mathbf{x}_2 = [2, 4]^T,\\; \\mathbf{x}_3 = [3, 6]^T"}</Tex>. Tính{" "}
              <Tex>{"\\boldsymbol{\\mu}"}</Tex> và <Tex>{"\\boldsymbol{\\Sigma}"}</Tex>.
            </>
          ),
          steps: [
            <>Trung bình: <Tex>{"\\boldsymbol{\\mu} = \\frac{1}{3}([1,2]^T + [2,4]^T + [3,6]^T) = [2, 4]^T"}</Tex>.</>,
            <>Độ lệch tâm <Tex>{"\\tilde{\\mathbf{x}}_i = \\mathbf{x}_i - \\boldsymbol{\\mu}"}</Tex>: <Tex>{"[-1, -2]^T,\\; [0, 0]^T,\\; [1, 2]^T"}</Tex>.</>,
            <>Trung bình các tích ngoài: <Tex>{"\\boldsymbol{\\Sigma} = \\frac{1}{3}\\Big(\\begin{bmatrix}1&2\\\\2&4\\end{bmatrix} + \\mathbf{0} + \\begin{bmatrix}1&2\\\\2&4\\end{bmatrix}\\Big) = \\frac{2}{3}\\begin{bmatrix}1 & 2 \\\\ 2 & 4\\end{bmatrix}"}</Tex>.</>,
          ],
          result: (
            <>
              <Tex>{"\\boldsymbol{\\Sigma} = \\begin{bmatrix} 2/3 & 4/3 \\\\ 4/3 & 8/3 \\end{bmatrix}"}</Tex> có <Tex>{"\\det(\\boldsymbol{\\Sigma}) = 0"}</Tex> vì <Tex>{"x_2 = 2x_1"}</Tex> tương quan tuyến tính hoàn hảo (<Tex>{"\\rho = +1"}</Tex>)!
            </>
          ),
        },
        {
          title: "Biến đổi tuyến tính của kỳ vọng và hiệp phương sai (Whitening)",
          scenario: (
            <>
              Nếu <Tex>{"\\mathbf{x}"}</Tex> có trung bình <Tex>{"\\boldsymbol{\\mu}"}</Tex>, hiệp phương sai{" "}
              <Tex>{"\\boldsymbol{\\Sigma}"}</Tex> và ta đặt <Tex>{"\\mathbf{z} = \\mathbf{A}\\mathbf{x} + \\mathbf{b}"}</Tex>,
              hãy tìm kỳ vọng và ma trận hiệp phương sai của <Tex>{"\\mathbf{z}"}</Tex>.
            </>
          ),
          steps: [
            <>Kỳ vọng mới: <Tex>{"\\boldsymbol{\\mu}_z = \\mathbb{E}[\\mathbf{A}\\mathbf{x} + \\mathbf{b}] = \\mathbf{A}\\mathbb{E}[\\mathbf{x}] + \\mathbf{b} = \\mathbf{A}\\boldsymbol{\\mu} + \\mathbf{b}"}</Tex>.</>,
            <>Độ lệch tâm mới: <Tex>{"\\mathbf{z} - \\boldsymbol{\\mu}_z = \\mathbf{A}(\\mathbf{x} - \\boldsymbol{\\mu})"}</Tex> (hằng số <Tex>{"\\mathbf{b}"}</Tex> tự triệt tiêu!).</>,
            <>Hiệp phương sai mới: <Tex>{"\\boldsymbol{\\Sigma}_z = \\mathbb{E}[\\mathbf{A}(\\mathbf{x}-\\boldsymbol{\\mu})(\\mathbf{x}-\\boldsymbol{\\mu})^T\\mathbf{A}^T] = \\mathbf{A}\\boldsymbol{\\Sigma}\\mathbf{A}^T"}</Tex>.</>,
          ],
          result: (
            <>
              <Tex>{"\\mathbb{E}[\\mathbf{A}\\mathbf{x}+\\mathbf{b}] = \\mathbf{A}\\boldsymbol{\\mu}+\\mathbf{b}"}</Tex> và <Tex>{"\\operatorname{Cov}(\\mathbf{A}\\mathbf{x}+\\mathbf{b}) = \\mathbf{A}\\boldsymbol{\\Sigma}\\mathbf{A}^T"}</Tex> (chọn <Tex>{"\\mathbf{A} = \\boldsymbol{\\Sigma}^{-1/2}"}</Tex> cho <Tex>{"\\boldsymbol{\\Sigma}_z = \\mathbf{I}"}</Tex>!).
            </>
          ),
        },
      ],
    },
  ],
  lab: <ProbabilityLab />,
  experiments: [
    <>Ở mẫu <strong>Bệnh hiếm (1%)</strong>, hãy nhìn Hình vuông 1×1: vạch đứng màu xanh lá bên trái cực mảnh nhưng cao, còn vạch ngang màu cam dưới đáy cực thấp nhưng trải dài hết 99% chiều rộng — hai hình chữ nhật có diện tích bằng hệt nhau (<Tex>{"0.99\\%"}</Tex>)!</>,
    <>Giữ nguyên độ nhạy 99%, kéo <strong>Báo động giả (FPR)</strong> giảm từ <Tex>{"1\\%"}</Tex> xuống <Tex>{"0.1\\%"}</Tex>: hậu nghiệm nhảy vọt từ <Tex>{"50\\%"}</Tex> lên hơn <Tex>{"90\\%"}</Tex> — giải thích vì sao xét nghiệm sàng lọc diện rộng cần FPR cực thấp.</>,
    <>Chuyển sang tab <strong>Luật số lớn (MC)</strong>, kéo <Tex>{"N"}</Tex> về <Tex>{"10"}</Tex> rồi bấm <strong>↻ Chuỗi ngẫu nhiên mới</strong> nhiều lần: trung bình mẫu lúc <Tex>{"N"}</Tex> nhỏ dao động rất mạnh nhưng khi kéo lên <Tex>{"N = 300"}</Tex> luôn bị khóa chặt trong phễu hẹp quanh <Tex>{"\\mathbb{E}[X]"}</Tex>.</>,
    <>Chuyển sang <strong>Xúc xắc 6 mặt</strong>: kiểm chứng trung bình các mặt tiến sát về <Tex>{"(1+2+3+4+5+6)/6 = 3.5"}</Tex> dù không có mặt xúc xắc nào mang số 3.5!</>,
  ],
  applications: [
    {
      field: "Xử lý Ngôn ngữ Tự nhiên",
      title: "Bộ lọc Thư rác & Phân loại Văn bản Naive Bayes",
      formulaLink: "P(c \\mid d) \\propto P(c)\\prod_{k=1}^{m} P(w_k \\mid c)",
      description: "Áp dụng trực tiếp định lý Bayes kết hợp giả định độc lập có điều kiện của các từ để phân loại hàng triệu email và tin tức với tốc độ tức thì.",
    },
    {
      field: "Phát hiện Bất thường",
      title: "Gaussian Anomaly Detection & GMM",
      formulaLink: "p(\\mathbf{x}) = \\sum_{k=1}^K \\pi_k \\,\\mathcal{N}(\\mathbf{x}\\mid\\boldsymbol{\\mu}_k,\\boldsymbol{\\Sigma}_k)",
      description: "Mô hình hóa mật độ dữ liệu máy chủ/động cơ bằng hỗn hợp phân phối chuẩn nhiều chiều; điểm nào có mật độ p(x) thấp dưới ngưỡng ε sẽ kích hoạt cảnh báo lỗi.",
    },
    {
      field: "Học Tăng cường & AI Tạo sinh",
      title: "Ước lượng Gradient Monte Carlo (REINFORCE / VAE)",
      formulaLink: "\\mathbb{E}_{z\\sim q}[f(z)] \\approx \\frac{1}{M}\\sum_{m=1}^M f(z^{(m)})",
      description: "Khi không thể tính tích phân giải tích trên không gian vạn chiều, các mô hình VAE, Diffusion và RL lấy mẫu Monte Carlo để xấp xỉ kỳ vọng không chệch.",
    },
  ],
  exercises: [
    {
      title: "Bài toán kinh điển: Chẩn đoán y khoa với tỷ lệ lưu hành thấp",
      kind: "Tính toán",
      formulaTex: "P(D{=}1 \\mid T{=}1) = \\dfrac{P(T{=}1\\mid D{=}1)P(D{=}1)}{P(T{=}1)}",
      sourceNote: "Bài toán mở đầu phần Xác suất & Bayes trong MLCB",
      problem: (
        <>
          Một căn bệnh xuất hiện ở <Tex>{"0.5\\%"}</Tex> dân số (<Tex>{"P(D=1) = 0.005"}</Tex>). Bộ kit xét nghiệm nhanh
          có độ nhạy <Tex>{"P(T=1\\mid D=1) = 98\\%"}</Tex> và độ đặc hiệu <Tex>{"P(T=0\\mid D=0) = 96\\%"}</Tex> (tức
          tỷ lệ dương tính giả là <Tex>{"4\\%"}</Tex>). Một người đi khám định kỳ nhận kết quả dương tính{" "}
          <Tex>{"T=1"}</Tex>. Tính xác suất người đó thực sự mắc bệnh.
        </>
      ),
      hint: <>Chú ý tỷ lệ dương tính giả <Tex>{"P(T=1\\mid D=0) = 1 - 0.96 = 0.04"}</Tex> và <Tex>{"P(D=0) = 0.995"}</Tex>.</>,
      solutionSteps: [
        <>Xác suất dương tính thật: <Tex>{"P(T=1, D=1) = 0.98 \\times 0.005 = 0.0049"}</Tex>.</>,
        <>Xác suất dương tính giả: <Tex>{"P(T=1, D=0) = 0.04 \\times 0.995 = 0.0398"}</Tex>.</>,
        <>Xác suất biên nhận kết quả dương tính: <Tex>{"P(T=1) = 0.0049 + 0.0398 = 0.0447"}</Tex>.</>,
        <>Hậu nghiệm Bayes: <Tex>{"P(D=1 \\mid T=1) = \\frac{0.0049}{0.0447} \\approx 0.1096"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          Chỉ khoảng <strong>10.96%</strong>! Dù độ nhạy 98% và độ đặc hiệu 96%, gần 89% ca dương tính lần đầu vẫn là báo động giả do bệnh hiếm.
        </>
      ),
    },
    {
      title: "Phản ví dụ kinh điển: Hiệp phương sai bằng 0 nhưng hoàn toàn KHÔNG độc lập!",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\operatorname{Cov}(X, Y) = 0 \\;\\not\\!\\!\\implies\\; X \\perp\\!\\!\\!\\perp Y",
      sourceNote: "Câu hỏi bẫy lý thuyết xác suất thường gặp",
      problem: (
        <>
          Cho biến ngẫu nhiên <Tex>{"X"}</Tex> nhận ba giá trị <Tex>{"\\{-1, 0, 1\\}"}</Tex> với xác suất đều{" "}
          <Tex>{"1/3"}</Tex> mỗi giá trị, và đặt <Tex>{"Y = X^2"}</Tex>. Hãy: (a) Chứng minh{" "}
          <Tex>{"\\operatorname{Cov}(X, Y) = 0"}</Tex>; (b) Chứng minh <Tex>{"X"}</Tex> và <Tex>{"Y"}</Tex>{" "}
          <strong>không</strong> độc lập thống kê!
        </>
      ),
      hint: <>Tính <Tex>{"\\mathbb{E}[X]"}</Tex>, <Tex>{"\\mathbb{E}[XY] = \\mathbb{E}[X^3]"}</Tex>, rồi so sánh <Tex>{"P(X=0, Y=0)"}</Tex> với <Tex>{"P(X=0)P(Y=0)"}</Tex>.</>,
      solutionSteps: [
        <>Do tính đối xứng quanh 0: <Tex>{"\\mathbb{E}[X] = \\frac{1}{3}(-1 + 0 + 1) = 0"}</Tex> và <Tex>{"\\mathbb{E}[XY] = \\mathbb{E}[X^3] = \\frac{1}{3}((-1)^3 + 0^3 + 1^3) = 0"}</Tex>.</>,
        <>Suy ra <Tex>{"\\operatorname{Cov}(X, Y) = \\mathbb{E}[XY] - \\mathbb{E}[X]\\mathbb{E}[Y] = 0 - 0 = 0"}</Tex> (không tương quan tuyến tính).</>,
        <>Kiểm tra độc lập tại <Tex>{"(0, 0)"}</Tex>: nếu <Tex>{"X = 0"}</Tex> thì chắc chắn <Tex>{"Y = 0^2 = 0"}</Tex>, nên <Tex>{"P(X=0, Y=0) = P(X=0) = \\frac{1}{3}"}</Tex>.</>,
        <>Trong khi đó <Tex>{"P(Y=0) = \\frac{1}{3}"}</Tex> nên tích <Tex>{"P(X=0)P(Y=0) = \\frac{1}{3}\\cdot\\frac{1}{3} = \\frac{1}{9} \\neq \\frac{1}{3}"}</Tex>!</>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\operatorname{Cov}(X, Y) = 0"}</Tex> nhưng <Tex>{"P(X=0, Y=0) = \\frac{1}{3} \\neq \\frac{1}{9}"}</Tex> — hiệp phương sai chỉ phát hiện phụ thuộc <em>tuyến tính</em>, bỏ sót hoàn toàn phụ thuộc bậc hai <Tex>{"Y = X^2"}</Tex>.
        </>
      ),
    },
    {
      title: "Chứng minh ước lượng phương sai mẫu chia (N − 1) là không chệch (Bessel's Correction)",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\mathbb{E}\\!\\left[\\frac{1}{N-1}\\sum_{i=1}^N (X_i - \\bar{X})^2\\right] = \\sigma^2",
      sourceNote: "Bản chất thống kê khi chuẩn hóa dữ liệu",
      problem: (
        <>
          Cho <Tex>{"X_1, \\dots, X_N"}</Tex> độc lập cùng phân phối (i.i.d.) có kỳ vọng <Tex>{"\\mu"}</Tex> và phương
          sai <Tex>{"\\sigma^2"}</Tex>. Đặt trung bình mẫu <Tex>{"\\bar{X} = \\frac{1}{N}\\sum_{i=1}^N X_i"}</Tex>. Chứng
          minh rằng <Tex>{"\\mathbb{E}\\big[\\sum_{i=1}^N (X_i - \\bar{X})^2\\big] = (N - 1)\\sigma^2"}</Tex>, từ đó giải
          thích vì sao chia cho <Tex>{"N"}</Tex> lại luôn đánh giá thấp phương sai thật!
        </>
      ),
      hint: <>Thêm bớt <Tex>{"\\mu"}</Tex>: viết <Tex>{"X_i - \\bar{X} = (X_i - \\mu) - (\\bar{X} - \\mu)"}</Tex> và dùng <Tex>{"\\operatorname{Var}(\\bar{X}) = \\sigma^2 / N"}</Tex>.</>,
      solutionSteps: [
        <>Biến đổi tổng bình phương: <Tex>{"\\sum_{i=1}^N \\big((X_i - \\mu) - (\\bar{X} - \\mu)\\big)^2 = \\sum_{i=1}^N (X_i - \\mu)^2 - 2(\\bar{X}-\\mu)\\sum_{i=1}^N(X_i - \\mu) + N(\\bar{X}-\\mu)^2"}</Tex>.</>,
        <>Vì <Tex>{"\\sum_{i=1}^N (X_i - \\mu) = N(\\bar{X} - \\mu)"}</Tex>, vế phải rút gọn đẹp thành <Tex>{"\\sum_{i=1}^N (X_i - \\mu)^2 - N(\\bar{X} - \\mu)^2"}</Tex>.</>,
        <>Lấy kỳ vọng hai vế: <Tex>{"\\sum_{i=1}^N \\mathbb{E}[(X_i - \\mu)^2] - N\\,\\mathbb{E}[(\\bar{X} - \\mu)^2] = N\\sigma^2 - N\\cdot\\frac{\\sigma^2}{N} = (N - 1)\\sigma^2"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          Vì trung bình mẫu <Tex>{"\\bar{X}"}</Tex> tự ôm sát đám điểm mẫu hơn tâm thật <Tex>{"\\mu"}</Tex> một lượng đúng bằng <Tex>{"\\sigma^2/N"}</Tex>, ta phải chia cho <Tex>{"N - 1"}</Tex> để khử độ chệch!
        </>
      ),
    },
    {
      title: "Bẫy Tràn số dưới (Floating-Point Underflow) khi nhân nhiều xác suất nhỏ",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\prod_{k=1}^{1000} p_k \\xrightarrow{\\text{float64}} 0.0, \\qquad \\sum_{k=1}^{1000} \\log p_k > -\\infty",
      sourceNote: "Kỹ thuật bắt buộc trong Naive Bayes & MLE (machinelearningcoban.com)",
      problem: (
        <>
          Một email dài 500 từ, mỗi từ có xác suất xuất hiện <Tex>{"P(w_k \\mid c) \\approx 10^{-3}"}</Tex>. Chuyện gì
          xảy ra trong máy tính nếu bạn lập trình công thức Bayes bằng cách nhân trực tiếp{" "}
          <code>prob *= p_word</code> qua 500 từ? Phải sửa lại bằng kỹ thuật đại số nào để tính được cả tử số lẫn xác
          suất chuẩn hóa?
        </>
      ),
      hint: <>Số dương nhỏ nhất của <code>float64</code> là khoảng <Tex>{"5 \\times 10^{-324}"}</Tex>, trong khi <Tex>{"(10^{-3})^{500} = 10^{-1500}"}</Tex>!</>,
      solutionSteps: [
        <>Ngay tới khoảng từ thứ 108 (<Tex>{"10^{-324}"}</Tex>), biến <code>prob</code> bị làm tròn cứng về <code>0.0</code> cho <strong>mọi lớp c</strong> — phép chia Bayes biến thành <code>0 / 0 = NaN</code>!</>,
        <>Giải pháp 1 (để phân lớp): Chuyển toàn bộ sang không gian <strong>log-probability</strong> <Tex>{"s_c = \\log P(c) + \\sum_{k=1}^{500} \\log P(w_k \\mid c) \\approx -3454"}</Tex> (số âm bình thường, không bao giờ tràn số!).</>,
        <>Giải pháp 2 (nếu cần xác suất chuẩn hóa %): Dùng mẹo <strong>Log-Sum-Exp</strong> với <Tex>{"m = \\max_c s_c"}</Tex>: <Tex>{"P(c \\mid d) = \\frac{\\exp(s_c - m)}{\\sum_{c'} \\exp(s_{c'} - m)}"}</Tex> để số mũ lớn nhất luôn bằng <Tex>{"e^0 = 1"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          Trong code thực tế, <strong>tuyệt đối không nhân dài các xác suất thô</strong> — luôn cộng trong miền <Tex>{"\\log"}</Tex> và chuẩn hóa bằng mẹo dịch đỉnh Log-Sum-Exp.
        </>
      ),
    },
  ],
  takeaways: [
    <>Mọi phép biến đổi xác suất đều bắt nguồn từ Quy tắc Nhân <Tex>{"P(X,Y) = P(X\\mid Y)P(Y)"}</Tex> và Quy tắc Tổng <Tex>{"P(X) = \\sum_y P(X,Y=y)"}</Tex>.</>,
    <>Định lý Bayes cập nhật Tiên nghiệm thành Hậu nghiệm khi có bằng chứng mới; đừng bao giờ bỏ quên tỷ lệ nền <Tex>{"P(Y)"}</Tex> trên các biến cố hiếm!</>,
    <>Ma trận hiệp phương sai <Tex>{"\\boldsymbol{\\Sigma} = \\mathbb{E}[(\\mathbf{x}-\\boldsymbol{\\mu})(\\mathbf{x}-\\boldsymbol{\\mu})^T]"}</Tex> luôn đối xứng nửa xác định dương và đặc trưng cho hình dáng đám mây dữ liệu.</>,
    <>Khi lập trình mô hình xác suất nhiều chiều, luôn làm việc trên <Tex>{"\\log p(\\mathbf{x})"}</Tex> để biến tích thành tổng và triệt tiêu lỗi tràn số dưới (underflow).</>,
  ],
};

export default function ProbabilityLesson() {
  return <CompleteLesson data={data} />;
}
