"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { Callout, P } from "@/components/lesson/Lesson";
import { LabButton, LabShell, Slider } from "@/components/lab/LabShell";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  accuracy,
  confusionMatrix,
  f1Score,
  fpr,
  precision,
  recall,
  rocAuc,
  rocCurve,
  tpr,
  type ScoreLabel,
} from "@/lib/ml/g6";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  prec: {
    label: "Độ chuẩn xác (Precision)",
    desc: "Trong số các mẫu mà mô hình báo DƯƠNG TÍNH, bao nhiêu phần trăm là dương tính thật? Phạt nặng Báo động giả (FP).",
    live: "prec",
    color: ACCENT,
  },
  rec: {
    label: "Độ phủ / Độ nhạy (Recall / TPR)",
    desc: "Trong toàn bộ các ca DƯƠNG TÍNH THẬT ngoài đời, mô hình bắt trúng được bao nhiêu phần trăm? Phạt nặng Bỏ sót bệnh (FN).",
    live: "rec",
    color: GREEN,
  },
  tp: {
    label: "True Positive (TP — Dương tính thật)",
    desc: "Mẫu thực sự thuộc lớp Dương (1) và có điểm số s ≥ τ nên được dự đoán đúng là Dương (1).",
    live: "TP",
    color: GREEN,
  },
  fp: {
    label: "False Positive (FP — Báo động giả / Sai lầm loại I)",
    desc: "Mẫu thực chất là Âm (0) nhưng điểm vượt ngưỡng s ≥ τ nên bị báo nhầm thành Dương (1).",
    live: "FP",
    color: CORAL,
  },
  fn: {
    label: "False Negative (FN — Bỏ sót / Sai lầm loại II)",
    desc: "Mẫu thực sự là Dương (1) nhưng điểm thấp s < τ nên bị lọt lưới thành Âm (0) — cực kỳ nguy hiểm trong tầm soát ung thư!",
    live: "FN",
    color: AMBER,
  },
  tn: {
    label: "True Negative (TN — Âm tính thật)",
    desc: "Mẫu thực sự là Âm (0) và được mô hình loại trừ đúng (s < τ).",
    live: "TN",
    color: INK,
  },
  f1: {
    label: "Điểm F1 (Trung bình điều hòa)",
    desc: "Trung bình điều hòa của Precision và Recall: chỉ cao khi CẢ HAI đại lượng cùng cao; kéo về gần số nhỏ hơn nếu lệch.",
    live: "f1",
    color: PURPLE,
  },
  fprTok: {
    label: "False Positive Rate (FPR — Trục hoành ROC)",
    desc: "Tỷ lệ mẫu Âm bị báo nhầm: FP / (FP + TN) = 1 − Specificity.",
    live: "fprVal",
    color: CORAL,
  },
  auc: {
    label: "Diện tích dưới đường cong ROC (AUC)",
    desc: "Bằng đúng xác suất mô hình chấm điểm một mẫu Dương ngẫu nhiên cao hơn một mẫu Âm ngẫu nhiên — độc lập với ngưỡng τ!",
    live: "auc",
    color: ACCENT,
  },
};

/* ---------------- Deterministic Score Distribution Generator ---------------- */

function generateScoredPopulation(
  nTotal: number,
  posRatio: number,
  dPrime: number,
  seed: number,
): ScoreLabel[] {
  const rand = mulberry32(seed);
  const nPos = Math.max(4, Math.round(nTotal * posRatio));
  const nNeg = Math.max(4, nTotal - nPos);
  const out: ScoreLabel[] = [];

  const randNormal = () => {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  // Map latent Gaussian z through sigmoid into (0, 1)
  const negMean = -0.5 * dPrime;
  const posMean = 0.5 * dPrime;
  const logistic = (z: number) => 1 / (1 + Math.exp(-1.25 * z));

  for (let i = 0; i < nNeg; i++) {
    const z = negMean + randNormal() * 0.95;
    out.push({ score: clamp(logistic(z), 0.005, 0.995), label: 0 });
  }
  for (let i = 0; i < nPos; i++) {
    const z = posMean + randNormal() * 0.95;
    out.push({ score: clamp(logistic(z), 0.005, 0.995), label: 1 });
  }
  return out;
}

/* ---------------- Interactive Threshold, Confusion Matrix & ROC–AUC Lab ---------------- */

function EvaluationMetricsLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [tau, setTau] = useState<number>(0.5);
  const [dPrime, setDPrime] = useState<number>(1.8);
  const [posRatio, setPosRatio] = useState<number>(0.3);
  const [seed, setSeed] = useState<number>(19);

  const distSvgRef = useRef<SVGSVGElement>(null);
  const draggingTau = useRef<boolean>(false);

  const samples = useMemo(
    () => generateScoredPopulation(200, posRatio, dPrime, seed),
    [posRatio, dPrime, seed],
  );

  const cm = useMemo(() => confusionMatrix(samples, tau), [samples, tau]);
  const accVal = useMemo(() => accuracy(cm), [cm]);
  const precVal = useMemo(() => precision(cm), [cm]);
  const recVal = useMemo(() => recall(cm), [cm]);
  const f1Val = useMemo(() => f1Score(cm), [cm]);
  const tprVal = useMemo(() => tpr(cm), [cm]);
  const fprVal = useMemo(() => fpr(cm), [cm]);

  const rocPts = useMemo(() => rocCurve(samples), [samples]);
  const aucVal = useMemo(() => rocAuc(samples), [samples]);

  useEffect(() => {
    store.setValues({
      TP: String(cm.TP),
      FP: String(cm.FP),
      FN: String(cm.FN),
      TN: String(cm.TN),
      prec: `${(precVal * 100).toFixed(1)}%`,
      rec: `${(recVal * 100).toFixed(1)}%`,
      f1: fmt(f1Val, 3),
      fprVal: fmt(fprVal, 3),
      auc: fmt(aucVal, 3),
    });
  }, [store, cm, precVal, recVal, f1Val, fprVal, aucVal]);

  // Smooth analytic density curves on [0, 1] via Jacobian of logistic mapping
  const densityCurves = useMemo(() => {
    const K = 80;
    const negMean = -0.5 * dPrime;
    const posMean = 0.5 * dPrime;
    const sigma = 0.95;
    const nPos = Math.round(200 * posRatio);
    const nNeg = 200 - nPos;

    const evalPdf = (s: number, mu: number, weight: number) => {
      const sc = clamp(s, 0.01, 0.99);
      const z = Math.log(sc / (1 - sc)) / 1.25;
      const dzds = 1 / (1.25 * sc * (1 - sc));
      const gauss =
        Math.exp(-0.5 * Math.pow((z - mu) / sigma, 2)) /
        (sigma * Math.sqrt(2 * Math.PI));
      return weight * gauss * dzds;
    };

    const grid = Array.from({ length: K + 1 }, (_, i) => {
      const s = 0.01 + (0.98 * i) / K;
      return {
        s,
        neg: evalPdf(s, negMean, nNeg / 200),
        pos: evalPdf(s, posMean, nPos / 200),
      };
    });
    const maxY = Math.max(0.5, ...grid.map((g) => Math.max(g.neg, g.pos)));
    return { grid, maxY };
  }, [dPrime, posRatio]);

  // Top Distribution SVG geometry
  const DW = 520;
  const DH = 175;
  const DL = 36;
  const DR = DW - 22;
  const DT = 22;
  const DB = DH - 28;
  const sx = (s: number) => DL + clamp(s, 0, 1) * (DR - DL);

  const updateTauFromPointer = (clientX: number) => {
    const svg = distSvgRef.current;
    if (!svg) return;
    const r = svg.getBoundingClientRect();
    const px = ((clientX - r.left) / r.width) * DW;
    setTau(clamp((px - DL) / (DR - DL), 0.02, 0.98));
  };

  // Build SVG path strings for shaded regions
  const negPathAll = useMemo(() => {
    const mapX = (s: number) => DL + clamp(s, 0, 1) * (DR - DL);
    const mapY = (d: number) => DB - (d / densityCurves.maxY) * (DB - DT);
    const pts = densityCurves.grid.map(
      (g, i) => `${i === 0 ? "M" : "L"}${mapX(g.s).toFixed(1)},${mapY(g.neg).toFixed(1)}`,
    );
    return `${pts.join(" ")} L${mapX(0.99).toFixed(1)},${DB} L${mapX(0.01).toFixed(1)},${DB} Z`;
  }, [DB, DL, DR, DT, densityCurves]);

  const posPathAll = useMemo(() => {
    const mapX = (s: number) => DL + clamp(s, 0, 1) * (DR - DL);
    const mapY = (d: number) => DB - (d / densityCurves.maxY) * (DB - DT);
    const pts = densityCurves.grid.map(
      (g, i) => `${i === 0 ? "M" : "L"}${mapX(g.s).toFixed(1)},${mapY(g.pos).toFixed(1)}`,
    );
    return `${pts.join(" ")} L${mapX(0.99).toFixed(1)},${DB} L${mapX(0.01).toFixed(1)},${DB} Z`;
  }, [DB, DL, DR, DT, densityCurves]);

  // ROC Curve SVG geometry
  const RW = 220;
  const RH = 205;
  const RP = 30;
  const rx = (f: number) => RP + f * (RW - 2 * RP);
  const ry = (t: number) => RH - RP - t * (RH - 2 * RP);

  const rocLinePath = useMemo(
    () =>
      rocPts
        .map((p, i) => `${i === 0 ? "M" : "L"}${rx(p.fpr).toFixed(1)},${ry(p.tpr).toFixed(1)}`)
        .join(" "),
    [rocPts],
  );
  const rocAreaPath = `${rocLinePath} L${rx(1)},${ry(0)} L${rx(0)},${ry(0)} Z`;

  const metricBars = [
    { label: "Accuracy", val: accVal, color: INK, tok: undefined },
    { label: "Precision", val: precVal, color: ACCENT, tok: "prec" },
    { label: "Recall (TPR)", val: recVal, color: GREEN, tok: "rec" },
    { label: "F1-Score", val: f1Val, color: PURPLE, tok: "f1" },
  ];

  return (
    <LabShell
      title="Ngưỡng quyết định τ, Ma trận nhầm lẫn & Đường cong ROC–AUC"
      hint="Kéo trực tiếp vạch ngưỡng τ trên đồ thị phân phối để thấy đánh đổi giữa Báo động giả (FP) và Bỏ sót (FN)!"
      toolbar={
        <>
          <LabButton
            onClick={() => {
              setPosRatio(0.06);
              setDPrime(1.7);
              setTau(0.85);
            }}
          >
            ⚠ Bẫy lệch lớp (6% Dương)
          </LabButton>
          <LabButton
            onClick={() => {
              setPosRatio(0.5);
              setDPrime(2.0);
              setTau(0.5);
            }}
          >
            Cân bằng 50/50
          </LabButton>
          <LabButton onClick={() => setSeed((s) => s + 1)}>↻ Lấy mẫu lại</LabButton>
        </>
      }
      controls={
        <>
          <Slider
            label="Ngưỡng quyết định"
            tex="\tau"
            value={tau}
            min={0.02}
            max={0.98}
            step={0.01}
            onChange={setTau}
          />
          <Slider
            label="Độ tách biệt 2 lớp"
            tex="d'"
            value={dPrime}
            min={0.2}
            max={3.4}
            step={0.1}
            onChange={setDPrime}
          />
          <Slider
            label="Tỷ lệ lớp Dương"
            tex="\pi_+"
            value={posRatio}
            min={0.05}
            max={0.5}
            step={0.01}
            format={(v) => `${Math.round(v * 100)}%`}
            onChange={setPosRatio}
          />

          {/* Live Metric Bars inside Controls */}
          <div className="mt-1 space-y-2 rounded-2xl border border-line bg-paper p-3">
            <div className="font-mono text-[10.5px] uppercase tracking-wider text-muted">
              Thước đo tại ngưỡng τ = {fmt(tau, 2)}
            </div>
            {metricBars.map((m) => {
              const isHi = m.tok && active === m.tok;
              return (
                <div
                  key={m.label}
                  className={`rounded-lg px-1.5 py-0.5 transition-colors ${
                    isHi ? "bg-accent-soft" : ""
                  }`}
                >
                  <div className="mb-1 flex justify-between text-[12px]">
                    <span className="font-medium text-ink-2">{m.label}</span>
                    <span className="font-mono text-ink">{(m.val * 100).toFixed(1)}%</span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-line">
                    <div
                      className="h-full rounded-full transition-all duration-200"
                      style={{ width: `${m.val * 100}%`, background: m.color }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </>
      }
      stats={[
        { label: "Diện tích ROC–AUC", value: fmt(aucVal, 3), tok: "auc", color: ACCENT },
        { label: "Điểm vận hành (FPR, TPR)", value: `(${fmt(fprVal, 2)}, ${fmt(tprVal, 2)})`, tok: "fprTok" },
        {
          label: "Trung bình cộng (P+R)/2",
          value: `${(((precVal + recVal) / 2) * 100).toFixed(1)}%`,
        },
        {
          label: "Trung bình điều hòa F1",
          value: `${(f1Val * 100).toFixed(1)}%`,
          tok: "f1",
          color: PURPLE,
        },
      ]}
    >
      <div className="flex flex-col divide-y divide-line">
        {/* 1. Score Distributions + Draggable Threshold Line */}
        <div className="p-3 sm:p-4">
          <svg
            ref={distSvgRef}
            viewBox={`0 0 ${DW} ${DH}`}
            className="block w-full cursor-ew-resize touch-none select-none"
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              draggingTau.current = true;
              updateTauFromPointer(e.clientX);
            }}
            onPointerMove={(e) => {
              if (draggingTau.current) updateTauFromPointer(e.clientX);
            }}
            onPointerUp={() => {
              draggingTau.current = false;
            }}
            onPointerCancel={() => {
              draggingTau.current = false;
            }}
          >
            <defs>
              <clipPath id="g6-left-tau">
                <rect x={DL} y={0} width={Math.max(0, sx(tau) - DL)} height={DH} />
              </clipPath>
              <clipPath id="g6-right-tau">
                <rect x={sx(tau)} y={0} width={Math.max(0, DR - sx(tau))} height={DH} />
              </clipPath>
            </defs>

            {/* TN (Negative left of tau) */}
            <path d={negPathAll} clipPath="url(#g6-left-tau)" fill="var(--accent)" fillOpacity={0.14} />
            {/* FP (Negative right of tau - False Alarm!) */}
            <path d={negPathAll} clipPath="url(#g6-right-tau)" fill="var(--coral)" fillOpacity={0.34} />
            {/* FN (Positive left of tau - Missed!) */}
            <path d={posPathAll} clipPath="url(#g6-left-tau)" fill="var(--amber)" fillOpacity={0.36} />
            {/* TP (Positive right of tau) */}
            <path d={posPathAll} clipPath="url(#g6-right-tau)" fill="var(--green)" fillOpacity={0.28} />

            {/* Outlines */}
            <path d={negPathAll} fill="none" stroke="var(--accent)" strokeWidth={1.8} />
            <path d={posPathAll} fill="none" stroke="var(--green)" strokeWidth={1.8} />

            {/* Baseline & Ticks */}
            <line x1={DL} y1={DB} x2={DR} y2={DB} stroke="var(--line)" strokeWidth={1.2} />
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <text
                key={t}
                x={sx(t)}
                y={DH - 9}
                textAnchor="middle"
                className="fill-muted font-mono text-[10px]"
              >
                {t.toFixed(2)}
              </text>
            ))}

            {/* Threshold vertical bar */}
            <line
              x1={sx(tau)}
              y1={14}
              x2={sx(tau)}
              y2={DB}
              stroke="var(--ink)"
              strokeWidth={2.4}
              strokeDasharray="4 3"
            />
            <rect
              x={sx(tau) - 34}
              y={4}
              width={68}
              height={18}
              rx={9}
              fill="var(--ink)"
            />
            <text
              x={sx(tau)}
              y={16.5}
              textAnchor="middle"
              className="fill-paper font-mono text-[10px] font-semibold"
            >
              τ = {fmt(tau, 2)}
            </text>

            {/* Labels */}
            <text x={DL + 6} y={16} className="fill-accent font-mono text-[10px]">
              Lớp Âm (0): {samples.filter((s) => s.label === 0).length} mẫu
            </text>
            <text x={DR - 6} y={16} textAnchor="end" className="fill-green font-mono text-[10px]">
              Lớp Dương (1): {samples.filter((s) => s.label === 1).length} mẫu
            </text>
          </svg>
        </div>

        {/* 2. Bottom Split: 2x2 Confusion Matrix + ROC–AUC Curve */}
        <div className="grid items-center gap-4 p-4 sm:grid-cols-2">
          {/* 2x2 Confusion Matrix */}
          <div>
            <div className="mb-2 flex items-center justify-between">
              <span className="font-mono text-[11px] uppercase tracking-wider text-muted">
                Ma trận nhầm lẫn (N = 200)
              </span>
              <span className="font-mono text-[10.5px] text-muted">Dự đoán s ≥ τ</span>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div
                className={`rounded-2xl border p-3 transition-all ${
                  active === "tp"
                    ? "border-green bg-green/20"
                    : "border-green/35 bg-green/10"
                }`}
              >
                <div className="font-mono text-[10px] font-semibold uppercase text-green">
                  TP · Dương thật
                </div>
                <div className="mt-1 font-mono text-2xl font-bold text-ink">{cm.TP}</div>
                <div className="text-[11px] text-muted">Thực Dương · Báo Dương</div>
              </div>

              <div
                className={`rounded-2xl border p-3 transition-all ${
                  active === "fn"
                    ? "border-amber bg-amber/25"
                    : "border-amber/35 bg-amber/10"
                }`}
              >
                <div className="font-mono text-[10px] font-semibold uppercase text-amber">
                  FN · Bỏ sót
                </div>
                <div className="mt-1 font-mono text-2xl font-bold text-ink">{cm.FN}</div>
                <div className="text-[11px] text-muted">Thực Dương · Báo Âm</div>
              </div>

              <div
                className={`rounded-2xl border p-3 transition-all ${
                  active === "fp"
                    ? "border-coral bg-coral-soft"
                    : "border-coral/35 bg-coral-soft/60"
                }`}
              >
                <div className="font-mono text-[10px] font-semibold uppercase text-coral">
                  FP · Báo động giả
                </div>
                <div className="mt-1 font-mono text-2xl font-bold text-ink">{cm.FP}</div>
                <div className="text-[11px] text-muted">Thực Âm · Báo Dương</div>
              </div>

              <div
                className={`rounded-2xl border p-3 transition-all ${
                  active === "tn"
                    ? "border-ink bg-paper-2"
                    : "border-line bg-surface"
                }`}
              >
                <div className="font-mono text-[10px] font-semibold uppercase text-ink-2">
                  TN · Âm thật
                </div>
                <div className="mt-1 font-mono text-2xl font-bold text-ink">{cm.TN}</div>
                <div className="text-[11px] text-muted">Thực Âm · Báo Âm</div>
              </div>
            </div>
          </div>

          {/* ROC Curve with Shaded AUC */}
          <div>
            <div className="mb-1 flex items-center justify-between">
              <span className="font-mono text-[11px] uppercase tracking-wider text-muted">
                Đường cong ROC
              </span>
              <span className="rounded-full bg-accent-soft px-2 py-0.5 font-mono text-[11px] font-semibold text-accent">
                AUC = {fmt(aucVal, 3)}
              </span>
            </div>
            <svg viewBox={`0 0 ${RW} ${RH}`} className="mx-auto block w-full max-w-[235px] select-none">
              <rect
                x={RP}
                y={RH - RP - (RH - 2 * RP)}
                width={RW - 2 * RP}
                height={RH - 2 * RP}
                fill="var(--surface)"
                stroke="var(--line)"
                strokeWidth={1}
              />
              {/* Shaded AUC area */}
              <path
                d={rocAreaPath}
                fill="var(--accent)"
                fillOpacity={active === "auc" ? 0.3 : 0.16}
              />
              {/* Random baseline diagonal */}
              <line
                x1={rx(0)}
                y1={ry(0)}
                x2={rx(1)}
                y2={ry(1)}
                stroke="var(--muted)"
                strokeWidth={1}
                strokeDasharray="4 4"
              />
              {/* Empirical ROC curve */}
              <path
                d={rocLinePath}
                fill="none"
                stroke="var(--accent)"
                strokeWidth={2.2}
                strokeLinejoin="round"
              />

              {/* Crosshairs for current operating point */}
              <line
                x1={rx(fprVal)}
                y1={ry(0)}
                x2={rx(fprVal)}
                y2={ry(tprVal)}
                stroke="var(--coral)"
                strokeWidth={1}
                strokeDasharray="2 2"
              />
              <line
                x1={rx(0)}
                y1={ry(tprVal)}
                x2={rx(fprVal)}
                y2={ry(tprVal)}
                stroke="var(--green)"
                strokeWidth={1}
                strokeDasharray="2 2"
              />
              {/* Live Operating Point */}
              <circle
                cx={rx(fprVal)}
                cy={ry(tprVal)}
                r={5.8}
                fill="var(--coral)"
                stroke="var(--surface)"
                strokeWidth={2}
              />

              <text x={RW / 2} y={RH - 7} textAnchor="middle" className="fill-muted font-mono text-[9.5px]">
                FPR = FP / (FP + TN)
              </text>
              <text
                x={10}
                y={RH / 2}
                textAnchor="middle"
                transform={`rotate(-90 10 ${RH / 2})`}
                className="fill-muted font-mono text-[9.5px]"
              >
                TPR (Recall)
              </text>
              <text x={rx(0)} y={RH - 17} textAnchor="middle" className="fill-muted font-mono text-[8.5px]">
                0
              </text>
              <text x={rx(1)} y={RH - 17} textAnchor="middle" className="fill-muted font-mono text-[8.5px]">
                1
              </text>
            </svg>
          </div>
        </div>
      </div>
    </LabShell>
  );
}

/* ---------------- Pedagogical Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Giả sử bạn xây dựng một hệ thống phát hiện giao dịch thẻ tín dụng gian lận, nơi chỉ có{" "}
        <strong>0.1% giao dịch là gian lận thật</strong> (1 trên 1,000). Một đoạn code &ldquo;ngây thơ&rdquo; chỉ gồm một
        dòng <code className="font-mono text-xs">return 0</code> (luôn phán mọi giao dịch đều hợp lệ!) sẽ đạt ngay{" "}
        <strong>Accuracy = 99.9%</strong> — nhưng thực chất là một mô hình hoàn toàn vô dụng vì để lọt lưới 100% kẻ gian!
      </P>
      <P>
        Chương <em>Đánh giá hệ thống phân lớp</em> (Phần IX, <em>Machine Learning cơ bản</em>) chỉ ra rằng một con số
        Accuracy đơn lẻ che giấu hai loại sai lầm có hậu quả trái ngược nhau: <strong>Báo động giả (FP)</strong> và{" "}
        <strong>Bỏ sót mục tiêu (FN)</strong>. Từ <strong>Ma trận nhầm lẫn (Confusion Matrix)</strong>, ta xây dựng cặp
        thước đo đối trọng <strong>Precision – Recall</strong>, tổng hợp bằng <strong>trung bình điều hòa F1</strong>, và
        đánh giá toàn cục trên mọi ngưỡng cắt bằng <strong>đường cong ROC–AUC</strong>.
      </P>
      <Callout title="Mẹo nhớ tên 4 ô TP, FP, FN, TN không bao giờ nhầm">
        Từ thứ hai (<strong>Positive / Negative</strong>) là <em>phán quyết của mô hình</em>; từ thứ nhất (
        <strong>True / False</strong>) trả lời xem phán quyết đó <em>đúng hay sai</em>! Vậy{" "}
        <strong>False Negative (FN)</strong> nghĩa là mô hình phán Âm tính (Negative), nhưng phán quyết đó Sai (False)
        — tức thực chất bệnh nhân có bệnh mà bị bỏ sót!
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Nghịch lý Accuracy trên dữ liệu mất cân bằng (Skewed Classes)",
      tex: "\\text{Acc} = \\frac{\\text{TP} + \\text{TN}}{N} \\approx \\frac{\\text{TN}}{N} \\text{ khi } N_- \\gg N_+",
      body: "Trong tìm kiếm thông tin, chẩn đoán bệnh hiếm hay dự đoán click quảng cáo (CTR ~1%), lớp Âm chiếm 99%. Accuracy bị lấn át hoàn toàn bởi ô TN nên không phản ánh năng lực phát hiện lớp Dương.",
    },
    {
      title: "Sự đánh đổi không thể tránh giữa Precision và Recall",
      tex: "\\tau \\uparrow \\implies \\text{FP} \\downarrow \\text{ (Precision }\\uparrow\\text{)},\\; \\text{FN} \\uparrow \\text{ (Recall }\\downarrow\\text{)}",
      body: "Tăng ngưỡng τ (chỉ báo khi cực chắc chắn) giúp ít bắt nhầm hơn (Precision cao) nhưng làm bỏ lọt nhiều ca thật (Recall giảm). Hạ ngưỡng τ để 'bắt nhầm còn hơn bỏ sót' giúp Recall tiến tới 100% nhưng Precision tụt dốc.",
    },
    {
      title: "Tổng quát hóa F_β cho bài toán bất đối xứng chi phí",
      tex: "F_\\beta = (1 + \\beta^2)\\frac{P \\cdot R}{\\beta^2 P + R}",
      body: "Khi Recall quan trọng gấp β lần Precision (ví dụ sàng lọc ung thư giai đoạn đầu chọn β = 2 → F₂), ta dùng F_β; ngược lại lọc nội dung cho trẻ em hoặc gợi ý pháp lý cần chắc chắn đúng thì chọn β = 0.5.",
    },
    {
      title: "ROC–AUC vs Precision–Recall AUC",
      tex: "\\text{FPR} = \\frac{\\text{FP}}{\\text{FP} + \\text{TN}} \\quad\\text{vs}\\quad \\text{Precision} = \\frac{\\text{TP}}{\\text{TP} + \\text{FP}}",
      body: "ROC–AUC bất biến với tỷ lệ lệch lớp vì chuẩn hóa theo từng hàng của ma trận nhầm lẫn. Tuy nhiên khi TN khổng lồ (hàng triệu mẫu âm), 1000 ca FP vẫn cho FPR rất nhỏ — lúc đó đường cong PR-AUC khắt khe và thực tế hơn!",
    },
  ],

  formulas: [
    {
      title: "Precision (Độ chuẩn xác) & Recall (Độ phủ / Độ nhạy)",
      caption: "Chạm vào ký hiệu TP, FP, FN để làm sáng từng ô tương ứng trong Ma trận nhầm lẫn của Lab",
      tex: "\\tok{prec}{\\text{Precision}} = \\frac{\\tok{tp}{\\text{TP}}}{\\tok{tp}{\\text{TP}} + \\tok{fp}{\\text{FP}}}, \\qquad \\tok{rec}{\\text{Recall}} = \\frac{\\tok{tp}{\\text{TP}}}{\\tok{tp}{\\text{TP}} + \\tok{fn}{\\text{FN}}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao công thức Precision và Recall đều hoàn toàn <strong>không chứa ô <Tex>{"\\text{TN}"}</Tex></strong>{" "}
              (True Negative)?
            </>
          ),
          answer: (
            <>
              Hãy nghĩ tới Google Search khi bạn tìm một truy vấn: có 50 trang web liên quan và 10 tỷ trang web trên mạng{" "}
              <em>không liên quan</em> (<Tex>{"\\text{TN} \\approx 10^{10}"}</Tex>). Việc công cụ tìm kiếm không hiển thị
              10 tỷ trang rác đó là điều hiển nhiên — nếu đưa <Tex>{"\\text{TN}"}</Tex> vào mẫu số, mọi thước đo sẽ vọt
              lên <Tex>{"99.9999\\%"}</Tex> vô nghĩa! Loại bỏ <Tex>{"\\text{TN}"}</Tex> giúp Precision &amp; Recall tập
              trung hoàn toàn vào lớp Dương quý hiếm.
            </>
          ),
        },
        {
          question: (
            <>
              Khi nào doanh nghiệp ưu tiên tối đa hóa <strong>Precision</strong>, và khi nào ưu tiên tối đa hóa{" "}
              <strong>Recall</strong>?
            </>
          ),
          answer: (
            <>
              Ưu tiên <strong>Precision</strong> khi chi phí của <em>Báo động giả (<Tex>{"\\text{FP}"}</Tex>)</em> rất đắt:
              ví dụ bộ lọc Spam Gmail (nếu đẩy nhầm email hợp đồng quan trọng vào thùng rác <Tex>{"\\text{FP}"}</Tex> thì
              rất tai hại, thà lọt vài thư quảng cáo <Tex>{"\\text{FN}"}</Tex> vào hộp thư đến). Ngược lại, ưu tiên{" "}
              <strong>Recall</strong> khi chi phí <em>Bỏ sót (<Tex>{"\\text{FN}"}</Tex>)</em> chí mạng: tầm soát khối u,
              kiểm tra nứt cánh máy bay, hay rà phá bom mìn!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Vạch trần mô hình có Accuracy 99% bằng Precision & Recall",
          scenario: (
            <>
              Tầm soát 1,000 bệnh nhân (trong đó có 20 ca mắc bệnh hiếm). Mô hình dự đoán 15 người dương tính, trong đó
              chỉ trúng 10 người bệnh thật. Lập Confusion Matrix và tính Accuracy, Precision, Recall.
            </>
          ),
          steps: [
            <>
              Trong 15 ca báo dương có 10 ca đúng <Tex>{"\\implies \\text{TP} = 10"}</Tex> và{" "}
              <Tex>{"\\text{FP} = 15 - 10 = 5"}</Tex>.
            </>,
            <>
              Tổng 20 người bệnh thật mà mới bắt được 10 <Tex>{"\\implies \\text{FN} = 20 - 10 = 10"}</Tex>. Còn lại{" "}
              <Tex>{"\\text{TN} = 980 - 5 = 975"}</Tex>.
            </>,
            <>
              Tính các chỉ số: <Tex>{"\\text{Accuracy} = \\frac{10 + 975}{1000} = 98.5\\%"}</Tex> (trông cực cao!), nhưng{" "}
              <Tex>{"\\text{Precision} = \\frac{10}{15} \\approx 66.7\\%"}</Tex> và{" "}
              <Tex>{"\\text{Recall} = \\frac{10}{20} = 50.0\\%"}</Tex>.
            </>,
          ],
          result: (
            <>
              Dù Accuracy đạt <strong>98.5%</strong>, Recall vạch rõ mô hình đã <strong>bỏ sót tới một nửa (50%)</strong>{" "}
              số bệnh nhân thực sự!
            </>
          ),
        },
        {
          title: "Bẫy đẩy Recall lên 100% một cách gian lận",
          scenario: (
            <>
              Một thí sinh đi thi Kaggle muốn đạt <Tex>{"\\text{Recall} = 100\\%"}</Tex> trên bộ dữ liệu trên nên đặt
              ngưỡng <Tex>{"\\tau = 0"}</Tex> (báo Dương tính cho tất cả 1,000 người!). Chuyện gì xảy ra với Precision?
            </>
          ),
          steps: [
            <>
              Khi dự đoán toàn bộ là Dương: <Tex>{"\\text{TP} = 20,\\; \\text{FN} = 0,\\; \\text{FP} = 980,\\; \\text{TN} = 0"}</Tex>.
            </>,
            <>
              <Tex>{"\\text{Recall} = \\frac{20}{20 + 0} = 100\\%"}</Tex> đúng như ý muốn!
            </>,
            <>
              Nhưng <Tex>{"\\text{Precision} = \\frac{20}{20 + 980} = 2.0\\%"}</Tex> — cứ 50 người bị gọi đi sinh thiết
              thì 49 người khỏe mạnh!
            </>,
          ],
          result: (
            <>
              Không bao giờ báo cáo Recall đơn độc mà thiếu Precision (hoặc FPR)!
            </>
          ),
        },
      ],
    },
    {
      title: "F1-Score — Tại sao bắt buộc dùng Trung bình Điều hòa (Harmonic Mean)?",
      caption: "So sánh trực tiếp dòng (P+R)/2 và F1 trong bảng thống kê bên phải Lab!",
      tex: "\\tok{f1}{F_1} = \\frac{2}{\\dfrac{1}{\\tok{prec}{P}} + \\dfrac{1}{\\tok{rec}{R}}} = \\frac{2\\,\\tok{prec}{P}\\cdot\\tok{rec}{R}}{\\tok{prec}{P} + \\tok{rec}{R}} = \\frac{2\\,\\tok{tp}{\\text{TP}}}{2\\,\\tok{tp}{\\text{TP}} + \\tok{fp}{\\text{FP}} + \\tok{fn}{\\text{FN}}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao người ta không lấy trung bình cộng đơn giản <Tex>{"\\frac{P + R}{2}"}</Tex> mà phải dùng trung bình
              điều hòa <Tex>{"\\frac{2PR}{P+R}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Xét bộ phân lớp ngớ ngẩn &ldquo;báo Dương tất cả&rdquo; ở ví dụ trên: <Tex>{"R = 1.00"}</Tex> và{" "}
              <Tex>{"P = 0.02"}</Tex>. Nếu tính trung bình cộng, nó vẫn được{" "}
              <Tex>{"\\frac{1.00 + 0.02}{2} = 51\\%"}</Tex> điểm! Ngược lại, theo bất đẳng thức{" "}
              <Tex>{"\\min(P, R) \\le F_1 \\le \\sqrt{PR} \\le \\frac{P+R}{2}"}</Tex>, trung bình điều hòa bị kéo sát về{" "}
              <strong>con số nhỏ hơn</strong>: <Tex>{"F_1 = \\frac{2 \\times 0.02 \\times 1}{1.02} \\approx 3.9\\%"}</Tex>{" "}
              — trừng phạt thẳng tay mọi mô hình lệch cực đoan!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "So sánh hai mô hình có cùng Trung bình cộng nhưng F1 khác hẳn",
          scenario: (
            <>
              Mô hình A đạt <Tex>{"(P = 0.90,\\; R = 0.10)"}</Tex>; Mô hình B đạt <Tex>{"(P = 0.50,\\; R = 0.50)"}</Tex>.
              Cả hai đều có <Tex>{"(P+R)/2 = 0.50"}</Tex>. Hãy tính <Tex>{"F_1"}</Tex> cho từng mô hình.
            </>
          ),
          steps: [
            <>
              Mô hình A (cực lệch): <Tex>{"F_1(A) = \\frac{2 \\times 0.90 \\times 0.10}{0.90 + 0.10} = \\frac{0.18}{1.00} = 0.18"}</Tex>.
            </>,
            <>
              Mô hình B (cân bằng): <Tex>{"F_1(B) = \\frac{2 \\times 0.50 \\times 0.50}{0.50 + 0.50} = \\frac{0.50}{1.00} = 0.50"}</Tex>.
            </>,
          ],
          result: (
            <>
              <Tex>{"F_1(B) = 0.50"}</Tex> cao gần gấp 3 lần <Tex>{"F_1(A) = 0.18"}</Tex>, chọn đúng mô hình cân bằng!
            </>
          ),
        },
        {
          title: "Tính nhanh F1 trực tiếp từ TP, FP, FN không cần qua P và R",
          scenario: (
            <>
              Cho <Tex>{"\\text{TP} = 40,\\; \\text{FP} = 10,\\; \\text{FN} = 30,\\; \\text{TN} = 920"}</Tex>. Tính{" "}
              <Tex>{"F_1"}</Tex> chỉ bằng một phân số.
            </>
          ),
          steps: [
            <>
              Áp dụng vế phải của công thức:{" "}
              <Tex>{"F_1 = \\frac{2\\text{TP}}{2\\text{TP} + \\text{FP} + \\text{FN}}"}</Tex>.
            </>,
            <>
              Thay số: <Tex>{"F_1 = \\frac{2 \\times 40}{2 \\times 40 + 10 + 30} = \\frac{80}{120} = \\frac{2}{3} \\approx 66.7\\%"}</Tex>.
            </>,
          ],
          result: (
            <>
              Điểm <Tex>{"F_1 = 66.7\\%"}</Tex> (chú ý <Tex>{"\\text{FP}"}</Tex> và <Tex>{"\\text{FN}"}</Tex> có trọng số
              phạt ngang nhau dưới mẫu số!).
            </>
          ),
        },
      ],
    },
    {
      title: "Đường cong ROC & Ý nghĩa xác suất tuyệt đẹp của AUC",
      caption: "Kéo thanh d' (độ tách biệt 2 phân phối) để xem diện tích màu xanh AUC tiến từ 0.5 lên 1.0",
      tex: "\\tok{rec}{\\text{TPR}(\\tau)} = \\frac{\\text{TP}}{\\text{TP}+\\text{FN}}, \\quad \\tok{fprTok}{\\text{FPR}(\\tau)} = \\frac{\\text{FP}}{\\text{FP}+\\text{TN}}, \\quad \\tok{auc}{\\text{AUC}} = \\int_0^1 \\text{TPR}\\,d(\\text{FPR}) = P\\big(s(\\mathbf{x}^+) > s(\\mathbf{x}^-)\\big)",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao một bộ phân lớp tung đồng xu đoán mò lại luôn vẽ ra đường chéo <Tex>{"\\text{TPR} = \\text{FPR}"}</Tex>{" "}
              với <Tex>{"\\text{AUC} = 0.5"}</Tex>?
            </>
          ),
          answer: (
            <>
              Nếu điểm số <Tex>{"s(\\mathbf{x})"}</Tex> không mang thông tin phân biệt lớp (phân phối điểm lớp Dương và
              lớp Âm trùng khít lên nhau), thì với mọi ngưỡng cắt <Tex>{"\\tau"}</Tex>, nếu có <Tex>{"30\\%"}</Tex> mẫu
              Dương vượt qua <Tex>{"\\tau"}</Tex> (<Tex>{"\\text{TPR} = 0.3"}</Tex>) thì cũng có đúng <Tex>{"30\\%"}</Tex>{" "}
              mẫu Âm vượt qua <Tex>{"\\tau"}</Tex> (<Tex>{"\\text{FPR} = 0.3"}</Tex>). Quỹ tích là đoạn thẳng nối{" "}
              <Tex>{"(0,0)"}</Tex> tới <Tex>{"(1,1)"}</Tex> có diện tích tam giác vuông bằng <Tex>{"\\frac{1}{2}"}</Tex>!
            </>
          ),
        },
        {
          question: (
            <>
              Nếu một mô hình có <Tex>{"\\text{AUC} = 0.15 < 0.5"}</Tex>, có phải mô hình đó vô giá trị không?
            </>
          ),
          answer: (
            <>
              Ngược lại — nó đang phân biệt rất tốt nhưng <strong>bị đảo ngược dấu dự đoán</strong>! Chỉ cần lấy điểm số
              mới <Tex>{"s'(\\mathbf{x}) = 1 - s(\\mathbf{x})"}</Tex> (hoặc đổi nhãn dự đoán 0 thành 1), đường cong ROC
              sẽ lấy đối xứng qua đường chéo và <Tex>{"\\text{AUC}"}</Tex> vọt ngay lên{" "}
              <Tex>{"1 - 0.15 = \\mathbf{0.85}"}</Tex>! Chỉ khi <Tex>{"\\text{AUC} \\approx 0.50"}</Tex> mô hình mới thực
              sự mù tịt.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính chính xác ROC–AUC của 4 mẫu bằng đếm cặp đảo nghịch",
          scenario: (
            <>
              Cho 2 mẫu Dương có điểm <Tex>{"s^+ \\in \\{0.9,\\; 0.4\\}"}</Tex> và 2 mẫu Âm có điểm{" "}
              <Tex>{"s^- \\in \\{0.6,\\; 0.2\\}"}</Tex>. Tính <Tex>{"\\text{AUC}"}</Tex> bằng công thức xác suất{" "}
              <Tex>{"P(s^+ > s^-)"}</Tex> và kiểm tra lại bằng tích phân hình thang.
            </>
          ),
          steps: [
            <>
              Có <Tex>{"2 \\times 2 = 4"}</Tex> cặp <Tex>{"(s^+, s^-)"}</Tex>:{" "}
              <Tex>{"(0.9, 0.6)\\checkmark"}</Tex>, <Tex>{"(0.9, 0.2)\\checkmark"}</Tex>,{" "}
              <Tex>{"(0.4, 0.6)\\times"}</Tex>, <Tex>{"(0.4, 0.2)\\checkmark"}</Tex>. Có 3 trên 4 cặp thỏa{" "}
              <Tex>{"s^+ > s^-"}</Tex>.
            </>,
            <>
              Kiểm tra theo tọa độ <Tex>{"(\\text{FPR}, \\text{TPR})"}</Tex> khi hạ dần <Tex>{"\\tau"}</Tex>:{" "}
              <Tex>{"(0,0) \\to (0, 0.5) \\to (0.5, 0.5) \\to (0.5, 1) \\to (1, 1)"}</Tex>.
            </>,
            <>
              Diện tích dưới đường bậc thang: <Tex>{"0.5 \\times 0.5 + 0.5 \\times 1.0 = 0.25 + 0.50 = 0.75"}</Tex>.
            </>,
          ],
          result: (
            <>
              Hai cách đều cho <Tex>{"\\text{AUC} = \\frac{3}{4} = \\mathbf{0.75}"}</Tex>!
            </>
          ),
        },
        {
          title: "Tính bất biến của ROC–AUC đối với phép biến đổi đơn điệu tăng",
          scenario: (
            <>
              Một mô hình xuất điểm số <Tex>{"z_n \\in \\mathbb{R}"}</Tex> đạt <Tex>{"\\text{AUC} = 0.912"}</Tex>. Nếu ta
              đưa <Tex>{"z_n"}</Tex> qua hàm Sigmoid <Tex>{"\\sigma(z_n)"}</Tex> hoặc nhân dương <Tex>{"5z_n + 10"}</Tex>{" "}
              thì <Tex>{"\\text{AUC}"}</Tex> thay đổi thế nào?
            </>
          ),
          steps: [
            <>
              Vì hàm <Tex>{"\\sigma(z) = (1 + e^{-z})^{-1}"}</Tex> đồng biến ngặt trên toàn <Tex>{"\\mathbb{R}"}</Tex>,
              nên <Tex>{"\\sigma(z^+) > \\sigma(z^-) \\iff z^+ > z^-"}</Tex>.
            </>,
            <>
              Thứ tự xếp hạng (ranking) của toàn bộ các mẫu giữ nguyên 100%, nên tập hợp các điểm{" "}
              <Tex>{"(\\text{FPR}, \\text{TPR})"}</Tex> trên đường cong ROC không hề suy suyển!
            </>,
          ],
          result: (
            <>
              <Tex>{"\\text{AUC}"}</Tex> vẫn bằng đúng <strong>0.912</strong> — AUC chỉ đo chất lượng <em>xếp hạng</em>{" "}
              chứ không đo độ hiệu chuẩn xác suất!
            </>
          ),
        },
      ],
    },
  ],

  lab: <EvaluationMetricsLab />,

  experiments: [
    <>
      Bấm nút <strong>⚠ Bẫy lệch lớp (6% Dương)</strong> trên thanh công cụ: nhìn vào cột thanh ngang bên phải —{" "}
      <strong>Accuracy cao ngất ~94%</strong> nhưng <strong>Recall và F1 tụt thảm hại</strong> vì gần như mọi ca bệnh đều
      rơi vào ô vàng FN!
    </>,
    <>
      Kéo vạch ngưỡng <Tex>{"\\tau"}</Tex> từ phải (<Tex>{"0.95"}</Tex>) sang trái (<Tex>{"0.05"}</Tex>): quan sát chấm
      tròn đỏ trên đồ thị ROC trượt mượt từ góc <Tex>{"(0, 0)"}</Tex> lên đỉnh <Tex>{"(1, 1)"}</Tex> mà{" "}
      <strong>diện tích AUC không hề thay đổi</strong>!
    </>,
    <>
      Kéo <strong>Độ tách biệt <Tex>{"d'"}</Tex></strong> xuống <Tex>{"0.2"}</Tex> (hai chuông gần như chồng khít lên
      nhau): đường cong ROC sập xuống sát đường chéo đứt nét và <Tex>{"\\text{AUC} \\approx 0.55"}</Tex>. Sau đó kéo{" "}
      <Tex>{"d'"}</Tex> lên <Tex>{"3.2"}</Tex> để thấy đường ROC ôm sát góc trên-trái (<Tex>{"\\text{AUC} \\to 0.99"}</Tex>).
    </>,
    <>
      Thử đẩy <Tex>{"\\tau"}</Tex> xuống thật thấp (<Tex>{"\\tau = 0.05"}</Tex>): so sánh dòng{" "}
      <em>Trung bình cộng (P+R)/2</em> (~65%) với <em>Trung bình điều hòa F1</em> (~46%) trong bảng số liệu để thấy F1
      nghiêm khắc hơn hẳn!
    </>,
  ],

  applications: [
    {
      field: "Chẩn đoán Hình ảnh Y khoa",
      title: "Tầm soát hai giai đoạn: High-Recall → High-Precision",
      formulaLink: "\\text{Stage 1: } \\text{TPR} \\ge 99\\% \\longrightarrow \\text{Stage 2: Bác sĩ & Sinh thiết}",
      description:
        "AI đọc X-quang phổi ở tuyến đầu được chỉnh ngưỡng τ thấp để đạt Recall ≥ 99% (không bỏ sót u ác tính), sau đó các ca nghi ngờ được chuyển sang chụp CT chuyên sâu có Precision cao.",
    },
    {
      field: "Tài chính & Thương mại điện tử",
      title: "Chọn ngưỡng τ tối ưu theo Ma trận Chi phí (Cost-Sensitive)",
      formulaLink: "\\tau^* = \\arg\\min_{\\tau}\\big(C_{\\text{FP}}\\cdot\\text{FP}(\\tau) + C_{\\text{FN}}\\cdot\\text{FN}(\\tau)\\big)",
      description:
        "Mỗi giao dịch lọt lưới (FN) làm ngân hàng mất trung bình 5 triệu đồng, trong khi gửi OTP xác minh nhầm (FP) chỉ tốn 500 đồng SMS — từ đường ROC ta tìm ngay điểm tiếp tuyến tối thiểu hóa thiệt hại tiền mặt.",
    },
    {
      field: "Tìm kiếm & Hệ thống Gợi ý",
      title: "Đánh giá đa lớp bằng Macro-F1 vs Micro-F1",
      formulaLink: "\\text{Macro-}F_1 = \\frac{1}{C}\\sum_{c=1}^C F_{1,c}",
      description:
        "Khi phân loại hàng trăm danh mục sản phẩm có số lượng mẫu chênh lệch gấp nghìn lần, Macro-F1 chia đều quyền bình đẳng cho các lớp hiếm thay vì để các lớp phổ biến lấn át như Micro-F1.",
    },
  ],

  exercises: [
    {
      title: "Chứng minh liên hệ giữa F_β và trọng số phạt FP vs FN",
      kind: "Bản chất & Chứng minh",
      formulaTex: "F_\\beta = \\frac{(1 + \\beta^2)\\text{TP}}{(1 + \\beta^2)\\text{TP} + \\beta^2\\text{FN} + \\text{FP}}",
      sourceNote: "Bài tập biến đổi đại số Chương 33 MLCB",
      problem: (
        <>
          Từ định nghĩa trung bình điều hòa có trọng số{" "}
          <Tex>{"\\frac{1}{F_\\beta} = \\frac{1}{1+\\beta^2}\\frac{1}{P} + \\frac{\\beta^2}{1+\\beta^2}\\frac{1}{R}"}</Tex>,
          hãy rút gọn <Tex>{"F_\\beta"}</Tex> theo <Tex>{"\\text{TP}, \\text{FP}, \\text{FN}"}</Tex> và giải thích vì sao
          chọn <Tex>{"\\beta = 2"}</Tex> lại phạt lỗi bỏ sót <Tex>{"\\text{FN}"}</Tex> nặng gấp 4 lần lỗi báo nhầm{" "}
          <Tex>{"\\text{FP}"}</Tex>!
        </>
      ),
      hint: <>Thay <Tex>{"\\frac{1}{P} = \\frac{\\text{TP}+\\text{FP}}{\\text{TP}}"}</Tex> và <Tex>{"\\frac{1}{R} = \\frac{\\text{TP}+\\text{FN}}{\\text{TP}}"}</Tex> vào biểu thức nghịch đảo.</>,
      solutionSteps: [
        <>
          Thay vào vế phải:{" "}
          <Tex>{"\\frac{1}{F_\\beta} = \\frac{\\text{TP} + \\text{FP} + \\beta^2(\\text{TP} + \\text{FN})}{(1 + \\beta^2)\\text{TP}}"}</Tex>.
        </>,
        <>
          Gom các hạng tử chứa <Tex>{"\\text{TP}"}</Tex> trên tử số:{" "}
          <Tex>{"\\frac{(1 + \\beta^2)\\text{TP} + \\beta^2\\text{FN} + \\text{FP}}{(1 + \\beta^2)\\text{TP}}"}</Tex>.
        </>,
        <>
          Nghịch đảo hai vế thu được{" "}
          <Tex>{"F_\\beta = \\frac{(1 + \\beta^2)\\text{TP}}{(1 + \\beta^2)\\text{TP} + \\beta^2\\text{FN} + \\text{FP}}"}</Tex>.
        </>,
        <>
          Khi <Tex>{"\\beta = 2"}</Tex>, hệ số đứng trước <Tex>{"\\text{FN}"}</Tex> dưới mẫu là{" "}
          <Tex>{"\\beta^2 = 4"}</Tex>, trong khi hệ số đứng trước <Tex>{"\\text{FP}"}</Tex> là <Tex>{"1"}</Tex>!
        </>,
      ],
      finalAnswer: (
        <>
          Trong <Tex>{"F_2"}</Tex>, mỗi ca bỏ sót <Tex>{"\\text{FN}"}</Tex> làm giảm điểm tương đương với{" "}
          <strong>4 ca báo động giả <Tex>{"\\text{FP}"}</Tex></strong>.
        </>
      ),
    },
    {
      title: "Phân biệt Macro-Averaging và Micro-Averaging trong phân lớp đa lớp",
      kind: "Tính toán",
      formulaTex: "\\text{Micro-}F_1 \\quad\\text{vs}\\quad \\text{Macro-}F_1",
      sourceNote: "Theo ví dụ Multi-class Evaluation trên machinelearningcoban.com",
      problem: (
        <>
          Cho hệ thống phân loại 2 chủ đề tin tức: Lớp A (phổ biến) có{" "}
          <Tex>{"\\text{TP}_A = 90,\\; \\text{FP}_A = 10,\\; \\text{FN}_A = 10"}</Tex>; Lớp B (hiếm) có{" "}
          <Tex>{"\\text{TP}_B = 1,\\; \\text{FP}_B = 9,\\; \\text{FN}_B = 9"}</Tex>. Hãy tính{" "}
          <strong>Micro-F1</strong> (cộng gộp TP, FP, FN trước) và <strong>Macro-F1</strong> (tính F1 từng lớp rồi lấy
          trung bình).
        </>
      ),
      hint: <>Tính <Tex>{"F_{1,A}"}</Tex> và <Tex>{"F_{1,B}"}</Tex> riêng rẽ, sau đó so với tổng <Tex>{"\\text{TP} = 91,\\; \\text{FP} = 19,\\; \\text{FN} = 19"}</Tex>.</>,
      solutionSteps: [
        <>
          Với lớp A: <Tex>{"P_A = R_A = \\frac{90}{100} = 0.90 \\implies F_{1,A} = 0.90"}</Tex>.
        </>,
        <>
          Với lớp hiếm B: <Tex>{"P_B = R_B = \\frac{1}{10} = 0.10 \\implies F_{1,B} = 0.10"}</Tex> (rất tệ!).
        </>,
        <>
          <strong>Macro-F1</strong>: <Tex>{"\\frac{0.90 + 0.10}{2} = \\mathbf{0.50}"}</Tex> (báo động rõ mô hình làm rất
          kém trên lớp B).
        </>,
        <>
          <strong>Micro-F1</strong>: gộp <Tex>{"\\text{TP}=91,\\; \\text{FP}=19,\\; \\text{FN}=19 \\implies \\text{Micro-}F_1 = \\frac{182}{182 + 38} = \\frac{91}{110} \\approx \\mathbf{0.827}"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          <strong>Micro-F1 = 82.7%</strong> (bị lớp lớn A chi phối), còn <strong>Macro-F1 = 50.0%</strong> (bảo vệ tiếng
          nói của lớp thiểu số B).
        </>
      ),
    },
    {
      title: "Bẫy thực tế: ROC–AUC cao chót vót nhưng triển khai thực tế thất bại thảm hại",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\text{FPR} = 0.01 \\implies \\text{FP} = 0.01 \\times N_-",
      sourceNote: "Nghịch lý Base-Rate Fallacy trong sản phẩm AI",
      problem: (
        <>
          Hệ thống AI quét camera sân bay tìm tội phạm truy nã đạt <Tex>{"\\text{TPR} = 95\\%"}</Tex> tại mức{" "}
          <Tex>{"\\text{FPR} = 1\\%"}</Tex> (<Tex>{"\\text{ROC–AUC} = 0.99"}</Tex>). Mỗi ngày có{" "}
          <Tex>{"100{,}000"}</Tex> hành khách đi qua, trung bình có <Tex>{"2"}</Tex> đối tượng truy nã. Hỏi khi còi báo
          động kêu, xác suất người đó thực sự là tội phạm (Precision) chỉ bằng bao nhiêu phần trăm?
        </>
      ),
      hint: <>Tính số lượng ca <Tex>{"\\text{TP}"}</Tex> và số ca báo nhầm <Tex>{"\\text{FP}"}</Tex> trong một ngày trên 100,000 người!</>,
      solutionSteps: [
        <>
          Số tội phạm bị bắt trúng trung bình mỗi ngày: <Tex>{"\\text{TP} = 2 \\times 0.95 = 1.9"}</Tex> người.
        </>,
        <>
          Số hành khách vô tội bị kêu còi oan với <Tex>{"\\text{FPR} = 1\\%"}</Tex>:{" "}
          <Tex>{"\\text{FP} = 99{,}998 \\times 0.01 \\approx 1{,}000"}</Tex> người mỗi ngày!
        </>,
        <>
          Tính Precision thực tế:{" "}
          <Tex>{"\\text{Precision} = \\frac{1.9}{1.9 + 1000} \\approx 0.0019 = \\mathbf{0.19\\%}"}</Tex>!
        </>,
      ],
      finalAnswer: (
        <>
          Hơn <strong>99.8% tiếng còi báo động là báo giả</strong> làm tê liệt đội an ninh! Với tỷ lệ hiếm{" "}
          <Tex>{"2 / 100{,}000"}</Tex>, cần ép <Tex>{"\\text{FPR} < 10^{-5}"}</Tex> và theo dõi{" "}
          <strong>PR-AUC (Precision–Recall Curve)</strong> thay vì tự mãn với ROC–AUC.
        </>
      ),
    },
  ],

  takeaways: [
    <>
      Đừng bao giờ tin mù quáng vào <strong>Accuracy</strong> khi dữ liệu mất cân bằng lớp; hãy luôn mở{" "}
      <strong>Ma trận nhầm lẫn (Confusion Matrix)</strong> đầu tiên.
    </>,
    <>
      <strong>Precision</strong> đo độ đáng tin cậy khi mô hình báo Dương (<Tex>{"\\text{FP}"}</Tex> thấp);{" "}
      <strong>Recall</strong> đo khả năng quét sạch không bỏ sót mẫu Dương (<Tex>{"\\text{FN}"}</Tex> thấp).
    </>,
    <>
      <strong>F1-Score</strong> là trung bình điều hòa <Tex>{"\\frac{2PR}{P+R}"}</Tex>, buộc cả Precision lẫn Recall phải
      đồng thời cao.
    </>,
    <>
      <strong>ROC–AUC</strong> đo năng lực xếp hạng tổng quát trên mọi ngưỡng <Tex>{"\\tau"}</Tex> (
      <Tex>{"P(s^+ > s^-)"}</Tex>), nhưng khi lớp Dương cực hiếm (<Tex>{"< 1\\%"}</Tex>), hãy kết hợp thêm{" "}
      <strong>PR-AUC</strong> và tối ưu ngưỡng theo chi phí nghiệp vụ thực tế.
    </>,
  ],
};

export default function EvaluationMetricsLesson() {
  return <CompleteLesson data={data} />;
}
