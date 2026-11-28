"use client";

import { useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { Callout, P } from "@/components/lesson/Lesson";
import { LabButton, LabShell, Segmented, Slider } from "@/components/lab/LabShell";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  binaryEntropy,
  gini,
  PLAY_TENNIS_DATA,
  summarizeTennisSplit,
  type TennisAttributeKey,
} from "@/lib/ml/g6";
import { fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const ATTR_META: Record<TennisAttributeKey, { label: string; en: string }> = {
  outlook: { label: "Thời tiết", en: "Outlook" },
  humidity: { label: "Độ ẩm", en: "Humidity" },
  wind: { label: "Gió", en: "Wind" },
  temp: { label: "Nhiệt độ", en: "Temp" },
};

const tokens: Record<string, TokenInfo> = {
  HS: {
    label: "Entropy Shannon H(S)",
    desc: "Đo độ hỗn loạn / bất định thông tin (đơn vị: bit) của tập nhãn S: bằng 0 khi tập thuần khiết 100% một lớp, đạt cực đại log₂(C) khi các lớp chia đều.",
    live: "HS",
    color: ACCENT,
  },
  pc: {
    label: "Tỷ lệ lớp p_c = N_c / |S|",
    desc: "Xác suất thực nghiệm chọn ngẫu nhiên một mẫu trong nút S rơi vào lớp thứ c.",
    live: "pVal",
    color: INK,
  },
  surp: {
    label: "Lượng tin riêng −log₂(p_c)",
    desc: "Độ bất ngờ (self-information) của biến cố có xác suất p_c: sự kiện càng hiếm (p_c nhỏ) thì khi xảy ra mang lượng tin càng lớn.",
    color: PURPLE,
  },
  ig: {
    label: "Information Gain IG(S, A)",
    desc: "Lượng giảm Entropy kỳ vọng sau khi chia tập S theo thuộc tính A. Thuật toán ID3 chọn thuộc tính có IG lớn nhất làm nút phân nhánh!",
    live: "IG",
    color: GREEN,
  },
  rem: {
    label: "Entropy có trọng số sau chia",
    desc: "Trung bình có trọng số H(S_v) của các nhánh con theo tỷ lệ kích thước |S_v| / |S|.",
    live: "remainder",
    color: CORAL,
  },
  weight: {
    label: "Trọng số nhánh |S_v| / |S|",
    desc: "Nhánh chứa càng nhiều mẫu dữ liệu thì độ hỗn loạn của nó càng ảnh hưởng lớn tới tổng kết quả.",
    color: AMBER,
  },
  giniTok: {
    label: "Tạp chất Gini G(S)",
    desc: "Xác suất gán sai nhãn nếu bốc ngẫu nhiên 1 mẫu trong S rồi gán nhãn ngẫu nhiên theo đúng phân phối lớp của S. Dùng trong thuật toán CART.",
    live: "giniVal",
    color: PURPLE,
  },
};

/* ---------------- Dual-Mode Entropy & ID3 Play-Tennis Lab ---------------- */

function DecisionTreesLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [mode, setMode] = useState<"id3" | "curve">("id3");
  const [p, setP] = useState<number>(9 / 14);
  const [selectedAttr, setSelectedAttr] = useState<TennisAttributeKey>("outlook");

  const allSummaries = useMemo(
    () => ({
      outlook: summarizeTennisSplit(PLAY_TENNIS_DATA, "outlook"),
      humidity: summarizeTennisSplit(PLAY_TENNIS_DATA, "humidity"),
      wind: summarizeTennisSplit(PLAY_TENNIS_DATA, "wind"),
      temp: summarizeTennisSplit(PLAY_TENNIS_DATA, "temp"),
    }),
    [],
  );

  const curSplit = allSummaries[selectedAttr];
  const curHCurve = binaryEntropy(p);
  const curGiniCurve = gini([p, 1 - p]);
  const curScaledGini = 2 * curGiniCurve;

  useEffect(() => {
    if (mode === "curve") {
      store.setValues({
        HS: `${fmt(curHCurve, 3)} bit`,
        pVal: fmt(p, 2),
        giniVal: fmt(curGiniCurve, 3),
        IG: `${fmt(allSummaries.outlook.ig, 3)} bit`,
        remainder: `${fmt(allSummaries.outlook.remainder, 3)} bit`,
      });
    } else {
      store.setValues({
        HS: `${fmt(curSplit.parentEntropy, 3)} bit`,
        pVal: "9/14 ≈ 0.64",
        IG: `${fmt(curSplit.ig, 3)} bit (${ATTR_META[selectedAttr].label})`,
        remainder: `${fmt(curSplit.remainder, 3)} bit`,
        giniVal: fmt(gini([9, 5]), 3),
      });
    }
  }, [store, mode, p, curHCurve, curGiniCurve, curSplit, selectedAttr, allSummaries]);

  // Precompute curve points for Mode 1
  const curvePaths = useMemo(() => {
    const W = 500;
    const H = 310;
    const L = 48;
    const R = W - 24;
    const T = 26;
    const B = H - 38;
    const sx = (x: number) => L + x * (R - L);
    const sy = (y: number) => B - y * (B - T);

    const steps = 100;
    const entPts: string[] = [];
    const gini2Pts: string[] = [];
    const gini1Pts: string[] = [];
    const errPts: string[] = [];

    for (let i = 0; i <= steps; i++) {
      const x = i / steps;
      const e = binaryEntropy(x);
      const g = 2 * x * (1 - x);
      const m = 1 - Math.max(x, 1 - x);
      entPts.push(`${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(e).toFixed(1)}`);
      gini2Pts.push(`${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(2 * g).toFixed(1)}`);
      gini1Pts.push(`${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(g).toFixed(1)}`);
      errPts.push(`${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(m).toFixed(1)}`);
    }

    return {
      W,
      H,
      L,
      R,
      T,
      B,
      sx,
      sy,
      entPath: entPts.join(" "),
      gini2Path: gini2Pts.join(" "),
      gini1Path: gini1Pts.join(" "),
      errPath: errPts.join(" "),
    };
  }, []);

  const isWinner = selectedAttr === "outlook";

  return (
    <LabShell
      title="Đường cong Entropy–Gini & Thuật toán ID3 (Bài toán Chơi Tennis)"
      hint={
        mode === "id3"
          ? "Bấm chọn từng thuộc tính ứng viên để xem cây phân nhánh thực tế và lý do Thời tiết (Outlook) thắng cuộc!"
          : "Kéo tỷ lệ lớp p ∈ [0, 1]: cả Entropy và 2·Gini đều đạt đỉnh 1.0 tại p = 0.5 và chạm 0 khi thuần khiết!"
      }
      toolbar={
        <>
          <Segmented
            value={mode}
            onChange={setMode}
            options={[
              { value: "id3", label: "ID3 — Chơi Tennis (14 ngày)" },
              { value: "curve", label: "Đường cong Entropy vs Gini" },
            ]}
          />
          {mode === "curve" && (
            <LabButton onClick={() => setP(0.5)}>Đỉnh hỗn loạn p=0.5</LabButton>
          )}
        </>
      }
      controls={
        mode === "id3" ? (
          <>
            <div>
              <div className="mb-1.5 px-1 font-mono text-[11px] uppercase tracking-wider text-muted">
                Chọn thuộc tính thử làm Nút Gốc
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {(["outlook", "humidity", "wind", "temp"] as TennisAttributeKey[]).map((key) => {
                  const s = allSummaries[key];
                  const selected = selectedAttr === key;
                  const best = key === "outlook";
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setSelectedAttr(key)}
                      className={`flex flex-col items-start rounded-xl border px-3 py-2 text-left transition-all ${
                        selected
                          ? "border-accent bg-accent-soft text-ink shadow-2xs"
                          : "border-line bg-surface text-ink-2 hover:border-ink/30"
                      }`}
                    >
                      <div className="flex w-full items-center justify-between">
                        <span className="text-[12.5px] font-semibold">{ATTR_META[key].label}</span>
                        {best && (
                          <span className="rounded bg-green/20 px-1 font-mono text-[9px] font-bold text-green">
                            MAX
                          </span>
                        )}
                      </div>
                      <span className="mt-0.5 font-mono text-[11px] text-muted">
                        IG = {fmt(s.ig, 3)}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Live IG Ranking Bars */}
            <div className="rounded-2xl border border-line bg-paper p-3">
              <div className="mb-2 font-mono text-[10.5px] uppercase tracking-wider text-muted">
                Bảng xếp hạng Information Gain
              </div>
              <div className="space-y-2">
                {(["outlook", "humidity", "wind", "temp"] as TennisAttributeKey[]).map((key) => {
                  const s = allSummaries[key];
                  const pct = (s.ig / 0.28) * 100;
                  const isSel = selectedAttr === key;
                  return (
                    <div key={key}>
                      <div className="mb-0.5 flex justify-between text-[11.5px]">
                        <span className={isSel ? "font-semibold text-ink" : "text-ink-2"}>
                          {ATTR_META[key].label}
                        </span>
                        <span className="font-mono text-ink">{fmt(s.ig, 3)} bit</span>
                      </div>
                      <div className="h-1.5 overflow-hidden rounded-full bg-line">
                        <div
                          className="h-full rounded-full transition-all duration-300"
                          style={{
                            width: `${pct}%`,
                            background: key === "outlook" ? GREEN : isSel ? ACCENT : "var(--muted)",
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </>
        ) : (
          <>
            <Slider
              label="Tỷ lệ lớp Dương"
              tex="p"
              tok="pc"
              value={p}
              min={0}
              max={1}
              step={0.01}
              onChange={setP}
            />
            <div className="grid grid-cols-2 gap-1.5 pt-1">
              <LabButton onClick={() => setP(0)}>Thuần khiết p=0</LabButton>
              <LabButton onClick={() => setP(9 / 14)}>Gốc Tennis (9/14)</LabButton>
            </div>

            {/* Visual 20-dot Impurity Bucket */}
            <div className="rounded-2xl border border-line bg-paper p-3">
              <div className="mb-2 flex justify-between font-mono text-[10.5px] uppercase tracking-wider text-muted">
                <span>Giỏ 20 mẫu minh họa</span>
                <span>{Math.round(p * 20)} xanh · {20 - Math.round(p * 20)} cam</span>
              </div>
              <div className="grid grid-cols-10 gap-1.5">
                {Array.from({ length: 20 }, (_, idx) => {
                  const isPos = idx < Math.round(p * 20);
                  return (
                    <span
                      key={idx}
                      className="h-3.5 w-3.5 rounded-full transition-colors duration-200"
                      style={{ background: isPos ? ACCENT : CORAL }}
                    />
                  );
                })}
              </div>
            </div>
          </>
        )
      }
      stats={
        mode === "id3"
          ? [
              {
                label: "Entropy gốc H(S)",
                value: `${fmt(curSplit.parentEntropy, 3)} bit`,
                tok: "HS",
                color: ACCENT,
              },
              {
                label: "Phần dư ∑(|Sᵥ|/|S|)H(Sᵥ)",
                value: `${fmt(curSplit.remainder, 3)} bit`,
                tok: "rem",
                color: CORAL,
              },
              {
                label: `IG(S, ${ATTR_META[selectedAttr].label})`,
                value: `${fmt(curSplit.ig, 3)} bit`,
                tok: "ig",
                color: isWinner ? GREEN : AMBER,
              },
              {
                label: "Quyết định của ID3",
                value: isWinner ? "✓ Chọn làm Nút Gốc!" : "Không chọn (< 0.247)",
                color: isWinner ? GREEN : undefined,
              },
            ]
          : [
              { label: "Shannon H(p)", value: `${fmt(curHCurve, 3)} bit`, tok: "HS", color: ACCENT },
              {
                label: "Gini mở rộng 2·G(p)",
                value: fmt(curScaledGini, 3),
                tok: "giniTok",
                color: PURPLE,
              },
              { label: "Gini chuẩn G(p) = 2p(1−p)", value: fmt(curGiniCurve, 3), tok: "giniTok" },
              {
                label: "Lỗi phân lớp 1−max(p,1−p)",
                value: fmt(1 - Math.max(p, 1 - p), 3),
                color: AMBER,
              },
            ]
      }
    >
      {mode === "id3" ? (
        <div className="flex flex-col divide-y divide-line p-4">
          {/* Interactive Tree Split Visualization */}
          <div className="pb-4">
            <svg viewBox="0 0 540 250" className="block w-full select-none">
              {/* Root Node S */}
              <g transform="translate(175, 10)">
                <rect
                  x={0}
                  y={0}
                  width={190}
                  height={62}
                  rx={14}
                  fill="var(--surface)"
                  stroke={active === "HS" ? "var(--accent)" : "var(--ink)"}
                  strokeWidth={active === "HS" ? 2.4 : 1.5}
                />
                <text x={95} y={20} textAnchor="middle" className="fill-ink font-sans text-[12px] font-semibold">
                  Tập gốc S (14 ngày)
                </text>
                <text x={95} y={38} textAnchor="middle" className="fill-ink-2 font-mono text-[11px]">
                  9 Có (+) · 5 Không (−)
                </text>
                <text x={95} y={54} textAnchor="middle" className="fill-accent font-mono text-[10.5px] font-semibold">
                  H(S) = {fmt(curSplit.parentEntropy, 3)} bit
                </text>
              </g>

              {/* Edges & Child Partition Nodes */}
              {curSplit.branches.map((b, idx) => {
                const count = curSplit.branches.length;
                const spacing = count === 2 ? 240 : 172;
                const startX = 270 - ((count - 1) * spacing) / 2;
                const cx = startX + idx * spacing;
                const boxW = count === 2 ? 190 : 156;
                const pure = b.entropy < 1e-6;

                return (
                  <g key={b.value}>
                    {/* Connector line */}
                    <line
                      x1={270}
                      y1={72}
                      x2={cx}
                      y2={132}
                      stroke={pure ? "var(--green)" : "var(--line)"}
                      strokeWidth={pure ? 2.2 : 1.5}
                    />
                    {/* Edge badge: attribute value & weight */}
                    <rect
                      x={(270 + cx) / 2 - 44}
                      y={89}
                      width={88}
                      height={20}
                      rx={10}
                      fill="var(--paper)"
                      stroke="var(--line)"
                    />
                    <text
                      x={(270 + cx) / 2}
                      y={102.5}
                      textAnchor="middle"
                      className="fill-ink font-sans text-[10.5px] font-medium"
                    >
                      {b.value} ({b.total}/14)
                    </text>

                    {/* Child node box */}
                    <g transform={`translate(${cx - boxW / 2}, 132)`}>
                      <rect
                        x={0}
                        y={0}
                        width={boxW}
                        height={104}
                        rx={14}
                        fill={pure ? "var(--surface)" : "var(--paper)"}
                        stroke={
                          pure
                            ? "var(--green)"
                            : active === "rem"
                              ? "var(--coral)"
                              : "var(--line)"
                        }
                        strokeWidth={pure ? 2.2 : 1.4}
                      />
                      <text
                        x={boxW / 2}
                        y={21}
                        textAnchor="middle"
                        className="fill-ink font-sans text-[12px] font-semibold"
                      >
                        {b.value}
                      </text>
                      <text
                        x={boxW / 2}
                        y={39}
                        textAnchor="middle"
                        className="fill-ink-2 font-mono text-[10.5px]"
                      >
                        {b.yes} Có · {b.no} Không
                      </text>

                      {/* Mini stacked class proportion bar */}
                      <rect
                        x={16}
                        y={48}
                        width={boxW - 32}
                        height={8}
                        rx={4}
                        fill="var(--coral)"
                      />
                      <rect
                        x={16}
                        y={48}
                        width={((boxW - 32) * b.yes) / Math.max(1, b.total)}
                        height={8}
                        rx={4}
                        fill="var(--green)"
                      />

                      <text
                        x={boxW / 2}
                        y={74}
                        textAnchor="middle"
                        className={`font-mono text-[11px] font-semibold ${
                          pure ? "fill-green" : "fill-coral"
                        }`}
                      >
                        H = {fmt(b.entropy, 3)} bit
                      </text>
                      <text
                        x={boxW / 2}
                        y={92}
                        textAnchor="middle"
                        className="fill-muted font-mono text-[9.5px]"
                      >
                        {pure
                          ? "★ THUẦN KHIẾT → Nút Lá (Có)!"
                          : `Đóng góp: (${b.total}/14)×${fmt(b.entropy, 2)}`}
                      </text>
                    </g>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* 14-day compact dataset pill matrix */}
          <div className="pt-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-[10.5px] uppercase tracking-wider text-muted">
                Bảng 14 ngày quan sát (machinelearningcoban.com) — nhóm theo {ATTR_META[selectedAttr].label}
              </span>
              <span className="font-mono text-[11px] text-ink">
                IG = {fmt(curSplit.parentEntropy, 3)} − {fmt(curSplit.remainder, 3)} ={" "}
                <strong className="text-green">{fmt(curSplit.ig, 3)} bit</strong>
              </span>
            </div>
            <div className="grid grid-cols-7 gap-1.5 sm:grid-cols-14">
              {PLAY_TENNIS_DATA.map((row) => {
                const yes = row.play === "Có";
                return (
                  <div
                    key={row.day}
                    title={`Ngày ${row.day}: ${row.outlook}, ${row.temp}, Ẩm ${row.humidity}, Gió ${row.wind} → ${row.play}`}
                    className={`flex flex-col items-center rounded-lg border px-1 py-1.5 text-center ${
                      yes
                        ? "border-green/35 bg-green/10 text-ink"
                        : "border-coral/35 bg-coral-soft/60 text-ink"
                    }`}
                  >
                    <span className="font-mono text-[9px] text-muted">D{row.day}</span>
                    <span className="mt-0.5 text-[9.5px] font-semibold leading-tight">
                      {row[selectedAttr].slice(0, 4)}
                    </span>
                    <span
                      className={`mt-0.5 font-mono text-[9px] font-bold ${
                        yes ? "text-green" : "text-coral"
                      }`}
                    >
                      {yes ? "Có" : "Ko"}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      ) : (
        <div className="p-4">
          <svg viewBox={`0 0 ${curvePaths.W} ${curvePaths.H}`} className="block w-full select-none">
            {/* Grid */}
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v}>
                <line
                  x1={curvePaths.sx(v)}
                  y1={curvePaths.T}
                  x2={curvePaths.sx(v)}
                  y2={curvePaths.B}
                  stroke="var(--line)"
                  strokeWidth={v === 0.5 ? 1.1 : 0.7}
                  strokeDasharray={v === 0.5 ? "4 3" : undefined}
                />
                <text
                  x={curvePaths.sx(v)}
                  y={curvePaths.B + 16}
                  textAnchor="middle"
                  className="fill-muted font-mono text-[10px]"
                >
                  {v.toFixed(2)}
                </text>
                <line
                  x1={curvePaths.L}
                  y1={curvePaths.sy(v)}
                  x2={curvePaths.R}
                  y2={curvePaths.sy(v)}
                  stroke="var(--line)"
                  strokeWidth={0.7}
                />
                <text
                  x={curvePaths.L - 8}
                  y={curvePaths.sy(v) + 3.5}
                  textAnchor="end"
                  className="fill-muted font-mono text-[10px]"
                >
                  {v.toFixed(2)}
                </text>
              </g>
            ))}

            {/* Misclassification Error 1 - max(p, 1-p) */}
            <path
              d={curvePaths.errPath}
              fill="none"
              stroke="var(--amber)"
              strokeWidth={1.5}
              strokeDasharray="3 3"
            />
            {/* Unscaled Gini G(p) = 2p(1-p) */}
            <path
              d={curvePaths.gini1Path}
              fill="none"
              stroke="var(--purple)"
              strokeWidth={1.5}
              strokeDasharray="6 4"
              opacity={0.75}
            />
            {/* Scaled Gini 2*G(p) = 4p(1-p) */}
            <path
              d={curvePaths.gini2Path}
              fill="none"
              stroke="var(--purple)"
              strokeWidth={2.3}
            />
            {/* Shannon Entropy H(p) */}
            <path
              d={curvePaths.entPath}
              fill="none"
              stroke="var(--accent)"
              strokeWidth={2.7}
            />

            {/* Current p vertical guide and dots */}
            <line
              x1={curvePaths.sx(p)}
              y1={curvePaths.T}
              x2={curvePaths.sx(p)}
              y2={curvePaths.B}
              stroke="var(--ink)"
              strokeWidth={1.4}
              strokeDasharray="3 3"
            />
            <circle
              cx={curvePaths.sx(p)}
              cy={curvePaths.sy(curHCurve)}
              r={6}
              fill="var(--accent)"
              stroke="var(--surface)"
              strokeWidth={2}
            />
            <circle
              cx={curvePaths.sx(p)}
              cy={curvePaths.sy(curScaledGini)}
              r={5.5}
              fill="var(--purple)"
              stroke="var(--surface)"
              strokeWidth={2}
            />

            {/* Legend */}
            <g transform={`translate(${curvePaths.L + 10}, ${curvePaths.T + 8})`}>
              <rect
                x={-6}
                y={-8}
                width={208}
                height={62}
                rx={10}
                fill="var(--surface)"
                fillOpacity={0.9}
                stroke="var(--line)"
              />
              <line x1={2} y1={4} x2={20} y2={4} stroke="var(--accent)" strokeWidth={2.6} />
              <text x={26} y={7.5} className="fill-ink font-mono text-[10px]">
                Entropy H(p)
              </text>
              <line x1={2} y1={22} x2={20} y2={22} stroke="var(--purple)" strokeWidth={2.3} />
              <text x={26} y={25.5} className="fill-ink font-mono text-[10px]">
                2·Gini(p) = 4p(1−p)
              </text>
              <line
                x1={2}
                y1={40}
                x2={20}
                y2={40}
                stroke="var(--amber)"
                strokeWidth={1.6}
                strokeDasharray="3 3"
              />
              <text x={26} y={43.5} className="fill-muted font-mono text-[10px]">
                Lỗi phân lớp 1−max(p,1−p)
              </text>
            </g>

            <text
              x={(curvePaths.L + curvePaths.R) / 2}
              y={curvePaths.H - 6}
              textAnchor="middle"
              className="fill-ink-2 font-mono text-[11px]"
            >
              Tỷ lệ lớp Dương p = P(y = 1)
            </text>
          </svg>
        </div>
      )}
    </LabShell>
  );
}

/* ---------------- Pedagogical Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Khác với SVM hay Hồi quy Logistic cộng nhân các số thực trong không gian hình học, <strong>Cây quyết định (Decision Tree)</strong>{" "}
        mô phỏng chính xác cách con người chẩn đoán vấn đề qua chuỗi câu hỏi <em>&ldquo;Nếu … Thì …&rdquo;</em> giống trò
        chơi 20 câu hỏi: <em>&ldquo;Hôm nay trời nắng hay mưa? Nếu nắng thì độ ẩm có cao không?&rdquo;</em>.
      </P>
      <P>
        Nhưng trong hàng chục thuộc tính ứng viên, <strong>câu hỏi nào nên được đặt đầu tiên ở Nút Gốc</strong> để cây
        ngắn gọn và phân loại nhanh nhất? Thuật toán <strong>ID3 (Iterative Dichotomiser 3)</strong> của Ross Quinlan
        (được trình bày chi tiết trên <em>machinelearningcoban.com</em> qua bài toán 14 ngày đi chơi Tennis) giải quyết
        bài toán này bằng Lý thuyết Thông tin của Claude Shannon: chọn thuộc tính mang lại{" "}
        <strong>Information Gain lớn nhất</strong> — tức làm giảm độ hỗn loạn <strong>Entropy</strong> mạnh nhất sau
        nhát cắt!
      </P>
      <Callout title="Trực giác chiếc hộp bi và độ hỗn loạn Entropy">
        Một chiếc hộp chứa <strong>100 viên bi toàn màu xanh</strong> có độ bất định bằng <strong>0</strong> (nhắm mắt
        bốc chắc chắn trúng bi xanh). Một hộp chứa <strong>50 bi xanh + 50 bi đỏ</strong> hỗn loạn cực đại (
        <Tex>{"H = 1"}</Tex> bit — tương đương 1 lần tung đồng xu cân đối). Mục tiêu của mỗi nút rẽ nhánh là chia một hộp
        lẫn lộn thành các hộp con càng gần &ldquo;đồng màu&rdquo; càng tốt!
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Thuật toán tham lam đệ quy Top-Down (ID3)",
      tex: "\\text{Nút lá khi } H(S_v) = 0 \\text{ hoặc hết thuộc tính}",
      body: "Tại mỗi nút, ID3 tính IG(S, A) cho mọi thuộc tính chưa dùng, chọn A* lớn nhất để rẽ nhánh, rồi gọi đệ quy xuống từng nhánh S_v cho tới khi nút con thuần khiết (H = 0) hoặc không còn thuộc tính để hỏi.",
    },
    {
      title: "Từ ID3 sang C4.5 và CART",
      tex: "\\text{GainRatio}(S, A) = \\frac{\\text{IG}(S, A)}{\\text{SplitInfo}(S, A)}",
      body: "ID3 chỉ xử lý biến rời rạc và thiên vị thuộc tính nhiều giá trị. C4.5 bổ sung ngưỡng cắt cho biến liên tục (x ≤ t) và chuẩn hóa bằng Gain Ratio; còn CART (scikit-learn) xây cây nhị phân thuần túy với Gini Impurity.",
    },
    {
      title: "Biên phân lớp hình hộp song song trục tọa độ",
      tex: "x_j \\le t_k \\implies \\text{các nhát cắt vuông góc trục}",
      body: "Trên không gian liên tục ℝ², mỗi nút kiểm tra 1 đặc trưng x_j ≤ t tạo ra đường thẳng song song trục tọa độ, chia mặt phẳng thành các hình chữ nhật rời nhau.",
    },
    {
      title: "Hiện tượng Học vẹt (Overfitting) & Cắt tỉa cây (Pruning)",
      tex: "T_{\\max} \\implies H(\\text{lá}) = 0 \\text{ (nhớ luôn nhiễu!)}",
      body: "Nếu để cây mọc tự do đến độ sâu tối đa, mỗi điểm nhiễu sẽ có một nút lá riêng (Train 100%, Test giảm mạnh). Ta khắc phục bằng giới hạn max_depth, min_samples_leaf, hoặc kết hợp thành Random Forest / XGBoost!",
    },
  ],

  formulas: [
    {
      title: "Hàm Entropy Shannon — Thước đo độ hỗn loạn của tập nhãn",
      caption: "Chuyển Lab sang chế độ Đường cong Entropy vs Gini để kiểm chứng H(0) = H(1) = 0 và H(0.5) = 1 bit",
      tex: "\\tok{HS}{H(S)} = -\\sum_{c=1}^{C} \\tok{pc}{p_c}\\,\\log_2 \\tok{pc}{p_c} = \\sum_{c=1}^{C} \\tok{pc}{p_c}\\,\\tok{surp}{\\log_2\\!\\left(\\frac{1}{p_c}\\right)}, \\qquad 0\\log_2 0 \\triangleq 0",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao công thức Entropy lại có dấu trừ và hàm <Tex>{"\\log_2 p_c"}</Tex>, cũng như quy ước{" "}
              <Tex>{"0\\log_2 0 = 0"}</Tex>?
            </>
          ),
          answer: (
            <>
              Vì <Tex>{"0 < p_c \\le 1"}</Tex> nên <Tex>{"\\log_2 p_c \\le 0"}</Tex>; dấu trừ biến <Tex>{"-\\log_2 p_c = \\log_2(1/p_c) \\ge 0"}</Tex>{" "}
              thành số bit tối thiểu trung bình để mã hóa một nhãn theo định lý mã hóa nguồn của Shannon. Còn khi một lớp
              vắng mặt (<Tex>{"p_c \\to 0^+"}</Tex>), áp dụng quy tắc L&apos;Hôpital cho{" "}
              <Tex>{"\\lim_{p \\to 0^+} p \\log_2 p = \\lim_{p \\to 0^+} \\frac{\\ln p}{(\\ln 2)/p} = \\lim_{p \\to 0^+} \\frac{1/p}{-(\\ln 2)/p^2} = 0"}</Tex>{" "}
              — một lớp không tồn tại không thể tạo thêm bất định!
            </>
          ),
        },
        {
          question: (
            <>
              Nếu đổi cơ số logarit từ <Tex>{"\\log_2"}</Tex> (bit) sang logarit tự nhiên <Tex>{"\\ln"}</Tex> (nat) như{" "}
              <em>mlcoban</em> đôi khi viết, cây quyết định ID3 tìm được có thay đổi không?
            </>
          ),
          answer: (
            <>
              <strong>Hoàn toàn không thay đổi!</strong> Vì <Tex>{"\\ln x = (\\ln 2)\\cdot \\log_2 x"}</Tex>, việc đổi cơ
              số chỉ nhân toàn bộ <Tex>{"H(S)"}</Tex> và <Tex>{"\\text{IG}(S, A)"}</Tex> của mọi thuộc tính với cùng một
              hằng số dương <Tex>{"\\ln 2 \\approx 0.693"}</Tex>, nên thứ tự so sánh thuộc tính nào lớn nhất giữ nguyên
              tuyệt đối!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính Entropy tập gốc 14 ngày chơi Tennis (9 Có, 5 Không)",
          scenario: (
            <>
              Trong 14 ngày cuối tuần có <Tex>{"9"}</Tex> ngày đi chơi Tennis (<Tex>{"+"}</Tex>) và <Tex>{"5"}</Tex> ngày
              ở nhà (<Tex>{"-"}</Tex>). Tính <Tex>{"H(S)"}</Tex> theo đơn vị bit.
            </>
          ),
          steps: [
            <>
              Tỷ lệ hai lớp: <Tex>{"p_+ = \\frac{9}{14} \\approx 0.6429"}</Tex> và{" "}
              <Tex>{"p_- = \\frac{5}{14} \\approx 0.3571"}</Tex>.
            </>,
            <>
              Thay vào công thức:{" "}
              <Tex>{"H(S) = -\\frac{9}{14}\\log_2\\frac{9}{14} - \\frac{5}{14}\\log_2\\frac{5}{14}"}</Tex>.
            </>,
            <>
              Tính giá trị số: <Tex>{"-(0.6429)(-0.6374) - (0.3571)(-1.4854) = 0.4098 + 0.5305 = 0.9403"}</Tex> bit.
            </>,
          ],
          result: (
            <>
              Entropy ban đầu là <strong>H(S) ≈ 0.940 bit</strong> (khá gần mức hỗn loạn cực đại 1.000 bit).
            </>
          ),
        },
        {
          title: "Entropy của bài toán phân lớp nhiều hơn 2 lớp (C = 4)",
          scenario: (
            <>
              Một nút chứa 16 mẫu chia đều cho 4 lớp <Tex>{"[4, 4, 4, 4]"}</Tex> so với nút lệch <Tex>{"[12, 4, 0, 0]"}</Tex>.
              Tính Entropy hai nút này.
            </>
          ),
          steps: [
            <>
              Nút đều <Tex>{"[4,4,4,4]"}</Tex>: <Tex>{"p_c = \\frac{1}{4}"}</Tex> cho cả 4 lớp{" "}
              <Tex>{"\\implies H_1 = -4 \\times \\frac{1}{4}\\log_2\\frac{1}{4} = \\log_2 4 = 2.000"}</Tex> bit!
            </>,
            <>
              Nút <Tex>{"[12,4,0,0]"}</Tex>: hai lớp 0 đóng góp 0; còn lại{" "}
              <Tex>{"H_2 = -\\frac{3}{4}\\log_2\\frac{3}{4} - \\frac{1}{4}\\log_2\\frac{1}{4} \\approx 0.311 + 0.500 = 0.811"}</Tex>{" "}
              bit.
            </>,
          ],
          result: (
            <>
              Với <Tex>{"C"}</Tex> lớp, Entropy có thể vượt quá 1 và đạt cực đại bằng <Tex>{"\\log_2 C"}</Tex> bit!
            </>
          ),
        },
      ],
    },
    {
      title: "Information Gain — Độ lợi thông tin khi phân nhánh theo thuộc tính A",
      caption: "Bấm vào 4 nút thuộc tính trong Lab để đối chiếu từng con số với công thức dưới đây",
      tex: "\\tok{ig}{\\text{IG}(S, A)} = \\tok{HS}{H(S)} - \\tok{rem}{\\sum_{v \\in \\text{Values}(A)} \\tok{weight}{\\frac{|S_v|}{|S|}}\\,H(S_v)}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao Information Gain <Tex>{"\\text{IG}(S, A)"}</Tex> luôn không âm (<Tex>{"\\text{IG}(S, A) \\ge 0"}</Tex>)
              với mọi cách chia tập dữ liệu?
            </>
          ),
          answer: (
            <>
              Vì hàm <Tex>{"H(\\mathbf{p})"}</Tex> là một <strong>hàm lõm chặt (strictly concave)</strong> theo vector
              phân phối xác suất <Tex>{"\\mathbf{p}"}</Tex> (đạo hàm bậc hai <Tex>{"H''(p) = -\\frac{1}{p(1-p)\\ln 2} < 0"}</Tex>).
              Mà phân phối gốc là trung bình có trọng số của các nhánh con{" "}
              <Tex>{"\\mathbf{p}_S = \\sum_v \\frac{|S_v|}{|S|}\\mathbf{p}_{S_v}"}</Tex>, nên theo{" "}
              <strong>Bất đẳng thức Jensen</strong>:{" "}
              <Tex>{"H(S) \\ge \\sum_v \\frac{|S_v|}{|S|} H(S_v)"}</Tex>. Dấu bằng (<Tex>{"\\text{IG} = 0"}</Tex>) chỉ
              xảy ra khi mọi nhánh con có tỷ lệ lớp giống hệt tập cha (thuộc tính vô thưởng vô phạt)!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính chi tiết IG(S, Thời tiết) = 0.247 bit (Nút gốc chiến thắng)",
          scenario: (
            <>
              Chia 14 ngày theo <Tex>{"A = \\text{Thời tiết}"}</Tex> được 3 nhánh: <em>Nắng</em> (2 Có, 3 Không),{" "}
              <em>Nhiều mây</em> (4 Có, 0 Không), và <em>Mưa</em> (3 Có, 2 Không). Tính <Tex>{"\\text{IG}(S, \\text{Thời tiết})"}</Tex>.
            </>
          ),
          steps: [
            <>
              Entropy từng nhánh: <Tex>{"H(\\text{Nắng}) = H(\\frac{2}{5}, \\frac{3}{5}) \\approx 0.971"}</Tex>;{" "}
              <Tex>{"H(\\text{Nhiều mây}) = H(1, 0) = 0"}</Tex>; <Tex>{"H(\\text{Mưa}) = H(\\frac{3}{5}, \\frac{2}{5}) \\approx 0.971"}</Tex>.
            </>,
            <>
              Tính phần dư có trọng số:{" "}
              <Tex>{"\\frac{5}{14}(0.971) + \\frac{4}{14}(0) + \\frac{5}{14}(0.971) = \\frac{10}{14}(0.971) \\approx 0.6935"}</Tex>{" "}
              bit.
            </>,
            <>
              Độ lợi thông tin: <Tex>{"\\text{IG} = 0.9403 - 0.6935 = 0.2468 \\approx 0.247"}</Tex> bit.
            </>,
          ],
          result: (
            <>
              Nhờ nhánh <em>Nhiều mây</em> thuần khiết tuyệt đối (<Tex>{"H = 0"}</Tex>), <strong>Thời tiết</strong> đạt{" "}
              <Tex>{"\\text{IG} \\approx 0.247"}</Tex> cao nhất trong 4 thuộc tính!
            </>
          ),
        },
        {
          title: "Bước đệ quy tiếp theo của ID3 dưới nhánh 'Nắng' (5 ngày)",
          scenario: (
            <>
              Xét riêng 5 ngày <em>Trời Nắng</em> (Ngày 1, 2, 8, 9, 11: gồm 2 Có, 3 Không; <Tex>{"H = 0.971"}</Tex>). Thử
              chia tiếp theo <strong>Độ ẩm</strong>: <em>Ẩm Cao</em> có Ngày {`{1, 2, 8}`} (0 Có, 3 Không);{" "}
              <em>Ẩm Bình thường</em> có Ngày {`{9, 11}`} (2 Có, 0 Không).
            </>
          ),
          steps: [
            <>
              Cả hai nhánh con đều thuần khiết 100%: <Tex>{"H(\\text{Ẩm Cao}) = 0"}</Tex> và{" "}
              <Tex>{"H(\\text{Ẩm Bình thường}) = 0"}</Tex>!
            </>,
            <>
              Phần dư bằng <Tex>{"\\frac{3}{5}(0) + \\frac{2}{5}(0) = 0"}</Tex>.
            </>,
            <>
              <Tex>{"\\text{IG}(S_{\\text{Nắng}}, \\text{Độ ẩm}) = 0.971 - 0 = 0.971"}</Tex> bit (đạt mức tối đa có thể!).
            </>,
          ],
          result: (
            <>
              Dưới nhánh <em>Nắng</em>, ID3 chọn ngay <strong>Độ ẩm</strong> và kết thúc bằng 2 nút lá hoàn hảo!
            </>
          ),
        },
      ],
    },
    {
      title: "Tạp chất Gini (Gini Impurity) trong thuật toán CART",
      caption: "Xấp xỉ đa thức bậc hai siêu nhanh của Entropy mà không cần tính hàm logarit",
      tex: "\\tok{giniTok}{G(S)} = \\sum_{c=1}^{C} \\tok{pc}{p_c}(1 - \\tok{pc}{p_c}) = 1 - \\sum_{c=1}^{C} \\tok{pc}{p_c}^2, \\qquad G_{\\text{nhị phân}}(p) = 2p(1-p)",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao đường cong <Tex>{"2\\cdot G(p) = 4p(1-p)"}</Tex> lại có hình dáng gần như trùng khít với{" "}
              <Tex>{"H(p)"}</Tex>, và tại sao <code className="font-mono text-xs">scikit-learn</code> đặt{" "}
              <code className="font-mono text-xs">criterion=&apos;gini&apos;</code> làm mặc định?
            </>
          ),
          answer: (
            <>
              Khai triển Taylor bậc nhất của <Tex>{"-\\ln p"}</Tex> quanh <Tex>{"p = 1"}</Tex> chính là{" "}
              <Tex>{"-\\ln p \\approx 1 - p"}</Tex>! Thay vào <Tex>{"-\\sum p_c \\ln p_c"}</Tex> ta thu được ngay{" "}
              <Tex>{"\\sum p_c(1 - p_c) = 1 - \\sum p_c^2"}</Tex>! Trong hơn 98% trường hợp thực tế, Gini và Entropy chọn
              cùng một nhát cắt như nhau, nhưng Gini chỉ dùng phép nhân bình phương thay vì gọi lệnh{" "}
              <code className="font-mono text-xs">Math.log2</code> trên hàng triệu ngưỡng cắt liên tục!
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao người ta không dùng trực tiếp <em>Lỗi phân lớp <Tex>{"E(p) = 1 - \\max(p, 1-p)"}</Tex></em> làm hàm
              chọn nhát cắt khi xây dựng cây?
            </>
          ),
          answer: (
            <>
              Nhìn vào đường gấp khúc màu vàng trong Lab: <Tex>{"E(p)"}</Tex> là hàm tuyến tính từng đoạn (không lõm{" "}
              <em>chặt</em>!). Giả sử nút cha <Tex>{"(40+, 40-)"}</Tex> có lỗi <Tex>{"50\\%"}</Tex> tách thành nhánh 1{" "}
              <Tex>{"(30+, 10-)"}</Tex> và nhánh 2 <Tex>{"(10+, 30-)"}</Tex> (lỗi <Tex>{"25\\%"}</Tex> rất tốt), nhưng nếu
              tách thành <Tex>{"(20+, 40-)"}</Tex> và <Tex>{"(20+, 0-)"}</Tex> (có hẳn 1 nhánh thuần khiết!) thì đối với
              một số tỷ lệ lệch, <Tex>{"E(p)"}</Tex> cho độ giảm lỗi <strong>bằng 0</strong> khiến cây bị kẹt cứng không
              chịu lớn tiếp! Entropy và Gini lõm chặt nên luôn thưởng điểm cho nhánh thuần khiết hơn.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính Gini Impurity và Gini Gain cho thuộc tính Độ ẩm",
          scenario: (
            <>
              Trên 14 ngày Tennis (<Tex>{"9+, 5-"}</Tex>), thuộc tính <strong>Độ ẩm</strong> chia thành <em>Cao</em> (
              <Tex>{"3+, 4-"}</Tex>) và <em>Bình thường</em> (<Tex>{"6+, 1-"}</Tex>). Tính độ giảm tạp chất Gini{" "}
              <Tex>{"\\Delta G"}</Tex>.
            </>
          ),
          steps: [
            <>
              Gini gốc: <Tex>{"G(S) = 1 - \\left(\\frac{9}{14}\\right)^2 - \\left(\\frac{5}{14}\\right)^2 = 1 - \\frac{81 + 25}{196} = \\frac{90}{196} \\approx 0.4592"}</Tex>.
            </>,
            <>
              Hai nhánh con: <Tex>{"G(\\text{Cao}) = 1 - \\frac{9 + 16}{49} = \\frac{24}{49} \\approx 0.4898"}</Tex>;{" "}
              <Tex>{"G(\\text{BT}) = 1 - \\frac{36 + 1}{49} = \\frac{12}{49} \\approx 0.2449"}</Tex>.
            </>,
            <>
              Độ giảm Gini: <Tex>{"\\Delta G = 0.4592 - \\left[\\frac{7}{14}(0.4898) + \\frac{7}{14}(0.2449)\\right] = 0.4592 - 0.3673 = 0.0918"}</Tex>.
            </>,
          ],
          result: (
            <>
              Độ giảm tạp chất Gini là <strong>0.0918</strong>.
            </>
          ),
        },
        {
          title: "Chứng minh trường hợp Lỗi phân lớp mù tịt (ΔE = 0) nhưng IG > 0",
          scenario: (
            <>
              Cho nút cha gồm <Tex>{"80"}</Tex> mẫu Dương và <Tex>{"20"}</Tex> mẫu Âm (<Tex>{"80+, 20-"}</Tex>). Xét nhát
              cắt tạo nhánh trái <Tex>{"(50+, 0-)"}</Tex> (thuần khiết 100%!) và nhánh phải <Tex>{"(30+, 20-)"}</Tex>.
            </>
          ),
          steps: [
            <>
              Theo Lỗi phân lớp <Tex>{"E"}</Tex>: nút cha đoán Dương sai <Tex>{"20/100 = 0.20"}</Tex>. Sau khi chia, cả 2
              nhánh đều có đa số Dương nên tổng lỗi vẫn là <Tex>{"(0 + 20)/100 = 0.20 \\implies \\Delta E = 0"}</Tex>!
            </>,
            <>
              Theo Gini: <Tex>{"G_{\\text{cha}} = 2(0.8)(0.2) = 0.32"}</Tex>; sau chia là{" "}
              <Tex>{"0.5(0) + 0.5 \\times 2(0.6)(0.4) = 0.24 \\implies \\Delta G = +0.08 > 0"}</Tex>!
            </>,
          ],
          result: (
            <>
              Gini &amp; Entropy nhận ra ngay bước tiến lớn hướng tới độ thuần khiết trong khi Misclassification Error bỏ
              lỡ hoàn toàn!
            </>
          ),
        },
      ],
    },
  ],

  lab: <DecisionTreesLab />,

  experiments: [
    <>
      Ở chế độ <strong>ID3 — Chơi Tennis</strong>, lần lượt bấm qua 4 thuộc tính <em>Thời tiết, Độ ẩm, Gió, Nhiệt độ</em>:
      quan sát duy nhất <strong>Thời tiết</strong> sinh ra một hộp con màu xanh lá <em>Nhiều mây (4 Có · 0 Không)</em>{" "}
      có <Tex>{"H = 0.000"}</Tex> bit, kéo vọt <Tex>{"\\text{IG}"}</Tex> lên <Tex>{"0.247"}</Tex> bit!
    </>,
    <>
      Nhìn vào thuộc tính <strong>Nhiệt độ</strong>: dù chia ra tới 3 nhánh (<em>Nóng, Ấm, Mát</em>), nhánh nào cũng bị
      pha trộn Có/Không ngang ngửa nhau nên <Tex>{"\\text{IG}"}</Tex> chỉ đạt vỏn vẹn <Tex>{"0.029"}</Tex> bit (đứng bét!).
    </>,
    <>
      Chuyển sang tab <strong>Đường cong Entropy vs Gini</strong>, kéo <Tex>{"p"}</Tex> chạy từ <Tex>{"0"}</Tex> tới{" "}
      <Tex>{"1"}</Tex>: nhận xét xem đường xanh <Tex>{"H(p)"}</Tex> và đường tím <Tex>{"2\\cdot\\text{Gini}(p)"}</Tex>{" "}
      bám sát nhau chặt đến mức nào!
    </>,
    <>
      Bấm nút <strong>Gốc Tennis (9/14)</strong> ở chế độ đường cong: kiểm tra ngay trên đồ thị tại{" "}
      <Tex>{"p \\approx 0.64"}</Tex> giá trị <Tex>{"H(p) = 0.940"}</Tex> bit trùng khớp 100% với tập gốc của bài toán
      Tennis!
    </>,
  ],

  applications: [
    {
      field: "Dữ liệu Dạng bảng (Tabular Data)",
      title: "Nền móng của Random Forest, XGBoost & LightGBM",
      formulaLink: "F(\\mathbf{x}) = \\sum_{m=1}^{M} \\eta\\, T_m(\\mathbf{x})",
      description:
        "Mọi thuật toán thống trị các cuộc thi dữ liệu bảng (chấm điểm tín dụng ngân hàng, dự báo rời bỏ khách hàng, định giá bảo hiểm) đều ghép hàng trăm cây quyết định làm bộ học cơ sở.",
    },
    {
      field: "Y tế & Tuân thủ Pháp lý (Explainable AI)",
      title: "Phác đồ lâm sàng minh bạch giải thích được 100%",
      formulaLink: "\\text{Troponin} > 0.04 \\land \\text{ST-segment} \\implies \\text{Nguy cơ cao}",
      description:
        "Trong cấp cứu tim mạch hay phê duyệt khoản vay theo quy định kiểm toán, một cây quyết định nông cho phép in ra chính xác chuỗi lý do dẫn tới quyết định thay vì hộp đen khó kiểm chứng.",
    },
    {
      field: "Hệ thống Cơ sở dữ liệu & Game AI",
      title: "Phân vùng không gian KD-Tree / BSP Tree",
      formulaLink: "x_d \\le \\text{median}(S_d) \\implies \\mathcal{O}(\\log N)",
      description:
        "Ý tưởng chia đệ quy không gian bằng các nhát cắt song song trục tạo nên cấu trúc KD-Tree giúp tăng tốc tìm kiếm láng giềng gần nhất và dựng hình đồ họa 3D thời gian thực.",
    },
  ],

  exercises: [
    {
      title: "Hoàn thiện toàn bộ Cây quyết định ID3 cho bài toán 14 ngày Chơi Tennis",
      kind: "Tính toán",
      formulaTex: "\\text{Thời tiết} = \\text{Mưa} \\implies \\text{Hỏi thuộc tính nào tiếp?}",
      sourceNote: "Bài tập hoàn chỉnh ví dụ ID3 trên machinelearningcoban.com",
      problem: (
        <>
          Ta đã biết nút gốc là <strong>Thời tiết</strong>: nhánh <em>Nhiều mây</em> ra lá <strong>Có</strong>, nhánh{" "}
          <em>Nắng</em> hỏi tiếp <strong>Độ ẩm</strong>. Hãy xét nhánh thứ ba: 5 ngày <strong>Trời Mưa</strong> (Ngày 4,
          5, 6, 10, 14 — gồm 3 Có, 2 Không). Giữa <strong>Gió</strong> và <strong>Nhiệt độ</strong>, ID3 sẽ chọn thuộc
          tính nào để tách nốt nhánh <em>Mưa</em>?
        </>
      ),
      hint: <>Kiểm tra cột Gió của 5 ngày Mưa: Ngày 4 (Yếu→Có), Ngày 5 (Yếu→Có), Ngày 10 (Yếu→Có), Ngày 6 (Mạnh→Không), Ngày 14 (Mạnh→Không)!</>,
      solutionSteps: [
        <>
          Entropy tại nút con <Tex>{"S_{\\text{Mưa}}"}</Tex> (3 Có, 2 Không) là{" "}
          <Tex>{"H(S_{\\text{Mưa}}) = H(\\frac{3}{5}, \\frac{2}{5}) \\approx 0.971"}</Tex> bit.
        </>,
        <>
          Nếu chia theo <strong>Gió</strong>: <em>Gió Yếu</em> gồm Ngày {`{4, 5, 10}`} <Tex>{"\\to"}</Tex> cả 3 đều{" "}
          <strong>Có</strong> (<Tex>{"3+, 0- \\implies H = 0"}</Tex>); <em>Gió Mạnh</em> gồm Ngày {`{6, 14}`}{" "}
          <Tex>{"\\to"}</Tex> cả 2 đều <strong>Không</strong> (<Tex>{"0+, 2- \\implies H = 0"}</Tex>)!
        </>,
        <>
          Suy ra <Tex>{"\\text{IG}(S_{\\text{Mưa}}, \\text{Gió}) = 0.971 - 0 = 0.971"}</Tex> bit (tối đa tuyệt đối!).
        </>,
        <>
          (Kiểm tra thêm <em>Nhiệt độ</em>: Ấm có Ngày 4+, 10+, 14−; Mát có Ngày 5+, 6− — cả 2 nhánh đều lẫn lộn nên{" "}
          <Tex>{"\\text{IG} \\approx 0.020 \\ll 0.971"}</Tex>).
        </>,
      ],
      finalAnswer: (
        <>
          Nhánh <em>Mưa</em> chọn <strong>Gió</strong> (Gió Yếu <Tex>{"\\to"}</Tex> <strong>Có</strong>, Gió Mạnh{" "}
          <Tex>{"\\to"}</Tex> <strong>Không</strong>) — hoàn tất cây quyết định cao đúng 2 tầng đạt 100% độ chính xác!
        </>
      ),
    },
    {
      title: "Bẫy kinh điển của ID3: Đưa cột 'Mã số ngày (Day ID)' hoặc 'Số CCCD' vào tập đặc trưng!",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\text{IG}(S, \\text{DayID}) = H(S) - \\sum_{i=1}^{14} \\frac{1}{14}\\underbrace{H(S_i)}_{=0} = H(S)!",
      sourceNote: "Lý do ra đời của thuật toán C4.5 (Gain Ratio)",
      problem: (
        <>
          Giả sử một sinh viên quên xóa cột <code className="font-mono text-xs">Day</code> (<Tex>{"1, 2, \\dots, 14"}</Tex>)
          khi đưa bảng dữ liệu Tennis vào thuật toán ID3 nguyên bản. Tính <Tex>{"\\text{IG}(S, \\text{Day})"}</Tex> và
          giải thích tại sao cây thu được lại thảm họa trên dữ liệu ngày thứ 15! C4.5 sửa lỗi này bằng công thức gì?
        </>
      ),
      hint: <>Mỗi giá trị <code className="font-mono text-xs">Day = i</code> chỉ chứa đúng 1 dòng dữ liệu duy nhất — Entropy của tập 1 phần tử bằng bao nhiêu?</>,
      solutionSteps: [
        <>
          Cột <code className="font-mono text-xs">Day</code> chia 14 mẫu thành <strong>14 nhánh con</strong>, mỗi nhánh{" "}
          <Tex>{"S_i"}</Tex> chỉ chứa đúng <Tex>{"1"}</Tex> mẫu (hoặc <Tex>{"1+,0-"}</Tex> hoặc <Tex>{"0+,1-"}</Tex>) nên{" "}
          <Tex>{"H(S_i) = 0"}</Tex> với mọi <Tex>{"i = 1,\\dots,14"}</Tex>!
        </>,
        <>
          Do đó <Tex>{"\\text{IG}(S, \\text{Day}) = H(S) - 0 = \\mathbf{0.940}"}</Tex> bit — đè bẹp{" "}
          <em>Thời tiết</em> (<Tex>{"0.247"}</Tex> bit)! ID3 lập tức chọn <code className="font-mono text-xs">Day</code>{" "}
          làm gốc, tạo cây 14 nhánh học vẹt từng ngày và hoàn toàn bất lực trước <code className="font-mono text-xs">Day = 15</code>!
        </>,
        <>
          Thuật toán <strong>C4.5</strong> chia phạt cho <em>Intrinsic Split Information</em>:{" "}
          <Tex>{"\\text{SplitInfo}(S, \\text{Day}) = -\\sum_{i=1}^{14}\\frac{1}{14}\\log_2\\frac{1}{14} = \\log_2 14 \\approx 3.807"}</Tex>{" "}
          bit, kéo <Tex>{"\\text{GainRatio} = \\frac{0.940}{3.807} \\approx 0.247"}</Tex> tụt xuống và ưu tiên các thuộc
          tính khái quát hóa tốt!
        </>,
      ],
      finalAnswer: (
        <>
          Information Gain cực kỳ thiên vị thuộc tính có nhiều giá trị rời rạc (ID, mã bưu điện, timestamp): phải loại bỏ
          cột định danh trước khi train và dùng <strong>Gain Ratio (C4.5)</strong> hoặc giới hạn{" "}
          <code className="font-mono text-xs">min_samples_leaf</code>!
        </>
      ),
    },
    {
      title: "Tại sao Cây quyết định không cần chuẩn hóa đặc trưng nhưng lại bó tay trước đường chéo y = x?",
      kind: "Bản chất & Chứng minh",
      formulaTex: "x_1 > x_2 \\iff x_1 - x_2 > 0",
      sourceNote: "So sánh hình học Decision Tree vs Linear Models",
      problem: (
        <>
          (a) Nếu nhân cột thu nhập <Tex>{"x_2"}</Tex> lên 1,000 lần (đổi từ triệu đồng sang nghìn đồng), cấu trúc cây
          quyết định có thay đổi không? (b) Ngược lại, nếu biên thật trong <Tex>{"\\mathbb{R}^2"}</Tex> là đường phân
          giác <Tex>{"x_2 = x_1"}</Tex>, cây quyết định gặp khó khăn gì so với Logistic Regression / SVM?
        </>
      ),
      hint: <>Xét thứ tự sắp xếp mẫu khi nhân hằng số dương, và hình dáng nhát cắt bậc thang xấp xỉ đường chéo 45°.</>,
      solutionSteps: [
        <>
          (a) Cây quyết định chỉ dựa trên phép so sánh thứ tự <Tex>{"x_2 \\le t"}</Tex>. Khi nhân dương{" "}
          <Tex>{"1000 x_2 \\le 1000 t"}</Tex>, mọi tập con phân hoạch <Tex>{"S_{\\text{trái}}, S_{\\text{phải}}"}</Tex>{" "}
          và giá trị Entropy/Gini giữ nguyên 100%! Do đó Cây quyết định <strong>bất biến với mọi phép biến đổi đơn điệu tăng</strong>{" "}
          (không cần <code className="font-mono text-xs">StandardScaler</code>!).
        </>,
        <>
          (b) Với biên chéo <Tex>{"x_2 = x_1"}</Tex>, vì mỗi nút chỉ cắt được 1 biến (<Tex>{"x_1 \\le t_1"}</Tex> thẳng
          đứng hoặc <Tex>{"x_2 \\le t_2"}</Tex> nằm ngang), cây buộc phải xấp xỉ đường chéo bằng một{" "}
          <strong>đường bậc thang răng cưa</strong> gồm rất nhiều tầng nút lồng nhau — tốn nhiều mẫu và tổng quát hóa kém
          xa 1 đường thẳng duy nhất của SVM!
        </>,
      ],
      finalAnswer: (
        <>
          Cây quyết định <strong>không cần Feature Scaling</strong>, nhưng kém hiệu quả khi biên phụ thuộc tổ hợp tuyến
          tính nghiêng (khắc phục bằng cách thêm đặc trưng tỉ số/hiệu <Tex>{"x_1 - x_2"}</Tex> hoặc dùng Oblique Trees).
        </>
      ),
    },
  ],

  takeaways: [
    <>
      <strong>Shannon Entropy</strong> <Tex>{"H(S) = -\\sum p_c \\log_2 p_c"}</Tex> và{" "}
      <strong>Gini Impurity</strong> <Tex>{"G(S) = 1 - \\sum p_c^2"}</Tex> đều là hàm lõm chặt đạt 0 tại nút thuần khiết
      và cực đại tại phân phối đều.
    </>,
    <>
      Thuật toán <strong>ID3</strong> tham lam chọn thuộc tính tối đa hóa{" "}
      <strong>Information Gain</strong> <Tex>{"\\text{IG}(S, A) = H(S) - \\sum \\frac{|S_v|}{|S|}H(S_v)"}</Tex> ở mỗi bước
      đệ quy.
    </>,
    <>
      Information Gain nguyên bản bị lừa bởi các cột định danh nhiều giá trị (khắc phục bằng <strong>Gain Ratio</strong>{" "}
      trong C4.5) và cây sâu dễ bị <strong>Overfitting</strong> (khắc phục bằng cắt tỉa hoặc Random Forest / GBDT).
    </>,
    <>
      Cây quyết định <strong>không cần chuẩn hóa thang đo đặc trưng</strong> và cho luật giải thích trực quan, nhưng chỉ
      tạo biên bậc thang song song trục tọa độ.
    </>,
  ],
};

export default function DecisionTreesLesson() {
  return <CompleteLesson data={data} />;
}
