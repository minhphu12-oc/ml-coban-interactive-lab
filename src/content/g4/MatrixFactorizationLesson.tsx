"use client";

import { useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider, Toggle } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  initMFState,
  mfLoss,
  mfObservedRMSE,
  predictMFMatrix,
  stepMFGradientDescent,
  type MFState,
  type RatingMatrix,
} from "@/lib/ml/g4";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";

const ITEM_NAMES = ["I₁ · Matrix", "I₂ · Dune", "I₃ · Interst.", "I₄ · Titanic", "I₅ · Notebook"] as const;
const USER_NAMES = ["U₁", "U₂", "U₃", "U₄", "U₅"] as const;

// Underlying true rank-2 preference structure with 8 missing (?) cells out of 25
const MF_MATRIX_Y: RatingMatrix = [
  [5, 5, null, 1, 2],
  [5, null, 4, 2, 1],
  [4, 5, 4, null, 2],
  [1, 2, null, 5, 4],
  [null, 1, 2, 4, 5],
];

function scoreColor(val: number): string {
  if (val >= 3.8) return GREEN;
  if (val <= 2.2) return CORAL;
  return AMBER;
}

/* ---------------- Interactive Lab ---------------- */

function MatrixFactorizationLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [rankK, setRankK] = useState<1 | 2 | 3 | 4>(2);
  const [lambda, setLambda] = useState<number>(0.02);
  const [lr, setLr] = useState<number>(1.5);
  const [useBiases, setUseBiases] = useState<boolean>(true);
  const [focusCell, setFocusCell] = useState<{ m: number; n: number }>({ m: 0, n: 2 });

  const [mf, setMf] = useState<MFState>(() => initMFState(MF_MATRIX_Y, 2, 42, true));
  const [rmseHistory, setRmseHistory] = useState<number[]>(() => [
    mfObservedRMSE(MF_MATRIX_Y, initMFState(MF_MATRIX_Y, 2, 42, true), true),
  ]);

  const resetWithConfig = (nextK: 1 | 2 | 3 | 4, nextBiases: boolean) => {
    const fresh = initMFState(MF_MATRIX_Y, nextK, 42, nextBiases);
    setMf(fresh);
    setRmseHistory([mfObservedRMSE(MF_MATRIX_Y, fresh, nextBiases)]);
  };

  const runSteps = (nSteps: number) => {
    let cur = mf;
    const added: number[] = [];
    for (let i = 0; i < nSteps; i++) {
      cur = stepMFGradientDescent(MF_MATRIX_Y, cur, lr, lambda, 1, useBiases);
      added.push(mfObservedRMSE(MF_MATRIX_Y, cur, useBiases));
    }
    setMf(cur);
    setRmseHistory((prev) => [...prev, ...added].slice(-80));
  };

  const predMatrix = useMemo(() => predictMFMatrix(mf, useBiases), [mf, useBiases]);
  const rmse = useMemo(() => mfObservedRMSE(MF_MATRIX_Y, mf, useBiases), [mf, useBiases]);
  const loss = useMemo(() => mfLoss(MF_MATRIX_Y, mf, lambda, useBiases), [mf, lambda, useBiases]);

  const observedCount = useMemo(() => {
    let cnt = 0;
    for (const row of MF_MATRIX_Y) for (const v of row) if (v !== null) cnt++;
    return cnt;
  }, []);

  useEffect(() => {
    const curPred = predMatrix[focusCell.m]?.[focusCell.n] ?? 0;
    const rawTarget = MF_MATRIX_Y[focusCell.m]?.[focusCell.n];
    store.setValues({
      yhat: fmt(clamp(curPred, 1, 5), 2),
      xm: `[${(mf.X[focusCell.m] ?? []).map((v) => fmt(v, 2)).join(", ")}]`,
      wn: `[${Array.from({ length: mf.K }, (_, k) => fmt(mf.W[k]?.[focusCell.n] ?? 0, 2)).join(", ")}]`,
      bm: fmt(mf.b[focusCell.m] ?? 0, 2),
      dn: fmt(mf.d[focusCell.n] ?? 0, 2),
      mu: fmt(mf.mu, 2),
      lam: fmt(lambda, 3),
      eta: fmt(lr, 2),
      s: String(observedCount),
      loss: fmt(loss, 3),
      err: rawTarget !== null ? fmt(curPred - rawTarget, 2) : "ô ?",
    });
  }, [store, mf, predMatrix, focusCell, lambda, lr, observedCount, loss]);

  const hiX = active === "xm";
  const hiW = active === "wn";
  const hiYhat = active === "yhat";
  const hiBias = active === "bm" || active === "dn" || active === "mu";

  const maxRmse = Math.max(1.8, ...rmseHistory);

  return (
    <LabShell
      title="Hoàn thiện Ma trận Hạng thấp (Y ≈ X · W + Biases)"
      hint="Bấm ▶ Chạy 20 bước để xem các ô ? tự điền màu · Bấm vào ô bất kỳ để soi nhân tố ẩn xₘᵀwₙ"
      toolbar={
        <>
          <LabButton variant="primary" onClick={() => runSteps(20)}>
            ▶ Chạy 20 bước
          </LabButton>
          <LabButton onClick={() => runSteps(1)}>+1 bước</LabButton>
          <LabButton onClick={() => resetWithConfig(rankK, useBiases)}>↺ Đặt lại</LabButton>
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 flex items-center justify-between px-1 text-[12.5px] text-ink-2">
              <span>
                Số nhân tố ẩn (hạng <Tex>{"K"}</Tex>)
              </span>
              <span className="font-mono text-ink">K = {rankK}</span>
            </div>
            <Segmented
              value={String(rankK) as "1" | "2" | "3" | "4"}
              onChange={(v) => {
                const nextK = Number(v) as 1 | 2 | 3 | 4;
                setRankK(nextK);
                resetWithConfig(nextK, useBiases);
              }}
              options={[
                { value: "1", label: "K=1" },
                { value: "2", label: "K=2" },
                { value: "3", label: "K=3" },
                { value: "4", label: "K=4" },
              ]}
            />
          </div>

          <Slider
            label="Tốc độ học"
            tex="\eta"
            tok="eta"
            value={lr}
            min={0.3}
            max={2.5}
            step={0.05}
            format={(v) => v.toFixed(2)}
            onChange={setLr}
          />

          <Slider
            label="Điều chuẩn Frobenius"
            tex="\lambda"
            tok="lam"
            value={lambda}
            min={0.002}
            max={0.25}
            log
            format={(v) => v.toFixed(3)}
            onChange={setLambda}
          />

          <div className="px-1 pt-0.5">
            <Toggle
              label="Cộng thiên lệch (bₘ + dₙ + μ)"
              checked={useBiases}
              onChange={(next) => {
                setUseBiases(next);
                resetWithConfig(rankK, next);
              }}
            />
          </div>
        </>
      }
      stats={[
        { label: "Bước lặp GD", value: String(mf.step) },
        { label: "Ô đã biết s", value: `${observedCount} / 25`, tok: "s" },
        { label: "RMSE (trên ô biết)", value: fmt(rmse, 3), color: GREEN },
        { label: "Hàm mất mát L", value: fmt(loss, 3), tok: "loss", color: CORAL },
        {
          label: `Ô (${focusCell.m + 1}, ${focusCell.n + 1})`,
          value: `ŷ = ${fmt(clamp(predMatrix[focusCell.m][focusCell.n], 1, 5), 2)}★`,
          tok: "yhat",
          color: ACCENT,
        },
      ]}
    >
      <div className="flex flex-col gap-4 p-4 sm:p-5">
        {/* Matrix Y and Latent Factors X × W */}
        <div className="grid gap-4 xl:grid-cols-[1.15fr_1fr]">
          {/* Left: 5x5 Y / Y_hat */}
          <div
            className={`rounded-2xl border p-3.5 transition-colors ${
              hiYhat ? "border-accent bg-accent-soft/25" : "border-line bg-surface"
            }`}
          >
            <div className="mb-2.5 flex items-center justify-between">
              <span className="text-[12.5px] font-semibold text-ink">
                Ma trận <Tex>{"\\mathbf{Y}_{5\\times 5}"}</Tex> & Dự đoán lấp đầy{" "}
                <Tex>{"\\hat{\\mathbf{Y}}"}</Tex>
              </span>
              <span className="font-mono text-[11px] text-muted">μ = {fmt(mf.mu, 2)}</span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-center font-mono text-[11.5px]">
                <thead>
                  <tr className="text-[10.5px] text-muted">
                    <th className="p-1 text-left">Item \ User</th>
                    {USER_NAMES.map((u, nIdx) => (
                      <th
                        key={u}
                        className={`p-1 ${focusCell.n === nIdx ? "font-bold text-accent" : ""}`}
                      >
                        {u}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {ITEM_NAMES.map((item, mIdx) => (
                    <tr key={item}>
                      <td
                        className={`pr-2 py-1 text-left font-sans text-[11.5px] ${
                          focusCell.m === mIdx ? "font-semibold text-accent" : "text-ink-2"
                        }`}
                      >
                        {item}
                      </td>
                      {USER_NAMES.map((_, nIdx) => {
                        const obs = MF_MATRIX_Y[mIdx][nIdx];
                        const pred = clamp(predMatrix[mIdx][nIdx], 1, 5);
                        const isFocus = focusCell.m === mIdx && focusCell.n === nIdx;
                        return (
                          <td key={nIdx} className="p-1">
                            <button
                              type="button"
                              onClick={() => setFocusCell({ m: mIdx, n: nIdx })}
                              className={`flex h-11 w-full flex-col items-center justify-center rounded-xl border transition-all ${
                                isFocus
                                  ? "border-accent ring-2 ring-accent/35"
                                  : obs === null
                                    ? "border-dashed border-line bg-paper/85 hover:border-ink/30"
                                    : "border-line/70 bg-surface hover:border-ink/30"
                              }`}
                            >
                              {obs === null ? (
                                <>
                                  <span
                                    className="text-[12px] font-bold"
                                    style={{ color: scoreColor(pred) }}
                                  >
                                    {fmt(pred, 2)}
                                  </span>
                                  <span className="text-[9px] text-muted">? ẩn</span>
                                </>
                              ) : (
                                <>
                                  <span className="text-[12px] font-semibold text-ink">{obs}★</span>
                                  <span className="text-[9px] text-muted">ŷ {fmt(pred, 1)}</span>
                                </>
                              )}
                            </button>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Right: X (5xK) and W (Kx5) */}
          <div className="flex flex-col gap-3">
            {/* X_{5 x K} */}
            <div
              className={`rounded-2xl border p-3.5 transition-colors ${
                hiX ? "border-accent bg-accent-soft/30" : "border-line bg-surface"
              }`}
            >
              <div className="mb-2 flex items-center justify-between text-[12px]">
                <span className="font-semibold text-ink">
                  Ma trận nhân tố Item <Tex>{`\\mathbf{X}_{5\\times ${rankK}}`}</Tex>
                </span>
                {useBiases && (
                  <span className={`font-mono text-[10.5px] ${hiBias ? "text-purple font-bold" : "text-muted"}`}>
                    b_{focusCell.m + 1} = {fmt(mf.b[focusCell.m] ?? 0, 2)}
                  </span>
                )}
              </div>
              <div className="space-y-1">
                {mf.X.map((row, mIdx) => (
                  <div
                    key={mIdx}
                    className={`flex items-center gap-1.5 rounded-lg px-1.5 py-0.5 ${
                      focusCell.m === mIdx ? "bg-accent-soft/65" : ""
                    }`}
                  >
                    <span className="w-16 shrink-0 truncate text-[10.5px] text-muted">
                      {ITEM_NAMES[mIdx]}
                    </span>
                    <div className="grid flex-1 gap-1" style={{ gridTemplateColumns: `repeat(${rankK}, minmax(0, 1fr))` }}>
                      {row.map((val, kIdx) => (
                        <div
                          key={kIdx}
                          className="rounded-md border border-line bg-paper px-1.5 py-1 text-center font-mono text-[10.5px]"
                          style={{ color: val >= 0 ? ACCENT : CORAL }}
                        >
                          {val >= 0 ? "+" : ""}
                          {fmt(val, 2)}
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* W_{K x 5} */}
            <div
              className={`rounded-2xl border p-3.5 transition-colors ${
                hiW ? "border-accent bg-accent-soft/30" : "border-line bg-surface"
              }`}
            >
              <div className="mb-2 flex items-center justify-between text-[12px]">
                <span className="font-semibold text-ink">
                  Ma trận nhân tố User <Tex>{`\\mathbf{W}_{${rankK}\\times 5}`}</Tex>
                </span>
                {useBiases && (
                  <span className={`font-mono text-[10.5px] ${hiBias ? "text-purple font-bold" : "text-muted"}`}>
                    d_{focusCell.n + 1} = {fmt(mf.d[focusCell.n] ?? 0, 2)}
                  </span>
                )}
              </div>
              <div className="space-y-1">
                {mf.W.map((row, kIdx) => (
                  <div key={kIdx} className="flex items-center gap-1.5 px-1.5">
                    <span className="w-10 shrink-0 font-mono text-[10.5px] text-muted">
                      f_{kIdx + 1}
                    </span>
                    <div className="grid flex-1 grid-cols-5 gap-1">
                      {row.map((val, nIdx) => (
                        <div
                          key={nIdx}
                          className={`rounded-md border px-1 py-1 text-center font-mono text-[10.5px] ${
                            focusCell.n === nIdx
                              ? "border-accent bg-accent-soft/60 font-semibold"
                              : "border-line bg-paper"
                          }`}
                          style={{ color: val >= 0 ? GREEN : CORAL }}
                        >
                          {val >= 0 ? "+" : ""}
                          {fmt(val, 2)}
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* RMSE Convergence Mini Chart */}
        <div className="rounded-2xl border border-line bg-surface p-3.5">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[12px]">
            <span className="font-semibold text-ink">
              Đường cong hội tụ RMSE trên các ô đã biết ({rmseHistory.length - 1} bước)
            </span>
            <span className="font-mono text-ink-2">
              Khởi tạo {fmt(rmseHistory[0] ?? 0, 3)} → Hiện tại{" "}
              <strong className="text-green">{fmt(rmse, 3)}</strong>
            </span>
          </div>
          <svg viewBox="0 0 520 86" className="block h-20 w-full">
            <line x1={32} y1={72} x2={508} y2={72} stroke="var(--line)" strokeWidth={1} />
            <line x1={32} y1={12} x2={32} y2={72} stroke="var(--line)" strokeWidth={1} />
            <text x={26} y={16} textAnchor="end" className="fill-muted font-mono text-[9px]">
              {maxRmse.toFixed(1)}
            </text>
            <text x={26} y={74} textAnchor="end" className="fill-muted font-mono text-[9px]">
              0.0
            </text>
            {rmseHistory.length > 1 && (
              <polyline
                fill="none"
                stroke="var(--green)"
                strokeWidth={2.2}
                strokeLinecap="round"
                strokeLinejoin="round"
                points={rmseHistory
                  .map((v, idx) => {
                    const x = 32 + (idx / Math.max(1, rmseHistory.length - 1)) * 476;
                    const y = 72 - clamp(v / maxRmse, 0, 1) * 58;
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(" ")}
              />
            )}
            {rmseHistory.length > 0 && (
              <circle
                cx={rmseHistory.length === 1 ? 32 : 508}
                cy={72 - clamp(rmse / maxRmse, 0, 1) * 58}
                r={4}
                fill="var(--green)"
              />
            )}
          </svg>
        </div>
      </div>
    </LabShell>
  );
}

/* ---------------- Pedagogy Content ---------------- */

const tokens: Record<string, TokenInfo> = {
  yhat: {
    label: "Dự đoán hoàn thiện ŷₘₙ",
    desc: "Điểm ước lượng cho sản phẩm m và người dùng n từ tích nhân tố ẩn cộng các thiên lệch.",
    live: "yhat",
    color: ACCENT,
  },
  xm: {
    label: "Vector nhân tố ẩn sản phẩm xₘ",
    desc: "Hàng thứ m của X ∈ ℝ^{M×K} — biểu diễn sản phẩm trong K chiều ẩn tự học từ dữ liệu.",
    live: "xm",
    color: ACCENT,
  },
  wn: {
    label: "Vector nhân tố ẩn người dùng wₙ",
    desc: "Cột thứ n của W ∈ ℝ^{K×N} — biểu diễn khẩu vị ẩn của người dùng n trong cùng không gian K chiều.",
    live: "wn",
    color: GREEN,
  },
  bm: {
    label: "Thiên lệch sản phẩm bₘ",
    desc: "Độ hay/dở nội tại của bộ phim m so với mặt bằng chung (ví dụ kiệt tác đạt giải Oscar có bₘ > 0).",
    live: "bm",
    color: PURPLE,
  },
  dn: {
    label: "Thiên lệch người dùng dₙ",
    desc: "Độ dễ tính/khắt khe riêng của người dùng n so với trung bình toàn hệ thống.",
    live: "dn",
    color: PURPLE,
  },
  mu: {
    label: "Trung bình toàn cục μ",
    desc: "Điểm số trung bình của toàn bộ s đánh giá đã quan sát được trên hệ thống.",
    live: "mu",
    color: AMBER,
  },
  loss: {
    label: "Hàm mất mát Phân rã ma trận L",
    desc: "Trung bình nửa bình phương sai số trên các ô đã biết cộng điều chuẩn Frobenius cho X, W, b, d.",
    live: "loss",
    color: CORAL,
  },
  s: {
    label: "Số đánh giá đã quan sát s",
    desc: "Tổng số ô khác dấu ? trong ma trận tiện ích Y.",
    live: "s",
    color: AMBER,
  },
  lam: {
    label: "Hệ số điều chuẩn λ",
    desc: "Kiểm soát độ lớn nhân tố ẩn, chống quá khớp lên các ô ít ỏi đã quan sát.",
    live: "lam",
    color: PURPLE,
  },
  eta: {
    label: "Tốc độ học η",
    desc: "Độ dài bước cập nhật Gradient Descent cho đồng thời X, W và các thiên lệch.",
    live: "eta",
    color: ACCENT,
  },
  err: {
    label: "Sai số dự đoán eₘₙ",
    desc: "Hiệu số (ŷₘₙ − yₘₙ) tại ô đã quan sát (m, n).",
    live: "err",
    color: CORAL,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Cuộc thi lịch sử <strong>Netflix Prize trị giá 1 triệu USD</strong> (2006–2009) đã đưa một kỹ thuật lên ngôi vương
        tuyệt đối của Hệ thống gợi ý: <strong>Phân rã ma trận (Matrix Factorization — MF)</strong>, trình bày tại Chương
        25 sách <em>Machine Learning cơ bản</em>.
      </P>
      <P>
        Ở Chương 23 (Content-Based), ta biết trước <Tex>{"\\mathbf{x}_m"}</Tex> và chỉ tìm <Tex>{"\\mathbf{w}_n"}</Tex>.
        Nhưng việc tự gán nhãn thủ công cho hàng triệu bộ phim vừa tốn kém vừa thô thiển! Ý tưởng táo bạo của Matrix
        Factorization là: <strong>coi cả <Tex>{"\\mathbf{X}"}</Tex> lẫn <Tex>{"\\mathbf{W}"}</Tex> đều là ẩn số</strong>{" "}
        trong không gian nhân tố ẩn (latent factors) kích thước nhỏ <Tex>{"K \\ll \\min(M, N)"}</Tex>, rồi để dữ liệu tự
        khám phá các trục ngữ nghĩa ẩn (như <em>“độ hack não”</em>, <em>“nhịp phim chậm nghệ thuật”</em> hay{" "}
        <em>“hài gia đình”</em>)!
      </P>
      <Callout title="Nén thông tin khổng lồ nhờ xấp xỉ hạng thấp (Low-Rank Approximation)">
        Thay vì lưu ma trận <Tex>{"M \\times N"}</Tex> có <Tex>{"10^5 \\times 10^6 = 10^{11}"}</Tex> phần tử, ta chỉ cần
        lưu <Tex>{"\\mathbf{X}_{M \\times K}"}</Tex> và <Tex>{"\\mathbf{W}_{K \\times N}"}</Tex>. Với{" "}
        <Tex>{"K = 50"}</Tex>, tổng số tham số giảm từ 100 tỷ xuống chỉ còn <strong>55 triệu số</strong> — giảm gần{" "}
        <strong>2,000 lần</strong> bộ nhớ đồng thời tự động lấp đầy mọi ô dấu hỏi chấm!
      </Callout>
    </>
  ),
  subtopics: [
    {
      title: "Không gian nhân tố ẩn (Latent Space ℝᴷ)",
      tex: "\\mathbf{Y}_{M \\times N} \\approx \\mathbf{X}_{M \\times K}\\mathbf{W}_{K \\times N}",
      body: "Mỗi sản phẩm m và mỗi người dùng n cùng được nhúng vào không gian K chiều. Hai người chưa từng xem chung bộ phim nào vẫn có vector wₙ gần nhau nếu họ thích các phim cùng cụm ẩn!",
    },
    {
      title: "Tách thiên lệch (Biased MF)",
      tex: "\\hat{y}_{mn} = \\mathbf{x}_m^T\\mathbf{w}_n + b_m + d_n + \\mu",
      body: "Trước khi học tương tác tinh tế xₘᵀwₙ, việc tách trung bình hệ thống μ, chất lượng phim bₘ và độ thoáng người chấm dₙ thường giảm ngay 15–25% sai số RMSE thực tế!",
    },
    {
      title: "Tính lồi đan xen (Biconvexity: GD vs ALS)",
      tex: "\\text{Cố định } \\mathbf{X} \\implies L \\text{ lồi theo } \\mathbf{W} \\quad (\\text{và ngược lại})",
      body: "Hàm mất mát không lồi đồng thời theo cặp (X, W) do tích xₘᵀwₙ, nhưng lồi chặt khi cố định một ma trận. Ta tối ưu bằng Stochastic GD hoặc Bình phương tối thiểu luân phiên (ALS).",
    },
    {
      title: "Khác biệt sống còn với SVD cổ điển",
      tex: "\\sum_{(m,n):\\,r_{mn}=1} (\\hat{y}_{mn} - y_{mn})^2 \\;\\neq\\; \\|\\mathbf{Y}_{\\text{điền }0} - \\mathbf{X}\\mathbf{W}\\|_F^2",
      body: "SVD trực tiếp không chạy được trên ma trận có ô trống (?); nếu điền bừa số 0 rồi SVD thì mô hình sẽ cố gắng dự đoán xấp xỉ 0 cho mọi phim chưa xem!",
    },
  ],
  formulas: [
    {
      title: "Mô hình Nhân tố ẩn có Thiên lệch (Biased Matrix Factorization)",
      caption: "Click vào từng ô trong ma trận Y của Lab để theo dõi trực tiếp xₘ, wₙ, bₘ, dₙ và μ",
      tex: "\\tok{yhat}{\\hat{y}_{mn}} = \\tok{xm}{\\mathbf{x}_m^T}\\tok{wn}{\\mathbf{w}_n} + \\tok{bm}{b_m} + \\tok{dn}{d_n} + \\tok{mu}{\\mu}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao không gộp hết <Tex>{"b_m, d_n, \\mu"}</Tex> vào trong tích vô hướng{" "}
              <Tex>{"\\mathbf{x}_m^T\\mathbf{w}_n"}</Tex> cho gọn?
            </>
          ),
          answer: (
            <>
              Về mặt lý thuyết ta có thể khóa thêm các chiều hằng số <Tex>{"1"}</Tex> vào <Tex>{"\\mathbf{x}_m"}</Tex> và{" "}
              <Tex>{"\\mathbf{w}_n"}</Tex> (như sách MLCB trình bày rất khéo!). Tuy nhiên tách tường minh{" "}
              <Tex>{"\\mu + b_m + d_n"}</Tex> giúp ta khởi tạo <Tex>{"\\mu"}</Tex> chính xác ngay từ bước 0, đặt tốc độ
              học/điều chuẩn riêng cho thiên lệch, và dễ dàng giải thích: đâu là <em>chất lượng nội tại của phim</em> (
              <Tex>{"b_m"}</Tex>) và đâu là <em>sự hợp gu cá nhân hóa</em> (<Tex>{"\\mathbf{x}_m^T\\mathbf{w}_n"}</Tex>).
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính điểm dự đoán từ vector ẩn K = 2 và thiên lệch",
          scenario: (
            <>
              Hệ thống có trung bình toàn cục <Tex>{"\\mu = 3.2"}</Tex>. Phim <em>Dune</em> rất hay nên{" "}
              <Tex>{"b_m = +0.5"}</Tex> với nhân tố ẩn <Tex>{"\\mathbf{x}_m = [0.9,\\, -0.4]^T"}</Tex>. User U₂ khắt khe
              nên <Tex>{"d_n = -0.3"}</Tex> với khẩu vị ẩn <Tex>{"\\mathbf{w}_n = [1.0,\\, -0.5]^T"}</Tex>. Tính{" "}
              <Tex>{"\\hat{y}_{mn}"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tương tác cá nhân hóa: <Tex>{"\\mathbf{x}_m^T\\mathbf{w}_n = 0.9(1.0) + (-0.4)(-0.5) = 0.9 + 0.2 = +1.1"}</Tex>.
            </>,
            <>
              Cộng nền và thiên lệch: <Tex>{"\\hat{y}_{mn} = 1.1 + 0.5 + (-0.3) + 3.2 = 4.5"}</Tex> sao.
            </>,
          ],
          result: (
            <>
              Dù U₂ là người chấm gắt (<Tex>{"d_n = -0.3"}</Tex>), sự ăn khớp nhân tố ẩn đẩy dự đoán lên{" "}
              <strong>4.5 sao</strong>!
            </>
          ),
        },
        {
          title: "Dự đoán toàn bảng bằng phép cộng mở rộng (Broadcasting)",
          scenario: (
            <>
              Với <Tex>{"K = 1"}</Tex>, cho <Tex>{"\\mathbf{X} = [1,\\, -1]^T"}</Tex>,{" "}
              <Tex>{"\\mathbf{W} = [1.5,\\, -1.0]"}</Tex>, <Tex>{"\\mu = 3"}</Tex> và{" "}
              <Tex>{"\\mathbf{b} = \\mathbf{d} = \\mathbf{0}"}</Tex>. Tìm ma trận <Tex>{"\\hat{\\mathbf{Y}}_{2\\times 2}"}</Tex>.
            </>
          ),
          steps: [
            <>
              Nhân hạng-1: <Tex>{"\\mathbf{X}\\mathbf{W} = \\begin{bmatrix} 1.5 & -1.0 \\\\ -1.5 & 1.0 \\end{bmatrix}"}</Tex>.
            </>,
            <>
              Cộng <Tex>{"\\mu = 3"}</Tex> vào mọi ô:{" "}
              <Tex>{"\\hat{\\mathbf{Y}} = \\begin{bmatrix} 4.5 & 2.0 \\\\ 1.5 & 4.0 \\end{bmatrix}"}</Tex>.
            </>,
          ],
          result: (
            <>
              Chỉ với <Tex>{"K = 1"}</Tex> trục ẩn duy nhất, ma trận đã tái hiện hoàn hảo 2 nhóm sở thích chéo nhau!
            </>
          ),
        },
      ],
    },
    {
      title: "Hàm mất mát Chuẩn hóa & Cập nhật Gradient Descent Đan xen",
      caption: "Đạo hàm của xₘ phụ thuộc vào wₙ và đạo hàm của wₙ phụ thuộc ngược lại vào xₘ",
      tex: "\\tok{loss}{\\mathcal{L}} = \\frac{1}{2\\tok{s}{s}}\\sum_{r_{mn}=1}(\\tok{yhat}{\\hat{y}_{mn}}-y_{mn})^2 + \\frac{\\tok{lam}{\\lambda}}{2}\\big(\\|\\tok{xm}{\\mathbf{X}}\\|_F^2 + \\|\\tok{wn}{\\mathbf{W}}\\|_F^2\\big) \\;\\Rightarrow\\; \\nabla_{\\mathbf{x}_m}\\mathcal{L} = \\frac{1}{\\tok{s}{s}}\\sum_{n:r_{mn}=1}\\tok{err}{e_{mn}}\\tok{wn}{\\mathbf{w}_n} + \\tok{lam}{\\lambda}\\tok{xm}{\\mathbf{x}_m}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao tuyệt đối không được khởi tạo <Tex>{"\\mathbf{X} = \\mathbf{0}"}</Tex> và{" "}
              <Tex>{"\\mathbf{W} = \\mathbf{0}"}</Tex> khi chạy Gradient Descent cho Matrix Factorization?
            </>
          ),
          answer: (
            <>
              Nhìn thẳng vào công thức gradient:{" "}
              <Tex>{"\\nabla_{\\mathbf{x}_m}\\mathcal{L} = \\frac{1}{s}\\sum e_{mn}\\mathbf{w}_n + \\lambda\\mathbf{x}_m"}</Tex>!
              Nếu cả <Tex>{"\\mathbf{X} = \\mathbf{0}"}</Tex> và <Tex>{"\\mathbf{W} = \\mathbf{0}"}</Tex> ngay từ đầu, thì{" "}
              <Tex>{"\\nabla_{\\mathbf{x}_m}\\mathcal{L} = \\mathbf{0}"}</Tex> và{" "}
              <Tex>{"\\nabla_{\\mathbf{w}_n}\\mathcal{L} = \\mathbf{0}"}</Tex> tại mọi bước — hai ma trận bị kẹt vĩnh viễn
              tại điểm yên ngựa 0! Bắt buộc phải khởi tạo ngẫu nhiên nhỏ để <strong>phá vỡ tính đối xứng</strong>.
            </>
          ),
        },
        {
          question: (
            <>
              Nếu chọn hạng <Tex>{"K"}</Tex> quá lớn (ví dụ <Tex>{"K = 4"}</Tex> cho ma trận <Tex>{"5\\times 5"}</Tex>) mà{" "}
              <Tex>{"\\lambda \\approx 0"}</Tex> thì có nguy cơ gì?
            </>
          ),
          answer: (
            <>
              Khi tổng số tham số tự do vượt quá số ô đã biết <Tex>{"s"}</Tex>, mô hình dễ dàng kéo RMSE trên các ô đã
              biết về sát <Tex>{"0.000"}</Tex> (học vẹt nhiễu!), nhưng dự đoán tại các ô ẩn <Tex>{"?"}</Tex> lại dao động
              thất thường. Điều chuẩn <Tex>{"\\lambda > 0"}</Tex> ép mô hình tìm biểu diễn phẳng và tổng quát hóa tốt.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính 1 bước cập nhật Stochastic GD cho cặp (xₘ, wₙ)",
          scenario: (
            <>
              Xét 1 quan sát đơn lẻ <Tex>{"y_{11} = 5"}</Tex> (không dùng bias, <Tex>{"s = 1"}</Tex>), hiện tại{" "}
              <Tex>{"\\mathbf{x}_1 = [1,\\, 1]^T"}</Tex>, <Tex>{"\\mathbf{w}_1 = [1,\\, 2]^T"}</Tex>,{" "}
              <Tex>{"\\lambda = 0.1"}</Tex>, tốc độ học <Tex>{"\\eta = 0.2"}</Tex>.
            </>
          ),
          steps: [
            <>
              Dự đoán hiện tại: <Tex>{"\\hat{y}_{11} = 1(1) + 1(2) = 3"}</Tex> <Tex>{"\\implies"}</Tex> sai số{" "}
              <Tex>{"e_{11} = 3 - 5 = -2"}</Tex>.
            </>,
            <>
              Gradient: <Tex>{"\\mathbf{g}_{x} = (-2)[1,\\, 2]^T + 0.1[1,\\, 1]^T = [-1.9,\\, -3.9]^T"}</Tex>;{" "}
              <Tex>{"\\mathbf{g}_{w} = (-2)[1,\\, 1]^T + 0.1[1,\\, 2]^T = [-1.9,\\, -1.8]^T"}</Tex>.
            </>,
            <>
              Cập nhật: <Tex>{"\\mathbf{x}_1^{\\text{mới}} = [1,\\, 1]^T - 0.2[-1.9,\\, -3.9]^T = [1.38,\\, 1.78]^T"}</Tex>;{" "}
              <Tex>{"\\mathbf{w}_1^{\\text{mới}} = [1.38,\\, 2.36]^T"}</Tex>.
            </>,
          ],
          result: (
            <>
              Kiểm tra lại dự đoán mới: <Tex>{"1.38(1.38) + 1.78(2.36) \\approx 6.10"}</Tex> (tiến mạnh từ 3 lên phía 5!).
            </>
          ),
        },
        {
          title: "Tính chỉ số đánh giá RMSE trên tập quan sát",
          scenario: (
            <>
              Trên <Tex>{"s = 4"}</Tex> ô đã biết, sai số tuyệt đối lần lượt là <Tex>{"0.2,\\, -0.4,\\, 0.4,\\, -0.2"}</Tex>{" "}
              sao. Tính RMSE.
            </>
          ),
          steps: [
            <>
              Tổng bình phương sai số: <Tex>{"0.04 + 0.16 + 0.16 + 0.04 = 0.40"}</Tex>.
            </>,
            <>
              Chia cho <Tex>{"s = 4"}</Tex> rồi lấy căn bậc hai:{" "}
              <Tex>{"\\operatorname{RMSE} = \\sqrt{0.40 / 4} = \\sqrt{0.10} \\approx 0.316"}</Tex> sao.
            </>,
          ],
          result: (
            <>
              Sai số căn trung bình bình phương là <strong>0.316 sao</strong> (trong Netflix Prize, giảm RMSE từ 0.95 xuống
              0.856 đã mang về giải thưởng 1 triệu USD!).
            </>
          ),
        },
      ],
    },
  ],
  lab: <MatrixFactorizationLab />,
  experiments: [
    <>
      Để mặc định <Tex>{"K = 2"}</Tex> và bấm <strong>▶ Chạy 20 bước</strong> 2–3 lần: quan sát RMSE rơi nhanh từ ~1.4
      xuống dưới 0.15 và 8 ô dấu <Tex>{"?"}</Tex> tự động hiện rõ phân cực xanh (4.4–4.9★) và cam đỏ (1.2–1.8★)!
    </>,
    <>
      Đổi hạng sang <Tex>{"K = 1"}</Tex> rồi bấm <strong>▶ Chạy 20 bước</strong>: kiểm tra xem chỉ 1 nhân tố ẩn duy nhất
      nắm bắt được bao nhiêu phần cấu trúc của bảng <Tex>{"5\\times 5"}</Tex>.
    </>,
    <>
      Tắt công tắc <strong>Cộng thiên lệch (bₘ + dₙ + μ)</strong> và chạy lại 20 bước từ đầu: khi không có{" "}
      <Tex>{"\\mu"}</Tex> đỡ phần nền ~3.2 sao, tích <Tex>{"\\mathbf{X}\\mathbf{W}"}</Tex> phải vất vả học từ quanh 0 nên
      RMSE ban đầu cao hơn hẳn!
    </>,
    <>
      Kéo <Tex>{"\\lambda"}</Tex> lên mức tối đa <Tex>{"0.25"}</Tex> rồi chạy tiếp 20 bước: các phần tử trong{" "}
      <Tex>{"\\mathbf{X}"}</Tex> và <Tex>{"\\mathbf{W}"}</Tex> bị co nhỏ lại về phía 0.
    </>,
  ],
  applications: [
    {
      field: "Streaming & Giải trí",
      title: "Thuật toán SVD++ / Koren–Bell–Volinsky (Netflix Prize)",
      formulaLink: "\\hat{y}_{mn} = \\mu + b_m + d_n + \\mathbf{x}_m^T\\mathbf{w}_n",
      description:
        "Đặt nền móng cho toàn bộ thế hệ hệ thống gợi ý hiện đại bằng cách kết hợp nhân tố ẩn với phản hồi ngầm (implicit feedback: người dùng đã từng tìm kiếm/xem thử phim gì).",
    },
    {
      field: "Xử lý ngôn ngữ tự nhiên",
      title: "Word2Vec chính là Phân rã Ma trận ngầm",
      formulaLink: "\\mathbf{w}_i^T \\mathbf{c}_j \\approx \\operatorname{PMI}(i, j) - \\log k",
      description:
        "Levy & Goldberg (NeurIPS 2014) chứng minh thuật toán Skip-gram Negative Sampling thực chất đang phân rã ma trận đồng xuất hiện từ vựng cỡ V × V thành hai ma trận hạng K!",
    },
    {
      field: "Tinh chỉnh Mô hình Ngôn ngữ Lớn (LLM)",
      title: "LoRA (Low-Rank Adaptation)",
      formulaLink: "\\Delta \\mathbf{W}_{M \\times N} = \\mathbf{B}_{M \\times r}\\mathbf{A}_{r \\times N}",
      description:
        "Ý tưởng hệt Matrix Factorization: đóng băng trọng số gốc hàng tỷ tham số và chỉ huấn luyện cặp ma trận hạng cực thấp (r = 8..16), giảm 99.9% VRAM cần thiết khi fine-tune LLM!",
    },
  ],
  exercises: [
    {
      title: "Tính tỉ lệ nén bộ nhớ của Matrix Factorization",
      kind: "Tính toán",
      formulaTex: "\\text{Tỉ lệ nén} = \\frac{M N}{K(M + N)}",
      sourceNote: "Sách MLCB Chương 25",
      problem: (
        <>
          Một hệ thống gợi ý video có <Tex>{"M = 200{,}000"}</Tex> video và <Tex>{"N = 1{,}000{,}000"}</Tex> người dùng.
          Nếu xấp xỉ ma trận hoàn chỉnh <Tex>{"\\hat{\\mathbf{Y}}"}</Tex> bằng tích{" "}
          <Tex>{"\\mathbf{X}_{M\\times K}\\mathbf{W}_{K\\times N}"}</Tex> với số nhân tố ẩn <Tex>{"K = 40"}</Tex>, số
          lượng con số cần lưu trữ giảm đi bao nhiêu lần?
        </>
      ),
      hint: <>Tính <Tex>{"M\\times N"}</Tex> chia cho <Tex>{"K(M + N)"}</Tex>.</>,
      solutionSteps: [
        <>
          Số phần tử ma trận đầy đủ: <Tex>{"M \\cdot N = 2\\times 10^5 \\times 10^6 = 2\\times 10^{11}"}</Tex> số.
        </>,
        <>
          Số tham số lưu hai ma trận nhân tố:{" "}
          <Tex>{"K(M + N) = 40 \\times (200{,}000 + 1{,}000{,}000) = 4.8\\times 10^7"}</Tex> số.
        </>,
        <>
          Tỉ lệ giảm bộ nhớ: <Tex>{"\\frac{2\\times 10^{11}}{4.8\\times 10^7} = \\frac{20{,}000}{4.8} \\approx 4{,}166.7"}</Tex> lần.
        </>,
      ],
      finalAnswer: (
        <>
          Bộ nhớ lưu trữ giảm hơn <strong>4,167 lần</strong> (từ ~800 GB xuống chỉ còn ~192 MB!).
        </>
      ),
    },
    {
      title: "Chứng minh tính bất định trực giao (Non-uniqueness) của nghiệm (X, W)",
      kind: "Bản chất & Chứng minh",
      formulaTex: "(\\mathbf{X}\\mathbf{Q})(\\mathbf{Q}^T\\mathbf{W}) = \\mathbf{X}\\mathbf{W}",
      sourceNote: "Câu hỏi bản chất Đại số tuyến tính trong MF",
      problem: (
        <>
          Giả sử <Tex>{"(\\mathbf{X}^*, \\mathbf{W}^*)"}</Tex> là một điểm cực tiểu toàn cục của hàm mất mát có điều chuẩn
          Frobenius <Tex>{"\\mathcal{L}(\\mathbf{X}, \\mathbf{W})"}</Tex> với <Tex>{"K \\ge 2"}</Tex>. Chứng minh rằng
          với mọi ma trận trực giao <Tex>{"\\mathbf{Q} \\in \\mathbb{R}^{K\\times K}"}</Tex> (
          <Tex>{"\\mathbf{Q}^T\\mathbf{Q} = \\mathbf{Q}\\mathbf{Q}^T = \\mathbf{I}_K"}</Tex>), cặp ma trận xoay{" "}
          <Tex>{"(\\mathbf{X}^*\\mathbf{Q},\\, \\mathbf{Q}^T\\mathbf{W}^*)"}</Tex> cho <strong>cùng dự đoán</strong> và{" "}
          <strong>cùng giá trị hàm mất mát</strong>.
        </>
      ),
      hint: <>Dùng tính bất biến của chuẩn Frobenius dưới phép nhân ma trận trực giao: <Tex>{"\\|\\mathbf{A}\\mathbf{Q}\\|_F^2 = \\operatorname{tr}(\\mathbf{Q}^T\\mathbf{A}^T\\mathbf{A}\\mathbf{Q})"}</Tex>.</>,
      solutionSteps: [
        <>
          Kiểm tra dự đoán: <Tex>{"(\\mathbf{X}^*\\mathbf{Q})(\\mathbf{Q}^T\\mathbf{W}^*) = \\mathbf{X}^*(\\mathbf{Q}\\mathbf{Q}^T)\\mathbf{W}^* = \\mathbf{X}^*\\mathbf{I}_K\\mathbf{W}^* = \\mathbf{X}^*\\mathbf{W}^*"}</Tex>,
          nên phần sai số trên dữ liệu không đổi.
        </>,
        <>
          Kiểm tra chuẩn Frobenius:{" "}
          <Tex>{"\\|\\mathbf{X}^*\\mathbf{Q}\\|_F^2 = \\sum_{m=1}^M \\|\\mathbf{Q}^T\\mathbf{x}_m^*\\|_2^2 = \\sum_{m=1}^M \\|\\mathbf{x}_m^*\\|_2^2 = \\|\\mathbf{X}^*\\|_F^2"}</Tex>;
          tương tự <Tex>{"\\|\\mathbf{Q}^T\\mathbf{W}^*\\|_F^2 = \\|\\mathbf{W}^*\\|_F^2"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          Bài toán MF có <strong>vô số điểm cực tiểu toàn cục tương đương nhau qua phép quay trực giao</strong> — đó cũng
          là lý do các trục của MF không có thứ tự cố định như SVD!
        </>
      ),
    },
    {
      title: "Bẫy thực chiến: Phản hồi ngầm (Implicit Feedback — Click / Thời lượng xem)",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "c_{mn} = 1 + \\alpha \\cdot \\text{watch\\_count}_{mn}",
      sourceNote: "Hu, Koren & Volinsky (ICDM 2008)",
      problem: (
        <>
          Trên TikTok hoặc YouTube ngày nay, đại đa số người dùng không bấm chấm 1–5 sao mà chỉ có lượt xem hoặc lướt
          qua. Nếu ta chỉ huấn luyện MF trên những video người dùng đã xem (<Tex>{"y_{mn} = 1"}</Tex>) và bỏ qua các video
          chưa xem, mô hình sẽ dự đoán ra sao?
        </>
      ),
      hint: <>Nếu mọi nhãn huấn luyện trong tổng đều bằng <Tex>{"+1"}</Tex>, nghiệm tầm thường nào làm sai số bằng 0?</>,
      solutionSteps: [
        <>
          Nếu mọi ô quan sát đều mang nhãn <Tex>{"y_{mn} = 1"}</Tex> mà không có mẫu âm (negative samples), mô hình chỉ
          cần đặt <Tex>{"\\mu = 1,\\, \\mathbf{X} = \\mathbf{0},\\, \\mathbf{W} = \\mathbf{0}"}</Tex> là đạt sai số 0
          tuyệt đối — dự đoán mọi video trên đời đều bằng 1!
        </>,
        <>
          Cách giải quyết chuẩn công nghiệp (Implicit ALS / BPR): coi các video chưa xem là <Tex>{"p_{mn} = 0"}</Tex> với
          độ tự tin thấp (<Tex>{"c_{mn} = 1"}</Tex>), hoặc lấy mẫu âm ngẫu nhiên (Negative Sampling) để mô hình học phân
          biệt thứ được xem và thứ bị bỏ qua.
        </>,
      ],
      finalAnswer: (
        <>
          Với dữ liệu phản hồi ngầm chỉ có dấu dương, bắt buộc phải dùng <strong>Weighted Implicit MF</strong> hoặc{" "}
          <strong>Negative Sampling / BPR Loss</strong> thay vì chỉ tính tổng trên <Tex>{"r_{mn} = 1"}</Tex>.
        </>
      ),
    },
  ],
  takeaways: [
    <>
      Matrix Factorization xấp xỉ ma trận tiện ích thưa bằng tích hai ma trận hạng thấp{" "}
      <Tex>{"\\mathbf{Y} \\approx \\mathbf{X}_{M\\times K}\\mathbf{W}_{K\\times N} + \\text{biases}"}</Tex>, đồng thời học
      cả đặc trưng sản phẩm lẫn khẩu vị người dùng.
    </>,
    <>
      Hàm mục tiêu chỉ tính sai số trên tập <Tex>{"s"}</Tex> ô đã biết và dùng điều chuẩn Frobenius{" "}
      <Tex>{"\\frac{\\lambda}{2}(\\|\\mathbf{X}\\|_F^2 + \\|\\mathbf{W}\\|_F^2)"}</Tex> để khái quát hóa sang các ô ẩn.
    </>,
    <>
      Khởi tạo ngẫu nhiên nhỏ cho <Tex>{"\\mathbf{X}, \\mathbf{W}"}</Tex> là điều kiện bắt buộc để phá vỡ điểm yên ngựa{" "}
      <Tex>{"\\mathbf{0}"}</Tex>.
    </>,
    <>
      Để hiểu nền tảng toán học sâu sắc nhất đằng sau mọi phép xấp xỉ ma trận hạng thấp, chúng ta bước sang Phần VI với{" "}
      <strong>Phân tích suy biến SVD</strong> (Chương 26)!
    </>,
  ],
};

export default function MatrixFactorizationLesson() {
  return <CompleteLesson data={data} />;
}
