"use client";

import { useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider, Toggle } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import { predictCF, type RatingMatrix } from "@/lib/ml/g4";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";

const USERS = ["u₀ · An", "u₁ · Bình", "u₂ · Chi", "u₃ · Dũng", "u₄ · Em"] as const;
const ITEMS = ["Phim A", "Phim B", "Phim C", "Phim D", "Phim E", "Phim F"] as const;

const INITIAL_UTILITY: RatingMatrix = [
  [5, 4, null, 1, 2, null],
  [5, null, 4, 2, 1, 1],
  [4, 5, 5, null, 1, 2],
  [1, 2, 1, 5, null, 4],
  [2, 1, null, 4, 5, 5],
];

/* ---------------- Interactive Lab ---------------- */

function CollaborativeFilteringLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [matrix, setMatrix] = useState<RatingMatrix>(() =>
    INITIAL_UTILITY.map((row) => [...row]),
  );
  const [cfMode, setCfMode] = useState<"user" | "item">("user");
  const [k, setK] = useState<number>(2);
  const [showCentered, setShowCentered] = useState<boolean>(false);
  const [editMode, setEditMode] = useState<boolean>(false);
  const [target, setTarget] = useState<{ u: number; i: number }>({ u: 0, i: 2 });

  const cf = useMemo(
    () => predictCF(matrix, target.u, target.i, k, cfMode),
    [matrix, target.u, target.i, k, cfMode],
  );

  const neighborRankMap = useMemo(() => {
    const map = new Map<number, { rank: number; sim: number }>();
    cf.neighbors.forEach((nb, idx) => {
      map.set(nb.index, { rank: idx + 1, sim: nb.sim });
    });
    return map;
  }, [cf.neighbors]);

  const absSimSum = useMemo(
    () => cf.neighbors.reduce((s, nb) => s + Math.abs(nb.sim), 0),
    [cf.neighbors],
  );

  useEffect(() => {
    const topSim = cf.neighbors[0] ? fmt(cf.neighbors[0].sim, 2) : "0.00";
    const topDev = cf.neighbors[0]
      ? `${cf.neighbors[0].centeredRating >= 0 ? "+" : ""}${fmt(cf.neighbors[0].centeredRating, 2)}`
      : "0.00";
    store.setValues({
      yhat: fmt(clamp(cf.prediction, 1, 5), 2),
      ybar: fmt(cf.baseMean, 2),
      sim: topSim,
      nk: `k = ${k} (${cf.neighbors.length} hàng xóm)`,
      dev: topDev,
      abssim: fmt(absSimSum, 2),
    });
  }, [store, cf, k, absSimSum]);

  const onCellClick = (u: number, i: number) => {
    if (editMode) {
      // Cycle null -> 1 -> 2 -> 3 -> 4 -> 5 -> null
      setMatrix((prev) =>
        prev.map((row, rIdx) =>
          rIdx === u
            ? row.map((val, cIdx) => {
                if (cIdx !== i) return val;
                if (val === null) return 1;
                return val >= 5 ? null : val + 1;
              })
            : row,
        ),
      );
      return;
    }
    if (matrix[u][i] === null) {
      setTarget({ u, i });
    }
  };

  const resetMatrix = () => {
    setMatrix(INITIAL_UTILITY.map((row) => [...row]));
    setTarget({ u: 0, i: 2 });
    setEditMode(false);
  };

  const hiMean = active === "ybar" || active === "ubar" || active === "dev";
  const hiSim = active === "sim" || active === "abssim" || active === "nk";
  const hiPred = active === "yhat";

  return (
    <LabShell
      title="Ma trận tiện ích 5 × 6 — Lọc cộng tác láng giềng (CF)"
      hint={
        editMode
          ? "Chế độ sửa điểm: Bấm vào ô bất kỳ để xoay vòng ? → 1..5 ★"
          : "Bấm vào bất kỳ ô dấu ? nào để xem láng giềng tương đồng và công thức nội suy"
      }
      toolbar={
        <>
          <LabButton
            variant={editMode ? "primary" : "ghost"}
            onClick={() => setEditMode((v) => !v)}
          >
            {editMode ? "✓ Xong sửa ma trận" : "✎ Sửa điểm trong bảng"}
          </LabButton>
          <LabButton onClick={resetMatrix}>↺ Khôi phục mẫu sách MLCB</LabButton>
        </>
      }
      controls={
        <>
          <Segmented
            value={cfMode}
            onChange={setCfMode}
            options={[
              { value: "user", label: "User-User CF" },
              { value: "item", label: "Item-Item CF" },
            ]}
          />
          <Slider
            label="Số láng giềng gần nhất"
            tex="k"
            tok="nk"
            value={k}
            min={1}
            max={4}
            step={1}
            format={(v) => String(Math.round(v))}
            onChange={(v) => setK(Math.round(v))}
          />
          <div className="px-1 pt-1">
            <Toggle
              label="Hiển thị giá trị đã trừ trung bình (y − ȳ)"
              checked={showCentered}
              onChange={setShowCentered}
            />
          </div>
          <div className="rounded-xl border border-line bg-paper/70 p-3 text-[12px] leading-relaxed text-ink-2">
            Đang nội suy ô{" "}
            <span className="font-mono font-semibold text-accent">
              ({USERS[target.u].split("·")[1]?.trim()}, {ITEMS[target.i]})
            </span>{" "}
            theo chế độ{" "}
            <strong className="text-ink">
              {cfMode === "user" ? "User-User" : "Item-Item"}
            </strong>
            : hệ thống tự phát hiện 2 cụm gu xem phim đối lập mà không cần biết thể loại phim!
          </div>
        </>
      }
      stats={[
        {
          label: "Ô đang dự đoán",
          value: `${USERS[target.u].slice(0, 2)} × ${ITEMS[target.i]}`,
        },
        {
          label: cfMode === "user" ? "Trung bình User ȳᵤ" : "Trung bình Item ȳᵢ",
          value: fmt(cf.baseMean, 2),
          tok: "ybar",
          color: PURPLE,
        },
        {
          label: "Tổng |sim| của Nₖ",
          value: fmt(absSimSum, 2),
          tok: "abssim",
          color: ACCENT,
        },
        {
          label: "Điểm dự đoán ŷ",
          value: `${fmt(clamp(cf.prediction, 1, 5), 2)} ★`,
          tok: "yhat",
          color: GREEN,
        },
      ]}
    >
      <div className="flex flex-col gap-4 p-4 sm:p-5">
        {/* 5x6 Utility Matrix Table */}
        <div className="overflow-x-auto rounded-2xl border border-line bg-surface">
          <table className="w-full min-w-[560px] border-collapse text-center text-[13px]">
            <thead>
              <tr className="border-b border-line bg-paper-2/75 font-mono text-[11px] text-muted">
                <th className="px-3 py-2.5 text-left">User \ Movie</th>
                {ITEMS.map((item, iIdx) => {
                  const isTargetCol = iIdx === target.i;
                  const nbInfo = cfMode === "item" ? neighborRankMap.get(iIdx) : undefined;
                  return (
                    <th
                      key={item}
                      className={`px-2.5 py-2.5 transition-colors ${
                        isTargetCol
                          ? "bg-accent-soft text-accent"
                          : nbInfo
                            ? "bg-green/10 text-green"
                            : ""
                      }`}
                    >
                      <div>{item}</div>
                      {cfMode === "item" && nbInfo && (
                        <div className="mt-0.5 text-[10px] font-semibold">
                          #{nbInfo.rank} ({fmt(nbInfo.sim, 2)})
                        </div>
                      )}
                    </th>
                  );
                })}
                {cfMode === "user" && (
                  <th className={`px-2.5 py-2.5 ${hiMean ? "bg-accent-soft text-accent" : ""}`}>
                    ȳᵤ
                  </th>
                )}
                {cfMode === "user" && (
                  <th className={`px-2.5 py-2.5 ${hiSim ? "bg-accent-soft text-accent" : ""}`}>
                    sim(u, v)
                  </th>
                )}
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {USERS.map((userLabel, uIdx) => {
                const isTargetRow = uIdx === target.u;
                const nbInfo = cfMode === "user" ? neighborRankMap.get(uIdx) : undefined;
                const rowSim =
                  cfMode === "user" ? cf.simMatrix[target.u]?.[uIdx] ?? 0 : 0;

                return (
                  <tr
                    key={userLabel}
                    className={`transition-colors ${
                      isTargetRow
                        ? "bg-accent-soft/30"
                        : nbInfo
                          ? "bg-green/8"
                          : "hover:bg-paper/50"
                    }`}
                  >
                    <td className="px-3 py-2.5 text-left font-medium text-ink">
                      <div className="flex items-center gap-1.5">
                        <span>{userLabel}</span>
                        {cfMode === "user" && nbInfo && (
                          <span className="rounded-full bg-green/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-green">
                            #{nbInfo.rank}
                          </span>
                        )}
                      </div>
                    </td>

                    {ITEMS.map((_, iIdx) => {
                      const raw = matrix[uIdx][iIdx];
                      const centeredVal = cf.centered[uIdx]?.[iIdx] ?? null;
                      const isSelected = uIdx === target.u && iIdx === target.i;
                      const isNeighborContribution =
                        (cfMode === "user" && iIdx === target.i && neighborRankMap.has(uIdx)) ||
                        (cfMode === "item" && uIdx === target.u && neighborRankMap.has(iIdx));

                      const predHere = clamp(cf.completedMatrix[uIdx][iIdx], 1, 5);

                      return (
                        <td key={iIdx} className="p-1.5">
                          <button
                            type="button"
                            onClick={() => onCellClick(uIdx, iIdx)}
                            className={`flex h-11 w-full flex-col items-center justify-center rounded-xl border font-mono transition-all ${
                              isSelected
                                ? `border-accent bg-accent text-paper shadow-sm ${hiPred ? "scale-105" : ""}`
                                : isNeighborContribution
                                  ? "border-green bg-green/15 text-ink"
                                  : raw === null
                                    ? "cursor-pointer border-dashed border-line bg-paper/75 text-muted hover:border-accent hover:text-accent"
                                    : "border-line/70 bg-surface text-ink"
                            }`}
                          >
                            {raw === null ? (
                              <>
                                <span className="text-[11px] font-bold">
                                  {isSelected ? `ŷ=${fmt(predHere, 2)}` : `? (${fmt(predHere, 1)})`}
                                </span>
                                {isSelected && (
                                  <span className="text-[9px] opacity-85">đang chọn</span>
                                )}
                              </>
                            ) : showCentered || hiMean ? (
                              <>
                                <span
                                  className="text-[12px] font-semibold"
                                  style={{
                                    color:
                                      (centeredVal ?? 0) >= 0 ? GREEN : CORAL,
                                  }}
                                >
                                  {(centeredVal ?? 0) >= 0 ? "+" : ""}
                                  {fmt(centeredVal ?? 0, 2)}
                                </span>
                                <span className="text-[9.5px] text-muted">gốc {raw}★</span>
                              </>
                            ) : (
                              <span className="text-[13px] font-semibold">{raw} ★</span>
                            )}
                          </button>
                        </td>
                      );
                    })}

                    {cfMode === "user" && (
                      <td className="px-2.5 py-2 font-mono text-[12px] text-purple">
                        {fmt(cf.means[uIdx] ?? 0, 2)}
                      </td>
                    )}
                    {cfMode === "user" && (
                      <td className="px-2.5 py-2 font-mono text-[12px]">
                        {uIdx === target.u ? (
                          <span className="text-muted">1.00</span>
                        ) : (
                          <span
                            className={nbInfo ? "font-bold" : ""}
                            style={{
                              color: rowSim >= 0 ? GREEN : CORAL,
                            }}
                          >
                            {rowSim >= 0 ? "+" : ""}
                            {fmt(rowSim, 2)}
                          </span>
                        )}
                      </td>
                    )}
                  </tr>
                );
              })}

              {/* Item stats footer when in Item-Item CF mode */}
              {cfMode === "item" && (
                <>
                  <tr className="bg-paper/70 font-mono text-[11.5px]">
                    <td className="px-3 py-2 text-left text-muted">Trung bình ȳᵢ</td>
                    {ITEMS.map((_, iIdx) => (
                      <td key={iIdx} className="px-2 py-2 text-purple">
                        {fmt(cf.means[iIdx] ?? 0, 2)}
                      </td>
                    ))}
                  </tr>
                  <tr className="bg-paper/70 font-mono text-[11.5px]">
                    <td className="px-3 py-2 text-left text-muted">sim(i, j)</td>
                    {ITEMS.map((_, iIdx) => {
                      const s = cf.simMatrix[target.i]?.[iIdx] ?? 0;
                      return (
                        <td
                          key={iIdx}
                          className="px-2 py-2 font-semibold"
                          style={{
                            color: iIdx === target.i ? "var(--muted)" : s >= 0 ? GREEN : CORAL,
                          }}
                        >
                          {iIdx === target.i ? "1.00" : `${s >= 0 ? "+" : ""}${fmt(s, 2)}`}
                        </td>
                      );
                    })}
                  </tr>
                </>
              )}
            </tbody>
          </table>
        </div>

        {/* Step-by-step Neighbor Interpolation Panel */}
        <div className="rounded-2xl border border-line bg-surface p-4">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-[13px] font-semibold text-ink">
              Giải trình nội suy {cfMode === "user" ? "User-User" : "Item-Item"} cho ô{" "}
              <span className="font-mono text-accent">
                ({USERS[target.u].slice(0, 2)}, {ITEMS[target.i]})
              </span>
            </h4>
            <span className="font-mono text-[12px] text-ink">
              ŷ = {fmt(cf.baseMean, 2)}{" "}
              {cf.prediction - cf.baseMean >= 0 ? "+" : ""}
              {fmt(cf.prediction - cf.baseMean, 2)} ={" "}
              <strong className="text-green">{fmt(cf.prediction, 2)}</strong>
            </span>
          </div>

          {cf.neighbors.length === 0 ? (
            <p className="text-[12.5px] text-muted">
              Chưa có láng giềng nào đã chấm điểm ở hàng/cột này — dự đoán trả về mức trung bình{" "}
              {fmt(cf.baseMean, 2)}.
            </p>
          ) : (
            <div className="grid gap-2 sm:grid-cols-2">
              {cf.neighbors.map((nb, idx) => {
                const name =
                  cfMode === "user" ? USERS[nb.index] : ITEMS[nb.index];
                const prod = nb.sim * nb.centeredRating;
                return (
                  <div
                    key={nb.index}
                    className="flex items-center justify-between rounded-xl border border-line bg-paper/75 px-3 py-2 text-[12px]"
                  >
                    <div>
                      <span className="mr-1.5 font-mono text-[11px] font-bold text-green">
                        #{idx + 1}
                      </span>
                      <span className="font-medium text-ink">{name}</span>
                      <div className="mt-0.5 font-mono text-[11px] text-muted">
                        gốc {nb.rawRating}★ · lệch{" "}
                        {nb.centeredRating >= 0 ? "+" : ""}
                        {fmt(nb.centeredRating, 2)}
                      </div>
                    </div>
                    <div className="text-right font-mono">
                      <div
                        className="text-[12px] font-semibold"
                        style={{ color: nb.sim >= 0 ? GREEN : CORAL }}
                      >
                        sim = {nb.sim >= 0 ? "+" : ""}
                        {fmt(nb.sim, 2)}
                      </div>
                      <div className="text-[10.5px] text-ink-2">
                        sim·Δy = {prod >= 0 ? "+" : ""}
                        {fmt(prod, 2)}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </LabShell>
  );
}

/* ---------------- Pedagogy Content ---------------- */

const tokens: Record<string, TokenInfo> = {
  sim: {
    label: "Độ tương đồng Cosine sim(u, v)",
    desc: "Cosine góc giữa hai vector đánh giá đã trừ trung bình (nằm trong [-1, 1]; +1 là cùng gu, -1 là ngược gu).",
    live: "sim",
    color: GREEN,
  },
  ubar: {
    label: "Tích vô hướng chuẩn hóa ūᵢᵀ ūⱼ",
    desc: "Dương khi hai người cùng khen hoặc cùng chê những bộ phim giống nhau so với mức trung bình riêng của họ.",
    color: ACCENT,
  },
  unorm: {
    label: "Tích chuẩn Euclid ‖ūᵢ‖₂ ‖ūⱼ‖₂",
    desc: "Chuẩn hóa độ dài vector để chỉ số tương đồng bất biến với số lượng phim đã xem hay biên độ chấm điểm.",
    color: PURPLE,
  },
  ybar: {
    label: "Điểm trung bình ȳ",
    desc: "Trung bình cộng các đánh giá đã biết của thực thể (User trong User-CF, hoặc Item trong Item-CF).",
    live: "ybar",
    color: PURPLE,
  },
  yhat: {
    label: "Điểm nội suy dự đoán ŷᵢ,ᵤ",
    desc: "Điểm ước lượng sau khi cộng độ lệch có trọng số của k láng giềng vào trung bình nền ȳᵤ.",
    live: "yhat",
    color: GREEN,
  },
  nk: {
    label: "Tập k láng giềng gần nhất Nₖ",
    desc: "k người dùng (đã xem item i) có độ tương đồng lớn nhất với user u.",
    live: "nk",
    color: AMBER,
  },
  dev: {
    label: "Độ lệch so với trung bình (yᵢ,ᵥ − ȳᵥ)",
    desc: "Khử sự dễ tính/khó tính của láng giềng v trước khi truyền thông tin sang user u.",
    live: "dev",
    color: CORAL,
  },
  abssim: {
    label: "Tổng trị tuyệt đối ∑ |sim(u, v)|",
    desc: "Mẫu số chuẩn hóa giúp phép nội suy hoạt động chính xác ngay cả khi láng giềng mang tương đồng âm!",
    live: "abssim",
    color: ACCENT,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Ở Chương 23, hệ thống Content-Based vấp phải một rào cản lớn: nhiều khi ta <strong>không thể trích xuất</strong>{" "}
        đặc trưng đủ tốt cho một bức tranh, một bản nhạc không lời hay một meme hài hước; hoặc hai bộ phim cùng nhãn{" "}
        <em>“Hành động”</em> nhưng một phim là kiệt tác, một phim là thảm họa.{" "}
        <strong>Lọc cộng tác láng giềng (Neighborhood-Based Collaborative Filtering — CF)</strong> giải quyết bài toán
        bằng trí tuệ đám đông: <em>“Hãy nói cho tôi biết những người có gu giống bạn thích gì, tôi sẽ gợi ý thứ đó cho bạn!”</em>
      </P>
      <P>
        Điều kỳ diệu là CF <strong>không cần bất kỳ mô tả nội dung nào của sản phẩm</strong>. Chỉ nhìn vào các con số
        trong ma trận tiện ích <Tex>{"\\mathbf{Y}"}</Tex>, thuật toán tự động nhận diện ai hợp gu với ai thông qua phép
        chuẩn hóa trừ trung bình và độ tương đồng Cosine.
      </P>
      <Callout title="User-oriented CF vs Item-oriented CF (Chương 24 sách MLCB)">
        Khi số lượng người dùng <Tex>{"N"}</Tex> lớn gấp hàng chục lần số sản phẩm <Tex>{"M"}</Tex> (ví dụ Amazon,
        Netflix), ma trận tương đồng User-User cỡ <Tex>{"N \\times N"}</Tex> quá đồ sộ và thay đổi liên tục. Đảo chiều
        bài toán sang <strong>Item-Item CF</strong> (ma trận <Tex>{"M \\times M"}</Tex> nhỏ và ổn định hơn hẳn) chính là
        bí quyết công nghiệp giúp Amazon bùng nổ doanh số từ năm 2003!
      </Callout>
    </>
  ),
  subtopics: [
    {
      title: "Chuẩn hóa trừ trung bình (Mean-centering)",
      tex: "\\bar{u}_{i} = y_{u,i} - \\bar{y}_u \\quad (\\text{ô } ? \\mapsto 0)",
      body: "Khử thiên lệch 'người chấm thoáng vs người chấm gắt'. Gán 0 cho các ô chưa biết sau khi trừ trung bình tương đương việc giả định mặc định người dùng chấm mức trung bình ȳᵤ của chính họ.",
    },
    {
      title: "Cosine trên dữ liệu chuẩn hóa vs Pearson",
      tex: "\\operatorname{sim}(\\mathbf{u}, \\mathbf{v}) = \\frac{\\bar{\\mathbf{u}}^T\\bar{\\mathbf{v}}}{\\|\\bar{\\mathbf{u}}\\|_2\\|\\bar{\\mathbf{v}}\\|_2} \\in [-1, 1]",
      body: "Tránh hoàn toàn bẫy khoảng cách Euclid hay Cosine trên điểm gốc (luôn dương từ 1..5 sao nên không phân biệt được hai người ngược gu hoàn toàn!).",
    },
    {
      title: "Nội suy k láng giềng có trị tuyệt đối |sim|",
      tex: "\\hat{y}_{i,u} = \\bar{y}_u + \\frac{\\sum_{v \\in \\mathcal{N}_k} \\operatorname{sim}(u,v)(y_{i,v}-\\bar{y}_v)}{\\sum_{v \\in \\mathcal{N}_k} |\\operatorname{sim}(u,v)|}",
      body: "Chia cho tổng trị tuyệt đối |sim| cho phép tận dụng cả láng giềng trái gu (sim < 0): nếu người luôn ngược gu bạn chê 1 sao, đó là tín hiệu tích cực cho bạn!",
    },
    {
      title: "Chuyển đổi đối ngẫu sang Item-Item CF",
      tex: "\\mathbf{Y}_{\\text{item}} = \\mathbf{Y}_{\\text{user}}^T",
      body: "Khi M ≪ N, mỗi sản phẩm có nhiều lượt chấm hơn mỗi người dùng nên vector sản phẩm ít thưa hơn, ma trận sim(item i, item j) tính sẵn ngoại tuyến cực kỳ ổn định.",
    },
  ],
  formulas: [
    {
      title: "Chuẩn hóa Trừ trung bình & Độ tương đồng Cosine",
      caption: "Đưa gốc 0 về mức trung bình riêng của từng người dùng trước khi đo góc giữa hai vector sở thích",
      tex: "\\tok{sim}{\\operatorname{sim}(\\mathbf{u}_i, \\mathbf{u}_j)} = \\frac{\\tok{ubar}{\\bar{\\mathbf{u}}_i^T \\bar{\\mathbf{u}}_j}}{\\tok{unorm}{\\|\\bar{\\mathbf{u}}_i\\|_2\\,\\|\\bar{\\mathbf{u}}_j\\|_2}}, \\quad \\bar{u}_{i,m} = \\begin{cases} y_{i,m} - \\tok{ybar}{\\bar{y}_i} & r_{i,m}=1 \\\\ 0 & r_{i,m}=0 \\end{cases}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao không tính trực tiếp Cosine trên vector điểm gốc <Tex>{"1..5"}</Tex> sao (điền 0 vào ô dấu{" "}
              <Tex>{"?"}</Tex>)?
            </>
          ),
          answer: (
            <>
              Nếu điền 0 vào điểm gốc <Tex>{"[1..5]"}</Tex>, số 0 bị hiểu nhầm là <strong>ghét cay đắng (0 sao)</strong>{" "}
              chứ không phải <em>chưa xem</em>! Hơn nữa mọi điểm đã chấm đều dương nên{" "}
              <Tex>{"\\operatorname{sim} \\ge 0"}</Tex> luôn dương: người chấm phim A 5 sao, phim B 1 sao với người chấm
              phim A 1 sao, phim B 5 sao vẫn có Cosine dương! Trừ đi <Tex>{"\\bar{y}_i"}</Tex> biến điểm khen thành{" "}
              <Tex>{">0"}</Tex>, điểm chê thành <Tex>{"<0"}</Tex>, và số 0 đúng nghĩa <em>trung lập</em>.
            </>
          ),
        },
        {
          question: (
            <>
              Công thức này liên hệ thế nào với Hệ số tương quan Pearson (Pearson Correlation)?
            </>
          ),
          answer: (
            <>
              Hệ số tương quan Pearson chính là Cosine của hai vector đã trừ trung bình khi chỉ xét trên tập các bộ phim{" "}
              <strong>cả hai người cùng đánh giá</strong>. Cách điền 0 sau khi trừ <Tex>{"\\bar{y}_i"}</Tex> trên toàn
              vector trong sách <em>MLCB</em> là biến thể chuẩn hóa toàn cục giúp nhân ma trận nhanh trên dữ liệu thưa{" "}
              <code>scipy.sparse</code>.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính tay độ tương đồng giữa 2 người dùng cùng gu và ngược gu",
          scenario: (
            <>
              Xét 3 phim. An chấm <Tex>{"[5,\\, 1,\\, ?]"}</Tex>, Bình chấm <Tex>{"[4,\\, 2,\\, 5]"}</Tex>, Dũng chấm{" "}
              <Tex>{"[1,\\, 5,\\, ?]"}</Tex>. Tính <Tex>{"\\operatorname{sim}(\\text{An}, \\text{Bình})"}</Tex> và{" "}
              <Tex>{"\\operatorname{sim}(\\text{An}, \\text{Dũng})"}</Tex>.
            </>
          ),
          steps: [
            <>
              Trung bình từng người: <Tex>{"\\bar{y}_{\\text{An}} = 3"}</Tex>,{" "}
              <Tex>{"\\bar{y}_{\\text{Bình}} = (4+2+5)/3 = 3.67"}</Tex>, <Tex>{"\\bar{y}_{\\text{Dũng}} = 3"}</Tex>.
            </>,
            <>
              Vector trừ trung bình (điền 0 ở dấu ?): <Tex>{"\\bar{\\mathbf{u}}_{\\text{An}} = [2,\\, -2,\\, 0]"}</Tex>,{" "}
              <Tex>{"\\bar{\\mathbf{u}}_{\\text{Bình}} = [0.33,\\, -1.67,\\, 1.33]"}</Tex>,{" "}
              <Tex>{"\\bar{\\mathbf{u}}_{\\text{Dũng}} = [-2,\\, 2,\\, 0]"}</Tex>.
            </>,
            <>
              <Tex>{"\\operatorname{sim}(\\text{An}, \\text{Dũng}) = \\frac{2(-2) + (-2)(2)}{\\sqrt{8}\\sqrt{8}} = -1.00"}</Tex>{" "}
              (ngược gu tuyệt đối!); còn{" "}
              <Tex>{"\\operatorname{sim}(\\text{An}, \\text{Bình}) = \\frac{0.67 + 3.33}{\\sqrt{8}\\sqrt{4.67}} \\approx +0.65"}</Tex>.
            </>,
          ],
          result: (
            <>
              Phép chuẩn hóa phát hiện chính xác Bình <strong>cùng gu (+0.65)</strong> và Dũng{" "}
              <strong>trái gu (−1.00)</strong> với An.
            </>
          ),
        },
        {
          title: "Khử thiên lệch người dễ tính vs người khó tính",
          scenario: (
            <>
              Lan rất hào phóng chấm 3 phim là <Tex>{"[5,\\, 5,\\, 3]"}</Tex>, còn Minh rất khắt khe chấm cùng 3 phim đó
              là <Tex>{"[3,\\, 3,\\, 1]"}</Tex>. Họ có hợp gu không?
            </>
          ),
          steps: [
            <>
              Tính trung bình: <Tex>{"\\bar{y}_{\\text{Lan}} = 13/3 \\approx 4.33"}</Tex>,{" "}
              <Tex>{"\\bar{y}_{\\text{Minh}} = 7/3 \\approx 2.33"}</Tex>.
            </>,
            <>
              Sau khi trừ trung bình, CẢ HAI người đều có cùng một vector độ lệch:{" "}
              <Tex>{"\\bar{\\mathbf{u}}_{\\text{Lan}} = \\bar{\\mathbf{u}}_{\\text{Minh}} = [+2/3,\\, +2/3,\\, -4/3]"}</Tex>!
            </>,
          ],
          result: (
            <>
              Độ tương đồng <Tex>{"\\operatorname{sim}(\\text{Lan}, \\text{Minh}) = +1.00"}</Tex> — hai người có khẩu vị
              tương đối trùng khít 100% dù thang điểm lệch nhau đúng 2 sao!
            </>
          ),
        },
      ],
    },
    {
      title: "Công thức Nội suy k Láng giềng Gần nhất",
      caption: "Bấm vào các ô ? trong Lab để kiểm chứng từng con số trong tử số và mẫu số",
      tex: "\\tok{yhat}{\\hat{y}_{i,u}} = \\tok{ybar}{\\bar{y}_u} + \\frac{\\sum_{v \\in \\tok{nk}{\\mathcal{N}_k}} \\tok{sim}{\\operatorname{sim}(u, v)}\\,\\tok{dev}{(y_{i,v} - \\bar{y}_v)}}{\\sum_{v \\in \\tok{nk}{\\mathcal{N}_k}} \\tok{abssim}{|\\operatorname{sim}(u, v)|}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao trong tổng trên tử số ta dùng <Tex>{"(y_{i,v} - \\bar{y}_v)"}</Tex> rồi cộng{" "}
              <Tex>{"\\bar{y}_u"}</Tex> ở ngoài, thay vì lấy trung bình có trọng số trực tiếp <Tex>{"y_{i,v}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Quay lại ví dụ Minh (khắt khe, trung bình 2.3★) và Lan (hào phóng, trung bình 4.3★): nếu Lan thích một phim
              mới và chấm 5★ (tức <Tex>{"+0.7"}</Tex> trên trung bình của Lan), thì dự đoán hợp lý cho Minh phải là{" "}
              <Tex>{"2.3 + 0.7 = 3.0"}</Tex>★ chứ không phải 5★! Nội suy trên <strong>độ lệch chuẩn hóa</strong> giữ trọn
              thang đo cá nhân của từng người.
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao mẫu số phải có dấu trị tuyệt đối <Tex>{"|\\operatorname{sim}(u, v)|"}</Tex>?
            </>
          ),
          answer: (
            <>
              Nếu <Tex>{"\\mathcal{N}_k"}</Tex> chứa 1 láng giềng dương (<Tex>{"+0.6"}</Tex>) và 1 láng giềng âm (
              <Tex>{"-0.6"}</Tex>), không có trị tuyệt đối sẽ làm mẫu số bằng <Tex>{"0.6 + (-0.6) = 0"}</Tex> gây nổ phép
              chia! Có <Tex>{"|\\operatorname{sim}|"}</Tex> đảm bảo tổng độ lớn các trọng số bằng 1.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính điểm dự đoán User-User CF với k = 2",
          scenario: (
            <>
              Cần dự đoán điểm của An (<Tex>{"\\bar{y}_{\\text{An}} = 3.0"}</Tex>) cho Phim C. Hai láng giềng gần nhất đã
              xem Phim C là Bình (<Tex>{"\\operatorname{sim} = 0.83,\\, y = 4,\\, \\bar{y} = 2.6"}</Tex>) và Chi (
              <Tex>{"\\operatorname{sim} = 0.78,\\, y = 5,\\, \\bar{y} = 3.4"}</Tex>).
            </>
          ),
          steps: [
            <>
              Độ lệch của hai láng giềng trên Phim C: <Tex>{"\\Delta_{\\text{Bình}} = 4 - 2.6 = +1.4"}</Tex>;{" "}
              <Tex>{"\\Delta_{\\text{Chi}} = 5 - 3.4 = +1.6"}</Tex>.
            </>,
            <>
              Tử số: <Tex>{"0.83 \\times 1.4 + 0.78 \\times 1.6 = 1.162 + 1.248 = 2.410"}</Tex>; mẫu số:{" "}
              <Tex>{"|0.83| + |0.78| = 1.61"}</Tex>.
            </>,
            <>
              Cộng vào trung bình của An: <Tex>{"\\hat{y} = 3.0 + \\frac{2.410}{1.61} \\approx 3.0 + 1.50 = 4.50"}</Tex>.
            </>,
          ],
          result: (
            <>
              Hệ thống dự đoán An sẽ rất thích Phim C với mức điểm <strong>4.50 sao</strong>.
            </>
          ),
        },
        {
          title: "Khai thác thông tin từ láng giềng ngược gu (sim < 0)",
          scenario: (
            <>
              Giả sử chỉ có duy nhất Dũng đã xem Phim X với <Tex>{"y_{\\text{Dũng}} = 1"}</Tex> sao (trung bình{" "}
              <Tex>{"\\bar{y}_{\\text{Dũng}} = 3.0"}</Tex>), nhưng Dũng ngược gu với An:{" "}
              <Tex>{"\\operatorname{sim}(\\text{An}, \\text{Dũng}) = -0.8"}</Tex>. Tính <Tex>{"\\hat{y}_{\\text{X, An}}"}</Tex>{" "}
              biết <Tex>{"\\bar{y}_{\\text{An}} = 3.2"}</Tex>.
            </>
          ),
          steps: [
            <>
              Độ lệch của Dũng: <Tex>{"y - \\bar{y} = 1 - 3.0 = -2.0"}</Tex> (Dũng rất ghét Phim X).
            </>,
            <>
              Thay vào công thức:{" "}
              <Tex>{"\\hat{y} = 3.2 + \\frac{(-0.8)\\times(-2.0)}{|-0.8|} = 3.2 + \\frac{+1.6}{0.8} = 5.2"}</Tex> (cắt ngưỡng 5.0★).
            </>,
          ],
          result: (
            <>
              Tích của hai dấu âm thành dấu dương: việc người trái gu ghét Phim X đẩy dự đoán của An lên{" "}
              <strong>5.0 sao</strong>!
            </>
          ),
        },
      ],
    },
  ],
  lab: <CollaborativeFilteringLab />,
  experiments: [
    <>
      Bấm lần lượt vào các ô <Tex>{"?"}</Tex> của nhóm <strong>An, Bình, Chi</strong> và nhóm{" "}
      <strong>Dũng, Em</strong>: kiểm chứng cách CF tự động điền điểm cao (~4.5★) cho cụm Phim A–C ở nhóm đầu và cụm
      Phim D–F ở nhóm sau.
    </>,
    <>
      Bật công tắc <strong>Hiển thị giá trị đã trừ trung bình</strong>: thấy ngay bức tranh đối xứng xanh lá (+) và cam
      đỏ (−) giải thích vì sao <Tex>{"\\operatorname{sim}(u_0, u_3) < 0"}</Tex>.
    </>,
    <>
      Chuyển thanh điều khiển từ <strong>User-User CF</strong> sang <strong>Item-Item CF</strong> trên cùng một ô{" "}
      <Tex>{"?"}</Tex>: so sánh xem dự đoán dựa trên các bộ phim tương tự lệch bao nhiêu so với dựa trên người dùng tương tự.
    </>,
    <>
      Kéo <Tex>{"k"}</Tex> từ <Tex>{"1..2"}</Tex> lên <Tex>{"k = 4"}</Tex>: khi <Tex>{"k"}</Tex> đủ lớn để bao gồm cả các
      hàng xóm ở cụm đối lập (<Tex>{"\\operatorname{sim} < 0"}</Tex>), kiểm tra cách công thức trị tuyệt đối vẫn duy trì
      dự đoán nhất quán!
    </>,
  ],
  applications: [
    {
      field: "Thương mại điện tử",
      title: "Amazon Item-to-Item Collaborative Filtering",
      formulaLink: "\\operatorname{sim}(\\text{item } i, \\text{item } j)",
      description:
        "Tính năng kinh điển 'Khách hàng mua sản phẩm này cũng thường mua...' dùng Item-Item Cosine Similarity tính trước hàng đêm cho hàng chục triệu mặt hàng.",
    },
    {
      field: "Âm nhạc & Podcast",
      title: "Khám phá chéo thể loại (Serendipity Discovery)",
      formulaLink: "v \\in \\mathcal{N}_k(u) \\implies \\text{recommend items of } v",
      description:
        "Khác với Content-Based, CF dễ dàng gợi ý một bản nhạc Jazz cho fan nhạc Rock nếu cộng đồng những người nghe giống bạn cũng đang say mê bản Jazz đó.",
    },
    {
      field: "Mạng xã hội",
      title: "Gợi ý kết bạn & Cộng đồng quan tâm chung",
      formulaLink: "\\operatorname{sim}(\\mathbf{u}_i, \\mathbf{u}_j)",
      description:
        "Biểu diễn danh sách trang theo dõi / nhóm tham gia thành ma trận nhị phân thưa, tương đồng Cosine hoặc Jaccard tìm ra ngay những tài khoản gần gũi nhất.",
    },
  ],
  exercises: [
    {
      title: "So sánh bộ nhớ và chi phí tính toán User-CF vs Item-CF",
      kind: "Tính toán",
      formulaTex: "\\mathcal{O}(N^2) \\;\\text{vs}\\; \\mathcal{O}(M^2)",
      sourceNote: "Sách MLCB Chương 24 — Item-Item CF",
      problem: (
        <>
          Một nền tảng xem phim có <Tex>{"N = 2{,}000{,}000"}</Tex> người dùng và <Tex>{"M = 10{,}000"}</Tex> bộ phim.
          Giả sử mỗi số thực dấu phẩy động 32-bit chiếm 4 byte. Hãy tính dung lượng bộ nhớ cần thiết để lưu trữ trọn vẹn
          ma trận tương đồng của <strong>User-User CF</strong> so với <strong>Item-Item CF</strong>.
        </>
      ),
      hint: <>Tính <Tex>{"N^2 \\times 4"}</Tex> byte và <Tex>{"M^2 \\times 4"}</Tex> byte (1 GB <Tex>{"\\approx 10^9"}</Tex> byte).</>,
      solutionSteps: [
        <>
          Với User-User CF: số phần tử là <Tex>{"N^2 = (2\\times 10^6)^2 = 4\\times 10^{12}"}</Tex>, tốn{" "}
          <Tex>{"16\\times 10^{12}\\text{ byte} \\approx 16\\text{ TB}"}</Tex> RAM!
        </>,
        <>
          Với Item-Item CF: số phần tử là <Tex>{"M^2 = (10^4)^2 = 10^8"}</Tex>, chỉ tốn{" "}
          <Tex>{"4\\times 10^8\\text{ byte} \\approx 400\\text{ MB}"}</Tex> RAM!
        </>,
      ],
      finalAnswer: (
        <>
          Ma trận Item-Item nhỏ hơn gấp <strong>40,000 lần</strong> (400 MB so với 16 TB) và dễ dàng nằm trọn trên RAM một máy chủ đơn lẻ!
        </>
      ),
    },
    {
      title: "Chứng minh tính bất biến tỷ lệ dương của Cosine Similarity",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\operatorname{sim}(\\alpha\\bar{\\mathbf{u}}, \\beta\\bar{\\mathbf{v}}) = \\operatorname{sim}(\\bar{\\mathbf{u}}, \\bar{\\mathbf{v}})",
      sourceNote: "Bài tập đại số tuyến tính cho CF",
      problem: (
        <>
          Người dùng A dùng thang điểm 5 sao (độ lệch quanh trung bình là <Tex>{"\\bar{\\mathbf{u}}"}</Tex>), còn người
          dùng B chấm y hệt trên thang điểm 100 điểm (mọi đánh giá gấp 20 lần A: <Tex>{"y_{B,i} = 20 y_{A,i} + 10"}</Tex>).
          Chứng minh rằng sau bước trừ trung bình, <Tex>{"\\operatorname{sim}(A, B) = 1"}</Tex>.
        </>
      ),
      hint: <>Kiểm tra trung bình mới <Tex>{"\\bar{y}_B"}</Tex> theo <Tex>{"\\bar{y}_A"}</Tex> rồi rút gọn hằng số dương 20.</>,
      solutionSteps: [
        <>
          Trung bình của B: <Tex>{"\\bar{y}_B = \\frac{1}{|\\mathcal{I}|}\\sum (20 y_{A,i} + 10) = 20\\bar{y}_A + 10"}</Tex>.
        </>,
        <>
          Trừ trung bình: <Tex>{"y_{B,i} - \\bar{y}_B = (20 y_{A,i} + 10) - (20\\bar{y}_A + 10) = 20(y_{A,i} - \\bar{y}_A)"}</Tex>,
          suy ra <Tex>{"\\bar{\\mathbf{u}}_B = 20\\bar{\\mathbf{u}}_A"}</Tex>.
        </>,
        <>
          Thay vào Cosine:{" "}
          <Tex>{"\\operatorname{sim}(A, B) = \\frac{\\bar{\\mathbf{u}}_A^T(20\\bar{\\mathbf{u}}_A)}{\\|\\bar{\\mathbf{u}}_A\\|_2 \\cdot 20\\|\\bar{\\mathbf{u}}_A\\|_2} = 1"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          Kết hợp <strong>trừ trung bình + chuẩn hóa Cosine</strong> giúp độ tương đồng bất biến với mọi phép biến đổi
          tuyến tính bậc nhất dương <Tex>{"a y + b\\; (a > 0)"}</Tex> của thang điểm!
        </>
      ),
    },
    {
      title: "Bẫy thực chiến: Ảo giác tương đồng tuyệt đối khi trùng đúng 1 sản phẩm",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\operatorname{sim}'(u, v) = \\frac{|\\mathcal{I}_{uv}|}{|\\mathcal{I}_{uv}| + \\gamma}\\operatorname{sim}(u, v)",
      sourceNote: "Kinh nghiệm hệ thống gợi ý thực tế",
      problem: (
        <>
          Khi tính tương quan Pearson chỉ trên tập giao <Tex>{"\\mathcal{I}_{uv}"}</Tex> (những phim cả <Tex>{"u"}</Tex>{" "}
          và <Tex>{"v"}</Tex> cùng xem), nếu hai người tình cờ chỉ xem chung đúng <strong>2 bộ phim</strong> và chấm lệch
          cùng chiều, Pearson trả về <Tex>{"\\operatorname{sim} = +1.00"}</Tex>, đánh bại cả một người bạn đã xem chung{" "}
          <strong>50 bộ phim</strong> có <Tex>{"\\operatorname{sim} = +0.94"}</Tex>! Làm sao sửa lỗi này?
        </>
      ),
      hint: <>Nhân thêm hệ số co rút (shrinkage / significance weighting) phụ thuộc vào kích thước tập giao <Tex>{"|\\mathcal{I}_{uv}|"}</Tex>.</>,
      solutionSteps: [
        <>
          Với <Tex>{"|\\mathcal{I}_{uv}| = 2"}</Tex>, mọi cặp điểm khác hằng số đều nằm trên một đường thẳng nên tương
          quan tuyến tính đạt <Tex>{"\\pm 1"}</Tex> hoàn toàn do nhiễu mẫu nhỏ.
        </>,
        <>
          Áp dụng hệ số co rút (ví dụ <Tex>{"\\gamma = 10"}</Tex>): người xem chung 2 phim chỉ còn{" "}
          <Tex>{"\\frac{2}{2+10}(1.0) = 0.17"}</Tex>, trong khi người xem chung 50 phim đạt{" "}
          <Tex>{"\\frac{50}{50+10}(0.94) = 0.78"}</Tex>! (Lưu ý: cách điền 0 trên toàn vector trong sách MLCB cũng tự nhiên
          phạt chuẩn mẫu số khi hai người ít giao nhau).
        </>,
      ],
      finalAnswer: (
        <>
          Luôn áp dụng <strong>Significance Weighting</strong> <Tex>{"\\frac{|\\mathcal{I}_{uv}|}{|\\mathcal{I}_{uv}| + \\gamma}"}</Tex>{" "}
          (hoặc chuẩn hóa trên không gian chung) để không bị đánh lừa bởi các cặp ít dữ liệu giao thoa.
        </>
      ),
    },
  ],
  takeaways: [
    <>
      Neighborhood CF khai thác trực tiếp mối quan hệ cộng đồng trong ma trận tiện ích mà không đòi hỏi đặc trưng nội
      dung sản phẩm.
    </>,
    <>
      Luôn <strong>trừ trung bình</strong> trước khi điền 0 và tính Cosine để tách biệt sự khắt khe cá nhân và phân biệt
      rõ láng giềng cùng gu (+) với trái gu (−).
    </>,
    <>
      Trong các hệ thống lớn có số người dùng áp đảo số sản phẩm (<Tex>{"N \\gg M"}</Tex>),{" "}
      <strong>Item-Item CF</strong> vượt trội về tốc độ, bộ nhớ và độ ổn định.
    </>,
    <>
      Khi ma trận quá thưa đến mức hai người cùng gu vẫn không xem trùng bộ phim nào, ta cần bước nhảy vọt sang{" "}
      <strong>Matrix Factorization</strong> (Chương 25) để nén sang không gian nhân tố ẩn!
    </>,
  ],
};

export default function CollaborativeFilteringLesson() {
  return <CompleteLesson data={data} />;
}
