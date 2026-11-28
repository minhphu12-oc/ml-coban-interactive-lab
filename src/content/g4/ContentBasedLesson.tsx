"use client";

import { useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Slider } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import { fitContentBasedUser } from "@/lib/ml/g4";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const TAGS = ["Action", "Sci-Fi", "Romance", "Comedy"] as const;

type MovieItem = {
  id: number;
  title: string;
  year: number;
  features: [number, number, number, number];
};

const MOVIES: MovieItem[] = [
  { id: 0, title: "The Matrix", year: 1999, features: [0.95, 1.0, 0.1, 0.05] },
  { id: 1, title: "Inception", year: 2010, features: [0.85, 0.95, 0.2, 0.05] },
  { id: 2, title: "Avengers: Endgame", year: 2019, features: [1.0, 0.8, 0.15, 0.35] },
  { id: 3, title: "Titanic", year: 1997, features: [0.2, 0.0, 1.0, 0.1] },
  { id: 4, title: "La La Land", year: 2016, features: [0.05, 0.0, 0.95, 0.65] },
  { id: 5, title: "Guardians of the Galaxy", year: 2014, features: [0.85, 0.9, 0.25, 0.85] },
];

const PRESET_SCIFI: (number | null)[] = [5, null, 4, 1, null, 5];
const PRESET_ROMCOM: (number | null)[] = [1, null, 2, 5, 5, null];

/* ---------------- Interactive Lab ---------------- */

function ContentBasedLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [ratings, setRatings] = useState<(number | null)[]>(() => [...PRESET_SCIFI]);
  const [lambda, setLambda] = useState<number>(0.25);

  const featureMatrix = useMemo(() => MOVIES.map((m) => [...m.features]), []);
  const profile = useMemo(
    () => fitContentBasedUser(featureMatrix, ratings, lambda),
    [featureMatrix, ratings, lambda],
  );

  const bestUnratedId = useMemo(() => {
    let bestIdx = -1;
    let bestScore = -Infinity;
    for (let m = 0; m < MOVIES.length; m++) {
      if (ratings[m] === null && profile.predictions[m] > bestScore) {
        bestScore = profile.predictions[m];
        bestIdx = m;
      }
    }
    return bestIdx;
  }, [ratings, profile.predictions]);

  useEffect(() => {
    const topPred =
      bestUnratedId >= 0 ? fmt(clamp(profile.predictions[bestUnratedId], 1, 5), 2) : "—";
    store.setValues({
      yhat: topPred,
      wn: `[${profile.w.map((v) => fmt(v, 2)).join(", ")}]`,
      bn: fmt(profile.b, 2),
      lam: fmt(lambda, 2),
      loss: fmt(profile.totalLoss, 3),
      rmn: `${profile.ratedCount}/${MOVIES.length}`,
      frob: fmt(profile.w.reduce((s, v) => s + v * v, 0), 2),
    });
  }, [store, profile, lambda, bestUnratedId]);

  const setMovieRating = (idx: number, val: number | null) => {
    setRatings((prev) => prev.map((r, i) => (i === idx ? val : r)));
  };

  const hiX = active === "xm";
  const hiW = active === "wn" || active === "frob";
  const hiPred = active === "yhat";
  const hiRated = active === "rmn" || active === "loss";

  const maxAbsW = Math.max(1.5, ...profile.w.map((v) => Math.abs(v)));

  return (
    <LabShell
      title="Gợi ý phim dựa trên nội dung (Content-Based)"
      hint="Bấm 1..5 ★ để chấm điểm hoặc ? để ẩn đánh giá và xem điểm dự đoán trực tiếp"
      toolbar={
        <>
          <LabButton onClick={() => setRatings([...PRESET_SCIFI])}>Gu Hành động / Sci-Fi</LabButton>
          <LabButton onClick={() => setRatings([...PRESET_ROMCOM])}>Gu Lãng mạn / Hài</LabButton>
          <LabButton onClick={() => setRatings(MOVIES.map(() => null))}>Đặt hết là ?</LabButton>
        </>
      }
      controls={
        <>
          <Slider
            label="Điều chuẩn Ridge"
            tex="\lambda"
            tok="lam"
            value={lambda}
            min={0.01}
            max={10}
            log
            format={(v) => v.toFixed(2)}
            onChange={setLambda}
          />
          <div className="rounded-xl border border-line bg-paper/70 p-3 text-[12px] leading-relaxed text-ink-2">
            <div className="mb-1 font-semibold text-ink">Cơ chế học độc lập từng User:</div>
            Chỉ từ <span className="font-mono text-accent">{profile.ratedCount}</span> bộ phim bạn đã
            đánh giá, hệ thống giải phương trình Ridge để suy ra vector khẩu vị{" "}
            <Tex>{"\\mathbf{w}_n \\in \\mathbb{R}^4"}</Tex> và chấm điểm mọi phim mang dấu{" "}
            <span className="font-mono font-semibold text-amber">?</span>.
          </div>
        </>
      }
      stats={[
        { label: "Phim đã đánh giá", value: `${profile.ratedCount} / ${MOVIES.length}`, tok: "rmn" },
        { label: "Thiên lệch bₙ", value: fmt(profile.b, 2), tok: "bn", color: PURPLE },
        {
          label: "Chuẩn ‖wₙ‖₂²",
          value: fmt(profile.w.reduce((s, v) => s + v * v, 0), 2),
          tok: "frob",
          color: ACCENT,
        },
        { label: "Hàm mục tiêu Jₙ", value: fmt(profile.totalLoss, 3), tok: "loss", color: CORAL },
        {
          label: "Top gợi ý (?)",
          value: bestUnratedId >= 0 ? MOVIES[bestUnratedId].title : "Đã chấm hết",
          tok: "yhat",
          color: GREEN,
        },
      ]}
    >
      <div className="flex flex-col gap-4 p-4 sm:p-5">
        {/* Movie Table */}
        <div className="overflow-x-auto rounded-2xl border border-line bg-surface">
          <table className="w-full min-w-[560px] border-collapse text-left text-[13px]">
            <thead>
              <tr className="border-b border-line bg-paper-2/70 font-mono text-[11px] uppercase tracking-wider text-muted">
                <th className="px-3.5 py-2.5">Bộ phim (Item m)</th>
                <th className={`px-3 py-2.5 transition-colors ${hiX ? "bg-accent-soft text-accent" : ""}`}>
                  Đặc trưng xₘ (Action · Sci · Rom · Com)
                </th>
                <th className={`px-3 py-2.5 transition-colors ${hiRated ? "bg-accent-soft text-accent" : ""}`}>
                  Đánh giá yₘₙ
                </th>
                <th className={`px-3.5 py-2.5 text-right transition-colors ${hiPred ? "bg-accent-soft text-accent" : ""}`}>
                  Dự đoán ŷₘₙ
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {MOVIES.map((movie, idx) => {
                const r = ratings[idx];
                const rawPred = profile.predictions[idx];
                const clippedPred = clamp(rawPred, 1, 5);
                const isBest = idx === bestUnratedId;
                return (
                  <tr
                    key={movie.id}
                    className={`transition-colors ${
                      isBest ? "bg-accent-soft/35" : "hover:bg-paper/60"
                    }`}
                  >
                    <td className="px-3.5 py-2.5">
                      <div className="flex items-center gap-2">
                        <span className="font-medium text-ink">{movie.title}</span>
                        <span className="font-mono text-[11px] text-muted">({movie.year})</span>
                        {isBest && (
                          <span className="rounded-full bg-green/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-green">
                            ★ Gợi ý #1
                          </span>
                        )}
                      </div>
                    </td>

                    {/* Feature tags */}
                    <td className={`px-3 py-2.5 transition-colors ${hiX ? "bg-accent-soft/50" : ""}`}>
                      <div className="flex items-center gap-1.5">
                        {TAGS.map((tag, tIdx) => {
                          const val = movie.features[tIdx];
                          return (
                            <div
                              key={tag}
                              title={`${tag}: ${val.toFixed(2)}`}
                              className="flex flex-col items-center rounded-lg border border-line bg-paper px-1.5 py-1"
                            >
                              <span className="font-mono text-[9.5px] text-muted">{tag.slice(0, 3)}</span>
                              <div className="mt-0.5 h-1 w-7 overflow-hidden rounded-full bg-line">
                                <div
                                  className="h-full rounded-full"
                                  style={{ width: `${val * 100}%`, background: ACCENT }}
                                />
                              </div>
                              <span className="mt-0.5 font-mono text-[10px] text-ink-2">
                                {val.toFixed(1)}
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    </td>

                    {/* Star / ? selector */}
                    <td className={`px-3 py-2.5 transition-colors ${hiRated && r !== null ? "bg-coral-soft/45" : ""}`}>
                      <div className="inline-flex items-center gap-1 rounded-full border border-line bg-paper p-0.5">
                        {[1, 2, 3, 4, 5].map((star) => {
                          const activeStar = r !== null && star <= r;
                          const exactStar = r === star;
                          return (
                            <button
                              key={star}
                              type="button"
                              onClick={() => setMovieRating(idx, exactStar ? null : star)}
                              title={`Chấm ${star} sao`}
                              className={`h-6 w-6 rounded-full font-mono text-[11px] transition-all ${
                                activeStar
                                  ? "bg-amber/20 font-bold text-amber"
                                  : "text-muted hover:text-ink"
                              }`}
                            >
                              ★
                            </button>
                          );
                        })}
                        <button
                          type="button"
                          onClick={() => setMovieRating(idx, null)}
                          title="Đặt thành chưa xem (?)"
                          className={`ml-0.5 rounded-full px-2 py-0.5 font-mono text-[11px] font-semibold transition-all ${
                            r === null
                              ? "bg-accent text-paper"
                              : "text-muted hover:bg-paper-2 hover:text-ink"
                          }`}
                        >
                          ?
                        </button>
                      </div>
                    </td>

                    {/* Live Prediction */}
                    <td className={`px-3.5 py-2.5 text-right font-mono transition-colors ${hiPred ? "bg-accent-soft/50" : ""}`}>
                      {r === null ? (
                        <div className="inline-flex flex-col items-end">
                          <span
                            className="text-[14px] font-bold"
                            style={{ color: clippedPred >= 3.8 ? GREEN : clippedPred <= 2.3 ? CORAL : INK }}
                          >
                            {fmt(clippedPred, 2)} ★
                          </span>
                          <span className="text-[10px] text-muted">raw {fmt(rawPred, 2)}</span>
                        </div>
                      ) : (
                        <div className="inline-flex flex-col items-end">
                          <span className="text-[12.5px] text-ink-2">ŷ = {fmt(rawPred, 2)}</span>
                          <span className="text-[10px] text-muted">
                            lệch {rawPred - r >= 0 ? "+" : ""}
                            {fmt(rawPred - r, 2)}
                          </span>
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Learned Taste Vector w_n Bar Chart */}
        <div
          className={`rounded-2xl border p-4 transition-all ${
            hiW ? "border-accent bg-accent-soft/35" : "border-line bg-surface"
          }`}
        >
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="h-2 w-2 rounded-full bg-accent" />
              <h4 className="text-[13px] font-semibold text-ink">
                Hồ sơ khẩu vị người dùng học được <Tex>{"\\mathbf{w}_n"}</Tex> (Ridge{" "}
                <Tex>{`\\lambda = ${lambda.toFixed(2)}`}</Tex>)
              </h4>
            </div>
            <span className="font-mono text-[11.5px] text-muted">
              bₙ = {fmt(profile.b, 2)} (điểm nền trung lập)
            </span>
          </div>

          <div className="grid gap-2.5 sm:grid-cols-2">
            {TAGS.map((tag, idx) => {
              const val = profile.w[idx] ?? 0;
              const pct = clamp((Math.abs(val) / maxAbsW) * 50, 0, 50);
              const pos = val >= 0;
              return (
                <div key={tag} className="rounded-xl border border-line bg-paper/75 px-3 py-2">
                  <div className="mb-1 flex items-center justify-between text-[12px]">
                    <span className="font-medium text-ink">{tag}</span>
                    <span
                      className="font-mono font-semibold"
                      style={{ color: pos ? GREEN : CORAL }}
                    >
                      w_{idx + 1} = {val >= 0 ? "+" : ""}
                      {fmt(val, 2)}
                    </span>
                  </div>
                  <div className="relative h-2.5 overflow-hidden rounded-full bg-paper-2">
                    <div className="absolute top-0 bottom-0 left-1/2 w-px bg-ink/30" />
                    <div
                      className="absolute top-0 bottom-0 rounded-full transition-all duration-300"
                      style={{
                        left: pos ? "50%" : `${50 - pct}%`,
                        width: `${pct}%`,
                        background: pos ? GREEN : CORAL,
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </LabShell>
  );
}

/* ---------------- Pedagody Content ---------------- */

const tokens: Record<string, TokenInfo> = {
  yhat: {
    label: "Điểm dự đoán ŷₘₙ",
    desc: "Số sao mô hình ước lượng người dùng n sẽ chấm cho bộ phim m.",
    live: "yhat",
    color: GREEN,
  },
  xm: {
    label: "Vector đặc trưng item xₘ",
    desc: "Hồ sơ nội dung của bộ phim m (thể loại, diễn viên, đạo diễn, từ khóa TF-IDF...).",
    color: ACCENT,
  },
  wn: {
    label: "Vector khẩu vị wₙ",
    desc: "Trọng số sở thích riêng của người dùng n đối với từng đặc trưng nội dung.",
    live: "wn",
    color: ACCENT,
  },
  bn: {
    label: "Thiên lệch người dùng bₙ",
    desc: "Mức chấm điểm hào phóng hay khắt khe trung bình của người dùng n.",
    live: "bn",
    color: PURPLE,
  },
  loss: {
    label: "Hàm mất mát gộp J(W, b)",
    desc: "Tổng bình phương sai số trên các ô đã đánh giá cộng thành phần điều chuẩn Frobenius.",
    live: "loss",
    color: CORAL,
  },
  rmn: {
    label: "Chỉ báo đánh giá rₘₙ",
    desc: "rₘₙ = 1 nếu người dùng n đã đánh giá sản phẩm m, ngược lại rₘₙ = 0 (ô dấu ?).",
    live: "rmn",
    color: AMBER,
  },
  lam: {
    label: "Hệ số điều chuẩn Ridge λ",
    desc: "Giữ chuẩn của wₙ không phình quá lớn khi người dùng mới chỉ chấm rất ít phim.",
    live: "lam",
    color: PURPLE,
  },
  frob: {
    label: "Chuẩn Frobenius ‖W‖_F²",
    desc: "Tổng bình phương mọi phần tử của ma trận trọng số W = [w₁, ..., w_N], bằng ∑ₙ ‖wₙ‖₂².",
    live: "frob",
    color: ACCENT,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Mở đầu Phần V của cuốn <em>Machine Learning cơ bản</em>, hãy hình dung ma trận tiện ích (
        <strong>Utility Matrix</strong>) khổng lồ của Netflix hay Shopee: hàng triệu người dùng và hàng trăm nghìn bộ
        phim/sản phẩm, nhưng hơn <strong>99% các ô là dấu hỏi chấm (?)</strong> vì không ai xem hết mọi bộ phim trên
        đời. Nhiệm vụ của <strong>Hệ thống gợi ý (Recommender System)</strong> là lấp đầy những dấu hỏi đó để mang đúng
        thứ người dùng thích lên trang nhất.
      </P>
      <P>
        Cách tiếp cận tự nhiên đầu tiên là <strong>Gợi ý dựa trên nội dung (Content-Based Systems)</strong>: nếu bạn
        liên tục chấm 5 sao cho <em>The Matrix</em> và <em>Guardians of the Galaxy</em> nhưng chỉ chấm 1 sao cho{" "}
        <em>Titanic</em>, hệ thống sẽ nhìn vào <strong>nhãn nội dung</strong> của từng phim và học một bộ phân loại/hồi
        quy tuyến tính riêng cho bạn!
      </P>
      <Callout title="Trực giác cốt lõi: Mỗi người dùng là một bài toán Ridge Regression độc lập">
        Khi vector đặc trưng nội dung <Tex>{"\\mathbf{x}_m \\in \\mathbb{R}^d"}</Tex> của từng bộ phim đã biết trước,
        việc dự đoán điểm số của người dùng thứ <Tex>{"n"}</Tex> hoàn toàn không phụ thuộc vào các người dùng khác: ta
        chỉ việc khớp đường hồi quy tuyến tính <Tex>{"\\hat{y}_{mn} = \\mathbf{x}_m^T\\mathbf{w}_n + b_n"}</Tex> trên
        tập nhỏ những phim người đó đã xem!
      </Callout>
    </>
  ),
  subtopics: [
    {
      title: "Ma trận tiện ích (Utility Matrix) & Độ thưa",
      tex: "r_{mn} = \\begin{cases} 1 & \\text{nếu user } n \\text{ đã chấm item } m \\\\ 0 & \\text{nếu chưa biết (?)} \\end{cases}",
      body: "Ma trận Y cỡ M × N lưu mức độ yêu thích (1–5 sao hoặc lượt click). Đặc trưng lớn nhất của bài toán gợi ý là ma trận cực thưa (sparse): đa số phần tử chưa được quan sát.",
    },
    {
      title: "Xây dựng hồ sơ sản phẩm (Item Profile xₘ)",
      tex: "\\mathbf{x}_m = [x_{m1}, x_{m2}, \\dots, x_{md}]^T",
      body: "Với phim, xₘ có thể là vector thể loại, đạo diễn, diễn viên; với tin tức/bài báo khoa học, xₘ thường là vector TF-IDF hoặc embedding ngữ nghĩa trích xuất từ văn bản.",
    },
    {
      title: "Tách bài toán N người dùng song song",
      tex: "J(\\mathbf{W}, \\mathbf{b}) = \\sum_{n=1}^{N} J_n(\\mathbf{w}_n, b_n)",
      body: "Vì hàm mất mát tổng là tổng của N hàm con hoàn toàn rời nhau theo từng cột wₙ, ta có thể huấn luyện hoặc cập nhật khẩu vị cho hàng triệu user song song trên các luồng độc lập.",
    },
    {
      title: "Ưu điểm Item Cold-Start & Bẫy bong bóng lọc",
      tex: "\\text{Item mới } m' \\implies \\hat{y}_{m'n} = \\mathbf{x}_{m'}^T\\mathbf{w}_n + b_n",
      body: "Content-Based gợi ý ngay được sản phẩm vừa ra mắt chưa ai chấm điểm (miễn có mô tả x_{m'}). Tuy nhiên nó không thể gợi ý chéo sang lĩnh vực mới ngoài lịch sử cũ của user.",
    },
  ],
  formulas: [
    {
      title: "Mô hình Điểm sở thích Tuyến tính theo Nội dung",
      caption: "Tích vô hướng đo độ khớp giữa đặc trưng sản phẩm và khẩu vị riêng của từng người dùng",
      tex: "\\tok{yhat}{\\hat{y}_{mn}} = \\tok{xm}{\\mathbf{x}_m^T}\\tok{wn}{\\mathbf{w}_n} + \\tok{bn}{b_n}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao mỗi người dùng cần một hệ số thiên lệch <Tex>{"b_n"}</Tex> riêng biệt?
            </>
          ),
          answer: (
            <>
              Trong thực tế có người rất dễ tính (phim bình thường cũng cho 4 sao, <Tex>{"b_n \\approx 4"}</Tex>) và có
              nhà phê bình cực kỳ khắt khe (trung bình chỉ cho 2.5 sao). Tách riêng <Tex>{"b_n"}</Tex> giúp vector{" "}
              <Tex>{"\\mathbf{w}_n"}</Tex> phản ánh thuần túy <strong>sự yêu/ghét tương đối</strong> với từng thể loại
              thay vì gánh cả mức nền chấm điểm.
            </>
          ),
        },
        {
          question: (
            <>
              Khi một phần tử <Tex>{"w_{nk} < 0"}</Tex> mang dấu âm thì điều đó có ý nghĩa gì?
            </>
          ),
          answer: (
            <>
              Giả sử <Tex>{"b_n = 3.2"}</Tex> và trọng số thể loại <em>Romance</em> là <Tex>{"w_{n,\\text{Rom}} = -1.8"}</Tex>.
              Mỗi khi một bộ phim mang đậm yếu tố lãng mạn (<Tex>{"x_{m,\\text{Rom}} \\approx 1"}</Tex>), điểm dự đoán sẽ
              bị <strong>trừ đi 1.8 sao</strong> — biểu thị sự dị ứng/không hợp gu rõ rệt!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính điểm dự đoán cho bộ phim chưa xem",
          scenario: (
            <>
              Người dùng Bình có khẩu vị <Tex>{"\\mathbf{w}_n = [1.5,\\, 1.2,\\, -1.6,\\, 0.4]^T"}</Tex> (Action, Sci-Fi,
              Romance, Comedy) và <Tex>{"b_n = 2.6"}</Tex>. Tính điểm dự đoán cho <em>Inception</em> có{" "}
              <Tex>{"\\mathbf{x}_m = [0.85,\\, 0.95,\\, 0.20,\\, 0.05]^T"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tính tích vô hướng:{" "}
              <Tex>{"\\mathbf{x}_m^T\\mathbf{w}_n = 0.85(1.5) + 0.95(1.2) + 0.20(-1.6) + 0.05(0.4) = 1.275 + 1.14 - 0.32 + 0.02 = 2.115"}</Tex>.
            </>,
            <>
              Cộng thiên lệch cá nhân: <Tex>{"\\hat{y}_{mn} = 2.115 + 2.6 = 4.715"}</Tex> sao.
            </>,
          ],
          result: (
            <>
              Hệ thống dự đoán Bình sẽ chấm <strong>4.72 sao</strong> và tự tin đẩy <em>Inception</em> lên đầu danh sách gợi ý.
            </>
          ),
        },
        {
          title: "Gợi ý đồng thời cho N người dùng bằng phép nhân ma trận",
          scenario: (
            <>
              Cho 2 phim <Tex>{"\\mathbf{X} = \\begin{bmatrix} 1 & 0 \\\\ 0 & 1 \\end{bmatrix}"}</Tex> (Hành động vs Tình
              cảm) và 2 người dùng có <Tex>{"\\mathbf{W} = \\begin{bmatrix} 2 & -1 \\\\ -1 & 1.5 \\end{bmatrix}"}</Tex>,{" "}
              <Tex>{"\\mathbf{b}^T = [3,\\, 3.5]"}</Tex>.
            </>
          ),
          steps: [
            <>
              Nhân ma trận <Tex>{"\\mathbf{X}\\mathbf{W} = \\begin{bmatrix} 2 & -1 \\\\ -1 & 1.5 \\end{bmatrix}"}</Tex>.
            </>,
            <>
              Cộng <Tex>{"\\mathbf{1}\\mathbf{b}^T"}</Tex> theo từng cột user:{" "}
              <Tex>{"\\hat{\\mathbf{Y}} = \\begin{bmatrix} 5.0 & 2.5 \\\\ 2.0 & 5.0 \\end{bmatrix}"}</Tex>.
            </>,
          ],
          result: (
            <>
              User 1 hợp phim 1 (<strong>5.0 sao</strong>), còn User 2 hợp phim 2 (<strong>5.0 sao</strong>).
            </>
          ),
        },
      ],
    },
    {
      title: "Hàm mục tiêu Đa người dùng với Điều chuẩn Ridge",
      caption: "Chỉ tính sai số trên các ô rₘₙ = 1 đã biết và phạt chuẩn Frobenius ‖W‖_F²",
      tex: "\\tok{loss}{J(\\mathbf{W}, \\mathbf{b})} = \\frac{1}{2}\\sum_{n=1}^{N}\\sum_{m:\\,\\tok{rmn}{r_{mn}=1}} \\big(\\tok{xm}{\\mathbf{x}_m^T}\\tok{wn}{\\mathbf{w}_n} + \\tok{bn}{b_n} - y_{mn}\\big)^2 + \\frac{\\tok{lam}{\\lambda}}{2}\\tok{frob}{\\|\\mathbf{W}\\|_F^2}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao điều chuẩn Ridge <Tex>{"\\frac{\\lambda}{2}\\|\\mathbf{W}\\|_F^2"}</Tex> lại sống còn trong Hệ
              thống gợi ý?
            </>
          ),
          answer: (
            <>
              Giả sử vector phim có <Tex>{"d = 100"}</Tex> đặc trưng nhưng người dùng mới chỉ chấm <strong>3 bộ phim</strong>{" "}
              (<Tex>{"|\\mathcal{I}_n| = 3 \\ll d"}</Tex>). Nếu <Tex>{"\\lambda = 0"}</Tex>, hệ phương trình bị thiếu định
              trầm trọng (vô số nghiệm khớp tuyệt đối 3 phim đó nhưng dự đoán lố bịch −20 hay +30 sao cho phim khác!).
              Cộng <Tex>{"\\lambda\\mathbf{I}"}</Tex> làm ma trận khả nghịch chặt và ép các đặc trưng chưa có bằng chứng
              về 0.
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao chuẩn Frobenius <Tex>{"\\|\\mathbf{W}\\|_F^2"}</Tex> không bao gồm vector thiên lệch{" "}
              <Tex>{"\\mathbf{b}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Nếu phạt cả <Tex>{"b_n^2"}</Tex> khi <Tex>{"\\lambda"}</Tex> lớn, dự đoán của người dùng mới sẽ bị kéo tụt
              về <strong>0 sao</strong> thay vì nằm quanh trung bình thực tế (~3–4 sao). Không phạt <Tex>{"b_n"}</Tex>{" "}
              bảo đảm khi <Tex>{"\\lambda \\to \\infty"}</Tex>, mọi dự đoán hội tụ mượt về trung bình các đánh giá của
              chính người dùng đó!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Giải nghiệm Ridge khi người dùng mới chấm đúng 1 bộ phim",
          scenario: (
            <>
              User mới chỉ chấm duy nhất 1 phim hành động <Tex>{"\\mathbf{x}_1 = [1, 0]^T"}</Tex> với{" "}
              <Tex>{"y_1 = 5"}</Tex> sao, xét mô hình cố định nền <Tex>{"b_n = 3"}</Tex> và <Tex>{"\\lambda = 1"}</Tex>.
            </>
          ),
          steps: [
            <>
              Phần dư cần giải thích bởi đặc trưng là <Tex>{"\\tilde{y}_1 = y_1 - b_n = 5 - 3 = 2"}</Tex>.
            </>,
            <>
              Lập phương trình chuẩn Ridge:{" "}
              <Tex>{"(\\mathbf{x}_1\\mathbf{x}_1^T + \\lambda\\mathbf{I}_2)\\mathbf{w}_n = \\mathbf{x}_1 \\tilde{y}_1 \\implies \\begin{bmatrix}2 & 0\\\\0 & 1\\end{bmatrix}\\mathbf{w}_n = \\begin{bmatrix}2\\\\0\\end{bmatrix}"}</Tex>.
            </>,
            <>
              Giải hệ thu được <Tex>{"\\mathbf{w}_n^* = [1,\\, 0]^T"}</Tex>.
            </>,
          ],
          result: (
            <>
              Nhờ Ridge <Tex>{"\\lambda = 1"}</Tex>, trọng số thể loại chưa từng gặp tự động giữ ở{" "}
              <Tex>{"w_2^* = 0"}</Tex> và phim hành động mới được dự đoán hợp lý <Tex>{"3 + 1 = 4"}</Tex> sao (không bị
              quá tự tin vọt ngay lên 5 sao).
            </>
          ),
        },
        {
          title: "Tính giá trị hàm mất mát Jₙ(wₙ, bₙ)",
          scenario: (
            <>
              Với nghiệm <Tex>{"\\mathbf{w}_n = [1, 0]^T,\\, b_n = 3,\\, \\lambda = 1"}</Tex> trên phim{" "}
              <Tex>{"\\mathbf{x}_1 = [1, 0]^T,\\, y_1 = 5"}</Tex>, tính từng thành phần của <Tex>{"J_n"}</Tex>.
            </>
          ),
          steps: [
            <>
              Dự đoán <Tex>{"\\hat{y}_1 = [1, 0][1, 0]^T + 3 = 4"}</Tex>; sai số huấn luyện:{" "}
              <Tex>{"\\frac{1}{2}(4 - 5)^2 = 0.5"}</Tex>.
            </>,
            <>
              Thành phần điều chuẩn: <Tex>{"\\frac{\\lambda}{2}\\|\\mathbf{w}_n\\|_2^2 = \\frac{1}{2}(1^2 + 0^2) = 0.5"}</Tex>.
            </>,
          ],
          result: (
            <>
              Tổng hàm mục tiêu tối ưu đạt <strong>Jₙ = 0.5 + 0.5 = 1.0</strong> (nhỏ hơn so với chọn w₁ = 2 cho Jₙ = 0 + 2.0 = 2.0!).
            </>
          ),
        },
      ],
    },
  ],
  lab: <ContentBasedLab />,
  experiments: [
    <>
      Giữ mặc định <strong>Gu Hành động / Sci-Fi</strong>: quan sát thanh <Tex>{"\\mathbf{w}_n"}</Tex> dương mạnh ở
      Action, Sci-Fi và âm mạnh ở Romance, giúp <em>Inception</em> nhận gợi ý #1 (~4.5★) còn <em>La La Land</em> bị dự
      đoán thấp (~1.8★).
    </>,
    <>
      Kéo thanh trượt <Tex>{"\\lambda"}</Tex> từ <Tex>{"0.01"}</Tex> lên <Tex>{"10.0"}</Tex>: các thanh trọng số{" "}
      <Tex>{"\\mathbf{w}_n"}</Tex> co ngắn dần về 0 và mọi điểm dự đoán <Tex>{"\\hat{y}_{mn}"}</Tex> hội tụ về thiên
      lệch trung bình <Tex>{"b_n"}</Tex>.
    </>,
    <>
      Bấm <strong>Đặt hết là ?</strong> rồi chỉ chấm đúng <strong>1 bộ phim</strong> 5 sao: kiểm chứng xem khi{" "}
      <Tex>{"\\lambda"}</Tex> nhỏ vs lớn, hệ thống phản ứng thận trọng thế nào trước dữ liệu ít ỏi.
    </>,
    <>
      Chuyển sang <strong>Gu Lãng mạn / Hài</strong> rồi tự tay sửa điểm <em>Guardians of the Galaxy</em> thành 5 sao để
      xem khẩu vị lai (Comedy + Sci-Fi) dịch chuyển bảng xếp hạng ra sao.
    </>,
  ],
  applications: [
    {
      field: "Báo điện tử & Học thuật",
      title: "Gợi ý bài báo mới xuất bản (Google Scholar / News)",
      formulaLink: "\\mathbf{x}_m = \\operatorname{TF\\text{-}IDF}(\\text{doc}_m)",
      description:
        "Mỗi bài báo mới đăng chưa có lượt đọc nào vẫn lập tức có vector từ khóa TF-IDF hoặc SciBERT embedding để so khớp với hồ sơ đọc giả wₙ.",
    },
    {
      field: "Nghe nhạc trực tuyến",
      title: "Pandora Music Genome Project",
      formulaLink: "\\hat{y}_{mn} = \\mathbf{x}_m^T\\mathbf{w}_n + b_n",
      description:
        "Các chuyên gia âm nhạc gán hơn 400 thuộc tính giai điệu, nhịp phách, nhạc cụ cho từng bài hát để gợi ý cả các nghệ sĩ indie chưa từng nổi tiếng.",
    },
    {
      field: "Quảng cáo số & Thương mại",
      title: "Xếp hạng nhanh vòng Cold-Start (Candidate Scoring)",
      formulaLink: "s(u, i) = \\langle f_{\\text{user}}(u),\\, f_{\\text{item}}(i)\\rangle",
      description:
        "Mô hình Two-Tower hiện đại chính là sự nâng cấp phi tuyến của Content-Based: mạng nơ-ron ánh xạ siêu dữ liệu sản phẩm mới thành xₘ để tính tích vô hướng tức thời.",
    },
  ],
  exercises: [
    {
      title: "Chứng minh tính tách rời (Decoupling) của bài toán N người dùng",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\nabla_{\\mathbf{w}_n} J(\\mathbf{W}, \\mathbf{b}) = \\nabla_{\\mathbf{w}_n} J_n(\\mathbf{w}_n, b_n)",
      sourceNote: "Sách MLCB Chương 23 — Content-Based Systems",
      problem: (
        <>
          Chứng minh rằng việc tối thiểu hóa hàm mục tiêu tổng <Tex>{"J(\\mathbf{W}, \\mathbf{b})"}</Tex> theo ma trận{" "}
          <Tex>{"\\mathbf{W} = [\\mathbf{w}_1, \\dots, \\mathbf{w}_N]"}</Tex> và{" "}
          <Tex>{"\\mathbf{b} = [b_1, \\dots, b_N]^T"}</Tex> tương đương hoàn toàn với việc giải <Tex>{"N"}</Tex> bài
          toán Ridge Regression độc lập.
        </>
      ),
      hint: (
        <>
          Viết chuẩn Frobenius dưới dạng tổng theo cột:{" "}
          <Tex>{"\\|\\mathbf{W}\\|_F^2 = \\sum_{n=1}^N \\|\\mathbf{w}_n\\|_2^2"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Khai triển chuẩn Frobenius:{" "}
          <Tex>{"\\frac{\\lambda}{2}\\|\\mathbf{W}\\|_F^2 = \\sum_{n=1}^N \\frac{\\lambda}{2}\\|\\mathbf{w}_n\\|_2^2"}</Tex>.
        </>,
        <>
          Nhóm các số hạng theo chỉ số người dùng <Tex>{"n"}</Tex>:{" "}
          <Tex>{"J(\\mathbf{W}, \\mathbf{b}) = \\sum_{n=1}^N \\underbrace{\\Big[\\frac{1}{2}\\sum_{m: r_{mn}=1}(\\mathbf{x}_m^T\\mathbf{w}_n + b_n - y_{mn})^2 + \\frac{\\lambda}{2}\\|\\mathbf{w}_n\\|_2^2\\Big]}_{J_n(\\mathbf{w}_n, b_n)}"}</Tex>.
        </>,
        <>
          Vì mỗi cặp biến <Tex>{"(\\mathbf{w}_n, b_n)"}</Tex> chỉ xuất hiện duy nhất trong số hạng{" "}
          <Tex>{"J_n(\\mathbf{w}_n, b_n) \\ge 0"}</Tex>, cực tiểu của tổng bằng tổng các cực tiểu thành phần.
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\min_{\\mathbf{W}, \\mathbf{b}} J(\\mathbf{W}, \\mathbf{b}) = \\sum_{n=1}^N \\min_{\\mathbf{w}_n, b_n} J_n(\\mathbf{w}_n, b_n)"}</Tex>{" "}
          — cập nhật dữ liệu của 1 user không hề bắt hệ thống phải huấn luyện lại cho N − 1 user còn lại!
        </>
      ),
    },
    {
      title: "Tính vector đặc trưng TF-IDF thu gọn cho sản phẩm",
      kind: "Tính toán",
      formulaTex: "\\operatorname{tfidf}(t, d) = \\operatorname{tf}(t, d) \\cdot \\log_{10}\\!\\big(\\tfrac{M}{\\operatorname{df}(t)}\\big)",
      sourceNote: "Theo phần Item Profile trên machinelearningcoban.com",
      problem: (
        <>
          Kho dữ liệu có <Tex>{"M = 100"}</Tex> bộ phim. Từ khóa <em>“du hành thời gian”</em> chỉ xuất hiện ở{" "}
          <Tex>{"\\operatorname{df}_1 = 10"}</Tex> phim, trong khi từ khóa <em>“tình bạn”</em> xuất hiện ở toàn bộ{" "}
          <Tex>{"\\operatorname{df}_2 = 100"}</Tex> phim. Một bộ phim A nhắc cả hai cụm từ với tần suất chuẩn hóa bằng
          nhau <Tex>{"\\operatorname{tf}_1 = \\operatorname{tf}_2 = 0.5"}</Tex>. Hãy tính trọng số TF-IDF của hai từ
          khóa đó cho phim A.
        </>
      ),
      hint: <>Lưu ý <Tex>{"\\log_{10}(100/10) = 1"}</Tex> và <Tex>{"\\log_{10}(100/100) = 0"}</Tex>.</>,
      solutionSteps: [
        <>
          Tính IDF của từ khóa 1: <Tex>{"\\operatorname{idf}_1 = \\log_{10}(100 / 10) = \\log_{10}(10) = 1"}</Tex>{" "}
          <Tex>{"\\implies \\operatorname{tfidf}_1 = 0.5 \\times 1 = 0.5"}</Tex>.
        </>,
        <>
          Tính IDF của từ khóa 2: <Tex>{"\\operatorname{idf}_2 = \\log_{10}(100 / 100) = \\log_{10}(1) = 0"}</Tex>{" "}
          <Tex>{"\\implies \\operatorname{tfidf}_2 = 0.5 \\times 0 = 0"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          Vector đặc trưng là <Tex>{"[0.5,\\, 0]^T"}</Tex>: TF-IDF tự động triệt tiêu các từ phổ biến đại trà và giữ lại
          đặc trưng phân biệt sắc nét!
        </>
      ),
    },
    {
      title: "Bẫy thực chiến: Cold-start Người dùng mới vs Bong bóng lọc (Filter Bubble)",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "|\\mathcal{I}_n| = 0 \\implies \\mathbf{w}_n^* = \\mathbf{0}",
      sourceNote: "Phân tích ưu nhược điểm Chương 23",
      problem: (
        <>
          (a) Chuyện gì xảy ra với mô hình Content-Based khi một người dùng vừa đăng ký tài khoản và chưa chấm bất kỳ bộ
          phim nào (<Tex>{"|\\mathcal{I}_n| = 0"}</Tex>)? (b) Tại sao một người dùng chỉ mới xem 3 video nấu ăn trên mạng
          xã hội lại có nguy cơ không bao giờ được Content-Based gợi ý các video du lịch xuất sắc?
        </>
      ),
      hint: <>Xét đạo hàm của <Tex>{"\\frac{\\lambda}{2}\\|\\mathbf{w}_n\\|_2^2"}</Tex> khi tổng sai số rỗng.</>,
      solutionSteps: [
        <>
          (a) Khi <Tex>{"|\\mathcal{I}_n| = 0"}</Tex>, hàm mất mát chỉ còn{" "}
          <Tex>{"\\frac{\\lambda}{2}\\|\\mathbf{w}_n\\|_2^2"}</Tex> nên <Tex>{"\\mathbf{w}_n^* = \\mathbf{0}"}</Tex> — mọi
          bộ phim đều nhận cùng một điểm hằng số! Hệ thống buộc phải dùng bảng khảo sát sở thích ban đầu hoặc top thịnh hành.
        </>,
        <>
          (b) Vì Content-Based không tận dụng hành vi cộng đồng, các đặc trưng <em>Du lịch</em> chưa từng xuất hiện
          trong tập đã xem của user có trọng số <Tex>{"w_{n,\\text{travel}} = 0"}</Tex>, tạo ra{" "}
          <strong>quá chuyên biệt hóa (over-specialization)</strong>. Khắc phục bằng{" "}
          <strong>Collaborative Filtering</strong> ở chương tiếp theo!
        </>,
      ],
      finalAnswer: (
        <>
          Content-Based giải quyết tốt <strong>Item Cold-Start</strong> nhưng thất bại trước{" "}
          <strong>User Cold-Start</strong> và dễ rơi vào <strong>Filter Bubble</strong> nếu không kết hợp Lọc cộng tác.
        </>
      ),
    },
  ],
  takeaways: [
    <>
      Hệ thống gợi ý dựa trên nội dung xây dựng vector đặc trưng <Tex>{"\\mathbf{x}_m"}</Tex> cho từng sản phẩm và học
      khẩu vị riêng <Tex>{"(\\mathbf{w}_n, b_n)"}</Tex> cho mỗi người dùng qua Hồi quy Ridge.
    </>,
    <>
      Nhờ các cột của <Tex>{"\\mathbf{W}"}</Tex> độc lập nhau trong hàm mục tiêu, việc huấn luyện cho hàng triệu người
      dùng tách rời hoàn toàn và cập nhật tức thời.
    </>,
    <>
      Điều chuẩn <Tex>{"\\frac{\\lambda}{2}\\|\\mathbf{w}_n\\|_2^2"}</Tex> (không phạt <Tex>{"b_n"}</Tex>) ngăn hiện
      tượng quá khớp khi số sản phẩm người dùng đã đánh giá ít hơn số chiều đặc trưng.
    </>,
    <>
      Để khám phá sở thích chéo mà chính mô tả sản phẩm không nắm bắt được, ta cần tiến sang{" "}
      <strong>Neighborhood Collaborative Filtering</strong> (Chương 24).
    </>,
  ],
};

export default function ContentBasedLesson() {
  return <CompleteLesson data={data} />;
}
