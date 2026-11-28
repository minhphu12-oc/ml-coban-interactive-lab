"use client";

import { useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Slider } from "@/components/lab/LabShell";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useLiveStore } from "@/components/math/LiveStore";
import { scoreMultinomialNB, type MultinomialNBModel } from "@/lib/ml/g2";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

/* ---------------- Built-in Vietnamese Mini Corpus ---------------- */

/**
 * Class 0 = Ham (Email công việc hợp lệ)
 * Class 1 = Spam (Email rác / lừa đảo)
 * Notice:
 * - "trúng_thưởng" has Ham=0, Spam=15 (zero in Ham!)
 * - "báo_cáo" has Ham=18, Spam=0 (zero in Spam!)
 * - "bitcoin" has Ham=0, Spam=0 (completely unseen in training corpus!)
 */
const CORPUS: MultinomialNBModel = {
  vocab: [
    "khuyến_mãi",
    "trúng_thưởng",
    "miễn_phí",
    "link_lạ",
    "gấp",
    "họp",
    "báo_cáo",
    "dự_án",
    "bitcoin",
  ],
  classWordCounts: [
    // Class 0: Ham (Total N_0 = 60 tokens)
    [2, 0, 1, 0, 6, 17, 18, 16, 0],
    // Class 1: Spam (Total N_1 = 60 tokens)
    [16, 15, 13, 9, 5, 1, 0, 1, 0],
  ],
};

function NaiveBayesLab() {
  const store = useLiveStore();

  // Active word counts in current email (default: a mixed email with promotion + urgent)
  const [counts, setCounts] = useState<number[]>([1, 0, 1, 0, 1, 1, 0, 0, 0]);
  const [alpha, setAlpha] = useState(1.0);
  const [priorSpam, setPriorSpam] = useState(0.4);

  const priors = useMemo(() => [1 - priorSpam, priorSpam], [priorSpam]);

  const res = useMemo(
    () => scoreMultinomialNB(counts, CORPUS, priors, alpha),
    [counts, priors, alpha],
  );

  const pHam = res.posteriors[0];
  const pSpam = res.posteriors[1];
  const bothCollapsed = Number.isNaN(pSpam);

  // Compute log-odds contribution per word: x_i * ln(P(w_i | Spam) / P(w_i | Ham))
  const wordImpacts = useMemo(() => {
    return CORPUS.vocab.map((word, idx) => {
      const xi = counts[idx] ?? 0;
      const p0 = res.wordProbs[0][idx] ?? 0;
      const p1 = res.wordProbs[1][idx] ?? 0;
      let logRatio = 0;
      if (xi > 0) {
        if (p1 === 0 && p0 === 0) logRatio = NaN;
        else if (p0 === 0) logRatio = 6;
        else if (p1 === 0) logRatio = -6;
        else logRatio = xi * Math.log(p1 / p0);
      }
      return {
        word,
        xi,
        hamCount: CORPUS.classWordCounts[0][idx],
        spamCount: CORPUS.classWordCounts[1][idx],
        p0,
        p1,
        logRatio,
      };
    });
  }, [counts, res.wordProbs]);

  const priorLogOdds = Math.log(priorSpam / (1 - priorSpam));

  useEffect(() => {
    store.setValues({
      alpha: fmt(alpha, 1),
      V: String(CORPUS.vocab.length),
      pSpamPrior: fmt(priorSpam, 2),
      pSpamPost: bothCollapsed ? "0/0 (NaN!)" : `${(pSpam * 100).toFixed(1)}%`,
      verdict: bothCollapsed ? "Sụp đổ 0/0!" : res.predictedClass === 1 ? "SPAM (Rác)" : "HAM (Hợp lệ)",
    });
  }, [store, alpha, priorSpam, pSpam, bothCollapsed, res.predictedClass]);

  const cycleWord = (idx: number) => {
    setCounts((prev) => {
      const next = [...prev];
      next[idx] = (next[idx] + 1) % 3; // cycles 0 -> 1 -> 2 -> 0
      return next;
    });
  };

  return (
    <LabShell
      title="Bộ lọc Email Tiếng Việt (Multinomial Naive Bayes & Làm trơn Laplace)"
      hint="Click các thẻ từ vựng (0 → 1 → 2 lần) để soạn email · Kéo α về 0 rồi bật từ 'bitcoin' để thấy thảm họa xác suất 0!"
      toolbar={
        <>
          <LabButton onClick={() => setCounts([1, 1, 1, 1, 0, 0, 0, 0, 0])}>
            📩 Mẫu Quảng cáo
          </LabButton>
          <LabButton onClick={() => setCounts([0, 0, 0, 0, 1, 1, 1, 1, 0])}>
            💼 Mẫu Họp dự án
          </LabButton>
          <LabButton
            variant="primary"
            onClick={() => {
              setCounts([0, 0, 0, 0, 0, 1, 1, 0, 1]);
              setAlpha(0);
            }}
          >
            💥 Thử bẫy α=0 + &quot;bitcoin&quot;
          </LabButton>
          <LabButton onClick={() => setCounts(CORPUS.vocab.map(() => 0))}>Xóa từ</LabButton>
        </>
      }
      controls={
        <>
          <Slider
            label="Hệ số làm trơn Laplace"
            tex="\alpha"
            tok="alpha"
            value={alpha}
            min={0}
            max={3}
            step={0.1}
            format={(v) => v.toFixed(1)}
            onChange={setAlpha}
          />
          <Slider
            label="Tiên nghiệm P(Spam)"
            tex="P(\text{Spam})"
            tok="priorC"
            value={priorSpam}
            min={0.05}
            max={0.95}
            step={0.05}
            format={(v) => `${Math.round(v * 100)}%`}
            onChange={setPriorSpam}
          />

          {/* Posterior Probability Meter */}
          <div className="rounded-xl border border-line bg-paper/70 p-3">
            <div className="mb-1.5 flex items-center justify-between text-[12px]">
              <span className="font-medium text-green">
                Ham: {bothCollapsed ? "NaN" : `${(pHam * 100).toFixed(1)}%`}
              </span>
              <span className="font-medium text-coral">
                Spam: {bothCollapsed ? "NaN" : `${(pSpam * 100).toFixed(1)}%`}
              </span>
            </div>
            <div className="relative h-3 overflow-hidden rounded-full bg-line">
              {!bothCollapsed && (
                <>
                  <div
                    className="absolute inset-y-0 left-0 transition-all duration-300"
                    style={{ width: `${pHam * 100}%`, background: GREEN }}
                  />
                  <div
                    className="absolute inset-y-0 right-0 transition-all duration-300"
                    style={{ width: `${pSpam * 100}%`, background: CORAL }}
                  />
                </>
              )}
            </div>
            <div className="mt-2 text-center text-[12px]">
              {bothCollapsed ? (
                <span className="font-semibold text-amber">
                  ⚠ Sụp đổ 0/0! Hãy kéo α &gt; 0 để giải cứu!
                </span>
              ) : res.zeroCollapsed ? (
                <span className="font-semibold text-amber">
                  ⚠ α = 0: Một từ có N_ci = 0 đã xóa sạch 100% cơ hội của lớp kia!
                </span>
              ) : (
                <span className="text-ink-2">
                  Kết luận MAP:{" "}
                  <strong style={{ color: res.predictedClass === 1 ? CORAL : GREEN }}>
                    {res.predictedClass === 1 ? "EMAIL RÁC (SPAM)" : "EMAIL HỢP LỆ (HAM)"}
                  </strong>
                </span>
              )}
            </div>
          </div>
        </>
      }
      stats={[
        { label: "Kích thước từ điển V", value: String(CORPUS.vocab.length), tok: "V" },
        { label: "Làm trơn Laplace α", value: fmt(alpha, 1), tok: "alpha", color: PURPLE },
        {
          label: "Log-score ln P(Ham, x)",
          value: fmt(res.logScores[0], 2),
          color: GREEN,
        },
        {
          label: "Log-score ln P(Spam, x)",
          value: fmt(res.logScores[1], 2),
          color: CORAL,
        },
        {
          label: "Hậu nghiệm P(Spam | x)",
          value: bothCollapsed ? "0 / 0 (NaN)" : `${(pSpam * 100).toFixed(1)}%`,
          tok: "cStar",
          color: bothCollapsed ? AMBER : res.predictedClass === 1 ? CORAL : GREEN,
        },
      ]}
    >
      <div className="flex flex-col gap-4 p-4 sm:p-5">
        {/* Interactive Word Chips */}
        <div>
          <div className="mb-2 flex items-center justify-between text-xs text-muted">
            <span>1. Chọn từ xuất hiện trong bức thư cần phân loại (bấm để tăng số lần 0 → 1 → 2):</span>
            <span className="font-mono">Tổng {counts.reduce((a, b) => a + b, 0)} từ</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {wordImpacts.map((item, idx) => {
              const activeChip = item.xi > 0;
              const isUnseen = item.hamCount === 0 && item.spamCount === 0;
              return (
                <button
                  key={item.word}
                  type="button"
                  onClick={() => cycleWord(idx)}
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 font-mono text-xs transition-all duration-200 active:scale-95 ${
                    activeChip
                      ? "border-accent bg-accent-soft text-ink shadow-2xs"
                      : "border-line bg-surface text-ink-2 hover:border-ink/30"
                  }`}
                >
                  <span>{item.word}</span>
                  {isUnseen && (
                    <span className="rounded bg-amber/20 px-1 py-0.2 text-[9.5px] text-amber">
                      mới
                    </span>
                  )}
                  <span
                    className={`grid h-4 w-4 place-items-center rounded-full text-[10px] font-semibold ${
                      activeChip ? "bg-accent text-surface" : "bg-paper-2 text-muted"
                    }`}
                  >
                    {item.xi}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        {/* SVG Log-Likelihood Contribution Diverging Bar Chart + Mini Corpus Counts */}
        <div className="rounded-2xl border border-line bg-surface p-3.5">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-medium text-ink">
              2. Đóng góp bằng chứng Log-Odds của từng từ: <Tex>{"x_i \\ln\\frac{P(w_i\\mid\\text{Spam})}{P(w_i\\mid\\text{Ham})}"}</Tex>
            </span>
            <span className="font-mono text-[11px] text-muted">
              ← Nghiêng về Ham (Lục) | Nghiêng về Spam (Cam) →
            </span>
          </div>

          <svg viewBox="0 0 540 250" className="block w-full select-none">
            {/* Center zero axis at x = 310 */}
            <line x1={310} y1={14} x2={310} y2={238} stroke="var(--line)" strokeWidth={1.4} />

            {/* Prior row */}
            <g transform="translate(0, 18)">
              <text x={10} y={12} className="fill-ink font-mono text-[10.5px] font-semibold">
                Tiên nghiệm Prior
              </text>
              <text x={142} y={12} className="fill-muted font-mono text-[9.5px]">
                P(S)={Math.round(priorSpam * 100)}%
              </text>
              {(() => {
                const barW = clamp(Math.abs(priorLogOdds) * 28, 0, 180);
                const toRight = priorLogOdds >= 0;
                return (
                  <rect
                    x={toRight ? 310 : 310 - barW}
                    y={2}
                    width={barW}
                    height={13}
                    rx={3}
                    fill={toRight ? CORAL : GREEN}
                    fillOpacity={0.75}
                  />
                );
              })()}
            </g>

            {/* 9 Vocabulary rows */}
            {wordImpacts.map((item, idx) => {
              const yTop = 42 + idx * 21.5;
              const isNaNBar = Number.isNaN(item.logRatio);
              const barW = isNaNBar ? 0 : clamp(Math.abs(item.logRatio) * 28, 0, 195);
              const toSpam = item.logRatio >= 0;

              return (
                <g key={item.word} transform={`translate(0, ${yTop})`}>
                  <text
                    x={10}
                    y={12}
                    className={`font-mono text-[10.5px] ${
                      item.xi > 0 ? "fill-ink font-semibold" : "fill-muted"
                    }`}
                  >
                    {item.word} {item.xi > 0 ? `(×${item.xi})` : ""}
                  </text>
                  <text x={142} y={12} className="fill-muted font-mono text-[9.5px]">
                    H:{item.hamCount} | S:{item.spamCount}
                  </text>

                  {isNaNBar ? (
                    <text x={316} y={12} className="fill-amber font-mono text-[10px] font-semibold">
                      ln(0 / 0) → Sụp đổ vì từ mới gặp α = 0!
                    </text>
                  ) : item.xi > 0 ? (
                    <>
                      <rect
                        x={toSpam ? 310 : 310 - barW}
                        y={2}
                        width={Math.max(2, barW)}
                        height={13}
                        rx={3}
                        fill={toSpam ? CORAL : GREEN}
                      />
                      <text
                        x={toSpam ? 315 + barW : 305 - barW}
                        y={12}
                        textAnchor={toSpam ? "start" : "end"}
                        className="fill-ink-2 font-mono text-[9.5px]"
                      >
                        {Math.abs(item.logRatio) >= 5.9
                          ? toSpam
                            ? "+∞"
                            : "−∞"
                          : (item.logRatio >= 0 ? "+" : "") + fmt(item.logRatio, 2)}
                      </text>
                    </>
                  ) : (
                    <circle cx={310} cy={8.5} r={2} fill="var(--line)" />
                  )}
                </g>
              );
            })}
          </svg>
        </div>
      </div>
    </LabShell>
  );
}

/* ---------------- Tokens & Complete Lesson Data ---------------- */

const tokens: Record<string, TokenInfo> = {
  cStar: {
    label: "Lớp dự đoán tối ưu c* (MAP)",
    desc: "Nhãn lớp có xác suất hậu nghiệm P(c | x) lớn nhất sau khi tổng hợp mọi bằng chứng từ vựng.",
    live: "verdict",
    color: CORAL,
  },
  priorC: {
    label: "Xác suất tiên nghiệm P(c)",
    desc: "Tỷ lệ xuất hiện nền của lớp c trong thực tế trước khi đọc nội dung bức thư.",
    live: "pSpamPrior",
    color: ACCENT,
  },
  logLik: {
    label: "Tổng Log-Likelihood ∑ ln P(x_i | c)",
    desc: "Biến phép nhân hàng trăm xác suất siêu nhỏ thành phép cộng an toàn không bao giờ bị tràn số 0 (underflow)!",
    color: GREEN,
  },
  lamCI: {
    label: "Tham số từ vựng ước lượng λ̂_ci",
    desc: "Xác suất bắt gặp từ thứ i khi biết văn bản thuộc lớp c.",
    color: ACCENT,
  },
  Nci: {
    label: "Số lần từ i xuất hiện trong lớp c (N_ci)",
    desc: "Tổng tần suất đếm được của từ thứ i trên toàn bộ các văn bản thuộc lớp c trong tập Train.",
    color: INK,
  },
  Nc: {
    label: "Tổng số từ của cả lớp c (N_c)",
    desc: "Tổng độ dài (số lượt từ) của tất cả văn bản huấn luyện thuộc lớp c: N_c = ∑_i N_ci.",
    color: INK,
  },
  alpha: {
    label: "Hệ số làm trơn Laplace α",
    desc: "Cộng giả định α lượt xuất hiện cho mọi từ (thường chọn α = 1) để không từ mới nào có xác suất bằng 0.",
    live: "alpha",
    color: PURPLE,
  },
  V: {
    label: "Kích thước từ điển V",
    desc: "Tổng số từ vựng phân biệt; mẫu số cộng V·α để đảm bảo tổng xác suất mọi từ trong lớp vẫn đúng bằng 1.",
    live: "V",
    color: AMBER,
  },
  muCI: {
    label: "Kỳ vọng đặc trưng μ_ci",
    desc: "Trung bình mẫu của đặc trưng liên tục thứ i tính riêng trên các mẫu thuộc lớp c.",
    color: ACCENT,
  },
  varCI: {
    label: "Phương sai đặc trưng σ²_ci",
    desc: "Độ phân tán của đặc trưng liên tục thứ i bên trong lớp c.",
    color: PURPLE,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Làm thế nào dịch vụ Gmail có thể quét hàng tỷ email mỗi phút và chặn đứng thư rác ngay trong chưa đầy một phần
        nghìn giây? Trong Chương 32 của <em>Machine Learning cơ bản</em>, câu trả lời kinh điển mang tên{" "}
        <strong>Naive Bayes Classifier</strong> — bộ phân loại kết hợp Định lý Bayes đảo ngược xác suất với một giả định
        đơn giản đến mức “ngây thơ”: <em>khi đã biết nhãn lớp (Spam hay Ham), sự xuất hiện của các từ trong câu được coi
        là độc lập với nhau!</em>
      </P>
      <P>
        Tại sao giả định ngây thơ ấy lại là một bước ngoặt kỹ thuật? Nếu một từ điển có <Tex>{"V = 10{,}000"}</Tex> từ,
        việc mô hình hóa đầy đủ mối tương quan đồng xuất hiện giữa mọi tổ hợp từ đòi hỏi{" "}
        <Tex>{"2^{10{,}000} - 1"}</Tex> tham số (nhiều hơn số nguyên tử trong vũ trụ!). Giả định độc lập có điều kiện cắt
        phăng con số không tưởng đó xuống chỉ còn đúng <strong>10,000 phép đếm đơn giản cho mỗi lớp</strong>, huấn luyện
        xong chỉ bằng một lượt duyệt dữ liệu duy nhất!
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Tại sao giả định “Ngây thơ” sai nhưng phân loại vẫn cực chuẩn?",
      tex: "\\arg\\max_c \\hat{P}(c\\mid\\mathbf{x}) = c^* \\quad \\text{dù } \\hat{P}(c\\mid\\mathbf{x}) \\text{ bị đẩy sát } 0 \\text{ hoặc } 1",
      body: "Trong thực tế từ 'trúng' và 'thưởng' đi liền nhau nên giả định độc lập đếm trùng bằng chứng, đẩy xác suất dự đoán từ 0.85 vọt lên 0.999. Tuy xác suất bị tự tin thái quá (uncalibrated), thứ tự lớp nào lớn hơn lớp nào (argmax) ở biên quyết định vẫn cực kỳ chính xác!",
    },
    {
      title: "Ba biến thể chính: Multinomial, Bernoulli & Gaussian NB",
      tex: "\\text{Multinomial } (x_i \\in \\mathbb{N}) \\;\\mid\\; \\text{Bernoulli } (x_i \\in \\{0,1\\}) \\;\\mid\\; \\text{Gaussian } (x_i \\in \\mathbb{R})",
      body: "Multinomial NB đếm số lần lặp của từ (chuẩn mực cho văn bản dài); Bernoulli NB chỉ xét từ có/không xuất hiện và tính cả xác suất vắng mặt (1 − λ_ci) cho tin nhắn ngắn; Gaussian NB mô hình hóa các chỉ số đo lường thực liên tục.",
    },
    {
      title: "Chống tràn số dưới (Underflow) nhờ Log-Likelihood",
      tex: "\\prod_{i=1}^{500} 10^{-3} = 10^{-1500} \\xrightarrow{\\text{IEEE 754 float64}} 0.0 \\quad\\text{vs}\\quad \\sum_{i=1}^{500} (-3\\ln 10) = -3453.9",
      body: "Số thực 64-bit trong máy tính sập về 0.0 ngay khi nhỏ hơn ~10⁻³⁰⁸! Nhân trực tiếp xác suất của bức thư 500 từ chắc chắn cho 0 = 0. Chuyển sang tổng logarit biến phép nhân thành phép cộng an toàn tuyệt đối.",
    },
    {
      title: "So sánh với Logistic Regression: Generative vs Discriminative",
      tex: "\\ln\\frac{P(y=1\\mid\\mathbf{x})}{P(y=0\\mid\\mathbf{x})} = \\underbrace{\\ln\\frac{P(1)}{P(0)}}_{w_0} + \\sum_{i=1}^V x_i \\underbrace{\\ln\\frac{\\lambda_{1i}}{\\lambda_{0i}}}_{w_i}",
      body: "Bất ngờ thú vị: Log-odds của Multinomial NB chính là một hàm tuyến tính wᵀx + w₀ giống hệt Logistic Regression! Khi dữ liệu rất ít (N nhỏ), mô hình sinh Naive Bayes hội tụ nhanh hơn O(log d); khi N rất lớn, Logistic Regression thắng nhờ không bị bó buộc bởi giả định độc lập.",
    },
  ],
  formulas: [
    {
      title: "Quy tắc Phân loại Hậu nghiệm Cực đại (MAP) trên miền Log",
      caption: "Trái tim suy luận của mọi biến thể Naive Bayes — nhanh O(d) và miễn nhiễm tràn số dưới",
      tex: "\\tok{cStar}{c^*} = \\arg\\max_{c \\in \\{1,\\dots,C\\}} P(c\\mid\\mathbf{x}) = \\arg\\max_{c} \\left(\\ln \\tok{priorC}{P(c)} + \\tok{logLik}{\\sum_{i=1}^d \\ln P(x_i \\mid c)}\\right)",
      tokens,
      why: [
        {
          question: (
            <>
              Trong Định lý Bayes <Tex>{"P(c\\mid\\mathbf{x}) = \\frac{P(c)P(\\mathbf{x}\\mid c)}{P(\\mathbf{x})} "}</Tex>,
              tại sao mẫu số <Tex>{"P(\\mathbf{x})"}</Tex> lại biến mất hoàn toàn trong công thức tìm <Tex>{"c^*"}</Tex>?
            </>
          ),
          answer: (
            <>
              Vì đối với một bức thư đầu vào <Tex>{"\\mathbf{x}"}</Tex> đang cần phân loại, xác suất biên{" "}
              <Tex>{"P(\\mathbf{x}) = \\sum_{c'=1}^C P(c')P(\\mathbf{x}\\mid c')"}</Tex> là <strong>cùng một hằng số
              dương</strong> cho mọi lớp <Tex>{"c"}</Tex>! Khi chỉ cần biết lớp nào thắng cuộc (<Tex>{"\\arg\\max_c"}</Tex>),
              bỏ qua mẫu số giúp tiết kiệm tính toán; còn khi cần con số phần trăm <Tex>{"P(c\\mid\\mathbf{x})"}</Tex> hiển
              thị trên giao diện, ta dùng thủ thuật chuẩn hóa <em>Log-Sum-Exp</em> ở bước cuối.
            </>
          ),
        },
        {
          question: <>Khi nào xác suất tiên nghiệm <Tex>{"P(c)"}</Tex> đóng vai trò quyết định lật ngược kết quả?</>,
          answer: (
            <>
              Khi nội dung bức thư rất ngắn hoặc mơ hồ (ví dụ chỉ vỏn vẹn chữ <code>&quot;Gấp!&quot;</code> xuất hiện với tần
              suất gần ngang nhau ở cả thư công việc lẫn thư rác), tổng log-likelihood của hai lớp xấp xỉ nhau. Lúc đó{" "}
              <Tex>{"\\ln P(c)"}</Tex> đóng vai trò “mỏ neo thực tế”: nếu hộp thư công ty bạn hiếm khi có rác (
              <Tex>{"P(\\text{Spam}) = 5\\%"}</Tex>), mô hình khôn ngoan nghiêng về thư hợp lệ!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Phân loại nhanh một tin nhắn 2 từ bằng cộng Logarit",
          scenario: (
            <>
              Cho <Tex>{"P(\\text{Spam}) = 0.4,\\; P(\\text{Ham}) = 0.6"}</Tex>. Từ <code>&quot;miễn_phí&quot;</code> có{" "}
              <Tex>{"P(w_1\\mid\\text{S}) = 0.20,\\; P(w_1\\mid\\text{H}) = 0.02"}</Tex>; từ <code>&quot;gấp&quot;</code> có{" "}
              <Tex>{"P(w_2\\mid\\text{S}) = 0.10,\\; P(w_2\\mid\\text{H}) = 0.10"}</Tex>. Phân loại tin nhắn{" "}
              <code>&quot;miễn_phí gấp&quot;</code>!
            </>
          ),
          steps: [
            <>Điểm Log lớp Spam: <Tex>{"s_{\\text{S}} = \\ln(0.4) + \\ln(0.20) + \\ln(0.10) \\approx -0.916 - 1.609 - 2.303 = -4.828"}</Tex>.</>,
            <>Điểm Log lớp Ham: <Tex>{"s_{\\text{H}} = \\ln(0.6) + \\ln(0.02) + \\ln(0.10) \\approx -0.511 - 3.912 - 2.303 = -6.726"}</Tex>.</>,
            <>Chuẩn hóa ra xác suất hậu nghiệm: <Tex>{"P(\\text{Spam}\\mid\\mathbf{x}) = \\frac{1}{1 + e^{-6.726 - (-4.828)}} = \\frac{1}{1 + e^{-1.898}} \\approx 87.0\\%"}</Tex>.</>,
          ],
          result: (
            <>
              Vì <Tex>{"-4.828 > -6.726"}</Tex>, tin nhắn được phân loại là <strong>Spam với độ tin cậy 87.0%</strong>.
            </>
          ),
        },
        {
          title: "Xử lý đặc trưng bị khuyết (Missing Features) không cần điền giá trị!",
          scenario: (
            <>
              Một hệ thống chẩn đoán dùng Naive Bayes trên 5 xét nghiệm <Tex>{"(x_1, \\dots, x_5)"}</Tex>, nhưng bệnh nhân
              chưa kịp làm xét nghiệm <Tex>{"x_4"}</Tex> và <Tex>{"x_5"}</Tex>. Naive Bayes xử lý ra sao?
            </>
          ),
          steps: [
            <>Lấy biên hóa (marginalize) trên biến chưa biết: <Tex>{"P(x_1, x_2, x_3 \\mid c) = \\sum_{x_4, x_5} P(x_1,\\dots,x_5\\mid c) = P(x_1\\mid c)P(x_2\\mid c)P(x_3\\mid c) \\underbrace{\\sum_{x_4}P(x_4\\mid c)}_{=1} \\underbrace{\\sum_{x_5}P(x_5\\mid c)}_{=1}"}</Tex>.</>,
            <>Các biến khuyết tự động tích phân bằng 1 — chỉ cần cộng log-likelihood của đúng 3 biến đang có!</>,
          ],
          result: (
            <>
              Naive Bayes <strong>bỏ qua trực tiếp các chiều bị khuyết một cách chính xác toán học</strong> mà không cần
              Imputer!
            </>
          ),
        },
      ],
    },
    {
      title: "Multinomial Naive Bayes & Làm trơn Laplace (Additive Smoothing)",
      caption: "Bấm nút '💥 Thử bẫy α=0 + bitcoin' trong Lab để chứng kiến vì sao mẫu số phải cộng Vα và α > 0 là bắt buộc",
      tex: "\\tok{lamCI}{\\hat{\\lambda}_{ci}} = P(w_i \\mid c) = \\frac{\\tok{Nci}{N_{ci}} + \\tok{alpha}{\\alpha}}{\\tok{Nc}{N_c} + \\tok{V}{V}\\tok{alpha}{\\alpha}}, \\qquad \\ln P(\\mathbf{x}\\mid c) = \\sum_{i=1}^{\\tok{V}{V}} x_i \\ln \\tok{lamCI}{\\hat{\\lambda}_{ci}} + \\text{const}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao chỉ cần một từ mới chưa gặp lúc huấn luyện (<Tex>{"N_{ci} = 0"}</Tex>) khi để{" "}
              <Tex>{"\\alpha = 0"}</Tex> lại phá hỏng hoàn toàn bộ phân loại?
            </>
          ),
          answer: (
            <>
              Khi <Tex>{"\\alpha = 0"}</Tex> và <Tex>{"N_{ci} = 0"}</Tex>, ước lượng tần suất cho{" "}
              <Tex>{"\\hat{\\lambda}_{ci} = 0"}</Tex>. Trong tích xác suất{" "}
              <Tex>{"P(c)\\prod_i \\hat{\\lambda}_{ci}^{x_i}"}</Tex>, <strong>chỉ một thừa số bằng 0 sẽ nhân toàn bộ tích
              về 0</strong> (tương đương <Tex>{"\\ln 0 = -\\infty"}</Tex>) — phủ nhận sạch trơn 50 từ khóa rõ mười mươi khác
              trong bức thư! Tệ hơn, nếu từ mới chưa xuất hiện ở <em>cả hai lớp</em> (như từ <code>&quot;bitcoin&quot;</code>{" "}
              trong Lab), cả tử lẫn mẫu của công thức Bayes đều thành <Tex>{"0/0 = \\text{NaN}"}</Tex>!
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao trên tử số cộng <Tex>{"+\\alpha"}</Tex>, nhưng dưới mẫu số lại phải cộng <Tex>{"+V\\alpha"}</Tex> (nhân
              với kích thước từ điển <Tex>{"V"}</Tex>)?
            </>
          ),
          answer: (
            <>
              Vì <Tex>{"\\hat{\\lambda}_{c1}, \\dots, \\hat{\\lambda}_{cV}"}</Tex> là phân phối xác suất trên <Tex>{"V"}</Tex>{" "}
              từ của từ điển nên bắt buộc tổng của chúng phải bằng <strong>1</strong>! Kiểm tra:{" "}
              <Tex>{"\\sum_{i=1}^V \\frac{N_{ci} + \\alpha}{N_c + V\\alpha} = \\frac{\\sum_{i=1}^V N_{ci} + \\sum_{i=1}^V \\alpha}{N_c + V\\alpha} = \\frac{N_c + V\\alpha}{N_c + V\\alpha} = 1"}</Tex>.
              Về mặt trực giác, ta khởi tạo “công bằng” bằng cách tặng trước cho mỗi từ trong <Tex>{"V"}</Tex> từ đúng{" "}
              <Tex>{"\\alpha"}</Tex> lượt xuất hiện ảo!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Bài tập chuẩn phong cách Chương 32 machinelearningcoban.com (4 câu huấn luyện)",
          scenario: (
            <>
              Cho từ điển <Tex>{"V = 4"}</Tex> từ <code>[hà_nội, phở, chả, bún]</code>. Tập Train Lớp Bắc (<Tex>{"c=1"}</Tex>
              ) có tổng <Tex>{"N_1 = 9"}</Tex> từ với số đếm <Tex>{"[4, 3, 2, 0]"}</Tex>. Với Laplace{" "}
              <Tex>{"\\alpha = 1"}</Tex>, hãy tính vector xác suất <Tex>{"\\hat{\\boldsymbol{\\lambda}}_1"}</Tex>!
            </>
          ),
          steps: [
            <>Mẫu số chung sau làm trơn: <Tex>{"N_1 + V\\alpha = 9 + 4(1) = 13"}</Tex>.</>,
            <>Tính từng phần tử: <Tex>{"\\hat{\\lambda}_{1,1} = \\frac{4+1}{13} = \\frac{5}{13}"}</Tex>, <Tex>{"\\hat{\\lambda}_{1,2} = \\frac{3+1}{13} = \\frac{4}{13}"}</Tex>, <Tex>{"\\hat{\\lambda}_{1,3} = \\frac{2+1}{13} = \\frac{3}{13}"}</Tex>, và từ chưa gặp <code>bún</code> được cứu thành <Tex>{"\\hat{\\lambda}_{1,4} = \\frac{0+1}{13} = \\frac{1}{13}"}</Tex>.</>,
            <>Kiểm tra tổng xác suất: <Tex>{"\\frac{5 + 4 + 3 + 1}{13} = \\frac{13}{13} = 1"}</Tex> (chính xác tuyệt đối!).</>,
          ],
          result: (
            <>
              Vector tham số ước lượng là <Tex>{"\\hat{\\boldsymbol{\\lambda}}_1 = [5/13,\\; 4/13,\\; 3/13,\\; 1/13]^T"}</Tex>.
            </>
          ),
        },
        {
          title: "Khi α → ∞ (Làm trơn quá mức — Underfitting)",
          scenario: (
            <>
              Trên cùng ví dụ trên (<Tex>{"N_1 = 9,\\; V = 4"}</Tex>), nếu chọn <Tex>{"\\alpha = 10{,}000"}</Tex> cực lớn
              thì <Tex>{"\\hat{\\lambda}_{ci}"}</Tex> hội tụ về đâu và bộ phân loại dự đoán thế nào?
            </>
          ),
          steps: [
            <>Khi <Tex>{"\\alpha \\gg N_c"}</Tex>: <Tex>{"\\hat{\\lambda}_{ci} = \\frac{N_{ci} + \\alpha}{N_c + V\\alpha} \\approx \\frac{\\alpha}{V\\alpha} = \\frac{1}{V} = 0.25"}</Tex> giống hệt nhau ở mọi lớp!</>,
            <>Do <Tex>{"\\ln P(\\mathbf{x}\\mid c)"}</Tex> bằng nhau cho mọi lớp, mô hình bỏ ngoài tai nội dung bức thư và luôn đoán lớp có tiên nghiệm <Tex>{"P(c)"}</Tex> lớn nhất!</>,
          ],
          result: (
            <>
              <Tex>{"\\alpha"}</Tex> đóng đúng vai trò <strong>siêu tham số điều chuẩn (Regularization)</strong>:{" "}
              <Tex>{"\\alpha = 0"}</Tex> quá khớp cực đoan, <Tex>{"\\alpha \\to \\infty"}</Tex> dưới khớp về phân phối đều{" "}
              <Tex>{"1/V"}</Tex>.
            </>
          ),
        },
      ],
    },
    {
      title: "Gaussian Naive Bayes cho Dữ liệu Số Thực Liên tục",
      caption: "Ước lượng mật độ xác suất từng đặc trưng liên tục bằng hình chuông Gauss riêng cho mỗi lớp",
      tex: "p(x_i \\mid c) = \\frac{1}{\\sqrt{2\\pi\\,\\tok{varCI}{\\sigma_{ci}^2}}}\\exp\\!\\left(-\\frac{(x_i - \\tok{muCI}{\\mu_{ci}})^2}{2\\,\\tok{varCI}{\\sigma_{ci}^2}}\\right)",
      tokens,
      why: [
        {
          question: (
            <>
              Đường biên quyết định của Gaussian Naive Bayes trên mặt phẳng 2D là đường thẳng hay đường cong bậc hai?
            </>
          ),
          answer: (
            <>
              Lấy <Tex>{"\\ln p(x_i\\mid c) = -\\frac{1}{2}\\ln(2\\pi\\sigma_{ci}^2) - \\frac{(x_i - \\mu_{ci})^2}{2\\sigma_{ci}^2}"}</Tex>.
              Trong trường hợp tổng quát khi mỗi lớp có phương sai khác nhau (<Tex>{"\\sigma_{1i}^2 \\neq \\sigma_{0i}^2"}</Tex>),
              hiệu hai hàm log chứa <Tex>{"x_i^2"}</Tex> nên biên quyết định là <strong>đường bậc hai (parabol, elip hoặc
              hyperbol — trường hợp riêng của QDA)</strong>! Riêng khi hai lớp có cùng phương sai (
              <Tex>{"\\sigma_{1i}^2 = \\sigma_{0i}^2"}</Tex>), số hạng <Tex>{"x_i^2"}</Tex> triệt tiêu và biên trở thành{" "}
              <strong>siêu phẳng tuyến tính</strong>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Phân loại chiều cao bằng Gaussian Naive Bayes",
          scenario: (
            <>
              Giả sử chiều cao (cm) của Nữ (<Tex>{"c=0"}</Tex>) tuân theo <Tex>{"\\mathcal{N}(158,\\, 5^2)"}</Tex> và Nam (
              <Tex>{"c=1"}</Tex>) tuân theo <Tex>{"\\mathcal{N}(170,\\, 5^2)"}</Tex>, với <Tex>{"P(0)=P(1)=0.5"}</Tex>. Phân
              loại người cao <Tex>{"x = 166"}</Tex> cm!
            </>
          ),
          steps: [
            <>Vì <Tex>{"P(0)=P(1)"}</Tex> và cùng <Tex>{"\\sigma = 5"}</Tex>, chỉ cần so sánh bình phương độ lệch chuẩn hóa <Tex>{"\\frac{(x - \\mu_c)^2}{2\\sigma^2}"}</Tex>.</>,
            <>Với Nữ (<Tex>{"c=0"}</Tex>): <Tex>{"-\\frac{(166 - 158)^2}{50} = -\\frac{64}{50} = -1.28"}</Tex>.</>,
            <>Với Nam (<Tex>{"c=1"}</Tex>): <Tex>{"-\\frac{(166 - 170)^2}{50} = -\\frac{16}{50} = -0.32"}</Tex>. Hiệu log-odds là <Tex>{"0.96 \\implies P(\\text{Nam}\\mid 166) = \\frac{1}{1 + e^{-0.96}} \\approx 72.3\\%"}</Tex>.</>,
          ],
          result: (
            <>
              Dự đoán lớp <strong>Nam với xác suất hậu nghiệm 72.3%</strong>.
            </>
          ),
        },
        {
          title: "Cộng hằng số phương sai sàn (var_smoothing) trong GaussianNB",
          scenario: (
            <>
              Trên ảnh chữ số viết tay MNIST, pixel góc trái trên cùng luôn luôn là màu đen (<Tex>{"x_1 = 0"}</Tex>) cho mọi
              ảnh huấn luyện nên phương sai mẫu <Tex>{"\\sigma_{c,1}^2 = 0"}</Tex>. Chuyện gì xảy ra khi gặp 1 ảnh Test bị
              nhiễu hạt bụi <Tex>{"x_1 = 1"}</Tex>?
            </>
          ),
          steps: [
            <>Nếu để nguyên <Tex>{"\\sigma_{c,1}^2 = 0"}</Tex>, phép chia <Tex>{"\\frac{(1 - 0)^2}{2 \\cdot 0}"}</Tex> gây lỗi chia cho 0 (<code>ZeroDivisionError / -Infinity</code>) y hệt thảm họa xác suất 0 của văn bản!</>,
            <>Thư viện <code>GaussianNB</code> tự động cộng một lượng nhỏ <Tex>{"\\tilde{\\sigma}_{ci}^2 = \\sigma_{ci}^2 + \\varepsilon \\max_{j} \\sigma_j^2"}</Tex> (mặc định <Tex>{"\\varepsilon = 10^{-9}"}</Tex>) — đóng vai trò tương tự làm trơn Laplace cho biến liên tục!</>,
          ],
          result: (
            <>
              Cả biến rời rạc (Laplace <Tex>{"+\\alpha"}</Tex>) lẫn biến liên tục (<code>var_smoothing</code>{" "}
              <Tex>{"+\\varepsilon"}</Tex>) đều cần cơ chế làm trơn để bảo vệ mẫu số và hàm logarit!
            </>
          ),
        },
      ],
    },
  ],
  lab: <NaiveBayesLab />,
  experiments: [
    <>Bấm nút <strong>💥 Thử bẫy α=0 + &quot;bitcoin&quot;</strong> trên thanh công cụ: dù email có đầy đủ hai từ công việc <code>họp</code> và <code>báo_cáo</code>, chỉ vì từ mới <code>bitcoin</code> chưa từng xuất hiện lúc học kết hợp với <Tex>{"\\alpha = 0"}</Tex> khiến toàn bộ mô hình sụp đổ về <strong>0/0 (NaN)</strong>!</>,
    <>Ngay lập tức nhích nhẹ thanh trượt <strong>Laplace α từ 0.0 lên 0.1 hoặc 1.0</strong>: từ <code>bitcoin</code> trở thành trung lập (đóng góp 0.00 trên biểu đồ) và hai từ <code>họp</code>, <code>báo_cáo</code> lập tức kéo thanh hậu nghiệm về <strong>Ham &gt; 98%</strong>!</>,
    <>Bấm <strong>📩 Mẫu Quảng cáo</strong> rồi kéo thanh <strong>Tiên nghiệm P(Spam)</strong> qua lại: quan sát cột đầu tiên trên biểu đồ dịch chuyển trái – phải, minh họa cách thông tin nền kết hợp cộng tính với bằng chứng ngôn từ.</>,
    <>Tăng <Tex>{"\\alpha"}</Tex> từ <Tex>{"0.2"}</Tex> lên <Tex>{"3.0"}</Tex>: các thanh Log-Odds ngắn dần lại và xác suất hậu nghiệm dịu bớt sự cực đoan (tác dụng điều chuẩn của làm trơn Laplace).</>,
  ],
  applications: [
    {
      field: "An ninh mạng & Lọc nội dung Tốc độ cao",
      title: "Tường lửa Lọc Spam, Lừa đảo SMS & Phân loại Ngôn ngữ",
      formulaLink: "T_{\\text{infer}} = \\mathcal{O}(\\text{số từ trong thư}) \\ll 1\\text{ ms}",
      description: "SpamAssassin và các cổng email doanh nghiệp dùng Naive Bayes làm tuyến phòng thủ tầng 1 để lọc bỏ 95% thư rác ngay tức thì với chi phí CPU gần như bằng 0 trước khi gọi tới các mô hình Deep Learning nặng nề.",
    },
    {
      field: "Xử lý Ngôn ngữ Tự nhiên & Thương mại Điện tử",
      title: "Phân loại Danh mục Sản phẩm & Sắc thái Bình luận (Baseline)",
      formulaLink: "\\text{NB-SVM}:\\; \\tilde{\\mathbf{x}}_i = \\mathbf{x}_i \\odot \\ln\\frac{\\hat{\\boldsymbol{\\lambda}}_1}{\\hat{\\boldsymbol{\\lambda}}_0}",
      description: "Kỹ thuật nổi tiếng NB-SVM (Wang & Manning) nhân đặc trưng túi từ với tỷ số log-count của Naive Bayes làm đầu vào cho tuyến tính SVM, đạt độ chính xác cực cao trên phân loại đánh giá tích cực/tiêu cực và phân mục hàng triệu mặt hàng.",
    },
    {
      field: "Hệ thống Nhúng & Học Trực tuyến (Online Learning)",
      title: "Cập nhật Tức thời (partial_fit) trên Dòng dữ liệu Streaming",
      formulaLink: "N_{ci}^{(t+1)} \\leftarrow N_{ci}^{(t)} + x_i",
      description: "Khác với mạng nơ-ron có nguy cơ quên thảm khốc (catastrophic forgetting) khi học thêm mẫu mới, khi người dùng bấm nút 'Báo cáo Spam', Naive Bayes chỉ cần cộng thêm +1 vào bảng đếm N_ci trong O(1) mà không cần huấn luyện lại từ đầu!",
    },
  ],
  exercises: [
    {
      title: "Chứng minh ước lượng Hợp lý Cực đại (MLE) của Multinomial Naive Bayes",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\max_{\\boldsymbol{\\lambda}_c} \\sum_{i=1}^V N_{ci} \\ln \\lambda_{ci} \\quad\\text{s.t.}\\quad \\sum_{i=1}^V \\lambda_{ci} = 1",
      sourceNote: "Chứng minh công thức đếm tần suất bằng nhân tử Lagrange",
      problem: (
        <>
          Bằng phương pháp nhân tử Lagrange cho bài toán tối ưu có ràng buộc tổng xác suất{" "}
          <Tex>{"\\sum_{i=1}^V \\lambda_{ci} = 1"}</Tex>, hãy chứng minh ước lượng MLE (khi chưa làm trơn) của xác suất từ{" "}
          <Tex>{"w_i"}</Tex> trong lớp <Tex>{"c"}</Tex> đúng bằng tỷ lệ đếm{" "}
          <Tex>{"\\hat{\\lambda}_{ci} = \\frac{N_{ci}}{N_c}"}</Tex>, với <Tex>{"N_c = \\sum_{i=1}^V N_{ci}"}</Tex>.
        </>
      ),
      hint: <>Lập hàm Lagrange <Tex>{"\\mathcal{J}(\\boldsymbol{\\lambda}_c, \\nu) = \\sum_{i=1}^V N_{ci}\\ln \\lambda_{ci} + \\nu\\big(1 - \\sum_{i=1}^V \\lambda_{ci}\\big)"}</Tex> rồi lấy đạo hàm theo <Tex>{"\\lambda_{ci}"}</Tex>.</>,
      solutionSteps: [
        <>Đạo hàm riêng theo <Tex>{"\\lambda_{ci}"}</Tex> và cho bằng 0: <Tex>{"\\frac{\\partial \\mathcal{J}}{\\partial \\lambda_{ci}} = \\frac{N_{ci}}{\\lambda_{ci}} - \\nu = 0 \\implies \\lambda_{ci} = \\frac{N_{ci}}{\\nu}"}</Tex>.</>,
        <>Thay vào ràng buộc tổng bằng 1: <Tex>{"\\sum_{i=1}^V \\lambda_{ci} = \\frac{1}{\\nu}\\sum_{i=1}^V N_{ci} = \\frac{N_c}{\\nu} = 1 \\implies \\nu = N_c"}</Tex>.</>,
        <>Thế ngược <Tex>{"\\nu = N_c"}</Tex> vào bước 1, ta thu được <Tex>{"\\hat{\\lambda}_{ci} = \\frac{N_{ci}}{N_c}"}</Tex> (và nếu cộng tiên nghiệm Dirichlet đối xứng <Tex>{"\\operatorname{Dir}(\\alpha + 1)"}</Tex>, nghiệm MAP cho chính xác công thức Laplace <Tex>{"\\frac{N_{ci} + \\alpha}{N_c + V\\alpha}"}</Tex>!).</>,
      ],
      finalAnswer: (
        <>
          Nghiệm MLE duy nhất là <Tex>{"\\hat{\\lambda}_{ci} = \\frac{N_{ci}}{N_c}"}</Tex>; còn công thức làm trơn Laplace
          chính là ước lượng MAP dưới phân phối tiên nghiệm Dirichlet!
        </>
      ),
    },
    {
      title: "Phân biệt kết quả giữa Multinomial NB và Bernoulli NB trên cùng một câu hỏi!",
      kind: "Tính toán",
      formulaTex: "P_{\\text{Bern}}(\\mathbf{b}\\mid c) = \\prod_{i=1}^V p_{ci}^{b_i}(1 - p_{ci})^{1 - b_i}",
      sourceNote: "Bài tập so sánh hai mô hình trong Chương 32 MLCB",
      problem: (
        <>
          Từ điển có <Tex>{"V = 3"}</Tex> từ <code>[A, B, C]</code>. Tập Train có 2 văn bản Lớp 1:{" "}
          <Tex>{"d_1 = \\text{“A A B”},\\; d_2 = \\text{“A C”}"}</Tex> và 2 văn bản Lớp 0:{" "}
          <Tex>{"d_3 = \\text{“B C”},\\; d_4 = \\text{“B B C”}"}</Tex>. Với Laplace <Tex>{"\\alpha = 1"}</Tex>, hãy tính xác
          suất <Tex>{"P(w = A \\mid c = 1)"}</Tex> theo <strong>Multinomial NB</strong> và xác suất văn bản chứa từ A{" "}
          <Tex>{"p_{1, A}"}</Tex> theo <strong>Bernoulli NB</strong>!
        </>
      ),
      hint: <>Multinomial đếm tổng số lượt từ trên cả lớp (<Tex>{"N_1 = 5"}</Tex>, mẫu số cộng <Tex>{"V\\alpha = 3"}</Tex>); còn Bernoulli đếm số văn bản chứa từ A trên tổng số 2 văn bản (mẫu số cộng <Tex>{"2\\alpha = 2"}</Tex> vì biến nhị phân chỉ có 2 trạng thái Có/Không!).</>,
      solutionSteps: [
        <><strong>Multinomial NB:</strong> Trong Lớp 1 có tổng <Tex>{"N_1 = 3 + 2 = 5"}</Tex> từ, từ A xuất hiện <Tex>{"N_{1,A} = 2 + 1 = 3"}</Tex> lần. Với <Tex>{"V = 3, \\alpha = 1"}</Tex>: <Tex>{"\\hat{\\lambda}_{1,A} = \\frac{3 + 1}{5 + 3(1)} = \\frac{4}{8} = 0.50"}</Tex>.</>,
        <><strong>Bernoulli NB:</strong> Trong <Tex>{"M_1 = 2"}</Tex> văn bản của Lớp 1, cả <Tex>{"2"}</Tex> văn bản đều có mặt từ A (<Tex>{"M_{1,A} = 2"}</Tex>). Công thức Laplace nhị phân cộng <Tex>{"2\\alpha"}</Tex> ở mẫu: <Tex>{"\\hat{p}_{1,A} = \\frac{M_{1,A} + \\alpha}{M_1 + 2\\alpha} = \\frac{2 + 1}{2 + 2} = \\frac{3}{4} = 0.75"}</Tex>!</>,
      ],
      finalAnswer: (
        <>
          Multinomial NB cho <Tex>{"\\hat{\\lambda}_{1,A} = 0.50"}</Tex> (mẫu số cộng <Tex>{"V\\alpha"}</Tex>), còn
          Bernoulli NB cho <Tex>{"\\hat{p}_{1,A} = 0.75"}</Tex> (mẫu số cộng <Tex>{"2\\alpha"}</Tex>) — đừng bao giờ nhầm mẫu
          số của hai biến thể này!
        </>
      ),
    },
    {
      title: "Bẫy Đếm kép (Double Counting) khi đưa đặc trưng trùng lặp vào Naive Bayes",
      kind: "Thực hành & Bẫy thường gặp",
      sourceNote: "Điểm yếu chí tử của giả định độc lập có điều kiện",
      problem: (
        <>
          Giả sử một mô hình Naive Bayes dùng 1 đặc trưng <Tex>{"x_1"}</Tex> cho tỷ số hậu nghiệm{" "}
          <Tex>{"\\frac{P(c=1\\mid x_1)}{P(c=0\\mid x_1)} = 2"}</Tex> (với <Tex>{"P(c=1)=P(c=0)=0.5"}</Tex>, tức{" "}
          <Tex>{"66.7\\%"}</Tex> nghiêng về lớp 1). Nếu kỹ sư vô tình sao chép cột <Tex>{"x_1"}</Tex> thành 10 cột giống hệt
          nhau (<Tex>{"x_1 = x_2 = \\dots = x_{10}"}</Tex>) rồi đưa vào Naive Bayes, mô hình sẽ báo xác suất lớp 1 bằng bao
          nhiêu? So sánh với Logistic Regression có điều chuẩn Ridge!
        </>
      ),
      hint: <>Kiểm tra tích <Tex>{"\\prod_{k=1}^{10} \\frac{P(x_k\\mid 1)}{P(x_k\\mid 0)}"}</Tex>!</>,
      solutionSteps: [
        <>Vì Naive Bayes tưởng nhầm 10 cột hoàn toàn độc lập với nhau, nó nhân tỷ số hợp lý lên lũy thừa 10 lần: <Tex>{"\\frac{\\hat{P}(1\\mid\\mathbf{x})}{\\hat{P}(0\\mid\\mathbf{x})} = 2^{10} = 1024"}</Tex>!</>,
        <>Xác suất dự đoán bị thổi phồng giả tạo từ <Tex>{"66.7\\%"}</Tex> vọt lên <Tex>{"\\frac{1024}{1025} \\approx 99.90\\%"}</Tex> dù không hề có thêm bất kỳ thông tin mới nào!</>,
        <>Trái lại, Logistic Regression với điều chuẩn Ridge sẽ chia đều trọng số <Tex>{"w_k = w / 10"}</Tex> cho mỗi cột sao chép nên tổng <Tex>{"\\sum_{k=1}^{10} (w/10)x_1 = w x_1"}</Tex> giữ nguyên xác suất chuẩn xác!</>,
      ],
      finalAnswer: (
        <>
          Naive Bayes bị thổi phồng xác suất từ <strong>66.7% lên 99.9%</strong> do đếm trùng thông tin tương quan; vì vậy
          cần loại bỏ các cột đặc trưng trùng lặp/đa cộng tuyến mạnh trước khi dùng Naive Bayes, hoặc hiệu chỉnh xác suất
          (Platt Scaling / Isotonic Calibration).
        </>
      ),
    },
  ],
  takeaways: [
    <>Naive Bayes áp dụng Định lý Bayes kèm giả định các đặc trưng độc lập có điều kiện khi biết lớp, rút gọn độ phức tạp ước lượng tham số xuống tuyến tính <Tex>{"\\mathcal{O}(C \\cdot d)"}</Tex>.</>,
    <>Luôn tính toán trong không gian logarit <Tex>{"\\ln P(c) + \\sum_i \\ln P(x_i\\mid c)"}</Tex> để biến phép nhân thành phép cộng, triệt tiêu lỗi tràn số dưới (underflow).</>,
    <>Làm trơn Laplace <Tex>{"\\hat{\\lambda}_{ci} = \\frac{N_{ci} + \\alpha}{N_c + V\\alpha}"}</Tex> là bắt buộc để ngăn một từ mới chưa gặp xóa sổ toàn bộ tích xác suất về 0.</>,
    <>Multinomial NB phù hợp cho đếm từ văn bản, Bernoulli NB cho vector nhị phân ngắn, và Gaussian NB cho các đặc trưng đo lường số thực liên tục.</>,
  ],
};

export default function NaiveBayesLesson() {
  return <CompleteLesson data={data} />;
}
