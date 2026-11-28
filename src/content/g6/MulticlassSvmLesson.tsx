"use client";

import { useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { Callout, P } from "@/components/lesson/Lesson";
import { LabButton, LabShell, Segmented, Slider } from "@/components/lab/LabShell";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import { multiclassHingeLoss, softmaxCrossEntropy } from "@/lib/ml/g6";
import { fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const CLASS_NAMES = ["Mèo", "Chó", "Tàu thủy", "Ô tô"] as const;

const tokens: Record<string, TokenInfo> = {
  Ln: {
    label: "Mất mát Hinge đa lớp Lₙ",
    desc: "Tổng mức vi phạm lề an toàn của mọi lớp sai j ≠ yₙ trên mẫu thứ n; bằng đúng 0 khi lớp đúng bỏ xa mọi lớp khác ít nhất Δ.",
    live: "hingeLoss",
    color: CORAL,
  },
  yn: {
    label: "Nhãn thật yₙ ∈ {0,…,C−1}",
    desc: "Chỉ số lớp thực sự của mẫu huấn luyện thứ n (ví dụ 0: Mèo).",
    live: "trueClassLabel",
    color: GREEN,
  },
  zyn: {
    label: "Điểm số lớp đúng z_{yₙ}",
    desc: "Điểm dự đoán tuyến tính w_{yₙ}ᵀxₙ + b_{yₙ} dành cho nhãn thật.",
    live: "zy",
    color: GREEN,
  },
  zj: {
    label: "Điểm số lớp cạnh tranh zⱼ (j ≠ yₙ)",
    desc: "Điểm số mà mô hình gán cho một lớp sai thứ j.",
    color: ACCENT,
  },
  delta: {
    label: "Biên độ an toàn Δ (Safety Margin)",
    desc: "Khoảng cách điểm tối thiểu mà lớp đúng phải cao hơn mọi lớp sai để không bị phạt (thường chuẩn hóa Δ = 1).",
    live: "delta",
    color: AMBER,
  },
  hingeTerm: {
    label: "Độ vi phạm từng lớp max(0, Δ − z_{yₙ} + zⱼ)",
    desc: "Hàm bản lề (hinge): bằng 0 nếu z_{yₙ} ≥ zⱼ + Δ, và tăng tuyến tính nếu lớp sai lấn vào vùng an toàn.",
    live: "violCount",
    color: CORAL,
  },
  reg: {
    label: "Điều chuẩn Frobenius (λ/2)‖W‖_F²",
    desc: "Phạt độ lớn ma trận trọng số W để tối đa hóa độ rộng lề hình học và ngăn chặn việc nhân bội W để ăn gian biên Δ.",
    color: PURPLE,
  },
  W: {
    label: "Ma trận trọng số W ∈ ℝ^{d × C}",
    desc: "Mỗi cột thứ j là vector bộ phân lớp tuyến tính wⱼ của lớp thứ j.",
    color: INK,
  },
  gradWy: {
    label: "Gradient cột lớp đúng ∂Lₙ/∂w_{yₙ}",
    desc: "Kéo vector w_{yₙ} cộng thêm k lần xₙ (với k là tổng số lớp sai đang vi phạm lề) để nâng điểm lớp đúng lên.",
    live: "gradZy",
    color: GREEN,
  },
  gradWj: {
    label: "Gradient cột lớp sai ∂Lₙ/∂wⱼ",
    desc: "Chỉ những lớp sai đang vi phạm lề (mⱼ > 0) mới bị trừ xₙ; lớp nào đã nằm dưới ngưỡng an toàn có đạo hàm bằng 0 tuyệt đối!",
    color: CORAL,
  },
};

/* ---------------- Interactive Multi-class Hinge vs Softmax Lab ---------------- */

function MulticlassSvmLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  // Classic CIFAR-10 / CS231n / MLCB Chapter 22 scores example: [-1.2, 2.1, 0.8, -0.5] or [3.2, 5.1, -1.7]
  const [trueClass, setTrueClass] = useState<number>(0);
  const [scores, setScores] = useState<[number, number, number, number]>([1.6, 2.3, 0.9, -0.6]);
  const [delta, setDelta] = useState<number>(1.0);

  const hinge = useMemo(
    () => multiclassHingeLoss(scores, trueClass, delta),
    [scores, trueClass, delta],
  );
  const ce = useMemo(
    () => softmaxCrossEntropy(scores, trueClass),
    [scores, trueClass],
  );

  const zy = scores[trueClass];
  const safetyFloor = zy - delta;

  useEffect(() => {
    store.setValues({
      hingeLoss: fmt(hinge.loss, 3),
      trueClassLabel: `${trueClass} (${CLASS_NAMES[trueClass]})`,
      zy: fmt(zy, 2),
      delta: fmt(delta, 2),
      violCount: `${hinge.violatingCount} lớp vi phạm`,
      gradZy: fmt(hinge.gradScores[trueClass], 0),
    });
  }, [store, hinge, trueClass, zy, delta]);

  const setScoreAt = (idx: number, val: number) => {
    setScores((prev) => {
      const next: [number, number, number, number] = [...prev];
      next[idx] = val;
      return next;
    });
  };

  // Axis mapping for [-4.5, 5.5]
  const VB_W = 540;
  const VB_H = 395;
  const AX_L = 94;
  const AX_R = VB_W - 34;
  const S_MIN = -4.0;
  const S_MAX = 5.5;
  const sx = (z: number) =>
    AX_L + ((Math.max(S_MIN, Math.min(S_MAX, z)) - S_MIN) / (S_MAX - S_MIN)) * (AX_R - AX_L);

  const hiMargin = active === "delta" || active === "hingeTerm";
  const hiGrad = active === "gradWy" || active === "gradWj";

  return (
    <LabShell
      title="So sánh trực tiếp: Multi-class Hinge Loss vs Softmax Cross-Entropy"
      hint="Kéo điểm lớp đúng vượt hẳn mọi lớp khác một khoảng Δ: Hinge Loss chạm đúng số 0, còn Softmax vẫn tiếp tục phạt!"
      toolbar={
        <>
          <LabButton
            onClick={() => {
              setTrueClass(0);
              setDelta(1.0);
              setScores([1.6, 2.3, 0.9, -0.6]);
            }}
          >
            Ví dụ vi phạm lề
          </LabButton>
          <LabButton
            onClick={() => {
              setDelta(1.0);
              setScores((prev) => {
                const othersMax = Math.max(
                  ...prev.filter((_, idx) => idx !== trueClass),
                );
                const next: [number, number, number, number] = [...prev];
                next[trueClass] = Math.min(5.0, othersMax + 1.35);
                return next;
              });
            }}
          >
            ✓ Đưa về an toàn (L = 0)
          </LabButton>
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 px-1 font-mono text-[11px] uppercase tracking-wider text-muted">
              Nhãn thật yₙ của bức ảnh
            </div>
            <Segmented
              value={String(trueClass) as "0" | "1" | "2" | "3"}
              onChange={(v) => setTrueClass(Number(v))}
              options={[
                { value: "0", label: "Mèo" },
                { value: "1", label: "Chó" },
                { value: "2", label: "Tàu" },
                { value: "3", label: "Ô tô" },
              ]}
            />
          </div>

          <Slider
            label="Biên an toàn"
            tex="\Delta"
            tok="delta"
            value={delta}
            min={0.5}
            max={2.5}
            step={0.05}
            onChange={setDelta}
          />

          <div className="border-t border-line pt-2">
            <div className="mb-1 px-1 font-mono text-[11px] uppercase tracking-wider text-muted">
              Điểm số thô (Logits / Scores zⱼ)
            </div>
            {CLASS_NAMES.map((name, idx) => (
              <Slider
                key={idx}
                label={`${idx === trueClass ? "★ " : ""}${name}`}
                tex={`z_${idx}`}
                tok={idx === trueClass ? "zyn" : "zj"}
                value={scores[idx]}
                min={-3.5}
                max={4.5}
                step={0.05}
                onChange={(v) => setScoreAt(idx, v)}
              />
            ))}
          </div>
        </>
      }
      stats={[
        {
          label: "SVM Hinge Loss Lₙ",
          value: hinge.loss === 0 ? "0.000 (Đạt chuẩn!)" : fmt(hinge.loss, 3),
          tok: "Ln",
          color: hinge.loss === 0 ? GREEN : CORAL,
        },
        {
          label: "Softmax Cross-Entropy",
          value: fmt(ce.loss, 4),
          color: PURPLE,
        },
        {
          label: "Số lớp vi phạm lề",
          value: `${hinge.violatingCount} / 3 lớp sai`,
          tok: "hingeTerm",
          color: AMBER,
        },
        {
          label: "∇z (SVM Hinge)",
          value: `[${hinge.gradScores.map((g) => (g > 0 ? `+${g}` : `${g}`)).join(", ")}]`,
          tok: "gradWy",
        },
        {
          label: "∇z (Softmax CE)",
          value: `[${ce.gradScores.map((g) => g.toFixed(2)).join(", ")}]`,
        },
      ]}
    >
      <div className="flex flex-col">
        <svg viewBox={`0 0 ${VB_W} ${VB_H}`} className="block w-full select-none">
          {/* Top title */}
          <text x={AX_L} y={24} className="fill-ink font-mono text-[11px] font-semibold">
            TRỤC ĐIỂM SỐ CÁC LỚP &amp; VÙNG ĐỆM AN TOÀN [z_y − Δ, z_y]
          </text>

          {/* Grid ticks */}
          {[-4, -2, 0, 2, 4].map((tick) => (
            <g key={tick}>
              <line
                x1={sx(tick)}
                y1={36}
                x2={sx(tick)}
                y2={232}
                stroke="var(--line)"
                strokeWidth={tick === 0 ? 1.3 : 0.8}
              />
              <text
                x={sx(tick)}
                y={248}
                textAnchor="middle"
                className="fill-muted font-mono text-[10px]"
              >
                {tick}
              </text>
            </g>
          ))}

          {/* Safety zone [zy - delta, zy] */}
          <rect
            x={Math.min(sx(safetyFloor), sx(zy))}
            y={38}
            width={Math.abs(sx(zy) - sx(safetyFloor))}
            height={192}
            fill="var(--amber)"
            fillOpacity={hiMargin ? 0.24 : 0.13}
          />
          {/* Safety threshold line zy - delta */}
          <line
            x1={sx(safetyFloor)}
            y1={36}
            x2={sx(safetyFloor)}
            y2={232}
            stroke="var(--amber)"
            strokeWidth={hiMargin ? 2.4 : 1.7}
            strokeDasharray="5 4"
          />
          <text
            x={sx(safetyFloor)}
            y={263}
            textAnchor="middle"
            className="fill-amber font-mono text-[10px] font-semibold"
          >
            Ngưỡng z_y−Δ = {fmt(safetyFloor, 2)}
          </text>

          {/* True class vertical reference line zy */}
          <line
            x1={sx(zy)}
            y1={36}
            x2={sx(zy)}
            y2={232}
            stroke="var(--green)"
            strokeWidth={2}
          />

          {/* 4 Class rows */}
          {CLASS_NAMES.map((name, j) => {
            const rowY = 62 + j * 44;
            const isTrue = j === trueClass;
            const z = scores[j];
            const viol = hinge.margins[j];
            const prob = ce.probs[j];

            return (
              <g key={j}>
                {/* Row label */}
                <text
                  x={AX_L - 10}
                  y={rowY + 4}
                  textAnchor="end"
                  className={`font-sans text-[12px] ${
                    isTrue ? "fill-green font-semibold" : "fill-ink-2"
                  }`}
                >
                  {isTrue ? `★ ${name}` : name}
                </text>

                {/* Baseline guide */}
                <line
                  x1={AX_L}
                  y1={rowY}
                  x2={AX_R}
                  y2={rowY}
                  stroke="var(--line)"
                  strokeWidth={0.8}
                />

                {/* Hinge violation bar from safetyFloor to z_j when z_j > safetyFloor */}
                {!isTrue && viol > 0 && (
                  <g>
                    <rect
                      x={sx(safetyFloor)}
                      y={rowY - 8}
                      width={Math.max(2, sx(z) - sx(safetyFloor))}
                      height={16}
                      rx={4}
                      fill="var(--coral)"
                      fillOpacity={0.32}
                      stroke="var(--coral)"
                      strokeWidth={1.4}
                    />
                    <text
                      x={Math.min(AX_R - 4, sx(z) + 10)}
                      y={rowY - 10}
                      className="fill-coral font-mono text-[10px] font-semibold"
                    >
                      phạt +{fmt(viol, 2)}
                    </text>
                  </g>
                )}

                {!isTrue && viol === 0 && (
                  <text
                    x={Math.max(AX_L + 4, sx(z) - 6)}
                    y={rowY - 11}
                    textAnchor="end"
                    className="fill-green font-mono text-[9.5px]"
                  >
                    an toàn (0)
                  </text>
                )}

                {/* Score marker dot */}
                <circle
                  cx={sx(z)}
                  cy={rowY}
                  r={isTrue ? 7.5 : 6}
                  fill={isTrue ? "var(--green)" : viol > 0 ? "var(--coral)" : "var(--accent)"}
                  stroke="var(--surface)"
                  strokeWidth={2}
                />

                {/* Softmax probability badge on right */}
                <text
                  x={AX_R}
                  y={rowY + 17}
                  textAnchor="end"
                  className="fill-muted font-mono text-[9.5px]"
                >
                  z={fmt(z, 2)} · p={(prob * 100).toFixed(1)}%
                </text>
              </g>
            );
          })}

          {/* Bottom Comparison Cards inside SVG: SVM vs Softmax */}
          <g transform="translate(18, 282)">
            {/* Card 1: Multi-class SVM */}
            <rect
              x={0}
              y={0}
              width={244}
              height={98}
              rx={14}
              fill="var(--surface)"
              stroke={hinge.loss === 0 ? "var(--green)" : "var(--coral)"}
              strokeWidth={hiGrad ? 2.2 : 1.3}
            />
            <text x={14} y={22} className="fill-ink font-mono text-[11px] font-semibold">
              SVM HINGE: &quot;ĐỦ TỐT LÀ DỪNG LẠI&quot;
            </text>
            <text x={14} y={44} className="fill-ink-2 font-sans text-[12px]">
              Tổng mất mát Lₙ ={" "}
              <tspan className="fill-ink font-mono font-semibold">{fmt(hinge.loss, 3)}</tspan>
            </text>
            <text x={14} y={64} className="fill-muted font-mono text-[10.5px]">
              ∂L/∂z = [{hinge.gradScores.join(", ")}]
            </text>
            <text
              x={14}
              y={84}
              className={`font-sans text-[11px] ${
                hinge.loss === 0 ? "fill-green font-medium" : "fill-coral"
              }`}
            >
              {hinge.loss === 0
                ? "✓ Gradient = 0 hoàn toàn! Ngừng cập nhật W."
                : `Đẩy lớp đúng +${hinge.violatingCount}x, trừ ${hinge.violatingCount} lớp lấn lề.`}
            </text>

            {/* Card 2: Softmax Cross-Entropy */}
            <g transform="translate(260, 0)">
              <rect
                x={0}
                y={0}
                width={244}
                height={98}
                rx={14}
                fill="var(--surface)"
                stroke="var(--purple)"
                strokeWidth={1.3}
              />
              <text x={14} y={22} className="fill-ink font-mono text-[11px] font-semibold">
                SOFTMAX CE: &quot;KHÔNG BAO GIỜ THỎA MÃN&quot;
              </text>
              <text x={14} y={44} className="fill-ink-2 font-sans text-[12px]">
                Cross-Entropy ={" "}
                <tspan className="fill-ink font-mono font-semibold">{fmt(ce.loss, 4)}</tspan>
              </text>
              <text x={14} y={64} className="fill-muted font-mono text-[10.5px]">
                p({CLASS_NAMES[trueClass]}) = {(ce.probs[trueClass] * 100).toFixed(2)}% &lt; 100%
              </text>
              <text x={14} y={84} className="fill-purple font-sans text-[11px]">
                Luôn còn lực đẩy z_y → +∞ và z_j → −∞!
              </text>
            </g>
          </g>
        </svg>
      </div>
    </LabShell>
  );
}

/* ---------------- Pedagogical Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        SVM nguyên bản chỉ phân biệt hai lớp <Tex>{"+1"}</Tex> và <Tex>{"-1"}</Tex>. Để nhận diện 10 chữ số viết tay
        MNIST hay 1000 loài vật ImageNet, cách cổ điển là ghép nhiều bộ SVM nhị phân lại theo chiến lược{" "}
        <strong>One-vs-Rest</strong> (<Tex>{"C"}</Tex> bộ phân lớp) hoặc <strong>One-vs-One</strong> (
        <Tex>{"C(C-1)/2"}</Tex> bộ phân lớp). Tuy nhiên, huấn luyện hàng trăm mô hình rời rạc vừa tốn kém vừa dễ gặp
        vùng &ldquo;tranh chấp vô chủ&rdquo; giữa các lớp.
      </P>
      <P>
        Trong Chương 22 của cuốn <em>Machine Learning cơ bản</em>, thầy Vũ Hữu Tiệp trình bày cách tiếp cận trực tiếp và
        hiện đại hơn của <strong>Weston &amp; Watkins (Multi-class SVM)</strong>: học đồng thời một ma trận trọng số{" "}
        <Tex>{"\\mathbf{W} \\in \\mathbb{R}^{d \\times C}"}</Tex> cho ra vector điểm số{" "}
        <Tex>{"\\mathbf{z} = \\mathbf{W}^T\\mathbf{x} + \\mathbf{b}"}</Tex>, rồi yêu cầu{" "}
        <strong>điểm của lớp đúng <Tex>{"z_{y_n}"}</Tex> phải cao hơn điểm của MỌI lớp sai <Tex>{"z_j"}</Tex> tối thiểu
        một khoảng an toàn <Tex>{"\\Delta > 0"}</Tex></strong>!
      </P>
      <Callout title="Sự khác biệt triết lý giữa SVM và Softmax Regression">
        <strong>Multi-class SVM</strong> giống một vị giám khảo thực dụng: hễ thí sinh đúng đã bỏ xa mọi đối thủ khác đủ{" "}
        <Tex>{"\\Delta = 1"}</Tex> điểm thì mất mát bằng <strong>0 tuyệt đối</strong> — mô hình hài lòng và dành tài
        nguyên đi sửa các mẫu khó khác. Trái lại, <strong>Softmax Cross-Entropy</strong> là người cầu toàn cực đoan: vì{" "}
        <Tex>{"\\frac{e^{z_y}}{\\sum e^{z_k}} < 1"}</Tex> với mọi số hữu hạn, nó không bao giờ ngừng đẩy điểm số ra{" "}
        <Tex>{"\\pm\\infty"}</Tex>!
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "One-vs-One vs One-vs-Rest (Cách ghép cổ điển)",
      tex: "\\text{OvR}: C \\text{ mô hình}, \\qquad \\text{OvO}: \\frac{C(C-1)}{2} \\text{ mô hình}",
      body: "OvR huấn luyện lớp c chống lại tất cả (dễ mất cân bằng 1 chọi C−1). OvO huấn luyện từng cặp hai lớp nên tập con nhỏ và nhanh hơn cho Kernel SVM, nhưng với C = 1000 lớp cần tới 499,500 bộ phân lớp!",
    },
    {
      title: "Hàm bản lề đa lớp Weston–Watkins",
      tex: "\\mathcal{L}_n = \\sum_{j \\ne y_n} \\max(0,\\; \\Delta - z_{y_n} + z_j)",
      body: "Cộng dồn mức thiếu hụt biên độ của từng lớp sai j so với lớp đúng yₙ. Đây là hàm lồi từng khúc tuyến tính (piecewise-linear convex) đối với ma trận tham số W.",
    },
    {
      title: "Tại sao có thể cố định cứng Δ = 1?",
      tex: "(\\mathbf{W}, \\Delta) \\equiv (\\mathbf{W}/\\Delta,\\; 1) \\text{ khi có } \\frac{\\lambda}{2}\\|\\mathbf{W}\\|_F^2",
      body: "Đổi Δ = 2 chỉ tương đương với việc phóng đại thang đo điểm số gấp đôi, điều vốn đã được kiểm soát bởi hệ số điều chuẩn λ. Vì thế đặt cứng Δ = 1 giúp bớt hẳn 1 siêu tham số thừa!",
    },
    {
      title: "Đạo hàm thưa (Sparse Subgradient) cực nhanh",
      tex: "\\frac{\\partial \\mathcal{L}_n}{\\partial z_j} \\in \\{0, +1\\}\\;(j \\ne y_n)",
      body: "Khác với Softmax phải tính hàm mũ exp() cho toàn bộ C lớp, đạo hàm của Hinge Loss chỉ là phép so sánh dấu đơn giản và cho vector gradient rất nhiều số 0.",
    },
  ],

  formulas: [
    {
      title: "Hàm mất mát Multi-class Hinge Loss trên từng mẫu",
      caption: "Thay đổi nhãn thật hoặc kéo thanh trượt điểm số trong Lab để kiểm tra từng hạng tử max(0, ·)",
      tex: "\\tok{Ln}{\\mathcal{L}_n} = \\sum_{j \\ne \\tok{yn}{y_n}} \\tok{hingeTerm}{\\max\\!\\big(0,\\; \\tok{delta}{\\Delta} - \\tok{zyn}{z_{y_n}} + \\tok{zj}{z_j}\\big)}, \\qquad \\mathbf{z} = \\tok{W}{\\mathbf{W}}^T\\mathbf{x}_n + \\mathbf{b}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao tổng chỉ chạy trên <Tex>{"j \\ne y_n"}</Tex> mà phải bỏ qua <Tex>{"j = y_n"}</Tex>?
            </>
          ),
          answer: (
            <>
              Nếu gộp cả <Tex>{"j = y_n"}</Tex> vào tổng, hạng tử đó bằng{" "}
              <Tex>{"\\max(0, \\Delta - z_{y_n} + z_{y_n}) = \\Delta"}</Tex> — chỉ là một hằng số cố định cộng thêm vào
              mọi mẫu (không phụ thuộc vào <Tex>{"\\mathbf{W}"}</Tex>, đạo hàm bằng 0), nhưng làm giá trị Loss tối thiểu
              bằng <Tex>{"\\Delta"}</Tex> thay vì <strong>0 trực quan</strong> khi phân lớp hoàn hảo!
            </>
          ),
        },
        {
          question: (
            <>
              Biến thể của Crammer–Singer thay tổng <Tex>{"\\sum_{j \\ne y_n}"}</Tex> bằng{" "}
              <Tex>{"\\max_{j \\ne y_n} \\max(0, \\Delta - z_{y_n} + z_j)"}</Tex> khác gì công thức Weston–Watkins ở trên?
            </>
          ),
          answer: (
            <>
              Crammer–Singer chỉ phạt <em>một đối thủ nguy hiểm nhất</em> (<Tex>{"\\max_{j \\ne y_n} z_j"}</Tex>), còn
              Weston–Watkins cộng tổng mọi đối thủ lấn vào vùng an toàn. Cả hai đều chạm đúng 0 khi{" "}
              <Tex>{"z_{y_n} \\ge \\max_{j \\ne y_n} z_j + \\Delta"}</Tex>, nhưng dạng tổng Weston–Watkins cho thông tin
              gradient mạnh hơn ở giai đoạn khởi tạo khi nhiều lớp cùng sai.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính tay Hinge Loss cho 3 bức ảnh (Ví dụ kinh điển CS231n & MLCB)",
          scenario: (
            <>
              Cho 3 lớp <Tex>{"\\{\\text{Mèo (0)}, \\text{Chó (1)}, \\text{Tàu (2)}\\}"}</Tex> với{" "}
              <Tex>{"\\Delta = 1"}</Tex>. Một bức ảnh <strong>Mèo (<Tex>{"y_n = 0"}</Tex>)</strong> nhận điểm số{" "}
              <Tex>{"\\mathbf{z} = [3.2,\\; 5.1,\\; -1.7]^T"}</Tex>. Tính <Tex>{"\\mathcal{L}_n"}</Tex>.
            </>
          ),
          steps: [
            <>
              Điểm lớp đúng (Mèo) là <Tex>{"z_0 = 3.2"}</Tex>. Ngưỡng an toàn cho các lớp sai là{" "}
              <Tex>{"z_0 - \\Delta = 3.2 - 1 = 2.2"}</Tex>.
            </>,
            <>
              So với lớp Chó (<Tex>{"j = 1"}</Tex>):{" "}
              <Tex>{"\\max(0, 1 - 3.2 + 5.1) = \\max(0, 2.9) = 2.9"}</Tex> (vi phạm nặng vì điểm Chó còn cao hơn Mèo!).
            </>,
            <>
              So với lớp Tàu (<Tex>{"j = 2"}</Tex>):{" "}
              <Tex>{"\\max(0, 1 - 3.2 + (-1.7)) = \\max(0, -3.9) = 0"}</Tex> (đã cực kỳ an toàn, phạt = 0).
            </>,
          ],
          result: (
            <>
              Tổng mất mát của bức ảnh này là <Tex>{"\\mathcal{L}_n = 2.9 + 0 = \\mathbf{2.9}"}</Tex>.
            </>
          ),
        },
        {
          title: "Đối chiếu trên bức ảnh đã phân lớp tốt: Hinge = 0 nhưng Softmax > 0",
          scenario: (
            <>
              Xét ảnh <strong>Ô tô (<Tex>{"y_n = 2"}</Tex>)</strong> có điểm{" "}
              <Tex>{"\\mathbf{z} = [2.2,\\; 2.5,\\; 4.0]^T"}</Tex> với <Tex>{"\\Delta = 1"}</Tex>. Tính cả Hinge Loss
              lẫn Softmax Cross-Entropy.
            </>
          ),
          steps: [
            <>
              <strong>Hinge Loss</strong>: <Tex>{"z_2 = 4.0"}</Tex> cao hơn <Tex>{"2.2"}</Tex> là <Tex>{"1.8 \\ge 1"}</Tex>{" "}
              và cao hơn <Tex>{"2.5"}</Tex> là <Tex>{"1.5 \\ge 1"}</Tex>, nên{" "}
              <Tex>{"\\mathcal{L}_{\\text{SVM}} = \\max(0, -0.8) + \\max(0, -0.5) = 0"}</Tex>.
            </>,
            <>
              <strong>Softmax</strong>:{" "}
              <Tex>{"p_2 = \\frac{e^{4.0}}{e^{2.2} + e^{2.5} + e^{4.0}} = \\frac{54.60}{9.03 + 12.18 + 54.60} \\approx 0.720"}</Tex>.
            </>,
            <>
              Cross-Entropy: <Tex>{"\\mathcal{L}_{\\text{CE}} = -\\ln(0.720) \\approx 0.328 > 0"}</Tex>.
            </>,
          ],
          result: (
            <>
              SVM cho <strong>Loss = 0</strong> (ngừng chỉnh trọng số), trong khi Softmax vẫn phạt{" "}
              <strong>0.328</strong> để ép xác suất từ 72% tiến dần lên 99.99%!
            </>
          ),
        },
      ],
    },
    {
      title: "Hàm mục tiêu đầy đủ kèm Điều chuẩn L2 (Weight Decay)",
      caption: "Điều chuẩn (λ/2)‖W‖_F² ngăn trọng số phóng đại vô biên và định hình lề tối đa",
      tex: "\\mathcal{L}(\\tok{W}{\\mathbf{W}}) = \\frac{1}{N}\\sum_{n=1}^N \\tok{Ln}{\\mathcal{L}_n(\\mathbf{W})} + \\tok{reg}{\\frac{\\lambda}{2}\\|\\mathbf{W}\\|_F^2}, \\qquad \\|\\mathbf{W}\\|_F^2 = \\sum_{i=1}^d\\sum_{j=1}^C W_{ij}^2",
      tokens,
      why: [
        {
          question: (
            <>
              Chuyện gì xảy ra nếu ta đặt <Tex>{"\\lambda = 0"}</Tex> (bỏ hoàn toàn điều chuẩn{" "}
              <Tex>{"\\|\\mathbf{W}\\|_F^2"}</Tex>) trên tập dữ liệu khả phân tuyến tính?
            </>
          ),
          answer: (
            <>
              Giả sử <Tex>{"\\mathbf{W}_0"}</Tex> là một ma trận phân lớp đúng mọi mẫu nhưng biên độ chỉ mới đạt{" "}
              <Tex>{"0.01"}</Tex> (chưa đủ <Tex>{"\\Delta = 1"}</Tex>). Nếu không có điều chuẩn phạt độ lớn của{" "}
              <Tex>{"\\mathbf{W}"}</Tex>, ta chỉ việc nhân bội <Tex>{"\\mathbf{W} = 100\\mathbf{W}_0"}</Tex>: biên số học
              lập tức vọt lên <Tex>{"100 \\times 0.01 = 1.0"}</Tex> làm Loss bằng 0 mà{" "}
              <strong>góc nghiêng của siêu phẳng không hề tốt lên chút nào</strong>! Có <Tex>{"\\|\\mathbf{W}\\|_F^2"}</Tex>{" "}
              buộc mô hình phải xoay hướng siêu phẳng để mở rộng khoảng cách <em>hình học</em> thật sự.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Bất định thang đo nghiệm khi thiếu điều chuẩn",
          scenario: (
            <>
              Cho nghiệm <Tex>{"\\mathbf{W}^*"}</Tex> đạt <Tex>{"\\mathcal{L}_n(\\mathbf{W}^*) = 0"}</Tex> với mọi{" "}
              <Tex>{"n"}</Tex> (với <Tex>{"\\Delta = 1"}</Tex>) và <Tex>{"\\|\\mathbf{W}^*\\|_F^2 = 10"}</Tex>. So sánh{" "}
              <Tex>{"\\mathbf{W}^*"}</Tex> và <Tex>{"2\\mathbf{W}^*"}</Tex> khi <Tex>{"\\lambda = 0.1"}</Tex>.
            </>
          ),
          steps: [
            <>
              Với <Tex>{"2\\mathbf{W}^*"}</Tex>, mọi hiệu điểm số <Tex>{"z_{y_n} - z_j \\ge 2 > 1"}</Tex>, nên phần Data
              Loss vẫn bằng <Tex>{"0"}</Tex>.
            </>,
            <>
              Tuy nhiên phần Regularization của <Tex>{"\\mathbf{W}^*"}</Tex> là{" "}
              <Tex>{"\\frac{0.1}{2} \\times 10 = 0.5"}</Tex>, còn của <Tex>{"2\\mathbf{W}^*"}</Tex> là{" "}
              <Tex>{"\\frac{0.1}{2} \\times (4 \\times 10) = 2.0"}</Tex>!
            </>,
          ],
          result: (
            <>
              Điều chuẩn <Tex>{"\\lambda > 0"}</Tex> loại bỏ mọi bản sao phóng đại <Tex>{"\\alpha \\mathbf{W}^*\\,(\\alpha > 1)"}</Tex>{" "}
              và chọn nghiệm có chuẩn nhỏ nhất!
            </>
          ),
        },
        {
          title: "Giá trị khởi tạo kỳ vọng của Loss khi W ≈ 0",
          scenario: (
            <>
              Mẹo kiểm tra lỗi code (Sanity Check) khi vừa khởi tạo ngẫu nhiên rất nhỏ{" "}
              <Tex>{"\\mathbf{W} \\approx \\mathbf{0}"}</Tex> cho bài toán <Tex>{"C = 10"}</Tex> lớp (ví dụ CIFAR-10)
              với <Tex>{"\\Delta = 1"}</Tex>. Giá trị Loss ở epoch 0 phải xấp xỉ bao nhiêu?
            </>
          ),
          steps: [
            <>
              Khi <Tex>{"\\mathbf{W} \\approx \\mathbf{0}"}</Tex>, mọi điểm số <Tex>{"z_j \\approx 0"}</Tex>.
            </>,
            <>
              Mỗi mẫu có <Tex>{"C - 1 = 9"}</Tex> lớp sai, mỗi lớp sai đóng góp{" "}
              <Tex>{"\\max(0, 1 - 0 + 0) = 1"}</Tex>.
            </>,
            <>
              Trung bình trên toàn tập, <Tex>{"\\mathcal{L}(\\mathbf{W}_0) \\approx C - 1 = 9.0"}</Tex> (trong khi
              Softmax Cross-Entropy khởi tạo ở <Tex>{"\\ln(10) \\approx 2.3026"}</Tex>).
            </>,
          ],
          result: (
            <>
              Nếu vòng lặp đầu tiên không in ra Loss xấp xỉ <Tex>{"C - 1 = 9.0"}</Tex>, chắc chắn code tính tổng{" "}
              <Tex>{"j \\ne y_n"}</Tex> đã có bug!
            </>
          ),
        },
      ],
    },
    {
      title: "Đạo hàm (Subgradient) Vector hóa theo từng cột của W",
      caption: "Quy tắc đếm trực quan từ Chương 22 MLCB — rất dễ cài đặt không cần vòng lặp for!",
      tex: "\\tok{gradWj}{\\frac{\\partial \\mathcal{L}_n}{\\partial \\mathbf{w}_j}} = \\mathbb{I}(\\Delta - z_{y_n} + z_j > 0)\\,\\mathbf{x}_n \\;(j \\ne y_n), \\qquad \\tok{gradWy}{\\frac{\\partial \\mathcal{L}_n}{\\partial \\mathbf{w}_{y_n}}} = -\\!\\left(\\sum_{j \\ne y_n} \\mathbb{I}(\\Delta - z_{y_n} + z_j > 0)\\right)\\mathbf{x}_n",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao bước cập nhật SGD <Tex>{"\\mathbf{w} \\leftarrow \\mathbf{w} - \\eta \\nabla \\mathcal{L}_n"}</Tex>{" "}
              từ công thức đạo hàm trên lại hoàn toàn hợp lý về mặt hình học?
            </>
          ),
          answer: (
            <>
              Giả sử có <Tex>{"k"}</Tex> lớp sai đang lấn vào vùng an toàn của mẫu <Tex>{"\\mathbf{x}_n"}</Tex>. Khi trừ
              đi <Tex>{"\\eta \\nabla \\mathcal{L}_n"}</Tex>: mỗi lớp lấn lề bị <strong>trừ bớt <Tex>{"\\eta \\mathbf{x}_n"}</Tex></strong>{" "}
              (làm tích vô hướng <Tex>{"\\mathbf{w}_j^T\\mathbf{x}_n"}</Tex> giảm đi <Tex>{"\\eta\\|\\mathbf{x}_n\\|^2"}</Tex>),
              còn lớp đúng được <strong>cộng thêm <Tex>{"k\\eta \\mathbf{x}_n"}</Tex></strong> (tăng điểm lên gấp{" "}
              <Tex>{"k"}</Tex> lần!). Những lớp không vi phạm có đạo hàm bằng 0 nên đứng yên tuyệt đối!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính ma trận Gradient ∂Lₙ/∂W bằng tay",
          scenario: (
            <>
              Cho mẫu <Tex>{"\\mathbf{x}_n = [2, -1]^T"}</Tex> thuộc lớp <Tex>{"y_n = 1"}</Tex> (trong 3 lớp{" "}
              <Tex>{"0, 1, 2"}</Tex>), điểm số hiện tại <Tex>{"\\mathbf{z} = [1.8,\\; 2.0,\\; 0.5]^T"}</Tex> và{" "}
              <Tex>{"\\Delta = 1"}</Tex>. Tính <Tex>{"\\nabla_{\\mathbf{W}} \\mathcal{L}_n \\in \\mathbb{R}^{2 \\times 3}"}</Tex>.
            </>
          ),
          steps: [
            <>
              Kiểm tra vi phạm với <Tex>{"z_1 = 2.0"}</Tex>: Lớp 0 có{" "}
              <Tex>{"1 - 2.0 + 1.8 = 0.8 > 0"}</Tex> (vi phạm <Tex>{"\\implies +1"}</Tex>); Lớp 2 có{" "}
              <Tex>{"1 - 2.0 + 0.5 = -0.5 \\le 0"}</Tex> (an toàn <Tex>{"\\implies 0"}</Tex>).
            </>,
            <>
              Vector đạo hàm theo <Tex>{"\\mathbf{z}"}</Tex> là <Tex>{"\\mathbf{g} = [+1,\\; -1,\\; 0]^T"}</Tex> (tổng các
              phần tử của <Tex>{"\\mathbf{g}"}</Tex> luôn bằng 0!).
            </>,
            <>
              Lấy tích ngoài <Tex>{"\\mathbf{x}_n \\mathbf{g}^T = \\begin{bmatrix}2\\\\-1\\end{bmatrix}[1, -1, 0] = \\begin{bmatrix}2 & -2 & 0 \\\\ -1 & 1 & 0\\end{bmatrix}"}</Tex>.
            </>,
          ],
          result: (
            <>
              Cột 2 toàn số 0 (không chạm tới <Tex>{"\\mathbf{w}_2"}</Tex>), cột 0 bằng <Tex>{"+\\mathbf{x}_n"}</Tex> và
              cột 1 bằng <Tex>{"-\\mathbf{x}_n"}</Tex>.
            </>
          ),
        },
        {
          title: "Chứng minh tổng các cột của Gradient luôn bằng vector không",
          scenario: (
            <>
              Kiểm chứng tính chất bảo toàn <Tex>{"\\sum_{c=0}^{C-1} \\frac{\\partial \\mathcal{L}_n}{\\partial \\mathbf{w}_c} = \\mathbf{0}"}</Tex>{" "}
              và giải thích ý nghĩa bất biến tịnh tiến điểm số.
            </>
          ),
          steps: [
            <>
              Gọi <Tex>{"k = \\sum_{j \\ne y_n} \\mathbb{I}(\\Delta - z_{y_n} + z_j > 0)"}</Tex> là số lớp sai vi phạm.
            </>,
            <>
              Tổng các cột gradient bằng <Tex>{"k\\cdot \\mathbf{x}_n + (-k\\cdot \\mathbf{x}_n) = \\mathbf{0}"}</Tex>.
            </>,
            <>
              Điều này phản ánh sự thật: nếu ta cộng cùng một hằng số <Tex>{"c"}</Tex> vào mọi điểm số{" "}
              <Tex>{"z_j \\leftarrow z_j + c"}</Tex>, hiệu số <Tex>{"z_{y_n} - z_j"}</Tex> không đổi nên{" "}
              <Tex>{"\\mathcal{L}_n"}</Tex> bất biến!
            </>,
          ],
          result: (
            <>
              Tổng phần tử của vector <Tex>{"\\nabla_{\\mathbf{z}} \\mathcal{L}_n"}</Tex> luôn bằng <strong>0</strong>{" "}
              (giống hệt tính chất <Tex>{"\\sum_c (p_c - y_c) = 1 - 1 = 0"}</Tex> của Softmax!).
            </>
          ),
        },
      ],
    },
  ],

  lab: <MulticlassSvmLab />,

  experiments: [
    <>
      Mặc định bức ảnh <strong>Mèo (<Tex>{"y_n = 0"}</Tex>)</strong> đang bị lớp <em>Chó</em> vượt mặt và lớp{" "}
      <em>Tàu</em> nằm sát trong vùng vàng: kéo thanh trượt <Tex>{"z_0"}</Tex> (Mèo) tăng dần qua mốc{" "}
      <Tex>{"3.30"}</Tex> để thấy cả hai thanh đỏ biến mất và <strong>SVM Loss chạm 0.000 tuyệt đối</strong>!
    </>,
    <>
      Ngay khi SVM Loss đã bằng <Tex>{"0.000"}</Tex>, nhìn sang thẻ <strong>Softmax Cross-Entropy</strong> bên cạnh: xác
      suất mới chỉ đạt ~67% và Loss vẫn còn ~0.40 — kéo <Tex>{"z_0"}</Tex> lên tận <Tex>{"4.5"}</Tex> vẫn thấy Softmax
      chưa bằng 0!
    </>,
    <>
      Kéo thanh <strong>Biên an toàn <Tex>{"\\Delta"}</Tex></strong> từ <Tex>{"1.0"}</Tex> lên <Tex>{"2.2"}</Tex>: vùng
      đệm màu vàng mở rộng sang trái và nuốt chửng điểm số của các lớp sai, kích hoạt lại đạo hàm <Tex>{"+1"}</Tex> trên
      từng lớp bị lấn!
    </>,
    <>
      Hạ điểm lớp <em>Ô tô</em> từ <Tex>{"-0.6"}</Tex> xuống <Tex>{"-3.5"}</Tex>: để ý rằng{" "}
      <strong>SVM Hinge Loss không thay đổi lấy một chữ số thập phân nào</strong> (vì Ô tô vốn đã ngoài vùng nguy hiểm),
      trong khi Softmax vẫn thay đổi nhẹ!
    </>,
  ],

  applications: [
    {
      field: "Thị giác máy tính & Deep Learning",
      title: "Tầng phân lớp L2-SVM ở đỉnh mạng CNN",
      formulaLink: "\\sum_{j \\ne y_n} \\max(0, 1 - z_{y_n} + z_j)^2",
      description:
        "Nhiều nghiên cứu (như Tang 2013 trên CIFAR-10 & MNIST) thay tầng Softmax cuối cùng của mạng CNN bằng Multi-class Squared Hinge Loss giúp cải thiện biên phân tách và tăng khả năng chống nhiễu nhãn.",
    },
    {
      field: "Truy vấn thông tin & NLP",
      title: "Contrastive / Triplet Margin Ranking Loss",
      formulaLink: "\\mathcal{L} = \\max(0,\\; \\Delta - s(\\mathbf{q}, \\mathbf{d}^+) + s(\\mathbf{q}, \\mathbf{d}^-))",
      description:
        "Toàn bộ họ hàm mất mát xếp hạng trong hệ thống gợi ý, FaceNet nhận diện khuôn mặt và Dense Retrieval đều kế thừa trực tiếp cấu trúc bản lề max(0, Δ − s⁺ + s⁻) của Multi-class SVM!",
    },
    {
      field: "Phân loại văn bản siêu lớn",
      title: "LinearSVC cho hàng trăm nghìn từ vựng TF-IDF",
      formulaLink: "\\min_{\\mathbf{W}} \\frac{1}{N}\\sum_n \\mathcal{L}_n + \\frac{\\lambda}{2}\\|\\mathbf{W}\\|_F^2",
      description:
        "Trên dữ liệu thưa chiều cao như phân loại tin tức 20-Newsgroups hay lọc thư rác đa danh mục, Multi-class Linear SVM huấn luyện bằng Coordinate Descent / SGD chỉ mất vài phần mười giây.",
    },
  ],

  exercises: [
    {
      title: "Viết công thức Vector hóa hoàn chỉnh không dùng vòng lặp cho cả Batch N mẫu",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\mathbf{M} = \\max\\big(\\mathbf{0},\\; \\Delta\\mathbf{1} - \\mathbf{z}_{\\text{true}}\\mathbf{1}^T + \\mathbf{Z}\\big)",
      sourceNote: "Bài tập lập trình Vectorization Chương 22 machinelearningcoban.com",
      problem: (
        <>
          Cho ma trận dữ liệu <Tex>{"\\mathbf{X} \\in \\mathbb{R}^{d \\times N}"}</Tex> (mỗi cột là 1 mẫu) và ma trận
          trọng số <Tex>{"\\mathbf{W} \\in \\mathbb{R}^{d \\times C}"}</Tex>. Đặt ma trận điểm số{" "}
          <Tex>{"\\mathbf{Z} = \\mathbf{W}^T\\mathbf{X} \\in \\mathbb{R}^{C \\times N}"}</Tex>. Hãy mô tả cách tính toàn
          bộ Loss trung bình và ma trận gradient <Tex>{"\\nabla_{\\mathbf{W}} \\mathcal{L}"}</Tex> chỉ bằng phép toán ma
          trận mà không dùng bất kỳ vòng lặp <code className="font-mono text-xs">for</code> nào!
        </>
      ),
      hint: <>Tạo ma trận hệ số nhị phân <Tex>{"\\mathbf{A} \\in \\mathbb{R}^{C \\times N}"}</Tex> đánh dấu các ô vi phạm lề, sửa đường chéo ứng với <Tex>{"(y_n, n)"}</Tex>, rồi nhân <Tex>{"\\mathbf{X}\\mathbf{A}^T"}</Tex>!</>,
      solutionSteps: [
        <>
          Trích vector hàng chứa điểm lớp đúng của từng cột:{" "}
          <Tex>{"\\mathbf{z}_{\\text{true}} = [Z_{y_1, 1},\\dots, Z_{y_N, N}] \\in \\mathbb{R}^{1 \\times N}"}</Tex>.
        </>,
        <>
          Lập ma trận biên <Tex>{"\\mathbf{M} = \\max(\\mathbf{0},\\; \\mathbf{Z} - \\mathbf{1}_C \\mathbf{z}_{\\text{true}} + \\Delta)"}</Tex>,
          sau đó gán đè <Tex>{"M_{y_n, n} = 0"}</Tex> cho mọi <Tex>{"n = 1,\\dots,N"}</Tex>. Khi đó{" "}
          <Tex>{"\\mathcal{L}_{\\text{data}} = \\frac{1}{N}\\sum_{c,n} M_{c,n}"}</Tex>.
        </>,
        <>
          Tạo ma trận đánh dấu <Tex>{"A_{c,n} = \\mathbb{I}(M_{c,n} > 0)"}</Tex>. Với mỗi cột <Tex>{"n"}</Tex>, gán phần
          tử lớp đúng bằng đối của tổng cột đó:{" "}
          <Tex>{"A_{y_n, n} = -\\sum_{j \\ne y_n} A_{j, n}"}</Tex>.
        </>,
        <>
          Nhân một ma trận duy nhất:{" "}
          <Tex>{"\\nabla_{\\mathbf{W}} \\mathcal{L} = \\frac{1}{N}\\mathbf{X}\\mathbf{A}^T + \\lambda \\mathbf{W}"}</Tex>!
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\nabla_{\\mathbf{W}} \\mathcal{L} = \\frac{1}{N}\\mathbf{X}\\mathbf{A}^T + \\lambda \\mathbf{W}"}</Tex>{" "}
          — nhanh gấp hàng trăm lần hai vòng lặp lồng nhau trong Python/NumPy!
        </>
      ),
    },
    {
      title: "Tính cập nhật 1 bước SGD cho Multi-class SVM",
      kind: "Tính toán",
      formulaTex: "\\mathbf{W}^{(1)} = \\mathbf{W}^{(0)} - \\eta \\nabla_{\\mathbf{W}} \\mathcal{L}_n",
      sourceNote: "Bài tập tính tay SGD",
      problem: (
        <>
          Cho bài toán 3 lớp với <Tex>{"d = 2"}</Tex>, khởi tạo{" "}
          <Tex>{"\\mathbf{W}^{(0)} = \\begin{bmatrix}1 & 0 & -1 \\\\ 0 & 1 & 1\\end{bmatrix}"}</Tex> (3 cột ứng với lớp
          0, 1, 2), không dùng bias, <Tex>{"\\Delta = 1,\\; \\lambda = 0"}</Tex>. Mẫu{" "}
          <Tex>{"\\mathbf{x} = [1, 2]^T"}</Tex> có nhãn thật <Tex>{"y = 0"}</Tex>. Tính mất mát và ma trận{" "}
          <Tex>{"\\mathbf{W}^{(1)}"}</Tex> sau 1 bước cập nhật với tốc độ học <Tex>{"\\eta = 0.5"}</Tex>.
        </>
      ),
      hint: <>Tính <Tex>{"\\mathbf{z} = (\\mathbf{W}^{(0)})^T \\mathbf{x}"}</Tex> trước để biết lớp nào vi phạm lề.</>,
      solutionSteps: [
        <>
          Tính điểm số 3 lớp:{" "}
          <Tex>{"z_0 = [1,0]\\cdot[1,2]^T = 1"}</Tex>, <Tex>{"z_1 = [0,1]\\cdot[1,2]^T = 2"}</Tex>,{" "}
          <Tex>{"z_2 = [-1,1]\\cdot[1,2]^T = 1"}</Tex>.
        </>,
        <>
          Vì nhãn thật là <Tex>{"y = 0"}</Tex> (<Tex>{"z_0 = 1"}</Tex>): vi phạm của lớp 1 là{" "}
          <Tex>{"\\max(0, 1 - 1 + 2) = 2 > 0"}</Tex>; vi phạm của lớp 2 là{" "}
          <Tex>{"\\max(0, 1 - 1 + 1) = 1 > 0"}</Tex>. Tổng <Tex>{"\\mathcal{L}_n = 3"}</Tex> (cả 2 lớp sai đều vi phạm!).
        </>,
        <>
          Gradient theo các cột: <Tex>{"\\nabla \\mathbf{w}_1 = +\\mathbf{x} = [1, 2]^T"}</Tex>,{" "}
          <Tex>{"\\nabla \\mathbf{w}_2 = +\\mathbf{x} = [1, 2]^T"}</Tex>, và{" "}
          <Tex>{"\\nabla \\mathbf{w}_0 = -2\\mathbf{x} = [-2, -4]^T"}</Tex>.
        </>,
        <>
          Cập nhật <Tex>{"\\mathbf{W}^{(1)} = \\mathbf{W}^{(0)} - 0.5\\begin{bmatrix}-2 & 1 & 1 \\\\ -4 & 2 & 2\\end{bmatrix} = \\begin{bmatrix}2 & -0.5 & -1.5 \\\\ 2 & 0 & 0\\end{bmatrix}"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\mathcal{L}_n = 3"}</Tex> và{" "}
          <Tex>{"\\mathbf{W}^{(1)} = \\begin{bmatrix}2 & -0.5 & -1.5 \\\\ 2 & 0 & 0\\end{bmatrix}"}</Tex> (thử tính lại
          điểm mới: <Tex>{"\\mathbf{z}^{(1)} = [6, -0.5, -1.5]^T"}</Tex> lập tức đạt Loss = 0!).
        </>
      ),
    },
    {
      title: "Khi nào bạn nên chọn Softmax thay vì Multi-class SVM?",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "P(y = c \\mid \\mathbf{x}) = \\frac{e^{z_c}}{\\sum_k e^{z_k}}",
      sourceNote: "Câu hỏi phỏng vấn thiết kế hệ thống ML",
      problem: (
        <>
          Một bệnh viện xây dựng mô hình phân loại 4 mức độ tổn thương võng mạc và yêu cầu hệ thống chỉ tự động trả kết
          quả nếu <strong>độ tự tin xác suất lớn hơn 90%</strong>, ngược lại phải chuyển hồ sơ cho bác sĩ chuyên khoa đọc.
          Nếu dùng trực tiếp điểm số thô <Tex>{"z_c"}</Tex> của Multi-class SVM thì gặp vấn đề gì?
        </>
      ),
      hint: <>Điểm số <Tex>{"z_c"}</Tex> của SVM có được hiệu chuẩn xác suất (calibrated probability) không?</>,
      solutionSteps: [
        <>
          Multi-class Hinge Loss chỉ quan tâm tới thứ tự biên độ <Tex>{"z_{y_n} - z_j \\ge \\Delta"}</Tex> chứ{" "}
          <strong>không mô hình hóa phân phối xác suất có điều kiện <Tex>{"P(y\\mid\\mathbf{x})"}</Tex></strong>.
        </>,
        <>
          Một khi mẫu vượt qua ngưỡng <Tex>{"\\Delta = 1"}</Tex>, đạo hàm bằng 0 nên điểm <Tex>{"z_c = 1.2"}</Tex> hay{" "}
          <Tex>{"z_c = 5.0"}</Tex> không phản ánh tuyến tính tỷ lệ phần trăm đúng thực tế; nếu tự ý nhét{" "}
          <Tex>{"\\mathbf{z}"}</Tex> của SVM vào hàm Softmax lúc suy diễn sẽ cho xác suất bị lệch nặng (uncalibrated).
        </>,
        <>
          Để xuất xác suất đáng tin cậy cho quyết định y khoa, nên huấn luyện trực tiếp bằng{" "}
          <strong>Softmax Cross-Entropy</strong> (hoặc hậu xử lý SVM bằng <em>Platt Scaling / Isotonic Calibration</em>{" "}
          trên tập Validation riêng).
        </>,
      ],
      finalAnswer: (
        <>
          SVM tối ưu <strong>biên phân lớp cứng</strong> chứ không sinh xác suất hiệu chuẩn; khi nghiệp vụ cần ngưỡng xác
          suất hoặc chi phí quyết định bất đối xứng, hãy dùng <strong>Softmax Cross-Entropy</strong> (kèm Temperature
          Scaling).
        </>
      ),
    },
  ],

  takeaways: [
    <>
      <strong>Multi-class Hinge Loss</strong> <Tex>{"\\mathcal{L}_n = \\sum_{j \\ne y_n} \\max(0, \\Delta - z_{y_n} + z_j)"}</Tex>{" "}
      mở rộng trực tiếp nguyên lý lề an toàn sang <Tex>{"C"}</Tex> lớp trong một hàm mục tiêu duy nhất.
    </>,
    <>
      Khi lớp đúng đã cao hơn mọi lớp khác ít nhất <Tex>{"\\Delta"}</Tex>, <strong>Loss và Gradient bằng 0 tuyệt đối</strong>{" "}
      — giúp mô hình tập trung toàn lực vào các mẫu khó sát biên.
    </>,
    <>
      Có thể cố định <Tex>{"\\Delta = 1"}</Tex> mà không mất tính tổng quát khi đã điều chỉnh trọng số điều chuẩn{" "}
      <Tex>{"\\lambda"}</Tex> trong <Tex>{"\\frac{\\lambda}{2}\\|\\mathbf{W}\\|_F^2"}</Tex>.
    </>,
    <>
      Chọn <strong>Multi-class SVM</strong> khi chỉ cần nhãn dự đoán sắc bén với lề rộng; chọn{" "}
      <strong>Softmax Regression</strong> khi cần đầu ra xác suất được hiệu chuẩn <Tex>{"P(y = c \\mid \\mathbf{x})"}</Tex>.
    </>,
  ],
};

export default function MulticlassSvmLesson() {
  return <CompleteLesson data={data} />;
}
