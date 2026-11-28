"use client";

import { useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider, Toggle } from "@/components/lab/LabShell";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  fitPolynomialRidge,
  polynomialMse,
  predictPolynomial,
  type PointXY,
} from "@/lib/ml/g2";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

/* ---------------- Noisy sin(pi * x) Dataset Generator ---------------- */

function generateSinSplit(rand: () => number): { train: PointXY[]; val: PointXY[] } {
  const train: PointXY[] = [];
  const val: PointXY[] = [];
  const nTrain = 10;
  for (let i = 0; i < nTrain; i++) {
    const x = -0.92 + (i / (nTrain - 1)) * 1.84;
    const noise = (rand() - 0.5) * 0.54;
    train.push({ x, y: Math.sin(Math.PI * x) + noise });
  }
  const nVal = 14;
  for (let j = 0; j < nVal; j++) {
    const x = -0.88 + ((j + 0.35) / nVal) * 1.76;
    const noise = (rand() - 0.5) * 0.42;
    val.push({ x, y: Math.sin(Math.PI * x) + noise });
  }
  return { train, val };
}

function OverfittingLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [split, setSplit] = useState<{ train: PointXY[]; val: PointXY[] }>(() =>
    generateSinSplit(mulberry32(108)),
  );
  const [degree, setDegree] = useState(9);
  const [logLam, setLogLam] = useState(-5.5);
  const [showGeom, setShowGeom] = useState(true);
  const [normKind, setNormKind] = useState<"l2" | "l1">("l1");

  const lambda = 10 ** logLam;

  const weights = useMemo(
    () => fitPolynomialRidge(split.train, degree, lambda) ?? [0],
    [split.train, degree, lambda],
  );

  const trainMse = useMemo(() => polynomialMse(split.train, weights), [split.train, weights]);
  const valMse = useMemo(() => polynomialMse(split.val, weights), [split.val, weights]);

  const l2NormW = useMemo(() => {
    let s = 0;
    for (let j = 1; j < weights.length; j++) s += weights[j] * weights[j];
    return Math.sqrt(s);
  }, [weights]);

  const l1NormW = useMemo(() => {
    let s = 0;
    for (let j = 1; j < weights.length; j++) s += Math.abs(weights[j]);
    return s;
  }, [weights]);

  useEffect(() => {
    store.setValues({
      deg: String(degree),
      lambda: lambda < 1e-3 ? lambda.toExponential(1).replace("-", "−") : fmt(lambda, 3),
      trainMse: fmt(trainMse, 3),
      valMse: fmt(valMse, 3),
      wL2: fmt(l2NormW, 2),
      wL1: fmt(l1NormW, 2),
    });
  }, [store, degree, lambda, trainMse, valMse, l2NormW, l1NormW]);

  // SVG world [-1.05, 1.05] x [-2.1, 2.1]
  const W = 520;
  const H = 400;
  const PAD_X = 40;
  const PAD_Y = 34;

  const sx = (x: number) => PAD_X + ((x + 1.05) / 2.1) * (W - 2 * PAD_X);
  const sy = (y: number) => H - PAD_Y - ((y + 2.1) / 4.2) * (H - 2 * PAD_Y);

  const trueCurvePath = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= 120; i++) {
      const x = -1.02 + (i / 120) * 2.04;
      pts.push(`${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(Math.sin(Math.PI * x)).toFixed(1)}`);
    }
    return pts.join(" ");
  }, []);

  const predCurvePath = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= 160; i++) {
      const x = -1.02 + (i / 160) * 2.04;
      const y = clamp(predictPolynomial(weights, x), -4.5, 4.5);
      pts.push(`${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`);
    }
    return pts.join(" ");
  }, [weights]);

  // Geometric inset parameters: radius t shrinks smoothly as logLam increases from -6 to +1
  const ballRadius = clamp(34 - ((logLam + 6) / 7) * 22, 10, 36);

  const fitStatus =
    degree <= 2 || logLam > 0.2
      ? { label: "Underfitting (Quá cứng nhắc)", color: AMBER }
      : valMse > 0.32
        ? { label: "Overfitting nặng (Dao động vọt biên)", color: CORAL }
        : { label: "Tổng quát hóa tốt (Mượt & Khớp)", color: GREEN };

  return (
    <LabShell
      title="Hồi quy Đa thức & Điều chuẩn Ridge / Hình học L₁–L₂"
      hint="Chấm đặc: Tập Train (10 mẫu) · Vòng tròn rỗng: Tập Validation (14 mẫu) · Nét đứt xanh lá: Hàm thật sin(πx)"
      toolbar={
        <>
          <LabButton
            onClick={() => {
              setDegree(9);
              setLogLam(-6);
            }}
          >
            ⚡ Bật Overfit (d=9, λ=10⁻⁶)
          </LabButton>
          <LabButton
            variant="primary"
            onClick={() => {
              setDegree(9);
              setLogLam(-1.7);
            }}
          >
            ✦ Thuần hóa bằng Ridge (λ≈0.02)
          </LabButton>
          <LabButton onClick={() => setSplit(generateSinSplit(Math.random))}>↻ Lấy mẫu mới</LabButton>
        </>
      }
      controls={
        <>
          <Slider
            label="Bậc đa thức"
            tex="d"
            tok="deg"
            value={degree}
            min={1}
            max={9}
            step={1}
            format={(v) => String(Math.round(v))}
            onChange={(v) => setDegree(Math.round(v))}
          />
          <Slider
            label="Cường độ điều chuẩn"
            tex="\log_{10}\lambda"
            tok="lambda"
            value={logLam}
            min={-6}
            max={1}
            step={0.1}
            format={(v) => `${v.toFixed(1)} (λ=${(10 ** v).toExponential(1).replace("-", "−")})`}
            onChange={setLogLam}
          />
          <div className="px-1 pt-1">
            <Toggle label="Hiện góc nhìn hình học L₁ vs L₂" checked={showGeom} onChange={setShowGeom} />
          </div>
          {showGeom && (
            <Segmented
              value={normKind}
              onChange={setNormKind}
              options={[
                { value: "l1", label: "Hình thoi L₁ (Lasso)" },
                { value: "l2", label: "Hình tròn L₂ (Ridge)" },
              ]}
            />
          )}
          <div className="rounded-xl border border-line bg-paper/70 px-3 py-2 text-[12px]">
            <span className="text-muted">Chẩn đoán: </span>
            <strong style={{ color: fitStatus.color }}>{fitStatus.label}</strong>
          </div>
        </>
      }
      stats={[
        { label: "Bậc đa thức d", value: String(degree), tok: "deg" },
        { label: "Train MSE (10 điểm đặc)", value: fmt(trainMse, 4), tok: "trainMse", color: ACCENT },
        {
          label: "Validation MSE (14 vòng rỗng)",
          value: fmt(valMse, 4),
          tok: "valMse",
          color: valMse > 0.35 ? CORAL : GREEN,
        },
        { label: "Chuẩn trọng số ‖w₁:d‖₂", value: fmt(l2NormW, 2), tok: "wL2", color: PURPLE },
        { label: "Chuẩn L₁ ‖w₁:d‖₁", value: fmt(l1NormW, 2), tok: "wL1", color: AMBER },
      ]}
    >
      <svg viewBox={`0 0 ${W} ${H}`} className="block w-full select-none">
        <defs>
          <clipPath id="ovf-clip">
            <rect x={PAD_X} y={PAD_Y} width={W - 2 * PAD_X} height={H - 2 * PAD_Y} />
          </clipPath>
        </defs>

        {/* Grid */}
        {[-1, -0.5, 0, 0.5, 1].map((xv) => (
          <g key={`gx-${xv}`}>
            <line
              x1={sx(xv)}
              y1={PAD_Y}
              x2={sx(xv)}
              y2={H - PAD_Y}
              stroke="var(--line)"
              strokeWidth={xv === 0 ? 1.3 : 0.7}
            />
            <text x={sx(xv)} y={H - PAD_Y + 15} textAnchor="middle" className="fill-muted font-mono text-[10px]">
              {xv}
            </text>
          </g>
        ))}
        {[-2, -1, 0, 1, 2].map((yv) => (
          <g key={`gy-${yv}`}>
            <line
              x1={PAD_X}
              y1={sy(yv)}
              x2={W - PAD_X}
              y2={sy(yv)}
              stroke="var(--line)"
              strokeWidth={yv === 0 ? 1.3 : 0.7}
            />
            <text x={PAD_X - 8} y={sy(yv) + 3} textAnchor="end" className="fill-muted font-mono text-[10px]">
              {yv}
            </text>
          </g>
        ))}

        <g clipPath="url(#ovf-clip)">
          {/* True ground-truth function sin(pi x) */}
          <path
            d={trueCurvePath}
            fill="none"
            stroke={GREEN}
            strokeWidth={1.8}
            strokeDasharray="6 4"
            opacity={0.85}
          />

          {/* Fitted Polynomial Ridge Curve */}
          <path
            d={predCurvePath}
            fill="none"
            stroke={valMse > 0.35 ? CORAL : ACCENT}
            strokeWidth={active === "wRidge" ? 4 : 2.8}
            strokeLinecap="round"
            strokeLinejoin="round"
          />

          {/* Validation points (hollow rings) */}
          {split.val.map((p, idx) => (
            <circle
              key={`val-${idx}`}
              cx={sx(p.x)}
              cy={sy(p.y)}
              r={5}
              fill="var(--surface)"
              stroke={CORAL}
              strokeWidth={2}
            />
          ))}

          {/* Train points (filled circles) */}
          {split.train.map((p, idx) => (
            <circle
              key={`tr-${idx}`}
              cx={sx(p.x)}
              cy={sy(p.y)}
              r={5.5}
              fill={INK}
              stroke="var(--surface)"
              strokeWidth={1.6}
            />
          ))}
        </g>

        {/* Legend top-left */}
        <g transform={`translate(${PAD_X + 8}, ${PAD_Y + 8})`}>
          <rect x={0} y={0} width={166} height={58} rx={10} fill="var(--surface)" stroke="var(--line)" opacity={0.93} />
          <circle cx={14} cy={15} r={4.5} fill={INK} />
          <text x={25} y={18.5} className="fill-ink-2 font-mono text-[9.5px]">
            Tập Train (chấm đặc)
          </text>
          <circle cx={14} cy={31} r={4.2} fill="var(--surface)" stroke={CORAL} strokeWidth={1.8} />
          <text x={25} y={34.5} className="fill-ink-2 font-mono text-[9.5px]">
            Tập Validation (rỗng)
          </text>
          <line x1={8} y1={47} x2={20} y2={47} stroke={GREEN} strokeWidth={1.8} strokeDasharray="4 3" />
          <text x={25} y={50} className="fill-ink-2 font-mono text-[9.5px]">
            Hàm thật sin(πx)
          </text>
        </g>

        {/* Geometric L1 Diamond vs L2 Ball Inset */}
        {showGeom && (
          <g transform={`translate(${W - PAD_X - 152}, ${H - PAD_Y - 142})`}>
            <rect
              x={0}
              y={0}
              width={146}
              height={136}
              rx={12}
              fill="var(--surface)"
              stroke="var(--line)"
              strokeWidth={1.2}
              opacity={0.96}
            />
            <text x={73} y={16} textAnchor="middle" className="fill-ink font-mono text-[9.5px] font-semibold">
              {normKind === "l1" ? "Hình thoi L₁ → w₁ = 0!" : "Hình cầu L₂ → w₁, w₂ ≠ 0"}
            </text>

            {/* Inset axes centered at (64, 84) */}
            <line x1={16} y1={84} x2={132} y2={84} stroke="var(--line)" strokeWidth={1.1} />
            <line x1={64} y1={26} x2={64} y2={126} stroke="var(--line)" strokeWidth={1.1} />
            <text x={130} y={94} textAnchor="end" className="fill-muted font-mono text-[8.5px]">
              w₁
            </text>
            <text x={54} y={34} className="fill-muted font-mono text-[8.5px]">
              w₂
            </text>

            {/* Constraint Region centered at origin (64, 84) */}
            {normKind === "l1" ? (
              <polygon
                points={`64,${84 - ballRadius} ${64 + ballRadius},84 64,${84 + ballRadius} ${64 - ballRadius},84`}
                fill={AMBER}
                fillOpacity={0.18}
                stroke={AMBER}
                strokeWidth={1.8}
              />
            ) : (
              <circle
                cx={64}
                cy={84}
                r={ballRadius}
                fill={PURPLE}
                fillOpacity={0.16}
                stroke={PURPLE}
                strokeWidth={1.8}
              />
            )}

            {/* Unconstrained OLS center at (102, 46) + tilted loss ellipses */}
            <circle cx={102} cy={46} r={3} fill={CORAL} />
            <text x={107} y={44} className="fill-muted font-mono text-[8px]">
              ŵ
            </text>
            <g transform="translate(102, 46) rotate(-28)">
              <ellipse cx={0} cy={0} rx={22} ry={11} fill="none" stroke={CORAL} strokeOpacity={0.45} strokeWidth={1} />
              <ellipse
                cx={0}
                cy={0}
                rx={Math.max(16, 56 - ballRadius * 0.72)}
                ry={Math.max(9, (56 - ballRadius * 0.72) * 0.52)}
                fill="none"
                stroke={CORAL}
                strokeWidth={1.3}
              />
            </g>

            {/* Contact / Tangent Optimum Point */}
            {normKind === "l1" ? (
              // Hits the top corner (w1 = 0, w2 = t) on the vertical axis!
              <g>
                <circle cx={64} cy={84 - ballRadius} r={4.5} fill={GREEN} stroke="var(--surface)" strokeWidth={1.5} />
                <text x={71} y={84 - ballRadius + 3} className="fill-ink font-mono text-[8.5px] font-semibold">
                  (0, w₂*)
                </text>
              </g>
            ) : (
              // Hits smooth arc at ~52 deg where both w1*, w2* != 0
              <g>
                <circle
                  cx={64 + ballRadius * 0.62}
                  cy={84 - ballRadius * 0.78}
                  r={4.5}
                  fill={GREEN}
                  stroke="var(--surface)"
                  strokeWidth={1.5}
                />
              </g>
            )}
          </g>
        )}
      </svg>
    </LabShell>
  );
}

/* ---------------- Tokens & Complete Lesson Data ---------------- */

const tokens: Record<string, TokenInfo> = {
  jRidge: {
    label: "Hàm mục tiêu Ridge J_Ridge(w)",
    desc: "Tổng của sai số khớp dữ liệu huấn luyện và hình phạt bình phương độ lớn trọng số.",
    live: "trainMse",
    color: CORAL,
  },
  lambda: {
    label: "Hệ số điều chuẩn λ ≥ 0",
    desc: "Cán cân điều khiển độ mượt: λ = 0 quay về hồi quy thường; λ lớn ép các trọng số co nhỏ về gần 0.",
    live: "lambda",
    color: PURPLE,
  },
  wL2: {
    label: "Chuẩn bình phương L₂: ‖w₁:d‖₂²",
    desc: "Tổng bình phương các trọng số w₁² + ... + w_d² (không tính hệ số tự do w₀).",
    live: "wL2",
    color: PURPLE,
  },
  I0: {
    label: "Ma trận đơn vị khuyết góc I₀",
    desc: "Ma trận đường chéo diag(0, 1, 1, ..., 1): số 0 ở vị trí đầu tiên đảm bảo hệ số chặn w₀ không bị phạt.",
    color: ACCENT,
  },
  wRidge: {
    label: "Nghiệm đóng Ridge w*_Ridge",
    desc: "Luôn tồn tại duy nhất với mọi λ > 0 kể cả khi số chiều d lớn hơn số mẫu N!",
    color: ACCENT,
  },
  wL1: {
    label: "Chuẩn L₁: ‖w₁:d‖₁",
    desc: "Tổng trị tuyệt đối |w₁| + ... + |w_d|; các đỉnh nhọn của mặt cầu L₁ tạo ra nghiệm thưa (nhiều w_j = 0).",
    live: "wL1",
    color: AMBER,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Hãy hình dung hai học sinh ôn thi từ 10 câu hỏi mẫu (có lẫn vài lỗi đánh máy nhỏ). Học sinh thứ nhất học thuộc
        lòng từng dấu chấm phẩy của 10 câu đó — làm lại đề cũ đạt <strong>10/10 tuyệt đối</strong>, nhưng gặp đề thi thật
        hơi đổi số là lúng túng hoàn toàn. Trong Chương Overfitting của <em>Machine Learning cơ bản</em>, hiện tượng mô
        hình khớp quá sát cả nhiễu ngẫu nhiên trên tập Train khiến lỗi kiểm thử bùng nổ được gọi là{" "}
        <strong>Quá khớp (Overfitting)</strong>.
      </P>
      <P>
        Khi mở rộng đặc trưng đa thức bậc cao <Tex>{"[1, x, x^2, \\dots, x^9]"}</Tex> trên 10 điểm dữ liệu, mô hình có đủ
        10 bậc tự do để uốn lượn đi xuyên qua từng điểm nhiễu — với cái giá là các trọng số <Tex>{"w_j"}</Tex> phình to
        lên hàng trăm, hàng nghìn và trái dấu nhau! Ý tưởng thiên tài của <strong>Regularization (Điều chuẩn)</strong> là
        giữ nguyên mô hình bậc cao nhưng cộng thêm một khoản <em>“thuế độ lớn trọng số”</em> vào hàm mất mát, buộc đường
        cong phải mượt mà tự nhiên.
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Dấu hiệu nhận diện: Validation Curve & Learning Curve",
      tex: "E_{\\text{train}} \\approx 0 \\;\\land\\; E_{\\text{val}} \\gg E_{\\text{train}} \\implies \\text{Overfitting}",
      body: "Khi tăng bậc mô hình d, lỗi Train luôn giảm đơn điệu, nhưng lỗi Validation giảm tới điểm ngọt rồi vọt lên chữ U. Nếu vẽ theo kích thước mẫu N (Learning Curve): Overfitting thể hiện ở khoảng hở lớn giữa hai đường nhưng sẽ khép lại khi thêm dữ liệu.",
    },
    {
      title: "Tại sao tuyệt đối KHÔNG điều chuẩn hệ số chặn w₀?",
      tex: "\\mathbf{I}_0 = \\operatorname{diag}(0, 1, 1, \\dots, 1) \\quad (\\text{không phạt } w_0^2)",
      body: "Giả sử ta đổi đơn vị nhiệt độ từ °C sang Kelvin (cộng thêm +273.15 vào mọi nhãn y). Đường dự đoán chỉ cần tịnh tiến thẳng đứng (tăng w₀ thêm 273.15) mà độ dốc không đổi! Nếu phạt λw₀², mô hình bị kéo tụt sai lệch về 0.",
    },
    {
      title: "Các kỹ thuật chống Overfitting trong Mạng Nơ-ron hiện đại",
      tex: "\\text{Weight Decay} \\;+\\; \\text{Dropout}(p) \\;+\\; \\text{Early Stopping} \\;+\\; \\text{Data Augmentation}",
      body: "Ngoài phạt L₂ (trong Deep Learning gọi là Weight Decay), người ta còn ngẫu nhiên tắt nơ-ron lúc học (Dropout — tương đương huấn luyện tổ hợp hàng mũ mạng con), dừng sớm ngay khi Val Loss bắt đầu nhích lên (Early Stopping) và làm giàu dữ liệu.",
    },
    {
      title: "Bản chất Xác suất Bayes: Ước lượng Hậu nghiệm Cực đại (MAP)",
      tex: "\\arg\\max_{\\mathbf{w}} \\big[\\ln p(\\mathbf{y}\\mid\\mathbf{X},\\mathbf{w}) + \\ln p(\\mathbf{w})\\big]",
      body: "Tối thiểu hóa MSE tương đương MLE. Nếu đặt niềm tin tiên nghiệm (prior) rằng trọng số phân phối chuẩn Gauss N(0, τ²) quanh 0, lấy −ln hậu nghiệm ta thu được chính xác Ridge Regression! Nếu đặt tiên nghiệm Laplace nhọn ở 0, ta thu được Lasso!",
    },
  ],
  formulas: [
    {
      title: "Hồi quy Ridge (L₂ Regularization / Tikhonov) & Nghiệm đóng",
      caption: "Cộng λI₀ vào đường chéo giúp ma trận luôn khả nghịch và kìm hãm hiện tượng trọng số phình đại",
      tex: "\\tok{jRidge}{J_{\\text{Ridge}}(\\mathbf{w})} = \\frac{1}{2}\\|\\mathbf{y} - \\bar{\\mathbf{X}}\\mathbf{w}\\|_2^2 + \\frac{\\tok{lambda}{\\lambda}}{2}\\tok{wL2}{\\|\\mathbf{w}_{1:d}\\|_2^2} \\;\\Longrightarrow\\; \\tok{wRidge}{\\mathbf{w}^*_{\\text{Ridge}}} = \\big(\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}} + \\tok{lambda}{\\lambda}\\tok{I0}{\\mathbf{I}_0}\\big)^{-1}\\bar{\\mathbf{X}}^T\\mathbf{y}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao cộng thêm <Tex>{"\\lambda \\mathbf{I}_0"}</Tex> (hoặc <Tex>{"\\lambda \\mathbf{I}"}</Tex>) lại biến
              một ma trận <Tex>{"\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}}"}</Tex> suy biến thành ma trận luôn khả nghịch?
            </>
          ),
          answer: (
            <>
              Mọi ma trận đối xứng <Tex>{"\\mathbf{A} = \\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}}"}</Tex> đều nửa xác định
              dương nên mọi trị riêng của nó thỏa mãn <Tex>{"\\sigma_j \\ge 0"}</Tex> (suy biến xảy ra khi có{" "}
              <Tex>{"\\sigma_j = 0"}</Tex>). Cộng <Tex>{"\\lambda \\mathbf{I}"}</Tex> với <Tex>{"\\lambda > 0"}</Tex> dịch
              toàn bộ các trị riêng lên thành <Tex>{"\\sigma_j + \\lambda \\ge \\lambda > 0"}</Tex> — định thức chắc chắn
              dương chặt và số điều kiện giảm mạnh, xóa sổ hoàn toàn lỗi chia cho 0!
            </>
          ),
        },
        {
          question: <>Tại sao trong Deep Learning, L₂ Regularization lại có tên gọi là “Weight Decay” (Suy giảm trọng số)?</>,
          answer: (
            <>
              Hãy lấy đạo hàm của <Tex>{"J_{\\text{Ridge}}"}</Tex> và viết bước cập nhật Gradient Descent:{" "}
              <Tex>{"\\mathbf{w}^{(t+1)} = \\mathbf{w}^{(t)} - \\eta(\\nabla J_0 + \\lambda \\mathbf{w}^{(t)}) = (1 - \\eta\\lambda)\\mathbf{w}^{(t)} - \\eta\\nabla J_0"}</Tex>.
              Trước mỗi bước đi theo dữ liệu, trọng số bị nhân với thừa số co <Tex>{"(1 - \\eta\\lambda) < 1"}</Tex> — tức
              là tự động “hao mòn” một tỉ lệ nhỏ về 0 sau mỗi vòng lặp!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Cứu nguy hệ phương trình suy biến khi số mẫu N nhỏ hơn số tham số!",
          scenario: (
            <>
              Chỉ có <strong>1 điểm dữ liệu duy nhất</strong> <Tex>{"(x_1 = 2,\\, y_1 = 6)"}</Tex> nhưng ta muốn khớp mô
              hình <Tex>{"\\hat{y} = w_0 + w_1 x"}</Tex> (2 ẩn!) với Ridge <Tex>{"\\lambda = 1"}</Tex> (không phạt{" "}
              <Tex>{"w_0"}</Tex>? Lưu ý với 1 điểm, nếu <Tex>{"w_0"}</Tex> tự do thì <Tex>{"w_1^*"}</Tex> bằng bao nhiêu?).
            </>
          ),
          steps: [
            <>Hàm mục tiêu: <Tex>{"J(w_0, w_1) = \\frac{1}{2}(w_0 + 2w_1 - 6)^2 + \\frac{1}{2}(1)w_1^2"}</Tex>.</>,
            <>Đạo hàm theo <Tex>{"w_0"}</Tex>: <Tex>{"w_0 + 2w_1 - 6 = 0"}</Tex>. Thay vào đạo hàm theo <Tex>{"w_1"}</Tex>: <Tex>{"2(w_0 + 2w_1 - 6) + w_1 = 0 \\implies w_1^* = 0"}</Tex> và <Tex>{"w_0^* = 6"}</Tex>!</>,
            <>Trong khi OLS thường có vô số đường thẳng đi qua <Tex>{"(2, 6)"}</Tex> với độ dốc tùy ý <Tex>{"(-\\infty, +\\infty)"}</Tex>, Ridge chọn đúng đường phẳng đơn giản nhất <Tex>{"\\hat{y} = 6"}</Tex> (<Tex>{"w_1^* = 0"}</Tex>).</>,
          ],
          result: (
            <>
              Nghiệm duy nhất là <Tex>{"w_0^* = 6,\\; w_1^* = 0"}</Tex> — minh chứng nguyên lý Dao cạo Occam (chọn hàm có
              độ dốc nhỏ nhất khớp dữ liệu).
            </>
          ),
        },
        {
          title: "Tính độ co (Shrinkage factor) của Ridge trên đặc trưng trực chuẩn",
          scenario: (
            <>
              Giả sử cột đặc trưng đã chuẩn hóa sao cho <Tex>{"\\mathbf{x}^T\\mathbf{x} = 10"}</Tex> và tích với nhãn{" "}
              <Tex>{"\\mathbf{x}^T\\mathbf{y} = 30"}</Tex>. So sánh trọng số OLS (<Tex>{"\\lambda = 0"}</Tex>) với trọng số
              Ridge tại <Tex>{"\\lambda = 5"}</Tex> và <Tex>{"\\lambda = 20"}</Tex>.
            </>
          ),
          steps: [
            <>Khi <Tex>{"\\lambda = 0"}</Tex>: <Tex>{"w^*_{\\text{OLS}} = \\frac{30}{10} = 3.0"}</Tex>.</>,
            <>Khi <Tex>{"\\lambda = 5"}</Tex>: <Tex>{"w^*_{\\text{Ridge}} = \\frac{30}{10 + 5} = 2.0"}</Tex>.</>,
            <>Khi <Tex>{"\\lambda = 20"}</Tex>: <Tex>{"w^*_{\\text{Ridge}} = \\frac{30}{10 + 20} = 1.0"}</Tex> (tiệm cận về 0 nhưng không bao giờ chạm đúng 0 với <Tex>{"\\lambda"}</Tex> hữu hạn).</>,
          ],
          result: (
            <>
              Ridge co trọng số theo tỉ lệ trơn <Tex>{"\\frac{10}{10 + \\lambda}"}</Tex>: từ <strong>3.0 → 2.0 → 1.0</strong>.
            </>
          ),
        },
      ],
    },
    {
      title: "Hồi quy Lasso (L₁ Regularization) & Lựa chọn Đặc trưng Tự động",
      caption: "Bật khung hình học L₁ vs L₂ góc dưới phải của Lab để thấy vì sao đỉnh nhọn hình thoi sinh ra số 0 tuyệt đối!",
      tex: "J_{\\text{Lasso}}(\\mathbf{w}) = \\frac{1}{2}\\|\\mathbf{y} - \\bar{\\mathbf{X}}\\mathbf{w}\\|_2^2 + \\tok{lambda}{\\lambda}\\tok{wL1}{\\|\\mathbf{w}_{1:d}\\|_1}, \\qquad \\tok{wL1}{\\|\\mathbf{w}_{1:d}\\|_1} = \\sum_{j=1}^d |w_j|",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao phạt <Tex>{"L_1"}</Tex> (<Tex>{"|w_j|"}</Tex>) lại đẩy hàng loạt trọng số dư thừa về{" "}
              <strong>đúng bằng 0</strong>, trong khi phạt <Tex>{"L_2"}</Tex> (<Tex>{"w_j^2"}</Tex>) chỉ làm chúng nhỏ đi
              như <Tex>{"0.0012"}</Tex>?
            </>
          ),
          answer: (
            <>
              Có 2 cách hiểu tuyệt đẹp: <strong>(1) Hình học:</strong> Miền ràng buộc <Tex>{"|w_1| + |w_2| \\le t"}</Tex>{" "}
              là hình thoi có các <em>đỉnh nhọn nằm đúng trên các trục tọa độ</em> (nơi <Tex>{"w_1 = 0"}</Tex> hoặc{" "}
              <Tex>{"w_2 = 0"}</Tex>); khi mặt đồng mức elip phình ra, xác suất chạm trúng góc nhọn rất cao!{" "}
              <strong>(2) Giải tích (Lực kéo):</strong> Đạo hàm của <Tex>{"\\frac{1}{2}w^2"}</Tex> là <Tex>{"w"}</Tex> — khi{" "}
              <Tex>{"w = 0.01"}</Tex> lực kéo về 0 yếu dần thành <Tex>{"0.01"}</Tex>. Trái lại, đạo hàm của{" "}
              <Tex>{"|w|"}</Tex> là <Tex>{"\\operatorname{sign}(w) = \\pm 1"}</Tex> — <strong>lực kéo hằng số không hề suy
              giảm</strong> cho tới khi đè bẹp <Tex>{"w"}</Tex> về đúng số 0!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Toán tử Ngưỡng mềm (Soft-Thresholding) của Lasso 1 biến",
          scenario: (
            <>
              Xét hàm 1 biến <Tex>{"g(w) = \\frac{1}{2}(w - w_{\\text{OLS}})^2 + \\lambda |w|"}</Tex> với{" "}
              <Tex>{"\\lambda = 1.5"}</Tex>. Tìm nghiệm tối ưu <Tex>{"w^*"}</Tex> trong hai trường hợp:{" "}
              <Tex>{"w_{\\text{OLS}} = 4.0"}</Tex> và <Tex>{"w_{\\text{OLS}} = 1.1"}</Tex>.
            </>
          ),
          steps: [
            <>Công thức Soft-Thresholding (từ đạo hàm dưới subgradient): <Tex>{"w^* = \\operatorname{sign}(w_{\\text{OLS}})\\max(|w_{\\text{OLS}}| - \\lambda,\\, 0)"}</Tex>.</>,
            <>Với <Tex>{"w_{\\text{OLS}} = 4.0 > 1.5"}</Tex>: <Tex>{"w^* = +(4.0 - 1.5) = 2.5"}</Tex>.</>,
            <>Với <Tex>{"w_{\\text{OLS}} = 1.1 \\le 1.5"}</Tex>: lực kéo <Tex>{"\\lambda = 1.5"}</Tex> thắng hoàn toàn độ dốc dữ liệu <Tex>{"\\implies w^* = 0"}</Tex> tuyệt đối!</>,
          ],
          result: (
            <>
              Đặc trưng mạnh bị gọt đi <Tex>{"\\lambda"}</Tex> còn <strong>2.5</strong>, còn đặc trưng yếu (<Tex>{"|w_{\\text{OLS}}| \\le \\lambda"}</Tex>) bị <strong>cắt bỏ thẳng về 0</strong>!
            </>
          ),
        },
        {
          title: "Kết hợp cả hai trong Elastic Net",
          scenario: (
            <>
              Trong bài toán di truyền học có <Tex>{"d = 20{,}000"}</Tex> gen nhưng chỉ <Tex>{"N = 150"}</Tex> bệnh nhân,
              nhiều gen tương quan chặt theo nhóm. Tại sao người ta dùng <strong>Elastic Net</strong>{" "}
              <Tex>{"\\lambda_1 \\|\\mathbf{w}\\|_1 + \\frac{\\lambda_2}{2}\\|\\mathbf{w}\\|_2^2"}</Tex> thay vì Lasso thuần?
            </>
          ),
          steps: [
            <>Khi <Tex>{"d > N"}</Tex>, Lasso thuần chọn tối đa <Tex>{"N = 150"}</Tex> đặc trưng khác 0 và nếu 2 gen tương quan mạnh, Lasso chọn ngẫu nhiên 1 gen rồi vứt gen kia.</>,
            <>Thành phần <Tex>{"\\|\\mathbf{w}\\|_2^2"}</Tex> làm bo tròn nhẹ các cạnh hình thoi (lồi chặt), giúp chọn trọn cả nhóm gen liên quan (grouping effect), trong khi các góc nhọn từ <Tex>{"\\|\\mathbf{w}\\|_1"}</Tex> vẫn giữ nguyên để loại bỏ hàng vạn gen nhiễu!</>,
          ],
          result: (
            <>
              <strong>Elastic Net</strong> thừa hưởng đồng thời khả năng <em>chọn lọc thưa</em> của Lasso và{" "}
              <em>ổn định nhóm đa cộng tuyến</em> của Ridge.
            </>
          ),
        },
      ],
    },
  ],
  lab: <OverfittingLab />,
  experiments: [
    <>Bấm nút <strong>⚡ Bật Overfit (d=9, λ=10⁻⁶)</strong>: đường cong đa thức bậc 9 uốn lượn dữ dội xuyên qua đủ 10 chấm đặc (<em>Train MSE ≈ 0.000</em>) nhưng vọt biên làm <em>Validation MSE</em> nổ lớn!</>,
    <>Giữ nguyên <Tex>{"d = 9"}</Tex>, kéo từ từ thanh <Tex>{"\\log_{10}\\lambda"}</Tex> sang phải tới khoảng <Tex>{"-1.7"}</Tex>: chuẩn trọng số <Tex>{"\\|\\mathbf{w}\\|_2"}</Tex> sụt mạnh, đường cong tự động duỗi mượt ôm sát đường đứt nét <Tex>{"\\sin(\\pi x)"}</Tex> dù vẫn là đa thức bậc 9!</>,
    <>Tiếp tục kéo <Tex>{"\\log_{10}\\lambda"}</Tex> lên cực đại <Tex>{"+1.0"}</Tex> (<Tex>{"\\lambda = 10"}</Tex>): hình phạt quá nặng ép mọi <Tex>{"w_1, \\dots, w_9 \\approx 0"}</Tex>, đường dự đoán bẹp thành đường ngang trung bình <Tex>{"\\bar{y}"}</Tex> (<strong>Underfitting</strong>).</>,
    <>Quan sát ô <strong>Hình học L₁ vs L₂</strong> góc dưới phải khi kéo <Tex>{"\\log_{10}\\lambda"}</Tex>: chuyển qua lại giữa <em>Hình thoi L₁</em> và <em>Hình tròn L₂</em> để thấy đỉnh nhọn hình thoi ép điểm tiếp xúc nằm ngay trên trục <Tex>{"w_1 = 0"}</Tex>!</>,
  ],
  applications: [
    {
      field: "Huấn luyện LLM (GPT / Llama / Gemini)",
      title: "Bộ tối ưu AdamW (Decoupled Weight Decay)",
      formulaLink: "\\boldsymbol{\\theta}_{t+1} = (1 - \\eta\\lambda)\\boldsymbol{\\theta}_t - \\eta \\cdot \\text{AdamStep}(g_t)",
      description: "Mọi mô hình ngôn ngữ tỷ tham số hiện nay đều dùng AdamW — tách riêng bước suy giảm trọng số L₂ (Weight Decay λ ≈ 0.01–0.1) khỏi bộ chia thích nghi của Adam để ngăn trọng số bùng nổ và giúp tổng quát hóa vượt trội.",
    },
    {
      field: "Xử lý Tín hiệu & Ảnh Y khoa (MRI)",
      title: "Nén cảm biến (Compressed Sensing) bằng chuẩn L₁",
      formulaLink: "\\min_{\\mathbf{s}} \\frac{1}{2}\\|\\mathbf{y} - \\boldsymbol{\\Phi}\\mathbf{s}\\|_2^2 + \\lambda\\|\\mathbf{s}\\|_1",
      description: "Nhờ tính thưa của điều chuẩn L₁ (Lasso), máy chụp cộng hưởng từ MRI hiện đại có thể khôi phục ảnh sắc nét chỉ từ 20–30% số phép đo tần số, rút ngắn thời gian bệnh nhân phải nằm bất động trong lồng chụp gấp 4 lần!",
    },
    {
      field: "Tài chính Định lượng & Rủi ro Tín dụng",
      title: "Lọc biến tự động bằng Lasso & Ridge Danh mục Đầu tư",
      formulaLink: "\\hat{\\boldsymbol{\\Sigma}}_{\\text{shrunk}} = \\hat{\\boldsymbol{\\Sigma}} + \\lambda\\mathbf{I}",
      description: "Khi xây dựng danh mục hàng trăm cổ phiếu trên chuỗi thời gian ngắn, ma trận hiệp phương sai mẫu bị suy biến nặng; kỹ thuật Ledoit–Wolf Shrinkage (tương đương Ridge) giúp ổn định tỷ trọng danh mục tối ưu Markowitz.",
    },
  ],
  exercises: [
    {
      title: "Chứng minh Ridge Regression tương đương ước lượng MAP với tiên nghiệm Gauss",
      kind: "Bản chất & Chứng minh",
      formulaTex: "p(\\mathbf{w}) = \\prod_{j=1}^d \\mathcal{N}(w_j;\\, 0, \\tau^2)",
      sourceNote: "Liên hệ Xác suất – Tối ưu trong MLCB",
      problem: (
        <>
          Giả sử nhãn sinh bởi <Tex>{"y_i = \\mathbf{x}_i^T\\mathbf{w} + \\varepsilon_i"}</Tex> với nhiễu độc lập{" "}
          <Tex>{"\\varepsilon_i \\sim \\mathcal{N}(0, \\sigma^2)"}</Tex>, và ta đặt phân phối tiên nghiệm (prior) độc lập{" "}
          <Tex>{"w_j \\sim \\mathcal{N}(0, \\tau^2)"}</Tex>. Chứng minh bài toán cực đại hóa xác suất hậu nghiệm{" "}
          <Tex>{"\\arg\\max_{\\mathbf{w}} p(\\mathbf{w} \\mid \\mathbf{X}, \\mathbf{y})"}</Tex> trùng khít với Ridge
          Regression và tìm công thức của <Tex>{"\\lambda"}</Tex> theo <Tex>{"\\sigma^2, \\tau^2"}</Tex>!
        </>
      ),
      hint: <>Dùng định lý Bayes <Tex>{"\\ln p(\\mathbf{w}\\mid\\mathbf{X},\\mathbf{y}) = \\ln p(\\mathbf{y}\\mid\\mathbf{X},\\mathbf{w}) + \\ln p(\\mathbf{w}) + \\text{const}"}</Tex>.</>,
      solutionSteps: [
        <>Hàm hợp lý log (log-likelihood): <Tex>{"\\ln p(\\mathbf{y}\\mid\\mathbf{X},\\mathbf{w}) = -\\frac{1}{2\\sigma^2}\\sum_{i=1}^N (y_i - \\mathbf{x}_i^T\\mathbf{w})^2 + C_1"}</Tex>.</>,
        <>Tiên nghiệm log (log-prior): <Tex>{"\\ln p(\\mathbf{w}) = -\\frac{1}{2\\tau^2}\\sum_{j=1}^d w_j^2 + C_2"}</Tex>.</>,
        <>Đổi dấu từ cực đại hóa sang cực tiểu hóa và nhân hai vế với hằng số dương <Tex>{"\\sigma^2"}</Tex>: <Tex>{"\\min_{\\mathbf{w}} \\left[\\frac{1}{2}\\|\\mathbf{y} - \\mathbf{X}\\mathbf{w}\\|_2^2 + \\frac{\\sigma^2}{2\\tau^2}\\|\\mathbf{w}\\|_2^2\\right]"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          Bài toán MAP trùng khít hoàn toàn với Ridge Regression với hệ số điều chuẩn{" "}
          <Tex>{"\\lambda = \\frac{\\sigma^2}{\\tau^2}"}</Tex> (nhiễu dữ liệu <Tex>{"\\sigma^2"}</Tex> càng lớn hoặc niềm
          tin trọng số gần 0 có <Tex>{"\\tau^2"}</Tex> càng hẹp thì <Tex>{"\\lambda"}</Tex> càng lớn!).
        </>
      ),
    },
    {
      title: "Giải tay nghiệm Ridge Regression cho hệ 2 biến bị đa cộng tuyến hoàn hảo",
      kind: "Tính toán",
      formulaTex: "(\\mathbf{X}^T\\mathbf{X} + \\lambda\\mathbf{I})\\mathbf{w} = \\mathbf{X}^T\\mathbf{y}",
      sourceNote: "Kiểm chứng sức mạnh khử suy biến của Ridge",
      problem: (
        <>
          Cho 2 mẫu có 2 đặc trưng giống hệt nhau (<Tex>{"x_1 = x_2"}</Tex>):{" "}
          <Tex>{"\\mathbf{X} = \\begin{bmatrix} 1 & 1 \\\\ 2 & 2 \\end{bmatrix},\\; \\mathbf{y} = \\begin{bmatrix} 2 \\\\ 4 \\end{bmatrix}"}</Tex>{" "}
          (không dùng <Tex>{"w_0"}</Tex>). (a) Chỉ ra <Tex>{"\\mathbf{X}^T\\mathbf{X}"}</Tex> không khả nghịch. (b) Tính
          nghiệm đóng Ridge khi <Tex>{"\\lambda = 5"}</Tex>.
        </>
      ),
      hint: <>Tính <Tex>{"\\mathbf{X}^T\\mathbf{X} = \\begin{bmatrix} 5 & 5 \\\\ 5 & 5 \\end{bmatrix}"}</Tex>, sau đó cộng <Tex>{"5\\mathbf{I}"}</Tex> vào đường chéo.</>,
      solutionSteps: [
        <>(a) Ta có <Tex>{"\\mathbf{X}^T\\mathbf{X} = \\begin{bmatrix} 5 & 5 \\\\ 5 & 5 \\end{bmatrix}"}</Tex> có <Tex>{"\\det = 25 - 25 = 0"}</Tex> (vì <Tex>{"w_1 + w_2 = 2"}</Tex> có vô số nghiệm như <Tex>{"(1002, -1000)"}</Tex>).</>,
        <>(b) Với <Tex>{"\\lambda = 5"}</Tex>: <Tex>{"\\mathbf{A} = \\mathbf{X}^T\\mathbf{X} + 5\\mathbf{I} = \\begin{bmatrix} 10 & 5 \\\\ 5 & 10 \\end{bmatrix}"}</Tex>, định thức <Tex>{"\\det(\\mathbf{A}) = 100 - 25 = 75 > 0"}</Tex>!</>,
        <>Tính <Tex>{"\\mathbf{X}^T\\mathbf{y} = \\begin{bmatrix} 1\\cdot 2 + 2\\cdot 4 \\\\ 1\\cdot 2 + 2\\cdot 4 \\end{bmatrix} = \\begin{bmatrix} 10 \\\\ 10 \\end{bmatrix}"}</Tex>.</>,
        <>Giải hệ đối xứng <Tex>{"10 w_1 + 5 w_2 = 10,\\; 5 w_1 + 10 w_2 = 10 \\implies 15 w_1 = 15 \\implies w_1^* = w_2^* = \\frac{2}{3}"}</Tex>.</>,
      ],
      finalAnswer: (
        <>
          Ridge chia đều trọng số một cách đối xứng và ổn định: <Tex>{"\\mathbf{w}^* = [2/3,\\; 2/3]^T"}</Tex> (không bao
          giờ vọt lên <Tex>{"\\pm 1000"}</Tex>).
        </>
      ),
    },
    {
      title: "Bẫy thực hành: Tinh chỉnh λ trực tiếp trên tập Test & Quên tắt Dropout khi suy luận",
      kind: "Thực hành & Bẫy thường gặp",
      sourceNote: "Hai lỗi phổ biến khi triển khai Regularization",
      problem: (
        <>
          (1) Một kỹ sư thử 50 giá trị <Tex>{"\\lambda \\in [10^{-6}, 10^2]"}</Tex>, chọn giá trị <Tex>{"\\lambda"}</Tex>{" "}
          cho lỗi nhỏ nhất trên tập Test rồi công bố đó là sai số thực tế của hệ thống. Có vấn đề gì không? (2) Khi đưa mô
          hình có phạt Ridge/Lasso đi dự đoán trên dữ liệu khách hàng thật, ta có cộng số hạng <Tex>{"\\lambda\\|\\mathbf{w}\\|"}</Tex>{" "}
          vào công thức dự đoán <Tex>{"\\hat{y}"}</Tex> không?
        </>
      ),
      hint: <>Phân biệt rõ hàm mục tiêu lúc huấn luyện <Tex>{"J_{\\text{Ridge}}(\\mathbf{w})"}</Tex> với hàm dự đoán <Tex>{"\\hat{y} = \\bar{\\mathbf{x}}^T\\mathbf{w}^*"}</Tex> và thước đo MSE đánh giá.</>,
      solutionSteps: [
        <>(1) Thử 50 giá trị <Tex>{"\\lambda"}</Tex> trên tập Test chính là <strong>Overfitting lên tập Test</strong>! Bắt buộc phải chọn <Tex>{"\\lambda"}</Tex> trên tập Validation (hoặc K-Fold CV), sau đó mới kiểm tra đúng 1 lần trên tập Test.</>,
        <>(2) <strong>Hoàn toàn KHÔNG!</strong> Số hạng <Tex>{"\\frac{\\lambda}{2}\\|\\mathbf{w}\\|_2^2"}</Tex> chỉ tồn tại trong lúc tìm <Tex>{"\\mathbf{w}^*"}</Tex>. Khi đã chốt được <Tex>{"\\mathbf{w}^*"}</Tex>, lúc dự đoán ta chỉ tính <Tex>{"\\hat{y} = \\bar{\\mathbf{x}}^T\\mathbf{w}^*"}</Tex>, và khi đo MSE trên tập Val/Test ta cũng chỉ tính sai số dự đoán thuần túy <Tex>{"\\frac{1}{N}\\sum(y_i - \\hat{y}_i)^2"}</Tex> để so sánh công bằng giữa các <Tex>{"\\lambda"}</Tex> khác nhau!</>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\lambda"}</Tex> phải được chọn trên <strong>tập Validation</strong>; và thành phần phạt điều chuẩn{" "}
          <strong>chỉ tham gia vào hàm mất mát huấn luyện</strong>, tuyệt đối không cộng vào dự đoán hay chỉ số đánh giá
          MSE kiểm thử.
        </>
      ),
    },
  ],
  takeaways: [
    <>Overfitting xảy ra khi mô hình quá dư thừa bậc tự do so với lượng dữ liệu, học thuộc cả nhiễu ngẫu nhiên khiến lỗi Train cực thấp nhưng lỗi Validation/Test rất cao.</>,
    <>Ridge (<Tex>{"L_2"}</Tex>) thêm <Tex>{"\\frac{\\lambda}{2}\\|\\mathbf{w}_{1:d}\\|_2^2"}</Tex> (không phạt <Tex>{"w_0"}</Tex>), cho nghiệm đóng trơn <Tex>{"(\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}} + \\lambda\\mathbf{I}_0)^{-1}\\bar{\\mathbf{X}}^T\\mathbf{y}"}</Tex> luôn khả nghịch.</>,
    <>Lasso (<Tex>{"L_1"}</Tex>) thêm <Tex>{"\\lambda\\|\\mathbf{w}_{1:d}\\|_1"}</Tex>; nhờ các đỉnh nhọn của hình thoi <Tex>{"L_1"}</Tex> trên trục tọa độ, nó tự động triệt tiêu các đặc trưng vô ích về đúng số 0.</>,
    <>Luôn chuẩn hóa Z-score các đặc trưng trước khi áp dụng Ridge/Lasso và chọn <Tex>{"\\lambda"}</Tex> thông qua tập Validation hoặc Cross-Validation.</>,
  ],
};

export default function OverfittingLesson() {
  return <CompleteLesson data={data} />;
}
