"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Slider, Toggle } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import { fitPCA2D, projectPCA2D, type Point2D } from "@/lib/ml/g4";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";

type LabeledPt = Point2D & { id: number };

const VB = 420;
const PAD = 34;
const SCALE = (VB - 2 * PAD) / 10; // data range [-5, +5]
const sx = (x: number) => VB / 2 + x * SCALE;
const sy = (y: number) => VB / 2 - y * SCALE;

function generateCloud(seed: number, spread = 0.55, n = 18): LabeledPt[] {
  const rand = mulberry32(seed);
  const angle = (34 * Math.PI) / 180;
  const ca = Math.cos(angle);
  const sa = Math.sin(angle);

  return Array.from({ length: n }, (_, id) => {
    // Box-Muller-like sum of uniforms for clean deterministic Gaussian-like cloud
    const u = (rand() + rand() + rand() - 1.5) * 2.55;
    const v = (rand() + rand() - 1.0) * spread * 2.1;
    const x = clamp(0.3 + u * ca - v * sa, -4.6, 4.6);
    const y = clamp(0.2 + u * sa + v * ca, -4.6, 4.6);
    return { id, x, y };
  });
}

/* ---------------- Interactive Lab ---------------- */

function PcaLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [spread, setSpread] = useState<number>(0.55);
  const [points, setPoints] = useState<LabeledPt[]>(() => generateCloud(27, 0.55, 18));
  const [phiDeg, setPhiDeg] = useState<number>(8);
  const [showGhostPC1, setShowGhostPC1] = useState<boolean>(true);
  const nextId = useRef<number>(200);
  const seedRef = useRef<number>(27);
  const svgRef = useRef<SVGSVGElement>(null);

  const model = useMemo(() => fitPCA2D(points), [points]);
  const phiRad = (phiDeg * Math.PI) / 180;
  const proj = useMemo(() => projectPCA2D(points, phiRad, model), [points, phiRad, model]);

  const pc1Deg = (model.pc1AngleRad * 180) / Math.PI;

  useEffect(() => {
    store.setValues({
      N: String(points.length),
      xbar: `(${fmt(model.mean.x, 2)}, ${fmt(model.mean.y, 2)})`,
      S: `[${fmt(model.S[0][0], 2)}, ${fmt(model.S[0][1], 2)}; ${fmt(model.S[1][0], 2)}, ${fmt(model.S[1][1], 2)}]`,
      u1: `[${fmt(model.u1.x, 2)}, ${fmt(model.u1.y, 2)}] (${pc1Deg.toFixed(1)}°)`,
      lam1: fmt(model.eigenvalues[0], 3),
      var: fmt(proj.projectedVariance, 3),
      mse: fmt(proj.reconstructionMSE, 3),
      trS: fmt(model.totalVariance, 3),
      rk: `${(proj.varianceRatio * 100).toFixed(1)}% (tối đa ${(model.pc1Ratio * 100).toFixed(1)}%)`,
    });
  }, [store, points.length, model, proj, pc1Deg]);

  const onSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const t = e.target as Element;
    const ptId = t.getAttribute("data-pid");
    if (ptId !== null) {
      const numId = Number(ptId);
      setPoints((prev) => (prev.length > 2 ? prev.filter((p) => p.id !== numId) : prev));
      return;
    }
    const r = svgRef.current!.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * VB;
    const py = ((e.clientY - r.top) / r.height) * VB;
    if (px < PAD || px > VB - PAD || py < PAD || py > VB - PAD) return;
    const x = clamp((px - VB / 2) / SCALE, -4.8, 4.8);
    const y = clamp((VB / 2 - py) / SCALE, -4.8, 4.8);
    const id = nextId.current++;
    setPoints((prev) => [...prev, { id, x, y }]);
  };

  const regenerate = (nextSpread: number, newSeed?: number) => {
    const s = newSeed ?? seedRef.current;
    seedRef.current = s;
    setSpread(nextSpread);
    const fresh = generateCloud(s, nextSpread, 18);
    setPoints(fresh.map((p) => ({ ...p, id: nextId.current++ })));
  };

  const hiAxis = active === "u1" || active === "var";
  const hiErr = active === "mse";
  const hiMean = active === "xbar" || active === "Xhat";

  const varPct = model.totalVariance > 1e-12 ? (proj.projectedVariance / model.totalVariance) * 100 : 50;
  const msePct = 100 - varPct;

  const axisHalfLen = 6.2;

  return (
    <LabShell
      title="Chiếu trực giao 2D → 1D & Định lý Pythagoras trong PCA"
      hint="Kéo góc φ hoặc bấm ✦ Nhảy tới PC1 · Click khoảng trống: thêm điểm · Click vào điểm: xóa"
      toolbar={
        <>
          <LabButton variant="primary" onClick={() => setPhiDeg(Number(pc1Deg.toFixed(1)))}>
            ✦ Nhảy tới PC1 ({pc1Deg.toFixed(1)}°)
          </LabButton>
          <LabButton
            onClick={() => {
              const pc2 = (pc1Deg + 90) % 180;
              setPhiDeg(Number(pc2.toFixed(1)));
            }}
          >
            ⊥ Xoay tới PC2
          </LabButton>
          <LabButton onClick={() => regenerate(spread, seedRef.current + 13)}>↻ Đám mây mới</LabButton>
        </>
      }
      controls={
        <>
          <Slider
            label="Góc trục chiếu"
            tex="\phi"
            tok="u1"
            value={phiDeg}
            min={0}
            max={180}
            step={0.5}
            format={(v) => `${v.toFixed(1)}°`}
            onChange={setPhiDeg}
          />
          <Slider
            label="Độ phân tán vuông góc"
            value={spread}
            min={0.12}
            max={1.35}
            step={0.03}
            format={(v) => v.toFixed(2)}
            onChange={(v) => regenerate(v)}
          />
          <div className="px-1 pt-0.5">
            <Toggle
              label="Hiện trục tối ưu PC1 (nét đứt xanh)"
              checked={showGhostPC1}
              onChange={setShowGhostPC1}
            />
          </div>

          {/* Conservation Bar: Var + MSE = tr(S) */}
          <div className="rounded-xl border border-line bg-paper/75 p-3 text-[12px]">
            <div className="mb-1.5 flex items-center justify-between font-mono text-[11px]">
              <span className="text-green">Phương sai {fmt(proj.projectedVariance, 2)}</span>
              <span className="text-coral">MSE {fmt(proj.reconstructionMSE, 2)}</span>
            </div>
            <div className="flex h-2.5 overflow-hidden rounded-full bg-line">
              <div
                className="h-full transition-all duration-150"
                style={{ width: `${varPct}%`, background: GREEN }}
              />
              <div
                className="h-full transition-all duration-150"
                style={{ width: `${msePct}%`, background: CORAL }}
              />
            </div>
            <div className="mt-1.5 text-center font-mono text-[11px] text-ink-2">
              Tổng bảo toàn = <strong className="text-ink">tr(S) = {fmt(model.totalVariance, 3)}</strong>
            </div>
          </div>
        </>
      }
      stats={[
        { label: "Số điểm N", value: String(points.length), tok: "N" },
        {
          label: "Phương sai giữ lại uᵀSu",
          value: `${fmt(proj.projectedVariance, 3)} (${varPct.toFixed(1)}%)`,
          tok: "var",
          color: GREEN,
        },
        {
          label: "Sai số tái tạo MSE",
          value: fmt(proj.reconstructionMSE, 3),
          tok: "mse",
          color: CORAL,
        },
        {
          label: "Tổng phương sai tr(S)",
          value: fmt(model.totalVariance, 3),
          tok: "trS",
          color: PURPLE,
        },
        {
          label: "Trị riêng (λ₁, λ₂)",
          value: `(${fmt(model.eigenvalues[0], 2)}, ${fmt(model.eigenvalues[1], 2)})`,
          tok: "lam1",
          color: AMBER,
        },
      ]}
    >
      <svg
        ref={svgRef}
        viewBox={`0 0 ${VB} ${VB}`}
        onClick={onSvgClick}
        className="block aspect-square w-full cursor-crosshair select-none"
      >
        <defs>
          <clipPath id="pca-clip">
            <rect x={PAD} y={PAD} width={VB - 2 * PAD} height={VB - 2 * PAD} />
          </clipPath>
        </defs>

        {/* Coordinate grid */}
        {[-4, -2, 0, 2, 4].map((tick) => (
          <g key={tick}>
            <line
              x1={sx(tick)}
              y1={PAD}
              x2={sx(tick)}
              y2={VB - PAD}
              stroke="var(--line)"
              strokeWidth={tick === 0 ? 1.3 : 0.7}
            />
            <line
              x1={PAD}
              y1={sy(tick)}
              x2={VB - PAD}
              y2={sy(tick)}
              stroke="var(--line)"
              strokeWidth={tick === 0 ? 1.3 : 0.7}
            />
            {tick !== 0 && (
              <>
                <text x={sx(tick)} y={VB / 2 + 13} textAnchor="middle" className="fill-muted font-mono text-[9.5px]">
                  {tick}
                </text>
                <text x={VB / 2 - 8} y={sy(tick) + 3} textAnchor="end" className="fill-muted font-mono text-[9.5px]">
                  {tick}
                </text>
              </>
            )}
          </g>
        ))}

        <g clipPath="url(#pca-clip)">
          {/* Ghost PC1 line */}
          {showGhostPC1 && (
            <line
              x1={sx(model.mean.x - axisHalfLen * model.u1.x)}
              y1={sy(model.mean.y - axisHalfLen * model.u1.y)}
              x2={sx(model.mean.x + axisHalfLen * model.u1.x)}
              y2={sy(model.mean.y + axisHalfLen * model.u1.y)}
              stroke="var(--green)"
              strokeWidth={1.6}
              strokeDasharray="6 5"
              opacity={0.75}
            />
          )}

          {/* Active axis u(φ) passing through mean */}
          <line
            x1={sx(model.mean.x - axisHalfLen * proj.u.x)}
            y1={sy(model.mean.y - axisHalfLen * proj.u.y)}
            x2={sx(model.mean.x + axisHalfLen * proj.u.x)}
            y2={sy(model.mean.y + axisHalfLen * proj.u.y)}
            stroke="var(--accent)"
            strokeWidth={hiAxis ? 3.5 : 2.3}
            strokeLinecap="round"
          />

          {/* Orthogonal error segments (coral dashed) & projected points on line */}
          {points.map((p, idx) => {
            const rec = proj.reconstructed[idx];
            if (!rec) return null;
            return (
              <g key={`proj-${p.id}`}>
                <line
                  x1={sx(p.x)}
                  y1={sy(p.y)}
                  x2={sx(rec.x)}
                  y2={sy(rec.y)}
                  stroke="var(--coral)"
                  strokeWidth={hiErr ? 2.4 : 1.35}
                  strokeDasharray="3 3"
                />
                <circle
                  cx={sx(rec.x)}
                  cy={sy(rec.y)}
                  r={3.3}
                  fill="var(--green)"
                  opacity={0.9}
                />
              </g>
            );
          })}

          {/* Unit vector arrow u(φ) from mean */}
          <line
            x1={sx(model.mean.x)}
            y1={sy(model.mean.y)}
            x2={sx(model.mean.x + 1.5 * proj.u.x)}
            y2={sy(model.mean.y + 1.5 * proj.u.y)}
            stroke="var(--accent)"
            strokeWidth={3.2}
            strokeLinecap="round"
          />

          {/* Original 2D points */}
          {points.map((p) => (
            <circle
              key={p.id}
              data-pid={p.id}
              cx={sx(p.x)}
              cy={sy(p.y)}
              r={5.5}
              fill="var(--ink)"
              stroke="var(--surface)"
              strokeWidth={1.8}
              className="cursor-pointer transition-[r] duration-150 hover:[r:7.5]"
            />
          ))}

          {/* Mean center marker x̄ */}
          <circle
            cx={sx(model.mean.x)}
            cy={sy(model.mean.y)}
            r={hiMean ? 8 : 5.5}
            fill="var(--amber)"
            stroke="var(--surface)"
            strokeWidth={2}
          />
          <text
            x={sx(model.mean.x) + 9}
            y={sy(model.mean.y) + 14}
            className="fill-ink font-mono text-[10.5px] font-semibold"
          >
            x̄
          </text>
        </g>
      </svg>
    </LabShell>
  );
}

/* ---------------- Pedagogy Content ---------------- */

const tokens: Record<string, TokenInfo> = {
  S: {
    label: "Ma trận Hiệp phương sai S",
    desc: "Ma trận đối xứng D × D đo phương sai trên đường chéo và hiệp phương sai chéo giữa các chiều đặc trưng.",
    live: "S",
    color: PURPLE,
  },
  N: {
    label: "Số điểm dữ liệu N",
    desc: "Kích thước tập mẫu dùng để ước lượng tâm và ma trận hiệp phương sai.",
    live: "N",
    color: AMBER,
  },
  xbar: {
    label: "Vector kỳ vọng mẫu x̄",
    desc: "Trọng tâm đám mây dữ liệu x̄ = (1/N) ∑ xₙ — bước đầu tiên bắt buộc của PCA là dịch gốc tọa độ về đây!",
    live: "xbar",
    color: AMBER,
  },
  Xhat: {
    label: "Ma trận dữ liệu đã trừ tâm X̂",
    desc: "Mỗi cột x̂ₙ = xₙ − x̄ có trung bình bằng 0.",
    color: ACCENT,
  },
  var: {
    label: "Phương sai sau chiếu uᵀSu",
    desc: "Độ trải rộng của các điểm hình chiếu 1D dọc theo trục đơn vị u.",
    live: "var",
    color: GREEN,
  },
  u1: {
    label: "Thành phần chính thứ nhất u₁ (PC1)",
    desc: "Vector riêng đơn vị ứng với trị riêng lớn nhất λ₁ của S.",
    live: "u1",
    color: ACCENT,
  },
  lam1: {
    label: "Trị riêng λᵢ",
    desc: "Bằng đúng phương sai của dữ liệu dọc theo trục thành phần chính thứ i.",
    live: "lam1",
    color: GREEN,
  },
  mse: {
    label: "Sai số tái tạo trung bình MSE(u)",
    desc: "Trung bình bình phương độ dài các đoạn vuông góc màu cam đỏ từ điểm gốc tới trục chiếu.",
    live: "mse",
    color: CORAL,
  },
  trS: {
    label: "Vết của ma trận hiệp phương sai tr(S)",
    desc: "Tổng phương sai toàn phần ∑ s_dd = ∑ λ_i — bất biến với mọi góc quay!",
    live: "trS",
    color: PURPLE,
  },
  rk: {
    label: "Tỉ lệ phương sai giữ lại r_K",
    desc: "Phần trăm thông tin phương sai còn lại khi nén từ D chiều xuống K chiều.",
    live: "rk",
    color: GREEN,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Khi làm việc với dữ liệu nhiều chiều (ảnh y tế, phổ gen, cảm biến công nghiệp), nhiều chiều đặc trưng thường{" "}
        <strong>dư thừa hoặc tương quan chặt với nhau</strong> (ví dụ: chiều dài sải tay gần như tỉ lệ thuận với chiều
        cao). Giữ cả trăm chiều vừa gây tốn kém tính toán, không thể vẽ đồ thị, vừa mắc vào{" "}
        <strong>Lời nguyền số chiều (Curse of Dimensionality)</strong>.
      </P>
      <P>
        <strong>Phân tích Thành phần chính (Principal Component Analysis — PCA)</strong>, trình bày tại Chương 27–28 sách{" "}
        <em>Machine Learning cơ bản</em>, tìm một hệ trục tọa độ trực chuẩn mới sao cho trục đầu tiên (
        <strong>PC1</strong>) hướng dọc theo chiều đám mây dữ liệu <strong>trải rộng mạnh nhất</strong>, trục thứ hai (
        <strong>PC2</strong>) vuông góc với PC1 và giữ phần phương sai lớn nhất tiếp theo, cứ thế tiếp diễn!
      </P>
      <Callout title="Hai góc nhìn tuy hai mà một: Tối đa phương sai ≡ Tối thiểu sai số tái tạo">
        Nhờ <strong>Định lý Pythagoras</strong> trên tam giác vuông tạo bởi điểm dữ liệu{" "}
        <Tex>{"\\hat{\\mathbf{x}}_n"}</Tex>, gốc tâm <Tex>{"\\mathbf{0}"}</Tex> và hình chiếu vuông góc{" "}
        <Tex>{"(\\mathbf{u}^T\\hat{\\mathbf{x}}_n)\\mathbf{u}"}</Tex>, ta luôn có đẳng thức bất biến:{" "}
        <Tex>{"\\|\\hat{\\mathbf{x}}_n\\|_2^2 = (\\mathbf{u}^T\\hat{\\mathbf{x}}_n)^2 + \\|\\hat{\\mathbf{x}}_n - \\tilde{\\mathbf{x}}_n\\|_2^2"}</Tex>.
        Vì tổng bên trái cố định, xoay trục <Tex>{"\\mathbf{u}"}</Tex> để <strong>phương sai lớn nhất</strong> tự động làm{" "}
        <strong>tổng đoạn sai số vuông góc ngắn nhất</strong>!
      </Callout>
    </>
  ),
  subtopics: [
    {
      title: "Bước 1 sống còn: Dịch tâm về 0 (Mean-centering)",
      tex: "\\hat{\\mathbf{x}}_n = \\mathbf{x}_n - \\bar{\\mathbf{x}}, \\qquad \\bar{\\mathbf{x}} = \\frac{1}{N}\\sum_{n=1}^N \\mathbf{x}_n",
      body: "Nếu quên trừ trung bình x̄, trục PC1 sẽ bị hút thẳng từ gốc tọa độ (0,0) về phía tâm đám mây x̄ thay vì phản ánh hướng biến thiên nội tại của dữ liệu!",
    },
    {
      title: "PCA vs Hồi quy tuyến tính (Khoảng cách vuông góc vs thẳng đứng)",
      tex: "d_{\\text{PCA}} = \\|\\mathbf{x}_n - \\tilde{\\mathbf{x}}_n\\|_2 \\quad\\text{vs}\\quad d_{\\text{LR}} = |y_n - \\hat{y}_n|",
      body: "Hồi quy tuyến tính coi y là nhãn phụ thuộc nên phạt sai số thẳng đứng; PCA là thuật toán không giám sát đối xử bình đẳng mọi trục nên phạt khoảng cách vuông góc tới đường thẳng.",
    },
    {
      title: "Tính PCA siêu tốc qua SVD của X̂",
      tex: "\\frac{1}{\\sqrt{N}}\\hat{\\mathbf{X}} = \\mathbf{U}\\boldsymbol{\\Sigma}\\mathbf{V}^T \\implies \\mathbf{S} = \\mathbf{U}\\boldsymbol{\\Sigma}^2\\mathbf{U}^T",
      body: "Thay vì nhân X̂X̂ᵀ dễ gây mất độ chính xác số học (mất nửa số chữ số có nghĩa!), thư viện scikit-learn tính thẳng SVD lên ma trận tâm hóa X̂ để lấy các cột u₁..u_K.",
    },
    {
      title: "Nén & Khôi phục dữ liệu (Encode / Decode)",
      tex: "\\mathbf{z}_n = \\mathbf{U}_K^T(\\mathbf{x}_n - \\bar{\\mathbf{x}}) \\in \\mathbb{R}^K, \\qquad \\tilde{\\mathbf{x}}_n = \\mathbf{U}_K\\mathbf{z}_n + \\bar{\\mathbf{x}}",
      body: "Vector nén K chiều z_n vừa gọn nhẹ vừa có các thành phần hoàn toàn không tương quan tuyến tính (ma trận hiệp phương sai của Z là ma trận đường chéo diag(λ₁..λ_K)!).",
    },
  ],
  formulas: [
    {
      title: "Ma trận Hiệp phương sai Mẫu (Sample Covariance Matrix)",
      caption: "Rê chuột lên x̄ và S để đối chiếu tâm đám mây và các thành phần hiệp phương sai trong Lab",
      tex: "\\tok{S}{\\mathbf{S}} = \\frac{1}{\\tok{N}{N}}\\sum_{n=1}^{\\tok{N}{N}}(\\mathbf{x}_n - \\tok{xbar}{\\bar{\\mathbf{x}}})(\\mathbf{x}_n - \\tok{xbar}{\\bar{\\mathbf{x}}})^T = \\frac{1}{\\tok{N}{N}}\\tok{Xhat}{\\hat{\\mathbf{X}}}\\tok{Xhat}{\\hat{\\mathbf{X}}^T}",
      tokens,
      why: [
        {
          question: (
            <>
              Phần tử ngoài đường chéo <Tex>{"s_{12} = s_{21}"}</Tex> của ma trận <Tex>{"\\mathbf{S}"}</Tex> nói lên điều
              gì về hình dạng đám mây dữ liệu?
            </>
          ),
          answer: (
            <>
              Phần tử đường chéo <Tex>{"s_{11}, s_{22} \\ge 0"}</Tex> đo độ rộng riêng rẽ trên trục hoành và trục tung. Còn{" "}
              <Tex>{"s_{12} > 0"}</Tex> nghĩa là khi <Tex>{"x_1"}</Tex> tăng thì <Tex>{"x_2"}</Tex> có xu hướng tăng theo
              (đám mây nghiêng chéo góc phần tư I–III); <Tex>{"s_{12} < 0"}</Tex> là nghiêng nghịch biến; và{" "}
              <Tex>{"s_{12} = 0"}</Tex> nghĩa là đám mây nằm song song trục tọa độ (không tương quan tuyến tính).
            </>
          ),
        },
        {
          question: (
            <>
              Chia cho <Tex>{"N"}</Tex> (như trong sách MLCB) hay chia cho <Tex>{"N - 1"}</Tex> (ước lượng không chệch) có
              làm thay đổi các trục thành phần chính <Tex>{"\\mathbf{u}_i"}</Tex> không?
            </>
          ),
          answer: (
            <>
              <strong>Hoàn toàn không thay đổi hướng vector riêng!</strong> Nhân toàn bộ ma trận <Tex>{"\\mathbf{S}"}</Tex>{" "}
              với hằng số dương <Tex>{"\\frac{N}{N-1}"}</Tex> chỉ co giãn mọi trị riêng <Tex>{"\\lambda_i"}</Tex> cùng một
              tỉ lệ, do đó cả hướng <Tex>{"\\mathbf{u}_i"}</Tex> lẫn tỉ lệ phương sai giữ lại <Tex>{"r_K"}</Tex> giữ nguyên
              tuyệt đối 100%!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính tay ma trận hiệp phương sai S cho 4 điểm 2D",
          scenario: (
            <>
              Cho 4 điểm dữ liệu: <Tex>{"(1, 1),\\, (2, 3),\\, (3, 3),\\, (4, 5)"}</Tex>. Hãy tính{" "}
              <Tex>{"\\bar{\\mathbf{x}}"}</Tex> và ma trận <Tex>{"\\mathbf{S}"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tính tâm mẫu: <Tex>{"\\bar{\\mathbf{x}} = \\frac{1}{4}[1+2+3+4,\\; 1+3+3+5]^T = [2.5,\\; 3.0]^T"}</Tex>.
            </>,
            <>
              Trừ tâm: các cột của <Tex>{"\\hat{\\mathbf{X}}"}</Tex> là{" "}
              <Tex>{"[-1.5, -2]^T,\\; [-0.5, 0]^T,\\; [0.5, 0]^T,\\; [1.5, 2]^T"}</Tex>.
            </>,
            <>
              Tính <Tex>{"s_{11} = \\frac{1}{4}(2.25+0.25+0.25+2.25) = 1.25"}</Tex>;{" "}
              <Tex>{"s_{22} = \\frac{1}{4}(4+0+0+4) = 2.00"}</Tex>;{" "}
              <Tex>{"s_{12} = \\frac{1}{4}(3+0+0+3) = 1.50"}</Tex>.
            </>,
          ],
          result: (
            <>
              <Tex>{"\\mathbf{S} = \\begin{bmatrix} 1.25 & 1.50 \\\\ 1.50 & 2.00 \\end{bmatrix}"}</Tex>, tổng phương sai{" "}
              <Tex>{"\\operatorname{tr}(\\mathbf{S}) = 3.25"}</Tex>.
            </>
          ),
        },
        {
          title: "Kiểm chứng tính nửa xác định dương của S",
          scenario: (
            <>
              Với ma trận <Tex>{"\\mathbf{S} = \\begin{bmatrix} 1.25 & 1.50 \\\\ 1.50 & 2.00 \\end{bmatrix}"}</Tex> vừa
              tính, kiểm tra định thức và dấu các trị riêng.
            </>
          ),
          steps: [
            <>
              Vết <Tex>{"\\operatorname{tr}(\\mathbf{S}) = 1.25 + 2.00 = 3.25 > 0"}</Tex>.
            </>,
            <>
              Định thức <Tex>{"\\det(\\mathbf{S}) = 1.25 \\times 2.00 - 1.50^2 = 2.50 - 2.25 = 0.25 \\ge 0"}</Tex>.
            </>,
          ],
          result: (
            <>
              Vì cả vết và định thức không âm, hai trị riêng đều thực không âm (<Tex>{"\\lambda_1 \\approx 3.17,\\; \\lambda_2 \\approx 0.08"}</Tex>).
            </>
          ),
        },
      ],
    },
    {
      title: "Bài toán Trị riêng Lagrange, Bảo toàn Phương sai & Tỉ lệ Giữ lại",
      caption: "Xoay thanh trượt góc φ trong Lab để thấy uᵀSu + MSE(u) luôn bằng hằng số tr(S)",
      tex: "\\tok{S}{\\mathbf{S}}\\tok{u1}{\\mathbf{u}_1} = \\tok{lam1}{\\lambda_1}\\tok{u1}{\\mathbf{u}_1}, \\quad \\tok{var}{\\mathbf{u}^T\\mathbf{S}\\mathbf{u}} + \\tok{mse}{\\operatorname{MSE}(\\mathbf{u})} = \\tok{trS}{\\operatorname{tr}(\\mathbf{S})}, \\quad \\tok{rk}{r_K} = \\frac{\\sum_{i=1}^K \\tok{lam1}{\\lambda_i}}{\\tok{trS}{\\operatorname{tr}(\\mathbf{S})}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao cực đại hóa <Tex>{"\\mathbf{u}^T\\mathbf{S}\\mathbf{u}"}</Tex> với ràng buộc{" "}
              <Tex>{"\\mathbf{u}^T\\mathbf{u} = 1"}</Tex> lại dẫn thẳng tới phương trình trị riêng{" "}
              <Tex>{"\\mathbf{S}\\mathbf{u} = \\lambda\\mathbf{u}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Lập hàm Lagrange <Tex>{"\\mathcal{L}(\\mathbf{u}, \\lambda) = \\mathbf{u}^T\\mathbf{S}\\mathbf{u} - \\lambda(\\mathbf{u}^T\\mathbf{u} - 1)"}</Tex>.
              Cho đạo hàm theo <Tex>{"\\mathbf{u}"}</Tex> bằng <Tex>{"\\mathbf{0}"}</Tex>, ta được{" "}
              <Tex>{"2\\mathbf{S}\\mathbf{u} - 2\\lambda\\mathbf{u} = \\mathbf{0} \\iff \\mathbf{S}\\mathbf{u} = \\lambda\\mathbf{u}"}</Tex>!
              Nhân trái hai vế với <Tex>{"\\mathbf{u}^T"}</Tex> cho thấy phương sai đạt được đúng bằng{" "}
              <Tex>{"\\mathbf{u}^T\\mathbf{S}\\mathbf{u} = \\lambda(\\mathbf{u}^T\\mathbf{u}) = \\lambda"}</Tex> — do đó
              muốn phương sai cực đại, ta phải chọn vector riêng ứng với <strong>trị riêng lớn nhất <Tex>{"\\lambda_1"}</Tex></strong>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Giải trị riêng tìm trục PC1 và tỉ lệ r₁ bằng tay",
          scenario: (
            <>
              Cho ma trận hiệp phương sai đối xứng <Tex>{"\\mathbf{S} = \\begin{bmatrix} 2 & 1 \\\\ 1 & 2 \\end{bmatrix}"}</Tex>.
              Tìm <Tex>{"\\mathbf{u}_1"}</Tex>, <Tex>{"\\lambda_1"}</Tex>, sai số tái tạo tối thiểu và tỉ lệ phương sai giữ lại <Tex>{"r_1"}</Tex>.
            </>
          ),
          steps: [
            <>
              Giải phương trình đặc trưng <Tex>{"(2 - \\lambda)^2 - 1 = 0 \\implies 2 - \\lambda = \\pm 1 \\implies \\lambda_1 = 3,\\; \\lambda_2 = 1"}</Tex>.
            </>,
            <>
              Thay <Tex>{"\\lambda_1 = 3"}</Tex> vào <Tex>{"(\\mathbf{S} - 3\\mathbf{I})\\mathbf{u}_1 = \\mathbf{0}"}</Tex>:{" "}
              <Tex>{"-u_{1x} + u_{1y} = 0 \\implies \\mathbf{u}_1 = \\frac{1}{\\sqrt{2}}[1,\\, 1]^T"}</Tex> (góc <Tex>{"45^\\circ"}</Tex>).
            </>,
            <>
              Tỉ lệ phương sai giữ lại <Tex>{"r_1 = \\frac{3}{3 + 1} = 75\\%"}</Tex>; sai số tái tạo nhỏ nhất{" "}
              <Tex>{"\\operatorname{MSE}_{\\min} = \\lambda_2 = 1"}</Tex>.
            </>,
          ],
          result: (
            <>
              Chiếu lên đường phân giác <Tex>{"45^\\circ"}</Tex> giữ được <strong>75% phương sai</strong> với MSE bằng <strong>1.0</strong>.
            </>
          ),
        },
        {
          title: "Chọn số chiều K cho dữ liệu ảnh khuôn mặt (Eigenfaces)",
          scenario: (
            <>
              Phân tích PCA trên tập ảnh khuôn mặt có <Tex>{"\\operatorname{tr}(\\mathbf{S}) = 500"}</Tex>. Năm trị riêng
              đầu tiên là <Tex>{"280,\\, 110,\\, 55,\\, 20,\\, 10"}</Tex>. Giữ <Tex>{"K = 3"}</Tex> chiều đầu bảo toàn bao
              nhiêu % phương sai?
            </>
          ),
          steps: [
            <>
              Tổng 3 trị riêng đầu: <Tex>{"280 + 110 + 55 = 445"}</Tex>.
            </>,
            <>
              Chia cho tổng vết: <Tex>{"r_3 = 445 / 500 = 0.89 = 89\\%"}</Tex>.
            </>,
          ],
          result: (
            <>
              Chỉ cần <strong>3 con số thực</strong> cho mỗi bức ảnh đã giữ lại tới <strong>89%</strong> thông tin biến thiên!
            </>
          ),
        },
      ],
    },
  ],
  lab: <PcaLab />,
  experiments: [
    <>
      Kéo chậm góc <Tex>{"\\phi"}</Tex> từ <Tex>{"0^\\circ"}</Tex> tới <Tex>{"180^\\circ"}</Tex> và nhìn vào thanh ngang{" "}
      <strong>Tổng bảo toàn = tr(S)</strong>: phần xanh tăng bao nhiêu thì phần đỏ giảm đúng bấy nhiêu!
    </>,
    <>
      Bấm <strong>✦ Nhảy tới PC1</strong> rồi bấm <strong>⊥ Xoay tới PC2</strong>: kiểm chứng tại PC1 phương sai đúng bằng{" "}
      <Tex>{"\\lambda_1"}</Tex> và MSE nhỏ nhất bằng <Tex>{"\\lambda_2"}</Tex>, còn tại PC2 hai con số đổi chỗ hoàn toàn cho nhau!
    </>,
    <>
      Giảm thanh trượt <strong>Độ phân tán vuông góc</strong> xuống mức nhỏ nhất (<Tex>{"0.12"}</Tex>): đám mây co gần như
      nằm trên 1 đường thẳng và tỉ lệ giữ lại của PC1 vọt lên trên <strong>98%</strong>!
    </>,
    <>
      Click chấm thêm 1 điểm ngoại lai ở góc xa vuông góc với đám mây: quan sát cách điểm ngoại lai làm xoay mạnh trục PC1
      vì phương sai sử dụng bình phương khoảng cách.
    </>,
  ],
  applications: [
    {
      field: "Thị giác máy tính kinh điển",
      title: "Nhận diện khuôn mặt Eigenfaces (Turk & Pentland)",
      formulaLink: "\\mathbf{x} \\approx \\bar{\\mathbf{x}} + \\sum_{i=1}^K z_i \\mathbf{u}_i",
      description:
        "Ví dụ nổi tiếng trong Chương 28 sách MLCB: mỗi khuôn mặt được biểu diễn như tổ hợp tuyến tính của K 'khuôn mặt ma' cơ sở uᵢ để so khớp và nén ảnh cực nhanh.",
    },
    {
      field: "Khoa học dữ liệu & Sinh tin học",
      title: "Trực quan hóa 2D/3D dữ liệu biểu hiện Gen",
      formulaLink: "\\mathbf{Z}_{2\\times N} = \\mathbf{U}_2^T \\hat{\\mathbf{X}}",
      description:
        "Chiếu 20,000 biểu hiện gen của từng tế bào xuống mặt phẳng (PC1, PC2) giúp các nhà sinh học phát hiện ngay các quần thể tế bào và mẫu bị lỗi lô thí nghiệm.",
    },
    {
      field: "Tiền xử lý Học máy",
      title: "PCA Whitening (Làm trắng dữ liệu)",
      formulaLink: "\\mathbf{z}_{\\text{white}} = \\boldsymbol{\\Lambda}^{-1/2}\\mathbf{U}^T(\\mathbf{x} - \\bar{\\mathbf{x}})",
      description:
        "Không chỉ khử tương quan chéo mà còn chia từng thành phần cho √λᵢ để mọi chiều đều có phương sai đơn vị = 1, giúp Gradient Descent hội tụ đẳng hướng nhanh gấp bội.",
    },
  ],
  exercises: [
    {
      title: "Chứng minh hai thành phần chính bất kỳ có hiệp phương sai bằng 0",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\operatorname{Cov}(\\mathbf{Z}) = \\frac{1}{N}\\mathbf{Z}\\mathbf{Z}^T = \\operatorname{diag}(\\lambda_1, \\dots, \\lambda_K)",
      sourceNote: "Sách MLCB Chương 27",
      problem: (
        <>
          Đặt ma trận chiếu <Tex>{"\\mathbf{U}_K = [\\mathbf{u}_1, \\dots, \\mathbf{u}_K]"}</Tex> gồm <Tex>{"K"}</Tex>{" "}
          vector riêng trực chuẩn đầu tiên của <Tex>{"\\mathbf{S}"}</Tex>, và dữ liệu sau giảm chiều là{" "}
          <Tex>{"\\mathbf{Z} = \\mathbf{U}_K^T\\hat{\\mathbf{X}}"}</Tex>. Chứng minh rằng các chiều mới hoàn toàn không
          tương quan tuyến tính với nhau.
        </>
      ),
      hint: <>Thay <Tex>{"\\frac{1}{N}\\hat{\\mathbf{X}}\\hat{\\mathbf{X}}^T = \\mathbf{S}"}</Tex> và dùng <Tex>{"\\mathbf{S}\\mathbf{U}_K = \\mathbf{U}_K\\boldsymbol{\\Lambda}_K"}</Tex>.</>,
      solutionSteps: [
        <>
          Vì <Tex>{"\\hat{\\mathbf{X}}"}</Tex> có trung bình 0 nên <Tex>{"\\mathbf{Z} = \\mathbf{U}_K^T\\hat{\\mathbf{X}}"}</Tex>{" "}
          cũng có trung bình bằng <Tex>{"\\mathbf{0}"}</Tex>.
        </>,
        <>
          Ma trận hiệp phương sai của <Tex>{"\\mathbf{Z}"}</Tex> là:{" "}
          <Tex>{"\\mathbf{S}_Z = \\frac{1}{N}\\mathbf{Z}\\mathbf{Z}^T = \\mathbf{U}_K^T\\big(\\frac{1}{N}\\hat{\\mathbf{X}}\\hat{\\mathbf{X}}^T\\big)\\mathbf{U}_K = \\mathbf{U}_K^T\\mathbf{S}\\mathbf{U}_K"}</Tex>.
        </>,
        <>
          Do <Tex>{"\\mathbf{S}\\mathbf{U}_K = \\mathbf{U}_K\\boldsymbol{\\Lambda}_K"}</Tex> và{" "}
          <Tex>{"\\mathbf{U}_K^T\\mathbf{U}_K = \\mathbf{I}_K"}</Tex>, suy ra{" "}
          <Tex>{"\\mathbf{S}_Z = \\mathbf{U}_K^T\\mathbf{U}_K\\boldsymbol{\\Lambda}_K = \\boldsymbol{\\Lambda}_K = \\operatorname{diag}(\\lambda_1, \\dots, \\lambda_K)"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          Mọi phần tử ngoài đường chéo của <Tex>{"\\mathbf{S}_Z"}</Tex> đều bằng <strong>0</strong> — PCA khử sạch hoàn
          toàn tương quan tuyến tính giữa các đặc trưng!
        </>
      ),
    },
    {
      title: "Bẫy kinh điển: Không chuẩn hóa đơn vị đo (Feature Scaling) trước khi chạy PCA",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "x_1 \\in [1.5,\\, 1.9]\\text{ (m)} \\;\\longmapsto\\; x_1' \\in [1500,\\, 1900]\\text{ (mm)}",
      sourceNote: "Tình huống thực chiến rất hay gặp",
      problem: (
        <>
          Một tập dữ liệu sức khỏe có 2 cột: <Tex>{"x_1"}</Tex> là chiều cao tính bằng <strong>milimét</strong> (dao động
          quanh <Tex>{"1500..1900"}</Tex>, phương sai <Tex>{"\\approx 10{,}000"}</Tex>) và <Tex>{"x_2"}</Tex> là số giờ tập
          thể dục mỗi ngày (<Tex>{"0..2"}</Tex>, phương sai <Tex>{"\\approx 0.5"}</Tex>). Chuyện gì xảy ra nếu ta chạy thẳng
          PCA mà không chuẩn hóa Z-score?
        </>
      ),
      hint: <>So sánh đường chéo <Tex>{"s_{11} = 10{,}000"}</Tex> với <Tex>{"s_{22} = 0.5"}</Tex> trong ma trận <Tex>{"\\mathbf{S}"}</Tex>.</>,
      solutionSteps: [
        <>
          Vì PCA không bất biến với phép đổi đơn vị từng trục, chiều cao tính bằng mm có phương sai gấp{" "}
          <strong>20,000 lần</strong> cột số giờ tập thể dục!
        </>,
        <>
          Trục PC1 gần như trùng khít <Tex>{"[1,\\, 0]^T"}</Tex> và báo cáo giữ được <Tex>{"99.995\\%"}</Tex> phương sai —
          nhưng thực chất chỉ đang lặp lại cột có đơn vị đo nhỏ (số lớn) và vứt bỏ hoàn toàn thông tin của cột còn lại!
        </>,
      ],
      finalAnswer: (
        <>
          Khi các đặc trưng khác đơn vị đo (mét, kg, VNĐ, tuổi...), bắt buộc phải <strong>StandardScaler</strong> (đưa mỗi
          cột về phương sai 1) trước khi áp dụng PCA!
        </>
      ),
    },
    {
      title: "Tính tọa độ nén 1D và điểm khôi phục 2D",
      kind: "Tính toán",
      formulaTex: "z_n = \\mathbf{u}_1^T(\\mathbf{x}_n - \\bar{\\mathbf{x}}), \\qquad \\tilde{\\mathbf{x}}_n = \\bar{\\mathbf{x}} + z_n\\mathbf{u}_1",
      sourceNote: "Bài tập Chương 28",
      problem: (
        <>
          Biết tâm đám mây là <Tex>{"\\bar{\\mathbf{x}} = [2,\\, 1]^T"}</Tex> và trục chính thứ nhất là{" "}
          <Tex>{"\\mathbf{u}_1 = [0.8,\\, 0.6]^T"}</Tex>. Hãy tìm tọa độ nén 1D <Tex>{"z"}</Tex> và điểm khôi phục{" "}
          <Tex>{"\\tilde{\\mathbf{x}}"}</Tex> của điểm <Tex>{"\\mathbf{x} = [5,\\, 5]^T"}</Tex>, cùng bình phương sai số
          tái tạo của điểm này.
        </>
      ),
      hint: <>Tính <Tex>{"\\hat{\\mathbf{x}} = \\mathbf{x} - \\bar{\\mathbf{x}} = [3,\\, 4]^T"}</Tex> trước!</>,
      solutionSteps: [
        <>
          Vector trừ tâm: <Tex>{"\\hat{\\mathbf{x}} = [5-2,\\; 5-1]^T = [3,\\, 4]^T"}</Tex> (có{" "}
          <Tex>{"\\|\\hat{\\mathbf{x}}\\|_2^2 = 3^2 + 4^2 = 25"}</Tex>).
        </>,
        <>
          Chiếu lên <Tex>{"\\mathbf{u}_1"}</Tex>: <Tex>{"z = 0.8(3) + 0.6(4) = 2.4 + 2.4 = 4.8"}</Tex>.
        </>,
        <>
          Điểm khôi phục: <Tex>{"\\tilde{\\mathbf{x}} = [2,\\, 1]^T + 4.8[0.8,\\, 0.6]^T = [5.84,\\, 3.88]^T"}</Tex>.
          Bình phương sai số (theo Pythagoras): <Tex>{"25 - 4.8^2 = 25 - 23.04 = 1.96"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          Tọa độ nén <Tex>{"z = 4.8"}</Tex>, điểm khôi phục <Tex>{"\\tilde{\\mathbf{x}} = [5.84,\\, 3.88]^T"}</Tex>, bình phương sai số <Tex>{"1.96"}</Tex>.
        </>
      ),
    },
  ],
  takeaways: [
    <>
      PCA là thuật toán giảm chiều tuyến tính <strong>không giám sát</strong>: dịch tâm dữ liệu về 0 rồi chiếu lên{" "}
      <Tex>{"K"}</Tex> vector riêng ứng với <Tex>{"K"}</Tex> trị riêng lớn nhất của ma trận hiệp phương sai{" "}
      <Tex>{"\\mathbf{S}"}</Tex>.
    </>,
    <>
      Tối đa hóa phương sai giữ lại và tối thiểu hóa sai số tái tạo vuông góc là hai mặt của cùng một bài toán nhờ đẳng
      thức Pythagoras <Tex>{"\\mathbf{u}^T\\mathbf{S}\\mathbf{u} + \\operatorname{MSE}(\\mathbf{u}) = \\operatorname{tr}(\\mathbf{S})"}</Tex>.
    </>,
    <>
      Trong lập trình thực tế, luôn tính PCA thông qua SVD của ma trận tâm hóa <Tex>{"\\hat{\\mathbf{X}}"}</Tex> và nhớ
      chuẩn hóa thang đo nếu các cột khác đơn vị.
    </>,
    <>
      Nhưng điều gì xảy ra khi bài toán có nhãn phân lớp và hướng phương sai lớn nhất lại làm các lớp đè bẹp lên nhau? Câu
      trả lời nằm ở chương cuối cùng của nhóm: <strong>LDA</strong> (Chương 29)!
    </>,
  ],
};

export default function PcaLesson() {
  return <CompleteLesson data={data} />;
}
