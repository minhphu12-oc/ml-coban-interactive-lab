"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider, Toggle } from "@/components/lab/LabShell";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  clipSvmLine,
  computeMarginStreetPolygon,
  projectToMarginLine,
  solveLinearSVM,
  type SvmPoint2D,
} from "@/lib/ml/g5";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";

const tokens: Record<string, TokenInfo> = {
  reg: {
    label: "Hạng tử mở rộng lề ½‖w‖₂²",
    desc: "Làm nhỏ ‖w‖₂ tương đương mở rộng bề rộng con đường lề 2/‖w‖₂ để tăng khả năng tổng quát hóa.",
    live: "halfnorm",
    color: ACCENT,
  },
  C: {
    label: "Hệ số phạt vi phạm C",
    desc: "C nhỏ ưu tiên lề rộng và phớt lờ nhiễu; C lớn phạt nặng mọi vi phạm khiến lề thu hẹp lại.",
    live: "C",
    color: PURPLE,
  },
  xi: {
    label: "Biến bù (Slack variable) ξₙ ≥ 0",
    desc: "Đo mức độ điểm xₙ lấn vào trong lề (0 < ξₙ ≤ 1) hoặc vượt hẳn sang phần sân lớp kia (ξₙ > 1).",
    live: "sumxi",
    color: CORAL,
  },
  fmargin: {
    label: "Ràng buộc lề mềm yₙ(wᵀxₙ + b) ≥ 1 − ξₙ",
    desc: "Cho phép điểm dữ liệu đứng thấp hơn mốc chuẩn 1 một lượng đúng bằng ξₙ.",
    color: GREEN,
  },
  alpha: {
    label: "Nhân tử đối ngẫu bị chặn 0 ≤ αₙ ≤ C",
    desc: "Khác với Hard-margin chỉ có αₙ ≥ 0, ở đây C đóng vai trò trần chặn sức kéo của từng điểm ngoại lai!",
    live: "nsv",
    color: AMBER,
  },
  hinge: {
    label: "Hàm mất mát bản lề (Hinge Loss)",
    desc: "Bằng 0 nếu điểm đã đứng đúng phía ngoài vỉa hè (yₙ zₙ ≥ 1), và tăng tuyến tính khi vi phạm lề.",
    live: "sumxi",
    color: CORAL,
  },
  lam: {
    label: "Hệ số điều chuẩn λ = 1 / C",
    desc: "Cho thấy Soft-margin SVM chính là bài toán tối thiểu hóa Hinge Loss cộng điều chuẩn L₂!",
    live: "lam",
    color: ACCENT,
  },
};

type LabPoint = SvmPoint2D & { id: number };

const BASE_NOISY_POINTS: LabPoint[] = [
  // Class -1 cluster (lower-left) + 1 intruder near center
  { id: 1, x1: 1.8, x2: 2.2, y: -1 },
  { id: 2, x1: 2.6, x2: 1.6, y: -1 },
  { id: 3, x1: 2.2, x2: 3.6, y: -1 },
  { id: 4, x1: 3.5, x2: 2.7, y: -1 },
  { id: 5, x1: 3.1, x2: 4.3, y: -1 },
  { id: 6, x1: 4.5, x2: 3.4, y: -1 },
  { id: 7, x1: 5.5, x2: 5.1, y: -1 }, // noisy intruder into +1 side
  // Class +1 cluster (upper-right) + 1 intruder near -1 side
  { id: 8, x1: 8.1, x2: 7.8, y: 1 },
  { id: 9, x1: 7.2, x2: 8.3, y: 1 },
  { id: 10, x1: 7.8, x2: 6.2, y: 1 },
  { id: 11, x1: 6.5, x2: 7.1, y: 1 },
  { id: 12, x1: 6.8, x2: 5.4, y: 1 },
  { id: 13, x1: 5.6, x2: 6.4, y: 1 },
  { id: 14, x1: 4.3, x2: 4.8, y: 1 }, // noisy overlap
];

const EXTREME_OUTLIER: LabPoint = { id: 99, x1: 3.0, x2: 7.3, y: -1 };

const VB = 440;
const PAD = 34;
const BOX = { minX: 0, maxX: 10, minY: 0, maxY: 10 };
const SCALE = (VB - 2 * PAD) / 10;
const sx = (x: number) => PAD + x * SCALE;
const sy = (y: number) => VB - PAD - y * SCALE;

function makeRandomOverlapping(seed: number, startId: number): LabPoint[] {
  const rand = mulberry32(seed);
  const pts: LabPoint[] = [];
  let id = startId;
  for (let i = 0; i < 7; i++) {
    pts.push({
      id: id++,
      x1: clamp(2.2 + (rand() - 0.5) * 3.8, 0.7, 9.3),
      x2: clamp(2.8 + (rand() - 0.5) * 3.8, 0.7, 9.3),
      y: -1,
    });
  }
  for (let i = 0; i < 7; i++) {
    pts.push({
      id: id++,
      x1: clamp(6.8 + (rand() - 0.5) * 3.8, 0.7, 9.3),
      x2: clamp(6.6 + (rand() - 0.5) * 3.8, 0.7, 9.3),
      y: 1,
    });
  }
  // Add two deliberate overlap points
  pts.push({ id: id++, x1: 5.7, x2: 5.8, y: -1 });
  pts.push({ id: id++, x1: 4.2, x2: 4.1, y: 1 });
  return pts;
}

function SoftMarginSvmLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [points, setPoints] = useState<LabPoint[]>(BASE_NOISY_POINTS);
  const [cVal, setCVal] = useState<number>(1.0);
  const [withOutlier, setWithOutlier] = useState<boolean>(true);
  const [addClass, setAddClass] = useState<"1" | "-1">("1");
  const [showSlacks, setShowSlacks] = useState<boolean>(true);

  const seedRef = useRef(2026);
  const nextIdRef = useRef(200);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragRef = useRef<{ id: number; moved: boolean; x0: number; y0: number } | null>(null);

  const activePoints = useMemo(
    () => (withOutlier ? [...points, EXTREME_OUTLIER] : points),
    [points, withOutlier],
  );

  const svm = useMemo(() => solveLinearSVM(activePoints, cVal), [activePoints, cVal]);

  const sumXi = useMemo(() => (svm ? svm.xi.reduce((s, v) => s + v, 0) : 0), [svm]);
  const misclassifiedCount = useMemo(
    () => (svm ? svm.xi.filter((v) => v > 1).length : 0),
    [svm],
  );

  useEffect(() => {
    const halfNorm = svm ? 0.5 * svm.normW * svm.normW : NaN;
    store.setValues({
      C: fmt(cVal, 2),
      lam: fmt(1 / cVal, 2),
      halfnorm: Number.isFinite(halfNorm) ? fmt(halfNorm, 3) : "—",
      sumxi: svm ? fmt(sumXi, 3) : "—",
      nsv: svm ? `${svm.supportIndices.length}/${activePoints.length}` : "—",
    });
  }, [store, cVal, svm, sumXi, activePoints.length]);

  const toCoords = (e: React.PointerEvent) => {
    const r = svgRef.current!.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * VB;
    const py = ((e.clientY - r.top) / r.height) * VB;
    return {
      px,
      py,
      x1: clamp((px - PAD) / SCALE, 0.3, 9.7),
      x2: clamp((VB - PAD - py) / SCALE, 0.3, 9.7),
    };
  };

  const onPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    const idAttr = (e.target as Element).getAttribute("data-id");
    const c = toCoords(e);
    svgRef.current?.setPointerCapture(e.pointerId);
    if (idAttr !== null) {
      const idNum = Number(idAttr);
      if (idNum === EXTREME_OUTLIER.id) return;
      dragRef.current = { id: idNum, moved: false, x0: c.px, y0: c.py };
      return;
    }
    if (c.px < PAD || c.px > VB - PAD || c.py < PAD || c.py > VB - PAD) return;
    const id = nextIdRef.current++;
    const y: 1 | -1 = addClass === "1" ? 1 : -1;
    setPoints((ps) => [...ps, { id, x1: c.x1, x2: c.x2, y }]);
  };

  const onPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const dr = dragRef.current;
    if (!dr) return;
    const c = toCoords(e);
    if (!dr.moved && Math.hypot(c.px - dr.x0, c.py - dr.y0) < 4) return;
    dr.moved = true;
    setPoints((ps) =>
      ps.map((p) => (p.id === dr.id ? { ...p, x1: c.x1, x2: c.x2 } : p)),
    );
  };

  const onPointerUp = () => {
    const dr = dragRef.current;
    dragRef.current = null;
    if (dr && !dr.moved && points.length > 4) {
      setPoints((ps) => ps.filter((p) => p.id !== dr.id));
    }
  };

  const streetPoly = useMemo(
    () => (svm ? computeMarginStreetPolygon(svm.w, svm.b, BOX) : []),
    [svm],
  );
  const centerLine = useMemo(
    () => (svm ? clipSvmLine(svm.w, svm.b, 0, BOX) : null),
    [svm],
  );
  const posMargin = useMemo(
    () => (svm ? clipSvmLine(svm.w, svm.b, 1, BOX) : null),
    [svm],
  );
  const negMargin = useMemo(
    () => (svm ? clipSvmLine(svm.w, svm.b, -1, BOX) : null),
    [svm],
  );

  const hiSlack = active === "xi" || active === "hinge" || active === "C";
  const hiStreet = active === "reg" || active === "lam";
  const hiSV = active === "alpha";

  return (
    <LabShell
      title="SVM lề mềm (Soft-margin & Biến bù ξₙ)"
      hint="Kéo thanh C để cân bằng độ rộng lề và lỗi vi phạm · Kéo điểm để thử độ bền vững"
      toolbar={
        <>
          <LabButton onClick={() => setCVal(0.12)}>Lề rộng (C=0.12)</LabButton>
          <LabButton onClick={() => setCVal(25)}>Khắt khe (C=25)</LabButton>
          <LabButton
            onClick={() => {
              seedRef.current += 17;
              setPoints(makeRandomOverlapping(seedRef.current, nextIdRef.current));
              nextIdRef.current += 20;
            }}
          >
            ↻ Dữ liệu nhiễu mới
          </LabButton>
          <LabButton
            onClick={() => {
              setPoints(BASE_NOISY_POINTS);
              setCVal(1.0);
              setWithOutlier(true);
            }}
          >
            ↺ Mặc định
          </LabButton>
        </>
      }
      controls={
        <>
          <Slider
            label="Hệ số phạt"
            tex="C"
            tok="C"
            log
            value={cVal}
            min={0.05}
            max={50}
            format={(v) => (v >= 10 ? v.toFixed(1) : v.toFixed(2))}
            onChange={setCVal}
          />

          <Segmented
            value={addClass}
            onChange={setAddClass}
            options={[
              { value: "1", label: "+ Thêm lớp +1 (Xanh)" },
              { value: "-1", label: "+ Thêm lớp −1 (Cam)" },
            ]}
          />

          <div className="space-y-2 px-2 pt-1">
            <Toggle
              label="Bật điểm ngoại lai cực đoan"
              checked={withOutlier}
              onChange={setWithOutlier}
            />
            <Toggle
              label="Hiện đoạn vi phạm lề ξₙ"
              checked={showSlacks}
              onChange={setShowSlacks}
            />
          </div>

          <p className="px-2 text-[12px] leading-relaxed text-muted">
            Vòng vàng cam biểu thị <strong>Support Vectors</strong> (<Tex>{"\\alpha_n > 0"}</Tex>). Điểm nằm trên vỉa
            hè thỏa <Tex>{"0 < \\alpha_n < C"}</Tex>; điểm vi phạm lề bị khóa trần <Tex>{"\\alpha_n = C"}</Tex>.
          </p>
        </>
      }
      stats={[
        {
          label: "Bề rộng lề 2/‖w‖₂",
          value: svm && Number.isFinite(svm.marginWidth) ? fmt(svm.marginWidth, 3) : "—",
          tok: "reg",
          color: GREEN,
        },
        {
          label: "Tổng vi phạm ∑ξₙ",
          value: svm ? fmt(sumXi, 3) : "—",
          tok: "xi",
          color: CORAL,
        },
        {
          label: "Điểm sai lớp (ξₙ > 1)",
          value: svm ? `${misclassifiedCount} điểm` : "—",
          color: CORAL,
        },
        {
          label: "Support Vectors",
          value: svm ? `${svm.supportIndices.length} / ${activePoints.length}` : "—",
          tok: "alpha",
          color: AMBER,
        },
        {
          label: "Mục tiêu gốc P*",
          value: svm ? fmt(svm.primalObj, 3) : "—",
          tok: "C",
          color: PURPLE,
        },
      ]}
    >
      <svg
        ref={svgRef}
        viewBox={`0 0 ${VB} ${VB}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        className="block aspect-square w-full cursor-crosshair touch-none select-none"
      >
        <defs>
          <clipPath id="soft-svm-clip">
            <rect x={PAD} y={PAD} width={VB - 2 * PAD} height={VB - 2 * PAD} />
          </clipPath>
        </defs>

        {/* Coordinate grid */}
        {Array.from({ length: 11 }, (_, i) => (
          <g key={i}>
            <line
              x1={sx(i)}
              y1={sy(0)}
              x2={sx(i)}
              y2={sy(10)}
              stroke="var(--line)"
              strokeWidth={i === 0 ? 1.3 : 0.7}
            />
            <line
              x1={sx(0)}
              y1={sy(i)}
              x2={sx(10)}
              y2={sy(i)}
              stroke="var(--line)"
              strokeWidth={i === 0 ? 1.3 : 0.7}
            />
            {i % 2 === 0 && (
              <>
                <text x={sx(i)} y={sy(0) + 15} textAnchor="middle" className="fill-muted font-mono text-[10px]">
                  {i}
                </text>
                <text x={sx(0) - 9} y={sy(i) + 3} textAnchor="end" className="fill-muted font-mono text-[10px]">
                  {i}
                </text>
              </>
            )}
          </g>
        ))}

        <g clipPath="url(#soft-svm-clip)">
          {/* Shaded margin street */}
          {streetPoly.length >= 3 && (
            <polygon
              points={streetPoly.map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ")}
              fill="var(--green)"
              fillOpacity={hiStreet ? 0.2 : 0.1}
              className="transition-[fill-opacity] duration-300"
            />
          )}

          {/* Margin gutters +1 and -1 */}
          {posMargin && (
            <line
              x1={sx(posMargin[0].x)}
              y1={sy(posMargin[0].y)}
              x2={sx(posMargin[1].x)}
              y2={sy(posMargin[1].y)}
              stroke="var(--accent)"
              strokeWidth={1.4}
              strokeDasharray="5 4"
            />
          )}
          {negMargin && (
            <line
              x1={sx(negMargin[0].x)}
              y1={sy(negMargin[0].y)}
              x2={sx(negMargin[1].x)}
              y2={sy(negMargin[1].y)}
              stroke="var(--coral)"
              strokeWidth={1.4}
              strokeDasharray="5 4"
            />
          )}

          {/* Decision hyperplane w^T x + b = 0 */}
          {centerLine && (
            <line
              x1={sx(centerLine[0].x)}
              y1={sy(centerLine[0].y)}
              x2={sx(centerLine[1].x)}
              y2={sy(centerLine[1].y)}
              stroke="var(--ink)"
              strokeWidth={hiStreet ? 3.2 : 2.3}
              className="transition-[stroke-width] duration-300"
            />
          )}

          {/* Slack segments xi_n > 0 */}
          {svm &&
            (showSlacks || hiSlack) &&
            activePoints.map((pt, idx) => {
              const xiVal = svm.xi[idx];
              if (xiVal <= 0.02) return null;
              const foot = projectToMarginLine(pt.x1, pt.x2, pt.y, svm.w, svm.b);
              return (
                <g key={`xi-${pt.id}`}>
                  <line
                    x1={sx(pt.x1)}
                    y1={sy(pt.x2)}
                    x2={sx(foot.x)}
                    y2={sy(foot.y)}
                    stroke="var(--coral)"
                    strokeWidth={hiSlack ? 2.6 : 1.7}
                    strokeDasharray="3 2"
                  />
                  {xiVal > 0.25 && (
                    <text
                      x={(sx(pt.x1) + sx(foot.x)) / 2 + 5}
                      y={(sy(pt.x2) + sy(foot.y)) / 2 - 4}
                      className="fill-coral font-mono text-[9.5px] font-semibold"
                    >
                      ξ={xiVal.toFixed(2)}
                    </text>
                  )}
                </g>
              );
            })}
        </g>

        {/* Data points */}
        {activePoints.map((pt, idx) => {
          const isSV = svm?.supportIndices.includes(idx) ?? false;
          const isMarginSV = svm?.marginSupportIndices.includes(idx) ?? false;
          const isOutlier = pt.id === EXTREME_OUTLIER.id;

          return (
            <g key={pt.id}>
              {isSV && (
                <circle
                  cx={sx(pt.x1)}
                  cy={sy(pt.x2)}
                  r={hiSV ? 12.5 : 10}
                  fill="none"
                  stroke={isMarginSV ? "var(--green)" : "var(--amber)"}
                  strokeWidth={hiSV ? 2.6 : 2}
                  strokeDasharray={isMarginSV ? undefined : "3 2"}
                />
              )}
              <circle
                data-id={pt.id}
                cx={sx(pt.x1)}
                cy={sy(pt.x2)}
                r={isOutlier ? 7 : 6}
                fill={pt.y === 1 ? "var(--accent)" : "var(--coral)"}
                stroke="var(--surface)"
                strokeWidth={2}
                className={isOutlier ? "cursor-not-allowed" : "cursor-grab"}
              />
              {isOutlier && (
                <text
                  x={sx(pt.x1) + 10}
                  y={sy(pt.x2) + 4}
                  className="fill-coral font-mono text-[10px] font-semibold"
                >
                  ngoại lai
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </LabShell>
  );
}

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Hard-margin SVM của chương trước có một điểm yếu chí mạng: chỉ cần <strong>một điểm nhiễu</strong> lọt sang phần
        sân đối phương làm dữ liệu không còn khả phân tuyến tính, bài toán tối ưu lập tức{" "}
        <strong>vô nghiệm</strong>! Ngay cả khi vẫn tách được, một điểm ngoại lai đứng sát ranh giới cũng ép con đường lề
        thu hẹp chỉ còn bằng sợi chỉ — dẫn đến quá khớp nghiêm trọng.
      </P>
      <P>
        <strong>SVM lề mềm (Soft-margin SVM)</strong> của Cortes &amp; Vapnik (1995) giải quyết triệt để bằng cách cấp
        cho mỗi điểm một “giấy phép vi phạm có thu phí” là biến bù <Tex>{"\\xi_n \\ge 0"}</Tex>, và dùng hằng số{" "}
        <Tex>{"C > 0"}</Tex> điều chỉnh mức phí phạt trên mỗi đơn vị vi phạm.
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Ý nghĩa hình học 3 miền giá trị của biến bù ξₙ",
      tex: "\\xi_n = 0 \\;(\\text{an toàn}),\\quad 0 < \\xi_n < 1 \\;(\\text{trong lề}),\\quad \\xi_n > 1 \\;(\\text{sai lớp})",
      body: "Nếu ξₙ = 0: điểm đứng đúng ngoài hoặc trên vỉa hè. Nếu 0 < ξₙ < 1: điểm lấn vào lòng đường nhưng vẫn đúng phía siêu phẳng phân chia. Nếu ξₙ > 1: điểm đã vượt qua đường giữa sang lãnh thổ lớp đối diện (bị phân lớp sai)!",
    },
    {
      title: "Vai trò chặn trần 0 ≤ αₙ ≤ C trong bài toán Đối ngẫu",
      tex: "\\max_{\\mathbf{0} \\le \\boldsymbol{\\alpha} \\le C\\mathbf{1}} \\sum_n \\alpha_n - \\tfrac{1}{2}\\sum_{n,m}\\alpha_n\\alpha_m y_n y_m \\mathbf{x}_n^T\\mathbf{x}_m",
      body: "Điều bất ngờ đẹp nhất: bài toán đối ngẫu của Soft-margin giống hệt Hard-margin, chỉ thêm duy nhất cận trên αₙ ≤ C! Nhờ bị khóa trần ở C, một điểm ngoại lai cực đoan không bao giờ có sức kéo vô hạn làm lật siêu phẳng.",
    },
    {
      title: "Phân loại 3 nhóm mẫu theo KKT đối ngẫu",
      tex: "\\alpha_n = 0 \\implies \\xi_n = 0;\\quad 0 < \\alpha_n < C \\implies y_n z_n = 1;\\quad \\alpha_n = C \\implies \\xi_n \\ge 0",
      body: "Các Support Vectors tự do (0 < αₙ < C) nằm chính xác trên hai mép vỉa hè ±1 nên được dùng để tính hệ số chặn b. Các Support Vectors chạm trần (αₙ = C) là những điểm đã lấn vào lề hoặc sai lớp.",
    },
    {
      title: "Sự tương đương với Hàm mất mát Bản lề (Hinge Loss)",
      tex: "\\xi_n^* = \\max\\big(0,\\, 1 - y_n(\\mathbf{w}^T\\mathbf{x}_n + b)\\big)",
      body: "Bỏ ràng buộc để đưa về bài toán không ràng buộc, Soft-margin SVM chính là tối thiểu hóa tổng Hinge Loss cộng điều chuẩn Ridge L₂ — kết nối trực tiếp lý thuyết hình học lề cực đại với khuôn khổ Loss + Regularization!",
    },
  ],
  formulas: [
    {
      title: "Bài toán Gốc (Primal QP) của Soft-Margin SVM",
      caption: "Rê chuột lên C và ξₙ để làm nổi bật các đoạn vi phạm lề trên mặt phẳng Lab",
      tex: "\\min_{\\mathbf{w}, b, \\boldsymbol{\\xi}\\ge \\mathbf{0}} \\; \\tok{reg}{\\frac{1}{2}\\|\\mathbf{w}\\|_2^2} + \\tok{C}{C}\\sum_{n=1}^N \\tok{xi}{\\xi_n} \\quad\\text{s.t.}\\quad \\tok{fmargin}{y_n(\\mathbf{w}^T\\mathbf{x}_n + b) \\ge 1 - \\xi_n}",
      tokens,
      why: [
        {
          question: <>Tại sao ta phạt tổng bậc nhất <Tex>{"\\sum_n \\xi_n"}</Tex> (chuẩn <Tex>{"L_1"}</Tex> của vector bù) thay vì tổng bình phương <Tex>{"\\sum_n \\xi_n^2"}</Tex>?</>,
          answer: (
            <>
              Có hai lý do sâu sắc: (1) Phạt bậc nhất <Tex>{"\\xi_n"}</Tex> ít bị bóp méo bởi các điểm ngoại lai nằm quá
              xa (tương tự MAE bền vững hơn MSE), và quan trọng hơn (2) đạo hàm của <Tex>{"C\\xi_n"}</Tex> tạo ra cận
              trên hằng số <Tex>{"\\alpha_n \\le C"}</Tex> kèm tính thưa (rất nhiều điểm có <Tex>{"\\xi_n = 0"}</Tex>{" "}
              tuyệt đối)!
            </>
          ),
        },
        {
          question: <>Tại sao <Tex>{"\\sum_{n=1}^N \\xi_n"}</Tex> lại là cận trên lồi của số lượng mẫu bị phân loại sai?</>,
          answer: (
            <>
              Mỗi mẫu bị phân loại sai có <Tex>{"y_n(\\mathbf{w}^T\\mathbf{x}_n+b) \\le 0"}</Tex>, nên bắt buộc phải có{" "}
              <Tex>{"\\xi_n \\ge 1"}</Tex>. Do hàm đếm lỗi 0–1 bậc thang không lồi và đạo hàm bằng 0 khắp nơi (NP-hard
              khi tối ưu), tổng <Tex>{"\\sum \\xi_n"}</Tex> đóng vai trò <strong>bao lồi trơn từng khúc</strong> khả thi
              nhất cho số lỗi phân lớp!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính biến bù ξₙ và xác định trạng thái của 3 điểm dữ liệu",
          scenario: (
            <>
              Cho siêu phẳng <Tex>{"w_1 x_1 + w_2 x_2 + b = 2x_1 - 4 = 0"}</Tex> (<Tex>{"\\mathbf{w}=[2,0]^T, b=-4"}</Tex>
              ). Tính <Tex>{"\\xi_n"}</Tex> cho 3 mẫu: A <Tex>{"(3, 1, y=+1)"}</Tex>, B <Tex>{"(2.2, 0, y=+1)"}</Tex>, C{" "}
              <Tex>{"(1.5, 2, y=+1)"}</Tex>.
            </>
          ),
          steps: [
            <>Mẫu A: <Tex>{"y_A(\\mathbf{w}^T\\mathbf{x}_A+b) = +1(6 - 4) = 2 \\ge 1 \\implies \\xi_A = 0"}</Tex> (đứng an toàn ngoài lề).</>,
            <>Mẫu B: <Tex>{"y_B(\\mathbf{w}^T\\mathbf{x}_B+b) = +1(4.4 - 4) = 0.4 \\implies \\xi_B = 1 - 0.4 = 0.6 \\in (0,1)"}</Tex> (lấn vào lề nhưng vẫn phân lớp đúng).</>,
            <>Mẫu C: <Tex>{"y_C(\\mathbf{w}^T\\mathbf{x}_C+b) = +1(3 - 4) = -1.0 \\implies \\xi_C = 1 - (-1.0) = 2.0 > 1"}</Tex> (đã bị phân lớp sai).</>,
          ],
          result: <>Tổng vi phạm <Tex>{"\\sum \\xi_n = 0 + 0.6 + 2.0 = 2.6"}</Tex>, trong đó chỉ duy nhất mẫu C bị phân loại sai.</>,
        },
        {
          title: "So sánh trực tiếp lựa chọn giữa hai siêu phẳng khi đổi C",
          scenario: (
            <>
              Phương án H1 (lề rộng, chấp nhận 1 điểm nhiễu) có <Tex>{"\\|\\mathbf{w}\\|_2 = 1,\\; \\sum \\xi_n = 1.5"}</Tex>.
              Phương án H2 (lề hẹp để ép không sai điểm nào) có <Tex>{"\\|\\mathbf{w}\\|_2 = 4,\\; \\sum \\xi_n = 0"}</Tex>.
              Phương án nào thắng khi <Tex>{"C = 0.5"}</Tex> và khi <Tex>{"C = 10"}</Tex>?
            </>
          ),
          steps: [
            <>Khi <Tex>{"C = 0.5"}</Tex>: <Tex>{"P(\\text{H1}) = 0.5(1^2) + 0.5(1.5) = 1.25"}</Tex>, còn <Tex>{"P(\\text{H2}) = 0.5(4^2) + 0 = 8.0"}</Tex> → H1 thắng áp đảo!</>,
            <>Khi <Tex>{"C = 10"}</Tex>: <Tex>{"P(\\text{H1}) = 0.5 + 10(1.5) = 15.5"}</Tex>, còn <Tex>{"P(\\text{H2}) = 8.0 + 0 = 8.0"}</Tex> → H2 thắng!</>,
          ],
          result: <><Tex>{"C"}</Tex> nhỏ chọn H1 (lề rộng <Tex>{"2/1 = 2"}</Tex>); <Tex>{"C"}</Tex> lớn chọn H2 (lề hẹp <Tex>{"2/4 = 0.5"}</Tex>).</>,
        },
      ],
    },
    {
      title: "Bài toán Đối ngẫu Ràng buộc Hộp (Box-Constrained Dual)",
      caption: "Chỉ khác Hard-margin duy nhất ở điều kiện chặn trần αₙ ≤ C",
      tex: "\\max_{\\tok{alpha}{\\mathbf{0} \\le \\boldsymbol{\\alpha} \\le \\tok{C}{C}\\mathbf{1}}} \\; \\sum_{n=1}^N \\alpha_n - \\frac{1}{2}\\sum_{n=1}^N\\sum_{m=1}^N \\alpha_n \\alpha_m y_n y_m \\mathbf{x}_n^T\\mathbf{x}_m \\quad\\text{s.t.}\\quad \\sum_{n=1}^N \\alpha_n y_n = 0",
      tokens,
      why: [
        {
          question: <>Tại sao biến bù <Tex>{"\\xi_n"}</Tex> hoàn toàn biến mất khỏi hàm đối ngẫu nhưng lại để lại dấu vết <Tex>{"\\alpha_n \\le C"}</Tex>?</>,
          answer: (
            <>
              Khi lập hàm Lagrange <Tex>{"\\mathcal{L} = \\frac{1}{2}\\|\\mathbf{w}\\|_2^2 + C\\sum \\xi_n - \\sum \\alpha_n[y_n(\\mathbf{w}^T\\mathbf{x}_n+b)-1+\\xi_n] - \\sum \\mu_n \\xi_n"}</Tex>{" "}
              (với nhân tử <Tex>{"\\mu_n \\ge 0"}</Tex> cho <Tex>{"-\\xi_n \\le 0"}</Tex>), lấy đạo hàm theo{" "}
              <Tex>{"\\xi_n"}</Tex> bằng 0 cho ra <Tex>{"C - \\alpha_n - \\mu_n = 0 \\iff \\alpha_n = C - \\mu_n"}</Tex>.
              Vì <Tex>{"\\mu_n \\ge 0"}</Tex> nên <Tex>{"\\alpha_n \\le C"}</Tex>, đồng thời toàn bộ các số hạng chứa{" "}
              <Tex>{"\\xi_n"}</Tex> tự triệt tiêu sạch sẽ!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Suy ra trạng thái điểm dữ liệu từ giá trị nhân tử αₙ*",
          scenario: (
            <>
              Sau khi huấn luyện SVM với <Tex>{"C = 2.0"}</Tex>, ta thu được 3 điểm có <Tex>{"\\alpha_1^* = 0"}</Tex>,{" "}
              <Tex>{"\\alpha_2^* = 0.8"}</Tex>, <Tex>{"\\alpha_3^* = 2.0"}</Tex>. Cho biết vị trí hình học của từng điểm.
            </>
          ),
          steps: [
            <>Điểm 1 (<Tex>{"\\alpha_1^* = 0"}</Tex>): Không phải Support Vector; nằm phía ngoài lề an toàn (<Tex>{"\\xi_1^* = 0"}</Tex>).</>,
            <>Điểm 2 (<Tex>{"0 < \\alpha_2^* < C"}</Tex>): Do <Tex>{"\\mu_2^* = C - \\alpha_2^* = 1.2 > 0"}</Tex>, theo độ lệch bù KKT <Tex>{"\\mu_2^*\\xi_2^*=0 \\implies \\xi_2^* = 0"}</Tex>; mặt khác <Tex>{"\\alpha_2^* > 0 \\implies y_2(\\mathbf{w}^T\\mathbf{x}_2+b) = 1"}</Tex> — nằm đúng trên vạch biên lề!</>,
            <>Điểm 3 (<Tex>{"\\alpha_3^* = C = 2.0"}</Tex>): Support Vector bị chặn trần (<Tex>{"\\mu_3^* = 0"}</Tex>) — có thể đã lấn vào trong lề (<Tex>{"\\xi_3^* \\ge 0"}</Tex>).</>,
          ],
          result: <>Khi tính hệ số chặn <Tex>{"b = y_n - \\mathbf{w}^T\\mathbf{x}_n"}</Tex>, ta <strong>chỉ được dùng các điểm tự do như Điểm 2</strong> (<Tex>{"0 < \\alpha_n^* < C"}</Tex>).</>,
        },
        {
          title: "Giới hạn ảnh hưởng của điểm ngoại lai nhờ trần C",
          scenario: (
            <>
              Giả sử 1 điểm nhiễu <Tex>{"\\mathbf{x}_{\\text{bad}}"}</Tex> có nhãn sai. Công thức phục hồi pháp tuyến là{" "}
              <Tex>{"\\mathbf{w}^* = \\sum_n \\alpha_n^* y_n \\mathbf{x}_n"}</Tex>. Điều gì xảy ra khi{" "}
              <Tex>{"C = 0.1"}</Tex>?
            </>
          ),
          steps: [
            <>Do bị phân loại sai nên <Tex>{"\\xi_{\\text{bad}} > 1 > 0 \\implies \\mu_{\\text{bad}}^* = 0 \\implies \\alpha_{\\text{bad}}^* = C = 0.1"}</Tex>.</>,
            <>Đóng góp tối đa của điểm nhiễu vào <Tex>{"\\mathbf{w}^*"}</Tex> bị khóa cứng ở độ lớn <Tex>{"0.1\\|\\mathbf{x}_{\\text{bad}}\\|_2"}</Tex>.</>,
          ],
          result: <>Nhờ rào chắn <Tex>{"C = 0.1"}</Tex>, 1 điểm nhiễu không thể thắng được hợp lực của hàng chục điểm đúng để làm lệch hướng <Tex>{"\\mathbf{w}^*"}</Tex>.</>,
        },
      ],
    },
    {
      title: "Dạng Tối ưu Không Ràng buộc: Hinge Loss + Điều chuẩn L₂",
      caption: "Cầu nối đưa SVM về cùng ngôn ngữ Gradient Descent với Logistic Regression & Neural Networks",
      tex: "J(\\mathbf{w}, b) = \\sum_{n=1}^N \\tok{hinge}{\\max\\big(0,\\, 1 - y_n(\\mathbf{w}^T\\mathbf{x}_n + b)\\big)} + \\frac{\\tok{lam}{\\lambda}}{2}\\|\\mathbf{w}\\|_2^2, \\qquad \\tok{lam}{\\lambda} = \\frac{1}{\\tok{C}{C}}",
      tokens,
      why: [
        {
          question: <>Tại sao <Tex>{"C"}</Tex> trong SVM lại đóng vai trò <strong>nghịch đảo</strong> với hệ số điều chuẩn <Tex>{"\\lambda"}</Tex> trong Ridge / Logistic Regression?</>,
          answer: (
            <>
              Chia toàn bộ hàm mục tiêu gốc <Tex>{"\\frac{1}{2}\\|\\mathbf{w}\\|_2^2 + C\\sum \\xi_n"}</Tex> cho hằng số
              dương <Tex>{"C"}</Tex> (không làm thay đổi điểm cực tiểu!), ta thu được{" "}
              <Tex>{"\\sum \\xi_n + \\frac{1}{2C}\\|\\mathbf{w}\\|_2^2"}</Tex>. Đặt <Tex>{"\\lambda = 1/C"}</Tex>:{" "}
              <Tex>{"C"}</Tex> càng nhỏ tức là phạt điều chuẩn <Tex>{"\\lambda"}</Tex> càng mạnh (chống overfitting)!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "So sánh Hinge Loss và Logistic Loss tại cùng một điểm đã phân lớp đúng rõ rệt",
          scenario: (
            <>
              Giả sử mẫu lớp <Tex>{"y = +1"}</Tex> có điểm số <Tex>{"z = \\mathbf{w}^T\\mathbf{x} + b = 3.0"}</Tex>. Tính
              Hinge Loss và Logistic Loss <Tex>{"\\ln(1 + e^{-yz})"}</Tex>.
            </>
          ),
          steps: [
            <>Hinge Loss: <Tex>{"\\max(0,\\, 1 - 1\\cdot 3.0) = \\max(0,\\, -2.0) = 0"}</Tex> (bằng 0 tuyệt đối, đạo hàm bằng 0!).</>,
            <>Logistic Loss: <Tex>{"\\ln(1 + e^{-3}) \\approx \\ln(1.0498) \\approx 0.0486 > 0"}</Tex> (vẫn khác 0 và tiếp tục đẩy <Tex>{"\\mathbf{w}"}</Tex>).</>,
          ],
          result: <>Hinge Loss tạo ra vùng “hài lòng tuyệt đối” khi <Tex>{"y_n z_n \\ge 1"}</Tex>, đó là lý do nghiệm SVM có tính thưa (chỉ phụ thuộc các Support Vectors).</>,
        },
        {
          title: "Tính sub-gradient của Hinge Loss để cập nhật SGD (Thuật toán Pegasos)",
          scenario: (
            <>
              Với <Tex>{"\\lambda = 0.2"}</Tex> và 1 mẫu <Tex>{"\\mathbf{x}=[1, 2]^T,\\, y=-1"}</Tex>, tại{" "}
              <Tex>{"\\mathbf{w}=[1, 0]^T,\\, b=0"}</Tex>, hãy tính đạo hàm dưới (sub-gradient) theo <Tex>{"\\mathbf{w}"}</Tex>.
            </>
          ),
          steps: [
            <>Kiểm tra lề hàm: <Tex>{"y(\\mathbf{w}^T\\mathbf{x}+b) = -1(1) = -1 < 1"}</Tex> (đang nằm ở nhánh dương của hàm max).</>,
            <>Trên nhánh dương <Tex>{"1 - y\\mathbf{w}^T\\mathbf{x} + \\frac{\\lambda}{2}\\|\\mathbf{w}\\|_2^2"}</Tex>, gradient theo <Tex>{"\\mathbf{w}"}</Tex> là <Tex>{"-y\\mathbf{x} + \\lambda\\mathbf{w}"}</Tex>.</>,
            <>Thay số: <Tex>{"\\mathbf{g} = -(-1)[1, 2]^T + 0.2[1, 0]^T = [1.2,\\, 2.0]^T"}</Tex>.</>,
          ],
          result: <>Sub-gradient bằng <Tex>{"[1.2,\\, 2.0]^T"}</Tex> — cho phép huấn luyện Linear SVM trên hàng triệu văn bản bằng Mini-batch SGD cực nhanh!</>,
        },
      ],
    },
  ],
  lab: <SoftMarginSvmLab />,
  experiments: [
    <>Bấm nút <strong>Lề rộng (C=0.12)</strong> rồi bấm <strong>Khắt khe (C=25)</strong>: quan sát độ rộng dải xanh lá <Tex>{"2/\\|\\mathbf{w}\\|_2"}</Tex> co hẹp mạnh và siêu phẳng xoay nghiêng hẳn chỉ để chiều lòng 1 điểm ngoại lai!</>,
    <>Tắt <strong>Bật điểm ngoại lai cực đoan</strong> khi <Tex>{"C = 25"}</Tex> vs khi <Tex>{"C = 0.2"}</Tex>: bạn sẽ thấy ở <Tex>{"C = 0.2"}</Tex> siêu phẳng gần như không thèm nhúc nhích trước nhiễu.</>,
    <>Rê chuột vào ký hiệu <Tex>{"\\xi_n"}</Tex> trên công thức: các đoạn chiếu vuông góc đứt nét màu cam từ điểm vi phạm về vạch lề đúng lớp của nó sẽ sáng rõ.</>,
    <>Quan sát sự khác biệt giữa vòng tròn nét liền màu xanh lá (<Tex>{"0 < \\alpha_n < C"}</Tex> nằm ngay mép lề) và vòng đứt nét vàng cam (<Tex>{"\\alpha_n = C"}</Tex> đã vượt vào vùng vi phạm).</>,
  ],
  applications: [
    {
      field: "Xử lý ngôn ngữ tự nhiên",
      title: "Phân loại văn bản nhiều chiều (LinearSVC)",
      formulaLink: "\\min_{\\mathbf{w}} \\tfrac{1}{2}\\|\\mathbf{w}\\|_2^2 + C\\sum \\max(0, 1 - y_n\\mathbf{w}^T\\mathbf{x}_n)",
      description: "Trên đặc trưng TF-IDF hàng chục nghìn từ vựng, dữ liệu gần như tách tuyến tính kèm vài nhãn gán nhầm; Linear Soft-margin SVM là baseline cực mạnh, nhanh và kháng quá khớp.",
    },
    {
      field: "Y sinh & Tin sinh học",
      title: "Chẩn đoán biểu hiện Gen (Microarray) ít mẫu",
      formulaLink: "N \\ll d,\\quad \\lambda = 1/C",
      description: "Khi chỉ có N = 100 bệnh nhân nhưng mỗi người có d = 20,000 gen, điều chuẩn lề rộng (C nhỏ) ngăn mô hình học thuộc lòng nhiễu đo đạc sinh học.",
    },
    {
      field: "Thị giác máy tính cổ điển",
      title: "Bộ phát hiện người đi bộ HOG + Linear SVM",
      formulaLink: "f(\\mathbf{x}) = \\mathbf{w}^T\\phi_{\\text{HOG}}(\\mathbf{x}) + b",
      description: "Kiến trúc Dalal–Triggs nổi tiếng quét cửa sổ trượt thời gian thực nhờ tổng hợp toàn bộ các Support Vectors thành một vector mẫu w duy nhất.",
    },
  ],
  exercises: [
    {
      title: "Chứng minh bài toán Đối ngẫu của Soft-margin SVM làm triệt tiêu biến bù ξₙ",
      kind: "Bản chất & Chứng minh",
      formulaTex: "0 \\le \\alpha_n \\le C",
      sourceNote: "Chứng minh trọng tâm Bài 20 machinelearningcoban.com",
      problem: (
        <>
          Viết hàm Lagrange cho bài toán Soft-margin SVM với nhân tử <Tex>{"\\alpha_n \\ge 0"}</Tex> (cho ràng buộc lề) và{" "}
          <Tex>{"\\mu_n \\ge 0"}</Tex> (cho ràng buộc <Tex>{"-\\xi_n \\le 0"}</Tex>). Tính đạo hàm riêng theo{" "}
          <Tex>{"\\mathbf{w}, b, \\xi_n"}</Tex> để suy ra bài toán đối ngẫu.
        </>
      ),
      hint: <>Gom tất cả các số hạng nhân với <Tex>{"\\xi_n"}</Tex> lại với nhau trước khi lấy đạo hàm.</>,
      solutionSteps: [
        <>Lập hàm Lagrange: <Tex>{"\\mathcal{L} = \\frac{1}{2}\\|\\mathbf{w}\\|_2^2 + \\sum_n (C - \\alpha_n - \\mu_n)\\xi_n - \\sum_n \\alpha_n y_n(\\mathbf{w}^T\\mathbf{x}_n + b) + \\sum_n \\alpha_n"}</Tex>.</>,
        <>Điều kiện dừng KKT: <Tex>{"\\nabla_{\\mathbf{w}}\\mathcal{L} = \\mathbf{w} - \\sum_n \\alpha_n y_n\\mathbf{x}_n = \\mathbf{0}"}</Tex>; <Tex>{"\\frac{\\partial\\mathcal{L}}{\\partial b} = -\\sum_n \\alpha_n y_n = 0"}</Tex>; và <Tex>{"\\frac{\\partial\\mathcal{L}}{\\partial \\xi_n} = C - \\alpha_n - \\mu_n = 0"}</Tex>.</>,
        <>Thế <Tex>{"C - \\alpha_n - \\mu_n = 0"}</Tex> ngược vào <Tex>{"\\mathcal{L}"}</Tex>, cụm <Tex>{"\\sum (C-\\alpha_n-\\mu_n)\\xi_n"}</Tex> biến mất hoàn toàn!</>,
        <>Vì <Tex>{"\\alpha_n \\ge 0"}</Tex> và <Tex>{"\\mu_n = C - \\alpha_n \\ge 0"}</Tex>, điều kiện khả thi đối ngẫu thu gọn thành <Tex>{"0 \\le \\alpha_n \\le C"}</Tex>.</>,
      ],
      finalAnswer: <>Hàm đối ngẫu là <Tex>{"g(\\boldsymbol{\\alpha}) = \\sum_n \\alpha_n - \\frac{1}{2}\\sum_{n,m}\\alpha_n\\alpha_m y_n y_m \\mathbf{x}_n^T\\mathbf{x}_m"}</Tex> với miền ràng buộc hộp <Tex>{"0 \\le \\alpha_n \\le C"}</Tex> và <Tex>{"\\sum_n \\alpha_n y_n = 0"}</Tex>.</>,
    },
    {
      title: "Tính giá trị mục tiêu Soft-margin & đếm lỗi từ điểm số dự đoán",
      kind: "Tính toán",
      formulaTex: "\\xi_n = \\max(0, 1 - y_n z_n)",
      sourceNote: "Bài tập áp dụng Hinge Loss",
      problem: (
        <>
          Cho mô hình có <Tex>{"\\mathbf{w} = [1.2,\\, -1.6]^T"}</Tex>, <Tex>{"C = 2"}</Tex> và 4 mẫu có tích{" "}
          <Tex>{"y_n(\\mathbf{w}^T\\mathbf{x}_n + b)"}</Tex> lần lượt bằng <Tex>{"1.8,\\; 0.7,\\; 1.0,\\; -0.4"}</Tex>. Hãy
          tính bề rộng lề, từng biến bù <Tex>{"\\xi_n"}</Tex>, số mẫu bị phân lớp sai và giá trị hàm mục tiêu gốc.
        </>
      ),
      hint: <>Tính <Tex>{"\\|\\mathbf{w}\\|_2 = \\sqrt{1.2^2 + (-1.6)^2}"}</Tex> trước.</>,
      solutionSteps: [
        <>Chuẩn pháp tuyến: <Tex>{"\\|\\mathbf{w}\\|_2 = \\sqrt{1.44 + 2.56} = \\sqrt{4} = 2.0"}</Tex>, suy ra bề rộng lề <Tex>{"\\frac{2}{\\|\\mathbf{w}\\|_2} = 1.0"}</Tex>.</>,
        <>Tính <Tex>{"\\xi_n = \\max(0, 1 - y_n z_n)"}</Tex>: <Tex>{"\\xi_1 = 0"}</Tex>, <Tex>{"\\xi_2 = 0.3"}</Tex>, <Tex>{"\\xi_3 = 0"}</Tex>, <Tex>{"\\xi_4 = 1.4"}</Tex> (tổng <Tex>{"\\sum \\xi_n = 1.7"}</Tex>).</>,
        <>Chỉ mẫu thứ 4 có <Tex>{"y_4 z_4 = -0.4 < 0"}</Tex> (tức <Tex>{"\\xi_4 > 1"}</Tex>) nên có <strong>1 mẫu bị phân lớp sai</strong>.</>,
        <>Giá trị mục tiêu gốc: <Tex>{"\\frac{1}{2}\\|\\mathbf{w}\\|_2^2 + C\\sum \\xi_n = \\frac{1}{2}(4) + 2(1.7) = 2 + 3.4 = 5.4"}</Tex>.</>,
      ],
      finalAnswer: <>Bề rộng lề = <strong>1.0</strong>, <Tex>{"\\boldsymbol{\\xi} = [0,\\, 0.3,\\, 0,\\, 1.4]"}</Tex>, <strong>1 mẫu sai lớp</strong>, hàm mục tiêu = <strong>5.4</strong>.</>,
    },
    {
      title: "Bẫy chọn siêu tham số: Dùng C khổng lồ trên tập huấn luyện nhiễu",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "C \\to +\\infty \\implies \\lambda = 1/C \\to 0",
      sourceNote: "Kinh nghiệm Cross-Validation với SVM",
      problem: (
        <>
          Khi tune SVM bằng Grid Search, một học viên thấy <Tex>{"C = 10{,}000"}</Tex> đạt độ chính xác tập Train 100%,
          trong khi <Tex>{"C = 1"}</Tex> chỉ đạt Train 94% (nhưng Validation đạt 93.5% so với 86% của{" "}
          <Tex>{"C = 10{,}000"}</Tex>). Hãy giải thích hiện tượng này qua góc nhìn hình học lề và biến bù.
        </>
      ),
      hint: <>Liên hệ độ rộng lề <Tex>{"2/\\|\\mathbf{w}\\|_2"}</Tex> với độ nhạy cảm trước nhiễu trên dữ liệu kiểm thử mới.</>,
      solutionSteps: [
        <>Khi <Tex>{"C = 10{,}000"}</Tex>, mô hình gần như trở về Hard-margin: nó không chấp nhận <Tex>{"\\xi_n > 0"}</Tex> nên buộc phải xoay nghiêng siêu phẳng và bóp lề cực hẹp để lách qua các điểm gán nhãn nhiễu.</>,
        <>Lề quá hẹp đồng nghĩa với <Tex>{"\\|\\mathbf{w}\\|_2"}</Tex> rất lớn: chỉ một biến động rất nhỏ của dữ liệu Test cũng làm <Tex>{"\\mathbf{w}^T\\mathbf{x}+b"}</Tex> đổi dấu (Variance cao — Overfitting).</>,
        <>Ngược lại <Tex>{"C = 1"}</Tex> chấp nhận 6% điểm nhiễu chịu phạt <Tex>{"\\xi_n"}</Tex> để giữ dải phân cách rộng rãi cho 94% dữ liệu chuẩn, giúp tổng quát hóa tốt hơn hẳn trên Validation (93.5%).</>,
      ],
      finalAnswer: <>Luôn chọn <Tex>{"C"}</Tex> theo <strong>Cross-Validation</strong> (thường thử dải mũ <Tex>{"10^{-2}, 10^{-1}, 1, 10, 100"}</Tex>) thay vì tối đa hóa độ chính xác tập Train.</>,
    },
  ],
  takeaways: [
    <>Soft-margin SVM nới lỏng điều kiện lề thành <Tex>{"y_n(\\mathbf{w}^T\\mathbf{x}_n+b) \\ge 1 - \\xi_n"}</Tex> (<Tex>{"\\xi_n \\ge 0"}</Tex>) để hoạt động ổn định trên cả dữ liệu chồng lấn và nhiễu.</>,
    <>Siêu tham số <Tex>{"C"}</Tex> điều khiển sự đánh đổi: <Tex>{"C"}</Tex> nhỏ cho lề rộng bền vững (ít overfitting); <Tex>{"C"}</Tex> lớn phạt gắt vi phạm và thu hẹp lề.</>,
    <>Trong không gian đối ngẫu, hiệu ứng duy nhất của biến bù là rào chắn hộp <Tex>{"0 \\le \\alpha_n \\le C"}</Tex> giúp kìm hãm sức kéo của ngoại lai.</>,
    <>Tối ưu Soft-margin SVM hoàn toàn tương đương với tối thiểu hóa <strong>Hinge Loss + Điều chuẩn <Tex>{"L_2"}</Tex></strong> (<Tex>{"\\lambda = 1/C"}</Tex>).</>,
  ],
};

export default function SoftMarginSvmLesson() {
  return <CompleteLesson data={data} />;
}
