"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Toggle } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  clipSvmLine,
  computeMarginStreetPolygon,
  solveLinearSVM,
  type SvmPoint2D,
} from "@/lib/ml/g5";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  margin: {
    label: "Độ rộng lề 2 / ‖w‖₂",
    desc: "Khoảng cách vuông góc giữa hai đường biên đứt nét wᵀx + b = +1 và wᵀx + b = −1.",
    live: "margin",
    color: GREEN,
  },
  w: {
    label: "Vector pháp tuyến w",
    desc: "Vuông góc với siêu phẳng phân chia; chuẩn ‖w‖₂ càng nhỏ thì con đường lề càng rộng.",
    live: "wvec",
    color: ACCENT,
  },
  normw: {
    label: "Chuẩn Euclid ‖w‖₂",
    desc: "Tỷ lệ nghịch với một nửa bề rộng lề (γ = 1 / ‖w‖₂).",
    live: "normw",
    color: ACCENT,
  },
  b: {
    label: "Hệ số chặn b (bias)",
    desc: "Đẩy tịnh tiến siêu phẳng phân chia mà không làm đổi góc nghiêng của w.",
    live: "b",
    color: PURPLE,
  },
  yn: {
    label: "Nhãn lớp yₙ ∈ {−1, +1}",
    desc: "Quy ước +1 và −1 (thay vì 0 và 1) để gộp hai điều kiện phân lớp thành một bất đẳng thức duy nhất.",
    color: CORAL,
  },
  xn: {
    label: "Điểm dữ liệu xₙ",
    desc: "Vector đặc trưng của mẫu huấn luyện thứ n.",
    live: "N",
    color: INK,
  },
  fmargin: {
    label: "Lề hàm yₙ(wᵀxₙ + b) ≥ 1",
    desc: "Bằng đúng 1 tại các Support Vectors trên vỉa hè, và lớn hơn 1 tại các điểm nằm sâu phía trong.",
    color: GREEN,
  },
  primal: {
    label: "Mục tiêu gốc ½‖w‖₂²",
    desc: "Hàm toàn phương lồi chặt theo w; bằng tổng các nhân tử tối ưu ∑αₙ* tại nghiệm.",
    live: "primal",
    color: ACCENT,
  },
  alpha: {
    label: "Nhân tử đối ngẫu αₙ ≥ 0",
    desc: "Chỉ khác 0 tại các Support Vectors (điểm có vòng sáng vàng cam trên Lab).",
    live: "nsv",
    color: AMBER,
  },
  kernel: {
    label: "Tích vô hướng xₙᵀxₘ",
    desc: "Mọi điểm dữ liệu chỉ tương tác qua tích vô hướng — cửa ngõ dẫn tới Kernel SVM phi tuyến.",
    color: PURPLE,
  },
  balance: {
    label: "Phương trình cân bằng lực ∑ αₙ yₙ = 0",
    desc: "Tổng lực đẩy từ các Support Vectors lớp +1 bằng hệt tổng lực đẩy từ lớp −1.",
    color: CORAL,
  },
};

/* ---------------- Initial & Random Separable Datasets ---------------- */

type LabPoint = SvmPoint2D & { id: number };

const INITIAL_POINTS: LabPoint[] = [
  // Class -1 (lower-left, 1 SV at id=1 + 5 interior points)
  { id: 1, x1: 3.2, x2: 4.2, y: -1 },
  { id: 2, x1: 1.5, x2: 2.1, y: -1 },
  { id: 3, x1: 2.1, x2: 4.7, y: -1 },
  { id: 4, x1: 3.9, x2: 1.8, y: -1 },
  { id: 5, x1: 1.9, x2: 3.3, y: -1 },
  { id: 6, x1: 4.3, x2: 2.6, y: -1 },
  // Class +1 (upper-right, 2 SVs at id=7,8 + 4 interior points)
  { id: 7, x1: 5.0, x2: 6.2, y: 1 },
  { id: 8, x1: 6.4, x2: 4.8, y: 1 },
  { id: 9, x1: 7.6, x2: 7.9, y: 1 },
  { id: 10, x1: 6.1, x2: 8.3, y: 1 },
  { id: 11, x1: 8.3, x2: 5.9, y: 1 },
  { id: 12, x1: 7.2, x2: 6.6, y: 1 },
];

function generateSeparablePoints(seed: number, startId: number): LabPoint[] {
  const rand = mulberry32(seed);
  const angle = (rand() - 0.5) * 1.1 + Math.PI / 4;
  const nx = Math.cos(angle);
  const ny = Math.sin(angle);
  const pts: LabPoint[] = [];
  let id = startId;

  for (let k = 0; k < 7; k++) {
    const dist = 1.3 + rand() * 2.4;
    const tang = (rand() - 0.5) * 5.2;
    const x1 = clamp(5 - dist * nx - tang * ny, 0.7, 9.3);
    const x2 = clamp(5 - dist * ny + tang * nx, 0.7, 9.3);
    pts.push({ id: id++, x1, x2, y: -1 });
  }
  for (let k = 0; k < 7; k++) {
    const dist = 1.3 + rand() * 2.4;
    const tang = (rand() - 0.5) * 5.2;
    const x1 = clamp(5 + dist * nx - tang * ny, 0.7, 9.3);
    const x2 = clamp(5 + dist * ny + tang * nx, 0.7, 9.3);
    pts.push({ id: id++, x1, x2, y: 1 });
  }
  return pts;
}

/* ---------------- Hard-Margin SVM Interactive Lab ---------------- */

const VB = 440;
const PAD = 34;
const S = (VB - 2 * PAD) / 10;
const BOX = { minX: 0, maxX: 10, minY: 0, maxY: 10 };

const sx = (x: number) => PAD + x * S;
const sy = (y: number) => VB - PAD - y * S;

function HardMarginSvmLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [points, setPoints] = useState<LabPoint[]>(INITIAL_POINTS);
  const [addClass, setAddClass] = useState<"1" | "-1">("1");
  const [showAlphas, setShowAlphas] = useState<boolean>(true);

  const nextId = useRef(100);
  const seedCounter = useRef(29);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragRef = useRef<{ id: number; x0: number; y0: number; moved: boolean } | null>(null);

  const svm = useMemo(() => solveLinearSVM(points, 1e5, 6000, 1e-6), [points]);

  useEffect(() => {
    store.setValues({
      N: String(points.length),
      wvec: svm ? `(${fmt(svm.w[0], 2)}, ${fmt(svm.w[1], 2)})` : "—",
      normw: svm ? fmt(svm.normW, 3) : "—",
      b: svm ? fmt(svm.b, 2) : "—",
      margin: svm && svm.isSeparable ? fmt(svm.marginWidth, 3) : "Không khả phân",
      primal: svm && svm.isSeparable ? fmt(0.5 * svm.normW * svm.normW, 3) : "—",
      nsv: svm && svm.isSeparable ? `${svm.supportIndices.length} điểm` : "—",
    });
  }, [store, points.length, svm]);

  const streetPolygonAttr = useMemo(() => {
    if (!svm || !svm.isSeparable) return "";
    const verts = computeMarginStreetPolygon(svm.w, svm.b, BOX);
    return verts.map((v) => `${sx(v.x).toFixed(2)},${sy(v.y).toFixed(2)}`).join(" ");
  }, [svm]);

  const svSet = useMemo(() => new Set(svm?.supportIndices ?? []), [svm]);

  const toData = (e: React.PointerEvent) => {
    const r = svgRef.current!.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * VB;
    const py = ((e.clientY - r.top) / r.height) * VB;
    return {
      x1: clamp((px - PAD) / S, 0.25, 9.75),
      x2: clamp((VB - PAD - py) / S, 0.25, 9.75),
      px,
      py,
    };
  };

  const onDown = (e: React.PointerEvent<SVGSVGElement>) => {
    const targetEl = e.target as Element;
    const idAttr = targetEl.getAttribute("data-id");
    const d = toData(e);
    svgRef.current!.setPointerCapture(e.pointerId);

    if (idAttr !== null) {
      dragRef.current = { id: Number(idAttr), x0: d.px, y0: d.py, moved: false };
      return;
    }
    if (d.px < PAD || d.px > VB - PAD || d.py < PAD || d.py > VB - PAD) return;
    const id = nextId.current++;
    const y: 1 | -1 = addClass === "1" ? 1 : -1;
    setPoints((prev) => [...prev, { id, x1: d.x1, x2: d.x2, y }]);
  };

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const g = dragRef.current;
    if (!g) return;
    const d = toData(e);
    if (!g.moved && Math.hypot(d.px - g.x0, d.py - g.y0) < 4) return;
    g.moved = true;
    setPoints((prev) => prev.map((p) => (p.id === g.id ? { ...p, x1: d.x1, x2: d.x2 } : p)));
  };

  const onUp = () => {
    const g = dragRef.current;
    dragRef.current = null;
    if (g && !g.moved) {
      setPoints((prev) => prev.filter((p) => p.id !== g.id));
    }
  };

  const lineZero = svm ? clipSvmLine(svm.w, svm.b, 0, BOX) : null;
  const linePos = svm ? clipSvmLine(svm.w, svm.b, 1, BOX) : null;
  const lineNeg = svm ? clipSvmLine(svm.w, svm.b, -1, BOX) : null;

  // Compute perpendicular margin width arrow near center of decision line
  const widthArrow = useMemo(() => {
    if (!svm || !svm.isSeparable || !lineZero || svm.normW < 1e-6) return null;
    const mx = 0.5 * (lineZero[0].x + lineZero[1].x);
    const my = 0.5 * (lineZero[0].y + lineZero[1].y);
    const dx = svm.w[0] / (svm.normW * svm.normW);
    const dy = svm.w[1] / (svm.normW * svm.normW);
    return {
      pNeg: { x: mx - dx, y: my - dy },
      pPos: { x: mx + dx, y: my + dy },
      mid: { x: mx, y: my },
    };
  }, [svm, lineZero]);

  const hiStreet = active === "margin" || active === "fmargin";
  const hiSV = active === "alpha" || active === "balance";
  const hiLine = active === "w" || active === "normw" || active === "b";

  return (
    <LabShell
      title="Hard-Margin SVM — Hành lang Biên cực đại"
      hint="Kéo điểm phía trong: siêu phẳng đứng im 100% · Kéo Support Vector (vòng vàng): siêu phẳng xoay tức thì!"
      badge={
        svm ? (
          <span
            className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
              svm.isSeparable ? "bg-green/15 text-green" : "bg-coral-soft text-coral"
            }`}
          >
            {svm.isSeparable
              ? `Khả phân · ${svm.supportIndices.length} Support Vectors`
              : "Không khả phân tuyến tính!"}
          </span>
        ) : null
      }
      toolbar={
        <>
          <LabButton onClick={() => setPoints(INITIAL_POINTS)}>↺ Mẫu chuẩn</LabButton>
          <LabButton
            onClick={() => {
              const s = seedCounter.current++;
              const generated = generateSeparablePoints(s, nextId.current);
              nextId.current += generated.length + 1;
              setPoints(generated);
            }}
          >
            ↻ Ngẫu nhiên mới
          </LabButton>
        </>
      }
      controls={
        <>
          <div className="px-1 text-[12px] text-muted">Nhãn khi click thêm điểm mới:</div>
          <Segmented
            value={addClass}
            onChange={setAddClass}
            options={[
              { value: "1", label: "Lớp +1 (Xanh)" },
              { value: "-1", label: "Lớp −1 (Đỏ cam)" },
            ]}
          />
          <div className="px-2 pt-1">
            <Toggle label="Hiện nhân tử αₙ trên Support Vectors" checked={showAlphas} onChange={setShowAlphas} />
          </div>
          {svm && !svm.isSeparable && (
            <div className="fade-in rounded-xl border border-coral/40 bg-coral-soft px-3 py-2.5 text-[12px] leading-relaxed text-coral">
              <strong>Vô nghiệm Hard-Margin!</strong> Hai lớp đang chồng lấn tuyến tính nên không tồn tại siêu phẳng nào
              thỏa <Tex>{"y_n(\\mathbf{w}^T\\mathbf{x}_n+b) \\ge 1"}</Tex> cho mọi mẫu. Hãy kéo điểm lấn ranh về lại hoặc
              xem bài kế tiếp (Soft-Margin SVM).
            </div>
          )}
        </>
      }
      stats={[
        { label: "Tổng số mẫu N", value: String(points.length), tok: "xn" },
        {
          label: "Vector pháp tuyến w*",
          value: svm && svm.isSeparable ? `(${fmt(svm.w[0], 2)}, ${fmt(svm.w[1], 2)})` : "—",
          tok: "w",
          color: ACCENT,
        },
        {
          label: "Hệ số chặn b*",
          value: svm && svm.isSeparable ? fmt(svm.b, 2) : "—",
          tok: "b",
          color: PURPLE,
        },
        {
          label: "Độ rộng đường phố 2/‖w*‖₂",
          value: svm && svm.isSeparable ? fmt(svm.marginWidth, 3) : "—",
          tok: "margin",
          color: GREEN,
        },
        {
          label: "Số Support Vectors (αₙ > 0)",
          value: svm && svm.isSeparable ? `${svm.supportIndices.length} / ${points.length}` : "—",
          tok: "alpha",
          color: AMBER,
        },
      ]}
    >
      <svg
        ref={svgRef}
        viewBox={`0 0 ${VB} ${VB}`}
        className="block aspect-square w-full touch-none select-none"
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
      >
        <defs>
          <clipPath id="g5-hmsvm-clip">
            <rect x={PAD} y={PAD} width={VB - 2 * PAD} height={VB - 2 * PAD} />
          </clipPath>
        </defs>

        {/* Grid */}
        <g>
          {Array.from({ length: 11 }, (_, i) => (
            <g key={i}>
              <line x1={sx(i)} y1={sy(0)} x2={sx(i)} y2={sy(10)} stroke="var(--line)" strokeWidth={i === 0 ? 1.3 : 0.7} />
              <line x1={sx(0)} y1={sy(i)} x2={sx(10)} y2={sy(i)} stroke="var(--line)" strokeWidth={i === 0 ? 1.3 : 0.7} />
              {i % 2 === 0 && (
                <>
                  <text x={sx(i)} y={sy(0) + 15} textAnchor="middle" className="fill-muted font-mono text-[10px]">
                    {i}
                  </text>
                  <text x={sx(0) - 8} y={sy(i) + 3} textAnchor="end" className="fill-muted font-mono text-[10px]">
                    {i}
                  </text>
                </>
              )}
            </g>
          ))}
          <text x={sx(10)} y={sy(0) - 6} textAnchor="end" className="fill-muted font-mono text-[11px]">
            x₁
          </text>
          <text x={sx(0) + 6} y={sy(10) + 12} className="fill-muted font-mono text-[11px]">
            x₂
          </text>
        </g>

        <g clipPath="url(#g5-hmsvm-clip)">
          {/* Shaded Margin Street */}
          {svm && svm.isSeparable && streetPolygonAttr && (
            <polygon
              points={streetPolygonAttr}
              fill={GREEN}
              fillOpacity={hiStreet ? 0.22 : 0.11}
            />
          )}

          {/* Margin boundaries w^T x + b = +1 and -1 */}
          {svm && svm.isSeparable && linePos && (
            <line
              x1={sx(linePos[0].x)}
              y1={sy(linePos[0].y)}
              x2={sx(linePos[1].x)}
              y2={sy(linePos[1].y)}
              stroke={ACCENT}
              strokeWidth={1.7}
              strokeDasharray="6 4"
            />
          )}
          {svm && svm.isSeparable && lineNeg && (
            <line
              x1={sx(lineNeg[0].x)}
              y1={sy(lineNeg[0].y)}
              x2={sx(lineNeg[1].x)}
              y2={sy(lineNeg[1].y)}
              stroke={CORAL}
              strokeWidth={1.7}
              strokeDasharray="6 4"
            />
          )}

          {/* Separating hyperplane w^T x + b = 0 */}
          {svm && lineZero && (
            <line
              x1={sx(lineZero[0].x)}
              y1={sy(lineZero[0].y)}
              x2={sx(lineZero[1].x)}
              y2={sy(lineZero[1].y)}
              stroke={svm.isSeparable ? "var(--ink)" : CORAL}
              strokeWidth={hiLine ? 3.6 : 2.5}
              strokeDasharray={svm.isSeparable ? undefined : "3 4"}
            />
          )}

          {/* Perpendicular street width indicator */}
          {widthArrow && (
            <g>
              <line
                x1={sx(widthArrow.pNeg.x)}
                y1={sy(widthArrow.pNeg.y)}
                x2={sx(widthArrow.pPos.x)}
                y2={sy(widthArrow.pPos.y)}
                stroke={GREEN}
                strokeWidth={2}
              />
              <circle cx={sx(widthArrow.pNeg.x)} cy={sy(widthArrow.pNeg.y)} r={3} fill={GREEN} />
              <circle cx={sx(widthArrow.pPos.x)} cy={sy(widthArrow.pPos.y)} r={3} fill={GREEN} />
              <rect
                x={sx(widthArrow.mid.x) - 34}
                y={sy(widthArrow.mid.y) - 10}
                width={68}
                height={18}
                rx={9}
                fill="var(--surface)"
                stroke={GREEN}
                strokeWidth={1.1}
              />
              <text
                x={sx(widthArrow.mid.x)}
                y={sy(widthArrow.mid.y) + 2.5}
                textAnchor="middle"
                fill={GREEN}
                className="font-mono text-[9.5px] font-semibold"
              >
                2/‖w‖={fmt(svm!.marginWidth, 2)}
              </text>
            </g>
          )}
        </g>

        {/* Data points + Glowing Support Vector rings */}
        {points.map((p, idx) => {
          const isSV = !!(svm && svm.isSeparable && svSet.has(idx));
          const ptColor = p.y === 1 ? ACCENT : CORAL;
          return (
            <g key={p.id}>
              {isSV && (
                <>
                  <circle
                    cx={sx(p.x1)}
                    cy={sy(p.x2)}
                    r={hiSV ? 15 : 12.5}
                    fill={AMBER}
                    fillOpacity={0.22}
                  />
                  <circle
                    cx={sx(p.x1)}
                    cy={sy(p.x2)}
                    r={10.5}
                    fill="none"
                    stroke={AMBER}
                    strokeWidth={2.2}
                  />
                </>
              )}
              <circle
                data-id={p.id}
                cx={sx(p.x1)}
                cy={sy(p.x2)}
                r={6.2}
                fill={ptColor}
                stroke="var(--surface)"
                strokeWidth={2}
                className="cursor-grab transition-[r] duration-150 hover:[r:8]"
              />
              {isSV && showAlphas && svm && (
                <text
                  x={sx(p.x1) + 12}
                  y={sy(p.x2) - 9}
                  fill={AMBER}
                  className="font-mono text-[10px] font-semibold"
                >
                  α={fmt(svm.alpha[idx], 2)}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </LabShell>
  );
}

/* ---------------- Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Khi hai đám mây dữ liệu <Tex>{"+1"}</Tex> và <Tex>{"-1"}</Tex> tách rời nhau trên mặt phẳng, thuật toán
        Perceptron hay Logistic Regression có thể tìm ra <strong>vô số đường thẳng</strong> phân chia đúng 100% tập huấn
        luyện. Nhưng đường thẳng nào an toàn nhất khi gặp dữ liệu kiểm tra mới bị nhiễu nhẹ? Câu trả lời trực giác nhất:
        hãy lát một <strong>con đường rộng hết cỡ</strong> ngăn giữa hai phe, rồi đặt vạch phân cách ngay chính giữa tim
        đường!
      </P>
      <P>
        Đó chính là tư tưởng lừng danh của <strong>Support Vector Machine (SVM)</strong> do Vladimir Vapnik và Corinna
        Cortes giới thiệu. Kết hợp trực tiếp ba chương Tối ưu lồi vừa học, bài toán tìm con đường rộng nhất biến thành
        một bài toán <strong>Quy hoạch Toàn phương lồi chặt</strong> tuyệt đẹp, nơi chỉ một vài điểm đứng sát mép vỉa hè
        — các <strong>Support Vectors</strong> — nắm toàn quyền quyết định siêu phẳng phân lớp!
      </P>
      <Callout title="Thí nghiệm gây bất ngờ nhất của SVM">
        Hãy thử kéo bất kỳ điểm dữ liệu nào <em>không có vòng sáng vàng</em> trong Lab bên dưới (miễn là không vượt qua
        vạch biên đứt nét): dù bạn dời nó đi hàng mét hay xóa hẳn nó khỏi tập dữ liệu, siêu phẳng phân chia vẫn{" "}
        <strong>đứng im không nhúc nhích một phần triệu milimét</strong>!
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Từ Perceptron tới Nguyên lý Lề cực đại",
      tex: "\\gamma(\\mathbf{w}, b) = \\min_{n=1,\\dots,N} \\frac{y_n(\\mathbf{w}^T\\mathbf{x}_n + b)}{\\|\\mathbf{w}\\|_2}",
      body: "Perceptron dừng ngay khi tìm được bất kỳ đường thẳng nào không mắc lỗi, nên đường đó thường nằm sát rạt một điểm dữ liệu. SVM chủ động tối đa hóa khoảng đệm an toàn γ tới điểm gần nhất của cả hai lớp.",
    },
    {
      title: "Bất biến tỷ lệ & Chuẩn hóa biên ±1",
      tex: "(\\mathbf{w}, b) \\equiv (k\\mathbf{w}, kb),\\quad k > 0 \\;\\Longrightarrow\\; \\text{chọn } \\min_n y_n(\\mathbf{w}^T\\mathbf{x}_n+b) = 1",
      body: "Nhân đôi cả w lẫn b không hề làm đổi mặt phẳng wᵀx + b = 0! Lợi dụng bậc tự do này, ta cố định tích số yₙ(wᵀxₙ + b) = 1 ngay tại các điểm gần siêu phẳng nhất để khử phép chia phi tuyến.",
    },
    {
      title: "Support Vectors — Những “cây cột chống” vỉa hè",
      tex: "\\alpha_n^* > 0 \\;\\Longrightarrow\\; y_n(\\mathbf{w}^{*T}\\mathbf{x}_n + b^*) = 1",
      body: "Nhờ điều kiện bù trừ KKT αₙ*[1 − yₙ(w*ᵀxₙ + b*)] = 0, mọi điểm nằm sâu bên trong vỉa hè đều có αₙ* = 0. Mô hình dự đoán lúc suy luận chỉ cần lưu giữ số ít Support Vectors thay vì toàn bộ tập huấn luyện!",
    },
    {
      title: "Giới hạn của Hard-Margin trước Nhiễu",
      tex: "\\exists \\text{ 1 điểm lấn biên} \\;\\Longrightarrow\\; \\mathcal{F} = \\emptyset \\;(p^* = +\\infty)",
      body: "Hard-Margin đòi hỏi 100% điểm phải đứng đúng bên kia vạch ±1 không một ngoại lệ. Chỉ cần một mẫu gán nhãn nhầm lọt sang phe đối diện, miền chấp nhận được trở thành tập rỗng — động lực ra đời của Soft-Margin SVM ở bài sau.",
    },
  ],

  formulas: [
    {
      title: "Khoảng cách Hình học & Bề rộng Con đường Lề (Margin Street)",
      caption: "Rê chuột lên 2/‖w‖₂ để làm sáng dải hành lang xanh lá và thước đo vuông góc trong Lab",
      tex: "d(\\tok{xn}{\\mathbf{x}_n}, \\mathcal{H}) = \\frac{\\tok{yn}{y_n}(\\tok{w}{\\mathbf{w}}^T\\tok{xn}{\\mathbf{x}_n} + \\tok{b}{b})}{\\tok{normw}{\\|\\mathbf{w}\\|_2}}, \\qquad \\text{Độ rộng lề} = \\tok{margin}{\\frac{2}{\\|\\mathbf{w}\\|_2}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao khoảng cách có dấu của một điểm được phân lớp đúng lại viết được thành{" "}
              <Tex>{"\\frac{y_n(\\mathbf{w}^T\\mathbf{x}_n + b)}{\\|\\mathbf{w}\\|_2}"}</Tex> mà không cần dấu trị tuyệt đối{" "}
              <Tex>{"|\\cdot|"}</Tex>?
            </>
          ),
          answer: (
            <>
              Khoảng cách Euclid từ <Tex>{"\\mathbf{x}_n"}</Tex> đến mặt phẳng{" "}
              <Tex>{"\\mathbf{w}^T\\mathbf{x} + b = 0"}</Tex> là{" "}
              <Tex>{"\\frac{|\\mathbf{w}^T\\mathbf{x}_n + b|}{\\|\\mathbf{w}\\|_2}"}</Tex>. Khi điểm được phân lớp đúng,{" "}
              <Tex>{"\\mathbf{w}^T\\mathbf{x}_n + b"}</Tex> luôn <strong>cùng dấu</strong> với nhãn{" "}
              <Tex>{"y_n \\in \\{-1, +1\\}"}</Tex>, nên tích{" "}
              <Tex>{"y_n(\\mathbf{w}^T\\mathbf{x}_n + b) = |\\mathbf{w}^T\\mathbf{x}_n + b| > 0"}</Tex> tự động bỏ được
              trị tuyệt đối không khả vi!
            </>
          ),
        },
        {
          question: (
            <>
              Số <Tex>{"2"}</Tex> trên tử số của độ rộng lề <Tex>{"\\frac{2}{\\|\\mathbf{w}\\|_2}"}</Tex> xuất hiện từ
              đâu?
            </>
          ),
          answer: (
            <>
              Sau khi chuẩn hóa biên chính tắc, vỉa hè lớp dương là siêu phẳng{" "}
              <Tex>{"\\mathbf{w}^T\\mathbf{x} + b = +1"}</Tex> (cách tim đường <Tex>{"1/\\|\\mathbf{w}\\|_2"}</Tex>) và
              vỉa hè lớp âm là <Tex>{"\\mathbf{w}^T\\mathbf{x} + b = -1"}</Tex> (cũng cách tim đường{" "}
              <Tex>{"1/\\|\\mathbf{w}\\|_2"}</Tex>). Cộng hai nửa lề hai bên lại cho tổng bề rộng mặt đường bằng{" "}
              <Tex>{"\\frac{2}{\\|\\mathbf{w}\\|_2}"}</Tex>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính bề rộng đường phố từ vector trọng số (w, b)",
          scenario: (
            <>
              Giả sử bộ giải SVM tìm được <Tex>{"\\mathbf{w} = [0.6,\\; 0.8]^T"}</Tex> và <Tex>{"b = -5"}</Tex>. Tính
              chuẩn <Tex>{"\\|\\mathbf{w}\\|_2"}</Tex>, bề rộng lề và khoảng cách từ điểm <Tex>{"\\mathbf{x} = (6, 7)"}</Tex>{" "}
              (<Tex>{"y = +1"}</Tex>) tới siêu phẳng.
            </>
          ),
          steps: [
            <>
              Chuẩn pháp tuyến: <Tex>{"\\|\\mathbf{w}\\|_2 = \\sqrt{0.6^2 + 0.8^2} = \\sqrt{0.36 + 0.64} = 1.0"}</Tex>.
            </>,
            <>
              Độ rộng toàn bộ hành lang lề: <Tex>{"\\frac{2}{\\|\\mathbf{w}\\|_2} = \\frac{2}{1.0} = 2.0"}</Tex> đơn vị.
            </>,
            <>
              Khoảng cách từ <Tex>{"(6, 7)"}</Tex> tới siêu phẳng:{" "}
              <Tex>{"\\frac{+1 \\cdot (0.6\\times 6 + 0.8\\times 7 - 5)}{1.0} = 3.6 + 5.6 - 5 = 4.2"}</Tex>.
            </>,
          ],
          result: (
            <>
              Hành lang rộng <strong>2.0</strong> đơn vị; điểm <Tex>{"(6, 7)"}</Tex> nằm sâu phía sau vỉa hè dương (cách
              tim đường 4.2 &gt; 1.0 nên không phải Support Vector).
            </>
          ),
        },
        {
          title: "Kiểm tra tính bất biến khi nhân (w, b) với hằng số dương",
          scenario: (
            <>
              Nếu nhân bộ tham số ở Ví dụ 1 với <Tex>{"k = 5"}</Tex> thành{" "}
              <Tex>{"\\tilde{\\mathbf{w}} = [3,\\; 4]^T,\\; \\tilde{b} = -25"}</Tex>, mặt phẳng phân chia và khoảng cách
              hình học có đổi không?
            </>
          ),
          steps: [
            <>
              Phương trình <Tex>{"3x_1 + 4x_2 - 25 = 0 \\iff 5(0.6x_1 + 0.8x_2 - 5) = 0"}</Tex> vẫn là chính đường thẳng
              cũ!
            </>,
            <>
              Khoảng cách từ <Tex>{"(6, 7)"}</Tex>:{" "}
              <Tex>{"\\frac{3(6) + 4(7) - 25}{\\sqrt{3^2+4^2}} = \\frac{21}{5} = 4.2"}</Tex> — giữ nguyên tuyệt đối!
            </>,
          ],
          result: (
            <>
              Nếu không khóa chuẩn <Tex>{"\\min_n y_n(\\mathbf{w}^T\\mathbf{x}_n+b) = 1"}</Tex>, bài toán tối ưu sẽ có vô
              số nghiệm tỉ lệ <Tex>{"(k\\mathbf{w}, kb)"}</Tex>; khóa bằng <Tex>{"1"}</Tex> giúp nghiệm{" "}
              <Tex>{"(\\mathbf{w}^*, b^*)"}</Tex> trở thành duy nhất!
            </>
          ),
        },
      ],
    },
    {
      title: "Bài toán Gốc Quy hoạch Toàn phương (Primal Hard-Margin SVM)",
      caption: "Biến bài toán cực đại phi tuyến 2/‖w‖₂ thành bài toán QP lồi chuẩn tắc",
      tex: "\\min_{\\tok{w}{\\mathbf{w}},\\, \\tok{b}{b}} \\; \\tok{primal}{\\frac{1}{2}\\|\\mathbf{w}\\|_2^2} \\quad \\text{thỏa mãn} \\quad \\tok{fmargin}{\\tok{yn}{y_n}\\big(\\tok{w}{\\mathbf{w}}^T\\tok{xn}{\\mathbf{x}_n} + \\tok{b}{b}\\big) \\ge 1},\\quad \\forall n = 1,\\dots,N",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao cực đại hóa <Tex>{"\\frac{2}{\\|\\mathbf{w}\\|_2}"}</Tex> lại chuyển thành cực tiểu hóa{" "}
              <Tex>{"\\frac{1}{2}\\|\\mathbf{w}\\|_2^2"}</Tex> thay vì cực tiểu <Tex>{"\\|\\mathbf{w}\\|_2"}</Tex> trực
              tiếp?
            </>
          ),
          answer: (
            <>
              Vì <Tex>{"\\|\\mathbf{w}\\|_2 > 0"}</Tex>, cực đại <Tex>{"2/\\|\\mathbf{w}\\|_2"}</Tex> tương đương cực
              tiểu <Tex>{"\\|\\mathbf{w}\\|_2"}</Tex>. Tuy nhiên hàm căn bậc hai{" "}
              <Tex>{"\\sqrt{w_1^2 + \\dots + w_d^2}"}</Tex> không khả vi tại <Tex>{"\\mathbf{0}"}</Tex> và có đạo hàm
              chứa căn ở mẫu; bình phương lên nhân <Tex>{"\\frac{1}{2}"}</Tex> biến nó thành hàm toàn phương trơn{" "}
              <Tex>{"\\frac{1}{2}\\mathbf{w}^T\\mathbf{w}"}</Tex> với gradient cực gọn{" "}
              <Tex>{"\\nabla_{\\mathbf{w}} = \\mathbf{w}"}</Tex>, đưa bài toán lọt thẳng vào lớp QP chuẩn!
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao trong hàm mục tiêu chỉ có <Tex>{"\\frac{1}{2}\\|\\mathbf{w}\\|_2^2"}</Tex> mà{" "}
              <strong>KHÔNG phạt <Tex>{"+ \\frac{1}{2}b^2"}</Tex></strong>?
            </>
          ),
          answer: (
            <>
              Vì bề rộng con đường hình học chỉ phụ thuộc vào độ dài pháp tuyến <Tex>{"2/\\|\\mathbf{w}\\|_2"}</Tex>, hoàn
              toàn không phụ thuộc vị trí xa hay gần gốc tọa độ! Nếu phạt thêm <Tex>{"b^2"}</Tex>, siêu phẳng sẽ bị kéo
              lệch về phía gốc <Tex>{"(0,0)"}</Tex> làm hẹp lề thật sự và đánh mất tính bất biến tịnh tiến khi dời hệ
              trục tọa độ!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Giải trực tiếp Primal SVM cho 2 điểm đối xứng",
          scenario: (
            <>
              Cho <Tex>{"\\mathbf{x}_1 = (2, 2)"}</Tex> nhãn <Tex>{"y_1 = +1"}</Tex> và{" "}
              <Tex>{"\\mathbf{x}_2 = (0, 0)"}</Tex> nhãn <Tex>{"y_2 = -1"}</Tex>. Tìm <Tex>{"\\mathbf{w}^*, b^*"}</Tex>.
            </>
          ),
          steps: [
            <>
              Hai bất đẳng thức là: <Tex>{"2w_1 + 2w_2 + b \\ge 1"}</Tex> và{" "}
              <Tex>{"-(0\\cdot w_1 + 0\\cdot w_2 + b) \\ge 1 \\iff -b \\ge 1"}</Tex>.
            </>,
            <>
              Cộng hai bất đẳng thức để khử <Tex>{"b"}</Tex>: <Tex>{"2(w_1 + w_2) \\ge 2 \\iff w_1 + w_2 \\ge 1"}</Tex>.
            </>,
            <>
              Theo Cauchy–Schwarz: <Tex>{"w_1^2 + w_2^2 \\ge \\frac{1}{2}(w_1 + w_2)^2 \\ge \\frac{1}{2}"}</Tex>, dấu bằng
              xảy ra khi <Tex>{"w_1^* = w_2^* = 0.5"}</Tex> và <Tex>{"b^* = -1"}</Tex>.
            </>,
          ],
          result: (
            <>
              Siêu phẳng tối ưu là <Tex>{"0.5x_1 + 0.5x_2 - 1 = 0 \\iff x_1 + x_2 = 2"}</Tex> (đường trung trực nối hai
              điểm!) với độ rộng lề <Tex>{"2 / \\sqrt{0.5} = 2\\sqrt{2}"}</Tex>.
            </>
          ),
        },
        {
          title: "Thêm điểm thứ 3 ở xa — Nghiệm Primal hoàn toàn bất biến",
          scenario: (
            <>
              Giữ hai điểm ở Ví dụ 1 và thêm điểm <Tex>{"\\mathbf{x}_3 = (5, 6)"}</Tex> nhãn <Tex>{"y_3 = +1"}</Tex>. Kiểm
              tra xem nghiệm cũ <Tex>{"\\mathbf{w}^* = [0.5, 0.5]^T,\\; b^* = -1"}</Tex> còn tối ưu không.
            </>
          ),
          steps: [
            <>
              Kiểm tra ràng buộc mới: <Tex>{"y_3(\\mathbf{w}^{*T}\\mathbf{x}_3 + b^*) = +1(2.5 + 3.0 - 1) = 4.5 \\ge 1"}</Tex>{" "}
              (thỏa mãn dư dả!).
            </>,
            <>
              Vì thêm ràng buộc chỉ có thể làm miền chấp nhận hẹp đi (<Tex>{"p^*_{\\text{mới}} \\ge p^*_{\\text{cũ}}"}</Tex>),
              mà nghiệm cũ vẫn nằm trong miền mới nên nó tự động là nghiệm tối ưu toàn cục của bài toán 3 điểm!
            </>,
          ],
          result: (
            <>
              Điểm <Tex>{"(5, 6)"}</Tex> có ràng buộc không hoạt động (<Tex>{"4.5 > 1 \\implies \\alpha_3^* = 0"}</Tex>),
              không ảnh hưởng mảy may tới siêu phẳng!
            </>
          ),
        },
      ],
    },
    {
      title: "Bài toán Đối ngẫu Lagrange & Biểu diễn qua Tích vô hướng",
      caption: "Trái tim của thuật toán SMO và Kernel SVM — chỉ chứa tích vô hướng xₙᵀxₘ!",
      tex: "\\max_{\\tok{alpha}{\\boldsymbol{\\alpha}} \\succeq \\mathbf{0}} \\; \\sum_{n=1}^N \\tok{alpha}{\\alpha_n} - \\frac{1}{2}\\sum_{n=1}^N\\sum_{m=1}^N \\tok{alpha}{\\alpha_n \\alpha_m}\\,\\tok{yn}{y_n y_m}\\,\\tok{kernel}{\\mathbf{x}_n^T\\mathbf{x}_m} \\quad \\text{s.t.} \\quad \\tok{balance}{\\sum_{n=1}^N \\alpha_n y_n = 0}",
      tokens,
      why: [
        {
          question: (
            <>
              Làm thế nào từ hàm Lagrange <Tex>{"\\mathcal{L}(\\mathbf{w}, b, \\boldsymbol{\\alpha})"}</Tex> lại rút gọn
              ra dấu trừ <Tex>{"-\\frac{1}{2}\\sum\\sum \\alpha_n\\alpha_m y_n y_m \\mathbf{x}_n^T\\mathbf{x}_m"}</Tex>{" "}
              và phương trình <Tex>{"\\sum \\alpha_n y_n = 0"}</Tex>?
            </>
          ),
          answer: (
            <>
              Ta lập <Tex>{"\\mathcal{L} = \\frac{1}{2}\\|\\mathbf{w}\\|_2^2 + \\sum_{n=1}^N \\alpha_n\\big(1 - y_n(\\mathbf{w}^T\\mathbf{x}_n + b)\\big)"}</Tex>.
              Lấy đạo hàm theo <Tex>{"b"}</Tex> bằng 0 cho ngay <Tex>{"-\\sum_{n=1}^N \\alpha_n y_n = 0"}</Tex>! Lấy đạo
              hàm theo <Tex>{"\\mathbf{w}"}</Tex> bằng <Tex>{"\\mathbf{0}"}</Tex> cho{" "}
              <Tex>{"\\mathbf{w} = \\sum_{n=1}^N \\alpha_n y_n \\mathbf{x}_n"}</Tex>. Thay cả hai ngược lại vào{" "}
              <Tex>{"\\mathcal{L}"}</Tex>, hạng tử <Tex>{"\\frac{1}{2}\\|\\mathbf{w}\\|_2^2 - \\|\\mathbf{w}\\|_2^2"}</Tex>{" "}
              rút gọn thành <Tex>{"-\\frac{1}{2}\\|\\mathbf{w}\\|_2^2"}</Tex>!
            </>
          ),
        },
        {
          question: (
            <>
              Sau khi giải xong <Tex>{"\\boldsymbol{\\alpha}^*"}</Tex> từ bài toán đối ngẫu, làm sao tính lại hệ số chặn{" "}
              <Tex>{"b^*"}</Tex> một cách ổn định số học nhất?
            </>
          ),
          answer: (
            <>
              Với bất kỳ Support Vector thứ <Tex>{"s \\in \\mathcal{S}"}</Tex> nào (<Tex>{"\\alpha_s^* > 0"}</Tex>), điều
              kiện bù trừ KKT ép <Tex>{"y_s(\\mathbf{w}^{*T}\\mathbf{x}_s + b^*) = 1"}</Tex>. Nhân hai vế với{" "}
              <Tex>{"y_s"}</Tex> (nhớ rằng <Tex>{"y_s^2 = 1"}</Tex>!), ta được <Tex>{"b^* = y_s - \\mathbf{w}^{*T}\\mathbf{x}_s"}</Tex>.
              Trong thực hành (như trong bộ giải SMO của Lab), ta lấy <strong>trung bình cộng</strong> trên toàn bộ{" "}
              <Tex>{"s \\in \\mathcal{S}"}</Tex> để triệt tiêu sai số làm tròn dấu phẩy động!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Giải bài toán Đối ngẫu tìm α₁*, α₂* và khôi phục (w*, b*)",
          scenario: (
            <>
              Cho 2 điểm 1 chiều/2 chiều <Tex>{"\\mathbf{x}_1 = (1, 0),\\, y_1 = +1"}</Tex> và{" "}
              <Tex>{"\\mathbf{x}_2 = (-1, 0),\\, y_2 = -1"}</Tex>. Giải bài toán đối ngẫu theo{" "}
              <Tex>{"\\alpha_1, \\alpha_2"}</Tex>.
            </>
          ),
          steps: [
            <>
              Từ <Tex>{"\\alpha_1(+1) + \\alpha_2(-1) = 0 \\implies \\alpha_1 = \\alpha_2 = \\alpha \\ge 0"}</Tex>.
            </>,
            <>
              Tính <Tex>{"\\|\\sum \\alpha_n y_n \\mathbf{x}_n\\|_2^2 = \\|\\alpha(1,0) - \\alpha(-1,0)\\|_2^2 = \\|(2\\alpha, 0)\\|_2^2 = 4\\alpha^2"}</Tex>.
            </>,
            <>
              Hàm đối ngẫu là <Tex>{"g(\\alpha) = 2\\alpha - \\frac{1}{2}(4\\alpha^2) = 2\\alpha - 2\\alpha^2"}</Tex>;
              cho <Tex>{"g'(\\alpha) = 2 - 4\\alpha = 0 \\implies \\alpha^* = 0.5"}</Tex>.
            </>,
          ],
          result: (
            <>
              <Tex>{"\\alpha_1^* = \\alpha_2^* = 0.5"}</Tex>, suy ra{" "}
              <Tex>{"\\mathbf{w}^* = 0.5(1,0) - 0.5(-1,0) = [1, 0]^T"}</Tex> và <Tex>{"b^* = 1 - 1 = 0"}</Tex>.
            </>
          ),
        },
        {
          title: "Dự đoán cho mẫu mới x chỉ bằng các Support Vectors",
          scenario: (
            <>
              Giả sử tập huấn luyện có <Tex>{"N = 10{,}000"}</Tex> mẫu nhưng chỉ có đúng 3 Support Vectors với{" "}
              <Tex>{"(\\alpha_1^*, y_1) = (1.2, +1)"}</Tex>, <Tex>{"(\\alpha_2^*, y_2) = (0.8, +1)"}</Tex>,{" "}
              <Tex>{"(\\alpha_3^*, y_3) = (2.0, -1)"}</Tex>. Tính đầu ra cho mẫu mới <Tex>{"\\mathbf{x}"}</Tex> biết{" "}
              <Tex>{"\\mathbf{x}_1^T\\mathbf{x} = 2,\\; \\mathbf{x}_2^T\\mathbf{x} = 1,\\; \\mathbf{x}_3^T\\mathbf{x} = 1.5"}</Tex>{" "}
              và <Tex>{"b^* = 0.4"}</Tex>.
            </>
          ),
          steps: [
            <>
              Kiểm tra nhanh cân bằng: <Tex>{"1.2(+1) + 0.8(+1) + 2.0(-1) = 0"}</Tex> (chuẩn!).
            </>,
            <>
              Tính <Tex>{"\\mathbf{w}^{*T}\\mathbf{x} + b^* = \\sum_{s=1}^3 \\alpha_s^* y_s (\\mathbf{x}_s^T\\mathbf{x}) + b^* = 1.2(2) + 0.8(1) - 2.0(1.5) + 0.4 = 2.4 + 0.8 - 3.0 + 0.4 = +0.6"}</Tex>.
            </>,
          ],
          result: (
            <>
              Vì <Tex>{"+0.6 > 0"}</Tex>, mô hình phân loại <Tex>{"\\hat{y} = +1"}</Tex> mà chỉ cần tính đúng{" "}
              <strong>3 tích vô hướng</strong> thay vì 10,000 mẫu!
            </>
          ),
        },
      ],
    },
  ],

  lab: <HardMarginSvmLab />,

  experiments: [
    <>
      Trên dữ liệu <strong>↺ Mẫu chuẩn</strong>, cầm kéo các điểm không có vòng sáng vàng lượn khắp vùng hậu phương của
      chúng: cả siêu phẳng lẫn con số <Tex>{"2/\\|\\mathbf{w}^*\\|_2 = 2.687"}</Tex> đứng im tuyệt đối!
    </>,
    <>
      Bây giờ cầm kéo một trong 3 <strong>Support Vectors</strong> (vòng tròn vàng cam): toàn bộ con đường lề lập tức
      nghiêng xoay và co giãn theo tay bạn như được gắn lò xo!
    </>,
    <>
      Click vào một điểm hậu phương để xóa bỏ hoàn toàn nó khỏi tập dữ liệu — kiểm tra bảng thống kê xem{" "}
      <Tex>{"\\mathbf{w}^*"}</Tex> và <Tex>{"b^*"}</Tex> có thay đổi chữ số thập phân nào không.
    </>,
    <>
      Chọn <strong>Lớp +1</strong> rồi click chấm một điểm lọt hẳn sang góc dưới bên trái (lãnh thổ lớp −1): bài toán
      Hard-Margin lập tức báo <strong>Không khả phân tuyến tính</strong> — lý do trực tiếp để sang bài Soft-Margin SVM!
    </>,
  ],

  applications: [
    {
      field: "Xử lý Ngôn ngữ Tự nhiên",
      title: "Phân loại Văn bản trên túi từ số chiều lớn (TF-IDF)",
      formulaLink: "d \\sim 10^5 \\gg N \\implies \\text{hầu như luôn khả phân tuyến tính!}",
      description:
        "Trong không gian từ vựng hàng trăm nghìn chiều nhưng thưa (sparse), các tài liệu gần như luôn tách biệt tuyến tính; Linear SVM tối đa hóa lề giúp chống overfitting cực mạnh mà không cần giảm chiều.",
    },
    {
      field: "Thị giác Máy tính kinh điển",
      title: "Bộ phát hiện người đi bộ HOG + Linear SVM",
      formulaLink: "\\text{score}(\\mathbf{x}) = \\mathbf{w}^{*T}\\operatorname{HOG}(\\mathbf{x}) + b^*",
      description:
        "Kiến trúc Dalal–Triggs kết hợp đặc trưng hướng đạo hàm ảnh (HOG) với SVM tuyến tính từng thống trị bài toán phát hiện người và phương tiện thời gian thực trên camera nhúng.",
    },
    {
      field: "Tin sinh học (Bioinformatics)",
      title: "Chẩn đoán Ung thư từ dữ liệu Microarray Gen",
      formulaLink: "N \\approx 60\\text{ bệnh nhân},\\quad d \\approx 20{,}000\\text{ gen}",
      description:
        "Khi số mẫu cực ít so với số đặc trưng, bài toán đối ngẫu SVM chỉ có ma trận Gram cỡ 60×60 siêu nhỏ, tìm ra các mẫu bệnh án tiêu biểu (Support Vectors) ở ranh giới bệnh lý.",
    },
  ],

  exercises: [
    {
      title: "Chứng minh công thức khoảng cách từ một điểm tới Siêu phẳng trong ℝᵈ",
      kind: "Bản chất & Chứng minh",
      formulaTex: "d(\\mathbf{x}_0, \\mathcal{H}) = \\frac{|\\mathbf{w}^T\\mathbf{x}_0 + b|}{\\|\\mathbf{w}\\|_2}",
      sourceNote: "Chứng minh mở đầu sách MLCB Chương 19",
      problem: (
        <>
          Cho siêu phẳng <Tex>{"\\mathcal{H} = \\{\\mathbf{x} \\in \\mathbb{R}^d : \\mathbf{w}^T\\mathbf{x} + b = 0\\}"}</Tex>{" "}
          (<Tex>{"\\mathbf{w} \\ne \\mathbf{0}"}</Tex>) và một điểm <Tex>{"\\mathbf{x}_0 \\in \\mathbb{R}^d"}</Tex> bất kỳ.
          Gọi <Tex>{"\\mathbf{x}_p"}</Tex> là hình chiếu vuông góc của <Tex>{"\\mathbf{x}_0"}</Tex> lên{" "}
          <Tex>{"\\mathcal{H}"}</Tex>. Hãy tìm tọa độ <Tex>{"\\mathbf{x}_p"}</Tex> và suy ra công thức{" "}
          <Tex>{"\\|\\mathbf{x}_0 - \\mathbf{x}_p\\|_2"}</Tex>.
        </>
      ),
      hint: (
        <>
          Vì <Tex>{"\\mathbf{x}_0 - \\mathbf{x}_p"}</Tex> vuông góc với siêu phẳng nên nó cùng phương với vector pháp
          tuyến: đặt <Tex>{"\\mathbf{x}_p = \\mathbf{x}_0 - k\\mathbf{w}"}</Tex> rồi thay vào{" "}
          <Tex>{"\\mathbf{w}^T\\mathbf{x}_p + b = 0"}</Tex>!
        </>
      ),
      solutionSteps: [
        <>
          Do <Tex>{"\\mathbf{w}"}</Tex> là vector pháp tuyến của <Tex>{"\\mathcal{H}"}</Tex>, tồn tại vô hướng{" "}
          <Tex>{"k \\in \\mathbb{R}"}</Tex> sao cho <Tex>{"\\mathbf{x}_0 - \\mathbf{x}_p = k\\mathbf{w} \\iff \\mathbf{x}_p = \\mathbf{x}_0 - k\\mathbf{w}"}</Tex>.
        </>,
        <>
          Vì <Tex>{"\\mathbf{x}_p \\in \\mathcal{H}"}</Tex>, thay vào phương trình siêu phẳng:{" "}
          <Tex>{"\\mathbf{w}^T(\\mathbf{x}_0 - k\\mathbf{w}) + b = 0 \\implies \\mathbf{w}^T\\mathbf{x}_0 + b - k\\|\\mathbf{w}\\|_2^2 = 0 \\implies k = \\frac{\\mathbf{w}^T\\mathbf{x}_0 + b}{\\|\\mathbf{w}\\|_2^2}"}</Tex>.
        </>,
        <>
          Lấy độ dài Euclid của hiệu vector:{" "}
          <Tex>{"\\|\\mathbf{x}_0 - \\mathbf{x}_p\\|_2 = \\|k\\mathbf{w}\\|_2 = |k|\\cdot\\|\\mathbf{w}\\|_2 = \\frac{|\\mathbf{w}^T\\mathbf{x}_0 + b|}{\\|\\mathbf{w}\\|_2}"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"d(\\mathbf{x}_0, \\mathcal{H}) = \\frac{|\\mathbf{w}^T\\mathbf{x}_0 + b|}{\\|\\mathbf{w}\\|_2}"}</Tex>{" "}
          (hoặc giải như bài toán đối ngẫu <Tex>{"\\min \\frac{1}{2}\\|\\mathbf{x}-\\mathbf{x}_0\\|_2^2 \\text{ s.t. } \\mathbf{w}^T\\mathbf{x}+b=0"}</Tex>{" "}
          cho kết quả trùng khít!).
        </>
      ),
    },
    {
      title: "Giải tay trọn vẹn Hard-Margin SVM cho 3 điểm trên mặt phẳng",
      kind: "Tính toán",
      formulaTex: "\\mathbf{x}_1=(0,0)\\;(-1),\\quad \\mathbf{x}_2=(2,0)\\;(+1),\\quad \\mathbf{x}_3=(0,2)\\;(+1)",
      sourceNote: "Bài tập chuẩn luyện thi SVM",
      problem: (
        <>
          Cho lớp âm gồm <Tex>{"\\mathbf{x}_1 = (0, 0)"}</Tex> (<Tex>{"y_1 = -1"}</Tex>) và lớp dương gồm hai điểm{" "}
          <Tex>{"\\mathbf{x}_2 = (2, 0),\\; \\mathbf{x}_3 = (0, 2)"}</Tex> (<Tex>{"y_2 = y_3 = +1"}</Tex>). Hãy tìm{" "}
          <Tex>{"\\mathbf{w}^*, b^*"}</Tex>, độ rộng lề và bộ nhân tử đối ngẫu{" "}
          <Tex>{"(\\alpha_1^*, \\alpha_2^*, \\alpha_3^*)"}</Tex>.
        </>
      ),
      hint: (
        <>
          Dùng tính đối xứng giữa <Tex>{"x_1"}</Tex> và <Tex>{"x_2"}</Tex>: nhận xét cả 3 điểm đều là Support Vectors nên{" "}
          <Tex>{"\\alpha_2^* = \\alpha_3^*"}</Tex> và <Tex>{"\\alpha_1^* = \\alpha_2^* + \\alpha_3^*"}</Tex>!
        </>
      ),
      solutionSteps: [
        <>
          Cả 3 điểm tạo thành tam giác vuông cân nên đều nằm trên hai vỉa hè <Tex>{"\\pm 1"}</Tex>: tại{" "}
          <Tex>{"(0,0)"}</Tex> có <Tex>{"b^* = -1"}</Tex>; tại <Tex>{"(2,0)"}</Tex> có{" "}
          <Tex>{"2w_1^* - 1 = 1 \\implies w_1^* = 1"}</Tex>; tại <Tex>{"(0,2)"}</Tex> có{" "}
          <Tex>{"2w_2^* - 1 = 1 \\implies w_2^* = 1"}</Tex>.
        </>,
        <>
          Từ <Tex>{"\\mathbf{w}^* = \\sum_{n=1}^3 \\alpha_n^* y_n \\mathbf{x}_n = -\\alpha_1^*(0,0) + \\alpha_2^*(2,0) + \\alpha_3^*(0,2) = [2\\alpha_2^*,\\; 2\\alpha_3^*]^T = [1, 1]^T"}</Tex>,
          suy ra <Tex>{"\\alpha_2^* = \\alpha_3^* = 0.5"}</Tex>.
        </>,
        <>
          Từ điều kiện cân bằng <Tex>{"-\\alpha_1^* + \\alpha_2^* + \\alpha_3^* = 0"}</Tex>, suy ra{" "}
          <Tex>{"\\alpha_1^* = 1.0"}</Tex>. Kiểm tra đối ngẫu mạnh:{" "}
          <Tex>{"p^* = \\frac{1}{2}(1^2 + 1^2) = 1.0"}</Tex> và{" "}
          <Tex>{"d^* = (1 + 0.5 + 0.5) - \\frac{1}{2}(2) = 1.0"}</Tex>!
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\mathbf{w}^* = [1, 1]^T,\\; b^* = -1"}</Tex>, bề rộng lề{" "}
          <Tex>{"\\frac{2}{\\sqrt{2}} = \\sqrt{2} \\approx 1.414"}</Tex>, và{" "}
          <Tex>{"\\boldsymbol{\\alpha}^* = (1.0,\\; 0.5,\\; 0.5)"}</Tex>.
        </>
      ),
    },
    {
      title: "Đẳng thức đẹp: Tổng các nhân tử tối ưu ∑ αₙ* bằng đúng ‖w*‖₂²!",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\sum_{n=1}^N \\alpha_n^* = \\|\\mathbf{w}^*\\|_2^2 = \\frac{4}{\\text{MarginWidth}^2}",
      sourceNote: "Hệ quả từ Đối ngẫu mạnh trong Hard-Margin SVM",
      problem: (
        <>
          Chứng minh rằng tại nghiệm tối ưu của Hard-Margin SVM, tổng tất cả nhân tử Lagrange{" "}
          <Tex>{"\\sum_{n=1}^N \\alpha_n^*"}</Tex> luôn bằng bình phương chuẩn <Tex>{"\\|\\mathbf{w}^*\\|_2^2"}</Tex>, và
          tổng nhân tử của riêng lớp <Tex>{"+1"}</Tex> bằng <Tex>{"\\frac{1}{2}\\|\\mathbf{w}^*\\|_2^2"}</Tex>.
        </>
      ),
      hint: (
        <>
          Dùng đẳng thức Đối ngẫu mạnh <Tex>{"p^* = d^*"}</Tex>!
        </>
      ),
      solutionSteps: [
        <>
          Do bài toán gốc là QP lồi và khả phân tuyến tính nên thỏa Slater, suy ra đối ngẫu mạnh{" "}
          <Tex>{"p^* = d^*"}</Tex>.
        </>,
        <>
          Ta có <Tex>{"p^* = \\frac{1}{2}\\|\\mathbf{w}^*\\|_2^2"}</Tex>, còn{" "}
          <Tex>{"d^* = \\sum_{n=1}^N \\alpha_n^* - \\frac{1}{2}\\|\\mathbf{w}^*\\|_2^2"}</Tex>. Cho hai vế bằng nhau rút
          ra ngay <Tex>{"\\sum_{n=1}^N \\alpha_n^* = \\|\\mathbf{w}^*\\|_2^2"}</Tex>!
        </>,
        <>
          Mặt khác, kết hợp với <Tex>{"\\sum_{y_n=+1}\\alpha_n^* - \\sum_{y_n=-1}\\alpha_n^* = 0"}</Tex>, hai nhóm có tổng
          bằng nhau và mỗi bên bằng đúng <Tex>{"\\frac{1}{2}\\|\\mathbf{w}^*\\|_2^2"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          Hai lớp càng đứng sát nhau (lề hẹp <Tex>{"\\implies \\|\\mathbf{w}^*\\|_2"}</Tex> lớn), các nhân tử phản kháng{" "}
          <Tex>{"\\alpha_n^*"}</Tex> càng phải căng lớn theo hàm bậc hai nghịch đảo khoảng cách!
        </>
      ),
    },
    {
      title: "Bẫy thực chiến: Quên Chuẩn hóa Đặc trưng (StandardScaler) làm hỏng hướng lề SVM!",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "x_1 \\in [0, 1]\\;(\\text{tuổi}/100) \\quad \\text{vs} \\quad x_2 \\in [0, 50{,}000{,}000]\\;(\\text{lương VNĐ})",
      sourceNote: "Lỗi phổ biến nhất khi gọi sklearn.svm.SVC",
      problem: (
        <>
          Khác với Cây quyết định hay Hồi quy tuyến tính không điều chuẩn, tại sao nếu truyền trực tiếp hai cột{" "}
          <Tex>{"x_1"}</Tex> (số năm kinh nghiệm <Tex>{"0\\text{–}20"}</Tex>) và <Tex>{"x_2"}</Tex> (mức lương tính bằng
          VNĐ <Tex>{"0\\text{–}5\\times 10^7"}</Tex>) vào SVM mà quên `StandardScaler`, mô hình gần như bỏ qua hoàn toàn
          cột số năm kinh nghiệm?
        </>
      ),
      hint: (
        <>
          Nhìn vào khoảng cách hình học Euclid và hàm mục tiêu <Tex>{"\\frac{1}{2}(w_1^2 + w_2^2)"}</Tex>!
        </>
      ),
      solutionSteps: [
        <>
          Để <Tex>{"w_1 x_1 + w_2 x_2"}</Tex> đạt cỡ đơn vị <Tex>{"\\approx 1"}</Tex>, với <Tex>{"x_2 \\sim 10^7"}</Tex>{" "}
          thì chỉ cần <Tex>{"w_2 \\sim 10^{-7}"}</Tex> (tốn chi phí <Tex>{"w_2^2 \\sim 10^{-14}"}</Tex> gần như miễn phí!),
          trong khi dùng <Tex>{"x_1 \\sim 10"}</Tex> đòi hỏi <Tex>{"w_1 \\sim 0.1"}</Tex> (tốn chi phí{" "}
          <Tex>{"w_1^2 \\sim 10^{-2}"}</Tex> đắt gấp <Tex>{"10^{12}"}</Tex> lần!).
        </>,
        <>
          Về hình học, trục lương bị kéo dãn dài gấp hàng triệu lần trục kinh nghiệm, nên “hình cầu khoảng cách Euclid” và
          bề rộng đường phố hầu như chỉ đo dọc theo trục lương.
        </>,
      ],
      finalAnswer: (
        <>
          SVM phụ thuộc trực tiếp vào hình học khoảng cách Euclid — <strong>bắt buộc phải chuẩn hóa Z-score hoặc Min-Max</strong>{" "}
          mọi đặc trưng về cùng thang đo trước khi huấn luyện SVM!
        </>
      ),
    },
  ],

  takeaways: [
    <>
      Hard-Margin SVM tìm siêu phẳng tách biệt tuyến tính có <strong>bề rộng đường phố <Tex>{"\\frac{2}{\\|\\mathbf{w}\\|_2}"}</Tex> lớn nhất</strong>,
      tương đương bài toán QP lồi chặt <Tex>{"\\min_{\\mathbf{w}, b} \\frac{1}{2}\\|\\mathbf{w}\\|_2^2"}</Tex> thỏa{" "}
      <Tex>{"y_n(\\mathbf{w}^T\\mathbf{x}_n + b) \\ge 1"}</Tex>.
    </>,
    <>
      Nhờ đối ngẫu mạnh và điều kiện bù trừ KKT, nghiệm <Tex>{"\\mathbf{w}^* = \\sum_{n \\in \\mathcal{S}} \\alpha_n^* y_n \\mathbf{x}_n"}</Tex>{" "}
      chỉ phụ thuộc vào các <strong>Support Vectors</strong> nằm ngay trên hai biên <Tex>{"\\pm 1"}</Tex>.
    </>,
    <>
      Di chuyển hay loại bỏ bất kỳ điểm dữ liệu nào nằm sâu phía sau biên lề đều giữ nguyên 100% siêu phẳng phân lớp.
    </>,
    <>
      Khi dữ liệu thực tế bị nhiễu hoặc chồng lấn không khả phân tuyến tính, Hard-Margin SVM vô nghiệm — ta cần mở rộng
      sang <strong>Soft-Margin SVM</strong> ở chương tiếp theo.
    </>,
  ],
};

export default function HardMarginSvmLesson() {
  return <CompleteLesson data={data} />;
}
