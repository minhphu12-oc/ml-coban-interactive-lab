"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Slider, Toggle } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  clipSvmLine,
  solvePolygonQP,
  type Halfplane2D,
  type Vec2,
} from "@/lib/ml/g5";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  f0: {
    label: "Hàm mục tiêu lồi f₀(x)",
    desc: "Đại lượng cần cực tiểu hóa; trong Lab là nửa bình phương khoảng cách ½‖x − c‖₂².",
    live: "f0",
    color: ACCENT,
  },
  xstar: {
    label: "Nghiệm tối ưu có ràng buộc x*",
    desc: "Điểm thuộc đa giác chấp nhận được P có giá trị f₀(x) nhỏ nhất toàn cục.",
    live: "xstar",
    color: GREEN,
  },
  fi: {
    label: "Hàm ràng buộc bất đẳng thức fᵢ(x) ≤ 0",
    desc: "Mỗi ràng buộc aᵢᵀx − bᵢ ≤ 0 cắt ra một nửa mặt phẳng; giao của chúng tạo nên đa giác P.",
    live: "activeCount",
    color: CORAL,
  },
  eq: {
    label: "Ràng buộc đẳng thức affine Ax = b",
    desc: "Bắt buộc phải có dạng tuyến tính/affine để giao của chúng vẫn là một tập lồi.",
    color: PURPLE,
  },
  Pmat: {
    label: "Ma trận toàn phương P ⪰ 0",
    desc: "Quyết định hình dáng các đường đồng mức elip; khi P = I các đường đồng mức là đường tròn đồng tâm.",
    color: ACCENT,
  },
  qvec: {
    label: "Vector bậc nhất q",
    desc: "Làm dịch chuyển tâm của parabol không ràng buộc khỏi gốc tọa độ (trong Lab q = −c).",
    color: INK,
  },
  b1: {
    label: "Ngưỡng chặn trên b₁",
    desc: "Hệ số vế phải của ràng buộc nắp trên 0.35x₁ + x₂ ≤ b₁ điều khiển trực tiếp trong Lab.",
    live: "b1",
    color: CORAL,
  },
  target: {
    label: "Đích không ràng buộc c",
    desc: "Đáy tự do của bát parabol ½‖x − c‖₂²; kéo thả trực tiếp trong hoặc ngoài đa giác P.",
    live: "target",
    color: AMBER,
  },
  proj: {
    label: "Hình chiếu Euclid Π_P(c)",
    desc: "Điểm duy nhất trong tập đóng lồi P gần c nhất theo khoảng cách Euclid.",
    live: "xstar",
    color: GREEN,
  },
  dist: {
    label: "Khoảng cách chiếu ‖x* − c‖₂",
    desc: "Bán kính đường đồng mức nhỏ nhất quanh c vừa chạm vào biên đa giác P (bằng 0 nếu c ∈ P).",
    live: "dist",
    color: PURPLE,
  },
};

/* ---------------- 2D Constrained Convex Optimization Lab ---------------- */

const VB = 440;
const PAD = 36;
const MIN_C = -4;
const MAX_C = 4;
const SPAN = MAX_C - MIN_C;
const BOX = { minX: MIN_C, maxX: MAX_C, minY: MIN_C, maxY: MAX_C };

const sx = (x: number) => PAD + ((x - MIN_C) / SPAN) * (VB - 2 * PAD);
const sy = (y: number) => VB - PAD - ((y - MIN_C) / SPAN) * (VB - 2 * PAD);
const scaleLen = (r: number) => (r / SPAN) * (VB - 2 * PAD);

function ConstrainedPolygonLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [target, setTarget] = useState<Vec2>({ x: 1.55, y: 2.75 });
  const [b1, setB1] = useState<number>(1.85);
  const [showAllLines, setShowAllLines] = useState<boolean>(true);

  const svgRef = useRef<SVGSVGElement>(null);
  const dragging = useRef<boolean>(false);

  const constraints = useMemo<Halfplane2D[]>(
    () => [
      { a1: 0.35, a2: 1.0, b: b1, label: "g₁: 0.35x₁ + x₂ ≤ b₁" },
      { a1: 1.0, a2: 0.25, b: 2.35, label: "g₂: x₁ + 0.25x₂ ≤ 2.35" },
      { a1: 0.5, a2: -1.0, b: 2.15, label: "g₃: 0.5x₁ − x₂ ≤ 2.15" },
      { a1: -0.8, a2: -0.7, b: 2.05, label: "g₄: −0.8x₁ − 0.7x₂ ≤ 2.05" },
      { a1: -1.0, a2: 0.45, b: 2.25, label: "g₅: −x₁ + 0.45x₂ ≤ 2.25" },
    ],
    [b1],
  );

  const qp = useMemo(() => solvePolygonQP(target, constraints), [target, constraints]);

  useEffect(() => {
    store.setValues({
      target: `(${fmt(target.x, 2)}, ${fmt(target.y, 2)})`,
      xstar: qp ? `(${fmt(qp.xStar.x, 2)}, ${fmt(qp.xStar.y, 2)})` : "—",
      f0: qp ? fmt(qp.objective, 3) : "—",
      dist: qp ? fmt(qp.distance, 3) : "—",
      b1: fmt(b1, 2),
      activeCount: qp ? `${qp.activeIndices.length} / ${constraints.length}` : "0",
    });
  }, [store, target, qp, b1, constraints.length]);

  const toCoords = (e: React.PointerEvent) => {
    const rect = svgRef.current!.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * VB;
    const py = ((e.clientY - rect.top) / rect.height) * VB;
    return {
      x: clamp(MIN_C + ((px - PAD) / (VB - 2 * PAD)) * SPAN, -3.7, 3.7),
      y: clamp(MIN_C + ((VB - PAD - py) / (VB - 2 * PAD)) * SPAN, -3.7, 3.7),
    };
  };

  const onDown = (e: React.PointerEvent<SVGSVGElement>) => {
    dragging.current = true;
    svgRef.current!.setPointerCapture(e.pointerId);
    setTarget(toCoords(e));
  };

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!dragging.current) return;
    setTarget(toCoords(e));
  };

  const onUp = () => {
    dragging.current = false;
  };

  const polygonPointsAttr = useMemo(() => {
    if (!qp || qp.vertices.length < 3) return "";
    return qp.vertices.map((v) => `${sx(v.x).toFixed(2)},${sy(v.y).toFixed(2)}`).join(" ");
  }, [qp]);

  const activeSet = useMemo(() => new Set(qp?.activeIndices ?? []), [qp]);

  const contourRadii = [0.6, 1.2, 1.8, 2.4, 3.0, 3.6];
  const ticks = [-4, -2, 0, 2, 4];

  const hiFeasible = active === "proj" || active === "xstar";
  const hiConstraints = active === "fi" || active === "b1";
  const hiContours = active === "f0" || active === "Pmat" || active === "dist";

  return (
    <LabShell
      title="Tối ưu lồi 2D có ràng buộc đa diện"
      hint="Click hoặc kéo điểm c ở bất kỳ đâu (trong hoặc ngoài đa giác P) · Kéo thanh b₁ để ép biên"
      badge={
        qp && (
          <span
            className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
              qp.unconstrainedFeasible
                ? "bg-green/15 text-green"
                : qp.activeIndices.length >= 2
                  ? "bg-purple/15 text-purple"
                  : "bg-coral-soft text-coral"
            }`}
          >
            {qp.unconstrainedFeasible
              ? "c ∈ P (Không kích hoạt biên)"
              : qp.activeIndices.length >= 2
                ? `Neo tại Đỉnh (${qp.activeIndices.length} ràng buộc chặt)`
                : "Trượt trên Cạnh (1 ràng buộc chặt)"}
          </span>
        )
      }
      toolbar={
        <>
          <LabButton onClick={() => setTarget({ x: 0.2, y: 0.3 })}>Trong miền P</LabButton>
          <LabButton onClick={() => setTarget({ x: 0.7, y: 3.05 })}>Trên cạnh g₁</LabButton>
          <LabButton onClick={() => setTarget({ x: 3.25, y: 2.85 })}>Tại đỉnh (g₁∩g₂)</LabButton>
        </>
      }
      controls={
        <>
          <Slider
            label="Trần ràng buộc trên"
            tex="b_1"
            tok="b1"
            value={b1}
            min={0.5}
            max={3.2}
            step={0.02}
            onChange={setB1}
          />
          <div className="px-2 pt-1">
            <Toggle
              label="Hiện toàn bộ đường biên aᵢᵀx = bᵢ"
              checked={showAllLines}
              onChange={setShowAllLines}
            />
          </div>
          <div className="rounded-xl border border-line bg-paper/70 px-3 py-2.5 text-[12px] leading-relaxed text-ink-2">
            <div className="font-mono text-[11px] uppercase tracking-wider text-muted">
              Ràng buộc đang hoạt động (Active)
            </div>
            <div className="mt-1 font-mono text-ink">
              {qp && qp.activeIndices.length > 0
                ? qp.activeIndices.map((idx) => `g${idx + 1}`).join(", ") + " (fᵢ(x*) = 0)"
                : "Không có (fᵢ(x*) < 0 ∀i)"}
            </div>
          </div>
        </>
      }
      stats={[
        {
          label: "Đích tự do c",
          value: `(${fmt(target.x, 2)}, ${fmt(target.y, 2)})`,
          tok: "target",
          color: AMBER,
        },
        {
          label: "Nghiệm tối ưu x*",
          value: qp ? `(${fmt(qp.xStar.x, 2)}, ${fmt(qp.xStar.y, 2)})` : "—",
          tok: "xstar",
          color: GREEN,
        },
        {
          label: "Giá trị p* = ½‖x*−c‖₂²",
          value: qp ? fmt(qp.objective, 3) : "—",
          tok: "f0",
          color: ACCENT,
        },
        {
          label: "Bán kính tiếp xúc ‖x*−c‖₂",
          value: qp ? fmt(qp.distance, 3) : "—",
          tok: "dist",
          color: PURPLE,
        },
        {
          label: "Số ràng buộc chặt",
          value: qp ? `${qp.activeIndices.length} / ${constraints.length}` : "0",
          tok: "fi",
          color: CORAL,
        },
      ]}
    >
      <svg
        ref={svgRef}
        viewBox={`0 0 ${VB} ${VB}`}
        className="block aspect-square w-full cursor-crosshair touch-none select-none"
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
      >
        <defs>
          <clipPath id="g5-poly-clip">
            <rect x={PAD} y={PAD} width={VB - 2 * PAD} height={VB - 2 * PAD} />
          </clipPath>
        </defs>

        {/* Coordinate grid */}
        <g>
          {ticks.map((t) => (
            <g key={t}>
              <line
                x1={sx(t)}
                y1={PAD}
                x2={sx(t)}
                y2={VB - PAD}
                stroke="var(--line)"
                strokeWidth={t === 0 ? 1.3 : 0.7}
              />
              <line
                x1={PAD}
                y1={sy(t)}
                x2={VB - PAD}
                y2={sy(t)}
                stroke="var(--line)"
                strokeWidth={t === 0 ? 1.3 : 0.7}
              />
              <text
                x={sx(t)}
                y={VB - PAD + 15}
                textAnchor="middle"
                className="fill-muted font-mono text-[10px]"
              >
                {t}
              </text>
              <text
                x={PAD - 8}
                y={sy(t) + 3}
                textAnchor="end"
                className="fill-muted font-mono text-[10px]"
              >
                {t}
              </text>
            </g>
          ))}
          <text x={VB - PAD - 4} y={sy(0) - 6} textAnchor="end" className="fill-muted font-mono text-[11px]">
            x₁
          </text>
          <text x={sx(0) + 6} y={PAD + 12} className="fill-muted font-mono text-[11px]">
            x₂
          </text>
        </g>

        <g clipPath="url(#g5-poly-clip)">
          {/* Concentric circular contours of f0(x) = 0.5 ||x - c||^2 */}
          {contourRadii.map((r) => (
            <circle
              key={r}
              cx={sx(target.x)}
              cy={sy(target.y)}
              r={scaleLen(r)}
              fill="none"
              stroke={ACCENT}
              strokeOpacity={hiContours ? 0.35 : 0.17}
              strokeWidth={1.1}
              strokeDasharray="4 4"
            />
          ))}

          {/* Exact optimal tangent contour circle */}
          {qp && qp.distance > 0.04 && (
            <circle
              cx={sx(target.x)}
              cy={sy(target.y)}
              r={scaleLen(qp.distance)}
              fill={PURPLE}
              fillOpacity={0.05}
              stroke={PURPLE}
              strokeWidth={1.9}
            />
          )}

          {/* Shaded convex polygon feasible set P */}
          {polygonPointsAttr && (
            <polygon
              points={polygonPointsAttr}
              fill={ACCENT}
              fillOpacity={hiFeasible ? 0.22 : 0.13}
              stroke={ACCENT}
              strokeWidth={2}
              strokeLinejoin="round"
            />
          )}

          {/* Label P at origin */}
          <text
            x={sx(-0.1)}
            y={sy(-0.15)}
            textAnchor="middle"
            className="fill-accent font-mono text-[12px] font-semibold opacity-75"
          >
            P (Ax ≤ b)
          </text>

          {/* Constraint lines (inactive muted + active highlighted in coral) */}
          {constraints.map((c, idx) => {
            const isAct = activeSet.has(idx);
            if (!showAllLines && !isAct && idx !== 0) return null;
            const seg = clipSvmLine([c.a1, c.a2], -c.b, 0, BOX);
            if (!seg) return null;
            return (
              <line
                key={idx}
                x1={sx(seg[0].x)}
                y1={sy(seg[0].y)}
                x2={sx(seg[1].x)}
                y2={sy(seg[1].y)}
                stroke={isAct ? CORAL : idx === 0 ? AMBER : "var(--ink-2)"}
                strokeOpacity={isAct ? 1 : idx === 0 ? 0.65 : 0.26}
                strokeWidth={isAct ? (hiConstraints ? 4 : 3.2) : 1.2}
                strokeDasharray={isAct ? undefined : "5 5"}
              />
            );
          })}

          {/* Polygon vertices */}
          {qp?.vertices.map((v, idx) => (
            <circle
              key={idx}
              cx={sx(v.x)}
              cy={sy(v.y)}
              r={3.2}
              fill="var(--surface)"
              stroke={ACCENT}
              strokeWidth={1.6}
            />
          ))}

          {/* Projection segment connecting c and x* */}
          {qp && !qp.unconstrainedFeasible && (
            <line
              x1={sx(target.x)}
              y1={sy(target.y)}
              x2={sx(qp.xStar.x)}
              y2={sy(qp.xStar.y)}
              stroke={CORAL}
              strokeWidth={2.2}
              strokeDasharray="4 3"
            />
          )}

          {/* Unconstrained target c */}
          <g>
            <circle
              cx={sx(target.x)}
              cy={sy(target.y)}
              r={7.5}
              fill={AMBER}
              stroke="var(--surface)"
              strokeWidth={2.2}
            />
            <text
              x={sx(target.x) + 10}
              y={sy(target.y) - 9}
              fill={AMBER}
              className="font-mono text-[11.5px] font-semibold"
            >
              c
            </text>
          </g>

          {/* Constrained optimal point x* */}
          {qp && (
            <g>
              <circle
                cx={sx(qp.xStar.x)}
                cy={sy(qp.xStar.y)}
                r={11}
                fill={GREEN}
                fillOpacity={0.2}
              />
              <circle
                cx={sx(qp.xStar.x)}
                cy={sy(qp.xStar.y)}
                r={6.5}
                fill={GREEN}
                stroke="var(--surface)"
                strokeWidth={2.2}
              />
              <text
                x={sx(qp.xStar.x) - 10}
                y={sy(qp.xStar.y) + 17}
                textAnchor="end"
                fill={GREEN}
                className="font-mono text-[11.5px] font-semibold"
              >
                x*
              </text>
            </g>
          )}
        </g>
      </svg>
    </LabShell>
  );
}

/* ---------------- Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Ở bài trước, ta biết hàm lồi không ràng buộc giống như một chiếc bát trơn: nghiệm tối ưu nằm ngay tại đáy{" "}
        <Tex>{"\\nabla f_0(\\mathbf{x}) = \\mathbf{0}"}</Tex>. Nhưng trong thực tế và trong Machine Learning, ta hầu như
        luôn phải giải bài toán <strong>dưới các hàng rào ràng buộc</strong>: trọng số xác suất phải cộng bằng{" "}
        <Tex>{"1"}</Tex> và không âm, ngân sách đầu tư không vượt trần, hay mọi điểm dữ liệu huấn luyện của SVM phải nằm
        đúng phía ngoài hành lang phân lớp!
      </P>
      <P>
        Khi dựng các bức tường ràng buộc tạo thành một <strong>miền chấp nhận được lồi</strong>{" "}
        <Tex>{"\\mathcal{P}"}</Tex>, trực giác hình học trở nên cực kỳ trong sáng: nếu đáy bát tự do{" "}
        <Tex>{"\\mathbf{c}"}</Tex> nằm sẵn bên trong hàng rào thì <Tex>{"\\mathbf{x}^* = \\mathbf{c}"}</Tex>; còn nếu{" "}
        <Tex>{"\\mathbf{c}"}</Tex> nằm bên ngoài hàng rào, nghiệm tối ưu <Tex>{"\\mathbf{x}^*"}</Tex> chính là điểm đầu
        tiên mà <strong>bong bóng đường đồng mức</strong> quanh <Tex>{"\\mathbf{c}"}</Tex> nở dần ra và chạm khẽ vào
        biên của <Tex>{"\\mathcal{P}"}</Tex>!
      </P>
      <Callout title="Ba quy tắc vàng nhận diện Bài toán Tối ưu Lồi">
        Một bài toán cực tiểu hóa <Tex>{"\\min f_0(\\mathbf{x})"}</Tex> là <strong>bài toán tối ưu lồi</strong> khi và
        chỉ khi thỏa đồng thời 3 điều kiện: (1) hàm mục tiêu <Tex>{"f_0"}</Tex> là <strong>hàm lồi</strong>, (2) mọi hàm
        ràng buộc bất đẳng thức <Tex>{"f_i(\\mathbf{x}) \\le 0"}</Tex> đều là <strong>hàm lồi</strong>, và (3) mọi ràng
        buộc đẳng thức bắt buộc phải có dạng <strong>tuyến tính / affine</strong>{" "}
        <Tex>{"\\mathbf{A}\\mathbf{x} = \\mathbf{b}"}</Tex>.
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Miền chấp nhận được (Feasible Set) & Giá trị p*",
      tex: "\\mathcal{F} = \\bigcap_{i=1}^m \\{\\mathbf{x}: f_i(\\mathbf{x})\\le 0\\} \\cap \\{\\mathbf{x}: \\mathbf{A}\\mathbf{x}=\\mathbf{b}\\}",
      body: "Giao của bao nhiêu tập lồi đi nữa vẫn là một tập lồi! Nếu F = ∅ (các ràng buộc mâu thuẫn nhau), ta quy ước p* = +∞ (bài toán vô nghiệm — infeasible); nếu hàm mục tiêu giảm mãi không đáy trong F, ta viết p* = −∞ (unbounded below).",
    },
    {
      title: "Quy hoạch Tuyến tính (Linear Programming — LP)",
      tex: "\\min_{\\mathbf{x}} \\mathbf{c}^T\\mathbf{x} \\quad \\text{s.t.} \\quad \\mathbf{G}\\mathbf{x} \\le \\mathbf{h},\\; \\mathbf{A}\\mathbf{x} = \\mathbf{b}",
      body: "Khi cả hàm mục tiêu lẫn các ràng buộc đều bậc nhất (affine), các mặt đồng mức là những siêu phẳng song song trượt theo hướng −c cho tới khi kịch vào một ĐỈNH (hoặc một cạnh) ngoài cùng của đa diện lồi.",
    },
    {
      title: "Quy hoạch Toàn phương (Quadratic Programming — QP)",
      tex: "\\min_{\\mathbf{x}} \\tfrac{1}{2}\\mathbf{x}^T\\mathbf{P}\\mathbf{x} + \\mathbf{q}^T\\mathbf{x} \\quad \\text{s.t.} \\quad \\mathbf{G}\\mathbf{x} \\le \\mathbf{h},\\; \\mathbf{A}\\mathbf{x} = \\mathbf{b}",
      body: "Với P ⪰ 0, hàm mục tiêu là mặt parabol bậc hai trên miền đa diện tuyến tính. Khác với LP chỉ đậu ở đỉnh, nghiệm của QP có thể nằm ngay bên trong miền, trượt mượt ở giữa một cạnh, hoặc neo cứng tại một đỉnh nhọn.",
    },
    {
      title: "Ràng buộc Hoạt động (Active) vs Dư (Inactive)",
      tex: "f_i(\\mathbf{x}^*) = 0 \\;(\\text{active}) \\quad \\text{vs} \\quad f_i(\\mathbf{x}^*) < 0 \\;(\\text{inactive})",
      body: "Tại nghiệm x*, những bức tường mà x* chạm sát vào (fᵢ(x*) = 0) gọi là ràng buộc hoạt động — nếu dỡ bỏ một bức tường không hoạt động (fᵢ(x*) < 0), nghiệm tối ưu x* hoàn toàn KHÔNG HỀ thay đổi! Đây chính là tiền đề của Support Vectors trong SVM.",
    },
  ],

  formulas: [
    {
      title: "Bài toán Tối ưu Lồi dạng chuẩn (Standard Form)",
      caption: "Khung chuẩn tắc của Boyd & Vandenberghe và Chương 17 sách MLCB",
      tex: "\\tok{xstar}{\\mathbf{x}^*} = \\arg\\min_{\\mathbf{x}} \\tok{f0}{f_0(\\mathbf{x})} \\quad \\text{thỏa mãn} \\quad \\tok{fi}{f_i(\\mathbf{x}) \\le 0}\\;(i=1,\\dots,m),\\quad \\tok{eq}{\\mathbf{A}\\mathbf{x} = \\mathbf{b}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao ràng buộc bất đẳng thức cho phép hàm lồi phi tuyến <Tex>{"f_i(\\mathbf{x}) \\le 0"}</Tex>, nhưng
              ràng buộc đẳng thức lại <strong>cấm</strong> hàm phi tuyến mà bắt buộc phải là{" "}
              <Tex>{"\\mathbf{A}\\mathbf{x} = \\mathbf{b}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Vì <Tex>{"h(\\mathbf{x}) = 0"}</Tex> tương đương với cặp bất đẳng thức kẹp hai đầu:{" "}
              <Tex>{"h(\\mathbf{x}) \\le 0"}</Tex> <strong>VÀ</strong> <Tex>{"-h(\\mathbf{x}) \\le 0"}</Tex>. Để cả hai
              nửa đều tạo tập lồi, cả <Tex>{"h"}</Tex> lẫn <Tex>{"-h"}</Tex> đều phải là hàm lồi — điều chỉ xảy ra khi{" "}
              <Tex>{"h(\\mathbf{x}) = \\mathbf{a}^T\\mathbf{x} - b"}</Tex> là hàm affine! Ví dụ đường tròn rỗng ruột{" "}
              <Tex>{"x_1^2 + x_2^2 = 1"}</Tex> không phải tập lồi (đoạn nối hai điểm đối diện đi qua tâm{" "}
              <Tex>{"(0,0)"}</Tex> không nằm trên đường tròn), trong khi hình tròn đặc <Tex>{"x_1^2 + x_2^2 - 1 \\le 0"}</Tex>{" "}
              lại là tập lồi hoàn hảo!
            </>
          ),
        },
        {
          question: (
            <>
              Nếu đề bài yêu cầu <strong>cực đại hóa</strong> <Tex>{"\\max_{\\mathbf{x}} g_0(\\mathbf{x})"}</Tex> (như
              Maximum Likelihood hay bài toán đối ngẫu SVM) thì khi nào nó là bài toán tối ưu lồi?
            </>
          ),
          answer: (
            <>
              Vì <Tex>{"\\max g_0(\\mathbf{x}) \\iff -\\min\\big(-g_0(\\mathbf{x})\\big)"}</Tex>, nên cực đại hóa một{" "}
              <strong>hàm lõm (concave function)</strong> <Tex>{"g_0"}</Tex> trên miền ràng buộc lồi hoàn toàn tương
              đương với một bài toán tối ưu lồi dạng chuẩn!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Phân loại nhanh bài toán Lồi vs Không lồi",
          scenario: (
            <>
              Xét hai bài toán trên <Tex>{"\\mathbb{R}^2"}</Tex>: (A){" "}
              <Tex>{"\\min (x_1^2 + e^{x_2}) \\text{ s.t. } x_1^2 + x_2^2 \\le 4,\\; x_1 + 2x_2 = 1"}</Tex>; và (B){" "}
              <Tex>{"\\min (x_1 + x_2) \\text{ s.t. } x_1^2 + x_2^2 \\ge 1"}</Tex>. Bài toán nào là tối ưu lồi?
            </>
          ),
          steps: [
            <>
              Ở bài (A): <Tex>{"f_0 = x_1^2 + e^{x_2}"}</Tex> là tổng hai hàm lồi;{" "}
              <Tex>{"f_1 = x_1^2 + x_2^2 - 4"}</Tex> lồi; và đẳng thức <Tex>{"x_1 + 2x_2 = 1"}</Tex> là tuyến tính. Cả 3
              tiêu chuẩn đều thỏa mãn!
            </>,
            <>
              Ở bài (B): đổi chiều bất đẳng thức về dạng chuẩn ta được{" "}
              <Tex>{"f_1(\\mathbf{x}) = 1 - x_1^2 - x_2^2 \\le 0"}</Tex>. Hàm <Tex>{"f_1"}</Tex> là hàm lõm (miền ngoài
              hình tròn bị khoét lỗ ở tâm, không phải tập lồi).
            </>,
          ],
          result: (
            <>
              Bài <strong>(A) là bài toán tối ưu lồi</strong>, còn bài <strong>(B) không lồi</strong> (ràng buộc ngược
              chiều làm thủng miền chấp nhận được).
            </>
          ),
        },
        {
          title: "Biến đổi Hồi quy Chuẩn ℓ₁ (LAD Regression) thành Quy hoạch Tuyến tính",
          scenario: (
            <>
              Đưa bài toán không khả vi <Tex>{"\\min_{\\mathbf{w}} \\sum_{i=1}^N |\\mathbf{x}_i^T\\mathbf{w} - y_i|"}</Tex>{" "}
              về bài toán LP trơn có đạo hàm bậc nhất.
            </>
          ),
          steps: [
            <>
              Đặt thêm <Tex>{"N"}</Tex> biến phụ <Tex>{"t_1, \\dots, t_N \\in \\mathbb{R}"}</Tex> đại diện cho trần sai
              số từng mẫu: ép <Tex>{"|\\mathbf{x}_i^T\\mathbf{w} - y_i| \\le t_i"}</Tex>.
            </>,
            <>
              Khai triển trị tuyệt đối thành 2 bất đẳng thức tuyến tính:{" "}
              <Tex>{"\\mathbf{x}_i^T\\mathbf{w} - y_i - t_i \\le 0"}</Tex> và{" "}
              <Tex>{"-\\mathbf{x}_i^T\\mathbf{w} + y_i - t_i \\le 0"}</Tex>.
            </>,
          ],
          result: (
            <>
              Bài toán tương đương hoàn toàn với LP <Tex>{"\\min_{\\mathbf{w}, \\mathbf{t}} \\mathbf{1}^T\\mathbf{t}"}</Tex>{" "}
              dưới <Tex>{"2N"}</Tex> ràng buộc tuyến tính!
            </>
          ),
        },
      ],
    },
    {
      title: "Quy hoạch Toàn phương (Quadratic Program — QP)",
      caption: "Dạng bài toán quan trọng bậc nhất cho SVM, Ridge có ràng buộc và Điều khiển tối ưu",
      tex: "\\min_{\\mathbf{x} \\in \\mathbb{R}^d} \\; \\frac{1}{2}\\mathbf{x}^T \\tok{Pmat}{\\mathbf{P}}\\mathbf{x} + \\tok{qvec}{\\mathbf{q}}^T\\mathbf{x} + r \\quad \\text{s.t.} \\quad \\tok{fi}{\\mathbf{G}\\mathbf{x} \\le \\mathbf{h}},\\quad \\tok{eq}{\\mathbf{A}\\mathbf{x} = \\mathbf{b}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao điều kiện duy nhất để một bài toán QP trở thành tối ưu lồi lại nằm trọn ở{" "}
              <Tex>{"\\mathbf{P} \\succeq 0"}</Tex> mà không phụ thuộc gì vào <Tex>{"\\mathbf{q}, \\mathbf{G}, \\mathbf{h}, \\mathbf{A}, \\mathbf{b}"}</Tex>?
            </>
          ),
          answer: (
            <>
              Vì các ràng buộc <Tex>{"\\mathbf{G}\\mathbf{x} \\le \\mathbf{h}"}</Tex> và{" "}
              <Tex>{"\\mathbf{A}\\mathbf{x} = \\mathbf{b}"}</Tex> vốn dĩ đã là các nửa không gian và siêu phẳng tuyến
              tính (luôn tạo thành một đa diện lồi với mọi ma trận <Tex>{"\\mathbf{G}, \\mathbf{A}"}</Tex>). Còn đạo hàm
              cấp hai (Hessian) của hàm mục tiêu chính là <Tex>{"\\nabla^2 f_0(\\mathbf{x}) = \\mathbf{P}"}</Tex>, nên{" "}
              <Tex>{"f_0"}</Tex> lồi khi và chỉ khi <Tex>{"\\mathbf{P} \\succeq 0"}</Tex>!
            </>
          ),
        },
        {
          question: (
            <>
              Hàm mục tiêu của Lab <Tex>{"\\frac{1}{2}\\|\\mathbf{x} - \\mathbf{c}\\|_2^2"}</Tex> ứng với các ma trận{" "}
              <Tex>{"\\mathbf{P}, \\mathbf{q}, r"}</Tex> nào trong công thức QP tổng quát?
            </>
          ),
          answer: (
            <>
              Khai triển bình phương chuẩn Euclid:{" "}
              <Tex>{"\\frac{1}{2}(\\mathbf{x}-\\mathbf{c})^T(\\mathbf{x}-\\mathbf{c}) = \\frac{1}{2}\\mathbf{x}^T\\mathbf{I}\\mathbf{x} + (-\\mathbf{c})^T\\mathbf{x} + \\frac{1}{2}\\|\\mathbf{c}\\|_2^2"}</Tex>.
              Tức là <Tex>{"\\mathbf{P} = \\mathbf{I} \\succ 0"}</Tex>, <Tex>{"\\mathbf{q} = -\\mathbf{c}"}</Tex>, và{" "}
              <Tex>{"r = \\frac{1}{2}\\|\\mathbf{c}\\|_2^2"}</Tex>.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Giải tay QP trên miền không âm ℝ₊²",
          scenario: (
            <>
              Giải bài toán <Tex>{"\\min_{x_1, x_2} \\frac{1}{2}\\big((x_1 + 2)^2 + (x_2 - 3)^2\\big)"}</Tex> với ràng
              buộc <Tex>{"x_1 \\ge 0,\\; x_2 \\ge 0"}</Tex>.
            </>
          ),
          steps: [
            <>
              Đáy tự do không ràng buộc là <Tex>{"\\mathbf{c} = (-2, 3)"}</Tex> — vi phạm <Tex>{"x_1 \\ge 0"}</Tex>.
            </>,
            <>
              Do hàm mục tiêu tách biến độc lập <Tex>{"\\frac{1}{2}(x_1+2)^2 + \\frac{1}{2}(x_2-3)^2"}</Tex>, ta tối ưu
              từng tọa độ: trên <Tex>{"[0, +\\infty)"}</Tex>, hàm tăng nghiêm ngặt theo <Tex>{"x_1"}</Tex> nên{" "}
              <Tex>{"x_1^* = 0"}</Tex>; còn <Tex>{"x_2^* = 3 \\ge 0"}</Tex>.
            </>,
          ],
          result: (
            <>
              Nghiệm tối ưu là <Tex>{"\\mathbf{x}^* = (0, 3)"}</Tex> với <Tex>{"p^* = \\frac{1}{2}(4 + 0) = 2"}</Tex>{" "}
              (chỉ ràng buộc <Tex>{"-x_1 \\le 0"}</Tex> hoạt động).
            </>
          ),
        },
        {
          title: "Nhận diện Hard-Margin SVM là một bài toán QP",
          scenario: (
            <>
              Viết bài toán SVM <Tex>{"\\min_{\\mathbf{w}, b} \\frac{1}{2}\\|\\mathbf{w}\\|_2^2"}</Tex> thỏa{" "}
              <Tex>{"y_n(\\mathbf{w}^T\\mathbf{x}_n + b) \\ge 1"}</Tex> (<Tex>{"n=1,\\dots,N"}</Tex>) về dạng chuẩn QP
              theo biến ghép <Tex>{"\\mathbf{z} = [\\mathbf{w}^T,\\, b]^T \\in \\mathbb{R}^{d+1}"}</Tex>.
            </>
          ),
          steps: [
            <>
              Đặt ma trận khối đường chéo <Tex>{"\\mathbf{P} = \\operatorname{diag}(\\mathbf{I}_d,\\, 0) \\succeq 0"}</Tex>{" "}
              và <Tex>{"\\mathbf{q} = \\mathbf{0}"}</Tex>, khi đó{" "}
              <Tex>{"\\frac{1}{2}\\mathbf{z}^T\\mathbf{P}\\mathbf{z} = \\frac{1}{2}\\|\\mathbf{w}\\|_2^2"}</Tex>.
            </>,
            <>
              Đổi dấu ràng buộc: <Tex>{"-y_n \\mathbf{x}_n^T\\mathbf{w} - y_n b \\le -1"}</Tex>, tức hàng thứ{" "}
              <Tex>{"n"}</Tex> của <Tex>{"\\mathbf{G}"}</Tex> là <Tex>{"[-y_n\\mathbf{x}_n^T,\\, -y_n]"}</Tex> và{" "}
              <Tex>{"\\mathbf{h} = -\\mathbf{1}_N"}</Tex>.
            </>,
          ],
          result: (
            <>
              SVM chính là một bài toán QP lồi trên <Tex>{"d+1"}</Tex> biến và <Tex>{"N"}</Tex> bất đẳng thức tuyến
              tính!
            </>
          ),
        },
      ],
    },
    {
      title: "Phép chiếu Euclid lên Tập lồi & Đặc trưng Góc tù",
      caption: "Kéo c ra ngoài đa giác P trong Lab: đoạn thẳng c → x* luôn vuông góc với cạnh (hoặc lọt vào nón pháp tuyến tại đỉnh)",
      tex: "\\tok{proj}{\\Pi_{\\mathcal{P}}(\\tok{target}{\\mathbf{c}})} = \\arg\\min_{\\mathbf{x} \\in \\mathcal{P}} \\frac{1}{2}\\tok{dist}{\\|\\mathbf{x} - \\tok{target}{\\mathbf{c}}\\|_2}^2 \\;\\Longleftrightarrow\\; (\\tok{target}{\\mathbf{c}} - \\tok{xstar}{\\mathbf{x}^*})^T(\\mathbf{y} - \\tok{xstar}{\\mathbf{x}^*}) \\le 0,\\;\\forall \\mathbf{y}\\in\\mathcal{P}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao phép chiếu Euclid <Tex>{"\\Pi_{\\mathcal{P}}(\\mathbf{c})"}</Tex> lên tập đóng lồi khác rỗng luôn
              tồn tại và <strong>duy nhất</strong> (không bao giờ có 2 điểm gần ngang nhau)?
            </>
          ),
          answer: (
            <>
              Vì hàm <Tex>{"f_0(\\mathbf{x}) = \\frac{1}{2}\\|\\mathbf{x} - \\mathbf{c}\\|_2^2"}</Tex> có Hessian{" "}
              <Tex>{"\\nabla^2 f_0 = \\mathbf{I} \\succ 0"}</Tex> nên <strong>lồi chặt</strong>! Giả sử có hai điểm khác
              nhau <Tex>{"\\mathbf{x}_1, \\mathbf{x}_2 \\in \\mathcal{P}"}</Tex> cùng cách <Tex>{"\\mathbf{c}"}</Tex> một
              khoảng <Tex>{"R"}</Tex>, thì trung điểm <Tex>{"\\mathbf{m} = \\frac{1}{2}(\\mathbf{x}_1+\\mathbf{x}_2)"}</Tex>{" "}
              vẫn thuộc <Tex>{"\\mathcal{P}"}</Tex> (nhờ tính lồi) nhưng theo đường trung tuyến tam giác cân lại gần{" "}
              <Tex>{"\\mathbf{c}"}</Tex> hơn thực sự (<Tex>{"\\|\\mathbf{m}-\\mathbf{c}\\|_2 < R"}</Tex>)!
            </>
          ),
        },
        {
          question: (
            <>
              Bất đẳng thức <Tex>{"(\\mathbf{c} - \\mathbf{x}^*)^T(\\mathbf{y} - \\mathbf{x}^*) \\le 0"}</Tex> mang ý
              nghĩa hình học gì?
            </>
          ),
          answer: (
            <>
              Tích vô hướng âm hoặc bằng 0 nghĩa là góc giữa hai vector xuất phát từ <Tex>{"\\mathbf{x}^*"}</Tex> — một
              hướng ra ngoài tới <Tex>{"\\mathbf{c}"}</Tex>, một hướng vào điểm bất kỳ <Tex>{"\\mathbf{y} \\in \\mathcal{P}"}</Tex>{" "}
              — luôn là <strong>góc tù hoặc góc vuông (<Tex>{"\\ge 90^\\circ"}</Tex>)</strong>! Siêu phẳng đi qua{" "}
              <Tex>{"\\mathbf{x}^*"}</Tex> và vuông góc với <Tex>{"\\mathbf{c} - \\mathbf{x}^*"}</Tex> phân cách hoàn
              toàn điểm <Tex>{"\\mathbf{c}"}</Tex> khỏi toàn bộ tập lồi <Tex>{"\\mathcal{P}"}</Tex>.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Công thức đóng chiếu điểm lên nửa không gian aᵀx ≤ b",
          scenario: (
            <>
              Cho nửa mặt phẳng <Tex>{"3x_1 + 4x_2 \\le 5"}</Tex> và điểm <Tex>{"\\mathbf{c} = (3, 4)"}</Tex>. Tìm hình
              chiếu <Tex>{"\\mathbf{x}^* = \\Pi_{\\mathcal{H}}(\\mathbf{c})"}</Tex>.
            </>
          ),
          steps: [
            <>
              Kiểm tra <Tex>{"\\mathbf{a}^T\\mathbf{c} = 3(3) + 4(4) = 25 > 5"}</Tex>, vậy <Tex>{"\\mathbf{c}"}</Tex>{" "}
              nằm ngoài nửa không gian nên hình chiếu phải nằm ngay trên đường thẳng biên{" "}
              <Tex>{"3x_1 + 4x_2 = 5"}</Tex>.
            </>,
            <>
              Dịch chuyển ngược hướng pháp tuyến <Tex>{"\\mathbf{a} = [3, 4]^T"}</Tex> (<Tex>{"\\|\\mathbf{a}\\|_2^2 = 25"}</Tex>):{" "}
              <Tex>{"\\mathbf{x}^* = \\mathbf{c} - \\frac{\\mathbf{a}^T\\mathbf{c} - b}{\\|\\mathbf{a}\\|_2^2}\\mathbf{a} = \\begin{bmatrix}3\\\\4\\end{bmatrix} - \\frac{25 - 5}{25}\\begin{bmatrix}3\\\\4\\end{bmatrix}"}</Tex>.
            </>,
          ],
          result: (
            <>
              <Tex>{"\\mathbf{x}^* = [3 - 2.4,\\; 4 - 3.2]^T = (0.6,\\; 0.8)^T"}</Tex> (kiểm tra:{" "}
              <Tex>{"3(0.6) + 4(0.8) = 1.8 + 3.2 = 5"}</Tex> vừa khít!).
            </>
          ),
        },
        {
          title: "Chiếu lên đoạn thẳng / Hình hộp [l, u] (Clipping trong SMO)",
          scenario: (
            <>
              Tìm nghiệm bài toán <Tex>{"\\min_{\\alpha} \\frac{1}{2}(\\alpha - \\alpha_{\\text{unc}})^2"}</Tex> thỏa
              ràng buộc hộp <Tex>{"0 \\le \\alpha \\le C"}</Tex> với <Tex>{"C = 2"}</Tex> và{" "}
              <Tex>{"\\alpha_{\\text{unc}} = 3.7"}</Tex>.
            </>
          ),
          steps: [
            <>
              Đoạn <Tex>{"[0, C]"}</Tex> là tập đóng lồi trên <Tex>{"\\mathbb{R}"}</Tex>.
            </>,
            <>
              Vì <Tex>{"\\alpha_{\\text{unc}} = 3.7 > C = 2"}</Tex>, điểm gần <Tex>{"3.7"}</Tex> nhất trong{" "}
              <Tex>{"[0, 2]"}</Tex> là đầu mút phải <Tex>{"\\alpha^* = 2"}</Tex>.
            </>,
          ],
          result: (
            <>
              Công thức tổng quát <Tex>{"\\alpha^* = \\min\\big(C, \\max(0, \\alpha_{\\text{unc}})\\big)"}</Tex> chính là
              bước cắt ngưỡng nổi tiếng trong thuật toán SMO của Soft-Margin SVM!
            </>
          ),
        },
      ],
    },
  ],

  lab: <ConstrainedPolygonLab />,

  experiments: [
    <>
      Bấm <strong>Trong miền P</strong> rồi rê nhẹ <Tex>{"\\mathbf{c}"}</Tex> quanh gốc tọa độ: nghiệm{" "}
      <Tex>{"\\mathbf{x}^*"}</Tex> bám dính lấy <Tex>{"\\mathbf{c}"}</Tex>, bán kính tiếp xúc bằng <Tex>{"0"}</Tex> và
      không có cạnh nào bị kích hoạt.
    </>,
    <>
      Kéo <Tex>{"\\mathbf{c}"}</Tex> vượt lên phía trên cạnh <Tex>{"g_1"}</Tex>: ngay khoảnh khắc rời miền{" "}
      <Tex>{"\\mathcal{P}"}</Tex>, cạnh <Tex>{"g_1"}</Tex> sáng rực màu cam đỏ và đoạn nối{" "}
      <Tex>{"\\mathbf{c} \\to \\mathbf{x}^*"}</Tex> luôn vuông góc <Tex>{"90^\\circ"}</Tex> với cạnh đó.
    </>,
    <>
      Kéo <Tex>{"\\mathbf{c}"}</Tex> sang góc trên bên phải (nút <strong>Tại đỉnh g₁∩g₂</strong>): cả hai cạnh{" "}
      <Tex>{"g_1"}</Tex> và <Tex>{"g_2"}</Tex> cùng sáng lên, còn <Tex>{"\\mathbf{x}^*"}</Tex> đứng cố định ngay tại đỉnh
      nhọn dù bạn lắc <Tex>{"\\mathbf{c}"}</Tex> trong cả vùng nón pháp tuyến!
    </>,
    <>
      Giữ nguyên <Tex>{"\\mathbf{c}"}</Tex> ở phía trên và kéo thanh trượt <Tex>{"b_1"}</Tex> xuống thấp: quan sát bức
      tường trần nhà hạ xuống ép <Tex>{"\\mathbf{x}^*"}</Tex> lùi dần và làm giá trị tối ưu <Tex>{"p^*"}</Tex> tăng lên.
    </>,
  ],

  applications: [
    {
      field: "Phân lớp biên cực đại",
      title: "Support Vector Machines (Hard & Soft Margin)",
      formulaLink: "\\min_{\\mathbf{w},b} \\tfrac{1}{2}\\|\\mathbf{w}\\|_2^2 \\;\\text{s.t.}\\; y_n(\\mathbf{w}^T\\mathbf{x}_n+b) \\ge 1",
      description:
        "Toàn bộ bài toán huấn luyện SVM chính là chiếu vector 0 lên giao các nửa không gian phân lớp đúng. Những ràng buộc hoạt động f_n(w*) = 0 chính là các Support Vectors lừng danh.",
    },
    {
      field: "Tối ưu bậc nhất hiện đại",
      title: "Projected Gradient Descent (PGD) & Adversarial ML",
      formulaLink: "\\mathbf{x}^{(k+1)} = \\Pi_{\\mathcal{C}}\\big(\\mathbf{x}^{(k)} - \\eta \\nabla f_0(\\mathbf{x}^{(k)})\\big)",
      description:
        "Khi huấn luyện mô hình có trọng số không âm hoặc tạo nhiễu đối kháng PGD trong hình cầu chuẩn ℓ_∞/ℓ_2, mỗi bước cập nhật là một bước đi ngược gradient kèm phép chiếu Euclid lên miền ràng buộc.",
    },
    {
      field: "Tài chính định lượng & Robotics",
      title: "Danh mục đầu tư Markowitz & Điều khiển MPC",
      formulaLink: "\\min_{\\mathbf{w}} \\mathbf{w}^T\\boldsymbol{\\Sigma}\\mathbf{w} - \\gamma\\boldsymbol{\\mu}^T\\mathbf{w} \\;\\text{s.t.}\\; \\mathbf{1}^T\\mathbf{w}=1,\\; \\mathbf{w}\\ge\\mathbf{0}",
      description:
        "Phân bổ tỷ trọng cổ phiếu cực tiểu phương sai rủi ro wᵀΣw (Σ ⪰ 0) và bài toán điều khiển lực đẩy robot trong giới hạn mô-men xoắn đều giải QP thời gian thực hàng trăm lần mỗi giây.",
    },
  ],

  exercises: [
    {
      title: "Đưa bài toán Hồi quy Chuẩn Cực đại (Chebyshev / ℓ_∞) về Quy hoạch Tuyến tính",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\min_{\\mathbf{x}\\in\\mathbb{R}^d} \\|\\mathbf{A}\\mathbf{x} - \\mathbf{b}\\|_{\\infty}",
      sourceNote: "Bài tập chuẩn sách MLCB Chương 17 & Boyd Ch. 4",
      problem: (
        <>
          Chuẩn vô cùng của vector phần dư được định nghĩa là{" "}
          <Tex>{"\\|\\mathbf{A}\\mathbf{x} - \\mathbf{b}\\|_\\infty = \\max_{i=1,\\dots,m} |\\mathbf{a}_i^T\\mathbf{x} - b_i|"}</Tex>.
          Hãy dùng kỹ thuật epigraph đặt thêm 1 biến vô hướng <Tex>{"t \\in \\mathbb{R}"}</Tex> để biến đổi bài toán trên
          thành một <strong>Quy hoạch Tuyến tính (LP)</strong> dạng chuẩn.
        </>
      ),
      hint: (
        <>
          Chú ý rằng <Tex>{"\\max_i |r_i| \\le t \\iff -t \\le r_i \\le t"}</Tex> với mọi <Tex>{"i = 1,\\dots,m"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Đặt biến phụ <Tex>{"t \\in \\mathbb{R}"}</Tex> làm cận trên của chuẩn vô cùng: cực tiểu hóa{" "}
          <Tex>{"\\|\\mathbf{A}\\mathbf{x} - \\mathbf{b}\\|_\\infty"}</Tex> tương đương cực tiểu hóa <Tex>{"t"}</Tex>{" "}
          với điều kiện <Tex>{"|\\mathbf{a}_i^T\\mathbf{x} - b_i| \\le t,\\; \\forall i=1,\\dots,m"}</Tex>.
        </>,
        <>
          Tách mỗi trị tuyệt đối thành hai bất đẳng thức tuyến tính:{" "}
          <Tex>{"\\mathbf{a}_i^T\\mathbf{x} - t \\le b_i"}</Tex> và{" "}
          <Tex>{"-\\mathbf{a}_i^T\\mathbf{x} - t \\le -b_i"}</Tex>.
        </>,
        <>
          Gom toàn bộ thành dạng vector theo biến mở rộng <Tex>{"\\tilde{\\mathbf{x}} = [\\mathbf{x}^T,\\, t]^T \\in \\mathbb{R}^{d+1}"}</Tex>:
          cực tiểu <Tex>{"[\\mathbf{0}^T, 1]\\tilde{\\mathbf{x}}"}</Tex> thỏa{" "}
          <Tex>{"\\mathbf{A}\\mathbf{x} - t\\mathbf{1} \\le \\mathbf{b}"}</Tex> và{" "}
          <Tex>{"-\\mathbf{A}\\mathbf{x} - t\\mathbf{1} \\le -\\mathbf{b}"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          Bài toán tương đương với LP có <Tex>{"d+1"}</Tex> biến và <Tex>{"2m"}</Tex> bất đẳng thức tuyến tính:{" "}
          <Tex>{"\\min_{\\mathbf{x}, t} t \\text{ s.t. } -t\\mathbf{1} \\le \\mathbf{A}\\mathbf{x} - \\mathbf{b} \\le t\\mathbf{1}"}</Tex>.
        </>
      ),
    },
    {
      title: "Tính tay Hình chiếu Euclid lên Hình tam giác đơn vị (2D Simplex)",
      kind: "Tính toán",
      formulaTex: "\\min_{x_1, x_2} \\tfrac{1}{2}\\big((x_1 - 2)^2 + (x_2 - 1)^2\\big) \\;\\text{s.t.}\\; x_1, x_2 \\ge 0,\\; x_1 + x_2 \\le 1",
      sourceNote: "Bài toán chiếu xác suất trong ML",
      problem: (
        <>
          Tìm điểm <Tex>{"\\mathbf{x}^* = (x_1^*, x_2^*)"}</Tex> thuộc tam giác{" "}
          <Tex>{"\\mathcal{P} = \\{(x_1, x_2) : x_1 \\ge 0,\\; x_2 \\ge 0,\\; x_1 + x_2 \\le 1\\}"}</Tex> gần điểm{" "}
          <Tex>{"\\mathbf{c} = (2, 1)"}</Tex> nhất. Những ràng buộc nào hoạt động tại <Tex>{"\\mathbf{x}^*"}</Tex>?
        </>
      ),
      hint: (
        <>
          Kiểm tra <Tex>{"\\mathbf{c}"}</Tex> có thuộc <Tex>{"\\mathcal{P}"}</Tex> không, sau đó thử chiếu vuông góc lên
          cạnh huyền <Tex>{"x_1 + x_2 = 1"}</Tex> xem hình chiếu có thỏa <Tex>{"x_1, x_2 \\ge 0"}</Tex> không!
        </>
      ),
      solutionSteps: [
        <>
          Ta có <Tex>{"2 + 1 = 3 > 1"}</Tex> nên <Tex>{"\\mathbf{c} \\notin \\mathcal{P}"}</Tex>. Thử chiếu vuông góc{" "}
          <Tex>{"\\mathbf{c} = (2, 1)"}</Tex> lên đường thẳng <Tex>{"x_1 + x_2 = 1"}</Tex> (pháp tuyến{" "}
          <Tex>{"\\mathbf{a} = [1, 1]^T,\\; \\|\\mathbf{a}\\|_2^2 = 2"}</Tex>):{" "}
          <Tex>{"\\hat{\\mathbf{x}} = \\begin{bmatrix}2\\\\1\\end{bmatrix} - \\frac{3 - 1}{2}\\begin{bmatrix}1\\\\1\\end{bmatrix} = \\begin{bmatrix}1\\\\0\\end{bmatrix}"}</Tex>.
        </>,
        <>
          Điểm <Tex>{"\\hat{\\mathbf{x}} = (1, 0)"}</Tex> thỏa mãn cả 3 ràng buộc (<Tex>{"1 \\ge 0,\\; 0 \\ge 0,\\; 1+0 \\le 1"}</Tex>)!
          Kiểm tra điều kiện góc tù với mọi <Tex>{"\\mathbf{y} \\in \\mathcal{P}"}</Tex>:{" "}
          <Tex>{"(\\mathbf{c} - \\hat{\\mathbf{x}})^T(\\mathbf{y} - \\hat{\\mathbf{x}}) = [1, 1]\\cdot[y_1 - 1, y_2]^T = (y_1 + y_2) - 1 \\le 0"}</Tex>{" "}
          (đúng với mọi <Tex>{"\\mathbf{y} \\in \\mathcal{P}"}</Tex>!).
        </>,
      ],
      finalAnswer: (
        <>
          Nghiệm duy nhất là đỉnh <Tex>{"\\mathbf{x}^* = (1, 0)"}</Tex> với <Tex>{"p^* = 1"}</Tex>; có <strong>2</strong>{" "}
          ràng buộc cùng hoạt động là <Tex>{"x_1 + x_2 \\le 1"}</Tex> và <Tex>{"-x_2 \\le 0"}</Tex>.
        </>
      ),
    },
    {
      title: "Chứng minh phép chiếu lên Tập lồi có tính không giãn (Non-expansiveness)",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\|\\Pi_{\\mathcal{C}}(\\mathbf{u}) - \\Pi_{\\mathcal{C}}(\\mathbf{v})\\|_2 \\le \\|\\mathbf{u} - \\mathbf{v}\\|_2",
      sourceNote: "Bổ đề hội tụ của Projected Gradient Descent",
      problem: (
        <>
          Dùng bất đẳng thức góc tù của phép chiếu Euclid lên tập đóng lồi <Tex>{"\\mathcal{C}"}</Tex>, hãy chứng minh
          rằng khi chiếu hai điểm bất kỳ <Tex>{"\\mathbf{u}, \\mathbf{v} \\in \\mathbb{R}^d"}</Tex> lên{" "}
          <Tex>{"\\mathcal{C}"}</Tex>, khoảng cách giữa hai hình chiếu không bao giờ lớn hơn khoảng cách ban đầu.
        </>
      ),
      hint: (
        <>
          Đặt <Tex>{"\\bar{\\mathbf{u}} = \\Pi_{\\mathcal{C}}(\\mathbf{u})"}</Tex>,{" "}
          <Tex>{"\\bar{\\mathbf{v}} = \\Pi_{\\mathcal{C}}(\\mathbf{v})"}</Tex>, viết bất đẳng thức góc tù tại cả hai điểm
          rồi cộng lại!
        </>
      ),
      solutionSteps: [
        <>
          Áp dụng đặc trưng góc tù tại <Tex>{"\\bar{\\mathbf{u}}"}</Tex> với điểm thử{" "}
          <Tex>{"\\bar{\\mathbf{v}} \\in \\mathcal{C}"}</Tex>:{" "}
          <Tex>{"(\\mathbf{u} - \\bar{\\mathbf{u}})^T(\\bar{\\mathbf{v}} - \\bar{\\mathbf{u}}) \\le 0"}</Tex>.
        </>,
        <>
          Tương tự tại <Tex>{"\\bar{\\mathbf{v}}"}</Tex> với điểm thử{" "}
          <Tex>{"\\bar{\\mathbf{u}} \\in \\mathcal{C}"}</Tex>:{" "}
          <Tex>{"(\\mathbf{v} - \\bar{\\mathbf{v}})^T(\\bar{\\mathbf{u}} - \\bar{\\mathbf{v}}) \\le 0"}</Tex>.
        </>,
        <>
          Cộng hai bất đẳng thức và nhóm nhân tử <Tex>{"(\\bar{\\mathbf{u}} - \\bar{\\mathbf{v}})"}</Tex>:{" "}
          <Tex>{"\\big((\\bar{\\mathbf{u}} - \\bar{\\mathbf{v}}) - (\\mathbf{u} - \\mathbf{v})\\big)^T(\\bar{\\mathbf{u}} - \\bar{\\mathbf{v}}) \\le 0 \\implies \\|\\bar{\\mathbf{u}} - \\bar{\\mathbf{v}}\\|_2^2 \\le (\\mathbf{u} - \\mathbf{v})^T(\\bar{\\mathbf{u}} - \\bar{\\mathbf{v}})"}</Tex>.
        </>,
        <>
          Áp dụng Cauchy–Schwarz cho vế phải:{" "}
          <Tex>{"\\|\\bar{\\mathbf{u}} - \\bar{\\mathbf{v}}\\|_2^2 \\le \\|\\mathbf{u} - \\mathbf{v}\\|_2 \\|\\bar{\\mathbf{u}} - \\bar{\\mathbf{v}}\\|_2"}</Tex>.
        </>,
      ],
      finalAnswer: (
        <>
          Chia hai vế cho <Tex>{"\\|\\bar{\\mathbf{u}} - \\bar{\\mathbf{v}}\\|_2"}</Tex> (nếu khác 0), ta được{" "}
          <Tex>{"\\|\\Pi_{\\mathcal{C}}(\\mathbf{u}) - \\Pi_{\\mathcal{C}}(\\mathbf{v})\\|_2 \\le \\|\\mathbf{u} - \\mathbf{v}\\|_2"}</Tex>{" "}
          — phép chiếu lồi luôn làm co khoảng cách!
        </>
      ),
    },
    {
      title: "Bẫy nhận diện: Ẩn số nằm dưới mẫu hoặc đẳng thức phi tuyến ngụy trang",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\frac{x_1}{x_2} \\le 3 \\quad \\text{vs} \\quad x_1 - 3x_2 \\le 0\\;(x_2 > 0)",
      sourceNote: "Kỹ thuật biến đổi tương đương thành bài toán lồi",
      problem: (
        <>
          Một bài toán phân bổ tài nguyên có miền <Tex>{"x_1, x_2 > 0"}</Tex> và điều kiện tỷ lệ{" "}
          <Tex>{"f_1(x_1, x_2) = \\frac{x_1}{x_2} - 3 \\le 0"}</Tex>. Nếu truyền nguyên văn hàm{" "}
          <Tex>{"f_1(x_1, x_2)"}</Tex> vào bộ giải tối ưu lồi (như CVXPY), bộ giải lập tức báo lỗi{" "}
          <em>“Not DCP / Non-convex”</em>! Giải thích tại sao và cách sửa chỉ bằng một phép nhân.
        </>
      ),
      hint: (
        <>
          Tính Hessian của <Tex>{"g(x_1, x_2) = x_1 / x_2"}</Tex> trên <Tex>{"x_1, x_2 > 0"}</Tex>.
        </>
      ),
      solutionSteps: [
        <>
          Hàm <Tex>{"g(x_1, x_2) = x_1 / x_2"}</Tex> có ma trận Hessian{" "}
          <Tex>{"\\nabla^2 g = \\begin{bmatrix} 0 & -x_2^{-2} \\\\ -x_2^{-2} & 2x_1 x_2^{-3} \\end{bmatrix}"}</Tex>{" "}
          với định thức <Tex>{"\\det(\\nabla^2 g) = -x_2^{-4} < 0"}</Tex> — luôn có một trị riêng âm nên{" "}
          <strong><Tex>{"f_1"}</Tex> KHÔNG phải là hàm lồi</strong>!
        </>,
        <>
          Tuy nhiên, trên miền <Tex>{"x_2 > 0"}</Tex>, bất đẳng thức <Tex>{"\\frac{x_1}{x_2} \\le 3"}</Tex> tương đương
          100% với nửa không gian tuyến tính <Tex>{"x_1 - 3x_2 \\le 0"}</Tex> (là tập lồi!).
        </>,
      ],
      finalAnswer: (
        <>
          Một miền chấp nhận được lồi vẫn có thể bị viết nhầm bằng một hàm đại số không lồi! Nhân hai vế với{" "}
          <Tex>{"x_2 > 0"}</Tex> để đưa về ràng buộc tuyến tính <Tex>{"x_1 - 3x_2 \\le 0"}</Tex> biến bài toán thành LP/QP
          chuẩn tắc.
        </>
      ),
    },
  ],

  takeaways: [
    <>
      Bài toán tối ưu lồi dạng chuẩn cực tiểu hàm lồi <Tex>{"f_0(\\mathbf{x})"}</Tex> trên miền giao của các bất đẳng
      thức lồi <Tex>{"f_i(\\mathbf{x}) \\le 0"}</Tex> và các siêu phẳng affine <Tex>{"\\mathbf{A}\\mathbf{x} = \\mathbf{b}"}</Tex>.
    </>,
    <>
      Quy hoạch Tuyến tính (LP) luôn đạt cực tiểu tại biên/đỉnh của đa diện, còn Quy hoạch Toàn phương (QP với{" "}
      <Tex>{"\\mathbf{P} \\succeq 0"}</Tex>) có thể đạt cực tiểu ở bên trong, trên cạnh hoặc tại đỉnh tùy theo vị trí tâm
      đường đồng mức.
    </>,
    <>
      Chỉ những <strong>ràng buộc hoạt động</strong> (<Tex>{"f_i(\\mathbf{x}^*) = 0"}</Tex>) mới giữ chân nghiệm{" "}
      <Tex>{"\\mathbf{x}^*"}</Tex>; các ràng buộc không hoạt động (<Tex>{"f_i(\\mathbf{x}^*) < 0"}</Tex>) có thể loại bỏ
      mà không làm dịch chuyển nghiệm.
    </>,
    <>
      Phép chiếu Euclid <Tex>{"\\Pi_{\\mathcal{P}}(\\mathbf{c})"}</Tex> lên tập đóng lồi luôn tồn tại duy nhất và được
      đặc trưng trọn vẹn bởi điều kiện góc tù <Tex>{"(\\mathbf{c}-\\mathbf{x}^*)^T(\\mathbf{y}-\\mathbf{x}^*) \\le 0"}</Tex>.
    </>,
  ],
};

export default function ConvexOptimizationLesson() {
  return <CompleteLesson data={data} />;
}
