"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Segmented, Slider } from "@/components/lab/LabShell";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  knnClassify,
  type DistanceMetric,
  type KnnWeightMode,
  type LabeledPoint2D,
} from "@/lib/ml/g2";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const CLASS_COLORS = [ACCENT, CORAL, GREEN];
const CLASS_NAMES = ["Lớp 0 (Lam)", "Lớp 1 (Cam)", "Lớp 2 (Lục)"];

/* ---------------- Initial 3-Class Dataset (with 2 noisy outliers!) ---------------- */

function createKnnData(rand: () => number): LabeledPoint2D[] {
  const centers = [
    { cx: 2.7, cy: 7.0, label: 0 },
    { cx: 7.3, cy: 6.8, label: 1 },
    { cx: 5.0, cy: 2.7, label: 2 },
  ];
  const pts: LabeledPoint2D[] = [];
  let id = 1;
  for (const c of centers) {
    for (let i = 0; i < 11; i++) {
      pts.push({
        id: id++,
        x: clamp(c.cx + (rand() - 0.5) * 3.1, 0.6, 9.4),
        y: clamp(c.cy + (rand() - 0.5) * 3.1, 0.6, 9.4),
        label: c.label,
      });
    }
  }
  // Inject 2 deliberate noisy island points to demonstrate K=1 overfitting vs K=5 smoothing!
  pts.push({ id: id++, x: 3.1, y: 6.7, label: 1 });
  pts.push({ id: id++, x: 6.9, y: 6.4, label: 2 });
  return pts;
}

function starPoints(cx: number, cy: number, outerR: number, innerR: number): string {
  const res: string[] = [];
  for (let i = 0; i < 10; i++) {
    const angle = -Math.PI / 2 + (i * Math.PI) / 5;
    const r = i % 2 === 0 ? outerR : innerR;
    res.push(`${(cx + r * Math.cos(angle)).toFixed(1)},${(cy + r * Math.sin(angle)).toFixed(1)}`);
  }
  return res.join(" ");
}

function KnnLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [train, setTrain] = useState<LabeledPoint2D[]>(() => createKnnData(mulberry32(77)));
  const [query, setQuery] = useState<{ x: number; y: number }>({ x: 4.8, y: 5.3 });
  const [k, setK] = useState(5);
  const [metric, setMetric] = useState<DistanceMetric>("l2");
  const [weightMode, setWeightMode] = useState<KnnWeightMode>("uniform");
  const [clickAction, setClickAction] = useState<"query" | "0" | "1" | "2">("query");

  const nextId = useRef(300);
  const svgRef = useRef<SVGSVGElement>(null);
  const draggingQuery = useRef(false);

  const pred = useMemo(
    () => knnClassify(train, query, k, metric, weightMode, 3, 1e-3),
    [train, query, k, metric, weightMode],
  );

  // Coarse 26x26 decision boundary grid
  const GRID = 26;
  const cells = useMemo(() => {
    const out: { gx: number; gy: number; cls: number }[] = [];
    for (let gx = 0; gx < GRID; gx++) {
      for (let gy = 0; gy < GRID; gy++) {
        const x = ((gx + 0.5) / GRID) * 10;
        const y = ((gy + 0.5) / GRID) * 10;
        const res = knnClassify(train, { x, y }, k, metric, weightMode, 3, 1e-3);
        out.push({ gx, gy, cls: res.predictedClass });
      }
    }
    return out;
  }, [train, k, metric, weightMode]);

  useEffect(() => {
    store.setValues({
      K: String(k),
      dK: fmt(pred.kthDistance, 2),
      predCls: CLASS_NAMES[pred.predictedClass] ?? String(pred.predictedClass),
      conf: `${Math.round((pred.probabilities[pred.predictedClass] ?? 0) * 100)}%`,
      N: String(train.length),
    });
  }, [store, k, pred, train.length]);

  const VB = 420;
  const PAD = 34;
  const S = (VB - 2 * PAD) / 10;
  const sx = (x: number) => PAD + x * S;
  const sy = (y: number) => VB - PAD - y * S;

  const toWorld = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = svgRef.current!.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * VB;
    const py = ((e.clientY - r.top) / r.height) * VB;
    return {
      x: clamp((px - PAD) / S, 0.2, 9.8),
      y: clamp((VB - PAD - py) / S, 0.2, 9.8),
      inside: px >= PAD && px <= VB - PAD && py >= PAD && py <= VB - PAD,
    };
  };

  const onPointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    const target = e.target as Element;
    const w = toWorld(e);
    if (!w.inside) return;

    if (target.getAttribute("data-role") === "query" || clickAction === "query") {
      draggingQuery.current = true;
      svgRef.current?.setPointerCapture(e.pointerId);
      setQuery({ x: w.x, y: w.y });
      return;
    }

    const label = Number(clickAction);
    setTrain((prev) => [...prev, { id: nextId.current++, x: w.x, y: w.y, label }]);
  };

  const onPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingQuery.current) return;
    const w = toWorld(e);
    setQuery({ x: w.x, y: w.y });
  };

  const onPointerUp = () => {
    draggingQuery.current = false;
  };

  const rPx = pred.kthDistance * S;
  const qx = sx(query.x);
  const qy = sy(query.y);

  return (
    <LabShell
      title="Phân loại K Láng giềng gần nhất (3 lớp trên mặt phẳng 2D)"
      hint="Kéo ngôi sao ★ để truy vấn điểm mới · Đổi K=1 sang K=7 để thấy các đảo nhiễu biến mất · Đổi L₂ sang L₁ để thấy hình thoi"
      toolbar={
        <>
          <LabButton onClick={() => setTrain(createKnnData(Math.random))}>↻ Đám mây mới</LabButton>
          <LabButton
            onClick={() => {
              setTrain(createKnnData(mulberry32(77)));
              setQuery({ x: 4.8, y: 5.3 });
            }}
          >
            ↺ Mặc định
          </LabButton>
        </>
      }
      controls={
        <>
          <Slider
            label="Số láng giềng"
            tex="K"
            tok="K"
            value={k}
            min={1}
            max={13}
            step={1}
            format={(v) => String(Math.round(v))}
            onChange={(v) => setK(Math.round(v))}
          />
          <Segmented
            value={metric}
            onChange={setMetric}
            options={[
              { value: "l2", label: "L₂ (Euclid)" },
              { value: "l1", label: "L₁ (Manhattan)" },
            ]}
          />
          <Segmented
            value={weightMode}
            onChange={setWeightMode}
            options={[
              { value: "uniform", label: "Bỏ phiếu đều (1)" },
              { value: "distance", label: "Trọng số 1/(d²+ε)" },
            ]}
          />
          <div className="pt-0.5">
            <div className="mb-1 px-1 text-[11.5px] text-muted">Thao tác khi click trên mặt phẳng:</div>
            <Segmented
              value={clickAction}
              onChange={setClickAction}
              options={[
                { value: "query", label: "★ Hỏi" },
                { value: "0", label: "+Lớp 0" },
                { value: "1", label: "+Lớp 1" },
                { value: "2", label: "+Lớp 2" },
              ]}
            />
          </div>

          {/* Vote breakdown bar */}
          <div className="rounded-xl border border-line bg-paper/70 px-3 py-2.5">
            <div className="mb-1.5 flex items-center justify-between text-[11.5px]">
              <span className="text-muted">Tỉ lệ phiếu bầu quanh ★</span>
              <strong style={{ color: CLASS_COLORS[pred.predictedClass] }}>
                {CLASS_NAMES[pred.predictedClass]}
              </strong>
            </div>
            <div className="flex h-2 overflow-hidden rounded-full bg-line">
              {pred.probabilities.map((prob, c) => (
                <div
                  key={c}
                  style={{ width: `${prob * 100}%`, background: CLASS_COLORS[c] }}
                  className="transition-[width] duration-200"
                />
              ))}
            </div>
          </div>
        </>
      }
      stats={[
        { label: "Số láng giềng K", value: String(k), tok: "K" },
        { label: "Bán kính láng giềng thứ K", value: fmt(pred.kthDistance, 3), tok: "dist", color: PURPLE },
        {
          label: "Nhãn dự đoán ŷ",
          value: CLASS_NAMES[pred.predictedClass],
          tok: "yhat",
          color: CLASS_COLORS[pred.predictedClass],
        },
        {
          label: "Tỉ trọng phiếu lớp thắng",
          value: `${(pred.probabilities[pred.predictedClass] * 100).toFixed(1)}%`,
          tok: "wj",
          color: AMBER,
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
          <clipPath id="knn-clip">
            <rect x={PAD} y={PAD} width={VB - 2 * PAD} height={VB - 2 * PAD} />
          </clipPath>
        </defs>

        <g clipPath="url(#knn-clip)">
          {/* Coarse decision region background */}
          {cells.map((c) => {
            const cellSize = (VB - 2 * PAD) / GRID;
            return (
              <rect
                key={`${c.gx}-${c.gy}`}
                x={PAD + c.gx * cellSize}
                y={VB - PAD - (c.gy + 1) * cellSize}
                width={cellSize + 0.6}
                height={cellSize + 0.6}
                fill={CLASS_COLORS[c.cls]}
                fillOpacity={0.13}
              />
            );
          })}
        </g>

        {/* Coordinate grid */}
        {Array.from({ length: 11 }, (_, i) => (
          <g key={i}>
            <line x1={sx(i)} y1={sy(0)} x2={sx(i)} y2={sy(10)} stroke="var(--line)" strokeWidth={i === 0 ? 1.3 : 0.6} />
            <line x1={sx(0)} y1={sy(i)} x2={sx(10)} y2={sy(i)} stroke="var(--line)" strokeWidth={i === 0 ? 1.3 : 0.6} />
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

        <g clipPath="url(#knn-clip)">
          {/* Distance Ball Boundary around Query: Circle for L2, Diamond for L1 */}
          {metric === "l2" ? (
            <circle
              cx={qx}
              cy={qy}
              r={rPx}
              fill={PURPLE}
              fillOpacity={0.06}
              stroke={PURPLE}
              strokeWidth={active === "dist" ? 2.6 : 1.6}
              strokeDasharray="5 4"
            />
          ) : (
            <polygon
              points={`${qx},${qy - rPx} ${qx + rPx},${qy} ${qx},${qy + rPx} ${qx - rPx},${qy}`}
              fill={PURPLE}
              fillOpacity={0.06}
              stroke={PURPLE}
              strokeWidth={active === "dist" ? 2.6 : 1.6}
              strokeDasharray="5 4"
            />
          )}

          {/* Lines to the K nearest neighbors */}
          {pred.neighbors.map((nb, idx) => {
            const maxW = Math.max(...pred.neighbors.map((n) => n.weight), 1e-6);
            const relW = nb.weight / maxW;
            return (
              <line
                key={`nb-${idx}`}
                x1={qx}
                y1={qy}
                x2={sx(nb.point.x)}
                y2={sy(nb.point.y)}
                stroke={CLASS_COLORS[nb.point.label]}
                strokeWidth={weightMode === "distance" ? 1.1 + relW * 2.8 : 1.9}
                strokeOpacity={active === "wj" ? 0.95 : 0.72}
              />
            );
          })}

          {/* Training points */}
          {train.map((pt) => {
            const isNeighbor = pred.neighbors.some((n) => n.point === pt);
            return (
              <g key={pt.id}>
                {isNeighbor && (
                  <circle
                    cx={sx(pt.x)}
                    cy={sy(pt.y)}
                    r={8.5}
                    fill="none"
                    stroke={INK}
                    strokeWidth={1.4}
                  />
                )}
                <circle
                  cx={sx(pt.x)}
                  cy={sy(pt.y)}
                  r={5.2}
                  fill={CLASS_COLORS[pt.label]}
                  stroke="var(--surface)"
                  strokeWidth={1.6}
                />
              </g>
            );
          })}

          {/* Draggable Query Star x */}
          <polygon
            data-role="query"
            points={starPoints(qx, qy, 11.5, 5.2)}
            fill={CLASS_COLORS[pred.predictedClass]}
            stroke="var(--ink)"
            strokeWidth={1.8}
            className="cursor-grab active:cursor-grabbing"
          />
        </g>
      </svg>
    </LabShell>
  );
}

/* ---------------- Tokens & Complete Lesson Data ---------------- */

const tokens: Record<string, TokenInfo> = {
  dist: {
    label: "Khoảng cách bình phương Euclid ‖x − z‖₂²",
    desc: "Độ xa hình học giữa điểm truy vấn x và điểm huấn luyện z; không cần lấy căn bậc hai khi sắp xếp.",
    live: "dK",
    color: PURPLE,
  },
  xNorm: {
    label: "Bình phương chuẩn điểm hỏi ‖x‖₂²",
    desc: "Chỉ phụ thuộc vào điểm truy vấn x (hằng số khi so sánh giữa các láng giềng trong cùng 1 câu hỏi!).",
    color: ACCENT,
  },
  zNorm: {
    label: "Bình phương chuẩn mẫu ‖z‖₂²",
    desc: "Có thể tính sẵn 1 lần duy nhất cho toàn bộ N điểm tập Train và lưu vào bộ nhớ đệm.",
    color: GREEN,
  },
  innerXZ: {
    label: "Tích vô hướng chéo −2xᵀz",
    desc: "Thành phần duy nhất cần nhân ma trận X_test · X_trainᵀ trên GPU/BLAS siêu tốc!",
    color: CORAL,
  },
  yhat: {
    label: "Nhãn dự đoán ŷ",
    desc: "Lớp giành chiến thắng cao nhất trong cuộc bỏ phiếu của K láng giềng gần nhất.",
    live: "predCls",
    color: ACCENT,
  },
  K: {
    label: "Số láng giềng K",
    desc: "Siêu tham số làm trơn biên quyết định: K = 1 cực kỳ gồ ghề, K lớn biên mượt dần.",
    live: "K",
    color: INK,
  },
  wj: {
    label: "Trọng số bầu cử w_j",
    desc: "Bằng 1 nếu bỏ phiếu công bằng, hoặc 1/(d² + ε) để ưu tiên mạnh các láng giềng nằm sát x.",
    live: "conf",
    color: AMBER,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Tục ngữ Việt Nam có câu <em>“Gần mực thì đen, gần đèn thì rạng”</em> — muốn đoán tính cách hay sở thích của một
        người mới chuyển đến khu phố, cách đơn giản nhất là nhìn vào vài người hàng xóm sống sát vách nhà họ nhất! Đó
        chính xác là toàn bộ triết lý của thuật toán <strong>K-Nearest Neighbors (KNN)</strong> được trình bày trong
        Chương 9 cuốn <em>Machine Learning cơ bản</em>.
      </P>
      <P>
        Khác hẳn Hồi quy tuyến tính phải giải phương trình tìm vector tham số <Tex>{"\\mathbf{w}^*"}</Tex>, KNN là đại
        diện điển hình của trường phái <strong>Lazy Learning (Học lười / Phi tham số)</strong>: giai đoạn huấn luyện hoàn
        toàn <em>không làm gì cả</em> ngoài việc lưu nguyên tập dữ liệu vào bộ nhớ! Mọi tính toán được dồn sang lúc dự
        đoán: đo khoảng cách từ điểm hỏi <Tex>{"\\mathbf{x}"}</Tex> tới mọi điểm đã biết, chọn ra <Tex>{"K"}</Tex> điểm
        gần nhất và tổ chức bỏ phiếu.
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Học lười (Lazy Learning): Huấn luyện O(1), Dự đoán O(Nd)",
      tex: "T_{\\text{train}} = \\mathcal{O}(1), \\qquad T_{\\text{predict}} = \\mathcal{O}(Nd + N\\log K)",
      body: "KNN không nén dữ liệu thành vài trọng số w mà giữ lại toàn bộ N mẫu làm 'bộ nhớ sống'. Nhờ vậy đường biên quyết định của KNN tự động uốn cong phi tuyến cực kỳ phức tạp, nhưng tốn RAM và chậm khi N lên tới hàng triệu.",
    },
    {
      title: "Ảnh hưởng của K tới Bias–Variance & Đảo nhiễu",
      tex: "K = 1 \\;(\\text{Voronoi, High Variance}) \\quad\\longleftrightarrow\\quad K \\to N \\;(\\text{Đoán lớp đa số, High Bias})",
      body: "Với K = 1, chỉ một điểm gán nhầm nhãn nằm lạc giữa đám mây lớp khác sẽ tạo ra một 'ốc đảo phân loại sai' bao quanh nó. Tăng lên K = 5 hoặc K = 7 giúp đa số láng giềng chân chính áp đảo điểm nhiễu đơn độc!",
    },
    {
      title: "Mở rộng sang Bài toán Hồi quy (KNN Regression)",
      tex: "\\hat{y}(\\mathbf{x}) = \\frac{\\sum_{j \\in \\mathcal{N}_K(\\mathbf{x})} w_j y_j}{\\sum_{j \\in \\mathcal{N}_K(\\mathbf{x})} w_j}",
      body: "Khi nhãn y là số thực (ví dụ định giá căn hộ dựa trên 5 căn hộ vừa giao dịch cùng ngõ), thay vì bỏ phiếu đa số, KNN lấy trung bình cộng (hoặc trung bình có trọng số khoảng cách) giá trị y_j của K hàng xóm gần nhất.",
    },
    {
      title: "Lời nguyền Số chiều (Curse of Dimensionality)",
      tex: "\\ell = p^{1/d}: \\quad p = 0.01,\\; d = 500 \\implies \\ell = 0.01^{1/500} \\approx 0.9908",
      body: "Trong không gian 500 chiều trên khối lập phương [0,1]^500, muốn gom đủ 1% dữ liệu quanh x, ta phải mở rộng cạnh hộp tới 99.1% toàn không gian! Mọi điểm đều cách xa nhau ngang ngửa, khiến KNN suy sụp nếu không giảm chiều (PCA/Embedding) trước.",
    },
  ],
  formulas: [
    {
      title: "Khoảng cách Minkowski & Biến đổi Vector hóa Chương 9 MLCB",
      caption: "Bí quyết tăng tốc gấp 100 lần trong code Python/NumPy bằng cách biến hiệu hai vector thành nhân ma trận!",
      tex: "\\tok{dist}{\\|\\mathbf{x} - \\mathbf{z}\\|_2^2} = \\tok{xNorm}{\\|\\mathbf{x}\\|_2^2} + \\tok{zNorm}{\\|\\mathbf{z}\\|_2^2} \\tok{innerXZ}{-\\, 2\\mathbf{x}^T\\mathbf{z}}, \\qquad d_p(\\mathbf{x}, \\mathbf{z}) = \\left(\\sum_{i=1}^d |x_i - z_i|^p\\right)^{\\!1/p}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao trong Chương 9 sách <em>Machine Learning cơ bản</em>, tác giả Vũ Hữu Tiệp dành hẳn một mục lớn để
              khai triển <Tex>{"\\|\\mathbf{x} - \\mathbf{z}\\|_2^2 = \\|\\mathbf{x}\\|_2^2 + \\|\\mathbf{z}\\|_2^2 - 2\\mathbf{x}^T\\mathbf{z}"}</Tex>{" "}
              thay vì dùng vòng lặp trừ từng cặp?
            </>
          ),
          answer: (
            <>
              Giả sử phân loại MNIST có <Tex>{"M = 10{,}000"}</Tex> ảnh Test và <Tex>{"N = 60{,}000"}</Tex> ảnh Train (
              <Tex>{"d = 784"}</Tex>). Nếu tạo tensor hiệu <Tex>{"M \\times N \\times d"}</Tex>, nó ngốn{" "}
              <strong>3.7 Terabyte RAM</strong> và tràn bộ nhớ ngay lập tức! Ngược lại, khai triển hằng đẳng thức cho phép
              tính ma trận tích vô hướng <Tex>{"\\mathbf{X}_{\\text{test}}\\mathbf{X}_{\\text{train}}^T"}</Tex> cỡ{" "}
              <Tex>{"M \\times N"}</Tex> chỉ bằng 1 lệnh nhân ma trận BLAS đa luồng trong vài phần mười giây!
            </>
          ),
        },
        {
          question: (
            <>
              Hơn nữa, khi chỉ có 1 điểm truy vấn <Tex>{"\\mathbf{x}"}</Tex>, tại sao ta có thể bỏ luôn cả căn bậc hai{" "}
              <Tex>{"\\sqrt{\\cdot}"}</Tex> lẫn số hạng <Tex>{"\\|\\mathbf{x}\\|_2^2"}</Tex>?
            </>
          ),
          answer: (
            <>
              Vì hàm <Tex>{"u \\mapsto \\sqrt{u}"}</Tex> đồng biến chặt trên <Tex>{"[0, \\infty)"}</Tex> nên thứ tự gần
              nhất của <Tex>{"d_2"}</Tex> và <Tex>{"d_2^2"}</Tex> giống hệt nhau (tiết kiệm <Tex>{"N"}</Tex> phép khai căn
              đắt đỏ). Và với cùng 1 câu hỏi <Tex>{"\\mathbf{x}"}</Tex>, <Tex>{"\\|\\mathbf{x}\\|_2^2"}</Tex> là hằng số
              cộng chung cho mọi ứng viên <Tex>{"\\mathbf{z}_i"}</Tex>, nên chỉ cần tìm{" "}
              <Tex>{"\\arg\\min_i (\\|\\mathbf{z}_i\\|_2^2 - 2\\mathbf{x}^T\\mathbf{z}_i)"}</Tex>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "So sánh thứ tự láng giềng theo L₂ (Euclid) và L₁ (Manhattan)",
          scenario: (
            <>
              Điểm truy vấn là gốc <Tex>{"\\mathbf{x} = (0, 0)"}</Tex>. Hai ứng viên là{" "}
              <Tex>{"\\mathbf{a} = (3, 3)"}</Tex> (Lớp 0) và <Tex>{"\\mathbf{b} = (0, 4.5)"}</Tex> (Lớp 1). Với{" "}
              <Tex>{"K = 1"}</Tex>, chuẩn <Tex>{"L_2"}</Tex> và chuẩn <Tex>{"L_1"}</Tex> chọn ai?
            </>
          ),
          steps: [
            <>Theo chuẩn <Tex>{"L_2"}</Tex> (chim bay): <Tex>{"d_2(\\mathbf{x}, \\mathbf{a}) = \\sqrt{3^2 + 3^2} = \\sqrt{18} \\approx 4.24 < d_2(\\mathbf{x}, \\mathbf{b}) = 4.5"}</Tex> ⇒ <strong>a gần hơn</strong>!</>,
            <>Theo chuẩn <Tex>{"L_1"}</Tex> (đi bộ dọc ô bàn cờ phố): <Tex>{"d_1(\\mathbf{x}, \\mathbf{a}) = |3| + |3| = 6.0 > d_1(\\mathbf{x}, \\mathbf{b}) = 0 + 4.5 = 4.5"}</Tex> ⇒ <strong>b gần hơn</strong>!</>,
          ],
          result: (
            <>
              Chỉ đổi thước đo từ <Tex>{"L_2"}</Tex> sang <Tex>{"L_1"}</Tex>, nhãn dự đoán của 1-NN đảo ngược từ{" "}
              <strong>Lớp 0 sang Lớp 1</strong>!
            </>
          ),
        },
        {
          title: "Tính nhanh khoảng cách tới 3 điểm bằng công thức Vector hóa",
          scenario: (
            <>
              Cho <Tex>{"\\mathbf{x} = [2, 1]^T"}</Tex> và 3 hàng của <Tex>{"\\mathbf{Z}"}</Tex>:{" "}
              <Tex>{"\\mathbf{z}_1 = [1, 1]^T,\\; \\mathbf{z}_2 = [3, 0]^T,\\; \\mathbf{z}_3 = [0, 3]^T"}</Tex>. Tính đồng
              loạt bình phương khoảng cách!
            </>
          ),
          steps: [
            <>Chuẩn bình phương: <Tex>{"\\|\\mathbf{x}\\|_2^2 = 5"}</Tex>, vector chuẩn mẫu <Tex>{"\\mathbf{s}_Z = [2,\\, 9,\\, 9]^T"}</Tex>.</>,
            <>Nhân ma trận vector <Tex>{"\\mathbf{Z}\\mathbf{x} = [2+1,\\; 6+0,\\; 0+3]^T = [3,\\, 6,\\, 3]^T"}</Tex>.</>,
            <>Cộng vector: <Tex>{"\\mathbf{d}^2 = 5 + [2, 9, 9]^T - 2[3, 6, 3]^T = [1,\\; 2,\\; 8]^T"}</Tex>.</>,
          ],
          result: (
            <>
              Khoảng cách bình phương lần lượt là <strong>1, 2, 8</strong>; láng giềng gần nhất là{" "}
              <Tex>{"\\mathbf{z}_1"}</Tex>.
            </>
          ),
        },
      ],
    },
    {
      title: "Luật Bầu cử Đa số & Trọng số Nghịch đảo Khoảng cách",
      caption: "Khắc phục bất công khi một điểm sát nách lại có tiếng nói ngang bằng điểm nằm rìa vòng tròn K",
      tex: "\\tok{yhat}{\\hat{y}} = \\arg\\max_{c \\in \\{1,\\dots,C\\}} \\sum_{\\mathbf{x}_j \\in \\mathcal{N}_{\\tok{K}{K}}(\\mathbf{x})} \\tok{wj}{w_j}\\,\\mathbb{I}(y_j = c), \\qquad \\tok{wj}{w_j} = \\frac{1}{\\tok{dist}{d(\\mathbf{x}, \\mathbf{x}_j)^2} + \\epsilon}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao bỏ phiếu đồng đều (<Tex>{"w_j = 1"}</Tex>) đôi khi đoán sai vô lý khi <Tex>{"K"}</Tex> lớn, và trọng
              số <Tex>{"w_j = \\frac{1}{d_j^2 + \\epsilon}"}</Tex> giải quyết triệt để điều đó thế nào?
            </>
          ),
          answer: (
            <>
              Giả sử với <Tex>{"K = 3"}</Tex>, điểm hỏi <Tex>{"\\mathbf{x}"}</Tex> nằm gần như trùng lên 1 điểm Lớp A (
              <Tex>{"d_1 = 0.05"}</Tex>), trong khi 2 láng giềng tiếp theo thuộc Lớp B lại nằm tít xa (<Tex>{"d_2 = d_3 = 4.0"}</Tex>).
              Bỏ phiếu đều cho tỉ số <strong>2 phiếu Lớp B thắng 1 phiếu Lớp A</strong>! Khi dùng trọng số nghịch đảo bình
              phương khoảng cách, điểm sát vách có phiếu nặng gấp hàng nghìn lần hai điểm ở xa, giành lại chiến thắng xứng
              đáng!
            </>
          ),
        },
        {
          question: <>Số hằng dương cực nhỏ <Tex>{"\\epsilon > 0"}</Tex> (ví dụ <Tex>{"10^{-6}"}</Tex>) ở mẫu số dùng để làm gì?</>,
          answer: (
            <>
              Nếu điểm truy vấn <Tex>{"\\mathbf{x}"}</Tex> trùng khít toạ độ với một mẫu huấn luyện{" "}
              <Tex>{"\\mathbf{x}_j"}</Tex> thì <Tex>{"d(\\mathbf{x}, \\mathbf{x}_j) = 0"}</Tex>. Nếu viết{" "}
              <Tex>{"1/d_j^2"}</Tex> trần trụi, máy tính sẽ báo <code>Infinity</code> và khi chuẩn hóa{" "}
              <Tex>{"\\infty / \\infty"}</Tex> thành <code>NaN</code>! Cộng <Tex>{"\\epsilon = 10^{-6}"}</Tex> giữ phép chia
              hữu hạn tuyệt đối mà vẫn trao gần như 100% quyền quyết định cho điểm trùng khít.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Đảo ngược kết quả bầu cử nhờ Trọng số Khoảng cách (K = 3)",
          scenario: (
            <>
              Ba láng giềng gần nhất của <Tex>{"\\mathbf{x}"}</Tex> có khoảng cách và nhãn lần lượt là:{" "}
              <Tex>{"(d_1 = 0.2,\\, \\text{Lớp 0})"}</Tex>, <Tex>{"(d_2 = 1.0,\\, \\text{Lớp 1})"}</Tex>,{" "}
              <Tex>{"(d_3 = 1.0,\\, \\text{Lớp 1})"}</Tex> (lấy <Tex>{"\\epsilon \\approx 0"}</Tex>). So sánh hai chế độ bỏ
              phiếu!
            </>
          ),
          steps: [
            <><strong>Bỏ phiếu đều (Uniform):</strong> Lớp 0 được 1 phiếu, Lớp 1 được 2 phiếu ⇒ Dự đoán <strong>Lớp 1</strong>.</>,
            <><strong>Trọng số 1/d²:</strong> <Tex>{"w_1 = \\frac{1}{0.2^2} = 25"}</Tex>; <Tex>{"w_2 = \\frac{1}{1^2} = 1"}</Tex>; <Tex>{"w_3 = \\frac{1}{1^2} = 1"}</Tex>.</>,
            <>Tổng điểm theo lớp: Điểm(Lớp 0) <Tex>{"= 25"}</Tex> vs Điểm(Lớp 1) <Tex>{"= 1 + 1 = 2"}</Tex> (xác suất Lớp 0 đạt <Tex>{"25/27 \\approx 92.6\\%"}</Tex>).</>,
          ],
          result: (
            <>
              Trọng số khoảng cách dự đoán hợp lý <strong>Lớp 0 (92.6%)</strong> thay vì bị hai điểm ở xa lấn át!
            </>
          ),
        },
        {
          title: "Dự báo giá nhà bằng KNN Regression (K = 3)",
          scenario: (
            <>
              Một căn nhà cần định giá có 3 căn lân cận với khoảng cách (km) và giá bán (tỷ đồng):{" "}
              <Tex>{"(d_1 = 0.5,\\, y_1 = 6.0)"}</Tex>, <Tex>{"(d_2 = 1.0,\\, y_2 = 4.4)"}</Tex>,{" "}
              <Tex>{"(d_3 = 1.0,\\, y_3 = 4.6)"}</Tex>. Tính giá dự báo có trọng số <Tex>{"w_j = 1/d_j^2"}</Tex>.
            </>
          ),
          steps: [
            <>Tính trọng số: <Tex>{"w_1 = \\frac{1}{0.25} = 4,\\; w_2 = 1,\\; w_3 = 1"}</Tex> (tổng trọng số <Tex>{"\\sum w_j = 6"}</Tex>).</>,
            <>Trung bình có trọng số: <Tex>{"\\hat{y} = \\frac{4(6.0) + 1(4.4) + 1(4.6)}{4 + 1 + 1} = \\frac{24 + 9.0}{6} = 5.5"}</Tex> tỷ đồng (cao hơn trung bình cộng đều <Tex>{"5.0"}</Tex> tỷ vì căn sát bên đắt hơn).</>,
          ],
          result: (
            <>
              Giá ước lượng là <strong>5.5 tỷ đồng</strong>.
            </>
          ),
        },
      ],
    },
  ],
  lab: <KnnLab />,
  experiments: [
    <>Kéo thanh trượt xuống <strong>K = 1</strong>: quan sát hai điểm nhiễu lạc loài (chấm cam giữa vùng xanh lam và chấm lục giữa vùng cam) tự khoét ra hai “ốc đảo” riêng. Tăng lên <strong>K = 5</strong>: hai ốc đảo nhiễu lập tức bị xóa sạch!</>,
    <>Giữ <Tex>{"K = 5"}</Tex> và chuyển từ <strong>L₂ (Euclid)</strong> sang <strong>L₁ (Manhattan)</strong>: vòng tròn tím bao quanh ngôi sao ★ lập tức biến thành <strong>hình thoi nghiêng 45°</strong> và các ranh giới vùng màu chuyển sang dạng bậc thang vuông góc.</>,
    <>Kéo ngôi sao ★ lại thật sát một điểm nhiễu đơn độc khi đang để <Tex>{"K = 5"}</Tex>: ở chế độ <em>Bỏ phiếu đều</em> ngôi sao vẫn mang màu đám đông xung quanh, nhưng hễ bật <strong>Trọng số 1/(d²+ε)</strong> ngôi sao đổi màu theo điểm sát nách ngay!</>,
    <>Chuyển thanh công cụ click sang <strong>+Lớp 2</strong> rồi chấm thêm 3–4 điểm màu lục vào trung tâm bản đồ để tự tay mở rộng lãnh thổ phân loại thời gian thực.</>,
  ],
  applications: [
    {
      field: "Cơ sở dữ liệu Vector & RAG cho LLM",
      title: "Truy xuất Ngữ nghĩa ANN (FAISS, Milvus, HNSW)",
      formulaLink: "\\mathcal{N}_K(\\mathbf{q}) = \\operatorname{TopK}_{i} \\big(\\mathbf{q}^T \\mathbf{e}_i\\big)",
      description: "Trái tim bộ nhớ dài hạn của ChatGPT/Gemini doanh nghiệp chính là bài toán KNN quy mô hàng tỷ vector! Thay vì quét cạn O(N), thuật toán đồ thị phân tầng HNSW tìm xấp xỉ K đoạn văn bản gần nhất chỉ trong 2 mili-giây.",
    },
    {
      field: "Hệ thống Gợi ý (Recommender Systems)",
      title: "Lọc cộng tác dựa trên Người dùng / Sản phẩm lân cận",
      formulaLink: "\\hat{r}_{u,i} = \\bar{r}_u + \\frac{\\sum_{v \\in \\mathcal{N}_K(u)} \\operatorname{sim}(u,v)(r_{v,i} - \\bar{r}_v)}{\\sum_{v \\in \\mathcal{N}_K(u)} |\\operatorname{sim}(u,v)|}",
      description: "Thuật toán User-based / Item-based Collaborative Filtering tìm K người dùng có lịch sử xem phim giống bạn nhất để gợi ý bộ phim tiếp theo trên Netflix hay Spotify.",
    },
    {
      field: "Tiền xử lý Khoa học Dữ liệu",
      title: "Điền khuyết dữ liệu thông minh (KNN Imputer) & SMOTE",
      formulaLink: "\\mathbf{x}_{\\text{syn}} = \\mathbf{x}_i + \\lambda(\\mathbf{x}_{\\text{nn}} - \\mathbf{x}_i),\\; \\lambda \\sim U(0,1)",
      description: "Khi bảng y tế bị thiếu chỉ số xét nghiệm, KNNImputer lấy trung bình từ K bệnh nhân có hồ sơ giống nhất; còn thuật toán SMOTE nội suy dọc đoạn nối tới K láng giềng để sinh thêm mẫu cho lớp thiểu số.",
    },
  ],
  exercises: [
    {
      title: "Chứng minh sai số tiệm cận của 1-NN không vượt quá 2 lần ngưỡng tối ưu Bayes!",
      kind: "Bản chất & Chứng minh",
      formulaTex: "R_{\\text{Bayes}} \\le R_{1\\text{-NN}} \\le 2 R_{\\text{Bayes}}(1 - R_{\\text{Bayes}})",
      sourceNote: "Định lý kinh điển Cover & Hart (1967)",
      problem: (
        <>
          Trong phân loại nhị phân <Tex>{"y \\in \\{0, 1\\}"}</Tex>, gọi <Tex>{"\\eta(\\mathbf{x}) = P(y=1\\mid\\mathbf{x})"}</Tex>.
          Khi số mẫu <Tex>{"N \\to \\infty"}</Tex> (sao cho láng giềng gần nhất <Tex>{"\\mathbf{x}_{\\text{nn}} \\to \\mathbf{x}"}</Tex>),
          hãy tính xác suất đoán sai của 1-NN tại <Tex>{"\\mathbf{x}"}</Tex> theo <Tex>{"\\eta(\\mathbf{x})"}</Tex> và chứng
          minh nó không bao giờ vượt quá <Tex>{"2 r^*(\\mathbf{x})"}</Tex>, với{" "}
          <Tex>{"r^*(\\mathbf{x}) = \\min(\\eta(\\mathbf{x}),\\, 1 - \\eta(\\mathbf{x}))"}</Tex> là lỗi tối ưu Bayes!
        </>
      ),
      hint: <>1-NN đoán sai tại <Tex>{"\\mathbf{x}"}</Tex> khi nhãn thật <Tex>{"y"}</Tex> và nhãn láng giềng <Tex>{"y_{\\text{nn}}"}</Tex> (lấy độc lập cùng phân phối tại <Tex>{"\\mathbf{x}"}</Tex>) khác nhau!</>,
      solutionSteps: [
        <>Khi <Tex>{"N \\to \\infty"}</Tex>, <Tex>{"\\mathbf{x}_{\\text{nn}} \\to \\mathbf{x}"}</Tex> nên <Tex>{"y"}</Tex> và <Tex>{"y_{\\text{nn}}"}</Tex> là hai biến Bernoulli độc lập có cùng xác suất <Tex>{"\\eta = \\eta(\\mathbf{x})"}</Tex>.</>,
        <>Xác suất 1-NN đoán sai: <Tex>{"P(y \\neq y_{\\text{nn}} \\mid \\mathbf{x}) = P(y=1, y_{\\text{nn}}=0) + P(y=0, y_{\\text{nn}}=1) = 2\\eta(1 - \\eta)"}</Tex>.</>,
        <>Mặt khác, bộ phân loại tối ưu lý thuyết Bayes chọn lớp có xác suất lớn hơn nên chịu lỗi tối thiểu <Tex>{"r^* = \\min(\\eta, 1 - \\eta)"}</Tex>. Vì <Tex>{"\\max(\\eta, 1 - \\eta) = 1 - r^* \\le 1"}</Tex>, ta có <Tex>{"2\\eta(1 - \\eta) = 2 r^*(1 - r^*) \\le 2 r^*"}</Tex>!</>,
      ],
      finalAnswer: (
        <>
          Dù cực kỳ đơn giản, khi đủ dữ liệu, lỗi của 1-NN chỉ bằng <Tex>{"2 r^*(1 - r^*) \\le 2 R_{\\text{Bayes}}"}</Tex>{" "}
          (ví dụ nếu mô hình hoàn hảo nhất thế giới đạt lỗi 3%, thì riêng 1-NN đã chắc chắn có lỗi dưới 5.82%!).
        </>
      ),
    },
    {
      title: "Tính toán chi tiết Lời nguyền Số chiều trên khối siêu lập phương",
      kind: "Tính toán",
      formulaTex: "V(\\ell) = \\ell^d = p",
      sourceNote: "Minh họa toán học vì sao KNN thất bại khi d lớn",
      problem: (
        <>
          Giả sử <Tex>{"N = 10{,}000"}</Tex> điểm phân bố đều trong khối siêu lập phương đơn vị{" "}
          <Tex>{"[0, 1]^d"}</Tex>. Để tìm <Tex>{"K = 10"}</Tex> láng giềng gần nhất (chiếm tỷ lệ thể tích{" "}
          <Tex>{"p = \\frac{10}{10{,}000} = 0.001"}</Tex>), cạnh <Tex>{"\\ell"}</Tex> của hình hộp con phải dài bao nhiêu
          nếu: (a) <Tex>{"d = 2"}</Tex>; (b) <Tex>{"d = 10"}</Tex>; (c) <Tex>{"d = 100"}</Tex>?
        </>
      ),
      hint: <>Giải phương trình thể tích <Tex>{"\\ell^d = 10^{-3} \\implies \\ell = 10^{-3/d}"}</Tex>.</>,
      solutionSteps: [
        <>(a) Khi <Tex>{"d = 2"}</Tex>: <Tex>{"\\ell = 0.001^{1/2} \\approx 0.0316"}</Tex> (chỉ 3.16% chiều dài mỗi trục — cực kỳ cục bộ!).</>,
        <>(b) Khi <Tex>{"d = 10"}</Tex>: <Tex>{"\\ell = 10^{-0.3} \\approx 0.501"}</Tex> (đã phải quét nửa chiều dài mỗi trục!).</>,
        <>(c) Khi <Tex>{"d = 100"}</Tex>: <Tex>{"\\ell = 10^{-0.03} \\approx 0.933"}</Tex> (phải vươn tới 93.3% trên MỌI đặc trưng mới nhặt đủ 10 điểm — không còn khái niệm “lân cận” nữa!).</>,
      ],
      finalAnswer: (
        <>
          Chiều dài cạnh tăng từ <strong>3.2% (2D) → 50.1% (10D) → 93.3% (100D)</strong>; vì vậy với ảnh hoặc văn bản nhiều
          chiều, bắt buộc phải rút trích đặc trưng (PCA / Neural Embedding) trước khi chạy KNN.
        </>
      ),
    },
    {
      title: "Chọn K chẵn hay lẻ và xử lý hòa phiếu (Tie-breaking)",
      kind: "Thực hành & Bẫy thường gặp",
      sourceNote: "Kinh nghiệm thực hành thiết kế KNN",
      problem: (
        <>
          (1) Trong bài toán phân loại nhị phân (2 lớp), tại sao người ta luôn khuyên chọn <Tex>{"K"}</Tex> là{" "}
          <strong>số lẻ</strong> (<Tex>{"K = 3, 5, 7, \\dots"}</Tex>)? (2) Nếu bài toán có <strong>3 lớp</strong> và chọn{" "}
          <Tex>{"K = 5"}</Tex>, liệu có còn xảy ra hòa phiếu không và xử lý thế nào?
        </>
      ),
      hint: <>Thử phân tích tổng 5 phiếu chia cho 3 lớp!</>,
      solutionSteps: [
        <>(1) Với 2 lớp và bỏ phiếu đều, nếu <Tex>{"K"}</Tex> chẵn (như <Tex>{"K = 4"}</Tex>) rất dễ gặp tỷ số hòa <Tex>{"2 - 2"}</Tex>. Khi <Tex>{"K"}</Tex> lẻ, tổng hai số nguyên bằng số lẻ nên chắc chắn không thể bằng nhau!</>,
        <>(2) Với 3 lớp và <Tex>{"K = 5"}</Tex>, <strong>vẫn hòa phiếu bình thường</strong> — ví dụ Lớp 0 được 2 phiếu, Lớp 1 được 2 phiếu, Lớp 2 được 1 phiếu (đồng hạng nhất 2–2)!</>,
        <>Ba cách phá thế hòa chuẩn mực: (i) Chuyển sang <strong>trọng số nghịch đảo khoảng cách</strong> (xác suất hai tổng số thực bằng nhau là 0); (ii) Giảm tạm thời <Tex>{"K \\leftarrow K - 1"}</Tex> cho tới khi phá hòa; hoặc (iii) Chọn lớp chứa láng giềng thứ nhất gần nhất.</>,
      ],
      finalAnswer: (
        <>
          <Tex>{"K"}</Tex> lẻ chỉ triệt tiêu hòa phiếu cho phân loại <strong>2 lớp</strong>; với bài toán đa lớp (
          <Tex>{"C \\ge 3"}</Tex>), dùng <strong>trọng số khoảng cách</strong> là cách phá hòa tự nhiên và chính xác nhất.
        </>
      ),
    },
  ],
  takeaways: [
    <>KNN là thuật toán phi tham số (Lazy Learning): không tốn chi phí huấn luyện nhưng phải lưu dữ liệu và tính khoảng cách lúc dự đoán.</>,
    <>Hằng đẳng thức <Tex>{"\\|\\mathbf{x} - \\mathbf{z}\\|_2^2 = \\|\\mathbf{x}\\|_2^2 + \\|\\mathbf{z}\\|_2^2 - 2\\mathbf{x}^T\\mathbf{z}"}</Tex> là chìa khóa vector hóa KNN bằng phép nhân ma trận tốc độ cao.</>,
    <>Siêu tham số <Tex>{"K"}</Tex> điều tiết Bias–Variance (<Tex>{"K"}</Tex> nhỏ dễ nhiễu, <Tex>{"K"}</Tex> lớn biên trơn), kết hợp trọng số <Tex>{"1/(d^2 + \\epsilon)"}</Tex> để tôn trọng các láng giềng sát vách.</>,
    <>KNN cực nhạy với thang đo đặc trưng (phải chuẩn hóa trước!) và suy giảm hiệu năng khi số chiều <Tex>{"d"}</Tex> quá lớn nếu không giảm chiều.</>,
  ],
};

export default function KnnLesson() {
  return <CompleteLesson data={data} />;
}
