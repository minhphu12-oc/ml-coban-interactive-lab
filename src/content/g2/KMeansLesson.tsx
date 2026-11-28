"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Slider } from "@/components/lab/LabShell";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  assignClusters,
  kmeansObjective,
  updateCentroids,
  type Point2D,
} from "@/lib/ml/g2";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const INK = "var(--ink)";

const CLUSTER_PALETTE = [
  "var(--accent)",
  "var(--coral)",
  "var(--green)",
  "var(--purple)",
  "var(--amber)",
  "var(--ink)",
];

/* ---------------- Multi-blob 2D Cloud & State Helpers ---------------- */

function makeClusterCloud(rand: () => number): Point2D[] {
  const blobs = [
    { cx: 2.3, cy: 7.4 },
    { cx: 7.5, cy: 7.5 },
    { cx: 2.6, cy: 2.5 },
    { cx: 7.4, cy: 2.7 },
  ];
  const pts: Point2D[] = [];
  let id = 1;
  for (const b of blobs) {
    for (let i = 0; i < 11; i++) {
      pts.push({
        id: id++,
        x: clamp(b.cx + (rand() - 0.5) * 2.4, 0.5, 9.5),
        y: clamp(b.cy + (rand() - 0.5) * 2.4, 0.5, 9.5),
      });
    }
  }
  return pts;
}

function initCentroidsFromSeed(k: number, rand: () => number): Point2D[] {
  // Place initial centroids off-center so movement trails are rich and clear!
  return Array.from({ length: k }, (_, idx) => ({
    id: idx,
    x: clamp(3.6 + (rand() - 0.5) * 3.8, 1.0, 9.0),
    y: clamp(4.8 + (rand() - 0.5) * 3.8, 1.0, 9.0),
  }));
}

type KMeansSimState = {
  k: number;
  points: Point2D[];
  centroids: Point2D[];
  trails: Point2D[][];
  assignments: number[] | null;
  nextAction: "assign" | "update";
  converged: boolean;
  lossHistory: number[];
  halfSteps: number;
};

function createSimState(points: Point2D[], k: number, rand: () => number): KMeansSimState {
  const centroids = initCentroidsFromSeed(k, rand);
  return {
    k,
    points,
    centroids,
    trails: centroids.map((c) => [{ ...c }]),
    assignments: null,
    nextAction: "assign",
    converged: false,
    lossHistory: [],
    halfSteps: 0,
  };
}

function stepSimState(s: KMeansSimState): KMeansSimState {
  if (s.converged) return s;

  if (s.nextAction === "assign") {
    const nextAssign = assignClusters(s.points, s.centroids);
    const sameAsBefore =
      s.assignments !== null &&
      s.assignments.length === nextAssign.length &&
      s.assignments.every((v, idx) => v === nextAssign[idx]);

    const loss = kmeansObjective(s.points, nextAssign, s.centroids);
    return {
      ...s,
      assignments: nextAssign,
      nextAction: "update",
      converged: sameAsBefore && s.halfSteps > 0,
      lossHistory: [...s.lossHistory, loss],
      halfSteps: s.halfSteps + 1,
    };
  }

  // Update centroids M given current assignments Y
  const curAssign = s.assignments ?? assignClusters(s.points, s.centroids);
  const nextCentroids = updateCentroids(s.points, curAssign, s.centroids);
  const maxShift = nextCentroids.reduce(
    (mx, c, idx) => Math.max(mx, Math.hypot(c.x - s.centroids[idx].x, c.y - s.centroids[idx].y)),
    0,
  );
  const loss = kmeansObjective(s.points, curAssign, nextCentroids);
  return {
    ...s,
    centroids: nextCentroids,
    trails: s.trails.map((tr, idx) => [...tr, { ...nextCentroids[idx] }]),
    nextAction: "assign",
    converged: maxShift < 1e-5,
    lossHistory: [...s.lossHistory, loss],
    halfSteps: s.halfSteps + 1,
  };
}

function KMeansLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [sim, setSim] = useState<KMeansSimState>(() => {
    const r = mulberry32(314);
    const pts = makeClusterCloud(r);
    return createSimState(pts, 4, r);
  });
  const [autoPlay, setAutoPlay] = useState(false);

  const advanceOneStep = useCallback(() => {
    setSim((prev) => stepSimState(prev));
  }, []);

  useEffect(() => {
    if (!autoPlay || sim.converged) return;
    const id = window.setInterval(() => {
      setSim((prev) => {
        const next = stepSimState(prev);
        if (next.converged) setAutoPlay(false);
        return next;
      });
    }, 520);
    return () => window.clearInterval(id);
  }, [autoPlay, sim.converged]);

  const currentLoss =
    sim.lossHistory.length > 0
      ? sim.lossHistory[sim.lossHistory.length - 1]
      : kmeansObjective(sim.points, assignClusters(sim.points, sim.centroids), sim.centroids);

  useEffect(() => {
    store.setValues({
      K: String(sim.k),
      N: String(sim.points.length),
      distortion: fmt(currentLoss, 2),
      stepIdx: String(sim.halfSteps),
    });
  }, [store, sim.k, sim.points.length, currentLoss, sim.halfSteps]);

  // Voronoi 28x28 grid
  const GRID = 28;
  const voronoi = useMemo(() => {
    const cells: { gx: number; gy: number; c: number }[] = [];
    for (let gx = 0; gx < GRID; gx++) {
      for (let gy = 0; gy < GRID; gy++) {
        const x = ((gx + 0.5) / GRID) * 10;
        const y = ((gy + 0.5) / GRID) * 10;
        const c = assignClusters([{ x, y }], sim.centroids)[0] ?? 0;
        cells.push({ gx, gy, c });
      }
    }
    return cells;
  }, [sim.centroids]);

  const VB = 420;
  const PAD = 34;
  const S = (VB - 2 * PAD) / 10;
  const sx = (x: number) => PAD + x * S;
  const sy = (y: number) => VB - PAD - y * S;

  const maxHistLoss = Math.max(...sim.lossHistory, currentLoss, 1);

  return (
    <LabShell
      title="Phân cụm K-Means từng bước (Voronoi & Quỹ đạo Tâm cụm)"
      hint="Bấm luân phiên Bước gán cụm (Y) → Bước cập nhật tâm (M) để thấy hàm mất mát giảm đơn điệu từng nửa bước!"
      toolbar={
        <>
          <LabButton
            variant="primary"
            disabled={sim.converged}
            onClick={() => {
              setAutoPlay(false);
              advanceOneStep();
            }}
          >
            {sim.converged
              ? "✓ Đã hội tụ"
              : sim.nextAction === "assign"
                ? "Bước gán cụm (Y)"
                : "Bước cập nhật tâm (M)"}
          </LabButton>
          <LabButton
            disabled={sim.converged}
            onClick={() => setAutoPlay((p) => !p)}
          >
            {autoPlay ? "⏸ Tạm dừng" : "▶ Tự động"}
          </LabButton>
          <LabButton
            onClick={() => {
              setAutoPlay(false);
              setSim((prev) => createSimState(prev.points, prev.k, Math.random));
            }}
          >
            ↺ Khởi tạo tâm mới
          </LabButton>
          <LabButton
            onClick={() => {
              setAutoPlay(false);
              setSim((prev) => createSimState(makeClusterCloud(Math.random), prev.k, Math.random));
            }}
          >
            ↻ Đám mây mới
          </LabButton>
        </>
      }
      controls={
        <>
          <Slider
            label="Số lượng cụm"
            tex="K"
            tok="K"
            value={sim.k}
            min={2}
            max={6}
            step={1}
            format={(v) => String(Math.round(v))}
            onChange={(v) => {
              const newK = Math.round(v);
              setAutoPlay(false);
              setSim((prev) => createSimState(prev.points, newK, mulberry32(100 + newK * 17)));
            }}
          />

          {/* Monotonic Distortion Sparkline */}
          <div className="rounded-xl border border-line bg-paper/70 p-3">
            <div className="mb-1.5 flex items-center justify-between text-[11.5px]">
              <span className="text-muted">Đồ thị giảm đơn điệu L(Y, M)</span>
              <span className="font-mono font-semibold text-ink">
                {sim.lossHistory.length > 0 ? fmt(currentLoss, 1) : "Chưa gán"}
              </span>
            </div>
            <div className="flex h-14 items-end gap-1 rounded-lg bg-surface p-1.5">
              {sim.lossHistory.length === 0 ? (
                <span className="m-auto text-[11px] text-muted">
                  Bấm &ldquo;Bước gán cụm (Y)&rdquo; để bắt đầu
                </span>
              ) : (
                sim.lossHistory.map((val, idx) => {
                  const pct = clamp((val / maxHistLoss) * 100, 8, 100);
                  const isAssignStep = idx % 2 === 0;
                  return (
                    <div
                      key={idx}
                      title={`Nửa bước ${idx + 1}: L = ${fmt(val, 2)}`}
                      className="flex-1 rounded-t transition-all duration-300"
                      style={{
                        height: `${pct}%`,
                        background: isAssignStep ? ACCENT : GREEN,
                      }}
                    />
                  );
                })
              )}
            </div>
            <div className="mt-1.5 flex justify-between text-[10.5px] text-muted">
              <span>■ Lam: Sau bước gán Y</span>
              <span>■ Lục: Sau cập nhật M</span>
            </div>
          </div>
        </>
      }
      stats={[
        { label: "Số cụm K", value: String(sim.k), tok: "K" },
        { label: "Tổng mẫu N", value: String(sim.points.length), tok: "N" },
        {
          label: "Biến dạng L(Y, M)",
          value: fmt(currentLoss, 2),
          tok: "lossKM",
          color: CORAL,
        },
        {
          label: "Bước kế tiếp",
          value: sim.converged ? "Hội tụ (Δ = 0)" : sim.nextAction === "assign" ? "Tìm Y tối ưu" : "Tìm M tối ưu",
          color: sim.converged ? GREEN : ACCENT,
        },
      ]}
    >
      <svg viewBox={`0 0 ${VB} ${VB}`} className="block aspect-square w-full select-none">
        <defs>
          <clipPath id="km-clip">
            <rect x={PAD} y={PAD} width={VB - 2 * PAD} height={VB - 2 * PAD} />
          </clipPath>
        </defs>

        <g clipPath="url(#km-clip)">
          {/* Voronoi background cells */}
          {voronoi.map((cell) => {
            const sz = (VB - 2 * PAD) / GRID;
            return (
              <rect
                key={`${cell.gx}-${cell.gy}`}
                x={PAD + cell.gx * sz}
                y={VB - PAD - (cell.gy + 1) * sz}
                width={sz + 0.6}
                height={sz + 0.6}
                fill={CLUSTER_PALETTE[cell.c % CLUSTER_PALETTE.length]}
                fillOpacity={0.11}
              />
            );
          })}
        </g>

        {/* Grid */}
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

        <g clipPath="url(#km-clip)">
          {/* Spokes from points to assigned centroids */}
          {sim.assignments &&
            sim.points.map((pt, idx) => {
              const cIdx = sim.assignments![idx] ?? 0;
              const cent = sim.centroids[cIdx];
              if (!cent) return null;
              return (
                <line
                  key={`sp-${idx}`}
                  x1={sx(pt.x)}
                  y1={sy(pt.y)}
                  x2={sx(cent.x)}
                  y2={sy(cent.y)}
                  stroke={CLUSTER_PALETTE[cIdx % CLUSTER_PALETTE.length]}
                  strokeOpacity={active === "lossKM" || active === "yik" ? 0.55 : 0.24}
                  strokeWidth={1.1}
                />
              );
            })}

          {/* Data Points */}
          {sim.points.map((pt, idx) => {
            const assigned = sim.assignments ? sim.assignments[idx] : null;
            const color =
              assigned !== null
                ? CLUSTER_PALETTE[assigned % CLUSTER_PALETTE.length]
                : "var(--muted)";
            return (
              <circle
                key={pt.id ?? idx}
                cx={sx(pt.x)}
                cy={sy(pt.y)}
                r={5.2}
                fill={color}
                stroke="var(--surface)"
                strokeWidth={1.6}
                className="transition-colors duration-300"
              />
            );
          })}

          {/* Centroid Movement Trails */}
          {sim.trails.map((trail, kIdx) => {
            if (trail.length < 2) return null;
            const pathD = trail
              .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
              .join(" ");
            const col = CLUSTER_PALETTE[kIdx % CLUSTER_PALETTE.length];
            return (
              <g key={`tr-${kIdx}`}>
                <path
                  d={pathD}
                  fill="none"
                  stroke={col}
                  strokeWidth={2.2}
                  strokeDasharray="4 3"
                />
                {trail.slice(0, -1).map((oldP, stepI) => (
                  <circle
                    key={stepI}
                    cx={sx(oldP.x)}
                    cy={sy(oldP.y)}
                    r={3.2}
                    fill="var(--surface)"
                    stroke={col}
                    strokeWidth={1.5}
                  />
                ))}
              </g>
            );
          })}

          {/* Current Centroid Crosshairs */}
          {sim.centroids.map((c, kIdx) => {
            const col = CLUSTER_PALETTE[kIdx % CLUSTER_PALETTE.length];
            const cx = sx(c.x);
            const cy = sy(c.y);
            return (
              <g key={`c-${kIdx}`}>
                <circle
                  cx={cx}
                  cy={cy}
                  r={active === "mk" ? 13 : 10.5}
                  fill="var(--surface)"
                  stroke={col}
                  strokeWidth={2.8}
                />
                <line x1={cx - 6} y1={cy} x2={cx + 6} y2={cy} stroke={col} strokeWidth={2.2} />
                <line x1={cx} y1={cy - 6} x2={cx} y2={cy + 6} stroke={col} strokeWidth={2.2} />
              </g>
            );
          })}
        </g>
      </svg>
    </LabShell>
  );
}

/* ---------------- Tokens & Complete Lesson Data ---------------- */

const tokens: Record<string, TokenInfo> = {
  lossKM: {
    label: "Hàm mất mát biến dạng L(Y, M)",
    desc: "Tổng bình phương khoảng cách từ mọi điểm dữ liệu tới tâm cụm mà nó được phân vào (Within-Cluster Sum of Squares).",
    live: "distortion",
    color: CORAL,
  },
  N: {
    label: "Số điểm dữ liệu N",
    desc: "Kích thước tập mẫu chưa gán nhãn.",
    live: "N",
    color: INK,
  },
  K: {
    label: "Số lượng cụm K",
    desc: "Siêu tham số do người dùng chỉ định trước (hoặc chọn qua Elbow / Silhouette).",
    live: "K",
    color: ACCENT,
  },
  yik: {
    label: "Biến chỉ báo phân cụm y_ik ∈ {0, 1}",
    desc: "Bằng 1 nếu điểm x_i thuộc cụm k và bằng 0 cho mọi cụm còn lại (vector hàng y_i là mã One-Hot).",
    color: PURPLE,
  },
  mk: {
    label: "Tâm cụm (Centroid) m_k",
    desc: "Điểm đại diện trung tâm của cụm thứ k — tại nghiệm tối ưu chính là trung bình cộng các điểm trong cụm.",
    color: GREEN,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Giả sử một chuỗi siêu thị muốn đặt <Tex>{"K = 4"}</Tex> trạm giao hàng nhanh phục vụ <Tex>{"N = 10{,}000"}</Tex>{" "}
        hộ dân trong thành phố sao cho tổng bình phương quãng đường từ mỗi hộ tới trạm gần nhất là nhỏ nhất — nhưng chưa
        hề biết hộ nào thuộc trạm nào, cũng chưa biết toạ độ đặt 4 trạm! Trong Chương 4 &amp; 5 của{" "}
        <em>Machine Learning cơ bản</em>, bài toán Học không giám sát kinh điển này được giải quyết trọn vẹn bằng thuật
        toán <strong>K-Means Clustering</strong>.
      </P>
      <P>
        Dù việc tìm đồng thời cả nhãn phân cụm <Tex>{"\\mathbf{Y}"}</Tex> lẫn tâm cụm <Tex>{"\\mathbf{M}"}</Tex> là bài
        toán không lồi (NP-hard), K-Means tháo gỡ thế bế tắc bằng nguyên lý <strong>chia để trị luân phiên</strong>: cố
        định các trạm để giao từng hộ về trạm gần nhất, sau đó cố định danh sách hộ dân để dời mỗi trạm về đúng trọng tâm
        địa lý của khu vực mình phụ trách!
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Biểu diễn ma trận One-Hot Y của sách MLCB",
      tex: "\\mathbf{y}_i = [y_{i1}, \\dots, y_{iK}] \\in \\{0, 1\\}^K, \\qquad \\sum_{k=1}^K y_{ik} = 1",
      body: "Mỗi điểm dữ liệu thứ i được gán một vector hàng mã hóa One-Hot y_i: chỉ đúng một phần tử bằng 1 tại cụm nó thuộc về, các phần tử còn lại bằng 0. Ràng buộc tổng bằng 1 đảm bảo mỗi điểm thuộc về một và chỉ một cụm (Hard Clustering).",
    },
    {
      title: "Cực tiểu địa phương & Khởi tạo thông minh K-Means++",
      tex: "P(\\text{chọn } \\mathbf{x}_i \\text{ làm tâm tiếp theo}) \\propto \\min_{j < k} \\|\\mathbf{x}_i - \\mathbf{m}_j\\|_2^2",
      body: "Nếu chọn ngẫu nhiên 2 tâm ban đầu rơi sát nhau trong cùng một đám mây, K-Means dễ kẹt ở nghiệm xấu (chia đôi 1 cụm thật và gộp 2 cụm xa làm một). K-Means++ khắc phục bằng cách ưu tiên chọn tâm mới ở xa các tâm đã có.",
    },
    {
      title: "Làm sao chọn số cụm K: Phương pháp Khuỷu tay (Elbow)",
      tex: "K \\uparrow \\implies \\mathcal{L}(\\mathbf{Y}^*, \\mathbf{M}^*) \\downarrow \\quad (K = N \\implies \\mathcal{L} = 0!)",
      body: "Không thể chọn K bằng cách cực tiểu hóa L(Y, M) vì với K = N mỗi điểm tự làm một cụm thì L = 0 vô nghĩa! Ta vẽ đồ thị L theo K và chọn điểm 'khuỷu tay' — nơi tốc độ giảm sai số chững lại đột ngột.",
    },
    {
      title: "Nén ảnh có tổn hao & Phân vùng ảnh (Chương 5 MLCB)",
      tex: "24\\text{-bit RGB } (2^{24} \\approx 16.7\\text{ triệu màu}) \\xrightarrow{K=16} 4\\text{-bit Index } (\\text{giảm } 83\\% \\text{ dung lượng})",
      body: "Xem mỗi pixel là một điểm 3 chiều [R, G, B] ∈ [0,255]³. Chạy K-Means với K = 16 tìm ra bảng 16 màu đại diện: thay mỗi pixel bằng mã số 4-bit của tâm màu gần nhất vừa nén dung lượng ảnh gấp 6 lần, vừa tự động tách nền – vật thể!",
    },
  ],
  formulas: [
    {
      title: "Hàm Mất mát Biến dạng (Distortion / Within-Cluster Sum of Squares)",
      caption: "Đo độ cô đặc của các cụm thông qua tổng bình phương khoảng cách nội cụm",
      tex: "\\tok{lossKM}{\\mathcal{L}(\\mathbf{Y}, \\mathbf{M})} = \\sum_{i=1}^{\\tok{N}{N}} \\sum_{k=1}^{\\tok{K}{K}} \\tok{yik}{y_{ik}} \\|\\mathbf{x}_i - \\tok{mk}{\\mathbf{m}_k}\\|_2^2 \\qquad \\text{với } \\tok{yik}{y_{ik}} \\in \\{0, 1\\},\\; \\sum_{k=1}^{\\tok{K}{K}} \\tok{yik}{y_{ik}} = 1",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao bắt buộc phải có đồng thời cả hai điều kiện <Tex>{"y_{ik} \\in \\{0, 1\\}"}</Tex> và{" "}
              <Tex>{"\\sum_{k=1}^K y_{ik} = 1"}</Tex>? Nếu bỏ điều kiện tổng bằng 1 thì chuyện gì xảy ra?
            </>
          ),
          answer: (
            <>
              Vì mọi bình phương khoảng cách <Tex>{"\\|\\mathbf{x}_i - \\mathbf{m}_k\\|_2^2 \\ge 0"}</Tex> đều không âm,
              nếu không bắt buộc <Tex>{"\\sum_{k=1}^K y_{ik} = 1"}</Tex>, thuật toán sẽ lập tức chọn nghiệm tầm thường{" "}
              <Tex>{"y_{ik} = 0"}</Tex> với mọi <Tex>{"i, k"}</Tex> (không nhận điểm nào vào bất kỳ cụm nào!) để đạt{" "}
              <Tex>{"\\mathcal{L} = 0"}</Tex>!
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao bài toán tối ưu <Tex>{"\\min_{\\mathbf{Y}, \\mathbf{M}} \\mathcal{L}(\\mathbf{Y}, \\mathbf{M})"}</Tex>{" "}
              không lồi và không thể giải bằng một công thức nghiệm đóng duy nhất như Hồi quy tuyến tính?
            </>
          ),
          answer: (
            <>
              Thứ nhất, miền giá trị của <Tex>{"y_{ik} \\in \\{0, 1\\}"}</Tex> là <strong>tập rời rạc</strong> (có{" "}
              <Tex>{"K^N"}</Tex> cách phân hoạch — với <Tex>{"N=100, K=4"}</Tex> đã là <Tex>{"1.6 \\times 10^{60}"}</Tex>{" "}
              trường hợp!). Thứ hai, có tích nhân chéo giữa hai ẩn <Tex>{"y_{ik}"}</Tex> và <Tex>{"\\mathbf{m}_k"}</Tex>,
              tạo ra rất nhiều hố cực tiểu địa phương khi hoán vị hoặc dịch chuyển các tâm cụm.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính hàm biến dạng L(Y, M) cho 4 điểm trên trục số",
          scenario: (
            <>
              Cho 4 điểm 1 chiều <Tex>{"x = [1,\\, 3,\\, 8,\\, 10]"}</Tex> với <Tex>{"K = 2"}</Tex> tâm cụm{" "}
              <Tex>{"m_1 = 2,\\; m_2 = 9"}</Tex> và phân hoạch <Tex>{"C_1 = \\{1, 3\\},\\; C_2 = \\{8, 10\\}"}</Tex>. Tính{" "}
              <Tex>{"\\mathcal{L}(\\mathbf{Y}, \\mathbf{M})"}</Tex>!
            </>
          ),
          steps: [
            <>Ma trận One-Hot <Tex>{"\\mathbf{Y}"}</Tex> có 2 hàng đầu là <Tex>{"[1, 0]"}</Tex> và 2 hàng sau là <Tex>{"[0, 1]"}</Tex>.</>,
            <>Đóng góp của cụm 1: <Tex>{"(1 - 2)^2 + (3 - 2)^2 = 1 + 1 = 2"}</Tex>.</>,
            <>Đóng góp của cụm 2: <Tex>{"(8 - 9)^2 + (10 - 9)^2 = 1 + 1 = 2"}</Tex>.</>,
          ],
          result: (
            <>
              Tổng biến dạng nội cụm đạt cực tiểu toàn cục <Tex>{"\\mathcal{L} = 2 + 2 = \\mathbf{4}"}</Tex>.
            </>
          ),
        },
        {
          title: "Tính tỷ lệ nén dung lượng ảnh bằng K-Means Color Quantization",
          scenario: (
            <>
              Một bức ảnh màu kích thước <Tex>{"1000 \\times 1000"}</Tex> pixel (<Tex>{"10^6"}</Tex> điểm ảnh), mỗi pixel
              gốc dùng 3 byte RGB (24 bit). Nếu nén bằng K-Means với <Tex>{"K = 16"}</Tex> màu, dung lượng giảm bao nhiêu?
            </>
          ),
          steps: [
            <>Dung lượng ảnh thô ban đầu: <Tex>{"10^6 \\times 24\\text{ bit} = 24{,}000{,}000\\text{ bit} \\approx 3.0\\text{ MB}"}</Tex>.</>,
            <>Sau K-Means (<Tex>{"K = 16 = 2^4"}</Tex>): bảng màu lưu 16 tâm tốn <Tex>{"16 \\times 24 = 384\\text{ bit}"}</Tex> (không đáng kể), và mỗi pixel chỉ cần lưu chỉ số cụm dài <strong>4 bit</strong>!</>,
            <>Dung lượng mới: <Tex>{"10^6 \\times 4 + 384 \\approx 4{,}000{,}384\\text{ bit} \\approx 0.5\\text{ MB}"}</Tex>.</>,
          ],
          result: (
            <>
              Dung lượng ảnh giảm tròn <strong>6 lần (tiết kiệm 83.3% bộ nhớ)</strong> từ 3.0 MB xuống 0.5 MB!
            </>
          ),
        },
      ],
    },
    {
      title: "Thuật toán Tối ưu Luân phiên (Lloyd's Algorithm) & Đảm bảo Hội tụ",
      caption: "Mỗi nửa bước đều làm giảm (hoặc giữ nguyên) hàm mục tiêu bị chặn dưới bởi 0",
      tex: "\\text{Bước 1: } k_i^* = \\arg\\min_{k} \\|\\mathbf{x}_i - \\tok{mk}{\\mathbf{m}_k}\\|_2^2 \\qquad \\text{Bước 2: } \\tok{mk}{\\mathbf{m}_k} = \\frac{\\sum_{i=1}^{\\tok{N}{N}} \\tok{yik}{y_{ik}}\\mathbf{x}_i}{\\sum_{i=1}^{\\tok{N}{N}} \\tok{yik}{y_{ik}}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao ở Bước 2 (cố định <Tex>{"\\mathbf{Y}"}</Tex>), trung bình cộng số học của các điểm trong cụm lại chính
              xác là điểm tối ưu hóa tổng bình phương khoảng cách?
            </>
          ),
          answer: (
            <>
              Khi cố định <Tex>{"\\mathbf{Y}"}</Tex>, hàm mục tiêu tách thành <Tex>{"K"}</Tex> hàm lồi bậc hai độc lập cho
              từng tâm <Tex>{"\\mathbf{m}_k"}</Tex>: <Tex>{"g(\\mathbf{m}_k) = \\sum_{i=1}^N y_{ik}\\|\\mathbf{x}_i - \\mathbf{m}_k\\|_2^2"}</Tex>.
              Lấy đạo hàm theo vector <Tex>{"\\mathbf{m}_k"}</Tex> và cho bằng <Tex>{"\\mathbf{0}"}</Tex>:{" "}
              <Tex>{"\\nabla_{\\mathbf{m}_k} g = 2\\sum_{i=1}^N y_{ik}(\\mathbf{m}_k - \\mathbf{x}_i) = \\mathbf{0} \\iff \\mathbf{m}_k \\sum_i y_{ik} = \\sum_i y_{ik}\\mathbf{x}_i"}</Tex>{" "}
              — chia cho số phần tử <Tex>{"N_k = \\sum_i y_{ik}"}</Tex> ta thu được trung bình cộng!
            </>
          ),
        },
        {
          question: <>Làm sao chứng minh K-Means chắc chắn dừng lại sau hữu hạn bước chứ không lặp vô tận?</>,
          answer: (
            <>
              Số cách phân chia <Tex>{"N"}</Tex> điểm vào <Tex>{"K"}</Tex> cụm là hữu hạn (tối đa <Tex>{"K^N"}</Tex>). Ở
              mỗi vòng lặp, cả Bước 1 lẫn Bước 2 đều làm <Tex>{"\\mathcal{L}(\\mathbf{Y}, \\mathbf{M})"}</Tex> giảm nghiêm
              ngặt (nếu phân hoạch thay đổi). Vì một dãy giảm nghiêm ngặt trên tập hữu hạn các giá trị tối ưu ứng với từng
              phân hoạch không bao giờ quay lại phân hoạch cũ, thuật toán bắt buộc phải dừng sau hữu hạn vòng!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Mô phỏng bằng tay 1 vòng lặp đầy đủ của K-Means trên mặt phẳng 2D",
          scenario: (
            <>
              Cho 4 điểm: <Tex>{"A(0,0),\\, B(0,2),\\, C(4,0),\\, D(4,2)"}</Tex>. Giả sử khởi tạo lệch 2 tâm tại{" "}
              <Tex>{"\\mathbf{m}_1^{(0)} = (1, 0)"}</Tex> và <Tex>{"\\mathbf{m}_2^{(0)} = (3, 0)"}</Tex>. Hãy chạy Bước 1 và
              Bước 2!
            </>
          ),
          steps: [
            <><strong>Bước 1 (Gán cụm Y):</strong> <Tex>{"A(0,0)"}</Tex> cách <Tex>{"\\mathbf{m}_1, \\mathbf{m}_2"}</Tex> bình phương là <Tex>{"1 < 9 \\to C_1"}</Tex>; <Tex>{"B(0,2)"}</Tex> có <Tex>{"1+4=5 < 9+4=13 \\to C_1"}</Tex>; tương tự <Tex>{"C(4,0), D(4,2) \\to C_2"}</Tex>. Lúc này <Tex>{"\\mathcal{L} = 1 + 5 + 1 + 5 = 12"}</Tex>.</>,
            <><strong>Bước 2 (Cập nhật tâm M):</strong> <Tex>{"\\mathbf{m}_1^{(1)} = \\frac{(0,0) + (0,2)}{2} = (0, 1)"}</Tex>; <Tex>{"\\mathbf{m}_2^{(1)} = \\frac{(4,0) + (4,2)}{2} = (4, 1)"}</Tex>. Tính lại <Tex>{"\\mathcal{L} = 1 + 1 + 1 + 1 = 4"}</Tex> (giảm mạnh từ 12 xuống 4!).</>,
            <>Thử lại Bước 1 lần nữa: nhãn không đổi ⇒ <strong>Thuật toán hội tụ ngay ở vòng 2!</strong></>,
          ],
          result: (
            <>
              Hai tâm hội tụ về <Tex>{"(0, 1)"}</Tex> và <Tex>{"(4, 1)"}</Tex>, hàm biến dạng giảm đơn điệu{" "}
              <strong>12 → 4</strong>.
            </>
          ),
        },
        {
          title: "Bẫy khởi tạo xấu rơi vào cực tiểu địa phương trên cùng 4 điểm trên!",
          scenario: (
            <>
              Vẫn 4 điểm <Tex>{"A(0,0),\\, B(0,2),\\, C(4,0),\\, D(4,2)"}</Tex>, nhưng chuyện gì xảy ra nếu vô tình khởi tạo
              theo chiều dọc <Tex>{"\\mathbf{m}_1^{(0)} = (2, -0.5)"}</Tex> và <Tex>{"\\mathbf{m}_2^{(0)} = (2, 2.5)"}</Tex>?
            </>
          ),
          steps: [
            <><strong>Bước 1:</strong> Hai điểm dưới <Tex>{"A(0,0), C(4,0)"}</Tex> gần <Tex>{"\\mathbf{m}_1"}</Tex> hơn nên vào <Tex>{"C_1"}</Tex>; hai điểm trên <Tex>{"B(0,2), D(4,2)"}</Tex> vào <Tex>{"C_2"}</Tex>.</>,
            <><strong>Bước 2:</strong> Tâm mới <Tex>{"\\mathbf{m}_1^{(1)} = (2, 0)"}</Tex> và <Tex>{"\\mathbf{m}_2^{(1)} = (2, 2)"}</Tex>. Kiểm tra lại Bước 1: không điểm nào đổi cụm — thuật toán <strong>dừng hẳn</strong> với <Tex>{"\\mathcal{L} = 4 + 4 + 4 + 4 = 16"}</Tex> (tệ gấp 4 lần nghiệm toàn cục <Tex>{"\\mathcal{L} = 4"}</Tex>!). </>,
          ],
          result: (
            <>
              K-Means bị kẹt ở cực tiểu địa phương <Tex>{"\\mathcal{L} = 16 > 4"}</Tex> — đó là lý do thực tế luôn chạy{" "}
              <code>n_init = 10</code> lần với <strong>K-Means++</strong> rồi giữ lần có <Tex>{"\\mathcal{L}"}</Tex> nhỏ nhất!
            </>
          ),
        },
      ],
    },
  ],
  lab: <KMeansLab />,
  experiments: [
    <>Để mặc định <Tex>{"K = 4"}</Tex> và bấm xen kẽ <strong>Bước gán cụm (Y)</strong> rồi <strong>Bước cập nhật tâm (M)</strong>: nhìn biểu đồ cột bên phải hạ thấp bậc thang sau mỗi nửa bước và các vệt đứt nét ghi lại đường đi của 4 tâm chữ thập về giữa 4 đám mây!</>,
    <>Bấm <strong>↺ Khởi tạo tâm mới</strong> vài lần rồi bấm <strong>▶ Tự động</strong>: thỉnh thoảng bạn sẽ bắt gặp 1 tâm bị kẹt giữa hai đám mây trong khi 2 tâm khác tranh nhau 1 đám mây — minh chứng sống động của cực tiểu địa phương!</>,
    <>Kéo thanh trượt xuống <Tex>{"K = 2"}</Tex> rồi tăng dần lên <Tex>{"K = 3, 4, 5, 6"}</Tex> và ghi lại giá trị <em>Biến dạng L(Y, M)</em> lúc hội tụ: từ <Tex>{"K=2 \\to 4"}</Tex> lỗi sụt rất sâu, nhưng từ <Tex>{"K=4 \\to 6"}</Tex> lỗi giảm không đáng kể (đúng điểm khuỷu tay <strong>Elbow tại K = 4</strong>!).</>,
  ],
  applications: [
    {
      field: "Thị giác Máy tính & Đồ họa",
      title: "Nén ảnh (Color Quantization) & Tách nền Đối tượng",
      formulaLink: "\\mathbf{p}_{ij} = [R, G, B]^T \\mapsto \\mathbf{m}_{k^*}, \\quad k^* \\in \\{1,\\dots,K\\}",
      description: "Ứng dụng nổi tiếng trong Chương 5 sách MLCB: gom hàng trăm nghìn điểm ảnh thành K cụm màu đồng nhất để nén ảnh GIF/PNG-8 hoặc tự động tách vùng phổi/khối u trên ảnh y tế mà không cần nhãn huấn luyện.",
    },
    {
      field: "Cơ sở dữ liệu Vector Tỷ quy mô (FAISS / ScaNN)",
      title: "Inverted File Index (IVF) & Product Quantization (PQ)",
      formulaLink: "\\mathbf{x} \\in \\mathbb{R}^{768} = [\\mathbf{x}^{(1)}, \\dots, \\mathbf{x}^{(M)}] \\mapsto [c_1, \\dots, c_M]",
      description: "Để tìm kiếm trên 1 tỷ vector của Google hay Meta, thư viện FAISS dùng K-Means chia không gian thành hàng nghìn ô Voronoi (IVF) và nén từng khúc vector bằng K-Means con (PQ), giảm RAM 32 lần!",
    },
    {
      field: "Phân tích Kinh doanh & Marketing",
      title: "Phân khúc khách hàng RFM (Recency – Frequency – Monetary)",
      formulaLink: "\\mathbf{x}_u = [\\tilde{R}_u,\\; \\tilde{F}_u,\\; \\tilde{M}_u]^T",
      description: "Ngân hàng và sàn thương mại điện tử chuẩn hóa 3 chỉ số (Lần mua gần nhất, Tần suất mua, Tổng chi tiêu) rồi chạy K-Means để tự động khám phá nhóm Khách VIP, Khách sắp rời bỏ và Khách săn khuyến mãi.",
    },
  ],
  exercises: [
    {
      title: "Nếu thay khoảng cách bình phương Euclid L₂² bằng khoảng cách Manhattan L₁ thì tâm cụm là gì?",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\min_{\\mathbf{m}_k} \\sum_{i \\in C_k} \\|\\mathbf{x}_i - \\mathbf{m}_k\\|_1 = \\sum_{j=1}^d \\sum_{i \\in C_k} |x_{ij} - m_{kj}|",
      sourceNote: "Thuật toán K-Medians — chống nhiễu ngoại lai vượt trội",
      problem: (
        <>
          Trong K-Means tiêu chuẩn, cực tiểu hóa tổng bình phương <Tex>{"\\sum (x_i - m)^2"}</Tex> cho nghiệm là trung bình
          cộng (mean). Nếu ta đổi hàm mất mát sang chuẩn <Tex>{"L_1"}</Tex>:{" "}
          <Tex>{"g(m) = \\sum_{i=1}^n |x_i - m|"}</Tex>, hãy chứng minh giá trị <Tex>{"m^*"}</Tex> tối ưu chính là{" "}
          <strong>trung vị (median)</strong> của các điểm trong cụm!
        </>
      ),
      hint: <>Sắp xếp <Tex>{"x_{(1)} \\le x_{(2)} \\le \\dots \\le x_{(n)}"}</Tex> và tính đạo hàm <Tex>{"g'(m) = \\sum_{i=1}^n \\operatorname{sign}(m - x_i)"}</Tex>.</>,
      solutionSteps: [
        <>Đạo hàm (dưới) của <Tex>{"|x_i - m|"}</Tex> theo <Tex>{"m"}</Tex> bằng <Tex>{"-1"}</Tex> nếu <Tex>{"m < x_i"}</Tex> và bằng <Tex>{"+1"}</Tex> nếu <Tex>{"m > x_i"}</Tex>.</>,
        <>Tổng đạo hàm <Tex>{"g'(m) = (\\text{số điểm } < m) - (\\text{số điểm } > m)"}</Tex>.</>,
        <>Hàm lồi <Tex>{"g(m)"}</Tex> đạt cực tiểu khi <Tex>{"0"}</Tex> nằm trong đạo hàm dưới, tức là số điểm bên trái <Tex>{"m^*"}</Tex> cân bằng với số điểm bên phải <Tex>{"m^*"}</Tex> — đó chính xác là định nghĩa của <strong>trung vị mẫu (Median)</strong>!</>,
      ],
      finalAnswer: (
        <>
          Tâm cụm tối ưu dưới chuẩn <Tex>{"L_1"}</Tex> là <strong>vector trung vị theo từng tọa độ (K-Medians)</strong>,
          giúp tâm cụm không bị kéo lệch khi cụm có điểm ngoại lai cực đoan.
        </>
      ),
    },
    {
      title: "Tính xác suất khởi tạo tâm thứ hai của K-Means++",
      kind: "Tính toán",
      formulaTex: "p_i = \\frac{D(\\mathbf{x}_i)^2}{\\sum_{j=1}^N D(\\mathbf{x}_j)^2}",
      sourceNote: "Cơ chế toán học của init='k-means++'",
      problem: (
        <>
          Cho 4 điểm trên trục số: <Tex>{"x_1 = 0,\\; x_2 = 1,\\; x_3 = 2,\\; x_4 = 10"}</Tex>. Giả sử K-Means++ chọn ngẫu
          nhiên tâm đầu tiên là <Tex>{"m_1 = x_2 = 1"}</Tex>. Hãy tính xác suất để mỗi điểm còn lại được chọn làm tâm thứ
          hai <Tex>{"m_2"}</Tex>!
        </>
      ),
      hint: <>Tính bình phương khoảng cách từ từng điểm tới <Tex>{"m_1 = 1"}</Tex> rồi chia cho tổng.</>,
      solutionSteps: [
        <>Khoảng cách bình phương tới <Tex>{"m_1 = 1"}</Tex>: <Tex>{"D(x_1)^2 = (0-1)^2 = 1"}</Tex>; <Tex>{"D(x_2)^2 = 0"}</Tex>; <Tex>{"D(x_3)^2 = (2-1)^2 = 1"}</Tex>; <Tex>{"D(x_4)^2 = (10-1)^2 = 81"}</Tex>.</>,
        <>Tổng bình phương khoảng cách: <Tex>{"S = 1 + 0 + 1 + 81 = 83"}</Tex>.</>,
        <>Xác suất chọn từng điểm: <Tex>{"P(x_1) = \\frac{1}{83} \\approx 1.2\\%"}</Tex>, <Tex>{"P(x_2) = 0\\%"}</Tex>, <Tex>{"P(x_3) = \\frac{1}{83} \\approx 1.2\\%"}</Tex>, và <Tex>{"P(x_4) = \\frac{81}{83} \\approx 97.6\\%"}</Tex>!</>,
      ],
      finalAnswer: (
        <>
          Điểm tách biệt ở xa <Tex>{"x_4 = 10"}</Tex> có tới <strong>97.6% cơ hội</strong> được chọn làm tâm thứ hai, giúp
          K-Means++ tìm trúng cấu trúc cụm gần như ngay lập tức!
        </>
      ),
    },
    {
      title: "Những hạn chế cấu trúc của K-Means: Cụm hình vành khuyên & Cụm khác kích thước",
      kind: "Thực hành & Bẫy thường gặp",
      sourceNote: "Câu hỏi thảo luận cuối Chương 4 MLCB",
      problem: (
        <>
          K-Means ngầm giả định hình học gì về các cụm dữ liệu? Tại sao K-Means luôn thất bại khi phân tách hai đường tròn
          đồng tâm (cụm trong hình tròn nhỏ, cụm ngoài là vành khuyên bao quanh) dù chạy hàng nghìn lần khởi tạo lại? Gợi ý
          thuật toán thay thế!
        </>
      ),
      hint: <>Nhìn vào ranh giới giữa hai miền Voronoi bất kỳ: tập hợp các điểm cách đều hai tâm <Tex>{"\\|\\mathbf{x} - \\mathbf{m}_1\\|_2 = \\|\\mathbf{x} - \\mathbf{m}_2\\|_2"}</Tex> luôn có hình gì?</>,
      solutionSteps: [
        <>Khai triển <Tex>{"\\|\\mathbf{x} - \\mathbf{m}_1\\|_2^2 = \\|\\mathbf{x} - \\mathbf{m}_2\\|_2^2 \\iff 2(\\mathbf{m}_2 - \\mathbf{m}_1)^T\\mathbf{x} = \\|\\mathbf{m}_2\\|_2^2 - \\|\\mathbf{m}_1\\|_2^2"}</Tex> — ranh giới giữa hai cụm của K-Means <strong>luôn là đường thẳng (siêu phẳng trung trực)</strong>, nên mọi ô Voronoi đều là đa diện lồi!</>,
        <>Với hai đường tròn đồng tâm, cụm ngoài không lồi và có cùng tâm trọng lực với cụm trong; mọi đường thẳng đi qua mặt phẳng đều cắt đôi cả hai vòng tròn chứ không thể tách trong – ngoài.</>,
        <>Giải pháp thay thế: dùng <strong>DBSCAN</strong> (phân cụm dựa trên mật độ liên thông), <strong>Spectral Clustering</strong> (phân cụm đồ thị phổ), hoặc biến đổi sang tọa độ cực <Tex>{"r = \\sqrt{x_1^2 + x_2^2}"}</Tex> (Feature Engineering!) trước khi chạy K-Means.</>,
      ],
      finalAnswer: (
        <>
          K-Means chỉ tạo được các miền đa diện lồi (giả định cụm dạng cầu đẳng hướng cùng phương sai); với cụm phi lồi như
          vành khuyên cần dùng <strong>DBSCAN / Spectral Clustering</strong> hoặc biến đổi đặc trưng bán kính.
        </>
      ),
    },
  ],
  takeaways: [
    <>K-Means phân hoạch <Tex>{"N"}</Tex> điểm không nhãn thành <Tex>{"K"}</Tex> cụm bằng cách tối thiểu hóa tổng bình phương khoảng cách nội cụm <Tex>{"\\mathcal{L}(\\mathbf{Y}, \\mathbf{M})"}</Tex>.</>,
    <>Thuật toán lặp luân phiên 2 bước: gán mỗi điểm về tâm gần nhất (miền Voronoi) rồi dời tâm về trung bình cộng của cụm, đảm bảo <Tex>{"\\mathcal{L}"}</Tex> giảm đơn điệu và dừng sau hữu hạn bước.</>,
    <>Vì hàm mục tiêu không lồi, kết quả phụ thuộc vào vị trí tâm ban đầu — thực tế luôn dùng khởi tạo <strong>K-Means++</strong> lặp nhiều lần và chọn <Tex>{"K"}</Tex> qua phương pháp Elbow / Silhouette.</>,
    <>K-Means tỏa sáng trong phân khúc khách hàng, nén ảnh (Color Quantization) và đánh chỉ mục cơ sở dữ liệu vector quy mô lớn.</>,
  ],
};

export default function KMeansLesson() {
  return <CompleteLesson data={data} />;
}
