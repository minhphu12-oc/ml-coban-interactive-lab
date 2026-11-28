"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { Callout, P } from "@/components/lesson/Lesson";
import { LabButton, LabShell, Segmented, Slider } from "@/components/lab/LabShell";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  evalKernel,
  makeKernelDataset,
  predictKernelSvm,
  predictKernelSvmScore,
  trainKernelSvm,
  type KernelType,
  type SvmPoint,
} from "@/lib/ml/g6";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  fx: {
    label: "Hàm quyết định f(x)",
    desc: "Giá trị liên tục trước khi lấy dấu sgn(f(x)); đường f(x) = 0 là biên phân lớp phi tuyến trong không gian gốc.",
    color: INK,
  },
  svSet: {
    label: "Tập Support Vectors S",
    desc: "Chỉ những điểm có nhân tử Lagrange αₙ > 0 mới tham gia quyết định biên phân lớp — các điểm còn lại có αₙ = 0 được bỏ qua hoàn toàn!",
    live: "nSV",
    color: AMBER,
  },
  alpha: {
    label: "Nhân tử đối ngẫu αₙ",
    desc: "Trọng số tối ưu của mẫu thứ n trong bài toán đối ngẫu (0 ≤ αₙ ≤ C).",
    color: PURPLE,
  },
  C: {
    label: "Hệ số phạt C",
    desc: "Điều khiển độ cứng của lề: C lớn ép phân lớp đúng từng điểm (dễ overfit), C nhỏ chấp nhận lề mềm mượt hơn.",
    live: "C",
    color: CORAL,
  },
  kxz: {
    label: "Hàm nhân k(x, z)",
    desc: "Tính trực tiếp tích vô hướng Φ(x)ᵀΦ(z) trong không gian đặc trưng chiều cao mà không cần tính tọa độ Φ(x).",
    live: "kernelName",
    color: ACCENT,
  },
  phi: {
    label: "Ánh xạ nâng chiều Φ(x)",
    desc: "Biến đổi phi tuyến đưa dữ liệu từ không gian gốc ℝᵈ sang không gian đặc trưng ℋ nơi hai lớp khả phân tuyến tính.",
    color: GREEN,
  },
  b: {
    label: "Hệ số dịch b (bias)",
    desc: "Ngưỡng dịch siêu phẳng trong không gian đặc trưng ℋ, suy ra từ điều kiện KKT trên các Support Vectors tự do (0 < αₙ < C).",
    live: "b",
    color: INK,
  },
  gamma: {
    label: "Tham số độ rộng γ (gamma)",
    desc: "Nghịch đảo phương sai 1/(2σ²) của nhân RBF: γ lớn làm vùng ảnh hưởng mỗi điểm co hẹp thành từng đảo nhỏ; γ nhỏ làm biên trơn phẳng.",
    live: "gamma",
    color: ACCENT,
  },
  sqdist: {
    label: "Khoảng cách Euclid bình phương ‖x − z‖₂²",
    desc: "Đo độ xa gần hình học giữa điểm truy vấn x và Support Vector z trong không gian đầu vào.",
    color: CORAL,
  },
  deg: {
    label: "Bậc đa thức d",
    desc: "Số mũ của nhân đa thức — tự động sinh mọi đơn thức tương tác chéo bậc tối đa d giữa các tọa độ.",
    color: PURPLE,
  },
  gram: {
    label: "Ma trận Gram K",
    desc: "Ma trận đối xứng N × N với Kᵢⱼ = k(xᵢ, xⱼ). Điều kiện Mercer yêu cầu K nửa xác định dương (K ⪰ 0) với mọi tập điểm.",
    color: GREEN,
  },
};

/* ---------------- Marching Squares Helper for Smooth Contours ---------------- */

function extractContourSegments(
  grid: number[][],
  xs: number[],
  ys: number[],
  level: number,
): [number, number, number, number][] {
  const rows = ys.length - 1;
  const cols = xs.length - 1;
  const segs: [number, number, number, number][] = [];

  const interp = (v1: number, v2: number, p1: number, p2: number) => {
    const denom = v2 - v1;
    if (Math.abs(denom) < 1e-9) return 0.5 * (p1 + p2);
    const t = clamp((level - v1) / denom, 0, 1);
    return p1 + t * (p2 - p1);
  };

  for (let r = 0; r < rows; r++) {
    const y0 = ys[r];
    const y1 = ys[r + 1];
    for (let c = 0; c < cols; c++) {
      const x0 = xs[c];
      const x1 = xs[c + 1];
      const v00 = grid[r][c];
      const v10 = grid[r][c + 1];
      const v11 = grid[r + 1][c + 1];
      const v01 = grid[r + 1][c];

      const b0 = v00 >= level ? 1 : 0;
      const b1 = v10 >= level ? 2 : 0;
      const b2 = v11 >= level ? 4 : 0;
      const b3 = v01 >= level ? 8 : 0;
      const mask = b0 | b1 | b2 | b3;
      if (mask === 0 || mask === 15) continue;

      const top: [number, number] = [interp(v00, v10, x0, x1), y0];
      const right: [number, number] = [x1, interp(v10, v11, y0, y1)];
      const bottom: [number, number] = [interp(v01, v11, x0, x1), y1];
      const left: [number, number] = [x0, interp(v00, v01, y0, y1)];

      const push = (a: [number, number], b: [number, number]) =>
        segs.push([a[0], a[1], b[0], b[1]]);

      switch (mask) {
        case 1:
        case 14:
          push(left, top);
          break;
        case 2:
        case 13:
          push(top, right);
          break;
        case 3:
        case 12:
          push(left, right);
          break;
        case 4:
        case 11:
          push(right, bottom);
          break;
        case 5:
          push(left, bottom);
          push(top, right);
          break;
        case 6:
        case 9:
          push(top, bottom);
          break;
        case 7:
        case 8:
          push(left, bottom);
          break;
        case 10:
          push(left, top);
          push(bottom, right);
          break;
      }
    }
  }
  return segs;
}

/* ---------------- Dual-View Kernel SVM Interactive Lab ---------------- */

type DatasetKind = "circles" | "xor" | "moons";
type LabView = "2d" | "3d";

const VB = 420;
const PAD = 32;
const DOM = 1.55;
const toSvgX = (x: number) => PAD + ((x + DOM) / (2 * DOM)) * (VB - 2 * PAD);
const toSvgY = (y: number) => VB - PAD - ((y + DOM) / (2 * DOM)) * (VB - 2 * PAD);

function KernelSvmLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [view, setView] = useState<LabView>("2d");
  const [dataset, setDataset] = useState<DatasetKind>("circles");
  const [kernel, setKernel] = useState<KernelType>("rbf");
  const [gamma, setGamma] = useState<number>(1.8);
  const [C, setC] = useState<number>(4.0);
  const [addLabel, setAddLabel] = useState<1 | -1>(1);
  const [seed, setSeed] = useState<number>(42);

  const [points, setPoints] = useState<SvmPoint[]>(() =>
    makeKernelDataset("circles", mulberry32(42), 18),
  );

  // 3D rotation & plane controls
  const [yaw, setYaw] = useState<number>(36);
  const [pitch, setPitch] = useState<number>(24);
  const [planeZ, setPlaneZ] = useState<number>(0.64);
  const drag3D = useRef<{ x0: number; y0: number; yaw0: number; pitch0: number } | null>(null);

  const selectDataset = (kind: DatasetKind, nextSeed = seed) => {
    setDataset(kind);
    setPoints(makeKernelDataset(kind, mulberry32(nextSeed), 18));
    if (kind === "xor" && kernel === "linear") {
      setKernel("poly");
    }
  };

  const config = useMemo(
    () => ({
      type: kernel,
      gamma,
      degree: 2,
      coef0: 1,
    }),
    [kernel, gamma],
  );

  const model = useMemo(() => trainKernelSvm(points, C, config, 22), [points, C, config]);

  const trainAcc = useMemo(() => {
    if (points.length === 0) return 0;
    let ok = 0;
    for (const p of points) {
      if (predictKernelSvm(model, p.x) === p.y) ok++;
    }
    return ok / points.length;
  }, [points, model]);

  const svLookup = useMemo(() => new Set(model.supportIndices), [model.supportIndices]);

  // Precompute 32x32 contour grid for 2D view
  const contourData = useMemo(() => {
    const G = 32;
    const xs = Array.from({ length: G + 1 }, (_, i) => -DOM + (2 * DOM * i) / G);
    const ys = Array.from({ length: G + 1 }, (_, i) => -DOM + (2 * DOM * i) / G);
    const vals: number[][] = ys.map((y) =>
      xs.map((x) => predictKernelSvmScore(model, [x, y])),
    );

    const zeroSegs = extractContourSegments(vals, xs, ys, 0);
    const posSegs = extractContourSegments(vals, xs, ys, 1);
    const negSegs = extractContourSegments(vals, xs, ys, -1);

    return { G, xs, ys, vals, zeroSegs, posSegs, negSegs };
  }, [model]);

  const kernelLabel =
    kernel === "rbf" ? "RBF Gaussian" : kernel === "poly" ? "Đa thức d=2" : "Tuyến tính";

  useEffect(() => {
    store.setValues({
      nSV: `${model.supportIndices.length} / ${points.length}`,
      C: fmt(C, 2),
      gamma: fmt(gamma, 2),
      b: fmt(model.b, 2),
      kernelName: kernelLabel,
    });
  }, [store, model.supportIndices.length, points.length, C, gamma, model.b, kernelLabel]);

  const onCanvasClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (view !== "2d") return;
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * VB;
    const py = ((e.clientY - rect.top) / rect.height) * VB;
    if (px < PAD || px > VB - PAD || py < PAD || py > VB - PAD) return;
    const x = -DOM + ((px - PAD) / (VB - 2 * PAD)) * (2 * DOM);
    const y = DOM - ((py - PAD) / (VB - 2 * PAD)) * (2 * DOM);
    setPoints((prev) => [...prev, { x: [x, y], y: addLabel }]);
  };

  // 3D Concentric Circle points lifted via Φ(x₁, x₂) = (x₁, x₂, x₁² + x₂²)
  const circle3DPoints = useMemo(() => {
    const src =
      dataset === "circles"
        ? points
        : makeKernelDataset("circles", mulberry32(seed), 18);
    return src.map((p, idx) => {
      const x1 = p.x[0];
      const x2 = p.x[1];
      const x3 = x1 * x1 + x2 * x2;
      return { idx, x1, x2, x3, y: p.y };
    });
  }, [dataset, points, seed]);

  const project3D = (x1: number, x2: number, x3: number) => {
    const radYaw = (yaw * Math.PI) / 180;
    const radPitch = (pitch * Math.PI) / 180;
    const cy = Math.cos(radYaw);
    const sy = Math.sin(radYaw);
    const cp = Math.cos(radPitch);
    const sp = Math.sin(radPitch);

    // Center z around 0.75 so object sits nicely in frame
    const zCentered = (x3 - 0.75) * 1.15;
    const rx = x1 * cy - x2 * sy;
    const ry = x1 * sy + x2 * cy;

    const screenX = 210 + rx * 112;
    const screenY = 222 - (zCentered * cp - ry * sp) * 108;
    const depth = ry * cp + zCentered * sp;
    return { sx: screenX, sy: screenY, depth };
  };

  const liftedAcc3D = useMemo(() => {
    if (circle3DPoints.length === 0) return 0;
    let ok = 0;
    for (const p of circle3DPoints) {
      const pred: 1 | -1 = p.x3 < planeZ ? 1 : -1;
      if (pred === p.y) ok++;
    }
    return ok / circle3DPoints.length;
  }, [circle3DPoints, planeZ]);

  const hiSV = active === "svSet" || active === "alpha";
  const hiBoundary = active === "fx" || active === "b";
  const cellPx = (VB - 2 * PAD) / contourData.G;

  return (
    <LabShell
      title="Kernel SVM & Phép nâng chiều Φ(x)"
      hint={
        view === "2d"
          ? "Click lên mặt phẳng 2D để thêm điểm · Khoanh tròn vàng là các Support Vectors (αₙ > 0)"
          : "Kéo chuột trên khung 3D để xoay góc nhìn · Mặt phẳng phẳng cắt đôi 2 vòng tròn sau khi nâng chiều z = x₁² + x₂²"
      }
      toolbar={
        <>
          <Segmented
            value={view}
            onChange={setView}
            options={[
              { value: "2d", label: "Biên phi tuyến 2D" },
              { value: "3d", label: "Góc nhìn nâng chiều 3D" },
            ]}
          />
          <LabButton
            onClick={() => {
              const next = seed + 1;
              setSeed(next);
              setPoints(makeKernelDataset(dataset, mulberry32(next), 18));
            }}
          >
            ↻ Mẫu mới
          </LabButton>
        </>
      }
      controls={
        view === "2d" ? (
          <>
            <div>
              <div className="mb-1.5 px-1 font-mono text-[11px] uppercase tracking-wider text-muted">
                Tập dữ liệu phi tuyến
              </div>
              <Segmented
                value={dataset}
                onChange={(d) => selectDataset(d)}
                options={[
                  { value: "circles", label: "Đồng tâm" },
                  { value: "xor", label: "XOR 4 góc" },
                  { value: "moons", label: "Vầng trăng" },
                ]}
              />
            </div>

            <div>
              <div className="mb-1.5 px-1 font-mono text-[11px] uppercase tracking-wider text-muted">
                Hàm nhân (Mercer Kernel)
              </div>
              <Segmented
                value={kernel}
                onChange={setKernel}
                options={[
                  { value: "rbf", label: "RBF Gauss" },
                  { value: "poly", label: "Đa thức d=2" },
                  { value: "linear", label: "Tuyến tính" },
                ]}
              />
            </div>

            {kernel !== "linear" && (
              <Slider
                label="Độ rộng nhân"
                tex="\gamma"
                tok="gamma"
                value={gamma}
                min={0.2}
                max={8.0}
                step={0.1}
                onChange={setGamma}
              />
            )}

            <Slider
              label="Hệ số phạt lề mềm"
              tex="C"
              tok="C"
              value={C}
              min={0.2}
              max={20}
              step={0.2}
              onChange={setC}
            />

            <div>
              <div className="mb-1.5 px-1 font-mono text-[11px] uppercase tracking-wider text-muted">
                Nhãn khi click thêm điểm
              </div>
              <Segmented
                value={addLabel === 1 ? "pos" : "neg"}
                onChange={(v) => setAddLabel(v === "pos" ? 1 : -1)}
                options={[
                  { value: "pos", label: "Lớp +1 (Xanh)" },
                  { value: "neg", label: "Lớp −1 (Cam)" },
                ]}
              />
            </div>
          </>
        ) : (
          <>
            <p className="rounded-xl border border-line bg-paper px-3 py-2 text-[12.5px] leading-relaxed text-ink-2">
              Ánh xạ <Tex>{"\\Phi(x_1, x_2) = (x_1, x_2, x_1^2 + x_2^2)"}</Tex> đặt các điểm lên mặt{" "}
              <strong>paraboloid tròn xoay</strong>. Vòng trong có bán kính nhỏ nằm ở đáy thấp; vòng ngoài bị nhấc bổng
              lên cao!
            </p>
            <Slider
              label="Độ cao nhát cắt phẳng"
              tex="z_{\text{cut}}"
              value={planeZ}
              min={0.1}
              max={1.35}
              step={0.02}
              onChange={setPlaneZ}
            />
            <Slider
              label="Góc xoay ngang (Yaw)"
              value={yaw}
              min={-90}
              max={90}
              step={1}
              format={(v) => `${Math.round(v)}°`}
              onChange={setYaw}
            />
            <Slider
              label="Góc nghiêng (Pitch)"
              value={pitch}
              min={5}
              max={65}
              step={1}
              format={(v) => `${Math.round(v)}°`}
              onChange={setPitch}
            />
          </>
        )
      }
      stats={
        view === "2d"
          ? [
              { label: "Hàm nhân k(x, z)", value: kernelLabel, tok: "kxz", color: ACCENT },
              {
                label: "Số Support Vectors",
                value: `${model.supportIndices.length} / ${points.length}`,
                tok: "svSet",
                color: AMBER,
              },
              { label: "Độ chính xác Train", value: `${(trainAcc * 100).toFixed(1)}%`, color: GREEN },
              { label: "Bias đối ngẫu b", value: fmt(model.b, 2), tok: "b" },
              {
                label: "k([1,0], [0,1]) hiện tại",
                value: fmt(evalKernel([1, 0], [0, 1], config), 3),
                tok: "kxz",
              },
            ]
          : [
              { label: "Không gian mới", value: "ℝ² → ℝ³", tok: "phi", color: GREEN },
              { label: "Tọa độ mới x₃", value: "x₁² + x₂² = r²", tok: "phi" },
              { label: "Siêu phẳng cắt", value: `x₃ = ${fmt(planeZ, 2)}`, color: ACCENT },
              {
                label: "Phân tách phẳng 3D",
                value: `${(liftedAcc3D * 100).toFixed(1)}%`,
                color: liftedAcc3D > 0.95 ? GREEN : CORAL,
              },
            ]
      }
    >
      {view === "2d" ? (
        <svg
          viewBox={`0 0 ${VB} ${VB}`}
          className="block aspect-square w-full cursor-crosshair select-none"
          onClick={onCanvasClick}
        >
          {/* Decision contour heatmap */}
          <g>
            {Array.from({ length: contourData.G }, (_, r) =>
              Array.from({ length: contourData.G }, (__, c) => {
                const v =
                  0.25 *
                  (contourData.vals[r][c] +
                    contourData.vals[r][c + 1] +
                    contourData.vals[r + 1][c] +
                    contourData.vals[r + 1][c + 1]);
                const mag = Math.min(0.28, 0.05 + 0.17 * Math.tanh(Math.abs(v) * 0.85));
                return (
                  <rect
                    key={`${r}-${c}`}
                    x={PAD + c * cellPx}
                    y={VB - PAD - (r + 1) * cellPx}
                    width={cellPx + 0.6}
                    height={cellPx + 0.6}
                    fill={v >= 0 ? "var(--accent)" : "var(--coral)"}
                    fillOpacity={mag}
                  />
                );
              }),
            )}
          </g>

          {/* Coordinate axes */}
          <line
            x1={PAD}
            y1={toSvgY(0)}
            x2={VB - PAD}
            y2={toSvgY(0)}
            stroke="var(--line)"
            strokeWidth={1}
          />
          <line
            x1={toSvgX(0)}
            y1={PAD}
            x2={toSvgX(0)}
            y2={VB - PAD}
            stroke="var(--line)"
            strokeWidth={1}
          />
          <rect
            x={PAD}
            y={PAD}
            width={VB - 2 * PAD}
            height={VB - 2 * PAD}
            fill="none"
            stroke="var(--line)"
            strokeWidth={1.2}
          />

          {/* Margin contours f(x) = +1 and f(x) = -1 */}
          <g opacity={0.75}>
            {contourData.posSegs.map((s, i) => (
              <line
                key={`p-${i}`}
                x1={toSvgX(s[0])}
                y1={toSvgY(s[1])}
                x2={toSvgX(s[2])}
                y2={toSvgY(s[3])}
                stroke="var(--accent)"
                strokeWidth={1.3}
                strokeDasharray="4 4"
              />
            ))}
            {contourData.negSegs.map((s, i) => (
              <line
                key={`n-${i}`}
                x1={toSvgX(s[0])}
                y1={toSvgY(s[1])}
                x2={toSvgX(s[2])}
                y2={toSvgY(s[3])}
                stroke="var(--coral)"
                strokeWidth={1.3}
                strokeDasharray="4 4"
              />
            ))}
          </g>

          {/* Nonlinear decision boundary f(x) = 0 */}
          <g>
            {contourData.zeroSegs.map((s, i) => (
              <line
                key={`z-${i}`}
                x1={toSvgX(s[0])}
                y1={toSvgY(s[1])}
                x2={toSvgX(s[2])}
                y2={toSvgY(s[3])}
                stroke="var(--ink)"
                strokeWidth={hiBoundary ? 3.6 : 2.4}
                strokeLinecap="round"
              />
            ))}
          </g>

          {/* Data points & Support Vector rings */}
          {points.map((p, idx) => {
            const cx = toSvgX(p.x[0]);
            const cy = toSvgY(p.x[1]);
            const isSV = svLookup.has(idx);
            return (
              <g key={idx}>
                {isSV && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={hiSV ? 11.5 : 9.2}
                    fill="none"
                    stroke="var(--amber)"
                    strokeWidth={hiSV ? 2.6 : 1.9}
                  />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={5.2}
                  fill={p.y === 1 ? "var(--accent)" : "var(--coral)"}
                  stroke="var(--surface)"
                  strokeWidth={1.8}
                />
              </g>
            );
          })}

          {/* Legend */}
          <g transform={`translate(${PAD + 8}, ${PAD + 14})`}>
            <rect
              x={-4}
              y={-11}
              width={214}
              height={22}
              rx={11}
              fill="var(--surface)"
              fillOpacity={0.86}
              stroke="var(--line)"
            />
            <circle cx={8} cy={0} r={4.5} fill="none" stroke="var(--amber)" strokeWidth={1.8} />
            <text x={18} y={3.5} className="fill-ink-2 font-mono text-[10px]">
              Vòng tròn: Support Vector (αₙ&gt;0)
            </text>
          </g>
        </svg>
      ) : (
        <svg
          viewBox={`0 0 ${VB} ${VB}`}
          className="block aspect-square w-full cursor-grab select-none active:cursor-grabbing"
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            drag3D.current = { x0: e.clientX, y0: e.clientY, yaw0: yaw, pitch0: pitch };
          }}
          onPointerMove={(e) => {
            if (!drag3D.current) return;
            const dx = e.clientX - drag3D.current.x0;
            const dy = e.clientY - drag3D.current.y0;
            setYaw(clamp(drag3D.current.yaw0 + dx * 0.45, -90, 90));
            setPitch(clamp(drag3D.current.pitch0 + dy * 0.35, 5, 65));
          }}
          onPointerUp={() => {
            drag3D.current = null;
          }}
          onPointerCancel={() => {
            drag3D.current = null;
          }}
        >
          {/* Paraboloid wireframe rings r = 0.45, 0.85, 1.20 */}
          {[0.4, 0.78, 1.15, 1.4].map((r, ri) => {
            const steps = 36;
            const dParts: string[] = [];
            for (let s = 0; s <= steps; s++) {
              const ang = (2 * Math.PI * s) / steps;
              const pr = project3D(r * Math.cos(ang), r * Math.sin(ang), r * r);
              dParts.push(`${s === 0 ? "M" : "L"}${pr.sx.toFixed(1)},${pr.sy.toFixed(1)}`);
            }
            return (
              <path
                key={`ring-${ri}`}
                d={dParts.join(" ")}
                fill="none"
                stroke="var(--line)"
                strokeWidth={1}
                strokeDasharray="3 3"
              />
            );
          })}

          {/* Vertical z-axis */}
          {(() => {
            const bot = project3D(0, 0, 0);
            const top = project3D(0, 0, 1.85);
            return (
              <g>
                <line
                  x1={bot.sx}
                  y1={bot.sy}
                  x2={top.sx}
                  y2={top.sy}
                  stroke="var(--muted)"
                  strokeWidth={1.2}
                  strokeDasharray="4 3"
                />
                <text x={top.sx + 6} y={top.sy + 4} className="fill-ink font-mono text-[11px]">
                  x₃ = x₁² + x₂²
                </text>
              </g>
            );
          })()}

          {/* Points below the slicing plane (drawn before plane) */}
          {circle3DPoints
            .filter((p) => p.x3 < planeZ)
            .sort(
              (a, b) =>
                project3D(a.x1, a.x2, a.x3).depth - project3D(b.x1, b.x2, b.x3).depth,
            )
            .map((p) => {
              const pr = project3D(p.x1, p.x2, p.x3);
              return (
                <circle
                  key={`lo-${p.idx}`}
                  cx={pr.sx}
                  cy={pr.sy}
                  r={5.4}
                  fill={p.y === 1 ? "var(--accent)" : "var(--coral)"}
                  stroke="var(--surface)"
                  strokeWidth={1.6}
                />
              );
            })}

          {/* Translucent flat slicing hyperplane x₃ = planeZ */}
          {(() => {
            const E = 1.35;
            const c1 = project3D(-E, -E, planeZ);
            const c2 = project3D(E, -E, planeZ);
            const c3 = project3D(E, E, planeZ);
            const c4 = project3D(-E, E, planeZ);

            // Intersection circle on paraboloid x₁² + x₂² = planeZ (radius √planeZ)
            const rCut = Math.sqrt(Math.max(0, planeZ));
            const cutPath: string[] = [];
            for (let s = 0; s <= 40; s++) {
              const ang = (2 * Math.PI * s) / 40;
              const pc = project3D(rCut * Math.cos(ang), rCut * Math.sin(ang), planeZ);
              cutPath.push(`${s === 0 ? "M" : "L"}${pc.sx.toFixed(1)},${pc.sy.toFixed(1)}`);
            }

            return (
              <g>
                <polygon
                  points={`${c1.sx},${c1.sy} ${c2.sx},${c2.sy} ${c3.sx},${c3.sy} ${c4.sx},${c4.sy}`}
                  fill="var(--green)"
                  fillOpacity={0.16}
                  stroke="var(--green)"
                  strokeWidth={1.6}
                />
                <path
                  d={cutPath.join(" ")}
                  fill="none"
                  stroke="var(--ink)"
                  strokeWidth={2.2}
                />
              </g>
            );
          })()}

          {/* Points above the slicing plane (drawn on top of plane) */}
          {circle3DPoints
            .filter((p) => p.x3 >= planeZ)
            .sort(
              (a, b) =>
                project3D(a.x1, a.x2, a.x3).depth - project3D(b.x1, b.x2, b.x3).depth,
            )
            .map((p) => {
              const pr = project3D(p.x1, p.x2, p.x3);
              return (
                <circle
                  key={`hi-${p.idx}`}
                  cx={pr.sx}
                  cy={pr.sy}
                  r={5.8}
                  fill={p.y === 1 ? "var(--accent)" : "var(--coral)"}
                  stroke="var(--surface)"
                  strokeWidth={1.8}
                />
              );
            })}

          <text x={PAD} y={26} className="fill-muted font-mono text-[11px]">
            Giao tuyến đen x₁² + x₂² = {fmt(planeZ, 2)} chính là biên tròn khi chiếu về 2D!
          </text>
        </svg>
      )}
    </LabShell>
  );
}

/* ---------------- Pedagogical Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Hard-Margin và Soft-Margin SVM chỉ tìm được <strong>biên phân lớp tuyến tính</strong> (đường thẳng trong 2D, mặt
        phẳng trong 3D). Nhưng trong thực tế — chẳng hạn bài toán cổ điển <strong>XOR 4 góc</strong> hay{" "}
        <strong>hai vòng tròn đồng tâm</strong> trong <em>Machine Learning cơ bản</em> (Chương 21) — không một đường
        thẳng nào có thể tách hai lớp với độ chính xác quá 50–75%.
      </P>
      <P>
        Ý tưởng đột phá của <strong>Kernel SVM</strong> gồm hai bước cực kỳ thanh lịch: (1) dùng một ánh xạ phi tuyến{" "}
        <Tex>{"\\Phi(\\mathbf{x})"}</Tex> nhấc dữ liệu sang không gian đặc trưng chiều cao hơn nơi một siêu phẳng{" "}
        <em>phẳng</em> có thể cắt đôi hai lớp dễ dàng; và (2) áp dụng <strong>Mẹo Hàm Nhân (Kernel Trick)</strong> để
        tính tích vô hướng <Tex>{"\\Phi(\\mathbf{x})^T\\Phi(\\mathbf{z}) = k(\\mathbf{x}, \\mathbf{z})"}</Tex>{" "}
        <strong>mà không bao giờ cần tính tọa độ tường minh của <Tex>{"\\Phi(\\mathbf{x})"}</Tex></strong> — kể cả khi
        không gian mới có <em>vô hạn chiều</em>!
      </P>
      <Callout title="Trực giác từ bài toán hai vòng tròn đồng tâm">
        Trên mặt bàn 2D, các điểm xanh nằm quanh gốc <Tex>{"(0,0)"}</Tex> và các điểm cam bao vây xung quanh — không cây
        thước thẳng nào cắt rời được chúng. Nhưng nếu bạn nhấc mỗi điểm lên độ cao <Tex>{"x_3 = x_1^2 + x_2^2"}</Tex>,
        nhóm điểm xanh ở tâm vẫn nằm sát mặt bàn còn vành đai điểm cam bay vọt lên cao: chỉ cần luồn một tờ giấy phẳng
        ngang qua là hai lớp tách rời hoàn toàn!
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Bài toán Đối ngẫu chỉ phụ thuộc tích vô hướng",
      tex: "\\max_{\\boldsymbol{\\alpha}} \\sum_n \\alpha_n - \\frac{1}{2}\\sum_{n,m}\\alpha_n\\alpha_m y_n y_m \\underbrace{\\Phi(\\mathbf{x}_n)^T\\Phi(\\mathbf{x}_m)}_{k(\\mathbf{x}_n, \\mathbf{x}_m)}",
      body: "Khi thay x bằng Φ(x) vào bài toán đối ngẫu SVM, dữ liệu chỉ xuất hiện duy nhất dưới dạng tích vô hướng cặp đôi Φ(xₙ)ᵀΦ(xₘ). Thay cụm này bằng hàm nhân k(xₙ, xₘ) giúp chi phí tính toán không phụ thuộc chiều của Φ!",
    },
    {
      title: "Tính thưa (Sparsity) của Support Vectors",
      tex: "f(\\mathbf{x}) = \\sum_{n \\in \\mathcal{S}} \\alpha_n y_n k(\\mathbf{x}_n, \\mathbf{x}) + b",
      body: "Phần lớn các điểm nằm xa biên an toàn có nhân tử Lagrange αₙ = 0. Khi dự đoán mẫu mới, mô hình chỉ cần đo độ tương đồng k(xₙ, x) tới tập nhỏ các Support Vectors (αₙ > 0).",
    },
    {
      title: "Định lý Mercer — Điều kiện là hàm Kernel hợp lệ",
      tex: "\\mathbf{K}_{ij} = k(\\mathbf{x}_i, \\mathbf{x}_j) \\implies \\mathbf{z}^T\\mathbf{K}\\mathbf{z} \\ge 0,\\; \\forall \\mathbf{z}",
      body: "Không phải hàm đối xứng k(x,z) bất kỳ nào cũng là tích vô hướng của một Φ nào đó. Định lý Mercer khẳng định k hợp lệ khi và chỉ khi ma trận Gram K luôn nửa xác định dương (K ⪰ 0), đảm bảo bài toán đối ngẫu vẫn lồi!",
    },
    {
      title: "Đánh đổi Bias–Variance qua cặp tham số (C, γ)",
      tex: "\\gamma \\uparrow, C \\uparrow \\implies \\text{Overfitting (đảo cô lập)}",
      body: "Với nhân RBF, γ lớn làm k(x,z) tắt cực nhanh theo khoảng cách khiến mỗi điểm tự tạo một 'ốc đảo' riêng (Overfitting). Ngược lại γ quá nhỏ biến RBF thành xấp xỉ bậc nhất mượt nhưng dễ Underfitting.",
    },
  ],

  formulas: [
    {
      title: "Kernel Trick & Hàm quyết định Phi tuyến đối ngẫu",
      caption: "Rê chuột lên ký hiệu S hoặc αₙ để làm nổi bật các Support Vectors trong Lab",
      tex: "\\tok{kxz}{k(\\mathbf{x}, \\mathbf{z})} = \\tok{phi}{\\Phi(\\mathbf{x})^T\\Phi(\\mathbf{z})} \\;\\Longrightarrow\\; \\tok{fx}{f(\\mathbf{x})} = \\sum_{n \\in \\tok{svSet}{\\mathcal{S}}} \\tok{alpha}{\\alpha_n} y_n \\,\\tok{kxz}{k(\\mathbf{x}_n, \\mathbf{x})} + \\tok{b}{b}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao ta không tính thẳng vector trọng số <Tex>{"\\mathbf{w} = \\sum_n \\alpha_n y_n \\Phi(\\mathbf{x}_n)"}</Tex>{" "}
              như Linear SVM để dự đoán nhanh hơn?
            </>
          ),
          answer: (
            <>
              Với Linear SVM, <Tex>{"\\Phi(\\mathbf{x}) = \\mathbf{x} \\in \\mathbb{R}^d"}</Tex> hữu hạn nên cộng trước{" "}
              <Tex>{"\\mathbf{w}"}</Tex> rất tiện. Nhưng với đa thức bậc cao trên hàng nghìn đặc trưng, chiều của{" "}
              <Tex>{"\\Phi(\\mathbf{x})"}</Tex> nổ tổ hợp thành hàng tỷ chiều; riêng với <strong>RBF Kernel</strong>,{" "}
              <Tex>{"\\Phi(\\mathbf{x})"}</Tex> có <strong>vô hạn chiều</strong> nên không thể lưu vector{" "}
              <Tex>{"\\mathbf{w}"}</Tex> vào RAM! Nhờ tổng theo tập Support Vectors <Tex>{"\\mathcal{S}"}</Tex>, ta né
              hoàn toàn việc lưu <Tex>{"\\mathbf{w}"}</Tex>.
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao các điểm nằm sâu trong vùng phân lớp đúng lại có <Tex>{"\\alpha_n = 0"}</Tex>?
            </>
          ),
          answer: (
            <>
              Theo điều kiện bù <strong>KKT (Complementary Slackness)</strong>:{" "}
              <Tex>{"\\alpha_n \\big(y_n f(\\mathbf{x}_n) - 1 + \\xi_n\\big) = 0"}</Tex>. Những điểm nằm hoàn toàn ngoài
              hành lang an toàn (<Tex>{"y_n f(\\mathbf{x}_n) > 1,\\; \\xi_n = 0"}</Tex>) có thừa biên độ nên ràng buộc
              không chặt, bắt buộc <Tex>{"\\alpha_n = 0"}</Tex>. Chỉ các điểm nằm đúng trên biên lề hoặc lấn vào lề (
              <Tex>{"0 < \\alpha_n \\le C"}</Tex>) mới giữ siêu phẳng!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Khai triển tường minh chứng minh Kernel Trick tiết kiệm phép tính",
          scenario: (
            <>
              Cho hai vector 2 chiều <Tex>{"\\mathbf{x} = [x_1, x_2]^T"}</Tex>,{" "}
              <Tex>{"\\mathbf{z} = [z_1, z_2]^T"}</Tex> và hàm nhân bậc hai thuần nhất{" "}
              <Tex>{"k(\\mathbf{x}, \\mathbf{z}) = (\\mathbf{x}^T\\mathbf{z})^2"}</Tex>. Tìm ánh xạ{" "}
              <Tex>{"\\Phi:\\mathbb{R}^2 \\to \\mathbb{R}^3"}</Tex>.
            </>
          ),
          steps: [
            <>
              Khai triển bình phương tích vô hướng:{" "}
              <Tex>{"(x_1 z_1 + x_2 z_2)^2 = x_1^2 z_1^2 + 2 x_1 x_2 z_1 z_2 + x_2^2 z_2^2"}</Tex>.
            </>,
            <>
              Tách thành tích vô hướng của hai vector 3 chiều:{" "}
              <Tex>{"[x_1^2,\\; \\sqrt{2}x_1 x_2,\\; x_2^2] \\cdot [z_1^2,\\; \\sqrt{2}z_1 z_2,\\; z_2^2]^T"}</Tex>.
            </>,
            <>
              Với <Tex>{"d = 1000"}</Tex> chiều và bậc <Tex>{"4"}</Tex>, <Tex>{"\\Phi(\\mathbf{x})"}</Tex> dài tới{" "}
              <Tex>{"\\approx 4.1 \\times 10^{10}"}</Tex> chiều, nhưng <Tex>{"(\\mathbf{x}^T\\mathbf{z})^4"}</Tex> chỉ
              mất đúng 1000 phép nhân cộng và 2 phép bình phương!
            </>,
          ],
          result: (
            <>
              Ánh xạ ẩn là <Tex>{"\\Phi(x_1, x_2) = [x_1^2,\\, \\sqrt{2}x_1 x_2,\\, x_2^2]^T"}</Tex>, được tính ngầm chỉ
              qua <Tex>{"(\\mathbf{x}^T\\mathbf{z})^2"}</Tex>.
            </>
          ),
        },
        {
          title: "Giải bài toán XOR kinh điển bằng 4 Support Vectors",
          scenario: (
            <>
              Xét 4 điểm XOR: lớp <Tex>{"+1"}</Tex> tại <Tex>{"(1,1), (-1,-1)"}</Tex>; lớp <Tex>{"-1"}</Tex> tại{" "}
              <Tex>{"(1,-1), (-1,1)"}</Tex>. Dùng nhân <Tex>{"k(\\mathbf{x},\\mathbf{z}) = (\\mathbf{x}^T\\mathbf{z})^2"}</Tex>{" "}
              với <Tex>{"\\alpha_1=\\alpha_2=\\alpha_3=\\alpha_4 = \\frac{1}{8}"}</Tex>, <Tex>{"b = 0"}</Tex>. Kiểm tra{" "}
              <Tex>{"f(\\mathbf{x})"}</Tex> tại điểm mới <Tex>{"\\mathbf{x} = (2, 0.5)"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tính 4 giá trị nhân:{" "}
              <Tex>{"k((1,1),(2,0.5)) = 2.5^2 = 6.25"}</Tex>, <Tex>{"k((-1,-1),(2,0.5)) = (-2.5)^2 = 6.25"}</Tex>.
            </>,
            <>
              Với hai điểm lớp âm:{" "}
              <Tex>{"k((1,-1),(2,0.5)) = 1.5^2 = 2.25"}</Tex>, <Tex>{"k((-1,1),(2,0.5)) = (-1.5)^2 = 2.25"}</Tex>.
            </>,
            <>
              Tổng hợp:{" "}
              <Tex>{"f(2, 0.5) = \\frac{1}{8}\\big[(+1)(6.25 + 6.25) + (-1)(2.25 + 2.25)\\big] = \\frac{8}{8} = +1 > 0"}</Tex>.
            </>,
          ],
          result: (
            <>
              Thực chất hàm quyết định rút gọn thành <Tex>{"f(x_1, x_2) = x_1 x_2"}</Tex>, chia mặt phẳng theo đúng 4 góc
              phần tư của bài toán XOR!
            </>
          ),
        },
      ],
    },
    {
      title: "Hàm nhân RBF / Gaussian (Không gian đặc trưng vô hạn chiều)",
      caption: "Kéo thanh trượt γ trong Lab để quan sát bán kính ảnh hưởng của từng Support Vector",
      tex: "\\tok{kxz}{k_{\\text{RBF}}(\\mathbf{x}, \\mathbf{z})} = \\exp\\!\\Big(-\\tok{gamma}{\\gamma}\\,\\tok{sqdist}{\\|\\mathbf{x} - \\mathbf{z}\\|_2^2}\\Big), \\qquad \\tok{gamma}{\\gamma} = \\frac{1}{2\\sigma^2} > 0",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao nhân RBF <Tex>{"\\exp(-\\gamma\\|\\mathbf{x}-\\mathbf{z}\\|_2^2)"}</Tex> lại tương đương với ánh
              xạ <Tex>{"\\Phi(\\mathbf{x})"}</Tex> có <strong>vô hạn chiều</strong>?
            </>
          ),
          answer: (
            <>
              Xét trường hợp 1 chiều (<Tex>{"\\gamma = \\frac{1}{2}"}</Tex>):{" "}
              <Tex>{"e^{-(x-z)^2/2} = e^{-x^2/2} e^{-z^2/2} e^{xz}"}</Tex>. Khai triển chuỗi Taylor{" "}
              <Tex>{"e^{xz} = \\sum_{k=0}^{\\infty} \\frac{x^k z^k}{k!}"}</Tex> cho thấy{" "}
              <Tex>{"\\Phi(x) = e^{-x^2/2}\\big[1,\\; x,\\; \\frac{x^2}{\\sqrt{2!}},\\; \\frac{x^3}{\\sqrt{3!}},\\; \\dots\\big]^T"}</Tex>{" "}
              chứa đa thức của <strong>mọi bậc từ 0 tới <Tex>{"\\infty"}</Tex></strong>! Nhờ vậy RBF là một bộ xấp xỉ
              vạn năng (universal kernel).
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao khi đặt <Tex>{"\\gamma"}</Tex> quá lớn (ví dụ <Tex>{"\\gamma = 50"}</Tex>) và <Tex>{"C"}</Tex> lớn,
              Accuracy trên tập Train đạt 100% nhưng tập Test lại tệ hại?
            </>
          ),
          answer: (
            <>
              Khi <Tex>{"\\gamma"}</Tex> cực lớn, chỉ cần <Tex>{"\\mathbf{x}"}</Tex> lệch khỏi mẫu huấn luyện{" "}
              <Tex>{"\\mathbf{x}_n"}</Tex> một chút là <Tex>{"\\exp(-\\gamma\\|\\mathbf{x}-\\mathbf{x}_n\\|^2) \\approx 0"}</Tex>.
              Hàm <Tex>{"f(\\mathbf{x})"}</Tex> trở thành các gai nhọn bao quanh đúng từng điểm huấn luyện, còn ở khoảng
              trống giữa các điểm thì <Tex>{"f(\\mathbf{x}) \\approx b"}</Tex> (đoán mò theo một lớp duy nhất) — biểu
              hiện kinh điển của <strong>Overfitting</strong>!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính độ tương đồng RBF theo khoảng cách và tham số γ",
          scenario: (
            <>
              Cho hai điểm <Tex>{"\\mathbf{x} = [1, 2]^T"}</Tex> và <Tex>{"\\mathbf{z} = [2, 0]^T"}</Tex>. Tính{" "}
              <Tex>{"k_{\\text{RBF}}(\\mathbf{x}, \\mathbf{z})"}</Tex> khi <Tex>{"\\gamma = 0.2"}</Tex> và khi{" "}
              <Tex>{"\\gamma = 2.0"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tính khoảng cách Euclid bình phương:{" "}
              <Tex>{"\\|\\mathbf{x} - \\mathbf{z}\\|_2^2 = (1 - 2)^2 + (2 - 0)^2 = 1 + 4 = 5"}</Tex>.
            </>,
            <>
              Với <Tex>{"\\gamma = 0.2"}</Tex>:{" "}
              <Tex>{"k(\\mathbf{x}, \\mathbf{z}) = e^{-0.2 \\times 5} = e^{-1} \\approx 0.368"}</Tex> (hai điểm vẫn có ảnh
              hưởng đáng kể lên nhau).
            </>,
            <>
              Với <Tex>{"\\gamma = 2.0"}</Tex>:{" "}
              <Tex>{"k(\\mathbf{x}, \\mathbf{z}) = e^{-2.0 \\times 5} = e^{-10} \\approx 0.000045"}</Tex> (gần như trực
              giao hoàn toàn trong không gian đặc trưng!).
            </>,
          ],
          result: (
            <>
              Tăng <Tex>{"\\gamma"}</Tex> gấp 10 lần làm độ tương đồng sụt từ <strong>0.368 xuống 0.000045</strong> — cô
              lập vùng ảnh hưởng của từng điểm.
            </>
          ),
        },
        {
          title: "Khoảng cách giữa Φ(x) và Φ(z) trong không gian đặc trưng RBF",
          scenario: (
            <>
              Chứng minh mọi điểm sau khi nhấc bởi RBF đều nằm trên mặt cầu đơn vị trong <Tex>{"\\mathcal{H}"}</Tex>, và
              tính <Tex>{"\\|\\Phi(\\mathbf{x}) - \\Phi(\\mathbf{z})\\|_{\\mathcal{H}}^2"}</Tex> khi{" "}
              <Tex>{"k(\\mathbf{x}, \\mathbf{z}) = 0.6"}</Tex>.
            </>
          ),
          steps: [
            <>
              Chuẩn bình phương của mỗi điểm:{" "}
              <Tex>{"\\|\\Phi(\\mathbf{x})\\|_{\\mathcal{H}}^2 = k(\\mathbf{x}, \\mathbf{x}) = e^{-\\gamma \\cdot 0} = 1"}</Tex>{" "}
              (mọi điểm đều cách gốc đúng bằng 1!).
            </>,
            <>
              Khai triển hằng đẳng thức tích vô hướng:{" "}
              <Tex>{"\\|\\Phi(\\mathbf{x}) - \\Phi(\\mathbf{z})\\|_{\\mathcal{H}}^2 = k(\\mathbf{x},\\mathbf{x}) + k(\\mathbf{z},\\mathbf{z}) - 2k(\\mathbf{x},\\mathbf{z})"}</Tex>.
            </>,
            <>
              Thay số: <Tex>{"1 + 1 - 2(0.6) = 0.8"}</Tex>.
            </>,
          ],
          result: (
            <>
              Khoảng cách bình phương trong không gian đặc trưng là <strong>0.8</strong> (luôn bị chặn trong đoạn{" "}
              <Tex>{"[0, 2]"}</Tex>).
            </>
          ),
        },
      ],
    },
    {
      title: "Hàm nhân Đa thức & Điều kiện Ma trận Gram (Mercer)",
      caption: "Nhân đa thức bậc d không thuần nhất tự động bao gồm mọi bậc từ 0 đến d",
      tex: "\\tok{kxz}{k_{\\text{poly}}(\\mathbf{x}, \\mathbf{z})} = \\big(c_0 + \\tok{gamma}{\\gamma}\\,\\mathbf{x}^T\\mathbf{z}\\big)^{\\tok{deg}{d}}, \\qquad \\tok{gram}{\\mathbf{K}} = \\big[k(\\mathbf{x}_i, \\mathbf{x}_j)\\big]_{i,j=1}^N \\succeq 0",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao trong nhân đa thức <Tex>{"(c_0 + \\gamma \\mathbf{x}^T\\mathbf{z})^d"}</Tex> người ta thường chọn{" "}
              <Tex>{"c_0 = 1 > 0"}</Tex> thay vì <Tex>{"c_0 = 0"}</Tex>?
            </>
          ),
          answer: (
            <>
              Nếu <Tex>{"c_0 = 0"}</Tex> (nhân thuần nhất), <Tex>{"\\Phi(\\mathbf{x})"}</Tex> <em>chỉ</em> chứa các đơn
              thức đúng bậc <Tex>{"d"}</Tex> (ví dụ bậc 2 thì mất sạch các thành phần bậc 1 như <Tex>{"x_1, x_2"}</Tex>,
              khiến biên bắt buộc đối xứng qua gốc tọa độ!). Khi <Tex>{"c_0 > 0"}</Tex>, khai triển nhị thức Newton sinh
              đầy đủ cả hằng số, bậc 1, bậc 2, ..., đến bậc <Tex>{"d"}</Tex>.
            </>
          ),
        },
        {
          question: (
            <>
              Điều gì xảy ra với thuật toán tối ưu SMO nếu ta tự chế một hàm <Tex>{"k(\\mathbf{x}, \\mathbf{z})"}</Tex>{" "}
              vi phạm điều kiện Mercer (<Tex>{"\\mathbf{K}"}</Tex> có trị riêng âm)?
            </>
          ),
          answer: (
            <>
              Hàm mục tiêu đối ngẫu có dạng bậc hai{" "}
              <Tex>{"-\\frac{1}{2}\\boldsymbol{\\alpha}^T (\\mathbf{y}\\mathbf{y}^T \\odot \\mathbf{K}) \\boldsymbol{\\alpha}"}</Tex>.
              Nếu <Tex>{"\\mathbf{K}"}</Tex> có trị riêng âm, bài toán không còn lõm (concave) — hàm mục tiêu có thể vọt
              lên <Tex>{"+\\infty"}</Tex> hoặc mắc kẹt ở nghiệm giả, và đại lượng bước nhảy{" "}
              <Tex>{"\\eta = 2K_{ij} - K_{ii} - K_{jj}"}</Tex> trong SMO mất dấu âm xác định!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Kiểm tra điều kiện Mercer cho tổng và tích hai Kernel",
          scenario: (
            <>
              Giả sử <Tex>{"k_1"}</Tex> và <Tex>{"k_2"}</Tex> là hai hàm nhân hợp lệ với ma trận Gram{" "}
              <Tex>{"\\mathbf{K}_1 \\succeq 0"}</Tex>, <Tex>{"\\mathbf{K}_2 \\succeq 0"}</Tex> trên 2 điểm dữ liệu:{" "}
              <Tex>{"\\mathbf{K}_1 = \\begin{bmatrix}1&0.5\\\\0.5&1\\end{bmatrix}"}</Tex>,{" "}
              <Tex>{"\\mathbf{K}_2 = \\begin{bmatrix}2&1\\\\1&2\\end{bmatrix}"}</Tex>. Kiểm tra{" "}
              <Tex>{"k(\\mathbf{x},\\mathbf{z}) = k_1(\\mathbf{x},\\mathbf{z}) + k_2(\\mathbf{x},\\mathbf{z})"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tính ma trận Gram tổng:{" "}
              <Tex>{"\\mathbf{K} = \\mathbf{K}_1 + \\mathbf{K}_2 = \\begin{bmatrix}3 & 1.5 \\\\ 1.5 & 3\\end{bmatrix}"}</Tex>.
            </>,
            <>
              Kiểm tra phần tử chéo <Tex>{"3 > 0"}</Tex> và định thức{" "}
              <Tex>{"\\det(\\mathbf{K}) = 9 - 2.25 = 6.75 > 0"}</Tex> (cả hai trị riêng <Tex>{"4.5, 1.5 > 0"}</Tex>).
            </>,
            <>
              Tổng quát: <Tex>{"\\mathbf{z}^T(\\mathbf{K}_1 + \\mathbf{K}_2)\\mathbf{z} = \\mathbf{z}^T\\mathbf{K}_1\\mathbf{z} + \\mathbf{z}^T\\mathbf{K}_2\\mathbf{z} \\ge 0"}</Tex>{" "}
              luôn đúng (ánh xạ tương ứng là ghép nối hai vector <Tex>{"[\\Phi_1(\\mathbf{x});\\, \\Phi_2(\\mathbf{x})]"}</Tex>).
            </>,
          ],
          result: (
            <>
              Tổng có trọng số dương (và tích Hadamard Schur) của các hàm nhân Mercer <strong>luôn tạo ra hàm nhân Mercer mới</strong>!
            </>
          ),
        },
        {
          title: "Tính nhân đa thức bậc 2 và số chiều ẩn",
          scenario: (
            <>
              Cho <Tex>{"\\mathbf{x} = [1, -2]^T"}</Tex>, <Tex>{"\\mathbf{z} = [3, 1]^T"}</Tex>. Tính{" "}
              <Tex>{"k_{\\text{poly}}(\\mathbf{x}, \\mathbf{z}) = (1 + \\mathbf{x}^T\\mathbf{z})^2"}</Tex> và kiểm chứng
              với <Tex>{"\\Phi(\\mathbf{x}) \\in \\mathbb{R}^6"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tính trực tiếp: <Tex>{"\\mathbf{x}^T\\mathbf{z} = 1(3) + (-2)(1) = 1"}</Tex>, suy ra{" "}
              <Tex>{"k(\\mathbf{x}, \\mathbf{z}) = (1 + 1)^2 = 4"}</Tex>.
            </>,
            <>
              Ánh xạ 6 chiều <Tex>{"\\Phi(u_1, u_2) = [1,\\, \\sqrt{2}u_1,\\, \\sqrt{2}u_2,\\, u_1^2,\\, \\sqrt{2}u_1 u_2,\\, u_2^2]^T"}</Tex>:{" "}
              <Tex>{"\\Phi(\\mathbf{x}) = [1, \\sqrt{2}, -2\\sqrt{2}, 1, -2\\sqrt{2}, 4]^T"}</Tex>,{" "}
              <Tex>{"\\Phi(\\mathbf{z}) = [1, 3\\sqrt{2}, \\sqrt{2}, 9, 3\\sqrt{2}, 1]^T"}</Tex>.
            </>,
            <>
              Lấy tích vô hướng 6 phần tử: <Tex>{"1 + 6 - 4 + 9 - 12 + 4 = 4"}</Tex> (khớp tuyệt đối!).
            </>,
          ],
          result: (
            <>
              Hai cách cho cùng kết quả <strong>4</strong>, chứng minh tính tương đương chính xác của Kernel Trick.
            </>
          ),
        },
      ],
    },
  ],

  lab: <KernelSvmLab />,

  experiments: [
    <>
      Ở chế độ <strong>Biên phi tuyến 2D</strong> với tập <em>Đồng tâm</em>, hãy bấm chuyển sang nhân{" "}
      <strong>Tuyến tính</strong>: quan sát biên thẳng bất lực (~50% accuracy), rồi chuyển lại{" "}
      <strong>Đa thức d=2</strong> hoặc <strong>RBF Gauss</strong> để thấy biên khép kín thành vòng tròn đạt ~100%!
    </>,
    <>
      Chuyển sang tab <strong>Góc nhìn nâng chiều 3D</strong>, xoay góc Pitch và kéo thanh{" "}
      <Tex>{"z_{\\text{cut}}"}</Tex> quanh mức <Tex>{"0.64"}</Tex>: bạn sẽ thấy tận mắt vì sao nhát cắt phẳng trong 3D
      chiếu xuống mặt đáy 2D lại tạo thành đường tròn!
    </>,
    <>
      Chọn tập <em>Hai vầng trăng</em> với nhân <strong>RBF Gauss</strong>, kéo <Tex>{"\\gamma"}</Tex> từ{" "}
      <Tex>{"0.2"}</Tex> lên <Tex>{"8.0"}</Tex>: khi <Tex>{"\\gamma = 8.0"}</Tex>, biên co cụm thành các đảo nhỏ ôm sát
      từng điểm và gần như mọi điểm đều biến thành Support Vector (Overfitting).
    </>,
    <>
      Chọn nhãn <strong>Lớp −1 (Cam)</strong> rồi click thả 1 điểm nhiễu vào giữa tâm đám mây Xanh: tăng dần{" "}
      <Tex>{"C"}</Tex> từ <Tex>{"0.4"}</Tex> lên <Tex>{"20"}</Tex> để xem khi nào mô hình bỏ qua điểm nhiễu (lề mềm) và
      khi nào cố khoét một lỗ riêng cho nó!
    </>,
  ],

  applications: [
    {
      field: "Sinh tin học & Y sinh",
      title: "Phân loại chuỗi DNA/Protein bằng String Kernel",
      formulaLink: "k(s_1, s_2) = \\sum_{u \\in \\Sigma^k} \\#_u(s_1)\\,\\#_u(s_2)",
      description:
        "Chuỗi gen có độ dài khác nhau không phải vector số thực, nhưng Spectrum/String Kernel đo trực tiếp số đoạn k-mer chung giúp SVM phân loại họ protein cực kỳ chính xác với tập mẫu nhỏ.",
    },
    {
      field: "An ninh mạng & Công nghiệp",
      title: "Phát hiện bất thường One-Class RBF SVM",
      formulaLink: "f(\\mathbf{x}) = \\sum_n \\alpha_n k_{\\text{RBF}}(\\mathbf{x}_n, \\mathbf{x}) - \\rho",
      description:
        "Khi chỉ có dữ liệu máy móc chạy bình thường, RBF Kernel ôm gọn đám mây dữ liệu chuẩn thành một đường bao phi tuyến kín; mọi mẫu rơi ra ngoài bao đều kích hoạt cảnh báo lỗi.",
    },
    {
      field: "Lý thuyết Deep Learning hiện đại",
      title: "Neural Tangent Kernel (NTK) & Random Fourier Features",
      formulaLink: "k_{\\text{RBF}}(\\mathbf{x},\\mathbf{z}) \\approx \\mathbf{r}(\\mathbf{x})^T\\mathbf{r}(\\mathbf{z})",
      description:
        "Mạng nơ-ron độ rộng vô hạn hội tụ về một Kernel Machine (NTK); ngược lại phương pháp Rahimi–Recht xấp xỉ nhân RBF bằng đặc trưng cosin ngẫu nhiên để chạy tuyến tính trên hàng triệu mẫu.",
    },
  ],

  exercises: [
    {
      title: "Tìm tường minh ánh xạ Φ(x) cho tập điểm 1 chiều không tách tuyến tính",
      kind: "Bản chất & Chứng minh",
      formulaTex: "y = +1 \\text{ khi } |x| < 2,\\quad y = -1 \\text{ khi } |x| > 2",
      sourceNote: "Bài toán nền tảng Chương 21 sách MLCB",
      problem: (
        <>
          Trên trục số 1 chiều <Tex>{"\\mathbb{R}"}</Tex>, các điểm thuộc khoảng <Tex>{"(-2, 2)"}</Tex> mang nhãn{" "}
          <Tex>{"+1"}</Tex>, còn các điểm thuộc <Tex>{"(-\\infty, -2) \\cup (2, +\\infty)"}</Tex> mang nhãn{" "}
          <Tex>{"-1"}</Tex>. Chứng minh không có bộ phân lớp tuyến tính 1D nào tách đúng hoàn toàn, và xây dựng{" "}
          <Tex>{"\\Phi(x) \\in \\mathbb{R}^2"}</Tex> cùng siêu phẳng tách đúng 100%.
        </>
      ),
      hint: <>Một bộ phân lớp tuyến tính 1D có dạng <Tex>{"w x + b = 0 \\iff x = -b/w"}</Tex> chỉ cắt trục số tại 1 điểm duy nhất!</>,
      solutionSteps: [
        <>
          Trên <Tex>{"\\mathbb{R}"}</Tex>, hàm tuyến tính <Tex>{"f(x) = wx + b"}</Tex> đổi dấu tối đa 1 lần tại{" "}
          <Tex>{"x_0 = -b/w"}</Tex>, chia trục số thành 2 nửa tia. Trong khi đó nhãn đổi dấu 2 lần tại{" "}
          <Tex>{"x = -2"}</Tex> và <Tex>{"x = +2"}</Tex>, nên không thể tách tuyến tính trong 1D.
        </>,
        <>
          Chọn ánh xạ nâng chiều lên parabol <Tex>{"\\Phi(x) = [x,\\; x^2]^T \\in \\mathbb{R}^2"}</Tex>.
        </>,
        <>
          Xét đường thẳng ngang trong <Tex>{"\\mathbb{R}^2"}</Tex> với <Tex>{"\\mathbf{w} = [0,\\; -1]^T"}</Tex> và{" "}
          <Tex>{"b = 4"}</Tex>: ta có <Tex>{"f(x) = \\mathbf{w}^T\\Phi(x) + b = 4 - x^2"}</Tex>.
        </>,
        <>
          Kiểm tra dấu: <Tex>{"4 - x^2 > 0 \\iff |x| < 2"}</Tex> (nhãn <Tex>{"+1"}</Tex>) và{" "}
          <Tex>{"4 - x^2 < 0 \\iff |x| > 2"}</Tex> (nhãn <Tex>{"-1"}</Tex>).
        </>,
      ],
      finalAnswer: (
        <>
          Ánh xạ <Tex>{"\\Phi(x) = [x, x^2]^T"}</Tex> với siêu phẳng <Tex>{"-x_2 + 4 = 0"}</Tex> phân tách hoàn hảo hai
          lớp.
        </>
      ),
    },
    {
      title: "Đếm số chiều không gian đặc trưng của Nhân đa thức tổng quát",
      kind: "Tính toán",
      formulaTex: "\\dim(\\Phi) = \\binom{D + d}{d}",
      sourceNote: "Bài tập tổ hợp đặc trưng Kernel",
      problem: (
        <>
          Một ảnh xám cỡ nhỏ <Tex>{"16 \\times 16"}</Tex> có <Tex>{"D = 256"}</Tex> pixel đầu vào. Nếu dùng{" "}
          <strong>Nhân đa thức bậc <Tex>{"d = 3"}</Tex></strong> không thuần nhất{" "}
          <Tex>{"k(\\mathbf{x}, \\mathbf{z}) = (1 + \\mathbf{x}^T\\mathbf{z})^3"}</Tex>, không gian đặc trưng ngầm{" "}
          <Tex>{"\\Phi(\\mathbf{x})"}</Tex> có bao nhiêu chiều? So sánh số phép nhân khi tính{" "}
          <Tex>{"\\Phi(\\mathbf{x})^T\\Phi(\\mathbf{z})"}</Tex> trực tiếp với dùng Kernel Trick.
        </>
      ),
      hint: <>Số đơn thức bậc tối đa <Tex>{"d"}</Tex> từ <Tex>{"D"}</Tex> biến bằng bài toán chia kẹo Euler <Tex>{"\\binom{D+d}{d}"}</Tex>.</>,
      solutionSteps: [
        <>
          Áp dụng công thức tổ hợp lặp cho các đơn thức bậc <Tex>{"0, 1, 2, 3"}</Tex> của <Tex>{"D = 256"}</Tex> biến:{" "}
          <Tex>{"\\dim(\\Phi) = \\binom{256 + 3}{3} = \\binom{259}{3}"}</Tex>.
        </>,
        <>
          Tính cụ thể:{" "}
          <Tex>{"\\frac{259 \\times 258 \\times 257}{6} = \\frac{17{,}173{,}254}{6} = 2{,}862{,}209"}</Tex> chiều!
        </>,
        <>
          Nếu nhân trực tiếp <Tex>{"\\Phi(\\mathbf{x})^T\\Phi(\\mathbf{z})"}</Tex> tốn gần{" "}
          <strong>2.86 triệu phép nhân</strong> (chưa kể công tạo hai vector triệu chiều). Dùng{" "}
          <Tex>{"(1 + \\mathbf{x}^T\\mathbf{z})^3"}</Tex> chỉ tốn <Tex>{"256 + 2 = 258"}</Tex> phép nhân — nhanh hơn hơn{" "}
          <strong>11,000 lần</strong>!
        </>,
      ],
      finalAnswer: (
        <>
          Không gian ẩn có <strong>2,862,209 chiều</strong>, nhưng Kernel Trick tính tích vô hướng chỉ bằng{" "}
          <strong>258 phép nhân</strong>.
        </>
      ),
    },
    {
      title: "Kiểm tra một hàm giả định có phải là Mercer Kernel hay không",
      kind: "Bản chất & Chứng minh",
      formulaTex: "k_{\\text{bad}}(x, z) = (x - z)^2",
      sourceNote: "Câu hỏi bẫy lý thuyết Mercer",
      problem: (
        <>
          Một bạn đề xuất dùng hàm khoảng cách bình phương <Tex>{"k(x, z) = (x - z)^2"}</Tex> trên{" "}
          <Tex>{"\\mathbb{R}"}</Tex> làm hàm nhân cho SVM vì nó đối xứng <Tex>{"k(x, z) = k(z, x)"}</Tex>. Hàm này có
          thỏa mãn điều kiện Mercer không? Hãy chứng minh bằng phản ví dụ cụ thể!
        </>
      ),
      hint: <>Lập ma trận Gram <Tex>{"\\mathbf{K}"}</Tex> cho 2 điểm đơn giản <Tex>{"x_1 = 0,\\; x_2 = 1"}</Tex> và tính định thức <Tex>{"\\det(\\mathbf{K})"}</Tex>.</>,
      solutionSteps: [
        <>
          Chọn 2 điểm trên trục số: <Tex>{"x_1 = 0"}</Tex> và <Tex>{"x_2 = 1"}</Tex>.
        </>,
        <>
          Tính các phần tử của ma trận Gram <Tex>{"2 \\times 2"}</Tex>:{" "}
          <Tex>{"K_{11} = (0-0)^2 = 0"}</Tex>, <Tex>{"K_{22} = (1-1)^2 = 0"}</Tex>, và{" "}
          <Tex>{"K_{12} = K_{21} = (0-1)^2 = 1"}</Tex>.
        </>,
        <>
          Ma trận Gram là <Tex>{"\\mathbf{K} = \\begin{bmatrix}0 & 1 \\\\ 1 & 0\\end{bmatrix}"}</Tex>, có định thức{" "}
          <Tex>{"\\det(\\mathbf{K}) = -1 < 0"}</Tex> (hai trị riêng là <Tex>{"+1"}</Tex> và <Tex>{"-1"}</Tex>).
        </>,
        <>
          Thử vector <Tex>{"\\mathbf{u} = [1, -1]^T"}</Tex>:{" "}
          <Tex>{"\\mathbf{u}^T\\mathbf{K}\\mathbf{u} = -2 < 0"}</Tex> — vi phạm tính nửa xác định dương!
        </>,
      ],
      finalAnswer: (
        <>
          <strong>Không phải Mercer Kernel!</strong> Vì <Tex>{"\\mathbf{K}"}</Tex> có trị riêng âm <Tex>{"-1"}</Tex>,
          không tồn tại bất kỳ ánh xạ <Tex>{"\\Phi"}</Tex> thực nào thỏa <Tex>{"\\Phi(x)^T\\Phi(z) = (x-z)^2"}</Tex>.
        </>
      ),
    },
    {
      title: "Bẫy thực tế: Quên chuẩn hóa đặc trưng (Feature Scaling) trước khi chạy RBF SVM",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\|\\mathbf{x} - \\mathbf{z}\\|_2^2 = (x_1 - z_1)^2 + (x_2 - z_2)^2",
      sourceNote: "Kinh nghiệm thực chiến với scikit-learn SVC",
      problem: (
        <>
          Tập dữ liệu khách hàng có 2 cột: <Tex>{"x_1"}</Tex> là <em>Tuổi</em> (từ 20 đến 60) và <Tex>{"x_2"}</Tex> là{" "}
          <em>Thu nhập năm</em> tính bằng VNĐ (từ <Tex>{"10^8"}</Tex> đến <Tex>{"5 \\times 10^8"}</Tex>). Chuyện gì xảy
          ra khi đưa thẳng vào <code className="font-mono text-xs">SVC(kernel=&apos;rbf&apos;, gamma=0.1)</code> mà chưa
          chuẩn hóa <code className="font-mono text-xs">StandardScaler</code>?
        </>
      ),
      hint: <>Tính thử số mũ <Tex>{"-\\gamma \\|\\mathbf{x} - \\mathbf{z}\\|_2^2"}</Tex> cho hai người lệch nhau chỉ 1 triệu đồng thu nhập.</>,
      solutionSteps: [
        <>
          Giả sử hai người chênh nhau 20 tuổi (<Tex>{"\\Delta x_1 = 20 \\implies \\Delta x_1^2 = 400"}</Tex>) nhưng thu
          nhập chỉ chênh 1 triệu VNĐ (<Tex>{"\\Delta x_2 = 10^6 \\implies \\Delta x_2^2 = 10^{12}"}</Tex>).
        </>,
        <>
          Tổng bình phương khoảng cách bị thống trị tuyệt đối bởi cột thu nhập (tỷ lệ <Tex>{"10^{12} : 400"}</Tex>), làm
          biến <em>Tuổi</em> hoàn toàn vô nghĩa!
        </>,
        <>
          Tệ hơn, với <Tex>{"\\gamma = 0.1"}</Tex>, <Tex>{"\\exp(-0.1 \\times 10^{12}) = 0"}</Tex> (tràn số dưới về 0
          cho mọi cặp điểm <Tex>{"i \\ne j"}</Tex>). Ma trận Gram biến thành ma trận đơn vị{" "}
          <Tex>{"\\mathbf{K} = \\mathbf{I}_N"}</Tex>: mô hình học vẹt 100% tập Train nhưng mù đặc trên tập Test!
        </>,
      ],
      finalAnswer: (
        <>
          Bắt buộc phải chuẩn hóa mọi cột về trung bình 0, độ lệch chuẩn 1 (<code className="font-mono text-xs">StandardScaler</code>{" "}
          khớp trên tập Train) trước khi huấn luyện và dự đoán với Kernel SVM!
        </>
      ),
    },
  ],

  takeaways: [
    <>
      <strong>Kernel Trick</strong> thay thế tích vô hướng <Tex>{"\\Phi(\\mathbf{x})^T\\Phi(\\mathbf{z})"}</Tex> bằng{" "}
      <Tex>{"k(\\mathbf{x}, \\mathbf{z})"}</Tex>, cho phép SVM tìm siêu phẳng trong không gian đặc trưng chiều cực cao
      (thậm chí vô hạn chiều như RBF) với chi phí chỉ tỉ lệ với chiều đầu vào.
    </>,
    <>
      Hàm dự đoán <Tex>{"f(\\mathbf{x}) = \\sum_{n \\in \\mathcal{S}} \\alpha_n y_n k(\\mathbf{x}_n, \\mathbf{x}) + b"}</Tex>{" "}
      có <strong>tính thưa</strong>: chỉ cần lưu trữ các Support Vectors có <Tex>{"\\alpha_n > 0"}</Tex>.
    </>,
    <>
      Mọi hàm nhân hợp lệ phải thỏa <strong>Định lý Mercer</strong> (ma trận Gram <Tex>{"\\mathbf{K} \\succeq 0"}</Tex>)
      để bài toán tối ưu đối ngẫu luôn là quy hoạch bậc hai lồi.
    </>,
    <>
      Trong thực tế với RBF SVM, luôn <strong>chuẩn hóa đặc trưng</strong> trước tiên và tìm lưới chéo (Grid Search
      log-scale) cho cặp tham số <Tex>{"(C, \\gamma)"}</Tex>.
    </>,
  ],
};

export default function KernelSvmLesson() {
  return <CompleteLesson data={data} />;
}
