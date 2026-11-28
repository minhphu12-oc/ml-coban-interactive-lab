"use client";

import { useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LabButton, LabShell, Slider } from "@/components/lab/LabShell";
import { Callout, P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import { evaluateLDA2D, fitLDA2D, type Point2D } from "@/lib/ml/g4";
import { clamp, fmt, mulberry32 } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";

type ScenarioMode = "streaks" | "isotropic";

function makeTwoClasses(seed: number, mode: ScenarioMode): { c1: Point2D[]; c2: Point2D[] } {
  const rand = mulberry32(seed);
  const nPerClass = 22;

  if (mode === "isotropic") {
    const c1 = Array.from({ length: nPerClass }, () => ({
      x: -1.6 + (rand() + rand() - 1) * 1.3,
      y: 1.1 + (rand() + rand() - 1) * 1.3,
    }));
    const c2 = Array.from({ length: nPerClass }, () => ({
      x: 1.6 + (rand() + rand() - 1) * 1.3,
      y: -1.1 + (rand() + rand() - 1) * 1.3,
    }));
    return { c1, c2 };
  }

  // Two parallel elongated tilted Gaussian streaks (classic Fisher / MLCB Ch.29 figure!)
  const tilt = (36 * Math.PI) / 180;
  const ct = Math.cos(tilt);
  const st = Math.sin(tilt);
  // Perpendicular unit vector [-st, ct]
  const sep = 1.05;

  const sampleStreak = (sign: number): Point2D[] =>
    Array.from({ length: nPerClass }, () => {
      const along = (rand() + rand() + rand() - 1.5) * 2.55; // wide variance along streak!
      const across = (rand() + rand() - 1.0) * 0.42; // narrow variance across streak!
      // Slight shift along streak too so (m1 - m2) is NOT perpendicular to streak!
      const shiftAlong = sign * 0.65;
      const u = along + shiftAlong;
      const v = across + sign * sep;
      return {
        x: clamp(u * ct - v * st, -4.7, 4.7),
        y: clamp(u * st + v * ct, -4.7, 4.7),
      };
    });

  return {
    c1: sampleStreak(1),
    c2: sampleStreak(-1),
  };
}

function std1D(arr: number[], mean: number): number {
  if (arr.length === 0) return 0.25;
  let sq = 0;
  for (const v of arr) sq += (v - mean) * (v - mean);
  return Math.max(0.14, Math.sqrt(sq / arr.length));
}

/* ---------------- Interactive Lab ---------------- */

function LdaLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [scenario, setScenario] = useState<ScenarioMode>("streaks");
  const [seed, setSeed] = useState<number>(29);
  const { c1, c2 } = useMemo(() => makeTwoClasses(seed, scenario), [seed, scenario]);

  const model = useMemo(() => fitLDA2D(c1, c2), [c1, c2]);
  const pcaDeg = (model.pcaAngleRad * 180) / Math.PI;
  const ldaDeg = (model.ldaAngleRad * 180) / Math.PI;

  // Start at PCA angle so student immediately sees PCA's failure on elongated classes!
  const [phiDeg, setPhiDeg] = useState<number>(() =>
    Number(((fitLDA2D(makeTwoClasses(29, "streaks").c1, makeTwoClasses(29, "streaks").c2).pcaAngleRad * 180) / Math.PI).toFixed(1)),
  );

  const phiRad = (phiDeg * Math.PI) / 180;
  const evalRes = useMemo(
    () => evaluateLDA2D(c1, c2, phiRad, model),
    [c1, c2, phiRad, model],
  );

  const meanDiffAngleDeg = useMemo(() => {
    let a = (Math.atan2(model.m1.y - model.m2.y, model.m1.x - model.m2.x) * 180) / Math.PI;
    if (a < 0) a += 180;
    if (a >= 180) a -= 180;
    return a;
  }, [model.m1, model.m2]);

  useEffect(() => {
    store.setValues({
      m1: `(${fmt(model.m1.x, 2)}, ${fmt(model.m1.y, 2)})`,
      m2: `(${fmt(model.m2.x, 2)}, ${fmt(model.m2.y, 2)})`,
      sB: fmt(evalRes.sB, 3),
      sW: fmt(evalRes.sW, 3),
      J: `${fmt(evalRes.fisherJ, 3)} (max ${fmt(model.maxFisherJ, 3)})`,
      wstar: `[${fmt(model.wStar.x, 2)}, ${fmt(model.wStar.y, 2)}] (${ldaDeg.toFixed(1)}°)`,
    });
  }, [store, model, evalRes, ldaDeg]);

  const VB_W = 440;
  const VB_H = 310;
  const CX = VB_W / 2;
  const CY = VB_H / 2;
  const S = 29;
  const sx = (x: number) => CX + x * S;
  const sy = (y: number) => CY - y * S;

  // 1D density plot coordinates [-5.2, +5.2]
  const D_W = 440;
  const D_H = 108;
  const dx1D = (z: number) => D_W / 2 + clamp(z, -5.2, 5.2) * 38;

  const sd1 = std1D(evalRes.proj1, evalRes.projMean1);
  const sd2 = std1D(evalRes.proj2, evalRes.projMean2);

  const buildBellPath = (mu: number, sigma: number) => {
    const pts: string[] = [];
    const peak = 1 / (sigma * Math.sqrt(2 * Math.PI));
    for (let i = 0; i <= 80; i++) {
      const z = -5.2 + (i / 80) * 10.4;
      const dens =
        (1 / (sigma * Math.sqrt(2 * Math.PI))) *
        Math.exp(-0.5 * ((z - mu) / sigma) ** 2);
      const x = dx1D(z);
      const y = 78 - (dens / Math.max(peak, 0.35)) * 58;
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    return `M${dx1D(-5.2).toFixed(1)},78 L${pts.join(" L")} L${dx1D(5.2).toFixed(1)},78 Z`;
  };

  const jQuality = model.maxFisherJ > 1e-9 ? clamp(evalRes.fisherJ / model.maxFisherJ, 0, 1) : 1;

  const hiMeans = active === "m1" || active === "m2" || active === "SB" || active === "sB";
  const hiAxis = active === "wstar" || active === "J";

  return (
    <LabShell
      title="Đối đầu trực tiếp: Trục PCA vs Trục Fisher LDA"
      hint="So sánh hình chiếu mật độ 1D bên dưới khi bấm [Trục PCA] và [Trục LDA tối ưu]!"
      toolbar={
        <>
          <LabButton
            variant={Math.abs(phiDeg - pcaDeg) < 1.2 ? "primary" : "ghost"}
            onClick={() => setPhiDeg(Number(pcaDeg.toFixed(1)))}
          >
            Trục PCA ({pcaDeg.toFixed(0)}°)
          </LabButton>
          <LabButton
            variant={Math.abs(phiDeg - ldaDeg) < 1.2 ? "primary" : "ghost"}
            onClick={() => setPhiDeg(Number(ldaDeg.toFixed(1)))}
          >
            ✦ Trục LDA tối ưu ({ldaDeg.toFixed(0)}°)
          </LabButton>
          <LabButton onClick={() => setPhiDeg(Number(meanDiffAngleDeg.toFixed(1)))}>
            Nối tâm m₁−m₂ ({meanDiffAngleDeg.toFixed(0)}°)
          </LabButton>
          <LabButton onClick={() => setSeed((s) => s + 11)}>↻ Sinh mới</LabButton>
        </>
      }
      controls={
        <>
          <div className="flex gap-1.5">
            <LabButton
              variant={scenario === "streaks" ? "primary" : "ghost"}
              onClick={() => {
                setScenario("streaks");
                const nextM = fitLDA2D(
                  makeTwoClasses(seed, "streaks").c1,
                  makeTwoClasses(seed, "streaks").c2,
                );
                setPhiDeg(Number(((nextM.pcaAngleRad * 180) / Math.PI).toFixed(1)));
              }}
            >
              2 vệt dài (MLCB)
            </LabButton>
            <LabButton
              variant={scenario === "isotropic" ? "primary" : "ghost"}
              onClick={() => setScenario("isotropic")}
            >
              2 cụm tròn
            </LabButton>
          </div>

          <Slider
            label="Góc trục chiếu w(φ)"
            tex="\phi"
            tok="wstar"
            value={phiDeg}
            min={0}
            max={180}
            step={0.5}
            format={(v) => `${v.toFixed(1)}°`}
            onChange={setPhiDeg}
          />

          {/* Fisher Quotient J(w) Meter */}
          <div className="rounded-xl border border-line bg-paper/75 p-3 text-[12px]">
            <div className="mb-1 flex items-center justify-between">
              <span className="text-muted">Tỉ số Fisher J(w) / J(w*)</span>
              <span className="font-mono font-semibold text-ink">
                {Math.round(jQuality * 100)}%
              </span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-line">
              <div
                className="h-full rounded-full transition-all duration-200"
                style={{
                  width: `${jQuality * 100}%`,
                  background: jQuality > 0.92 ? GREEN : ACCENT,
                }}
              />
            </div>
            <p className="mt-2 text-[11.5px] leading-relaxed text-ink-2">
              {jQuality < 0.25
                ? "⚠ Hai lớp đang chồng lấn nặng trên trục chiếu (s_W quá lớn so với s_B)!"
                : jQuality > 0.92
                  ? "✓ Gần cực đại Fisher: hai tâm tách xa trong khi mỗi lớp co cụm sắc nét!"
                  : "Xoay thêm về phía Trục LDA tối ưu để thu hẹp độ trải nội bộ lớp s_W."}
            </p>
          </div>
        </>
      }
      stats={[
        { label: "Độ tách tâm s_B(w)", value: fmt(evalRes.sB, 3), tok: "sB", color: GREEN },
        { label: "Phân tán nội lớp s_W(w)", value: fmt(evalRes.sW, 3), tok: "sW", color: CORAL },
        {
          label: "Thương số Fisher J(w)",
          value: fmt(evalRes.fisherJ, 3),
          tok: "J",
          color: PURPLE,
        },
        {
          label: "Cực đại J(w*)",
          value: fmt(model.maxFisherJ, 3),
          tok: "wstar",
          color: AMBER,
        },
      ]}
    >
      <div className="flex flex-col divide-y divide-line">
        {/* Top 2D Scatter & Projection Axis */}
        <svg viewBox={`0 0 ${VB_W} ${VB_H}`} className="block w-full select-none">
          {/* Grid */}
          {[-6, -4, -2, 0, 2, 4, 6].map((gx) => (
            <line
              key={`gx-${gx}`}
              x1={sx(gx)}
              y1={12}
              x2={sx(gx)}
              y2={VB_H - 12}
              stroke="var(--line)"
              strokeWidth={gx === 0 ? 1.2 : 0.6}
            />
          ))}
          {[-4, -2, 0, 2, 4].map((gy) => (
            <line
              key={`gy-${gy}`}
              x1={16}
              y1={sy(gy)}
              x2={VB_W - 16}
              y2={sy(gy)}
              stroke="var(--line)"
              strokeWidth={gy === 0 ? 1.2 : 0.6}
            />
          ))}

          {/* Ghost PCA axis */}
          <line
            x1={sx(-7 * Math.cos(model.pcaAngleRad))}
            y1={sy(-7 * Math.sin(model.pcaAngleRad))}
            x2={sx(7 * Math.cos(model.pcaAngleRad))}
            y2={sy(7 * Math.sin(model.pcaAngleRad))}
            stroke="var(--muted)"
            strokeWidth={1.2}
            strokeDasharray="4 4"
            opacity={0.55}
          />

          {/* Ghost Optimal LDA axis */}
          <line
            x1={sx(-7 * model.wStar.x)}
            y1={sy(-7 * model.wStar.y)}
            x2={sx(7 * model.wStar.x)}
            y2={sy(7 * model.wStar.y)}
            stroke="var(--green)"
            strokeWidth={1.4}
            strokeDasharray="6 5"
            opacity={0.7}
          />

          {/* Active axis w(φ) */}
          <line
            x1={sx(-7.2 * evalRes.w.x)}
            y1={sy(-7.2 * evalRes.w.y)}
            x2={sx(7.2 * evalRes.w.x)}
            y2={sy(7.2 * evalRes.w.y)}
            stroke="var(--ink)"
            strokeWidth={hiAxis ? 3.2 : 2.1}
          />

          {/* Segment connecting class means m1 and m2 */}
          <line
            x1={sx(model.m1.x)}
            y1={sy(model.m1.y)}
            x2={sx(model.m2.x)}
            y2={sy(model.m2.y)}
            stroke="var(--amber)"
            strokeWidth={hiMeans ? 2.6 : 1.5}
            strokeDasharray="3 3"
          />

          {/* Projection rays & points for Class 1 (Accent) */}
          {c1.map((p, idx) => {
            const z = evalRes.proj1[idx] ?? 0;
            const px = z * evalRes.w.x;
            const py = z * evalRes.w.y;
            return (
              <g key={`c1-${idx}`}>
                <line
                  x1={sx(p.x)}
                  y1={sy(p.y)}
                  x2={sx(px)}
                  y2={sy(py)}
                  stroke="var(--accent)"
                  strokeWidth={0.8}
                  opacity={0.28}
                />
                <circle
                  cx={sx(p.x)}
                  cy={sy(p.y)}
                  r={4.6}
                  fill="var(--accent)"
                  stroke="var(--surface)"
                  strokeWidth={1.3}
                />
              </g>
            );
          })}

          {/* Projection rays & points for Class 2 (Coral) */}
          {c2.map((p, idx) => {
            const z = evalRes.proj2[idx] ?? 0;
            const px = z * evalRes.w.x;
            const py = z * evalRes.w.y;
            return (
              <g key={`c2-${idx}`}>
                <line
                  x1={sx(p.x)}
                  y1={sy(p.y)}
                  x2={sx(px)}
                  y2={sy(py)}
                  stroke="var(--coral)"
                  strokeWidth={0.8}
                  opacity={0.28}
                />
                <circle
                  cx={sx(p.x)}
                  cy={sy(p.y)}
                  r={4.6}
                  fill="var(--coral)"
                  stroke="var(--surface)"
                  strokeWidth={1.3}
                />
              </g>
            );
          })}

          {/* Class Mean Markers m1, m2 */}
          <circle
            cx={sx(model.m1.x)}
            cy={sy(model.m1.y)}
            r={hiMeans ? 8 : 6.2}
            fill="var(--accent)"
            stroke="var(--ink)"
            strokeWidth={2}
          />
          <text
            x={sx(model.m1.x) + 8}
            y={sy(model.m1.y) - 7}
            className="fill-ink font-mono text-[10.5px] font-bold"
          >
            m₁
          </text>

          <circle
            cx={sx(model.m2.x)}
            cy={sy(model.m2.y)}
            r={hiMeans ? 8 : 6.2}
            fill="var(--coral)"
            stroke="var(--ink)"
            strokeWidth={2}
          />
          <text
            x={sx(model.m2.x) + 8}
            y={sy(model.m2.y) + 14}
            className="fill-ink font-mono text-[10.5px] font-bold"
          >
            m₂
          </text>
        </svg>

        {/* Bottom 1D Projected Density & Rug Strip */}
        <div className="bg-surface/85 px-4 py-2.5">
          <div className="mb-1 flex items-center justify-between text-[11.5px]">
            <span className="font-semibold text-ink">
              Phân phối 1D sau khi chiếu lên trục <Tex>{`\\mathbf{w}(${phiDeg.toFixed(0)}^\\circ)`}</Tex>
            </span>
            <span className="font-mono text-[10.5px] text-muted">
              |μ₁ − μ₂| = {fmt(Math.abs(evalRes.projMean1 - evalRes.projMean2), 2)}
            </span>
          </div>

          <svg viewBox={`0 0 ${D_W} ${D_H}`} className="block w-full">
            <line x1={18} y1={78} x2={D_W - 18} y2={78} stroke="var(--line)" strokeWidth={1.3} />

            {/* Bell curves */}
            <path
              d={buildBellPath(evalRes.projMean1, sd1)}
              fill="var(--accent)"
              fillOpacity={0.22}
              stroke="var(--accent)"
              strokeWidth={2}
            />
            <path
              d={buildBellPath(evalRes.projMean2, sd2)}
              fill="var(--coral)"
              fillOpacity={0.22}
              stroke="var(--coral)"
              strokeWidth={2}
            />

            {/* Rug ticks */}
            {evalRes.proj1.map((z, i) => (
              <line
                key={`r1-${i}`}
                x1={dx1D(z)}
                y1={81}
                x2={dx1D(z)}
                y2={91}
                stroke="var(--accent)"
                strokeWidth={1.8}
              />
            ))}
            {evalRes.proj2.map((z, i) => (
              <line
                key={`r2-${i}`}
                x1={dx1D(z)}
                y1={93}
                x2={dx1D(z)}
                y2={103}
                stroke="var(--coral)"
                strokeWidth={1.8}
              />
            ))}

            {/* Projected class means */}
            <line
              x1={dx1D(evalRes.projMean1)}
              y1={16}
              x2={dx1D(evalRes.projMean1)}
              y2={78}
              stroke="var(--accent)"
              strokeWidth={1.4}
              strokeDasharray="3 3"
            />
            <line
              x1={dx1D(evalRes.projMean2)}
              y1={16}
              x2={dx1D(evalRes.projMean2)}
              y2={78}
              stroke="var(--coral)"
              strokeWidth={1.4}
              strokeDasharray="3 3"
            />
          </svg>
        </div>
      </div>
    </LabShell>
  );
}

/* ---------------- Pedagogy Content ---------------- */

const tokens: Record<string, TokenInfo> = {
  SB: {
    label: "Ma trận phân tán giữa các lớp S_B",
    desc: "Between-class scatter matrix — đo mức độ xa nhau giữa kỳ vọng các lớp.",
    color: GREEN,
  },
  SW: {
    label: "Ma trận phân tán nội bộ lớp S_W",
    desc: "Within-class scatter matrix — tổng ma trận tán xạ quanh tâm riêng của từng lớp.",
    color: CORAL,
  },
  m1: {
    label: "Tâm mẫu Lớp 1 (m₁)",
    desc: "Trung bình cộng các điểm thuộc lớp C₁.",
    live: "m1",
    color: ACCENT,
  },
  m2: {
    label: "Tâm mẫu Lớp 2 (m₂)",
    desc: "Trung bình cộng các điểm thuộc lớp C₂.",
    live: "m2",
    color: CORAL,
  },
  J: {
    label: "Tiêu chuẩn Fisher J(w)",
    desc: "Thương số Rayleigh đo tỉ lệ 'bình phương khoảng cách tâm / tổng độ trải rộng nội lớp' sau chiếu.",
    live: "J",
    color: PURPLE,
  },
  sB: {
    label: "Độ tách tâm sau chiếu s_B(w)",
    desc: "Bình phương khoảng cách giữa hai tâm hình chiếu (μ₁ − μ₂)² = wᵀ S_B w.",
    live: "sB",
    color: GREEN,
  },
  sW: {
    label: "Độ trải rộng nội lớp s_W(w)",
    desc: "Tổng bình phương độ lệch quanh tâm từng lớp s₁² + s₂² = wᵀ S_W w.",
    live: "sW",
    color: CORAL,
  },
  wstar: {
    label: "Phương chiếu Fisher tối ưu w*",
    desc: "Hướng đơn vị làm cực đại hóa J(w) — tách sạch hai lớp nhất có thể!",
    live: "wstar",
    color: AMBER,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Ở Chương 27–28, PCA giảm chiều dữ liệu rất ấn tượng nhưng nó hoàn toàn <strong>“mù nhãn”</strong> (unsupervised):
        PCA chỉ chăm chăm tìm hướng đám mây trải dài nhất. Hãy tưởng tượng hai lát bánh mì kẹp song song nhau — hướng dài
        nhất là dọc theo thân bánh mì, nhưng nếu chiếu dọc theo hướng đó thì hai lát bánh mì{" "}
        <strong>trộn lẫn hoàn toàn vào nhau</strong>!
      </P>
      <P>
        Năm 1936, nhà thống kê học huyền thoại Ronald Fisher đã đề xuất{" "}
        <strong>Linear Discriminant Analysis (LDA)</strong> — trình bày tại Chương 29 sách{" "}
        <em>Machine Learning cơ bản</em>. Là thuật toán giảm chiều <strong>có giám sát (supervised)</strong>, LDA tìm
        phương chiếu thỏa mãn đồng thời hai mục tiêu vàng:{" "}
        <strong>(1) Kéo tâm hình chiếu các lớp ra xa nhau nhất</strong> và{" "}
        <strong>(2) Ép các điểm trong cùng một lớp co cụm chặt nhất quanh tâm lớp đó</strong>!
      </P>
      <Callout title="Bất ngờ thú vị: Phương nối hai tâm (m₁ − m₂) chưa chắc là phương tốt nhất!">
        Nếu chỉ tối đa hóa khoảng cách giữa hai tâm <Tex>{"(\\mathbf{w}^T(\\mathbf{m}_1 - \\mathbf{m}_2))^2"}</Tex>, ta sẽ
        chọn <Tex>{"\\mathbf{w} \\propto (\\mathbf{m}_1 - \\mathbf{m}_2)"}</Tex>. Nhưng khi hai lớp bị kéo dãn chéo (như
        trong Phòng Lab bên dưới!), phương nối tâm vẫn chịu phương sai nội lớp khá lớn; nhân thêm{" "}
        <Tex>{"\\mathbf{S}_W^{-1}"}</Tex> bẻ góc trục chiếu vuông góc với thớ dãn của đám mây để hai phân phối tách rời
        tuyệt đối!
      </Callout>
    </>
  ),
  subtopics: [
    {
      title: "PCA (Không giám sát) vs LDA (Có giám sát)",
      tex: "\\text{PCA: } \\max \\mathbf{u}^T\\mathbf{S}\\mathbf{u} \\quad\\text{vs}\\quad \\text{LDA: } \\max \\frac{\\mathbf{w}^T\\mathbf{S}_B\\mathbf{w}}{\\mathbf{w}^T\\mathbf{S}_W\\mathbf{w}}",
      body: "PCA giữ lại thông tin tái tạo tổng thể tốt nhất (phù hợp nén ảnh); LDA giữ lại thông tin phân biệt nhãn tốt nhất (phù hợp làm bước tiền xử lý cho phân lớp).",
    },
    {
      title: "Bất biến độ dài của Thương số Rayleigh",
      tex: "J(\\alpha\\mathbf{w}) = \\frac{\\alpha^2 \\mathbf{w}^T\\mathbf{S}_B\\mathbf{w}}{\\alpha^2 \\mathbf{w}^T\\mathbf{S}_W\\mathbf{w}} = J(\\mathbf{w}) \\quad (\\forall \\alpha \\neq 0)",
      body: "Chỉ hướng của w mới quan trọng chứ không phải độ dài ‖w‖₂! Nhờ vậy ta có thể cố định mẫu số wᵀS_Ww = 1 để biến bài toán phân thức thành quy hoạch lồi có ràng buộc.",
    },
    {
      title: "Mở rộng Đa lớp (Multi-class LDA, C lớp)",
      tex: "\\mathbf{S}_B = \\sum_{c=1}^{C} N_c(\\mathbf{m}_c - \\mathbf{m})(\\mathbf{m}_c - \\mathbf{m})^T, \\quad \\mathbf{S}_W^{-1}\\mathbf{S}_B\\mathbf{w}_i = \\lambda_i\\mathbf{w}_i",
      body: "Với C lớp, các vector (m_c − m) có tổng có trọng số bằng 0 nên rank(S_B) ≤ C − 1. Do đó LDA đa lớp giảm dữ liệu xuống tối đa K ≤ C − 1 chiều!",
    },
    {
      title: "Regularized LDA (Shrinkage) khi D > N",
      tex: "\\tilde{\\mathbf{S}}_W = (1 - \\gamma)\\mathbf{S}_W + \\gamma\\mathbf{I}_D",
      body: "Khi số chiều đặc trưng D lớn hơn số mẫu N (ví dụ ảnh khuôn mặt Fisherfaces), S_W chắc chắn suy biến. Ta chiếu PCA trung gian hoặc cộng γI vào S_W.",
    },
  ],
  formulas: [
    {
      title: "Ma trận Phân tán Giữa các lớp (S_B) & Nội bộ lớp (S_W)",
      caption: "Hai đại lượng đo 'tín hiệu phân lớp' (tử số) và 'nhiễu nội bộ lớp' (mẫu số)",
      tex: "\\tok{SB}{\\mathbf{S}_B} = (\\tok{m1}{\\mathbf{m}_1} - \\tok{m2}{\\mathbf{m}_2})(\\tok{m1}{\\mathbf{m}_1} - \\tok{m2}{\\mathbf{m}_2})^T, \\qquad \\tok{SW}{\\mathbf{S}_W} = \\sum_{k=1}^{2}\\sum_{\\mathbf{x}\\in\\mathcal{C}_k}(\\mathbf{x}-\\mathbf{m}_k)(\\mathbf{x}-\\mathbf{m}_k)^T",
      tokens,
      why: [
        {
          question: (
            <>
              Hạng (rank) của ma trận <Tex>{"\\mathbf{S}_B"}</Tex> trong bài toán 2 lớp bằng bao nhiêu, và điều đó dẫn tới
              hệ quả gì?
            </>
          ),
          answer: (
            <>
              Vì <Tex>{"\\mathbf{S}_B = \\Delta\\mathbf{m}\\,\\Delta\\mathbf{m}^T"}</Tex> là tích ngoài của một vector
              duy nhất <Tex>{"\\Delta\\mathbf{m} = \\mathbf{m}_1 - \\mathbf{m}_2"}</Tex> với chính nó,{" "}
              <strong><Tex>{"\\operatorname{rank}(\\mathbf{S}_B) = 1"}</Tex></strong> (nếu <Tex>{"\\mathbf{m}_1 \\neq \\mathbf{m}_2"}</Tex>)!
              Mọi tích <Tex>{"\\mathbf{S}_B\\mathbf{w} = (\\Delta\\mathbf{m}^T\\mathbf{w})\\Delta\\mathbf{m}"}</Tex> đều
              luôn chỉ dọc theo phương <Tex>{"\\mathbf{m}_1 - \\mathbf{m}_2"}</Tex> — nhờ đó bài toán trị riêng tổng quát
              cho nghiệm đóng ngay lập tức mà không cần lặp!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính tay m₁, m₂, S_B và S_W cho tập dữ liệu nhỏ",
          scenario: (
            <>
              Cho Lớp 1 gồm <Tex>{"(1, 2),\\, (3, 4)"}</Tex> và Lớp 2 gồm <Tex>{"(3, 0),\\, (5, 2)"}</Tex>. Tính{" "}
              <Tex>{"\\mathbf{m}_1,\\, \\mathbf{m}_2,\\, \\mathbf{S}_B"}</Tex> và <Tex>{"\\mathbf{S}_W"}</Tex>.
            </>
          ),
          steps: [
            <>
              Tâm hai lớp: <Tex>{"\\mathbf{m}_1 = [2,\\, 3]^T"}</Tex>, <Tex>{"\\mathbf{m}_2 = [4,\\, 1]^T"}</Tex>{" "}
              <Tex>{"\\implies \\mathbf{m}_1 - \\mathbf{m}_2 = [-2,\\, 2]^T"}</Tex>.
            </>,
            <>
              Ma trận phân tán giữa hai lớp: <Tex>{"\\mathbf{S}_B = \\begin{bmatrix}-2\\\\2\\end{bmatrix}[-2,\\, 2] = \\begin{bmatrix}4 & -4\\\\ -4 & 4\\end{bmatrix}"}</Tex>.
            </>,
            <>
              Độ lệch mỗi điểm quanh tâm lớp mình đều là <Tex>{"\\pm[1,\\, 1]^T"}</Tex>, nên{" "}
              <Tex>{"\\mathbf{S}_1 = \\mathbf{S}_2 = 2\\begin{bmatrix}1&1\\\\1&1\\end{bmatrix}"}</Tex>? Khoan: với 2 điểm{" "}
              <Tex>{"[-1,-1]^T"}</Tex> và <Tex>{"[1,1]^T"}</Tex>, <Tex>{"\\mathbf{S}_1 = \\begin{bmatrix}2&2\\\\2&2\\end{bmatrix}"}</Tex>,
              suy ra <Tex>{"\\mathbf{S}_W = \\begin{bmatrix}4 & 4\\\\ 4 & 4\\end{bmatrix}"}</Tex>.
            </>,
          ],
          result: (
            <>
              Hai lớp dãn hoàn toàn dọc hướng <Tex>{"[1, 1]^T"}</Tex> và cách nhau theo hướng vuông góc <Tex>{"[-1, 1]^T"}</Tex>!
            </>
          ),
        },
        {
          title: "Kiểm tra s_B(w) và s_W(w) theo hai hướng trực giao",
          scenario: (
            <>
              Vẫn dữ liệu trên, so sánh chiếu lên <Tex>{"\\mathbf{u}_{\\text{dọc}} = \\frac{1}{\\sqrt{2}}[1, 1]^T"}</Tex>{" "}
              và <Tex>{"\\mathbf{w}_{\\text{ngang}} = \\frac{1}{\\sqrt{2}}[-1, 1]^T"}</Tex>.
            </>
          ),
          steps: [
            <>
              Với <Tex>{"\\mathbf{u}_{\\text{dọc}}"}</Tex>: <Tex>{"s_B = 0"}</Tex> (hai tâm trùng khít!), còn{" "}
              <Tex>{"s_W = 8"}</Tex> <Tex>{"\\implies J = 0"}</Tex>.
            </>,
            <>
              Với <Tex>{"\\mathbf{w}_{\\text{ngang}}"}</Tex>: <Tex>{"s_B = (\\sqrt{8})^2 = 8"}</Tex>, còn{" "}
              <Tex>{"s_W = 0"}</Tex> (mỗi lớp chụm lại thành 1 điểm duy nhất!) <Tex>{"\\implies J \\to \\infty"}</Tex>!
            </>,
          ],
          result: (
            <>
              Hướng <Tex>{"\\frac{1}{\\sqrt{2}}[-1, 1]^T"}</Tex> tách tuyệt đối hai lớp không một chút sai số!
            </>
          ),
        },
      ],
    },
    {
      title: "Thương số Rayleigh của Fisher & Nghiệm Đóng Hai Lớp",
      caption: "Bấm lần lượt [Nối tâm m₁−m₂] và [✦ Trục LDA tối ưu] trong Lab để thấy vai trò bẻ góc của S_W⁻¹",
      tex: "\\tok{J}{J(\\mathbf{w})} = \\frac{\\tok{sB}{\\mathbf{w}^T\\mathbf{S}_B\\mathbf{w}}}{\\tok{sW}{\\mathbf{w}^T\\mathbf{S}_W\\mathbf{w}}} = \\frac{\\tok{sB}{(\\mathbf{w}^T(\\mathbf{m}_1-\\mathbf{m}_2))^2}}{\\tok{sW}{s_1^2 + s_2^2}} \\;\\Longrightarrow\\; \\tok{wstar}{\\mathbf{w}^*} \\propto \\tok{SW}{\\mathbf{S}_W^{-1}}(\\tok{m1}{\\mathbf{m}_1} - \\tok{m2}{\\mathbf{m}_2})",
      tokens,
      why: [
        {
          question: (
            <>
              Biến đổi đại số nào đưa cực đại của <Tex>{"J(\\mathbf{w})"}</Tex> về nghiệm gọn đẹp{" "}
              <Tex>{"\\mathbf{w}^* \\propto \\mathbf{S}_W^{-1}(\\mathbf{m}_1 - \\mathbf{m}_2)"}</Tex>?
            </>
          ),
          answer: (
            <>
              Lấy đạo hàm phân thức (hoặc cố định mẫu số bằng nhân tử Lagrange) cho điều kiện dừng:{" "}
              <Tex>{"\\mathbf{S}_B\\mathbf{w} = \\lambda\\mathbf{S}_W\\mathbf{w}"}</Tex>. Nhưng chú ý{" "}
              <Tex>{"\\mathbf{S}_B\\mathbf{w} = (\\mathbf{m}_1 - \\mathbf{m}_2)\\underbrace{[(\\mathbf{m}_1 - \\mathbf{m}_2)^T\\mathbf{w}]}_{\\text{hằng số vô hướng } c}"}</Tex>!
              Nhân trái với <Tex>{"\\mathbf{S}_W^{-1}"}</Tex> và bỏ qua các hằng số vô hướng <Tex>{"c / \\lambda"}</Tex>{" "}
              (vì độ dài không ảnh hưởng <Tex>{"J(\\mathbf{w})"}</Tex>), ta thu thẳng{" "}
              <Tex>{"\\mathbf{w}^* \\propto \\mathbf{S}_W^{-1}(\\mathbf{m}_1 - \\mathbf{m}_2)"}</Tex>!
            </>
          ),
        },
        {
          question: (
            <>
              Khi nào thì trục LDA trùng đúng với đường thẳng nối hai tâm <Tex>{"\\mathbf{m}_1 - \\mathbf{m}_2"}</Tex>?
            </>
          ),
          answer: (
            <>
              Khi và chỉ khi mỗi lớp phân bố đẳng hướng hình cầu (<Tex>{"\\mathbf{S}_W = \\sigma^2 \\mathbf{I}"}</Tex>),
              hoặc khi <Tex>{"(\\mathbf{m}_1 - \\mathbf{m}_2)"}</Tex> tình cờ là một vector riêng của{" "}
              <Tex>{"\\mathbf{S}_W"}</Tex>! Bạn có thể kiểm chứng ngay bằng nút <strong>2 cụm tròn</strong> trong Phòng Lab.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính nghiệm Fisher LDA bằng nghịch đảo ma trận 2 × 2",
          scenario: (
            <>
              Cho hiệu hai tâm <Tex>{"\\mathbf{m}_1 - \\mathbf{m}_2 = [2,\\, 2]^T"}</Tex> và ma trận phân tán nội lớp{" "}
              <Tex>{"\\mathbf{S}_W = \\begin{bmatrix} 5 & 3 \\\\ 3 & 2 \\end{bmatrix}"}</Tex>. Tìm vector đơn vị{" "}
              <Tex>{"\\mathbf{w}^*"}</Tex>.
            </>
          ),
          steps: [
            <>
              Định thức <Tex>{"\\det(\\mathbf{S}_W) = 5(2) - 3(3) = 1"}</Tex> nên{" "}
              <Tex>{"\\mathbf{S}_W^{-1} = \\begin{bmatrix} 2 & -3 \\\\ -3 & 5 \\end{bmatrix}"}</Tex>.
            </>,
            <>
              Nhân <Tex>{"\\tilde{\\mathbf{w}} = \\mathbf{S}_W^{-1}(\\mathbf{m}_1 - \\mathbf{m}_2) = \\begin{bmatrix} 4 - 6 \\\\ -6 + 10 \\end{bmatrix} = \\begin{bmatrix} -2 \\\\ 4 \\end{bmatrix}"}</Tex>.
            </>,
            <>
              Chuẩn hóa thành vector đơn vị: <Tex>{"\\mathbf{w}^* = \\frac{1}{\\sqrt{20}}[-2,\\, 4]^T = \\frac{1}{\\sqrt{5}}[-1,\\, 2]^T"}</Tex>.
            </>,
          ],
          result: (
            <>
              Dù <Tex>{"\\mathbf{m}_1 - \\mathbf{m}_2"}</Tex> nghiêng <Tex>{"45^\\circ"}</Tex>, phương tối ưu Fisher quay
              sang góc <Tex>{"\\approx 116.6^\\circ"}</Tex> (<Tex>{"\\frac{1}{\\sqrt{5}}[-1, 2]^T"}</Tex>) để né phương dãn của <Tex>{"\\mathbf{S}_W"}</Tex>!
            </>
          ),
        },
        {
          title: "Giới hạn số chiều tối đa của LDA đa lớp",
          scenario: (
            <>
              Tập dữ liệu ảnh chữ số viết tay MNIST có <Tex>{"D = 784"}</Tex> pixel và <Tex>{"C = 10"}</Tex> lớp chữ số (từ
              0 đến 9). Nếu dùng Multi-class LDA để giảm chiều, không gian mới có tối đa bao nhiêu chiều?
            </>
          ),
          steps: [
            <>
              Áp dụng định lý hạng của ma trận phân tán giữa <Tex>{"C"}</Tex> lớp:{" "}
              <Tex>{"\\operatorname{rank}(\\mathbf{S}_B) \\le \\min(D,\\, C - 1)"}</Tex>.
            </>,
            <>
              Thay <Tex>{"D = 784,\\; C = 10"}</Tex>: <Tex>{"K_{\\max} = \\min(784,\\, 10 - 1) = 9"}</Tex>.
            </>,
          ],
          result: (
            <>
              LDA nén 784 chiều của MNIST xuống tối đa đúng <strong>9 chiều</strong> đặc trưng phân lớp!
            </>
          ),
        },
      ],
    },
  ],
  lab: <LdaLab />,
  experiments: [
    <>
      Ngay khi mở Lab (đang ở <strong>Trục PCA</strong> trên mẫu <strong>2 vệt dài</strong>): nhìn xuống biểu đồ mật độ 1D
      bên dưới — hai đường chuông xanh và cam đè khít lên nhau, tỉ số Fisher đạt dưới 5% cực đại!
    </>,
    <>
      Bấm nút <strong>✦ Trục LDA tối ưu</strong>: trục chiếu lập tức xoay ngang cắt vuông góc qua hai vệt dài, hai đường
      chuông 1D tách hẳn làm hai đỉnh riêng biệt!
    </>,
    <>
      Bấm nút <strong>Nối tâm m₁−m₂</strong>: kiểm chứng trực quan rằng nối thẳng hai tâm vẫn để lọt phần đuôi giao thoa
      khá lớn so với nghiệm <Tex>{"\\mathbf{S}_W^{-1}(\\mathbf{m}_1 - \\mathbf{m}_2)"}</Tex> của Fisher.
    </>,
    <>
      Chuyển sang kịch bản <strong>2 cụm tròn</strong>: khi mỗi lớp phân bố đẳng hướng gần cầu, cả ba trục{" "}
      <strong>PCA</strong>, <strong>Nối tâm</strong> và <strong>LDA</strong> hội tụ về sát một hướng duy nhất!
    </>,
  ],
  applications: [
    {
      field: "Nhận diện sinh trắc học",
      title: "Fisherfaces — Bền vững dưới thay đổi ánh sáng (Belhumeur et al.)",
      formulaLink: "\\mathbf{X} \\xrightarrow{\\text{PCA}} \\mathbb{R}^{N-C} \\xrightarrow{\\text{LDA}} \\mathbb{R}^{C-1}",
      description:
        "Trong Chương 29 sách MLCB: Eigenfaces (PCA) dễ bị đánh lừa vì hướng phương sai lớn nhất của ảnh mặt lại là độ sáng đèn trái/phải! Fisherfaces dùng LDA triệt tiêu biến thiên ánh sáng nội lớp để giữ lại nét riêng từng người.",
    },
    {
      field: "Giao diện Não – Máy (BCI)",
      title: "Giải mã tín hiệu điện não đồ EEG thời gian thực",
      formulaLink: "y = \\operatorname{sign}(\\mathbf{w}^{*T}\\mathbf{x} + w_0)",
      description:
        "Nhờ nghiệm đóng nhẹ nhàng, ít tham số và cực ít quá khớp trên mẫu nhỏ, Regularized LDA vẫn là bộ phân loại tiêu chuẩn vàng cho thiết bị điều khiển chi giả bằng sóng não.",
    },
    {
      field: "Tài chính & Chấm điểm tín dụng",
      title: "Mô hình dự báo phá sản Altman Z-Score",
      formulaLink: "Z = 1.2 X_1 + 1.4 X_2 + 3.3 X_3 + 0.6 X_4 + 1.0 X_5",
      description:
        "Chỉ số tài chính nổi tiếng nhất phố Wall của Giáo sư Edward Altman (1968) chính là một tổ hợp tuyến tính tìm được bằng Fisher LDA trên 5 tỉ số kế toán doanh nghiệp!",
    },
  ],
  exercises: [
    {
      title: "Chứng minh bất đẳng thức Cauchy–Schwarz cho nghiệm Fisher hai lớp",
      kind: "Bản chất & Chứng minh",
      formulaTex: "J(\\mathbf{w}) = \\frac{(\\mathbf{w}^T\\Delta\\mathbf{m})^2}{\\mathbf{w}^T\\mathbf{S}_W\\mathbf{w}} \\le \\Delta\\mathbf{m}^T\\mathbf{S}_W^{-1}\\Delta\\mathbf{m}",
      sourceNote: "Chứng minh ngắn gọn không cần đạo hàm",
      problem: (
        <>
          Giả sử <Tex>{"\\mathbf{S}_W"}</Tex> xác định dương (có căn bậc hai đối xứng khả nghịch{" "}
          <Tex>{"\\mathbf{S}_W^{1/2}"}</Tex>). Dùng bất đẳng thức Cauchy–Schwarz{" "}
          <Tex>{"(\\mathbf{a}^T\\mathbf{b})^2 \\le \\|\\mathbf{a}\\|_2^2 \\|\\mathbf{b}\\|_2^2"}</Tex>, hãy tìm giá trị
          lớn nhất tuyệt đối <Tex>{"J(\\mathbf{w}^*)"}</Tex> và điều kiện dấu bằng!
        </>
      ),
      hint: <>Đặt <Tex>{"\\mathbf{a} = \\mathbf{S}_W^{1/2}\\mathbf{w}"}</Tex> và <Tex>{"\\mathbf{b} = \\mathbf{S}_W^{-1/2}\\Delta\\mathbf{m}"}</Tex>.</>,
      solutionSteps: [
        <>
          Viết tử số thành{" "}
          <Tex>{"(\\mathbf{w}^T\\Delta\\mathbf{m})^2 = \\big((\\mathbf{S}_W^{1/2}\\mathbf{w})^T(\\mathbf{S}_W^{-1/2}\\Delta\\mathbf{m})\\big)^2"}</Tex>.
        </>,
        <>
          Áp dụng Cauchy–Schwarz:{" "}
          <Tex>{"(\\mathbf{w}^T\\Delta\\mathbf{m})^2 \\le \\|\\mathbf{S}_W^{1/2}\\mathbf{w}\\|_2^2 \\cdot \\|\\mathbf{S}_W^{-1/2}\\Delta\\mathbf{m}\\|_2^2 = (\\mathbf{w}^T\\mathbf{S}_W\\mathbf{w})(\\Delta\\mathbf{m}^T\\mathbf{S}_W^{-1}\\Delta\\mathbf{m})"}</Tex>.
        </>,
        <>
          Chia hai vế cho <Tex>{"\\mathbf{w}^T\\mathbf{S}_W\\mathbf{w} > 0"}</Tex>, suy ra{" "}
          <Tex>{"J(\\mathbf{w}) \\le \\Delta\\mathbf{m}^T\\mathbf{S}_W^{-1}\\Delta\\mathbf{m}"}</Tex>; dấu bằng xảy ra khi{" "}
          <Tex>{"\\mathbf{S}_W^{1/2}\\mathbf{w} \\propto \\mathbf{S}_W^{-1/2}\\Delta\\mathbf{m} \\iff \\mathbf{w}^* \\propto \\mathbf{S}_W^{-1}\\Delta\\mathbf{m}"}</Tex>!
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"J_{\\max} = (\\mathbf{m}_1 - \\mathbf{m}_2)^T\\mathbf{S}_W^{-1}(\\mathbf{m}_1 - \\mathbf{m}_2)"}</Tex>{" "}
          (chính là bình phương khoảng cách Mahalanobis giữa hai tâm lớp!).
        </>
      ),
    },
    {
      title: "Bẫy thực chiến: Khi hai lớp đồng tâm (Ví dụ vòng tròn trong và vành khuyên ngoài)",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\mathbf{m}_1 = \\mathbf{m}_2 \\implies \\mathbf{S}_B = \\mathbf{0}",
      sourceNote: "Giới hạn của phương pháp tuyến tính",
      problem: (
        <>
          Giả sử Lớp 1 phân bố quanh gốc tọa độ <Tex>{"\\mathcal{N}(\\mathbf{0}, \\mathbf{I})"}</Tex> và Lớp 2 là một vành
          khuyên bao quanh gốc tọa độ nên cũng có kỳ vọng <Tex>{"\\mathbf{m}_2 = \\mathbf{0}"}</Tex> (hoặc bài toán XOR 4
          góc). Chuyện gì xảy ra khi chạy Fisher LDA?
        </>
      ),
      hint: <>Thay <Tex>{"\\mathbf{m}_1 - \\mathbf{m}_2 = \\mathbf{0}"}</Tex> vào công thức của <Tex>{"\\mathbf{S}_B"}</Tex> và <Tex>{"J(\\mathbf{w})"}</Tex>.</>,
      solutionSteps: [
        <>
          Khi hai lớp có cùng trọng tâm (<Tex>{"\\mathbf{m}_1 = \\mathbf{m}_2"}</Tex>), hiệu{" "}
          <Tex>{"\\Delta\\mathbf{m} = \\mathbf{0}"}</Tex> làm <Tex>{"\\mathbf{S}_B = \\mathbf{0}"}</Tex> và{" "}
          <Tex>{"J(\\mathbf{w}) \\equiv 0"}</Tex> với mọi hướng <Tex>{"\\mathbf{w}"}</Tex>!
        </>,
        <>
          LDA tuyến tính thất bại hoàn toàn vì thông tin phân lớp không nằm ở hiệu kỳ vọng bậc 1 mà nằm ở bậc 2 (bán kính{" "}
          <Tex>{"x_1^2 + x_2^2"}</Tex> hoặc tích <Tex>{"x_1 x_2"}</Tex>).
        </>,
      ],
      finalAnswer: (
        <>
          Với các lớp đồng tâm hoặc phi tuyến kiểu XOR, cần dùng <strong>Quadratic Discriminant Analysis (QDA)</strong>,{" "}
          <strong>Kernel LDA</strong>, hoặc tạo thêm đặc trưng bậc hai trước khi chiếu!
        </>
      ),
    },
    {
      title: "Tính tỉ số Fisher J(w*) đạt cực đại",
      kind: "Tính toán",
      formulaTex: "J(\\mathbf{w}^*) = (\\mathbf{m}_1 - \\mathbf{m}_2)^T \\mathbf{S}_W^{-1} (\\mathbf{m}_1 - \\mathbf{m}_2)",
      sourceNote: "Bài tập Chương 29",
      problem: (
        <>
          Cho hai lớp có <Tex>{"\\mathbf{m}_1 = [3,\\, 1]^T"}</Tex>, <Tex>{"\\mathbf{m}_2 = [1,\\, -1]^T"}</Tex> và ma trận
          phân tán nội lớp đường chéo <Tex>{"\\mathbf{S}_W = \\begin{bmatrix} 4 & 0 \\\\ 0 & 1 \\end{bmatrix}"}</Tex>. Tìm
          hướng đơn vị <Tex>{"\\mathbf{w}^*"}</Tex> và giá trị cực đại <Tex>{"J(\\mathbf{w}^*)"}</Tex>.
        </>
      ),
      hint: <>Ma trận đường chéo nghịch đảo từng phần tử: <Tex>{"\\mathbf{S}_W^{-1} = \\operatorname{diag}(1/4,\\, 1)"}</Tex>.</>,
      solutionSteps: [
        <>
          Hiệu hai tâm: <Tex>{"\\Delta\\mathbf{m} = [3-1,\\; 1-(-1)]^T = [2,\\, 2]^T"}</Tex>.
        </>,
        <>
          Nhân nghịch đảo: <Tex>{"\\tilde{\\mathbf{w}} = \\mathbf{S}_W^{-1}\\Delta\\mathbf{m} = [2/4,\\; 2/1]^T = [0.5,\\, 2]^T"}</Tex>;
          chuẩn hóa đơn vị được <Tex>{"\\mathbf{w}^* = \\frac{1}{\\sqrt{17}}[1,\\, 4]^T"}</Tex> (ưu tiên mạnh trục tung vì phương sai nội lớp trục tung nhỏ hơn 4 lần!).
        </>,
        <>
          Giá trị Fisher tối đa: <Tex>{"J(\\mathbf{w}^*) = \\Delta\\mathbf{m}^T\\tilde{\\mathbf{w}} = 2(0.5) + 2(2) = 1 + 4 = 5.0"}</Tex>{" "}
          (so sánh với hướng nối tâm <Tex>{"[1, 1]^T"}</Tex> chỉ đạt <Tex>{"J = 16/5 = 3.2 < 5.0"}</Tex>!).
        </>,
      ],
      finalAnswer: (
        <>
          <Tex>{"\\mathbf{w}^* = \\frac{1}{\\sqrt{17}}[1,\\, 4]^T"}</Tex> và <Tex>{"J(\\mathbf{w}^*) = 5.0"}</Tex>.
        </>
      ),
    },
  ],
  takeaways: [
    <>
      LDA là thuật toán giảm chiều tuyến tính <strong>có giám sát</strong>: tối đa hóa thương số Fisher{" "}
      <Tex>{"J(\\mathbf{w}) = \\frac{\\mathbf{w}^T\\mathbf{S}_B\\mathbf{w}}{\\mathbf{w}^T\\mathbf{S}_W\\mathbf{w}}"}</Tex>{" "}
      để tách xa tâm các lớp đồng thời nén chặt phương sai nội bộ từng lớp.
    </>,
    <>
      Với bài toán 2 lớp (khi <Tex>{"\\mathbf{S}_W"}</Tex> khả nghịch), nghiệm tối ưu toàn cục có công thức đóng cực gọn:{" "}
      <Tex>{"\\mathbf{w}^* \\propto \\mathbf{S}_W^{-1}(\\mathbf{m}_1 - \\mathbf{m}_2)"}</Tex>.
    </>,
    <>
      Với bài toán <Tex>{"C"}</Tex> lớp, hạng của <Tex>{"\\mathbf{S}_B"}</Tex> tối đa là <Tex>{"C - 1"}</Tex> nên LDA chiếu
      dữ liệu xuống không gian nhiều nhất <Tex>{"C - 1"}</Tex> chiều.
    </>,
    <>
      PCA và LDA bổ trợ hoàn hảo cho nhau: PCA giữ năng lượng tái tạo (không cần nhãn), còn LDA sắc bén cho phân lớp (nhưng
      thất bại nếu hai lớp trùng trọng tâm <Tex>{"\\mathbf{m}_1 = \\mathbf{m}_2"}</Tex>).
    </>,
  ],
};

export default function LdaLesson() {
  return <CompleteLesson data={data} />;
}
