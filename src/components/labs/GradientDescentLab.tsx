"use client";

import { useEffect, useMemo, useReducer } from "react";
import { LabButton, LabShell, Segmented, Slider, Toggle } from "@/components/lab/LabShell";
import { Tex } from "@/components/math/Tex";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import { gdStep, momentumStep, objectives, statusOf, type GDStatus, type Objective } from "@/lib/ml/gradientDescent";
import type { Vector } from "@/lib/ml/matrix";
import { clamp, fmt } from "@/lib/util";

/* ---------------- state ---------------- */

type State = {
  objId: string;
  eta: number;
  gamma: number;
  momentum: boolean;
  start: Vector;
  path: Vector[];
  v: Vector;
  playing: boolean;
  status: GDStatus;
  run: number; // bumps on every reset so animations restart
};

type Action =
  | { type: "step" }
  | { type: "play" }
  | { type: "pause" }
  | { type: "reset" }
  | { type: "obj"; id: string }
  | { type: "eta"; v: number }
  | { type: "gamma"; v: number }
  | { type: "momentum"; v: boolean }
  | { type: "start"; v: Vector };

const objOf = (id: string) => objectives.find((o) => o.id === id)!;

function fresh(s: State, patch: Partial<State> = {}): State {
  const next = { ...s, ...patch };
  return {
    ...next,
    path: [next.start],
    v: next.start.map(() => 0),
    playing: false,
    status: "running",
    run: s.run + 1,
  };
}

function init(id: string): State {
  const o = objOf(id);
  return {
    objId: id,
    eta: o.defaultEta,
    gamma: 0.8,
    momentum: false,
    start: o.defaultStart,
    path: [o.defaultStart],
    v: o.defaultStart.map(() => 0),
    playing: false,
    status: "running",
    run: 0,
  };
}

function boundOf(o: Objective) {
  return 10 * Math.max(...o.domain.flat().map(Math.abs));
}

function reducer(s: State, a: Action): State {
  switch (a.type) {
    case "step": {
      if (s.status !== "running") return { ...s, playing: false };
      const o = objOf(s.objId);
      const theta = s.path[s.path.length - 1];
      const g = o.grad(theta);
      let next: Vector;
      let v = s.v;
      if (s.momentum) {
        const r = momentumStep(theta, s.v, g, s.eta, s.gamma);
        next = r.theta;
        v = r.velocity;
      } else {
        next = gdStep(theta, g, s.eta);
      }
      const path = [...s.path, next];
      const status = statusOf(next, o.grad(next), path.length - 1, { bound: boundOf(o), maxIter: 300 });
      return { ...s, path, v, status, playing: s.playing && status === "running" };
    }
    case "play":
      if (s.status !== "running") return { ...fresh(s), playing: true };
      return { ...s, playing: true };
    case "pause":
      return { ...s, playing: false };
    case "reset":
      return fresh(s);
    case "obj": {
      const o = objOf(a.id);
      return fresh(s, { objId: a.id, eta: o.defaultEta, start: o.defaultStart, momentum: o.dim === 2 ? s.momentum : false });
    }
    case "eta":
      return fresh(s, { eta: a.v });
    case "gamma":
      return fresh(s, { gamma: a.v });
    case "momentum":
      return fresh(s, { momentum: a.v });
    case "start":
      return fresh(s, { start: a.v });
  }
}

/* ---------------- component ---------------- */

export function GradientDescentLab({ initial = "book" }: { initial?: string }) {
  const [s, dispatch] = useReducer(reducer, initial, init);
  const store = useLiveStore();
  const active = useActiveToken();
  const o = objOf(s.objId);
  const theta = s.path[s.path.length - 1];
  const g = o.grad(theta);
  const J = o.f(theta);
  const t = s.path.length - 1;
  // The step that WOULD be taken next (shown as an arrow).
  const nextStep: Vector = s.momentum ? g.map((gi, i) => s.gamma * s.v[i] + s.eta * gi) : g.map((gi) => s.eta * gi);

  useEffect(() => {
    if (!s.playing) return;
    const id = setInterval(() => dispatch({ type: "step" }), o.dim === 2 ? 220 : 380);
    return () => clearInterval(id);
  }, [s.playing, o.dim]);

  const vec = (v: Vector) => (v.length === 1 ? fmt(v[0]) : `(${v.map((x) => fmt(x, 2)).join(", ")})`);

  useEffect(() => {
    store.setValues({
      t: String(t),
      theta: vec(theta),
      next: vec(theta.map((x, i) => x - nextStep[i])),
      eta: fmt(s.eta, 3),
      gamma: s.momentum ? fmt(s.gamma, 2) : "(tắt)",
      grad: vec(g),
      J: fmt(J),
      v: vec(s.v),
    });
  });

  const statusBadge = {
    running: null,
    converged: <Badge key={`c${s.run}`} tone="green">Hội tụ sau {t} bước</Badge>,
    diverged: <Badge key={`d${s.run}`} tone="coral" shake>Phân kỳ!</Badge>,
    "max-iter": <Badge key={`m${s.run}`} tone="ink">Dừng ở {t} bước</Badge>,
  }[s.status];

  return (
    <LabShell
      title="Gradient Descent"
      badge={statusBadge}
      hint={o.dim === 1 ? "Click lên đồ thị để chọn điểm khởi tạo θ₀" : "Click lên mặt phẳng để chọn điểm xuất phát"}
      toolbar={
        <>
          {s.playing ? (
            <LabButton variant="primary" onClick={() => dispatch({ type: "pause" })}>❚❚ Tạm dừng</LabButton>
          ) : (
            <LabButton variant="primary" onClick={() => dispatch({ type: "play" })}>▶ Chạy</LabButton>
          )}
          <LabButton onClick={() => dispatch({ type: "step" })} disabled={s.status !== "running"} title="Thực hiện một bước cập nhật">
            +1 bước
          </LabButton>
          <LabButton onClick={() => dispatch({ type: "reset" })}>↺ Đặt lại</LabButton>
        </>
      }
      controls={
        <>
          <Segmented
            value={s.objId}
            onChange={(id) => dispatch({ type: "obj", id })}
            options={objectives.map((x) => ({ value: x.id, label: x.dim === 2 ? "2D" : x.label }))}
          />
          <div className="px-2 py-1 text-center">
            <Tex>{o.tex}</Tex>
            <p className="mt-1 text-[11.5px] leading-snug text-muted">{o.note}</p>
          </div>
          <Slider label="Learning rate" tex="\eta" tok="eta" log value={s.eta} min={0.001} max={1.2} format={(v) => v.toFixed(3)} onChange={(v) => dispatch({ type: "eta", v })} />
          {o.dim === 1 && (
            <Slider label="Khởi tạo" tex="\theta_0" tok="theta" value={s.start[0]} min={o.domain[0][0]} max={o.domain[0][1]} onChange={(v) => dispatch({ type: "start", v: [v] })} />
          )}
          <div className="px-2 py-1">
            <Toggle label={<>Momentum <Tex className="ml-1">{"\\gamma"}</Tex></>} checked={s.momentum} onChange={(v) => dispatch({ type: "momentum", v })} />
          </div>
          {s.momentum && (
            <div className="fade-in">
              <Slider label="Quán tính" tex="\gamma" tok="gamma" value={s.gamma} min={0} max={0.99} onChange={(v) => dispatch({ type: "gamma", v })} />
            </div>
          )}
        </>
      }
      stats={[
        { label: "Vòng lặp t", value: String(t), tok: "t" },
        { label: "θ hiện tại", value: vec(theta), tok: "theta", color: "var(--ink)" },
        { label: "J(θ)", value: fmt(J), tok: "J" },
        { label: "∇J(θ)", value: vec(g), tok: "grad", color: "var(--coral)" },
        { label: "Bước kế tiếp", value: vec(nextStep.map((x) => -x)), tok: "eta", color: "var(--accent)" },
      ]}
    >
      {o.dim === 1 ? (
        <Plot1D o={o} s={s} theta={theta} g={g} nextStep={nextStep} active={active} onPick={(x) => dispatch({ type: "start", v: [x] })} />
      ) : (
        <Plot2D o={o} s={s} theta={theta} nextStep={nextStep} active={active} onPick={(p) => dispatch({ type: "start", v: p })} />
      )}
    </LabShell>
  );
}

function Badge({ children, tone, shake }: { children: React.ReactNode; tone: "green" | "coral" | "ink"; shake?: boolean }) {
  const c = { green: "bg-green/10 text-green", coral: "bg-coral-soft text-coral", ink: "bg-paper-2 text-ink-2" }[tone];
  return <span className={`fade-in rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${c} ${shake ? "shake" : ""}`}>{children}</span>;
}

/* ---------------- 1D plot ---------------- */

const W = 640;
const H = 420;
const P = 30;

function scales1D(o: Objective) {
  const [x0, x1] = o.domain[0];
  const [y0, y1] = o.range!;
  return {
    sx: (x: number) => P + ((x - x0) / (x1 - x0)) * (W - 2 * P),
    sy: (y: number) => H - P - 18 - ((y - y0) / (y1 - y0)) * (H - 2 * P - 18),
  };
}

function curvePath(o: Objective) {
  const { sx, sy } = scales1D(o);
  const [x0, x1] = o.domain[0];
  const n = 320;
  let d = "";
  for (let i = 0; i <= n; i++) {
    const x = x0 + ((x1 - x0) * i) / n;
    d += `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(o.f([x])).toFixed(1)}`;
  }
  return d;
}

function Plot1D({
  o,
  s,
  theta,
  g,
  nextStep,
  active,
  onPick,
}: {
  o: Objective;
  s: State;
  theta: Vector;
  g: Vector;
  nextStep: Vector;
  active: string | null;
  onPick: (x: number) => void;
}) {
  const [x0, x1] = o.domain[0];
  const [y0, y1] = o.range!;
  const { sx, sy } = scales1D(o);
  const axisY = H - P;
  const curve = useMemo(() => curvePath(o), [o]);

  const x = theta[0];
  const inView = x >= x0 && x <= x1 && o.f([x]) <= y1 + 5;
  const cx = sx(clamp(x, x0, x1));
  const cy = sy(clamp(o.f([x]), y0, y1));
  const slope = g[0];
  // tangent of fixed visual length
  const dxT = 1.1 / Math.sqrt(1 + (slope * ((W - 2 * P) / (x1 - x0)) / ((H - 2 * P) / (y1 - y0))) ** 2);
  const nx = x - nextStep[0];

  const hiGrad = active === "grad";
  const hiEta = active === "eta" || active === "next" || active === "v" || active === "gamma";
  const hiTheta = active === "theta" || active === "t";

  const pick = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    onPick(clamp(x0 + ((px - P) / (W - 2 * P)) * (x1 - x0), x0, x1));
  };

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block w-full cursor-crosshair touch-none select-none" onPointerDown={pick}>
      <defs>
        <clipPath id="gd1-clip">
          <rect x={P} y={0} width={W - 2 * P} height={axisY} />
        </clipPath>
        <linearGradient id="gd1-fill" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0" stopColor="var(--accent)" stopOpacity="0.08" />
          <stop offset="1" stopColor="var(--accent)" stopOpacity="0" />
        </linearGradient>
      </defs>

      {/* axis */}
      <line x1={P} y1={axisY} x2={W - P} y2={axisY} stroke="var(--line)" strokeWidth={1.4} />
      {Array.from({ length: Math.floor(x1) - Math.ceil(x0) + 1 }, (_, i) => Math.ceil(x0) + i).map((v) => (
        <g key={v}>
          <line x1={sx(v)} y1={axisY - 3} x2={sx(v)} y2={axisY + 3} stroke="var(--muted)" strokeWidth={0.8} />
          <text x={sx(v)} y={axisY + 16} textAnchor="middle" className="fill-muted font-mono text-[10px]">{v}</text>
        </g>
      ))}
      <text x={W - P} y={axisY - 8} textAnchor="end" className="fill-muted font-mono text-[11px] italic">θ</text>

      <g clipPath="url(#gd1-clip)">
        <path d={`${curve} L${sx(x1)},${axisY} L${sx(x0)},${axisY} Z`} fill="url(#gd1-fill)" />
        <path key={o.id} d={curve} pathLength={1} fill="none" stroke="var(--ink)" strokeWidth={2} className="draw-path" />

        {/* trajectory */}
        {s.path.slice(0, -1).map((p, i) => {
          const q = s.path[i + 1];
          const age = (s.path.length - 1 - i) / s.path.length;
          return (
            <line
              key={`${s.run}-${i}`}
              x1={sx(p[0])}
              y1={sy(o.f(p))}
              x2={sx(q[0])}
              y2={sy(o.f(q))}
              stroke="var(--accent)"
              strokeWidth={1.4}
              strokeDasharray="4 3"
              opacity={0.25 + 0.6 * (1 - age)}
            />
          );
        })}
        {s.path.slice(0, -1).map((p, i) => (
          <circle key={`d${s.run}-${i}`} cx={sx(p[0])} cy={sy(o.f(p))} r={3} fill="var(--accent)" opacity={0.5} className="pop" />
        ))}

        {/* tangent = gradient */}
        {inView && (
          <line
            x1={sx(x - dxT)}
            y1={sy(o.f([x]) - slope * dxT)}
            x2={sx(x + dxT)}
            y2={sy(o.f([x]) + slope * dxT)}
            stroke="var(--coral)"
            strokeWidth={hiGrad ? 3.5 : 2}
            strokeLinecap="round"
            className="transition-[stroke-width] duration-300"
            style={{ transition: "all 0.35s var(--ease-out)" }}
          />
        )}
      </g>

      {/* drop line θ_t */}
      {inView && (
        <line
          x1={cx}
          y1={cy}
          x2={cx}
          y2={axisY}
          stroke="var(--ink)"
          strokeDasharray="2 4"
          strokeWidth={hiTheta ? 1.8 : 1}
          opacity={hiTheta ? 0.9 : 0.4}
          style={{ transition: "all 0.35s var(--ease-out)" }}
        />
      )}

      {/* step arrow on the θ axis: −η∇J */}
      {s.status === "running" && Math.abs(sx(nx) - cx) > 2 && (
        <g opacity={hiEta ? 1 : 0.75} style={{ transition: "opacity 0.3s" }}>
          <line x1={cx} y1={axisY - 10} x2={sx(clamp(nx, x0 - 0.4, x1 + 0.4))} y2={axisY - 10} stroke="var(--accent)" strokeWidth={hiEta ? 3 : 2} markerEnd="url(#arrow)" style={{ transition: "all 0.35s var(--ease-out)" }} />
        </g>
      )}
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="var(--accent)" />
        </marker>
      </defs>

      {/* ball */}
      <g style={{ transform: `translate(${cx}px, ${cy}px)`, transition: s.playing || s.path.length > 1 ? "transform 0.35s var(--ease-out)" : "none" }}>
        <circle r={hiTheta ? 14 : 11} fill="var(--accent)" opacity={0.15} className="transition-all duration-300" />
        <circle r={7} fill="var(--ink)" stroke="var(--surface)" strokeWidth={2.5} />
      </g>

      {!inView && (
        <text x={W / 2} y={40} textAnchor="middle" className="fill-coral text-[13px] font-semibold">
          θ đã bay ra khỏi khung nhìn: {fmt(x)}
        </text>
      )}
    </svg>
  );
}

/* ---------------- 2D contour plot ---------------- */

const W2 = 640;
const H2 = 384;

function Plot2D({
  o,
  s,
  theta,
  nextStep,
  active,
  onPick,
}: {
  o: Objective;
  s: State;
  theta: Vector;
  nextStep: Vector;
  active: string | null;
  onPick: (p: Vector) => void;
}) {
  const [[ax, bx], [ay, by]] = o.domain;
  const sx = (x: number) => ((x - ax) / (bx - ax)) * W2;
  const sy = (y: number) => H2 - ((y - ay) / (by - ay)) * H2;
  const k = W2 / (bx - ax);
  const levels = [0.25, 1, 2.25, 4, 6.25, 9, 12.25, 16, 20.25, 25];
  const hiGrad = active === "grad" || active === "eta" || active === "next" || active === "v" || active === "gamma";

  const pick = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W2;
    const py = ((e.clientY - r.top) / r.height) * H2;
    onPick([ax + (px / W2) * (bx - ax), ay + ((H2 - py) / H2) * (by - ay)]);
  };

  const [x, y] = theta;
  const cx = sx(clamp(x, ax, bx));
  const cy = sy(clamp(y, ay, by));
  const pts = s.path.map((p) => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");

  return (
    <svg viewBox={`0 0 ${W2} ${H2}`} className="block w-full cursor-crosshair touch-none select-none" onPointerDown={pick}>
      <defs>
        <marker id="arrow2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="var(--accent)" />
        </marker>
      </defs>
      {levels
        .slice()
        .reverse()
        .map((c, i) => (
          <ellipse
            key={c}
            cx={sx(0)}
            cy={sy(0)}
            rx={Math.sqrt(2 * c) * k}
            ry={Math.sqrt(c / 5) * k}
            fill="var(--accent)"
            fillOpacity={0.025 + i * 0.006}
            stroke="var(--accent)"
            strokeOpacity={0.25}
            strokeWidth={1}
          />
        ))}
      <line x1={0} y1={sy(0)} x2={W2} y2={sy(0)} stroke="var(--line)" />
      <line x1={sx(0)} y1={0} x2={sx(0)} y2={H2} stroke="var(--line)" />
      <circle cx={sx(0)} cy={sy(0)} r={4} fill="var(--green)" />
      <text x={sx(0) + 8} y={sy(0) - 8} className="fill-green font-mono text-[10px]">cực tiểu</text>

      <polyline key={s.run} points={pts} fill="none" stroke="var(--ink)" strokeWidth={1.6} strokeLinejoin="round" opacity={0.8} />
      {s.path.slice(0, -1).map((p, i) => (
        <circle key={`${s.run}-${i}`} cx={sx(p[0])} cy={sy(p[1])} r={2.6} fill="var(--ink)" opacity={0.55} className="pop" />
      ))}

      {s.status === "running" && (
        <line
          x1={cx}
          y1={cy}
          x2={sx(x - nextStep[0])}
          y2={sy(y - nextStep[1])}
          stroke="var(--accent)"
          strokeWidth={hiGrad ? 3.2 : 2}
          markerEnd="url(#arrow2)"
          style={{ transition: "all 0.25s var(--ease-out)" }}
        />
      )}

      <g style={{ transform: `translate(${cx}px, ${cy}px)`, transition: s.path.length > 1 ? "transform 0.22s var(--ease-out)" : "none" }}>
        <circle r={12} fill="var(--accent)" opacity={0.15} />
        <circle r={6.5} fill="var(--ink)" stroke="var(--surface)" strokeWidth={2.5} />
      </g>
    </svg>
  );
}
