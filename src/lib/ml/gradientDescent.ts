import type { Vector } from "./matrix";

/** A differentiable objective we can optimise in the lab. */
export type Objective = {
  id: string;
  label: string;
  tex: string;
  dim: 1 | 2;
  f: (t: Vector) => number;
  grad: (t: Vector) => Vector;
  /** Visible domain for each coordinate. */
  domain: [number, number][];
  /** Visible range of f (1D plots only). */
  range?: [number, number];
  defaultStart: Vector;
  defaultEta: number;
  note: string;
};

export const objectives: Objective[] = [
  {
    id: "book",
    label: "x² + 5sin(x)",
    tex: "f(x) = x^2 + 5\\sin(x)",
    dim: 1,
    f: ([x]) => x * x + 5 * Math.sin(x),
    grad: ([x]) => [2 * x + 5 * Math.cos(x)],
    domain: [[-6, 6]],
    range: [-6, 40],
    defaultStart: [5],
    defaultEta: 0.1,
    note: "Ví dụ kinh điển: một cực tiểu toàn cục gần x ≈ −1.11.",
  },
  {
    id: "two-valleys",
    label: "x⁴ − 3x² + x",
    tex: "f(x) = x^4 - 3x^2 + x",
    dim: 1,
    f: ([x]) => x ** 4 - 3 * x * x + x,
    grad: ([x]) => [4 * x ** 3 - 6 * x + 1],
    domain: [[-2.3, 2.3]],
    range: [-4.5, 8],
    defaultStart: [2],
    defaultEta: 0.02,
    note: "Hai thung lũng: điểm khởi tạo quyết định bạn rơi vào cực tiểu nào.",
  },
  {
    id: "narrow-valley",
    label: "Thung lũng hẹp (2D)",
    tex: "f(x, y) = \\tfrac{1}{2}x^2 + 5y^2",
    dim: 2,
    f: ([x, y]) => 0.5 * x * x + 5 * y * y,
    grad: ([x, y]) => [x, 10 * y],
    domain: [
      [-6, 6],
      [-3.6, 3.6],
    ],
    defaultStart: [-5.2, 2.6],
    defaultEta: 0.17,
    note: "Đường đồng mức dẹt: GD thường đi zig-zag, Momentum giúp đi thẳng hơn.",
  },
];

/** One vanilla GD update:  θ ← θ − η ∇J(θ) */
export function gdStep(theta: Vector, grad: Vector, eta: number): Vector {
  return theta.map((t, i) => t - eta * grad[i]);
}

/**
 * One Momentum update:
 *   v ← γ v + η ∇J(θ)
 *   θ ← θ − v
 */
export function momentumStep(
  theta: Vector,
  velocity: Vector,
  grad: Vector,
  eta: number,
  gamma: number,
): { theta: Vector; velocity: Vector } {
  const v = velocity.map((vi, i) => gamma * vi + eta * grad[i]);
  return { theta: theta.map((t, i) => t - v[i]), velocity: v };
}

export type GDStatus = "running" | "converged" | "diverged" | "max-iter";

export function statusOf(
  theta: Vector,
  grad: Vector,
  iter: number,
  opts: { tol?: number; bound?: number; maxIter?: number } = {},
): GDStatus {
  const { tol = 1e-3, bound = 1e3, maxIter = 400 } = opts;
  if (theta.some((t) => !Number.isFinite(t) || Math.abs(t) > bound)) return "diverged";
  const gn = Math.sqrt(grad.reduce((s, g) => s + g * g, 0));
  if (gn < tol) return "converged";
  if (iter >= maxIter) return "max-iter";
  return "running";
}

/** Run GD until it stops; returns the full trajectory. Handy for tests. */
export function runGD(
  obj: Objective,
  start: Vector,
  eta: number,
  opts: { gamma?: number; maxIter?: number } = {},
): { path: Vector[]; status: GDStatus } {
  const { gamma = 0, maxIter = 400 } = opts;
  let theta = start;
  let v: Vector = start.map(() => 0);
  const path = [theta];
  for (let i = 1; i <= maxIter; i++) {
    const g = obj.grad(theta);
    if (gamma > 0) {
      const r = momentumStep(theta, v, g, eta, gamma);
      theta = r.theta;
      v = r.velocity;
    } else {
      theta = gdStep(theta, g, eta);
    }
    path.push(theta);
    const s = statusOf(theta, obj.grad(theta), i, { maxIter });
    if (s !== "running") return { path, status: s };
  }
  return { path, status: "max-iter" };
}
