import type { Matrix, Vector } from "./matrix";
import { clamp, mulberry32 } from "../util";

/* ============================================================================
 * 1. Advanced 2D Optimizers: SGD, Momentum, Nesterov (NAG), Adam
 * ========================================================================== */

export type OptimizerKind = "sgd" | "momentum" | "nag" | "adam";

export type SurfaceId = "bowl" | "saddle" | "rosenbrock";

export type Surface2D = {
  id: SurfaceId;
  label: string;
  tex: string;
  domain: [[number, number], [number, number]];
  defaultStart: [number, number];
  defaultEta: number;
  target: [number, number];
  targetLabel: string;
  contours: number[];
  note: string;
  f: (p: Vector) => number;
  grad: (p: Vector) => Vector;
};

export const SURFACES_2D: Surface2D[] = [
  {
    id: "bowl",
    label: "Thung lũng hẹp",
    tex: "J(x, y) = 0.5x^2 + 6y^2",
    domain: [
      [-5.5, 5.5],
      [-3.4, 3.4],
    ],
    defaultStart: [-4.8, 2.7],
    defaultEta: 0.14,
    target: [0, 0],
    targetLabel: "Cực tiểu (0, 0)",
    contours: [0.3, 1, 2.4, 4.5, 7.5, 11.5, 16.5, 23, 31, 42],
    note: "Độ cong trục y gấp 12 lần trục x: SGD dội zig-zag, Momentum vọt lố nhẹ, còn NAG và Adam trượt mượt về đáy.",
    f: ([x, y]) => 0.5 * x * x + 6 * y * y,
    grad: ([x, y]) => [x, 12 * y],
  },
  {
    id: "saddle",
    label: "Điểm yên ngựa",
    tex: "J(x, y) = 0.4x^2 - 0.35y^2 + 0.08(x^4 + y^4)",
    domain: [
      [-3.2, 3.2],
      [-2.6, 2.6],
    ],
    defaultStart: [-2.7, 0.05],
    defaultEta: 0.12,
    target: [0, 1.479],
    targetLabel: "Đáy (0, ±1.48)",
    contours: [-0.34, -0.22, -0.1, -0.02, 0.02, 0.15, 0.45, 1.0, 2.0, 3.8, 6.5],
    note: "Gốc (0, 0) là điểm yên ngựa (lồi theo x, lõm theo y). Khởi tạo gần trục hoành khiến SGD khựng lại rất lâu, trong khi Adam phóng đại đạo hàm nhỏ theo y để thoát nhanh.",
    f: ([x, y]) => 0.4 * x * x - 0.35 * y * y + 0.08 * (x ** 4 + y ** 4),
    grad: ([x, y]) => [0.8 * x + 0.32 * x ** 3, -0.7 * y + 0.32 * y ** 3],
  },
  {
    id: "rosenbrock",
    label: "Khe cong Rosenbrock",
    tex: "J(x, y) = (1 - x)^2 + 5(y - x^2)^2",
    domain: [
      [-2.0, 2.0],
      [-0.8, 3.0],
    ],
    defaultStart: [-1.45, 2.1],
    defaultEta: 0.025,
    target: [1, 1],
    targetLabel: "Cực tiểu (1, 1)",
    contours: [0.06, 0.25, 0.7, 1.6, 3.2, 6, 11, 19, 32, 52],
    note: "Thung lũng cong parabol y = x² dẫn tới cực tiểu toàn cục (1, 1) có độ dốc đáy rất phẳng.",
    f: ([x, y]) => (1 - x) ** 2 + 5 * (y - x * x) ** 2,
    grad: ([x, y]) => [-2 * (1 - x) - 20 * x * (y - x * x), 10 * (y - x * x)],
  },
];

export function getSurface2D(id: SurfaceId): Surface2D {
  return SURFACES_2D.find((s) => s.id === id) ?? SURFACES_2D[0];
}

/** Vanilla SGD single step: θ ← θ − η ∇J(θ). */
export function sgdStep(theta: Vector, grad: Vector, eta: number): Vector {
  return theta.map((th, i) => th - eta * grad[i]);
}

/** Classical Momentum single step: v_t = γ v_{t-1} + η ∇J(θ), θ_{t+1} = θ_t − v_t. */
export function momentumOptimizerStep(
  theta: Vector,
  v: Vector,
  grad: Vector,
  eta: number,
  gamma = 0.9,
): { theta: Vector; v: Vector } {
  const nextV = v.map((vi, i) => gamma * vi + eta * grad[i]);
  const nextTheta = theta.map((th, i) => th - nextV[i]);
  return { theta: nextTheta, v: nextV };
}

/**
 * Nesterov Accelerated Gradient (NAG) single step:
 *   θ_look = θ − γ v_{t-1}
 *   v_t = γ v_{t-1} + η ∇J(θ_look)
 *   θ_{t+1} = θ − v_t
 */
export function nagStep(
  theta: Vector,
  v: Vector,
  gradFn: (p: Vector) => Vector,
  eta: number,
  gamma = 0.9,
): { theta: Vector; v: Vector; lookahead: Vector; gradLookahead: Vector } {
  const lookahead = theta.map((th, i) => th - gamma * v[i]);
  const gradLookahead = gradFn(lookahead);
  const nextV = v.map((vi, i) => gamma * vi + eta * gradLookahead[i]);
  const nextTheta = theta.map((th, i) => th - nextV[i]);
  return { theta: nextTheta, v: nextV, lookahead, gradLookahead };
}

export type AdamState = {
  theta: Vector;
  m: Vector;
  v: Vector;
  mHat: Vector;
  vHat: Vector;
  t: number;
};

export function createAdamState(start: Vector): AdamState {
  const zeros = start.map(() => 0);
  return {
    theta: [...start],
    m: [...zeros],
    v: [...zeros],
    mHat: [...zeros],
    vHat: [...zeros],
    t: 0,
  };
}

/**
 * Adam single step with exact first & second moment bias correction:
 *   m_t = β₁ m_{t-1} + (1 − β₁) g_t
 *   v_t = β₂ v_{t-1} + (1 − β₂) g_t²
 *   m̂_t = m_t / (1 − β₁^t),  v̂_t = v_t / (1 − β₂^t)
 *   θ_t = θ_{t-1} − η m̂_t / (√v̂_t + ε)
 */
export function adamStep(
  state: AdamState,
  grad: Vector,
  eta: number,
  beta1 = 0.9,
  beta2 = 0.999,
  eps = 1e-8,
): AdamState {
  const t = state.t + 1;
  const b1Corr = 1 - Math.pow(beta1, t);
  const b2Corr = 1 - Math.pow(beta2, t);

  const m = state.m.map((mi, i) => beta1 * mi + (1 - beta1) * grad[i]);
  const v = state.v.map((vi, i) => beta2 * vi + (1 - beta2) * grad[i] * grad[i]);
  const mHat = m.map((mi) => mi / b1Corr);
  const vHat = v.map((vi) => vi / b2Corr);
  const theta = state.theta.map((th, i) => th - (eta * mHat[i]) / (Math.sqrt(vHat[i]) + eps));

  return { theta, m, v, mHat, vHat, t };
}

export type OptimizerHyperparams = {
  eta: number;
  gamma?: number;
  beta1?: number;
  beta2?: number;
  eps?: number;
  bound?: number;
};

export type SingleRacerState = {
  kind: OptimizerKind;
  path: Vector[];
  v: Vector;
  adam: AdamState;
  diverged: boolean;
};

export function initRacerState(kind: OptimizerKind, start: Vector): SingleRacerState {
  return {
    kind,
    path: [[...start]],
    v: start.map(() => 0),
    adam: createAdamState(start),
    diverged: false,
  };
}

export function stepRacerState(
  racer: SingleRacerState,
  surface: Surface2D,
  params: OptimizerHyperparams,
): SingleRacerState {
  if (racer.diverged) return racer;
  const { eta, gamma = 0.88, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, bound = 40 } = params;
  const cur = racer.path[racer.path.length - 1];

  let nextTheta: Vector;
  let nextV = racer.v;
  let nextAdam = racer.adam;

  if (racer.kind === "sgd") {
    nextTheta = sgdStep(cur, surface.grad(cur), eta);
  } else if (racer.kind === "momentum") {
    const res = momentumOptimizerStep(cur, racer.v, surface.grad(cur), eta, gamma);
    nextTheta = res.theta;
    nextV = res.v;
  } else if (racer.kind === "nag") {
    const res = nagStep(cur, racer.v, surface.grad, eta, gamma);
    nextTheta = res.theta;
    nextV = res.v;
  } else {
    // Scale Adam lr slightly gently only if needed? No — use exact `eta` so formulas match 1-to-1!
    nextAdam = adamStep(racer.adam, surface.grad(cur), eta, beta1, beta2, eps);
    nextTheta = nextAdam.theta;
  }

  const invalid = nextTheta.some((c) => !Number.isFinite(c) || Math.abs(c) > bound);
  if (invalid) {
    return { ...racer, diverged: true };
  }

  return {
    kind: racer.kind,
    path: [...racer.path, nextTheta],
    v: nextV,
    adam: nextAdam,
    diverged: false,
  };
}

export function runOptimizerTrajectory(
  surface: Surface2D,
  kind: OptimizerKind,
  start: Vector,
  steps: number,
  params: OptimizerHyperparams,
): SingleRacerState {
  let state = initRacerState(kind, start);
  for (let i = 0; i < steps; i++) {
    state = stepRacerState(state, surface, params);
    if (state.diverged) break;
  }
  return state;
}

export const momentumStep = momentumOptimizerStep;

/* ============================================================================
 * 2. Perceptron Learning Algorithm (PLA)
 * ========================================================================== */


export type PlaPoint = {
  x1: number;
  x2: number;
  y: 1 | -1;
};

/** Score s = w₀ + w₁ x₁ + w₂ x₂ for augmented x̄ = [1, x₁, x₂]ᵀ. */
export function plaScore(w: Vector, x1: number, x2: number): number {
  return w[0] + w[1] * x1 + w[2] * x2;
}

/** Sign prediction sgn(wᵀ x̄) ∈ {−1, +1} (convention sgn(0) = +1 for display). */
export function plaPredict(w: Vector, x1: number, x2: number): 1 | -1 {
  return plaScore(w, x1, x2) >= 0 ? 1 : -1;
}

/**
 * Find indices of all misclassified points M = { i : y_i (wᵀ x̄_i) ≤ 0 }.
 * Using ≤ 0 ensures w = [0, 0, 0]ᵀ still detects misclassified samples to start learning.
 */
export function findMisclassified(points: PlaPoint[], w: Vector): number[] {
  const out: number[] = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (p.y * plaScore(w, p.x1, p.x2) <= 0) {
      out.push(i);
    }
  }
  return out;
}

/** Perceptron criterion L(w) = ∑_{i ∈ M} (−y_i wᵀ x̄_i) ≥ 0. */
export function perceptronLoss(points: PlaPoint[], w: Vector): number {
  let loss = 0;
  for (const p of points) {
    const margin = p.y * plaScore(w, p.x1, p.x2);
    if (margin <= 0) {
      loss += -margin;
    }
  }
  return loss;
}

/**
 * Single PLA update step:
 * Picks the first misclassified point starting at `cursor` (cyclically) and updates
 *   w ← w + y_i [1, x_{i1}, x_{i2}]ᵀ
 */
export function plaStep(
  points: PlaPoint[],
  w: Vector,
  cursor = 0,
): {
  w: Vector;
  updatedIndex: number | null;
  nextCursor: number;
  misclassifiedAfter: number[];
} {
  const n = points.length;
  if (n === 0) {
    return { w: [...w], updatedIndex: null, nextCursor: 0, misclassifiedAfter: [] };
  }
  for (let offset = 0; offset < n; offset++) {
    const idx = (cursor + offset) % n;
    const p = points[idx];
    if (p.y * plaScore(w, p.x1, p.x2) <= 0) {
      const nextW = [w[0] + p.y, w[1] + p.y * p.x1, w[2] + p.y * p.x2];
      return {
        w: nextW,
        updatedIndex: idx,
        nextCursor: (idx + 1) % n,
        misclassifiedAfter: findMisclassified(points, nextW),
      };
    }
  }
  return {
    w: [...w],
    updatedIndex: null,
    nextCursor: cursor % n,
    misclassifiedAfter: [],
  };
}

export function makePlaDataset(seed = 11, countPerClass = 9): PlaPoint[] {
  const rand = mulberry32(seed);
  const pts: PlaPoint[] = [];
  // Random separating direction so each "Dữ liệu mới" gives a fresh separable cloud
  const angle = (rand() - 0.5) * 1.8;
  const nx = Math.cos(angle);
  const ny = Math.sin(angle);
  const offset = (rand() - 0.5) * 0.5;

  let guard = 0;
  let pos = 0;
  let neg = 0;
  while ((pos < countPerClass || neg < countPerClass) && guard < 400) {
    guard++;
    const x1 = (rand() * 2 - 1) * 2.6;
    const x2 = (rand() * 2 - 1) * 2.2;
    const margin = nx * x1 + ny * x2 + offset;
    if (margin > 0.35 && pos < countPerClass) {
      pts.push({ x1: Number(x1.toFixed(2)), x2: Number(x2.toFixed(2)), y: 1 });
      pos++;
    } else if (margin < -0.35 && neg < countPerClass) {
      pts.push({ x1: Number(x1.toFixed(2)), x2: Number(x2.toFixed(2)), y: -1 });
      neg++;
    }
  }
  return pts;
}

/* ============================================================================
 * 3. Sigmoid, Binary Cross-Entropy & Logistic Regression
 * ========================================================================== */

/** Numerically stable logistic sigmoid σ(s) = 1 / (1 + e^{−s}). */
export function sigmoid(s: number): number {
  if (s >= 0) {
    const ez = Math.exp(-s);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(s);
  return ez / (1 + ez);
}

/** Derivative σ'(s) = σ(s)(1 − σ(s)). */
export function sigmoidDerivative(s: number): number {
  const z = sigmoid(s);
  return z * (1 - z);
}

/** Binary Cross-Entropy loss: −(1/N) ∑ [y_i ln z_i + (1 − y_i) ln(1 − z_i)]. */
export function binaryCrossEntropy(yTrue: number[], probs: number[], eps = 1e-12): number {
  const n = yTrue.length;
  if (n === 0) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const z = clamp(probs[i], eps, 1 - eps);
    const y = yTrue[i];
    sum += -(y * Math.log(z) + (1 - y) * Math.log(1 - z));
  }
  return sum / n;
}

export const bceLoss = binaryCrossEntropy;

/** Predict probabilities z_i = σ(w₀ + ∑_j w_j x_{ij}) for feature rows X. */
export function logisticPredictProbs(X: Matrix, w: Vector): number[] {
  return X.map((row) => {
    let s = w[0];
    for (let j = 0; j < row.length; j++) s += w[j + 1] * row[j];
    return sigmoid(s);
  });
}

/**
 * One full-batch Gradient Descent step for Logistic Regression:
 *   g = (1/N) X̄ᵀ (z − y) + λ [0, w₁, …]ᵀ
 *   w ← w − η g
 */
export function logisticRegressionStep(
  X: Matrix,
  y: number[],
  w: Vector,
  eta: number,
  l2 = 0,
): { w: Vector; grad: Vector; loss: number; probs: number[] } {
  const n = X.length;
  const d = w.length;
  const probs = logisticPredictProbs(X, w);
  const grad = new Array<number>(d).fill(0);

  for (let i = 0; i < n; i++) {
    const diff = probs[i] - y[i];
    grad[0] += diff;
    for (let j = 0; j < X[i].length; j++) {
      grad[j + 1] += diff * X[i][j];
    }
  }
  for (let k = 0; k < d; k++) {
    grad[k] = grad[k] / Math.max(n, 1) + (k > 0 ? l2 * w[k] : 0);
  }

  const nextW = w.map((wk, k) => wk - eta * grad[k]);
  const nextProbs = logisticPredictProbs(X, nextW);
  const loss = binaryCrossEntropy(y, nextProbs);
  return { w: nextW, grad, loss, probs: nextProbs };
}

export type Logistic1DSample = { x: number; y: 0 | 1 };
export type Logistic2DSample = { x1: number; x2: number; y: 0 | 1 };

/** Classic study-hours → pass/fail dataset from Machine Learning cơ bản Bài 10. */
export const STUDY_HOURS_1D: Logistic1DSample[] = [
  { x: 0.5, y: 0 },
  { x: 0.75, y: 0 },
  { x: 1.0, y: 0 },
  { x: 1.25, y: 0 },
  { x: 1.5, y: 0 },
  { x: 1.75, y: 0 },
  { x: 1.75, y: 1 },
  { x: 2.0, y: 0 },
  { x: 2.25, y: 1 },
  { x: 2.5, y: 0 },
  { x: 2.75, y: 1 },
  { x: 3.0, y: 0 },
  { x: 3.25, y: 1 },
  { x: 3.5, y: 0 },
  { x: 4.0, y: 1 },
  { x: 4.25, y: 1 },
  { x: 4.5, y: 1 },
  { x: 4.75, y: 1 },
  { x: 5.0, y: 1 },
  { x: 5.5, y: 1 },
];

export function makeLogistic2DDataset(seed = 23, perClass = 18): Logistic2DSample[] {
  const rand = mulberry32(seed);
  const gauss = () => {
    const u = Math.max(rand(), 1e-7);
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const out: Logistic2DSample[] = [];
  for (let i = 0; i < perClass; i++) {
    out.push({
      x1: Number(clamp(-1.05 + 0.72 * gauss(), -2.8, 2.8).toFixed(2)),
      x2: Number(clamp(-0.75 + 0.72 * gauss(), -2.4, 2.4).toFixed(2)),
      y: 0,
    });
    out.push({
      x1: Number(clamp(1.05 + 0.72 * gauss(), -2.8, 2.8).toFixed(2)),
      x2: Number(clamp(0.75 + 0.72 * gauss(), -2.4, 2.4).toFixed(2)),
      y: 1,
    });
  }
  return out;
}

/* ============================================================================
 * 4. Numerically Stable Softmax & Multi-class Softmax Regression
 * ========================================================================== */

/**
 * Numerically stable Softmax with temperature τ > 0:
 *   c = max_j z_j
 *   a_i = exp((z_i − c) / τ) / ∑_j exp((z_j − c) / τ)
 */
export function softmax(z: Vector, tau = 1): Vector {
  if (z.length === 0) return [];
  const t = Math.max(tau, 1e-6);
  let maxZ = -Infinity;
  for (let i = 0; i < z.length; i++) {
    if (z[i] > maxZ) maxZ = z[i];
  }
  const exps = z.map((zi) => Math.exp((zi - maxZ) / t));
  let sum = 0;
  for (let i = 0; i < exps.length; i++) sum += exps[i];
  return exps.map((e) => e / sum);
}

/** Single-sample categorical cross-entropy −ln(p_{target}). */
export function categoricalCrossEntropy(probs: Vector, targetClass: number, eps = 1e-12): number {
  const p = clamp(probs[targetClass] ?? eps, eps, 1);
  return -Math.log(p);
}

/**
 * Predict class probabilities for Softmax Regression.
 * W has shape (d + 1) × C where row 0 is the bias row bᵀ.
 */
export function softmaxPredictProbs(X: Matrix, W: Matrix, tau = 1): Matrix {
  const numClasses = W[0]?.length ?? 0;
  return X.map((row) => {
    const logits = new Array<number>(numClasses).fill(0);
    for (let c = 0; c < numClasses; c++) {
      let z = W[0][c];
      for (let j = 0; j < row.length; j++) {
        z += W[j + 1][c] * row[j];
      }
      logits[c] = z;
    }
    return softmax(logits, tau);
  });
}

export function softmaxLoss(X: Matrix, y: number[], W: Matrix, l2 = 0): number {
  const n = X.length;
  if (n === 0) return 0;
  const probs = softmaxPredictProbs(X, W, 1);
  let ce = 0;
  for (let i = 0; i < n; i++) {
    ce += categoricalCrossEntropy(probs[i], y[i]);
  }
  let reg = 0;
  for (let r = 1; r < W.length; r++) {
    for (let c = 0; c < W[r].length; c++) {
      reg += W[r][c] * W[r][c];
    }
  }
  return ce / n + 0.5 * l2 * reg;
}

/**
 * Full-batch gradient step for Softmax Regression:
 *   ∇_W J = (1/N) X̄ (A − Y)ᵀ + λ W_no_bias
 */
export function softmaxRegressionStep(
  X: Matrix,
  y: number[],
  W: Matrix,
  eta: number,
  l2 = 0,
): { W: Matrix; gradW: Matrix; loss: number; probs: Matrix } {
  const n = X.length;
  const rows = W.length;
  const cols = W[0]?.length ?? 0;
  const curProbs = softmaxPredictProbs(X, W, 1);

  const gradW: Matrix = Array.from({ length: rows }, () => new Array<number>(cols).fill(0));

  for (let i = 0; i < n; i++) {
    for (let c = 0; c < cols; c++) {
      const diff = curProbs[i][c] - (y[i] === c ? 1 : 0);
      gradW[0][c] += diff;
      for (let j = 0; j < X[i].length; j++) {
        gradW[j + 1][c] += X[i][j] * diff;
      }
    }
  }

  const nextW: Matrix = Array.from({ length: rows }, (_, r) =>
    Array.from({ length: cols }, (__, c) => {
      gradW[r][c] = gradW[r][c] / Math.max(n, 1) + (r > 0 ? l2 * W[r][c] : 0);
      return W[r][c] - eta * gradW[r][c];
    }),
  );

  const probs = softmaxPredictProbs(X, nextW, 1);
  const loss = softmaxLoss(X, y, nextW, l2);
  return { W: nextW, gradW, loss, probs };
}

export type Softmax2DSample = { x1: number; x2: number; y: 0 | 1 | 2 };

export function makeSoftmax3ClassDataset(seed = 37, perClass = 16): Softmax2DSample[] {
  const rand = mulberry32(seed);
  const gauss = () => {
    const u = Math.max(rand(), 1e-7);
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const centers: [number, number][] = [
    [-1.25, -0.85],
    [1.3, -0.75],
    [0.0, 1.25],
  ];
  const samples: Softmax2DSample[] = [];
  centers.forEach(([cx, cy], cls) => {
    for (let i = 0; i < perClass; i++) {
      samples.push({
        x1: Number(clamp(cx + 0.52 * gauss(), -2.8, 2.8).toFixed(2)),
        x2: Number(clamp(cy + 0.52 * gauss(), -2.3, 2.3).toFixed(2)),
        y: cls as 0 | 1 | 2,
      });
    }
  });
  return samples;
}

/* ============================================================================
 * 5. Tiny 2-Layer MLP (2 → H → 1) Forward Pass & Exact Backpropagation
 * ========================================================================== */

export type MlpActivation = "tanh" | "relu";
export type MlpDatasetKind = "xor" | "circles" | "moons";

export type MlpParams = {
  /** Shape 2 × H: W1[inputIdx][hiddenIdx]. */
  W1: Matrix;
  /** Shape H: bias of hidden units. */
  b1: Vector;
  /** Shape H: weights from hidden units to scalar output. */
  w2: Vector;
  /** Scalar bias of output unit. */
  b2: number;
  activation: MlpActivation;
};

export type MlpForwardCache = {
  x: [number, number];
  z1: Vector;
  a1: Vector;
  z2: number;
  yHat: number;
};

export type MlpGradients = {
  dW1: Matrix;
  db1: Vector;
  dw2: Vector;
  db2: number;
};

export function initMlp(
  hiddenSize: number,
  activation: MlpActivation = "tanh",
  seed = 101,
): MlpParams {
  const rand = mulberry32(seed);
  const normal = () => {
    const u = Math.max(rand(), 1e-7);
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const scale1 = activation === "relu" ? Math.sqrt(2 / 2) : Math.sqrt(1 / 2) * 1.35;
  const scale2 = Math.sqrt(1 / Math.max(hiddenSize, 1)) * 1.2;

  const W1: Matrix = [
    Array.from({ length: hiddenSize }, () => normal() * scale1),
    Array.from({ length: hiddenSize }, () => normal() * scale1),
  ];
  const b1: Vector = Array.from(
    { length: hiddenSize },
    (_, j) => (activation === "relu" ? 0.15 : 0) + (j % 2 === 0 ? 0.08 : -0.08),
  );
  const w2: Vector = Array.from({ length: hiddenSize }, () => normal() * scale2);
  const b2 = 0;

  return { W1, b1, w2, b2, activation };
}

/** Single-sample forward pass: 2 → H (tanh | relu) → 1 (sigmoid). */
export function mlpForward(net: MlpParams, x: [number, number]): MlpForwardCache {
  const H = net.b1.length;
  const z1 = new Array<number>(H);
  const a1 = new Array<number>(H);

  for (let j = 0; j < H; j++) {
    const z = net.W1[0][j] * x[0] + net.W1[1][j] * x[1] + net.b1[j];
    z1[j] = z;
    a1[j] = net.activation === "tanh" ? Math.tanh(z) : z > 0 ? z : 0;
  }

  let z2 = net.b2;
  for (let j = 0; j < H; j++) {
    z2 += net.w2[j] * a1[j];
  }
  const yHat = sigmoid(z2);

  return { x, z1, a1, z2, yHat };
}

/** Convenience probability predictor for contour/grid rendering. */
export function mlpPredictProb(net: MlpParams, x1: number, x2: number): number {
  return mlpForward(net, [x1, x2]).yHat;
}

export type MlpSample = { x1: number; x2: number; y: 0 | 1 };

/**
 * Exact backpropagation gradients and BCE loss over a dataset of (x1, x2, y):
 *   e⁽²⁾ = ŷ − y
 *   ∂J/∂w₂ = (1/N) ∑ e⁽²⁾ a⁽¹⁾ + λ w₂,  ∂J/∂b₂ = (1/N) ∑ e⁽²⁾
 *   e⁽¹⁾ = (w₂ · e⁽²⁾) ⊙ f'(z⁽¹⁾)
 *   ∂J/∂W₁ = (1/N) ∑ x (e⁽¹⁾)ᵀ + λ W₁,  ∂J/∂b₁ = (1/N) ∑ e⁽¹⁾
 */
export function mlpBackprop(
  net: MlpParams,
  samples: MlpSample[],
  l2 = 1e-4,
): { grads: MlpGradients; loss: number; accuracy: number; meanAbsE1: number; meanAbsE2: number } {
  const n = samples.length;
  const H = net.b1.length;

  const dW1: Matrix = [new Array<number>(H).fill(0), new Array<number>(H).fill(0)];
  const db1 = new Array<number>(H).fill(0);
  const dw2 = new Array<number>(H).fill(0);
  let db2 = 0;

  if (n === 0) {
    return {
      grads: { dW1, db1, dw2, db2 },
      loss: 0,
      accuracy: 1,
      meanAbsE1: 0,
      meanAbsE2: 0,
    };
  }

  let ceSum = 0;
  let correct = 0;
  let sumAbsE1 = 0;
  let sumAbsE2 = 0;

  for (let i = 0; i < n; i++) {
    const s = samples[i];
    const cache = mlpForward(net, [s.x1, s.x2]);
    const p = clamp(cache.yHat, 1e-12, 1 - 1e-12);
    ceSum += -(s.y * Math.log(p) + (1 - s.y) * Math.log(1 - p));
    if ((cache.yHat >= 0.5 ? 1 : 0) === s.y) correct++;

    const e2 = cache.yHat - s.y;
    sumAbsE2 += Math.abs(e2);
    db2 += e2;

    for (let j = 0; j < H; j++) {
      dw2[j] += e2 * cache.a1[j];

      const df =
        net.activation === "tanh"
          ? 1 - cache.a1[j] * cache.a1[j]
          : cache.z1[j] > 0
            ? 1
            : 0;
      const e1j = net.w2[j] * e2 * df;
      sumAbsE1 += Math.abs(e1j);

      dW1[0][j] += s.x1 * e1j;
      dW1[1][j] += s.x2 * e1j;
      db1[j] += e1j;
    }
  }

  let regSum = 0;
  for (let j = 0; j < H; j++) {
    regSum += net.W1[0][j] ** 2 + net.W1[1][j] ** 2 + net.w2[j] ** 2;
    dW1[0][j] = dW1[0][j] / n + l2 * net.W1[0][j];
    dW1[1][j] = dW1[1][j] / n + l2 * net.W1[1][j];
    db1[j] /= n;
    dw2[j] = dw2[j] / n + l2 * net.w2[j];
  }
  db2 /= n;

  return {
    grads: { dW1, db1, dw2, db2 },
    loss: ceSum / n + 0.5 * l2 * regSum,
    accuracy: correct / n,
    meanAbsE1: sumAbsE1 / (n * Math.max(H, 1)),
    meanAbsE2: sumAbsE2 / n,
  };
}

/** Perform `steps` backpropagation weight updates and return the updated network + metrics. */
export function mlpTrainSteps(
  net: MlpParams,
  samples: MlpSample[],
  eta: number,
  steps = 1,
  l2 = 1e-4,
): {
  net: MlpParams;
  loss: number;
  accuracy: number;
  grads: MlpGradients;
  meanAbsE1: number;
  meanAbsE2: number;
} {
  let cur: MlpParams = {
    W1: [net.W1[0].slice(), net.W1[1].slice()],
    b1: net.b1.slice(),
    w2: net.w2.slice(),
    b2: net.b2,
    activation: net.activation,
  };

  let last = mlpBackprop(cur, samples, l2);
  for (let step = 0; step < steps; step++) {
    const bp = step === 0 ? last : mlpBackprop(cur, samples, l2);
    const H = cur.b1.length;
    const W1: Matrix = [new Array<number>(H), new Array<number>(H)];
    const b1 = new Array<number>(H);
    const w2 = new Array<number>(H);

    for (let j = 0; j < H; j++) {
      W1[0][j] = cur.W1[0][j] - eta * bp.grads.dW1[0][j];
      W1[1][j] = cur.W1[1][j] - eta * bp.grads.dW1[1][j];
      b1[j] = cur.b1[j] - eta * bp.grads.db1[j];
      w2[j] = cur.w2[j] - eta * bp.grads.dw2[j];
    }
    cur = {
      W1,
      b1,
      w2,
      b2: cur.b2 - eta * bp.grads.db2,
      activation: cur.activation,
    };
    last = bp;
  }

  const evalAfter = mlpBackprop(cur, samples, l2);
  return {
    net: cur,
    loss: evalAfter.loss,
    accuracy: evalAfter.accuracy,
    grads: evalAfter.grads,
    meanAbsE1: evalAfter.meanAbsE1,
    meanAbsE2: evalAfter.meanAbsE2,
  };
}

/** Deterministic 2D non-linear binary classification datasets in [-2, 2]². */
export function makeMlpDataset(kind: MlpDatasetKind, seed = 53, total = 88): MlpSample[] {
  const rand = mulberry32(seed);
  const gauss = () => {
    const u = Math.max(rand(), 1e-7);
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };

  const out: MlpSample[] = [];
  if (kind === "xor") {
    const quadrants: [number, number, 0 | 1][] = [
      [-1.0, -1.0, 0],
      [1.0, 1.0, 0],
      [-1.0, 1.0, 1],
      [1.0, -1.0, 1],
    ];
    const perQ = Math.floor(total / 4);
    for (const [qx, qy, label] of quadrants) {
      for (let i = 0; i < perQ; i++) {
        out.push({
          x1: Number(clamp(qx + 0.34 * gauss(), -1.9, 1.9).toFixed(3)),
          x2: Number(clamp(qy + 0.34 * gauss(), -1.9, 1.9).toFixed(3)),
          y: label,
        });
      }
    }
  } else if (kind === "circles") {
    const half = Math.floor(total / 2);
    for (let i = 0; i < half; i++) {
      const a0 = (2 * Math.PI * i) / half + 0.15 * gauss();
      const r0 = 0.52 + 0.14 * gauss();
      out.push({
        x1: Number(clamp(r0 * Math.cos(a0), -1.9, 1.9).toFixed(3)),
        x2: Number(clamp(r0 * Math.sin(a0), -1.9, 1.9).toFixed(3)),
        y: 1,
      });

      const a1 = (2 * Math.PI * i) / half + 0.12 * gauss();
      const r1 = 1.42 + 0.16 * gauss();
      out.push({
        x1: Number(clamp(r1 * Math.cos(a1), -1.95, 1.95).toFixed(3)),
        x2: Number(clamp(r1 * Math.sin(a1), -1.95, 1.95).toFixed(3)),
        y: 0,
      });
    }
  } else {
    // Two moons scaled cleanly to [-1.9, 1.9]²
    const half = Math.floor(total / 2);
    for (let i = 0; i < half; i++) {
      const t0 = (Math.PI * i) / Math.max(half - 1, 1);
      const xUpper = Math.cos(t0) - 0.5;
      const yUpper = Math.sin(t0) - 0.18;
      out.push({
        x1: Number(clamp(xUpper * 1.15 + 0.13 * gauss(), -1.95, 1.95).toFixed(3)),
        x2: Number(clamp(yUpper * 1.25 + 0.13 * gauss(), -1.95, 1.95).toFixed(3)),
        y: 0,
      });

      const t1 = (Math.PI * i) / Math.max(half - 1, 1);
      const xLower = 1 - Math.cos(t1) - 0.5;
      const yLower = 0.35 - Math.sin(t1);
      out.push({
        x1: Number(clamp(xLower * 1.15 + 0.13 * gauss(), -1.95, 1.95).toFixed(3)),
        x2: Number(clamp(yLower * 1.25 + 0.13 * gauss(), -1.95, 1.95).toFixed(3)),
        y: 1,
      });
    }
  }
  return out;
}
