/**
 * Pure math utilities for Group G1 (Phần I: Kiến thức toán cơ bản)
 * - Ch 1: Đại số tuyến tính (2x2 matrices, Lp norms, eigenvalues/eigenvectors)
 * - Ch 2: Giải tích ma trận (2D quadratic form, analytical & central-diff gradients)
 * - Ch 3: Xác suất (Bayes posterior, joint breakdown, Monte Carlo running means, 2D covariance)
 * - Ch 4: MLE & MAP (Lanczos log-gamma, Beta-Binomial PDF, Bernoulli MLE & MAP)
 */

export type Vec2 = [number, number];
export type Mat2 = [[number, number], [number, number]];

/* ========================================================================== */
/* 1. Linear Algebra (2x2 Matrices, Norms, Eigenvalues & Definiteness)        */
/* ========================================================================== */

export function mat2Mul(
  A: ReadonlyArray<ReadonlyArray<number>>,
  B: ReadonlyArray<ReadonlyArray<number>>,
): Mat2 {
  const a00 = A[0][0];
  const a01 = A[0][1];
  const a10 = A[1][0];
  const a11 = A[1][1];
  const b00 = B[0][0];
  const b01 = B[0][1];
  const b10 = B[1][0];
  const b11 = B[1][1];
  return [
    [a00 * b00 + a01 * b10, a00 * b01 + a01 * b11],
    [a10 * b00 + a11 * b10, a10 * b01 + a11 * b11],
  ];
}

export function mat2Vec(
  A: ReadonlyArray<ReadonlyArray<number>>,
  x: ReadonlyArray<number>,
): Vec2 {
  return [
    A[0][0] * x[0] + A[0][1] * x[1],
    A[1][0] * x[0] + A[1][1] * x[1],
  ];
}

export function det2(A: ReadonlyArray<ReadonlyArray<number>>): number {
  return A[0][0] * A[1][1] - A[0][1] * A[1][0];
}

export function trace2(A: ReadonlyArray<ReadonlyArray<number>>): number {
  return A[0][0] + A[1][1];
}

export function normL1(v: ReadonlyArray<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += Math.abs(v[i]);
  return s;
}

export function normL2(v: ReadonlyArray<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
}

export function normLInf(v: ReadonlyArray<number>): number {
  let m = 0;
  for (let i = 0; i < v.length; i++) {
    const a = Math.abs(v[i]);
    if (a > m) m = a;
  }
  return m;
}

export function lpNorm(v: ReadonlyArray<number>, p: 1 | 2 | "inf"): number {
  if (p === 1) return normL1(v);
  if (p === 2) return normL2(v);
  return normLInf(v);
}

export type EigenPair2 = {
  value: number;
  vector: Vec2;
};

export type Eigen2Result = {
  real: boolean;
  discriminant: number;
  values: [number, number] | null;
  vectors: Vec2[];
  pairs: EigenPair2[];
};

function canonicalUnitVec2(vx: number, vy: number): Vec2 {
  const len = Math.hypot(vx, vy);
  if (len < 1e-12) return [1, 0];
  let ux = vx / len;
  let uy = vy / len;
  if (ux < -1e-9 || (Math.abs(ux) <= 1e-9 && uy < 0)) {
    ux = -ux;
    uy = -uy;
  }
  return [ux, uy];
}

function eigenvectorFor2x2(
  a: number,
  b: number,
  c: number,
  d: number,
  lambda: number,
): Vec2 {
  // Solve (A - lambda I) v = 0 using whichever row has larger norm for stability.
  const r1x = a - lambda;
  const r1y = b;
  const r2x = c;
  const r2y = d - lambda;
  const n1 = r1x * r1x + r1y * r1y;
  const n2 = r2x * r2x + r2y * r2y;
  if (n1 >= n2) {
    return canonicalUnitVec2(-r1y, r1x);
  }
  return canonicalUnitVec2(-r2y, r2x);
}

/**
 * Computes real eigenvalues and unit eigenvectors of a 2x2 matrix.
 * Characteristic equation: λ² - tr(A)λ + det(A) = 0.
 */
export function eigen2(A: ReadonlyArray<ReadonlyArray<number>>, eps = 1e-9): Eigen2Result {
  const a = A[0][0];
  const b = A[0][1];
  const c = A[1][0];
  const d = A[1][1];
  const tr = a + d;
  // Use (a - d)^2 + 4bc to avoid catastrophic cancellation in tr^2 - 4*det.
  const disc = (a - d) * (a - d) + 4 * b * c;

  if (disc < -eps) {
    return { real: false, discriminant: disc, values: null, vectors: [], pairs: [] };
  }

  const root = Math.sqrt(Math.max(0, disc));
  const l1 = 0.5 * (tr + root);
  const l2 = 0.5 * (tr - root);

  // Repeated eigenvalue case: either scalar multiple of I (2D eigenspace) or defective shear (1D eigenspace).
  if (Math.abs(l1 - l2) <= eps) {
    const lam = 0.5 * tr;
    const offNorm = Math.hypot(a - lam, b, c, d - lam);
    if (offNorm <= eps) {
      const v1: Vec2 = [1, 0];
      const v2: Vec2 = [0, 1];
      return {
        real: true,
        discriminant: disc,
        values: [lam, lam],
        vectors: [v1, v2],
        pairs: [
          { value: lam, vector: v1 },
          { value: lam, vector: v2 },
        ],
      };
    }
    const v1 = eigenvectorFor2x2(a, b, c, d, lam);
    return {
      real: true,
      discriminant: disc,
      values: [lam, lam],
      vectors: [v1],
      pairs: [{ value: lam, vector: v1 }],
    };
  }

  const v1 = eigenvectorFor2x2(a, b, c, d, l1);
  const v2 = eigenvectorFor2x2(a, b, c, d, l2);
  return {
    real: true,
    discriminant: disc,
    values: [l1, l2],
    vectors: [v1, v2],
    pairs: [
      { value: l1, vector: v1 },
      { value: l2, vector: v2 },
    ],
  };
}

export type Definiteness = "PD" | "PSD" | "ND" | "NSD" | "indefinite";

/**
 * Classifies quadratic form x^T A x via eigenvalues of its symmetric part (A + A^T)/2.
 */
export function definiteness2(A: ReadonlyArray<ReadonlyArray<number>>, eps = 1e-8): Definiteness {
  const sym: Mat2 = [
    [A[0][0], 0.5 * (A[0][1] + A[1][0])],
    [0.5 * (A[0][1] + A[1][0]), A[1][1]],
  ];
  const eig = eigen2(sym);
  const [l1, l2] = eig.values ?? [0, 0];
  if (l1 > eps && l2 > eps) return "PD";
  if (l1 < -eps && l2 < -eps) return "ND";
  if (l1 >= -eps && l2 >= -eps) return "PSD";
  if (l1 <= eps && l2 <= eps) return "NSD";
  return "indefinite";
}

/* ========================================================================== */
/* 2. Matrix Calculus (Quadratic Form, Analytical & Numerical Gradients)      */
/* ========================================================================== */

/**
 * Evaluates 2D quadratic function f(x) = 1/2 x^T A x + b^T x.
 */
export function quadraticForm(
  A: ReadonlyArray<ReadonlyArray<number>>,
  b: ReadonlyArray<number>,
  x: ReadonlyArray<number>,
): number {
  const x0 = x[0];
  const x1 = x[1];
  const quad =
    A[0][0] * x0 * x0 +
    (A[0][1] + A[1][0]) * x0 * x1 +
    A[1][1] * x1 * x1;
  const lin = b[0] * x0 + b[1] * x1;
  return 0.5 * quad + lin;
}

/**
 * Analytical gradient of f(x) = 1/2 x^T A x + b^T x:
 * ∇f(x) = 1/2 (A + A^T) x + b.
 */
export function quadraticGrad(
  A: ReadonlyArray<ReadonlyArray<number>>,
  b: ReadonlyArray<number>,
  x: ReadonlyArray<number>,
): Vec2 {
  const s00 = A[0][0];
  const s01 = 0.5 * (A[0][1] + A[1][0]);
  const s11 = A[1][1];
  return [
    s00 * x[0] + s01 * x[1] + b[0],
    s01 * x[0] + s11 * x[1] + b[1],
  ];
}

/**
 * Central finite-difference numerical gradient:
 * ∂f/∂x_i ≈ (f(x + ε e_i) - f(x - ε e_i)) / (2ε), truncation error O(ε²).
 */
export function centralDiffGrad(
  f: (x: number[]) => number,
  x: ReadonlyArray<number>,
  eps = 1e-5,
): number[] {
  const n = x.length;
  const g = new Array<number>(n);
  const xp = Array.from(x);
  const xm = Array.from(x);
  const inv2Eps = 1 / (2 * eps);

  for (let i = 0; i < n; i++) {
    const orig = x[i];
    xp[i] = orig + eps;
    xm[i] = orig - eps;
    g[i] = (f(xp) - f(xm)) * inv2Eps;
    xp[i] = orig;
    xm[i] = orig;
  }
  return g;
}

/**
 * Forward finite-difference numerical gradient:
 * ∂f/∂x_i ≈ (f(x + ε e_i) - f(x)) / ε, truncation error O(ε).
 */
export function forwardDiffGrad(
  f: (x: number[]) => number,
  x: ReadonlyArray<number>,
  eps = 1e-5,
): number[] {
  const n = x.length;
  const g = new Array<number>(n);
  const xp = Array.from(x);
  const f0 = f(xp);
  const invEps = 1 / eps;

  for (let i = 0; i < n; i++) {
    const orig = x[i];
    xp[i] = orig + eps;
    g[i] = (f(xp) - f0) * invEps;
    xp[i] = orig;
  }
  return g;
}

export function gradL2Error(
  analytical: ReadonlyArray<number>,
  numerical: ReadonlyArray<number>,
): number {
  let s = 0;
  for (let i = 0; i < analytical.length; i++) {
    const d = analytical[i] - numerical[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

export function gradRelativeError(
  analytical: ReadonlyArray<number>,
  numerical: ReadonlyArray<number>,
): number {
  const diff = gradL2Error(analytical, numerical);
  const denom = normL2(analytical) + normL2(numerical);
  return denom < 1e-15 ? diff : diff / denom;
}

/* ========================================================================== */
/* 3. Probability & Bayes' Theorem                                            */
/* ========================================================================== */

/**
 * Bayes posterior P(Y = 1 | X = 1) given:
 * - prior = P(Y = 1)
 * - sensitivity = P(X = 1 | Y = 1) (True Positive Rate)
 * - falsePositiveRate = P(X = 1 | Y = 0)
 */
export function bayesPosterior(
  prior: number,
  sensitivity: number,
  falsePositiveRate: number,
): number {
  const pY1 = Math.min(1, Math.max(0, prior));
  const tpr = Math.min(1, Math.max(0, sensitivity));
  const fpr = Math.min(1, Math.max(0, falsePositiveRate));
  const num = tpr * pY1;
  const denom = num + fpr * (1 - pY1);
  return denom <= 0 ? 0 : num / denom;
}

export type BayesBreakdown = {
  tp: number;
  fn: number;
  fp: number;
  tn: number;
  marginalPos: number;
  marginalNeg: number;
  posteriorPos: number;
  posteriorNegGivenNeg: number;
};

export function bayesJointBreakdown(
  prior: number,
  sensitivity: number,
  falsePositiveRate: number,
): BayesBreakdown {
  const pY1 = Math.min(1, Math.max(0, prior));
  const pY0 = 1 - pY1;
  const tpr = Math.min(1, Math.max(0, sensitivity));
  const fpr = Math.min(1, Math.max(0, falsePositiveRate));

  const tp = tpr * pY1;
  const fn = (1 - tpr) * pY1;
  const fp = fpr * pY0;
  const tn = (1 - fpr) * pY0;
  const marginalPos = tp + fp;
  const marginalNeg = fn + tn;

  return {
    tp,
    fn,
    fp,
    tn,
    marginalPos,
    marginalNeg,
    posteriorPos: marginalPos > 0 ? tp / marginalPos : 0,
    posteriorNegGivenNeg: marginalNeg > 0 ? tn / marginalNeg : 0,
  };
}

export function runningMeans(samples: ReadonlyArray<number>): number[] {
  const out = new Array<number>(samples.length);
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    sum += samples[i];
    out[i] = sum / (i + 1);
  }
  return out;
}

/* ========================================================================== */
/* 4. MLE & MAP (Lanczos Log-Gamma, Beta–Binomial, Bernoulli Estimators)      */
/* ========================================================================== */

const LANCZOS_G = 7;
const LANCZOS_P = [
  0.99999999999980993,
  676.5203681218851,
  -1259.1392167224028,
  771.32342877765313,
  -176.61502916214059,
  12.507343278686905,
  -0.13857109526572012,
  9.9843695780195716e-6,
  1.5056327351493116e-7,
];

/**
 * Natural logarithm of the Gamma function ln Γ(z) for z > 0 via Lanczos approximation.
 */
export function logGamma(z: number): number {
  if (z <= 0) return Infinity;
  if (z < 0.5) {
    // Euler's reflection formula: Γ(z)Γ(1-z) = π / sin(πz)
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  const zm1 = z - 1;
  let x = LANCZOS_P[0];
  for (let i = 1; i < LANCZOS_P.length; i++) {
    x += LANCZOS_P[i] / (zm1 + i);
  }
  const t = zm1 + LANCZOS_G + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm1 + 0.5) * Math.log(t) - t + Math.log(x);
}

export function logBeta(alpha: number, beta: number): number {
  return logGamma(alpha) + logGamma(beta) - logGamma(alpha + beta);
}

/**
 * Continuous Beta(α, β) probability density function on θ ∈ [0, 1].
 */
export function betaPdf(theta: number, alpha: number, beta: number): number {
  if (alpha <= 0 || beta <= 0) return NaN;
  if (theta < 0 || theta > 1) return 0;
  if (theta === 0) {
    if (alpha > 1) return 0;
    if (alpha === 1) return Math.exp(-logBeta(1, beta));
    return Infinity;
  }
  if (theta === 1) {
    if (beta > 1) return 0;
    if (beta === 1) return Math.exp(-logBeta(alpha, 1));
    return Infinity;
  }
  const logDensity =
    (alpha - 1) * Math.log(theta) +
    (beta - 1) * Math.log(1 - theta) -
    logBeta(alpha, beta);
  return Math.exp(logDensity);
}

/**
 * Conjugate Beta posterior density p(θ | k, N, α, β) = Beta(θ; α + k, β + N - k).
 */
export function betaPosteriorPdf(
  theta: number,
  k: number,
  N: number,
  alpha: number,
  beta: number,
): number {
  return betaPdf(theta, alpha + k, beta + (N - k));
}

/**
 * Beta–Binomial compound PMF P(K = k | N, α, β) = C(N, k) B(k + α, N - k + β) / B(α, β).
 */
export function betaBinomialPmf(
  k: number,
  N: number,
  alpha: number,
  beta: number,
): number {
  if (k < 0 || k > N || N < 0) return 0;
  const logComb = logGamma(N + 1) - logGamma(k + 1) - logGamma(N - k + 1);
  const logProb = logComb + logBeta(k + alpha, N - k + beta) - logBeta(alpha, beta);
  return Math.exp(logProb);
}

/**
 * Alias for Beta–Binomial continuous posterior density on θ ∈ [0, 1] so callers
 * looking for `betaBinomialPdf(theta, k, N, alpha, beta)` get the posterior curve directly.
 */
export const betaBinomialPdf = betaPosteriorPdf;

/**
 * Scaled Bernoulli likelihood normalized as Beta(k + 1, N - k + 1) so it shares the same
 * vertical density scale as Prior and Posterior in [0, 1].
 */
export function scaledBernoulliLikelihood(theta: number, k: number, N: number): number {
  return betaPdf(theta, k + 1, N - k + 1);
}

/**
 * Maximum Likelihood Estimate for Bernoulli parameter θ: θ_MLE = k / N.
 * Returns NaN when N <= 0.
 */
export function bernoulliMle(k: number, N: number): number {
  if (N <= 0) return NaN;
  return Math.min(1, Math.max(0, k / N));
}

/**
 * Maximum A Posteriori Estimate for Bernoulli with Beta(α, β) prior:
 * θ_MAP = (k + α - 1) / (N + α + β - 2), clamped cleanly when α, β <= 1.
 */
export function bernoulliMap(
  k: number,
  N: number,
  alpha: number,
  beta: number,
): number {
  const num = k + alpha - 1;
  const tail = N - k + beta - 1;
  const denom = num + tail; // N + alpha + beta - 2

  if (num >= 0 && tail >= 0) {
    if (denom <= 0) return 0.5;
    return Math.min(1, Math.max(0, num / denom));
  }
  if (num < 0 && tail >= 0) return 0;
  if (tail < 0 && num >= 0) return 1;
  // Both < 0 (e.g. U-shaped Beta(0.5, 0.5) with N = 0)
  if (Math.abs(num - tail) < 1e-12) return 0.5;
  return num < tail ? 0 : 1;
}
