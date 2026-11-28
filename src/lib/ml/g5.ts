import { clamp } from "@/lib/util";

/* ============================================================================
 * 1. CONVEX SETS, CONVEX FUNCTIONS & JENSEN'S INEQUALITY
 * ============================================================================ */

export type ScalarFn = (x: number) => number;

export type JensenResult = {
  x: number;
  y: number;
  theta: number;
  xTheta: number;
  fx: number;
  fy: number;
  fxTheta: number;
  chordValue: number;
  /** chordValue - fxTheta (>= 0 when Jensen's inequality holds) */
  gap: number;
  holds: boolean;
};

/**
 * Evaluates Jensen's inequality at x_theta = theta * x + (1 - theta) * y:
 *   f(theta * x + (1 - theta) * y) <= theta * f(x) + (1 - theta) * f(y).
 */
export function evaluateJensen(
  f: ScalarFn,
  x: number,
  y: number,
  theta: number,
): JensenResult {
  const t = clamp(theta, 0, 1);
  const xTheta = t * x + (1 - t) * y;
  const fx = f(x);
  const fy = f(y);
  const fxTheta = f(xTheta);
  const chordValue = t * fx + (1 - t) * fy;
  const gap = chordValue - fxTheta;
  return {
    x,
    y,
    theta: t,
    xTheta,
    fx,
    fy,
    fxTheta,
    chordValue,
    gap,
    holds: gap >= -1e-9,
  };
}

export type FirstOrderResult = {
  x0: number;
  y: number;
  fx0: number;
  dfx0: number;
  fy: number;
  tangentY: number;
  /** fy - tangentY (>= 0 when first-order convexity holds) */
  diff: number;
  holds: boolean;
};

/**
 * Evaluates the first-order convexity condition:
 *   f(y) >= f(x0) + f'(x0) * (y - x0).
 */
export function evaluateFirstOrderBound(
  f: ScalarFn,
  df: ScalarFn,
  x0: number,
  y: number,
): FirstOrderResult {
  const fx0 = f(x0);
  const dfx0 = df(x0);
  const fy = f(y);
  const tangentY = fx0 + dfx0 * (y - x0);
  const diff = fy - tangentY;
  return {
    x0,
    y,
    fx0,
    dfx0,
    fy,
    tangentY,
    diff,
    holds: diff >= -1e-9,
  };
}

export type ConvexPresetId = "quad" | "exp" | "neglog" | "nonconvex";

export type ConvexFunctionPreset = {
  id: ConvexPresetId;
  label: string;
  tex: string;
  isConvex: boolean;
  domain: [number, number];
  yRange: [number, number];
  f: ScalarFn;
  df: ScalarFn;
  d2f: ScalarFn;
};

export const CONVEX_PRESETS: Record<ConvexPresetId, ConvexFunctionPreset> = {
  quad: {
    id: "quad",
    label: "x² (Lồi chặt)",
    tex: "f(x) = x^2",
    isConvex: true,
    domain: [-2.5, 2.5],
    yRange: [-1.0, 6.6],
    f: (x) => x * x,
    df: (x) => 2 * x,
    d2f: () => 2,
  },
  exp: {
    id: "exp",
    label: "e^{0.6x} (Lồi)",
    tex: "f(x) = e^{0.6x}",
    isConvex: true,
    domain: [-2.5, 2.5],
    yRange: [-0.6, 5.2],
    f: (x) => Math.exp(0.6 * x),
    df: (x) => 0.6 * Math.exp(0.6 * x),
    d2f: (x) => 0.36 * Math.exp(0.6 * x),
  },
  neglog: {
    id: "neglog",
    label: "−ln(x+3) (Lồi)",
    tex: "f(x) = -\\ln(x + 3)",
    isConvex: true,
    domain: [-2.4, 2.5],
    yRange: [-2.2, 1.8],
    f: (x) => -Math.log(Math.max(x + 3, 1e-4)),
    df: (x) => -1 / Math.max(x + 3, 1e-4),
    d2f: (x) => {
      const u = Math.max(x + 3, 1e-4);
      return 1 / (u * u);
    },
  },
  nonconvex: {
    id: "nonconvex",
    label: "sin(1.8x)+0.15x² (Không lồi)",
    tex: "f(x) = \\sin(1.8x) + 0.15x^2",
    isConvex: false,
    domain: [-2.5, 2.5],
    yRange: [-1.6, 2.4],
    f: (x) => Math.sin(1.8 * x) + 0.15 * x * x,
    df: (x) => 1.8 * Math.cos(1.8 * x) + 0.3 * x,
    d2f: (x) => -3.24 * Math.sin(1.8 * x) + 0.3,
  },
};

/* ============================================================================
 * 2. 2D CONSTRAINED CONVEX OPTIMIZATION ON A POLYGON (QP PROJECTION & LP)
 * ============================================================================ */

export type Vec2 = { x: number; y: number };

/** Linear inequality constraint  a1 * x + a2 * y <= b  */
export type Halfplane2D = {
  a1: number;
  a2: number;
  b: number;
  label?: string;
};

export function isFeasiblePolygon(
  pt: Vec2,
  constraints: Halfplane2D[],
  tol = 1e-7,
): boolean {
  for (let i = 0; i < constraints.length; i++) {
    const c = constraints[i];
    const scale = Math.max(1, Math.hypot(c.a1, c.a2));
    if (c.a1 * pt.x + c.a2 * pt.y > c.b + tol * scale) return false;
  }
  return true;
}

/**
 * Computes the counter-clockwise ordered vertices of the bounded convex polygon
 *   P = { x in R^2 : a_i^T x <= b_i }.
 */
export function computePolygonVertices(
  constraints: Halfplane2D[],
  tol = 1e-7,
): Vec2[] {
  const m = constraints.length;
  const raw: Vec2[] = [];

  for (let i = 0; i < m; i++) {
    for (let j = i + 1; j < m; j++) {
      const ci = constraints[i];
      const cj = constraints[j];
      const det = ci.a1 * cj.a2 - ci.a2 * cj.a1;
      if (Math.abs(det) < 1e-10) continue;
      const x = (ci.b * cj.a2 - cj.b * ci.a2) / det;
      const y = (ci.a1 * cj.b - cj.a1 * ci.b) / det;
      const pt = { x, y };
      if (isFeasiblePolygon(pt, constraints, tol)) {
        const dup = raw.some((q) => Math.hypot(q.x - x, q.y - y) < 1e-5);
        if (!dup) raw.push(pt);
      }
    }
  }

  if (raw.length <= 2) return raw;

  const cx = raw.reduce((s, p) => s + p.x, 0) / raw.length;
  const cy = raw.reduce((s, p) => s + p.y, 0) / raw.length;
  return raw
    .slice()
    .sort((p, q) => Math.atan2(p.y - cy, p.x - cx) - Math.atan2(q.y - cy, q.x - cx));
}

export function findActiveConstraints(
  pt: Vec2,
  constraints: Halfplane2D[],
  tol = 1e-5,
): number[] {
  const active: number[] = [];
  for (let i = 0; i < constraints.length; i++) {
    const c = constraints[i];
    const norm = Math.max(1, Math.hypot(c.a1, c.a2));
    if (Math.abs(c.a1 * pt.x + c.a2 * pt.y - c.b) <= tol * norm) {
      active.push(i);
    }
  }
  return active;
}

export type PolygonQPResult = {
  xStar: Vec2;
  /** 0.5 * ||xStar - target||_2^2 */
  objective: number;
  /** ||xStar - target||_2 */
  distance: number;
  unconstrainedFeasible: boolean;
  activeIndices: number[];
  vertices: Vec2[];
};

/**
 * Exact solver for 2D Quadratic Program / Euclidean projection onto a convex polygon:
 *   min_x  0.5 * ||x - target||_2^2   subject to   a_i^T x <= b_i  (i = 1..m).
 * Checks interior feasibility, orthogonal projections onto every constraint line,
 * and all feasible polygon vertices.
 */
export function solvePolygonQP(
  target: Vec2,
  constraints: Halfplane2D[],
): PolygonQPResult | null {
  const vertices = computePolygonVertices(constraints);

  if (isFeasiblePolygon(target, constraints, 1e-7)) {
    return {
      xStar: { x: target.x, y: target.y },
      objective: 0,
      distance: 0,
      unconstrainedFeasible: true,
      activeIndices: findActiveConstraints(target, constraints, 1e-5),
      vertices,
    };
  }

  const candidates: Vec2[] = [...vertices];

  // Orthogonal projections onto single active edges a_i^T x = b_i
  for (let i = 0; i < constraints.length; i++) {
    const c = constraints[i];
    const normSq = c.a1 * c.a1 + c.a2 * c.a2;
    if (normSq < 1e-12) continue;
    const residual = c.a1 * target.x + c.a2 * target.y - c.b;
    const proj: Vec2 = {
      x: target.x - (residual / normSq) * c.a1,
      y: target.y - (residual / normSq) * c.a2,
    };
    if (isFeasiblePolygon(proj, constraints, 1e-6)) {
      candidates.push(proj);
    }
  }

  if (candidates.length === 0) return null;

  let best = candidates[0];
  let bestDistSq = (best.x - target.x) ** 2 + (best.y - target.y) ** 2;
  for (let k = 1; k < candidates.length; k++) {
    const p = candidates[k];
    const dSq = (p.x - target.x) ** 2 + (p.y - target.y) ** 2;
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      best = p;
    }
  }

  return {
    xStar: best,
    objective: 0.5 * bestDistSq,
    distance: Math.sqrt(bestDistSq),
    unconstrainedFeasible: false,
    activeIndices: findActiveConstraints(best, constraints, 1e-4),
    vertices,
  };
}

export const projectOntoPolygon = solvePolygonQP;

export type PolygonLPResult = {
  xStar: Vec2;
  /** c^T xStar */
  objective: number;
  activeIndices: number[];
  vertices: Vec2[];
};

/**
 * Exact solver for 2D Linear Program on a bounded convex polygon:
 *   min_x  c^T x   subject to   a_i^T x <= b_i.
 */
export function solvePolygonLP(
  cost: Vec2,
  constraints: Halfplane2D[],
): PolygonLPResult | null {
  const vertices = computePolygonVertices(constraints);
  if (vertices.length === 0) return null;

  let best = vertices[0];
  let bestVal = cost.x * best.x + cost.y * best.y;
  for (let i = 1; i < vertices.length; i++) {
    const v = vertices[i];
    const val = cost.x * v.x + cost.y * v.y;
    if (val < bestVal) {
      bestVal = val;
      best = v;
    }
  }

  return {
    xStar: best,
    objective: bestVal,
    activeIndices: findActiveConstraints(best, constraints, 1e-4),
    vertices,
  };
}

/* ============================================================================
 * 3. 1D PRIMAL-DUAL LAGRANGIAN & KKT ANALYZER
 *    min_x (x - x0)^2   subject to   x - b <= 0
 * ============================================================================ */

export function evalPrimal1D(x: number, x0: number): number {
  const d = x - x0;
  return d * d;
}

export function evalLagrangian1D(
  x: number,
  lambda: number,
  x0: number,
  b: number,
): number {
  const d = x - x0;
  return d * d + lambda * (x - b);
}

/**
 * Closed-form concave Lagrange dual function:
 *   g(lambda) = inf_x [ (x - x0)^2 + lambda * (x - b) ] = -lambda^2 / 4 + lambda * (x0 - b)
 */
export function evalDual1D(lambda: number, x0: number, b: number): number {
  return -0.25 * lambda * lambda + lambda * (x0 - b);
}

export type PrimalDual1DAnalysis = {
  x0: number;
  b: number;
  lambda: number;
  /** Primal optimal solution x* = min(x0, b) */
  xStar: number;
  /** Primal optimal value p* = (x* - x0)^2 */
  pStar: number;
  /** Unconstrained minimizer of L(x, lambda): x_lambda = x0 - lambda / 2 */
  xLambda: number;
  /** Dual function value g(lambda) = L(x_lambda, lambda) */
  gLambda: number;
  /** Current duality gap p* - g(lambda) (>= 0 for all lambda >= 0) */
  currentGap: number;
  /** Optimal dual variable lambda* = max(0, 2 * (x0 - b)) */
  lambdaStar: number;
  /** Optimal dual value d* = g(lambda*) (= p* by strong duality) */
  dStar: number;
  /** Optimal duality gap p* - d* (= 0) */
  strongDualityGap: number;
  /** Primal constraint value f1(x*) = x* - b (<= 0) */
  primalConstraintAtOpt: number;
  /** KKT complementary slackness product lambda* * (x* - b) (= 0) */
  complementarySlackness: number;
  /** KKT stationarity residual at current lambda: dL/dx(x*, lambda) = 2(x* - x0) + lambda */
  stationarityResidual: number;
  constraintActive: boolean;
};

export function analyze1DLagrangian(
  x0: number,
  b: number,
  lambda: number,
): PrimalDual1DAnalysis {
  const lam = Math.max(0, lambda);
  const constraintActive = x0 > b;
  const xStar = Math.min(x0, b);
  const pStar = evalPrimal1D(xStar, x0);
  const xLambda = x0 - 0.5 * lam;
  const gLambda = evalDual1D(lam, x0, b);
  const lambdaStar = Math.max(0, 2 * (x0 - b));
  const dStar = evalDual1D(lambdaStar, x0, b);
  const primalConstraintAtOpt = xStar - b;
  const complementarySlackness = lambdaStar * primalConstraintAtOpt;
  const stationarityResidual = 2 * (xStar - x0) + lam;

  return {
    x0,
    b,
    lambda: lam,
    xStar,
    pStar,
    xLambda,
    gLambda,
    currentGap: pStar - gLambda,
    lambdaStar,
    dStar,
    strongDualityGap: pStar - dStar,
    primalConstraintAtOpt,
    complementarySlackness,
    stationarityResidual,
    constraintActive,
  };
}

/* ============================================================================
 * 4. 2D LINEAR SVM SOLVER (HARD-MARGIN & SOFT-MARGIN VIA EXACT WSS3 SMO)
 * ============================================================================ */

export type SvmPoint2D = {
  x1: number;
  x2: number;
  y: 1 | -1;
  id?: number;
};

export type LinearSvmResult = {
  w: [number, number];
  b: number;
  alpha: number[];
  xi: number[];
  normW: number;
  /** 2 / ||w||_2 */
  marginWidth: number;
  /** Indices n where alpha_n > alphaTol */
  supportIndices: number[];
  /** Indices n where 0 < alpha_n < C (lie right on the +/-1 margin boundaries) */
  marginSupportIndices: number[];
  /** Indices n where xi_n > 1e-3 */
  violatingIndices: number[];
  /** Primal objective: 0.5 * ||w||_2^2 + C * sum(xi_n) */
  primalObj: number;
  /** Dual objective: sum(alpha_n) - 0.5 * ||w||_2^2 */
  dualObj: number;
  dualityGap: number;
  isSeparable: boolean;
  iterations: number;
};

/**
 * Deterministic WSS3 Sequential Minimal Optimization (SMO) solver for 2D Linear SVM:
 *   Primal: min_{w,b,xi>=0}  0.5 * ||w||_2^2 + C * sum_n xi_n
 *           s.t. y_n (w^T x_n + b) >= 1 - xi_n
 *   Dual:   max_{0 <= alpha_n <= C}  sum_n alpha_n - 0.5 * ||sum_n alpha_n y_n x_n||_2^2
 *           s.t. sum_n alpha_n y_n = 0
 *
 * Pass C = Infinity (or large C >= 1e5) for Hard-Margin SVM.
 */
export function solveLinearSVM(
  points: SvmPoint2D[],
  C = 1e5,
  maxIter = 5000,
  tol = 1e-6,
): LinearSvmResult | null {
  const n = points.length;
  if (n < 2) return null;

  let hasPos = false;
  let hasNeg = false;
  for (let k = 0; k < n; k++) {
    if (points[k].y === 1) hasPos = true;
    else hasNeg = true;
  }
  if (!hasPos || !hasNeg) return null;

  const cEff = Number.isFinite(C) ? Math.max(C, 1e-6) : 1e5;
  const boundEps = Math.min(1e-11, cEff * 1e-11);

  // beta_k = y_k * alpha_k in [L_k, U_k], so sum_k beta_k = 0
  const beta = new Float64Array(n);
  const L = new Float64Array(n);
  const U = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    if (points[k].y === 1) {
      L[k] = 0;
      U[k] = cEff;
    } else {
      L[k] = -cEff;
      U[k] = 0;
    }
  }

  let w1 = 0;
  let w2 = 0;
  const F = new Float64Array(n);

  const recomputeW = () => {
    let s1 = 0;
    let s2 = 0;
    for (let k = 0; k < n; k++) {
      s1 += beta[k] * points[k].x1;
      s2 += beta[k] * points[k].x2;
    }
    w1 = s1;
    w2 = s2;
  };

  let iter = 0;
  for (; iter < maxIter; iter++) {
    if (iter > 0 && iter % 64 === 0) recomputeW();

    let iUp = -1;
    let fUp = -Infinity;
    let iLowMin = -1;
    let fLow = Infinity;

    for (let k = 0; k < n; k++) {
      const fk = points[k].y - (w1 * points[k].x1 + w2 * points[k].x2);
      F[k] = fk;
      if (beta[k] < U[k] - boundEps && fk > fUp) {
        fUp = fk;
        iUp = k;
      }
      if (beta[k] > L[k] + boundEps && fk < fLow) {
        fLow = fk;
        iLowMin = k;
      }
    }

    if (iUp === -1 || iLowMin === -1 || fUp - fLow <= tol) {
      break;
    }

    // WSS3: pick j in I_low maximizing actual clipped 2-variable dual gain with iUp
    let bestI = iUp;
    let bestJ = -1;
    let bestGain = -1;
    let bestDelta = 0;

    const evalPair = (ii: number, jj: number) => {
      const diffF = F[ii] - F[jj];
      if (diffF <= 1e-12) return;
      const dMax = Math.min(U[ii] - beta[ii], beta[jj] - L[jj]);
      if (dMax <= 1e-14) return;
      const dx1 = points[ii].x1 - points[jj].x1;
      const dx2 = points[ii].x2 - points[jj].x2;
      const eta = dx1 * dx1 + dx2 * dx2;
      const delta = eta > 1e-12 ? Math.min(dMax, diffF / eta) : dMax;
      const gain = diffF * delta - 0.5 * eta * delta * delta;
      if (gain > bestGain) {
        bestGain = gain;
        bestI = ii;
        bestJ = jj;
        bestDelta = delta;
      }
    };

    for (let k = 0; k < n; k++) {
      if (k !== iUp && beta[k] > L[k] + boundEps) {
        evalPair(iUp, k);
      }
    }

    // Fallback full scan if iUp's step is tiny
    if (bestGain <= 1e-16) {
      for (let ii = 0; ii < n; ii++) {
        if (beta[ii] >= U[ii] - boundEps) continue;
        for (let jj = 0; jj < n; jj++) {
          if (ii !== jj && beta[jj] > L[jj] + boundEps) {
            evalPair(ii, jj);
          }
        }
      }
    }

    if (bestJ === -1 || bestDelta <= 0) break;

    beta[bestI] = clamp(beta[bestI] + bestDelta, L[bestI], U[bestI]);
    beta[bestJ] = clamp(beta[bestJ] - bestDelta, L[bestJ], U[bestJ]);

    // Snap ultra-close box boundaries
    if (Math.abs(beta[bestI] - L[bestI]) < 1e-14) beta[bestI] = L[bestI];
    if (Math.abs(beta[bestI] - U[bestI]) < 1e-14) beta[bestI] = U[bestI];
    if (Math.abs(beta[bestJ] - L[bestJ]) < 1e-14) beta[bestJ] = L[bestJ];
    if (Math.abs(beta[bestJ] - U[bestJ]) < 1e-14) beta[bestJ] = U[bestJ];

    w1 += bestDelta * (points[bestI].x1 - points[bestJ].x1);
    w2 += bestDelta * (points[bestI].x2 - points[bestJ].x2);
  }

  recomputeW();

  const alphaTol = Math.min(1e-4, cEff * 1e-3);
  const alpha: number[] = new Array(n);
  const supportIndices: number[] = [];
  const marginSupportIndices: number[] = [];

  let freeSumB = 0;
  let freeCount = 0;
  let fUpFinal = -Infinity;
  let fLowFinal = Infinity;

  for (let k = 0; k < n; k++) {
    const ak = Math.max(0, Math.min(cEff, points[k].y * beta[k]));
    alpha[k] = ak < 1e-10 ? 0 : ak;
    const fk = points[k].y - (w1 * points[k].x1 + w2 * points[k].x2);

    if (alpha[k] > alphaTol) {
      supportIndices.push(k);
    }
    if (alpha[k] > alphaTol && alpha[k] < cEff - alphaTol) {
      marginSupportIndices.push(k);
      freeSumB += fk;
      freeCount++;
    }
    if (beta[k] < U[k] - boundEps && fk > fUpFinal) fUpFinal = fk;
    if (beta[k] > L[k] + boundEps && fk < fLowFinal) fLowFinal = fk;
  }

  let b = 0;
  if (freeCount > 0) {
    b = freeSumB / freeCount;
  } else if (Number.isFinite(fUpFinal) && Number.isFinite(fLowFinal)) {
    b = 0.5 * (fUpFinal + fLowFinal);
  } else if (Number.isFinite(fUpFinal)) {
    b = fUpFinal;
  } else if (Number.isFinite(fLowFinal)) {
    b = fLowFinal;
  }

  const xi: number[] = new Array(n);
  const violatingIndices: number[] = [];
  let maxXi = 0;
  let sumXi = 0;
  let sumAlpha = 0;

  for (let k = 0; k < n; k++) {
    const marginVal = points[k].y * (w1 * points[k].x1 + w2 * points[k].x2 + b);
    const xik = Math.max(0, 1 - marginVal);
    xi[k] = xik < 1e-9 ? 0 : xik;
    if (xi[k] > 1e-3) violatingIndices.push(k);
    if (xi[k] > maxXi) maxXi = xi[k];
    sumXi += xi[k];
    sumAlpha += alpha[k];
  }

  const normSq = w1 * w1 + w2 * w2;
  const normW = Math.sqrt(normSq);
  const marginWidth = normW > 1e-10 ? 2 / normW : Infinity;
  const primalObj = 0.5 * normSq + cEff * sumXi;
  const dualObj = sumAlpha - 0.5 * normSq;

  return {
    w: [w1, w2],
    b,
    alpha,
    xi,
    normW,
    marginWidth,
    supportIndices,
    marginSupportIndices,
    violatingIndices,
    primalObj,
    dualObj,
    dualityGap: Math.max(0, primalObj - dualObj),
    isSeparable: maxXi <= 1e-3,
    iterations: iter,
  };
}

export function svmDecisionValue(
  w: [number, number],
  b: number,
  x1: number,
  x2: number,
): number {
  return w[0] * x1 + w[1] * x2 + b;
}

/**
 * Clips the line w1 * x + w2 * y + b = level to a 2D bounding box.
 */
export function clipSvmLine(
  w: [number, number],
  b: number,
  level: number,
  box: { minX: number; maxX: number; minY: number; maxY: number },
): [Vec2, Vec2] | null {
  const [w1, w2] = w;
  if (Math.hypot(w1, w2) < 1e-10) return null;

  const rhs = level - b;
  const pts: Vec2[] = [];
  const addIfInside = (x: number, y: number) => {
    if (
      x >= box.minX - 1e-6 &&
      x <= box.maxX + 1e-6 &&
      y >= box.minY - 1e-6 &&
      y <= box.maxY + 1e-6
    ) {
      const cx = clamp(x, box.minX, box.maxX);
      const cy = clamp(y, box.minY, box.maxY);
      if (!pts.some((p) => Math.hypot(p.x - cx, p.y - cy) < 1e-5)) {
        pts.push({ x: cx, y: cy });
      }
    }
  };

  if (Math.abs(w2) > 1e-10) {
    addIfInside(box.minX, (rhs - w1 * box.minX) / w2);
    addIfInside(box.maxX, (rhs - w1 * box.maxX) / w2);
  }
  if (Math.abs(w1) > 1e-10) {
    addIfInside((rhs - w2 * box.minY) / w1, box.minY);
    addIfInside((rhs - w2 * box.maxY) / w1, box.maxY);
  }

  return pts.length >= 2 ? [pts[0], pts[1]] : null;
}

/**
 * Computes the clipped polygon of the margin street { x in box : -1 <= w^T x + b <= 1 }.
 */
export function computeMarginStreetPolygon(
  w: [number, number],
  b: number,
  box: { minX: number; maxX: number; minY: number; maxY: number },
): Vec2[] {
  if (Math.hypot(w[0], w[1]) < 1e-10) return [];
  const constraints: Halfplane2D[] = [
    { a1: -1, a2: 0, b: -box.minX },
    { a1: 1, a2: 0, b: box.maxX },
    { a1: 0, a2: -1, b: -box.minY },
    { a1: 0, a2: 1, b: box.maxY },
    { a1: w[0], a2: w[1], b: 1 - b },
    { a1: -w[0], a2: -w[1], b: 1 + b },
  ];
  return computePolygonVertices(constraints);
}

/**
 * Orthogonal projection of point (x1, x2) onto its class margin line w^T x + b = y.
 */
export function projectToMarginLine(
  x1: number,
  x2: number,
  y: 1 | -1,
  w: [number, number],
  b: number,
): Vec2 {
  const normSq = w[0] * w[0] + w[1] * w[1];
  if (normSq < 1e-12) return { x: x1, y: x2 };
  const diff = w[0] * x1 + w[1] * x2 + b - y;
  return {
    x: x1 - (diff / normSq) * w[0],
    y: x2 - (diff / normSq) * w[1],
  };
}
