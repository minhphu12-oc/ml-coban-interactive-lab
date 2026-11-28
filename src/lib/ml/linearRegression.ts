import { matVec, solve, transpose, matMul, type Matrix } from "./matrix";

export type Point = { x: number; y: number };
/** Weights of the line  ŷ = w1·x + w0 */
export type LineWeights = { w0: number; w1: number };

export function predict(w: LineWeights, x: number): number {
  return w.w1 * x + w.w0;
}

/** Residuals  r_i = y_i − ŷ_i */
export function residuals(points: Point[], w: LineWeights): number[] {
  return points.map((p) => p.y - predict(w, p.x));
}

/** Loss  J(w) = 1/(2N) · Σ (y_i − ŷ_i)²  */
export function mseLoss(points: Point[], w: LineWeights): number {
  if (points.length === 0) return 0;
  const r = residuals(points, w);
  return r.reduce((s, v) => s + v * v, 0) / (2 * points.length);
}

/** Gradient of J with respect to (w0, w1). */
export function lossGradient(points: Point[], w: LineWeights): LineWeights {
  const n = points.length;
  if (n === 0) return { w0: 0, w1: 0 };
  let g0 = 0;
  let g1 = 0;
  for (const p of points) {
    const e = predict(w, p.x) - p.y;
    g0 += e;
    g1 += e * p.x;
  }
  return { w0: g0 / n, w1: g1 / n };
}

/** Build the extended data matrix  X̄ = [1, x]. */
export function designMatrix(points: Point[]): Matrix {
  return points.map((p) => [1, p.x]);
}

/**
 * Closed-form solution (normal equation):  w = (X̄ᵀX̄)⁻¹ X̄ᵀ y
 * Returns null when there is not enough information (N < 2 or all x equal).
 */
export function fitNormalEquation(points: Point[]): LineWeights | null {
  if (points.length < 2) return null;
  const X = designMatrix(points);
  const Xt = transpose(X);
  const A = matMul(Xt, X);
  const b = matVec(Xt, points.map((p) => p.y));
  const w = solve(A, b);
  if (!w) return null;
  return { w0: w[0], w1: w[1] };
}
