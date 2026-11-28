/**
 * Minimal linear-algebra helpers used by the labs.
 * Everything is plain number arrays so it runs fast in the browser.
 */
export type Vector = number[];
export type Matrix = number[][];

export function dot(a: Vector, b: Vector): number {
  if (a.length !== b.length) throw new Error("dot: length mismatch");
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function add(a: Vector, b: Vector): Vector {
  return a.map((v, i) => v + b[i]);
}

export function sub(a: Vector, b: Vector): Vector {
  return a.map((v, i) => v - b[i]);
}

export function scale(a: Vector, k: number): Vector {
  return a.map((v) => v * k);
}

export function norm(a: Vector): number {
  return Math.sqrt(dot(a, a));
}

export function transpose(m: Matrix): Matrix {
  if (m.length === 0) return [];
  return m[0].map((_, j) => m.map((row) => row[j]));
}

export function matMul(a: Matrix, b: Matrix): Matrix {
  const bt = transpose(b);
  return a.map((row) => bt.map((col) => dot(row, col)));
}

export function matVec(a: Matrix, v: Vector): Vector {
  return a.map((row) => dot(row, v));
}

/**
 * Solve A x = b with Gaussian elimination + partial pivoting.
 * Returns null when A is (numerically) singular.
 */
export function solve(A: Matrix, b: Vector, eps = 1e-10): Vector | null {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < eps) return null;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col] / M[col][col];
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}
