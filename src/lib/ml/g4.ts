import { clamp, mulberry32 } from "@/lib/util";

/* ============================================================================
 * Group G4 — Pure TypeScript ML Algorithms
 * Phần V (Hệ thống gợi ý: Ch.23–25) & Phần VI (Giảm chiều dữ liệu: Ch.26–29)
 * ========================================================================== */

export type Point2D = { x: number; y: number };
export type RatingMatrix = (number | null)[][];

/* ---------------- Linear Algebra Helpers ---------------- */

/** Solves A * x = b via Gaussian elimination with partial pivoting. */
export function solveLinearSystem(A: number[][], rhs: number[]): number[] {
  const n = rhs.length;
  const M = A.map((row, i) => [...row, rhs[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const pivot = M[col][col];
    if (Math.abs(pivot) < 1e-12) continue;

    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / pivot;
      if (factor === 0) continue;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j++) {
      sum -= M[i][j] * x[j];
    }
    const diag = M[i][i];
    x[i] = Math.abs(diag) > 1e-12 ? sum / diag : 0;
  }
  return x;
}

export function dot(a: number[], b: number[]): number {
  let s = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) s += a[i] * b[i];
  return s;
}

export function norm2(a: number[]): number {
  return Math.sqrt(dot(a, a));
}

/* ============================================================================
 * 1. Content-Based Recommendation (Ridge Regression per user)
 *    ŷ_{mn} = x_m^T w_n + b_n
 *    J_n(w, b) = 1/2 ∑_{m: r_{mn}=1} (x_m^T w + b - y_{mn})^2 + λ/2 ||w||_2^2
 * ========================================================================== */

export type ContentBasedProfile = {
  w: number[];
  b: number;
  predictions: number[];
  trainLoss: number;
  regLoss: number;
  totalLoss: number;
  ratedCount: number;
};

export function predictContentBased(x: number[], w: number[], b: number): number {
  return dot(x, w) + b;
}

/**
 * Fits user preference weights w_n and unregularized bias b_n via Ridge normal equation.
 * @param features M × D item feature matrix
 * @param ratings length-M array of ratings (number) or null if unrated
 * @param lambda L2 regularization parameter λ >= 0 (applied to w_n, not b_n)
 */
export function fitContentBasedUser(
  features: number[][],
  ratings: (number | null)[],
  lambda: number,
): ContentBasedProfile {
  const M = features.length;
  const D = M > 0 ? features[0].length : 0;
  const reg = Math.max(0, lambda);

  const ratedIndices: number[] = [];
  for (let m = 0; m < M; m++) {
    if (ratings[m] !== null && ratings[m] !== undefined) {
      ratedIndices.push(m);
    }
  }

  if (ratedIndices.length === 0 || D === 0) {
    const wZero = new Array<number>(D).fill(0);
    const bNeutral = 3;
    return {
      w: wZero,
      b: bNeutral,
      predictions: features.map(() => bNeutral),
      trainLoss: 0,
      regLoss: 0,
      totalLoss: 0,
      ratedCount: 0,
    };
  }

  // Augmented system of size (D + 1) × (D + 1) for [w_0, ..., w_{D-1}, b]
  const dim = D + 1;
  const effReg = reg > 0 ? reg : 1e-8;
  const A: number[][] = Array.from({ length: dim }, (_, i) =>
    Array.from({ length: dim }, (__, j) => (i === j && i < D ? effReg : 0)),
  );
  const rhs = new Array<number>(dim).fill(0);

  for (const m of ratedIndices) {
    const x = features[m];
    const y = ratings[m] as number;
    for (let i = 0; i < D; i++) {
      const xi = x[i];
      for (let j = 0; j < D; j++) {
        A[i][j] += xi * x[j];
      }
      A[i][D] += xi;
      A[D][i] += xi;
      rhs[i] += xi * y;
    }
    A[D][D] += 1;
    rhs[D] += y;
  }

  const sol = solveLinearSystem(A, rhs);
  const w = sol.slice(0, D);
  const b = sol[D];

  const predictions = features.map((x) => predictContentBased(x, w, b));
  let sqErr = 0;
  for (const m of ratedIndices) {
    const err = predictions[m] - (ratings[m] as number);
    sqErr += err * err;
  }
  const trainLoss = 0.5 * sqErr;
  const regLoss = 0.5 * reg * dot(w, w);

  return {
    w,
    b,
    predictions,
    trainLoss,
    regLoss,
    totalLoss: trainLoss + regLoss,
    ratedCount: ratedIndices.length,
  };
}

/** Multi-user regularized objective J(W, b) across all users. */
export function contentBasedMultiUserLoss(
  features: number[][],
  Y: RatingMatrix,
  profiles: { w: number[]; b: number }[],
  lambda: number,
): number {
  let sq = 0;
  let frobSq = 0;
  for (let n = 0; n < profiles.length; n++) {
    const { w, b } = profiles[n];
    frobSq += dot(w, w);
    for (let m = 0; m < features.length; m++) {
      const y = Y[m]?.[n] ?? null;
      if (y !== null) {
        const err = predictContentBased(features[m], w, b) - y;
        sq += err * err;
      }
    }
  }
  return 0.5 * sq + 0.5 * Math.max(0, lambda) * frobSq;
}

/* ============================================================================
 * 2. Neighborhood-Based Collaborative Filtering (User-User & Item-Item)
 *    sim(u, v) = (ū^T v̄) / (||ū||_2 ||v̄||_2)
 *    ŷ_{u,i} = ȳ_u + ∑_{v ∈ N_k} sim(u,v)(y_{v,i} - ȳ_v) / ∑_{v ∈ N_k} |sim(u,v)|
 * ========================================================================== */

export type CFNeighbor = {
  index: number;
  sim: number;
  rawRating: number;
  centeredRating: number;
};

export type CFPredictionResult = {
  prediction: number;
  baseMean: number;
  means: number[];
  centered: RatingMatrix;
  denseCentered: number[][];
  simMatrix: number[][];
  neighbors: CFNeighbor[];
  allCandidates: CFNeighbor[];
  completedMatrix: number[][];
};

export function transposeRatingMatrix(Y: RatingMatrix): RatingMatrix {
  const rows = Y.length;
  const cols = rows > 0 ? Y[0].length : 0;
  return Array.from({ length: cols }, (_, c) =>
    Array.from({ length: rows }, (__, r) => Y[r][c]),
  );
}

/**
 * Mean-centers each row over its observed (non-null) ratings.
 * Unobserved entries become `null` in `centered` and `0` in `denseCentered`.
 */
export function meanCenterRows(matrix: RatingMatrix): {
  means: number[];
  centered: RatingMatrix;
  denseCentered: number[][];
} {
  const means: number[] = [];
  const centered: RatingMatrix = [];
  const denseCentered: number[][] = [];

  for (let r = 0; r < matrix.length; r++) {
    const row = matrix[r];
    let sum = 0;
    let cnt = 0;
    for (let c = 0; c < row.length; c++) {
      const val = row[c];
      if (val !== null) {
        sum += val;
        cnt++;
      }
    }
    const mean = cnt > 0 ? sum / cnt : 0;
    means.push(mean);
    centered.push(row.map((val) => (val === null ? null : val - mean)));
    denseCentered.push(row.map((val) => (val === null ? 0 : val - mean)));
  }

  return { means, centered, denseCentered };
}

export function cosineSimilarityVec(a: number[], b: number[]): number {
  const na = norm2(a);
  const nb = norm2(b);
  if (na < 1e-12 || nb < 1e-12) return 0;
  return clamp(dot(a, b) / (na * nb), -1, 1);
}

export function cosineSimilarityMatrix(denseCentered: number[][]): number[][] {
  const n = denseCentered.length;
  const S: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) {
    S[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      const s = cosineSimilarityVec(denseCentered[i], denseCentered[j]);
      S[i][j] = s;
      S[j][i] = s;
    }
  }
  return S;
}

/**
 * Predicts rating Y[targetUser][targetItem] where Y has shape (numUsers × numItems).
 * Supports both User-User CF ("user") and Item-Item CF ("item").
 */
export function predictCF(
  Y: RatingMatrix,
  targetUser: number,
  targetItem: number,
  k: number,
  mode: "user" | "item" = "user",
): CFPredictionResult {
  const numUsers = Y.length;
  const numItems = numUsers > 0 ? Y[0].length : 0;
  const topK = Math.max(1, Math.floor(k));

  // Active matrix has entities on rows: users (U × I) or items (I × U)
  const activeY = mode === "user" ? Y : transposeRatingMatrix(Y);
  const { means, centered: activeCentered, denseCentered: activeDense } = meanCenterRows(activeY);
  const simMatrix = cosineSimilarityMatrix(activeDense);

  const predictActive = (entityIdx: number, colIdx: number) => {
    const baseMean = means[entityIdx] ?? 0;
    const allCandidates: CFNeighbor[] = [];
    for (let other = 0; other < activeY.length; other++) {
      if (other === entityIdx) continue;
      const raw = activeY[other][colIdx];
      if (raw !== null) {
        allCandidates.push({
          index: other,
          sim: simMatrix[entityIdx][other],
          rawRating: raw,
          centeredRating: raw - means[other],
        });
      }
    }
    allCandidates.sort((a, b) => b.sim - a.sim);
    const neighbors = allCandidates.slice(0, topK);

    let num = 0;
    let den = 0;
    for (const nb of neighbors) {
      num += nb.sim * nb.centeredRating;
      den += Math.abs(nb.sim);
    }
    const prediction = den > 1e-12 ? baseMean + num / den : baseMean;
    return { prediction, baseMean, neighbors, allCandidates };
  };

  const targetEntity = mode === "user" ? targetUser : targetItem;
  const targetCol = mode === "user" ? targetItem : targetUser;
  const { prediction, baseMean, neighbors, allCandidates } = predictActive(targetEntity, targetCol);

  // Full completed matrix in (numUsers × numItems) orientation
  const completedMatrix: number[][] = Array.from({ length: numUsers }, (_, u) =>
    Array.from({ length: numItems }, (__, i) => {
      const known = Y[u][i];
      if (known !== null) return known;
      return mode === "user" ? predictActive(u, i).prediction : predictActive(i, u).prediction;
    }),
  );

  const centered = mode === "user" ? activeCentered : transposeRatingMatrix(activeCentered);
  const denseCentered =
    mode === "user"
      ? activeDense
      : Array.from({ length: numUsers }, (_, u) =>
          Array.from({ length: numItems }, (__, i) => activeDense[i][u]),
        );

  return {
    prediction,
    baseMean,
    means,
    centered,
    denseCentered,
    simMatrix,
    neighbors,
    allCandidates,
    completedMatrix,
  };
}

/* ============================================================================
 * 3. Matrix Factorization (Y ≈ X W + biases)
 *    ŷ_{mn} = x_m^T w_n + b_m + d_n + μ
 *    X ∈ R^{M×K}, W ∈ R^{K×N}
 * ========================================================================== */

export type MFState = {
  /** Row latent matrix (M × K), row m is x_m^T */
  X: number[][];
  /** Column latent matrix (K × N), col n is w_n */
  W: number[][];
  /** Row biases (length M) */
  b: number[];
  /** Column biases (length N) */
  d: number[];
  /** Global mean of observed ratings */
  mu: number;
  /** Latent rank K */
  K: number;
  /** Optimization step counter */
  step: number;
};

export function initMFState(
  Y: RatingMatrix,
  K: number,
  seed = 42,
  useBiases = true,
): MFState {
  const M = Y.length;
  const N = M > 0 ? Y[0].length : 0;
  const rank = Math.max(1, Math.floor(K));
  const rand = mulberry32(seed);

  let sum = 0;
  let count = 0;
  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      const v = Y[m][n];
      if (v !== null) {
        sum += v;
        count++;
      }
    }
  }
  const mu = useBiases && count > 0 ? sum / count : 0;
  const scale = useBiases ? 0.45 : Math.sqrt((count > 0 ? sum / count : 3) / rank);

  const X = Array.from({ length: M }, () =>
    Array.from({ length: rank }, () => (rand() - 0.5) * 2 * scale),
  );
  const W = Array.from({ length: rank }, () =>
    Array.from({ length: N }, () => (rand() - 0.5) * 2 * scale),
  );

  return {
    X,
    W,
    b: new Array<number>(M).fill(0),
    d: new Array<number>(N).fill(0),
    mu,
    K: rank,
    step: 0,
  };
}

export function predictMFEntry(
  state: MFState,
  m: number,
  n: number,
  useBiases = true,
): number {
  let prod = 0;
  for (let k = 0; k < state.K; k++) {
    prod += state.X[m][k] * state.W[k][n];
  }
  return useBiases ? prod + state.b[m] + state.d[n] + state.mu : prod;
}

export function predictMFMatrix(state: MFState, useBiases = true): number[][] {
  const M = state.X.length;
  const N = state.K > 0 && state.W.length > 0 ? state.W[0].length : 0;
  return Array.from({ length: M }, (_, m) =>
    Array.from({ length: N }, (__, n) => predictMFEntry(state, m, n, useBiases)),
  );
}

export function mfObservedRMSE(
  Y: RatingMatrix,
  state: MFState,
  useBiases = true,
): number {
  let sq = 0;
  let s = 0;
  for (let m = 0; m < Y.length; m++) {
    for (let n = 0; n < Y[m].length; n++) {
      const y = Y[m][n];
      if (y !== null) {
        const err = predictMFEntry(state, m, n, useBiases) - y;
        sq += err * err;
        s++;
      }
    }
  }
  return s > 0 ? Math.sqrt(sq / s) : 0;
}

export function mfLoss(
  Y: RatingMatrix,
  state: MFState,
  lambda: number,
  useBiases = true,
): number {
  let sq = 0;
  let s = 0;
  for (let m = 0; m < Y.length; m++) {
    for (let n = 0; n < Y[m].length; n++) {
      const y = Y[m][n];
      if (y !== null) {
        const err = predictMFEntry(state, m, n, useBiases) - y;
        sq += err * err;
        s++;
      }
    }
  }
  const dataTerm = s > 0 ? sq / (2 * s) : 0;

  let regSq = 0;
  for (let m = 0; m < state.X.length; m++) {
    for (let k = 0; k < state.K; k++) regSq += state.X[m][k] * state.X[m][k];
  }
  for (let k = 0; k < state.K; k++) {
    for (let n = 0; n < state.W[k].length; n++) regSq += state.W[k][n] * state.W[k][n];
  }
  if (useBiases) {
    for (const bm of state.b) regSq += bm * bm;
    for (const dn of state.d) regSq += dn * dn;
  }

  return dataTerm + 0.5 * Math.max(0, lambda) * regSq;
}

/** Runs `steps` iterations of batch Gradient Descent on observed entries of Y. */
export function stepMFGradientDescent(
  Y: RatingMatrix,
  state: MFState,
  lr = 0.35,
  lambda = 0.02,
  steps = 1,
  useBiases = true,
): MFState {
  const M = state.X.length;
  const K = state.K;
  const N = K > 0 && state.W.length > 0 ? state.W[0].length : 0;
  const reg = Math.max(0, lambda);

  let X = state.X.map((row) => [...row]);
  let W = state.W.map((row) => [...row]);
  let b = [...state.b];
  let d = [...state.d];
  let curStep = state.step;

  let s = 0;
  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      if (Y[m][n] !== null) s++;
    }
  }
  if (s === 0) return state;

  for (let it = 0; it < steps; it++) {
    const gradX = Array.from({ length: M }, (_, m) =>
      Array.from({ length: K }, (__, k) => reg * X[m][k]),
    );
    const gradW = Array.from({ length: K }, (_, k) =>
      Array.from({ length: N }, (__, n) => reg * W[k][n]),
    );
    const gradB = b.map((bm) => reg * bm);
    const gradD = d.map((dn) => reg * dn);

    for (let m = 0; m < M; m++) {
      for (let n = 0; n < N; n++) {
        const y = Y[m][n];
        if (y === null) continue;
        let pred = useBiases ? b[m] + d[n] + state.mu : 0;
        for (let k = 0; k < K; k++) pred += X[m][k] * W[k][n];
        const scaledErr = (pred - y) / s;

        for (let k = 0; k < K; k++) {
          gradX[m][k] += scaledErr * W[k][n];
          gradW[k][n] += scaledErr * X[m][k];
        }
        if (useBiases) {
          gradB[m] += scaledErr;
          gradD[n] += scaledErr;
        }
      }
    }

    X = X.map((row, m) => row.map((v, k) => v - lr * gradX[m][k]));
    W = W.map((row, k) => row.map((v, n) => v - lr * gradW[k][n]));
    if (useBiases) {
      b = b.map((v, m) => v - lr * gradB[m]);
      d = d.map((v, n) => v - lr * gradD[n]);
    }
    curStep++;
  }

  return { X, W, b, d, mu: state.mu, K, step: curStep };
}

/* ============================================================================
 * 4. Singular Value Decomposition (Exact 2×2 + Jacobi SVD for M×N)
 *    A = U Σ V^T,  A_k = ∑_{i=1}^k σ_i u_i v_i^T
 * ========================================================================== */

export type SVD2x2Result = {
  /** 2×2 orthogonal matrix U (columns are u_1, u_2) */
  U: [[number, number], [number, number]];
  /** Singular values [σ_1, σ_2] with σ_1 >= σ_2 >= 0 */
  S: [number, number];
  /** 2×2 orthogonal matrix V (columns are v_1, v_2; V^T has rows v_1^T, v_2^T) */
  V: [[number, number], [number, number]];
};

/** Exact closed-form 2×2 Singular Value Decomposition A = U diag(S) V^T. */
export function svd2x2(A: [[number, number], [number, number]]): SVD2x2Result {
  const [[a, b], [c, d]] = A;
  // A^T A = [[p, r], [r, q]]
  const p = a * a + c * c;
  const q = b * b + d * d;
  const r = a * b + c * d;

  // Angle θ aligns V with eigenvectors of A^T A so that λ_1 >= λ_2 automatically
  const theta = 0.5 * Math.atan2(2 * r, p - q);
  const ct = Math.cos(theta);
  const st = Math.sin(theta);

  const v1: [number, number] = [ct, st];
  const v2: [number, number] = [-st, ct];

  const b1x = a * v1[0] + b * v1[1];
  const b1y = c * v1[0] + d * v1[1];
  const s1 = Math.hypot(b1x, b1y);

  const u1: [number, number] = s1 > 1e-12 ? [b1x / s1, b1y / s1] : [1, 0];

  const b2x = a * v2[0] + b * v2[1];
  const b2y = c * v2[0] + d * v2[1];
  const s2 = Math.hypot(b2x, b2y);

  const u2: [number, number] =
    s2 > 1e-12 ? [b2x / s2, b2y / s2] : [-u1[1], u1[0]];

  return {
    U: [
      [u1[0], u2[0]],
      [u1[1], u2[1]],
    ],
    S: [s1, s2],
    V: [
      [v1[0], v2[0]],
      [v1[1], v2[1]],
    ],
  };
}

export type SVDResult = {
  /** Economy U of shape M × r (columns are left singular vectors u_i) */
  U: number[][];
  /** Singular values σ_1 >= σ_2 >= ... >= σ_r >= 0 */
  S: number[];
  /** Economy V of shape N × r (columns are right singular vectors v_i) */
  V: number[][];
};

function transposeMat(A: number[][]): number[][] {
  const M = A.length;
  const N = M > 0 ? A[0].length : 0;
  return Array.from({ length: N }, (_, j) =>
    Array.from({ length: M }, (__, i) => A[i][j]),
  );
}

/**
 * One-sided Jacobi SVD for small M × N matrices (e.g. 12 × 12 pixel images).
 * Computes economy SVD A = U diag(S) V^T to near machine precision.
 */
export function svdJacobi(A: number[][], maxSweeps = 35): SVDResult {
  const M = A.length;
  const N = M > 0 ? A[0].length : 0;
  if (M === 0 || N === 0) return { U: [], S: [], V: [] };

  // Ensure tall-or-square (M >= N); if M < N, decompose A^T and swap U <-> V
  if (M < N) {
    const trans = svdJacobi(transposeMat(A), maxSweeps);
    return { U: trans.V, S: trans.S, V: trans.U };
  }

  // Work with columns of B (length M each, N columns) and V (length N each, N columns)
  const BCols: number[][] = Array.from({ length: N }, (_, j) =>
    Array.from({ length: M }, (__, i) => A[i][j]),
  );
  const VCols: number[][] = Array.from({ length: N }, (_, j) =>
    Array.from({ length: N }, (__, i) => (i === j ? 1 : 0)),
  );

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < N - 1; p++) {
      for (let q = p + 1; q < N; q++) {
        const bp = BCols[p];
        const bq = BCols[q];
        let alpha = 0;
        let beta = 0;
        let gamma = 0;
        for (let i = 0; i < M; i++) {
          alpha += bp[i] * bp[i];
          beta += bq[i] * bq[i];
          gamma += bp[i] * bq[i];
        }
        const scale = Math.sqrt(alpha * beta);
        if (scale > 0) {
          maxOff = Math.max(maxOff, Math.abs(gamma) / scale);
        }
        if (Math.abs(gamma) <= 1e-14 * scale || Math.abs(gamma) < 1e-15) continue;

        const zeta = (beta - alpha) / (2 * gamma);
        const signZ = zeta >= 0 ? 1 : -1;
        const t = signZ / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = c * t;

        for (let i = 0; i < M; i++) {
          const bpi = bp[i];
          const bqi = bq[i];
          bp[i] = c * bpi - s * bqi;
          bq[i] = s * bpi + c * bqi;
        }
        const vp = VCols[p];
        const vq = VCols[q];
        for (let i = 0; i < N; i++) {
          const vpi = vp[i];
          const vqi = vq[i];
          vp[i] = c * vpi - s * vqi;
          vq[i] = s * vpi + c * vqi;
        }
      }
    }
    if (maxOff < 1e-13) break;
  }

  // Extract norms and sort descending
  const items = Array.from({ length: N }, (_, j) => ({
    sigma: norm2(BCols[j]),
    bCol: BCols[j],
    vCol: VCols[j],
  })).sort((a, b) => b.sigma - a.sigma);

  const S = items.map((it) => it.sigma);
  const UCols: number[][] = [];

  for (let j = 0; j < N; j++) {
    if (items[j].sigma > 1e-11) {
      const inv = 1 / items[j].sigma;
      const u = items[j].bCol.map((v) => v * inv);
      // Light re-orthogonalization against previous columns
      for (let prev = 0; prev < UCols.length; prev++) {
        const proj = dot(u, UCols[prev]);
        for (let i = 0; i < M; i++) u[i] -= proj * UCols[prev][i];
      }
      const nu = norm2(u);
      UCols.push(nu > 1e-12 ? u.map((v) => v / nu) : u);
    } else {
      // Complete orthonormal basis for rank-deficient columns via Gram–Schmidt
      let found: number[] | null = null;
      for (let eIdx = 0; eIdx < M; eIdx++) {
        const cand = Array.from({ length: M }, (_, i) => (i === eIdx ? 1 : 0));
        for (let prev = 0; prev < UCols.length; prev++) {
          const proj = dot(cand, UCols[prev]);
          for (let i = 0; i < M; i++) cand[i] -= proj * UCols[prev][i];
        }
        const nc = norm2(cand);
        if (nc > 1e-6) {
          found = cand.map((v) => v / nc);
          break;
        }
      }
      UCols.push(found ?? new Array<number>(M).fill(0));
    }
  }

  const U = Array.from({ length: M }, (_, i) =>
    Array.from({ length: N }, (__, j) => UCols[j][i]),
  );
  const V = Array.from({ length: N }, (_, i) =>
    Array.from({ length: N }, (__, j) => items[j].vCol[i]),
  );

  return { U, S, V };
}

export type TruncatedSVDAnalysis = {
  svd: SVDResult;
  k: number;
  Ak: number[][];
  residual: number[][];
  frobeniusErrorSq: number;
  totalEnergy: number;
  retainedEnergy: number;
  energyRatio: number;
  compressedParams: number;
  originalParams: number;
  storageRatio: number;
};

/** Computes rank-k approximation A_k = ∑_{i=1}^k σ_i u_i v_i^T and Frobenius energy metrics. */
export function truncateSVD(
  A: number[][],
  k: number,
  precomputed?: SVDResult,
): TruncatedSVDAnalysis {
  const M = A.length;
  const N = M > 0 ? A[0].length : 0;
  const svd = precomputed ?? svdJacobi(A);
  const r = svd.S.length;
  const rank = clamp(Math.floor(k), 1, Math.max(1, r));

  const Ak: number[][] = Array.from({ length: M }, (_, i) =>
    Array.from({ length: N }, (__, j) => {
      let sum = 0;
      for (let t = 0; t < rank; t++) {
        sum += svd.S[t] * svd.U[i][t] * svd.V[j][t];
      }
      return sum;
    }),
  );

  let errSq = 0;
  const residual: number[][] = Array.from({ length: M }, (_, i) =>
    Array.from({ length: N }, (__, j) => {
      const diff = A[i][j] - Ak[i][j];
      errSq += diff * diff;
      return diff;
    }),
  );

  let totalEnergy = 0;
  let retainedEnergy = 0;
  for (let t = 0; t < r; t++) {
    const sq = svd.S[t] * svd.S[t];
    totalEnergy += sq;
    if (t < rank) retainedEnergy += sq;
  }

  const originalParams = M * N;
  const compressedParams = rank * (M + N + 1);

  return {
    svd,
    k: rank,
    Ak,
    residual,
    frobeniusErrorSq: errSq,
    totalEnergy,
    retainedEnergy,
    energyRatio: totalEnergy > 1e-15 ? retainedEnergy / totalEnergy : 1,
    compressedParams,
    originalParams,
    storageRatio: originalParams > 0 ? compressedParams / originalParams : 1,
  };
}

/* ============================================================================
 * 5. Principal Component Analysis (2D → 1D)
 *    S = 1/N X̂ X̂^T,  Su_1 = λ_1 u_1
 *    u(φ)^T S u(φ) + MSE(φ) = tr(S) = λ_1 + λ_2
 * ========================================================================== */

export type PCA2DModel = {
  mean: Point2D;
  centered: Point2D[];
  /** Sample covariance matrix [[s_xx, s_xy], [s_xy, s_yy]] */
  S: [[number, number], [number, number]];
  /** Principal component unit vector u_1 */
  u1: Point2D;
  /** Orthogonal second component unit vector u_2 */
  u2: Point2D;
  /** Principal angle φ_1 in radians [0, π) */
  pc1AngleRad: number;
  /** Eigenvalues λ_1 >= λ_2 >= 0 */
  eigenvalues: [number, number];
  /** Total variance tr(S) = λ_1 + λ_2 */
  totalVariance: number;
  /** Optimal variance retained ratio λ_1 / (λ_1 + λ_2) */
  pc1Ratio: number;
};

export type PCA2DProjection = {
  u: Point2D;
  projectedScalars: number[];
  reconstructed: Point2D[];
  projectedVariance: number;
  reconstructionMSE: number;
  varianceRatio: number;
};

export function fitPCA2D(points: Point2D[]): PCA2DModel {
  const N = points.length;
  if (N === 0) {
    return {
      mean: { x: 0, y: 0 },
      centered: [],
      S: [
        [0, 0],
        [0, 0],
      ],
      u1: { x: 1, y: 0 },
      u2: { x: 0, y: 1 },
      pc1AngleRad: 0,
      eigenvalues: [0, 0],
      totalVariance: 0,
      pc1Ratio: 1,
    };
  }

  let mx = 0;
  let my = 0;
  for (const p of points) {
    mx += p.x;
    my += p.y;
  }
  mx /= N;
  my /= N;

  const centered = points.map((p) => ({ x: p.x - mx, y: p.y - my }));
  let sxx = 0;
  let syy = 0;
  let sxy = 0;
  for (const c of centered) {
    sxx += c.x * c.x;
    syy += c.y * c.y;
    sxy += c.x * c.y;
  }
  sxx /= N;
  syy /= N;
  sxy /= N;

  let phi = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  if (phi < 0) phi += Math.PI;
  if (phi >= Math.PI) phi -= Math.PI;

  const u1 = { x: Math.cos(phi), y: Math.sin(phi) };
  const u2 = { x: -Math.sin(phi), y: Math.cos(phi) };

  const lam1 = Math.max(
    0,
    u1.x * u1.x * sxx + 2 * u1.x * u1.y * sxy + u1.y * u1.y * syy,
  );
  const lam2 = Math.max(
    0,
    u2.x * u2.x * sxx + 2 * u2.x * u2.y * sxy + u2.y * u2.y * syy,
  );
  const totalVariance = sxx + syy;

  return {
    mean: { x: mx, y: my },
    centered,
    S: [
      [sxx, sxy],
      [sxy, syy],
    ],
    u1,
    u2,
    pc1AngleRad: phi,
    eigenvalues: [lam1, lam2],
    totalVariance,
    pc1Ratio: totalVariance > 1e-12 ? lam1 / totalVariance : 1,
  };
}

/** Evaluates projected variance u^T S u and reconstruction MSE along u(φ) = [cos φ, sin φ]^T. */
export function projectPCA2D(
  points: Point2D[],
  phiRad: number,
  precomputed?: PCA2DModel,
): PCA2DProjection {
  const model = precomputed ?? fitPCA2D(points);
  const ux = Math.cos(phiRad);
  const uy = Math.sin(phiRad);
  const [[sxx, sxy], [, syy]] = model.S;

  const projectedScalars = model.centered.map((c) => c.x * ux + c.y * uy);
  const reconstructed = projectedScalars.map((z) => ({
    x: model.mean.x + z * ux,
    y: model.mean.y + z * uy,
  }));

  const projectedVariance = Math.max(0, ux * ux * sxx + 2 * ux * uy * sxy + uy * uy * syy);
  const reconstructionMSE = Math.max(0, model.totalVariance - projectedVariance);

  return {
    u: { x: ux, y: uy },
    projectedScalars,
    reconstructed,
    projectedVariance,
    reconstructionMSE,
    varianceRatio:
      model.totalVariance > 1e-12 ? projectedVariance / model.totalVariance : 1,
  };
}

/* ============================================================================
 * 6. Linear Discriminant Analysis (2-class Fisher 2D → 1D)
 *    s_B(w) = (w^T (m_1 - m_2))^2,  s_W(w) = w^T S_W w
 *    J(w) = s_B(w) / s_W(w),  w* ∝ S_W^{-1}(m_1 - m_2)
 * ========================================================================== */

export type LDA2DModel = {
  m1: Point2D;
  m2: Point2D;
  SB: [[number, number], [number, number]];
  SW: [[number, number], [number, number]];
  /** Unit optimal Fisher direction w* */
  wStar: Point2D;
  /** Optimal Fisher angle in radians [0, π) */
  ldaAngleRad: number;
  /** Pooled PCA1 angle in radians [0, π) for direct comparison */
  pcaAngleRad: number;
  /** Maximum Fisher ratio J(w*) */
  maxFisherJ: number;
};

export type LDA2DEvaluation = {
  w: Point2D;
  sB: number;
  sW: number;
  fisherJ: number;
  proj1: number[];
  proj2: number[];
  projMean1: number;
  projMean2: number;
};

function meanPoint(pts: Point2D[]): Point2D {
  if (pts.length === 0) return { x: 0, y: 0 };
  let sx = 0;
  let sy = 0;
  for (const p of pts) {
    sx += p.x;
    sy += p.y;
  }
  return { x: sx / pts.length, y: sy / pts.length };
}

export function fitLDA2D(class1: Point2D[], class2: Point2D[]): LDA2DModel {
  const m1 = meanPoint(class1);
  const m2 = meanPoint(class2);
  const dx = m1.x - m2.x;
  const dy = m1.y - m2.y;

  const SB: [[number, number], [number, number]] = [
    [dx * dx, dx * dy],
    [dx * dy, dy * dy],
  ];

  let swXX = 0;
  let swXY = 0;
  let swYY = 0;
  for (const p of class1) {
    const cx = p.x - m1.x;
    const cy = p.y - m1.y;
    swXX += cx * cx;
    swXY += cx * cy;
    swYY += cy * cy;
  }
  for (const p of class2) {
    const cx = p.x - m2.x;
    const cy = p.y - m2.y;
    swXX += cx * cx;
    swXY += cx * cy;
    swYY += cy * cy;
  }

  const SW: [[number, number], [number, number]] = [
    [swXX, swXY],
    [swXY, swYY],
  ];

  // Solve (S_W + ε I) w = (m_1 - m_2)
  const det = swXX * swYY - swXY * swXY;
  const eps = Math.abs(det) < 1e-10 ? 1e-6 : 0;
  const a = swXX + eps;
  const b = swXY;
  const d = swYY + eps;
  const safeDet = a * d - b * b;

  let wx = 1;
  let wy = 0;
  if (Math.abs(safeDet) > 1e-14) {
    wx = (d * dx - b * dy) / safeDet;
    wy = (-b * dx + a * dy) / safeDet;
  } else if (Math.hypot(dx, dy) > 1e-12) {
    wx = dx;
    wy = dy;
  }
  const nw = Math.hypot(wx, wy);
  if (nw > 1e-12) {
    wx /= nw;
    wy /= nw;
  } else {
    wx = 1;
    wy = 0;
  }

  let ldaAngleRad = Math.atan2(wy, wx);
  if (ldaAngleRad < 0) ldaAngleRad += Math.PI;
  if (ldaAngleRad >= Math.PI) ldaAngleRad -= Math.PI;

  const wStar = { x: Math.cos(ldaAngleRad), y: Math.sin(ldaAngleRad) };
  const sBStar = (wStar.x * dx + wStar.y * dy) ** 2;
  const sWStar =
    wStar.x * wStar.x * swXX + 2 * wStar.x * wStar.y * swXY + wStar.y * wStar.y * swYY;
  const maxFisherJ = sWStar > 1e-12 ? sBStar / sWStar : 0;

  const pcaModel = fitPCA2D([...class1, ...class2]);

  return {
    m1,
    m2,
    SB,
    SW,
    wStar,
    ldaAngleRad,
    pcaAngleRad: pcaModel.pc1AngleRad,
    maxFisherJ,
  };
}

/** Evaluates between-class scatter s_B(w), within-class scatter s_W(w), and Fisher ratio J(w). */
export function evaluateLDA2D(
  class1: Point2D[],
  class2: Point2D[],
  phiRad: number,
  precomputed?: LDA2DModel,
): LDA2DEvaluation {
  const model = precomputed ?? fitLDA2D(class1, class2);
  const wx = Math.cos(phiRad);
  const wy = Math.sin(phiRad);

  const dx = model.m1.x - model.m2.x;
  const dy = model.m1.y - model.m2.y;
  const sB = (wx * dx + wy * dy) ** 2;

  const [[swXX, swXY], [, swYY]] = model.SW;
  const sW = Math.max(0, wx * wx * swXX + 2 * wx * wy * swXY + wy * wy * swYY);
  const fisherJ = sW > 1e-12 ? sB / sW : 0;

  const proj1 = class1.map((p) => p.x * wx + p.y * wy);
  const proj2 = class2.map((p) => p.x * wx + p.y * wy);

  return {
    w: { x: wx, y: wy },
    sB,
    sW,
    fisherJ,
    proj1,
    proj2,
    projMean1: model.m1.x * wx + model.m1.y * wy,
    projMean2: model.m2.x * wx + model.m2.y * wy,
  };
}
