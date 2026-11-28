import { dot, matMul, matVec, norm, solve, transpose, type Matrix, type Vector } from "@/lib/ml/matrix";

/* ==========================================================================
   1. FEATURE ENGINEERING: Z-score, Min-Max, L2 Normalization, TF-IDF & 2D GD
   ========================================================================== */

export type ZScoreResult = {
  scaled: number[];
  mean: number;
  std: number;
};

/** Z-score standardization: (x - μ) / σ */
export function zScoreStandardize(values: number[]): ZScoreResult {
  const n = values.length;
  if (n === 0) return { scaled: [], mean: 0, std: 0 };
  const mean = values.reduce((acc, v) => acc + v, 0) / n;
  const variance = values.reduce((acc, v) => acc + (v - mean) ** 2, 0) / n;
  const std = Math.sqrt(variance);
  if (std < 1e-12) {
    return { scaled: values.map(() => 0), mean, std: 0 };
  }
  return {
    scaled: values.map((v) => (v - mean) / std),
    mean,
    std,
  };
}

export type MinMaxResult = {
  scaled: number[];
  min: number;
  max: number;
};

/** Min-Max scaling into [targetMin, targetMax] (defaults to [0, 1]). */
export function minMaxScale(
  values: number[],
  targetMin = 0,
  targetMax = 1,
): MinMaxResult {
  if (values.length === 0) return { scaled: [], min: 0, max: 0 };
  let min = values[0];
  let max = values[0];
  for (let i = 1; i < values.length; i++) {
    if (values[i] < min) min = values[i];
    if (values[i] > max) max = values[i];
  }
  const span = max - min;
  if (span < 1e-12) {
    return { scaled: values.map(() => targetMin), min, max };
  }
  const scaleSpan = targetMax - targetMin;
  return {
    scaled: values.map((v) => targetMin + ((v - min) / span) * scaleSpan),
    min,
    max,
  };
}

/** L2 unit-norm normalization: x / ||x||_2 */
export function l2Normalize(vec: Vector): Vector {
  const l2 = norm(vec);
  if (l2 < 1e-12) return vec.map(() => 0);
  return vec.map((v) => v / l2);
}

export type TfIdfStat = {
  tf: number;
  idf: number;
  tfidf: number;
};

/**
 * Computes TF, IDF, and TF-IDF for a term t in document d across corpus D of size N.
 * When smooth=false: idf(t) = ln(N / df(t)).
 * When smooth=true:  idf(t) = ln((1 + N) / (1 + df(t))) + 1.
 */
export function computeTfIdf(
  termCountInDoc: number,
  totalTermsInDoc: number,
  totalDocs: number,
  docsWithTerm: number,
  smooth = false,
): TfIdfStat {
  const tf = totalTermsInDoc > 0 ? termCountInDoc / totalTermsInDoc : 0;
  let idf = 0;
  if (smooth) {
    idf = Math.log((1 + totalDocs) / (1 + docsWithTerm)) + 1;
  } else if (docsWithTerm > 0 && totalDocs > 0) {
    idf = Math.log(totalDocs / docsWithTerm);
  }
  return { tf, idf, tfidf: tf * idf };
}

export type Feature2DSample = {
  x1: number;
  x2: number;
  y: number;
};

export type ScalingMode = "raw" | "zscore" | "minmax";

export type ScaledFeature2DSet = {
  samples: Feature2DSample[];
  wStar: [number, number];
  hessian: [[number, number], [number, number]];
  conditionNumber: number;
};

/**
 * Transforms 2D feature cloud according to scaling mode and computes exact 2-parameter
 * linear model y_centered = w1 * x1_tilde + w2 * x2_tilde optimum & Hessian H = (1/N) X^T X.
 */
export function prepareScaled2DProblem(
  rawSamples: Feature2DSample[],
  mode: ScalingMode,
): ScaledFeature2DSet {
  const n = rawSamples.length;
  const x1Raw = rawSamples.map((s) => s.x1);
  const x2Raw = rawSamples.map((s) => s.x2);
  const yMean = rawSamples.reduce((a, s) => a + s.y, 0) / Math.max(1, n);

  let x1Scaled: number[];
  let x2Scaled: number[];
  if (mode === "zscore") {
    x1Scaled = zScoreStandardize(x1Raw).scaled;
    x2Scaled = zScoreStandardize(x2Raw).scaled;
  } else if (mode === "minmax") {
    x1Scaled = minMaxScale(x1Raw).scaled;
    x2Scaled = minMaxScale(x2Raw).scaled;
  } else {
    x1Scaled = x1Raw;
    x2Scaled = x2Raw;
  }

  const samples: Feature2DSample[] = rawSamples.map((s, i) => ({
    x1: x1Scaled[i],
    x2: x2Scaled[i],
    y: s.y - yMean,
  }));

  let h11 = 0;
  let h12 = 0;
  let h22 = 0;
  let b1 = 0;
  let b2 = 0;
  for (const s of samples) {
    h11 += s.x1 * s.x1;
    h12 += s.x1 * s.x2;
    h22 += s.x2 * s.x2;
    b1 += s.x1 * s.y;
    b2 += s.x2 * s.y;
  }
  h11 /= n;
  h12 /= n;
  h22 /= n;
  b1 /= n;
  b2 /= n;

  const sol = solve(
    [
      [h11 + 1e-10, h12],
      [h12, h22 + 1e-10],
    ],
    [b1, b2],
  ) ?? [0, 0];

  const trace = h11 + h22;
  const det = h11 * h22 - h12 * h12;
  const disc = Math.sqrt(Math.max(0, trace * trace - 4 * det));
  const lamMax = (trace + disc) / 2;
  const lamMin = Math.max(1e-12, (trace - disc) / 2);

  return {
    samples,
    wStar: [sol[0], sol[1]],
    hessian: [
      [h11, h12],
      [h12, h22],
    ],
    conditionNumber: lamMax / lamMin,
  };
}

/** Half-MSE loss J(w1, w2) = (1 / 2N) * sum (w1*x1 + w2*x2 - y)^2 */
export function mseLoss2D(samples: Feature2DSample[], w1: number, w2: number): number {
  if (samples.length === 0) return 0;
  let sum = 0;
  for (const s of samples) {
    const err = w1 * s.x1 + w2 * s.x2 - s.y;
    sum += err * err;
  }
  return sum / (2 * samples.length);
}

/** Runs Gradient Descent on J(w1, w2) and returns trajectory + steps to reach tol. */
export function runGd2D(
  samples: Feature2DSample[],
  wInit: [number, number],
  lr: number,
  maxSteps: number,
  wStar: [number, number],
  tol = 0.02,
): { path: [number, number][]; convergedStep: number | null } {
  const path: [number, number][] = [[wInit[0], wInit[1]]];
  const n = samples.length;
  if (n === 0) return { path, convergedStep: null };

  let w1 = wInit[0];
  let w2 = wInit[1];
  let convergedStep: number | null =
    Math.hypot(w1 - wStar[0], w2 - wStar[1]) <= tol ? 0 : null;

  for (let step = 1; step <= maxSteps; step++) {
    let g1 = 0;
    let g2 = 0;
    for (const s of samples) {
      const err = w1 * s.x1 + w2 * s.x2 - s.y;
      g1 += err * s.x1;
      g2 += err * s.x2;
    }
    g1 /= n;
    g2 /= n;
    w1 -= lr * g1;
    w2 -= lr * g2;
    path.push([w1, w2]);
    if (convergedStep === null && Math.hypot(w1 - wStar[0], w2 - wStar[1]) <= tol) {
      convergedStep = step;
    }
  }
  return { path, convergedStep };
}

/* ==========================================================================
   2. OVERFITTING & REGULARIZATION: Polynomial Ridge Regression
   ========================================================================== */

export type PointXY = {
  x: number;
  y: number;
};

/** Expands scalar x into polynomial basis [1, x, x^2, ..., x^d]. */
export function polynomialBasis(x: number, degree: number): Vector {
  const row = new Array<number>(degree + 1);
  let p = 1;
  for (let j = 0; j <= degree; j++) {
    row[j] = p;
    p *= x;
  }
  return row;
}

/**
 * Fits degree-d Polynomial Ridge Regression by solving:
 * (X^T X + lambda * I_0) w = X^T y
 * where I_0 = diag(0, 1, 1, ..., 1) does NOT penalize bias w_0.
 */
export function fitPolynomialRidge(
  points: PointXY[],
  degree: number,
  lambda: number,
): Vector | null {
  if (points.length === 0 || degree < 0) return null;
  const X: Matrix = points.map((p) => polynomialBasis(p.x, degree));
  const y: Vector = points.map((p) => p.y);
  const Xt = transpose(X);
  const XtX = matMul(Xt, X);
  const Xty = matVec(Xt, y);

  // Add Ridge penalty lambda * I_0 (skipping index 0 so w_0 is unpenalized)
  for (let j = 1; j <= degree; j++) {
    XtX[j][j] += lambda;
  }
  // Tiny numerical jitter on w_0 only if N=0 (already checked), solve with partial pivoting
  return solve(XtX, Xty);
}

/** Evaluates polynomial w_0 + w_1 x + ... + w_d x^d via Horner's rule. */
export function predictPolynomial(w: Vector, x: number): number {
  let acc = 0;
  for (let j = w.length - 1; j >= 0; j--) {
    acc = acc * x + w[j];
  }
  return acc;
}

/** Mean Squared Error: (1/N) * sum_{i=1}^N (y_i - y_hat_i)^2 */
export function polynomialMse(points: PointXY[], w: Vector): number {
  if (points.length === 0) return NaN;
  let sum = 0;
  for (const p of points) {
    const diff = p.y - predictPolynomial(w, p.x);
    sum += diff * diff;
  }
  return sum / points.length;
}

/* ==========================================================================
   3. K-NEAREST NEIGHBORS (KNN): L1/L2, Vectorized Squared-L2, Weighted Voting
   ========================================================================== */

export type DistanceMetric = "l2" | "l1";
export type KnnWeightMode = "uniform" | "distance";

export type LabeledPoint2D = {
  id?: number;
  x: number;
  y: number;
  label: number;
};

export function l2Distance(a: Vector, b: Vector): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

export function l1Distance(a: Vector, b: Vector): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    s += Math.abs(a[i] - b[i]);
  }
  return s;
}

/**
 * Chapter 9 (MLCB) vectorized squared-Euclidean identity:
 * ||x - z_i||_2^2 = ||x||_2^2 + ||z_i||_2^2 - 2 x^T z_i
 */
export function squaredEuclideanVectorized(x: Vector, Z: Matrix): Vector {
  const xNormSq = dot(x, x);
  return Z.map((z) => {
    const zNormSq = dot(z, z);
    return Math.max(0, xNormSq + zNormSq - 2 * dot(x, z));
  });
}

export type KnnNeighborInfo = {
  point: LabeledPoint2D;
  distance: number;
  weight: number;
};

export type KnnPrediction = {
  predictedClass: number;
  classScores: number[];
  probabilities: number[];
  neighbors: KnnNeighborInfo[];
  kthDistance: number;
};

/**
 * Classifies a 2D query point using K-Nearest Neighbors.
 * Distance-weighted mode uses w_j = 1 / (d_j^2 + eps).
 */
export function knnClassify(
  train: LabeledPoint2D[],
  query: { x: number; y: number },
  k: number,
  metric: DistanceMetric = "l2",
  weightMode: KnnWeightMode = "uniform",
  numClasses = 3,
  eps = 1e-4,
): KnnPrediction {
  const scores = new Array<number>(numClasses).fill(0);
  if (train.length === 0 || k <= 0) {
    return {
      predictedClass: 0,
      classScores: scores,
      probabilities: scores,
      neighbors: [],
      kthDistance: 0,
    };
  }

  const kEff = Math.min(Math.max(1, Math.round(k)), train.length);
  const withDist = train.map((pt) => {
    const distance =
      metric === "l2"
        ? Math.hypot(query.x - pt.x, query.y - pt.y)
        : Math.abs(query.x - pt.x) + Math.abs(query.y - pt.y);
    return { point: pt, distance };
  });

  withDist.sort((a, b) => a.distance - b.distance);
  const topK = withDist.slice(0, kEff);

  const neighbors: KnnNeighborInfo[] = topK.map(({ point, distance }) => {
    const weight = weightMode === "uniform" ? 1 : 1 / (distance * distance + eps);
    if (point.label >= 0 && point.label < numClasses) {
      scores[point.label] += weight;
    }
    return { point, distance, weight };
  });

  let bestClass = 0;
  for (let c = 1; c < numClasses; c++) {
    if (scores[c] > scores[bestClass]) bestClass = c;
  }

  const totalScore = scores.reduce((a, b) => a + b, 0);
  const probabilities =
    totalScore > 0 ? scores.map((s) => s / totalScore) : scores.map(() => 1 / numClasses);

  return {
    predictedClass: bestClass,
    classScores: scores,
    probabilities,
    neighbors,
    kthDistance: neighbors[neighbors.length - 1]?.distance ?? 0,
  };
}

/* ==========================================================================
   4. K-MEANS CLUSTERING: assignClusters, updateCentroids, kmeansObjective
   ========================================================================== */

export type Point2D = {
  id?: number;
  x: number;
  y: number;
};

/** Step 1 (Fix M, optimize Y): k* = argmin_k ||x_i - m_k||_2^2 */
export function assignClusters(points: Point2D[], centroids: Point2D[]): number[] {
  if (centroids.length === 0) return points.map(() => 0);
  return points.map((p) => {
    let bestK = 0;
    let bestDistSq = Infinity;
    for (let k = 0; k < centroids.length; k++) {
      const dx = p.x - centroids[k].x;
      const dy = p.y - centroids[k].y;
      const dSq = dx * dx + dy * dy;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bestK = k;
      }
    }
    return bestK;
  });
}

/** Step 2 (Fix Y, optimize M): m_k = mean of points assigned to cluster k */
export function updateCentroids(
  points: Point2D[],
  assignments: number[],
  currentCentroids: Point2D[],
): Point2D[] {
  const K = currentCentroids.length;
  const sumX = new Array<number>(K).fill(0);
  const sumY = new Array<number>(K).fill(0);
  const counts = new Array<number>(K).fill(0);

  for (let i = 0; i < points.length; i++) {
    const c = assignments[i];
    if (c >= 0 && c < K) {
      sumX[c] += points[i].x;
      sumY[c] += points[i].y;
      counts[c] += 1;
    }
  }

  return currentCentroids.map((old, k) =>
    counts[k] > 0
      ? { id: old.id, x: sumX[k] / counts[k], y: sumY[k] / counts[k] }
      : { ...old },
  );
}

/** Distortion objective L(Y, M) = sum_{i=1}^N ||x_i - m_{c_i}||_2^2 */
export function kmeansObjective(
  points: Point2D[],
  assignments: number[],
  centroids: Point2D[],
): number {
  if (centroids.length === 0 || points.length === 0) return 0;
  let total = 0;
  for (let i = 0; i < points.length; i++) {
    const c = assignments[i];
    const m = centroids[c];
    if (!m) continue;
    const dx = points[i].x - m.x;
    const dy = points[i].y - m.y;
    total += dx * dx + dy * dy;
  }
  return total;
}

/* ==========================================================================
   5. MULTINOMIAL NAIVE BAYES: Laplace Smoothing, Log-Likelihoods & Posteriors
   ========================================================================== */

export type MultinomialNBModel = {
  vocab: string[];
  /** Word token counts per class: classWordCounts[c][wordIdx] = N_{c,i} */
  classWordCounts: number[][];
};

export type MultinomialNBScore = {
  /** Conditional word probabilities theta_{c,i} = (N_{c,i} + alpha) / (N_c + V*alpha) */
  wordProbs: number[][];
  /** Per-word log-likelihood contributions x_i * ln(theta_{c,i}) */
  wordLogContributions: number[][];
  /** Unnormalized log-posteriors ln P(c) + sum_i x_i ln P(w_i | c) */
  logScores: number[];
  /** Normalized posterior probabilities P(c | x) */
  posteriors: number[];
  /** Predicted MAP class index */
  predictedClass: number;
  /** True when alpha = 0 causes at least one class probability to collapse to 0 */
  zeroCollapsed: boolean;
};

/**
 * Scores a document represented by word counts `docCounts` under 2-class (or C-class)
 * Multinomial Naive Bayes with Laplace smoothing parameter `alpha >= 0` and `priors`.
 */
export function scoreMultinomialNB(
  docCounts: number[],
  model: MultinomialNBModel,
  priors: number[],
  alpha = 1,
): MultinomialNBScore {
  const numClasses = model.classWordCounts.length;
  const V = model.vocab.length;
  const totalByClass = model.classWordCounts.map((counts) =>
    counts.reduce((acc, c) => acc + c, 0),
  );

  let zeroCollapsed = false;
  const wordProbs: number[][] = [];
  const wordLogContributions: number[][] = [];
  const logScores: number[] = [];

  for (let c = 0; c < numClasses; c++) {
    const Nc = totalByClass[c];
    const denom = Nc + V * alpha;
    const probsC: number[] = [];
    const contribC: number[] = [];
    let logSum = priors[c] > 0 ? Math.log(priors[c]) : -Infinity;

    for (let i = 0; i < V; i++) {
      const countInClass = model.classWordCounts[c][i] ?? 0;
      const theta = denom > 0 ? (countInClass + alpha) / denom : 0;
      probsC.push(theta);

      const x_i = docCounts[i] ?? 0;
      if (x_i > 0) {
        if (theta <= 0) {
          zeroCollapsed = true;
          contribC.push(-Infinity);
          logSum = -Infinity;
        } else {
          const term = x_i * Math.log(theta);
          contribC.push(term);
          logSum += term;
        }
      } else {
        contribC.push(0);
      }
    }

    wordProbs.push(probsC);
    wordLogContributions.push(contribC);
    logScores.push(logSum);
  }

  // Normalize logScores via log-sum-exp; handle all -Infinity gracefully
  const finiteLogs = logScores.filter((v) => Number.isFinite(v));
  let posteriors: number[];
  if (finiteLogs.length === 0) {
    // Both classes collapsed to 0 (0/0 indeterminate when unseen word & alpha=0)
    posteriors = priors.map(() => NaN);
  } else {
    const maxLog = Math.max(...finiteLogs);
    const exps = logScores.map((v) => (Number.isFinite(v) ? Math.exp(v - maxLog) : 0));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    posteriors = exps.map((e) => e / sumExp);
  }

  let predictedClass = 0;
  for (let c = 1; c < numClasses; c++) {
    if ((logScores[c] ?? -Infinity) > (logScores[predictedClass] ?? -Infinity)) {
      predictedClass = c;
    }
  }

  return {
    wordProbs,
    wordLogContributions,
    logScores,
    posteriors,
    predictedClass,
    zeroCollapsed,
  };
}
