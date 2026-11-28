/**
 * Group G6 — Pure TypeScript ML & Math Engine:
 * 1. Kernel SVM (Dual SMO solver: RBF, Polynomial, Linear kernels)
 * 2. Multi-class SVM (Weston–Watkins Hinge Loss & Softmax Cross-Entropy)
 * 3. Classification Evaluation Metrics (Confusion Matrix, Precision, Recall, F1, TPR, FPR, ROC–AUC)
 * 4. Decision Trees ID3 (Shannon Entropy, Gini Impurity, Information Gain, Play-Tennis dataset)
 * 5. 2D Convolution & Max-Pooling Engine (Cross-correlation, Spatial Output Size, Standard 3x3 Filters)
 */

/* ============================================================================
 * 1. KERNEL SVM (DUAL SMO SOLVER)
 * ========================================================================== */

export type KernelType = "rbf" | "poly" | "linear";

export type KernelConfig = {
  type: KernelType;
  /** Bandwidth parameter γ > 0 for RBF and Polynomial kernels */
  gamma?: number;
  /** Polynomial degree d (default 2) */
  degree?: number;
  /** Inhomogeneous constant c0 in (c0 + γ x^T z)^d (default 1) */
  coef0?: number;
};

export type SvmPoint = {
  x: number[];
  y: 1 | -1;
};

export type KernelSvmModel = {
  alphas: number[];
  b: number;
  supportIndices: number[];
  points: SvmPoint[];
  config: KernelConfig;
  C: number;
};

/** Evaluate Mercer kernel k(x, z) for RBF, Polynomial, or Linear kernel. */
export function evalKernel(
  x: readonly number[],
  z: readonly number[],
  config: KernelConfig,
): number {
  const gamma = config.gamma ?? 1;
  if (config.type === "rbf") {
    let sqDist = 0;
    const len = Math.min(x.length, z.length);
    for (let i = 0; i < len; i++) {
      const d = x[i] - z[i];
      sqDist += d * d;
    }
    return Math.exp(-gamma * sqDist);
  }
  let dot = 0;
  const len = Math.min(x.length, z.length);
  for (let i = 0; i < len; i++) {
    dot += x[i] * z[i];
  }
  if (config.type === "linear") {
    return dot;
  }
  const degree = config.degree ?? 2;
  const coef0 = config.coef0 ?? 1;
  return Math.pow(coef0 + gamma * dot, degree);
}

/**
 * Deterministic Platt SMO solver for soft-margin Kernel SVM dual problem:
 *   max_α  ∑ α_n - 1/2 ∑∑ α_n α_m y_n y_m k(x_n, x_m)
 *   s.t.   0 <= α_n <= C,  ∑ α_n y_n = 0
 */
export function trainKernelSvm(
  points: readonly SvmPoint[],
  C = 1.0,
  config: KernelConfig = { type: "rbf", gamma: 1.0 },
  maxPasses = 25,
  tol = 1e-3,
): KernelSvmModel {
  const N = points.length;
  const clonedPoints: SvmPoint[] = points.map((p) => ({ x: [...p.x], y: p.y }));
  if (N === 0) {
    return { alphas: [], b: 0, supportIndices: [], points: clonedPoints, config, C };
  }

  // Precompute Gram matrix K_{ij} = k(x_i, x_j)
  const K: number[][] = Array.from({ length: N }, (_, i) =>
    Array.from({ length: N }, (__, j) => evalKernel(clonedPoints[i].x, clonedPoints[j].x, config)),
  );

  const alphas = new Array<number>(N).fill(0);
  let b = 0;

  const evalF = (idx: number): number => {
    let sum = b;
    const row = K[idx];
    for (let n = 0; n < N; n++) {
      if (alphas[n] > 0) {
        sum += alphas[n] * clonedPoints[n].y * row[n];
      }
    }
    return sum;
  };

  let passes = 0;
  let totalIters = 0;
  const maxTotalIters = Math.max(200, N * 35);

  while (passes < maxPasses && totalIters < maxTotalIters) {
    let numChanged = 0;
    totalIters++;

    for (let i = 0; i < N; i++) {
      const yi = clonedPoints[i].y;
      const Ei = evalF(i) - yi;
      const ai = alphas[i];

      const violatesKKT =
        (yi * Ei < -tol && ai < C - 1e-9) || (yi * Ei > tol && ai > 1e-9);

      if (!violatesKKT) continue;

      // Deterministic heuristic: try j maximizing |Ei - Ej|, then deterministic cyclic fallback
      let bestJ = -1;
      let maxDeltaE = -1;
      for (let cand = 0; cand < N; cand++) {
        if (cand === i) continue;
        const Ec = evalF(cand) - clonedPoints[cand].y;
        const dE = Math.abs(Ei - Ec);
        if (dE > maxDeltaE) {
          maxDeltaE = dE;
          bestJ = cand;
        }
      }

      const tryPair = (j: number): boolean => {
        if (j < 0 || j === i) return false;
        const yj = clonedPoints[j].y;
        const Ej = evalF(j) - yj;
        const aiOld = alphas[i];
        const ajOld = alphas[j];

        let L: number;
        let H: number;
        if (yi !== yj) {
          L = Math.max(0, ajOld - aiOld);
          H = Math.min(C, C + ajOld - aiOld);
        } else {
          L = Math.max(0, aiOld + ajOld - C);
          H = Math.min(C, aiOld + ajOld);
        }
        if (H - L < 1e-10) return false;

        const eta = 2 * K[i][j] - K[i][i] - K[j][j];
        if (eta >= -1e-12) return false;

        let ajNew = ajOld - (yj * (Ei - Ej)) / eta;
        if (ajNew > H) ajNew = H;
        else if (ajNew < L) ajNew = L;

        if (Math.abs(ajNew - ajOld) < 1e-6) return false;

        const aiNew = aiOld + yi * yj * (ajOld - ajNew);
        alphas[i] = aiNew;
        alphas[j] = ajNew;

        const b1 =
          b -
          Ei -
          yi * (aiNew - aiOld) * K[i][i] -
          yj * (ajNew - ajOld) * K[i][j];
        const b2 =
          b -
          Ej -
          yi * (aiNew - aiOld) * K[i][j] -
          yj * (ajNew - ajOld) * K[j][j];

        if (aiNew > 1e-8 && aiNew < C - 1e-8) {
          b = b1;
        } else if (ajNew > 1e-8 && ajNew < C - 1e-8) {
          b = b2;
        } else {
          b = 0.5 * (b1 + b2);
        }
        return true;
      };

      let updated = tryPair(bestJ);
      if (!updated) {
        for (let offset = 1; offset < N; offset++) {
          const j = (i + offset) % N;
          if (tryPair(j)) {
            updated = true;
            break;
          }
        }
      }
      if (updated) numChanged++;
    }

    if (numChanged === 0) {
      passes++;
    } else {
      passes = 0;
    }
  }

  // Refine bias b using free support vectors (0 < α_n < C) if available
  const freeSV: number[] = [];
  const supportIndices: number[] = [];
  const svEps = 1e-5;
  for (let n = 0; n < N; n++) {
    if (alphas[n] > svEps) {
      supportIndices.push(n);
      if (alphas[n] < C - svEps) {
        freeSV.push(n);
      }
    }
  }

  const refSet = freeSV.length > 0 ? freeSV : supportIndices;
  if (refSet.length > 0) {
    let bSum = 0;
    for (const s of refSet) {
      let wx = 0;
      for (const m of supportIndices) {
        wx += alphas[m] * clonedPoints[m].y * K[m][s];
      }
      bSum += clonedPoints[s].y - wx;
    }
    b = bSum / refSet.length;
  }

  return {
    alphas,
    b,
    supportIndices,
    points: clonedPoints,
    config,
    C,
  };
}

/** Compute continuous decision value f(x) = ∑ α_n y_n k(x_n, x) + b. */
export function predictKernelSvmScore(
  model: KernelSvmModel,
  x: readonly number[],
): number {
  let sum = model.b;
  for (const idx of model.supportIndices) {
    const p = model.points[idx];
    sum += model.alphas[idx] * p.y * evalKernel(p.x, x, model.config);
  }
  return sum;
}

/** Predict binary class label sgn(f(x)) ∈ {-1, +1}. */
export function predictKernelSvm(
  model: KernelSvmModel,
  x: readonly number[],
): 1 | -1 {
  return predictKernelSvmScore(model, x) >= 0 ? 1 : -1;
}

/** Deterministic 2D nonlinear toy datasets in [-1.5, 1.5]^2. */
export function makeKernelDataset(
  kind: "circles" | "xor" | "moons",
  rand: () => number,
  nPerClass = 20,
): SvmPoint[] {
  const pts: SvmPoint[] = [];
  if (kind === "circles") {
    for (let i = 0; i < nPerClass; i++) {
      const a1 = (2 * Math.PI * i) / nPerClass + (rand() - 0.5) * 0.18;
      const r1 = 0.42 + (rand() - 0.5) * 0.14;
      pts.push({ x: [r1 * Math.cos(a1), r1 * Math.sin(a1)], y: 1 });

      const a2 = (2 * Math.PI * i) / nPerClass + 0.15 + (rand() - 0.5) * 0.18;
      const r2 = 1.08 + (rand() - 0.5) * 0.16;
      pts.push({ x: [r2 * Math.cos(a2), r2 * Math.sin(a2)], y: -1 });
    }
    return pts;
  }

  if (kind === "xor") {
    const centers: { cx: number; cy: number; y: 1 | -1 }[] = [
      { cx: 0.72, cy: 0.72, y: 1 },
      { cx: -0.72, cy: -0.72, y: 1 },
      { cx: -0.72, cy: 0.72, y: -1 },
      { cx: 0.72, cy: -0.72, y: -1 },
    ];
    const perQuad = Math.max(4, Math.floor(nPerClass / 2));
    for (const c of centers) {
      for (let i = 0; i < perQuad; i++) {
        const dx = (rand() + rand() - 1) * 0.42;
        const dy = (rand() + rand() - 1) * 0.42;
        pts.push({ x: [c.cx + dx, c.cy + dy], y: c.y });
      }
    }
    return pts;
  }

  // Two interleaving half-moons
  for (let i = 0; i < nPerClass; i++) {
    const t1 = (Math.PI * i) / Math.max(1, nPerClass - 1);
    const nx1 = (rand() - 0.5) * 0.16;
    const ny1 = (rand() - 0.5) * 0.16;
    pts.push({
      x: [Math.cos(t1) - 0.45 + nx1, Math.sin(t1) - 0.22 + ny1],
      y: 1,
    });

    const t2 = (Math.PI * i) / Math.max(1, nPerClass - 1);
    const nx2 = (rand() - 0.5) * 0.16;
    const ny2 = (rand() - 0.5) * 0.16;
    pts.push({
      x: [0.45 - Math.cos(t2) + nx2, 0.22 - Math.sin(t2) + ny2],
      y: -1,
    });
  }
  return pts;
}

/* ============================================================================
 * 2. MULTI-CLASS SVM (WESTON–WATKINS HINGE LOSS) VS SOFTMAX CROSS-ENTROPY
 * ========================================================================== */

export type MulticlassHingeResult = {
  /** Total Weston–Watkins loss L_n = ∑_{j != y} max(0, Δ - z_y + z_j) */
  loss: number;
  /** Per-class hinge violations m_j (0 for j === trueClass) */
  margins: number[];
  /** Gradient ∂L_n / ∂z_j wrt score vector z */
  gradScores: number[];
  /** Number of classes violating safety margin (j != y with m_j > 0) */
  violatingCount: number;
};

/**
 * Compute Multi-class SVM Weston–Watkins Hinge Loss and score gradient:
 *   L_n = ∑_{j != y_n} max(0, Δ - z_{y_n} + z_j)
 */
export function multiclassHingeLoss(
  scores: readonly number[],
  trueClass: number,
  delta = 1.0,
): MulticlassHingeResult {
  const C = scores.length;
  const zy = scores[trueClass] ?? 0;
  const margins = new Array<number>(C).fill(0);
  const gradScores = new Array<number>(C).fill(0);

  let loss = 0;
  let violatingCount = 0;

  for (let j = 0; j < C; j++) {
    if (j === trueClass) continue;
    const violation = Math.max(0, delta - zy + scores[j]);
    margins[j] = violation;
    if (violation > 0) {
      loss += violation;
      gradScores[j] = 1;
      violatingCount += 1;
    }
  }
  gradScores[trueClass] = -violatingCount;

  return { loss, margins, gradScores, violatingCount };
}

/**
 * Vectorized gradient ∂L_n / ∂W (shape d × C) given feature vector x and score vector z = W^T x.
 * Column j is x * gradScores[j]:
 *   - For j != y_n: 1(Δ - z_{y_n} + z_j > 0) * x
 *   - For j == y_n: -(∑_{k != y_n} 1(Δ - z_{y_n} + z_k > 0)) * x
 */
export function multiclassHingeGradW(
  x: readonly number[],
  scores: readonly number[],
  trueClass: number,
  delta = 1.0,
): number[][] {
  const { gradScores } = multiclassHingeLoss(scores, trueClass, delta);
  return x.map((xi) => gradScores.map((gj) => xi * gj));
}

/** Numerically stable Softmax probabilities p_j = exp(z_j - z_max) / ∑_k exp(z_k - z_max). */
export function softmaxProbs(scores: readonly number[]): number[] {
  if (scores.length === 0) return [];
  let maxScore = -Infinity;
  for (const s of scores) {
    if (s > maxScore) maxScore = s;
  }
  const exps = scores.map((s) => Math.exp(s - maxScore));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sumExp);
}

export type SoftmaxCEResult = {
  loss: number;
  probs: number[];
  gradScores: number[];
};

/** Compute Softmax Cross-Entropy loss -ln(p_{y_n}) and gradient (p - e_{y_n}). */
export function softmaxCrossEntropy(
  scores: readonly number[],
  trueClass: number,
): SoftmaxCEResult {
  const probs = softmaxProbs(scores);
  const py = Math.max(probs[trueClass] ?? 1e-15, 1e-15);
  const loss = -Math.log(py);
  const gradScores = probs.map((p, j) => (j === trueClass ? p - 1 : p));
  return { loss, probs, gradScores };
}

/* ============================================================================
 * 3. CLASSIFICATION EVALUATION METRICS & ROC–AUC
 * ========================================================================== */

export type ScoreLabel = {
  score: number;
  label: 0 | 1;
};

export type ConfusionMatrix = {
  TP: number;
  FP: number;
  FN: number;
  TN: number;
};

/**
 * Compute 2x2 Confusion Matrix either from:
 *  - (samples: ScoreLabel[], threshold?: number) where score >= threshold predicts 1, OR
 *  - (yTrue: readonly number[], yPred: readonly number[]) of binary 0/1 labels.
 */
export function confusionMatrix(
  samples: readonly ScoreLabel[],
  threshold?: number,
): ConfusionMatrix;
export function confusionMatrix(
  yTrue: readonly number[],
  yPred: readonly number[],
): ConfusionMatrix;
export function confusionMatrix(
  first: readonly ScoreLabel[] | readonly number[],
  second?: number | readonly number[],
): ConfusionMatrix {
  let TP = 0;
  let FP = 0;
  let FN = 0;
  let TN = 0;

  if (Array.isArray(second)) {
    const yTrue = first as readonly number[];
    const yPred = second as readonly number[];
    const len = Math.min(yTrue.length, yPred.length);
    for (let i = 0; i < len; i++) {
      const truth = yTrue[i] === 1;
      const pred = yPred[i] === 1;
      if (truth && pred) TP++;
      else if (!truth && pred) FP++;
      else if (truth && !pred) FN++;
      else TN++;
    }
    return { TP, FP, FN, TN };
  }

  const samples = first as readonly ScoreLabel[];
  const tau = typeof second === "number" ? second : 0.5;
  for (const s of samples) {
    const truth = s.label === 1;
    const pred = s.score >= tau;
    if (truth && pred) TP++;
    else if (!truth && pred) FP++;
    else if (truth && !pred) FN++;
    else TN++;
  }
  return { TP, FP, FN, TN };
}

/** Overall classification accuracy (TP + TN) / N. */
export function accuracy(cm: ConfusionMatrix): number {
  const total = cm.TP + cm.FP + cm.FN + cm.TN;
  return total === 0 ? 0 : (cm.TP + cm.TN) / total;
}

/** Precision = TP / (TP + FP). Returns 0 when TP + FP === 0. */
export function precision(cm: ConfusionMatrix): number {
  const denom = cm.TP + cm.FP;
  return denom === 0 ? 0 : cm.TP / denom;
}

/** Recall (Sensitivity / TPR) = TP / (TP + FN). Returns 0 when TP + FN === 0. */
export function recall(cm: ConfusionMatrix): number {
  const denom = cm.TP + cm.FN;
  return denom === 0 ? 0 : cm.TP / denom;
}

/** True Positive Rate (TPR = Recall) = TP / (TP + FN). */
export function tpr(cm: ConfusionMatrix): number {
  return recall(cm);
}

/** False Positive Rate (FPR = Fall-out) = FP / (FP + TN). */
export function fpr(cm: ConfusionMatrix): number {
  const denom = cm.FP + cm.TN;
  return denom === 0 ? 0 : cm.FP / denom;
}

/**
 * Harmonic mean F1 = 2 * P * R / (P + R).
 * Accepts either a ConfusionMatrix or explicit (precision, recall) numbers.
 */
export function f1Score(cm: ConfusionMatrix): number;
export function f1Score(precisionVal: number, recallVal: number): number;
export function f1Score(
  cmOrPrecision: ConfusionMatrix | number,
  recallVal?: number,
): number {
  const p =
    typeof cmOrPrecision === "number" ? cmOrPrecision : precision(cmOrPrecision);
  const r =
    typeof cmOrPrecision === "number" ? (recallVal ?? 0) : recall(cmOrPrecision);
  return p + r === 0 ? 0 : (2 * p * r) / (p + r);
}

export type RocPoint = {
  threshold: number;
  fpr: number;
  tpr: number;
};

/** Compute exact empirical ROC curve points sorted from (0,0) to (1,1). */
export function rocCurve(samples: readonly ScoreLabel[]): RocPoint[] {
  if (samples.length === 0) {
    return [
      { threshold: Infinity, fpr: 0, tpr: 0 },
      { threshold: -Infinity, fpr: 1, tpr: 1 },
    ];
  }

  const uniqueScores = Array.from(new Set(samples.map((s) => s.score))).sort(
    (a, b) => b - a,
  );
  const thresholds = [
    uniqueScores[0] + 1,
    ...uniqueScores,
    uniqueScores[uniqueScores.length - 1] - 1,
  ];

  return thresholds.map((tau) => {
    const cm = confusionMatrix(samples, tau);
    return {
      threshold: tau,
      fpr: fpr(cm),
      tpr: tpr(cm),
    };
  });
}

/** Compute exact Area Under the ROC Curve (ROC–AUC) via the trapezoidal rule. */
export function rocAuc(samples: readonly ScoreLabel[]): number {
  const pts = rocCurve(samples);
  let area = 0;
  for (let i = 1; i < pts.length; i++) {
    const dx = pts[i].fpr - pts[i - 1].fpr;
    const avgY = 0.5 * (pts[i].tpr + pts[i - 1].tpr);
    area += dx * avgY;
  }
  return Math.max(0, Math.min(1, area));
}

/* ============================================================================
 * 4. DECISION TREES ID3 (SHANNON ENTROPY, GINI, INFORMATION GAIN)
 * ========================================================================== */

/**
 * Shannon Entropy in bits: H(S) = -∑_{c=1}^C p_c log_2(p_c), with 0 log_2(0) = 0.
 * Accepts non-negative class counts (or probabilities).
 */
export function entropy(counts: readonly number[]): number {
  let total = 0;
  for (const c of counts) {
    if (c > 0) total += c;
  }
  if (total <= 0) return 0;

  let h = 0;
  for (const c of counts) {
    if (c > 0) {
      const p = c / total;
      h -= p * Math.log2(p);
    }
  }
  return h;
}

/** Binary Shannon entropy H(p) = -p log_2(p) - (1-p) log_2(1-p) for p ∈ [0, 1]. */
export function binaryEntropy(p: number): number {
  if (p <= 0 || p >= 1) return 0;
  return -p * Math.log2(p) - (1 - p) * Math.log2(1 - p);
}

/**
 * Gini impurity: G(S) = 1 - ∑_{c=1}^C p_c^2.
 * Accepts non-negative class counts (or probabilities).
 */
export function gini(counts: readonly number[]): number {
  let total = 0;
  for (const c of counts) {
    if (c > 0) total += c;
  }
  if (total <= 0) return 0;

  let sumSq = 0;
  for (const c of counts) {
    if (c > 0) {
      const p = c / total;
      sumSq += p * p;
    }
  }
  return 1 - sumSq;
}

/**
 * Information Gain:
 *   IG(S, A) = H(S) - ∑_v (|S_v| / |S|) H(S_v)
 */
export function informationGain(
  parentCounts: readonly number[],
  childPartitions: readonly (readonly number[])[],
): number {
  let parentTotal = 0;
  for (const c of parentCounts) {
    if (c > 0) parentTotal += c;
  }
  if (parentTotal <= 0) return 0;

  const hParent = entropy(parentCounts);
  let remainder = 0;
  for (const child of childPartitions) {
    let childTotal = 0;
    for (const c of child) {
      if (c > 0) childTotal += c;
    }
    if (childTotal > 0) {
      remainder += (childTotal / parentTotal) * entropy(child);
    }
  }
  return hParent - remainder;
}

export type TennisAttributeKey = "outlook" | "temp" | "humidity" | "wind";

export type TennisRow = {
  day: number;
  outlook: "Nắng" | "Nhiều mây" | "Mưa";
  temp: "Nóng" | "Ấm" | "Mát";
  humidity: "Cao" | "Bình thường";
  wind: "Yếu" | "Mạnh";
  play: "Có" | "Không";
};

/** Classic 14-day Play-Tennis dataset (Quinlan 1986 & machinelearningcoban.com). */
export const PLAY_TENNIS_DATA: readonly TennisRow[] = [
  { day: 1, outlook: "Nắng", temp: "Nóng", humidity: "Cao", wind: "Yếu", play: "Không" },
  { day: 2, outlook: "Nắng", temp: "Nóng", humidity: "Cao", wind: "Mạnh", play: "Không" },
  { day: 3, outlook: "Nhiều mây", temp: "Nóng", humidity: "Cao", wind: "Yếu", play: "Có" },
  { day: 4, outlook: "Mưa", temp: "Ấm", humidity: "Cao", wind: "Yếu", play: "Có" },
  { day: 5, outlook: "Mưa", temp: "Mát", humidity: "Bình thường", wind: "Yếu", play: "Có" },
  { day: 6, outlook: "Mưa", temp: "Mát", humidity: "Bình thường", wind: "Mạnh", play: "Không" },
  { day: 7, outlook: "Nhiều mây", temp: "Mát", humidity: "Bình thường", wind: "Mạnh", play: "Có" },
  { day: 8, outlook: "Nắng", temp: "Ấm", humidity: "Cao", wind: "Yếu", play: "Không" },
  { day: 9, outlook: "Nắng", temp: "Mát", humidity: "Bình thường", wind: "Yếu", play: "Có" },
  { day: 10, outlook: "Mưa", temp: "Ấm", humidity: "Bình thường", wind: "Yếu", play: "Có" },
  { day: 11, outlook: "Nắng", temp: "Ấm", humidity: "Bình thường", wind: "Mạnh", play: "Có" },
  { day: 12, outlook: "Nhiều mây", temp: "Ấm", humidity: "Cao", wind: "Mạnh", play: "Có" },
  { day: 13, outlook: "Nhiều mây", temp: "Nóng", humidity: "Bình thường", wind: "Yếu", play: "Có" },
  { day: 14, outlook: "Mưa", temp: "Ấm", humidity: "Cao", wind: "Mạnh", play: "Không" },
];

export type BranchSummary = {
  value: string;
  yes: number;
  no: number;
  total: number;
  weight: number;
  entropy: number;
  gini: number;
  days: number[];
};

export type AttributeSplitSummary = {
  attr: TennisAttributeKey;
  parentYes: number;
  parentNo: number;
  parentEntropy: number;
  remainder: number;
  ig: number;
  branches: BranchSummary[];
};

/** Summarize child branches, entropies, weighted remainder, and IG for an ID3 candidate split. */
export function summarizeTennisSplit(
  rows: readonly TennisRow[],
  attr: TennisAttributeKey,
): AttributeSplitSummary {
  const N = rows.length;
  const parentYes = rows.filter((r) => r.play === "Có").length;
  const parentNo = N - parentYes;
  const parentCounts = [parentYes, parentNo];
  const parentEntropy = entropy(parentCounts);

  const orderMap: Record<TennisAttributeKey, readonly string[]> = {
    outlook: ["Nắng", "Nhiều mây", "Mưa"],
    temp: ["Nóng", "Ấm", "Mát"],
    humidity: ["Cao", "Bình thường"],
    wind: ["Yếu", "Mạnh"],
  };

  const branches: BranchSummary[] = orderMap[attr].map((val) => {
    const matching = rows.filter((r) => r[attr] === val);
    const yes = matching.filter((r) => r.play === "Có").length;
    const no = matching.length - yes;
    const total = matching.length;
    const h = entropy([yes, no]);
    const g = gini([yes, no]);
    return {
      value: val,
      yes,
      no,
      total,
      weight: N > 0 ? total / N : 0,
      entropy: h,
      gini: g,
      days: matching.map((r) => r.day),
    };
  });

  const ig = informationGain(
    parentCounts,
    branches.map((b) => [b.yes, b.no]),
  );
  const remainder = parentEntropy - ig;

  return {
    attr,
    parentYes,
    parentNo,
    parentEntropy,
    remainder,
    ig,
    branches,
  };
}

/* ============================================================================
 * 5. 2D CONVOLUTION & MAX-POOLING ENGINE
 * ========================================================================== */

/** Spatial output size: floor((wIn - f + 2*padding) / stride) + 1. */
export function outputSize(
  wIn: number,
  f: number,
  padding = 0,
  stride = 1,
): number {
  return Math.floor((wIn - f + 2 * padding) / stride) + 1;
}

/** Zero-pad (or constant-pad) a 2D matrix symmetrically by `padding` on all 4 sides. */
export function pad2D(
  input: readonly (readonly number[])[],
  padding: number,
  padValue = 0,
): number[][] {
  const hIn = input.length;
  const wIn = hIn > 0 ? input[0].length : 0;
  if (padding <= 0) {
    return input.map((row) => [...row]);
  }
  const hPad = hIn + 2 * padding;
  const wPad = wIn + 2 * padding;
  const out: number[][] = Array.from({ length: hPad }, () =>
    new Array<number>(wPad).fill(padValue),
  );
  for (let r = 0; r < hIn; r++) {
    for (let c = 0; c < wIn; c++) {
      out[r + padding][c + padding] = input[r][c];
    }
  }
  return out;
}

/**
 * 2D CNN Cross-Correlation / Convolution:
 *   Y[i][j] = ∑_{u=0}^{F_h-1} ∑_{v=0}^{F_w-1} X_pad[i*stride + u][j*stride + v] * K[u][v]
 */
export function convolve2D(
  input: readonly (readonly number[])[],
  kernel: readonly (readonly number[])[],
  padding = 0,
  stride = 1,
): number[][] {
  const hIn = input.length;
  const wIn = hIn > 0 ? input[0].length : 0;
  const fH = kernel.length;
  const fW = fH > 0 ? kernel[0].length : 0;
  if (hIn === 0 || wIn === 0 || fH === 0 || fW === 0) return [];

  const hOut = outputSize(hIn, fH, padding, stride);
  const wOut = outputSize(wIn, fW, padding, stride);
  if (hOut <= 0 || wOut <= 0) return [];

  const padded = pad2D(input, padding, 0);
  const out: number[][] = Array.from({ length: hOut }, () =>
    new Array<number>(wOut).fill(0),
  );

  for (let i = 0; i < hOut; i++) {
    const r0 = i * stride;
    for (let j = 0; j < wOut; j++) {
      const c0 = j * stride;
      let acc = 0;
      for (let u = 0; u < fH; u++) {
        const pRow = padded[r0 + u];
        const kRow = kernel[u];
        for (let v = 0; v < fW; v++) {
          acc += pRow[c0 + v] * kRow[v];
        }
      }
      out[i][j] = acc;
    }
  }
  return out;
}

/**
 * 2D Max-Pooling over sliding window of size `poolSize × poolSize` with `stride` and optional `padding`.
 */
export function maxPool2D(
  input: readonly (readonly number[])[],
  poolSize = 2,
  stride = poolSize,
  padding = 0,
): number[][] {
  const hIn = input.length;
  const wIn = hIn > 0 ? input[0].length : 0;
  if (hIn === 0 || wIn === 0 || poolSize <= 0) return [];

  const hOut = outputSize(hIn, poolSize, padding, stride);
  const wOut = outputSize(wIn, poolSize, padding, stride);
  if (hOut <= 0 || wOut <= 0) return [];

  const padded = pad2D(input, padding, -Infinity);
  const out: number[][] = Array.from({ length: hOut }, () =>
    new Array<number>(wOut).fill(0),
  );

  for (let i = 0; i < hOut; i++) {
    const r0 = i * stride;
    for (let j = 0; j < wOut; j++) {
      const c0 = j * stride;
      let best = -Infinity;
      for (let u = 0; u < poolSize; u++) {
        for (let v = 0; v < poolSize; v++) {
          const val = padded[r0 + u][c0 + v];
          if (val > best) best = val;
        }
      }
      out[i][j] = best;
    }
  }
  return out;
}

export type FilterPresetKey =
  | "sobelX"
  | "sobelY"
  | "laplacian"
  | "sharpen"
  | "boxBlur"
  | "identity";

/** Standard 3×3 image processing / CNN filters. */
export const CNN_KERNELS: Record<FilterPresetKey, readonly (readonly number[])[]> = {
  identity: [
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0],
  ],
  boxBlur: [
    [1 / 9, 1 / 9, 1 / 9],
    [1 / 9, 1 / 9, 1 / 9],
    [1 / 9, 1 / 9, 1 / 9],
  ],
  sharpen: [
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0],
  ],
  sobelX: [
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
  ],
  sobelY: [
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1],
  ],
  laplacian: [
    [-1, -1, -1],
    [-1, 8, -1],
    [-1, -1, -1],
  ],
};
