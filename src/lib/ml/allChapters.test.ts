import { describe, expect, it } from "vitest";
import katex from "katex";
import { allChapters, parts, readyCount } from "@/data/curriculum";
import {
  bayesPosterior,
  bernoulliMap,
  bernoulliMle,
  centralDiffGrad,
  det2,
  eigen2,
  lpNorm,
  quadraticForm,
  quadraticGrad,
} from "./g1";
import {
  assignClusters,
  fitPolynomialRidge,
  kmeansObjective,
  knnClassify,
  predictPolynomial,
  squaredEuclideanVectorized,
  updateCentroids,
  zScoreStandardize,
} from "./g2";
import {
  adamStep,
  binaryCrossEntropy,
  createAdamState,
  plaStep,
  sigmoid,
  sigmoidDerivative,
} from "./g3";
import { fitLDA2D, fitPCA2D, projectPCA2D, svd2x2 } from "./g4";
import {
  analyze1DLagrangian,
  evaluateJensen,
  solveLinearSVM,
  solvePolygonQP,
} from "./g5";
import {
  accuracy,
  confusionMatrix,
  convolve2D,
  entropy,
  f1Score,
  informationGain,
  multiclassHingeLoss,
  outputSize,
  precision,
  predictKernelSvm,
  recall,
  softmaxProbs,
  trainKernelSvm,
} from "./g6";

describe("curriculum & keyFormulas KaTeX validity", () => {
  it("contains all 9 parts and 33 ready chapters", () => {
    expect(parts.length).toBe(9);
    expect(allChapters.length).toBe(33);
    expect(readyCount).toBe(33);
  });

  it("compiles every curriculum keyFormula with strict KaTeX without error", () => {
    for (const ch of allChapters) {
      expect(ch.keyFormulas.length).toBeGreaterThan(0);
      for (const tex of ch.keyFormulas) {
        expect(() => katex.renderToString(tex, { throwOnError: true, strict: "ignore" })).not.toThrow();
      }
    }
  });
});

describe("g1: Math foundations (Linear Algebra, Matrix Calculus, Probability, MLE/MAP)", () => {
  it("computes 2x2 determinant, eigenvalues, and Lp norms", () => {
    expect(det2([[3, 1], [1, 3]])).toBeCloseTo(8);
    const eig = eigen2([[3, 1], [1, 3]]);
    expect(eig.real).toBe(true);
    expect(eig.values?.[0]).toBeCloseTo(4);
    expect(eig.values?.[1]).toBeCloseTo(2);
    expect(lpNorm([3, -4], 1)).toBe(7);
    expect(lpNorm([3, -4], 2)).toBeCloseTo(5);
    expect(lpNorm([3, -4], "inf")).toBe(4);
  });

  it("matches analytical quadratic gradient with central finite difference", () => {
    const A: [[number, number], [number, number]] = [[4, 1], [3, 2]];
    const b: [number, number] = [-1, 2];
    const x: [number, number] = [1.5, -0.8];
    const gExact = quadraticGrad(A, b, x);
    const gNum = centralDiffGrad((v) => quadraticForm(A, b, [v[0], v[1]]), x, 1e-5);
    expect(gExact[0]).toBeCloseTo(gNum[0], 6);
    expect(gExact[1]).toBeCloseTo(gNum[1], 6);
  });

  it("computes Bayes posterior & Bernoulli MLE/MAP accurately", () => {
    expect(bayesPosterior(0.01, 0.99, 0.01)).toBeCloseTo(0.5, 2);
    expect(bernoulliMle(7, 10)).toBeCloseTo(0.7);
    expect(bernoulliMap(7, 10, 3, 3)).toBeCloseTo((7 + 2) / (10 + 4));
  });
});

describe("g2: Scaling, Ridge, KNN, K-means", () => {
  it("standardizes Z-score to zero mean and unit std", () => {
    const res = zScoreStandardize([2, 4, 4, 4, 5, 5, 7, 9]);
    const mean = res.scaled.reduce((s, v) => s + v, 0) / res.scaled.length;
    expect(mean).toBeCloseTo(0);
    expect(res.std).toBeCloseTo(2);
  });

  it("fits polynomial ridge regression and shrinks weights as lambda grows", () => {
    const pts = [
      { x: -1, y: 1 },
      { x: 0, y: 0 },
      { x: 1, y: 1 },
      { x: 2, y: 4 },
    ];
    const w0 = fitPolynomialRidge(pts, 2, 0)!;
    expect(predictPolynomial(w0, 3)).toBeCloseTo(9, 2);
    const wReg = fitPolynomialRidge(pts, 2, 10)!;
    expect(Math.abs(wReg[2])).toBeLessThan(Math.abs(w0[2]));
  });

  it("computes vectorized squared Euclidean distances & KNN classification", () => {
    const d2 = squaredEuclideanVectorized([1, 2], [[1, 2], [4, 6]]);
    expect(d2[0]).toBeCloseTo(0);
    expect(d2[1]).toBeCloseTo(25);
    const res = knnClassify(
      [
        { x: 0, y: 0, label: 0 },
        { x: 0.2, y: 0.1, label: 0 },
        { x: 5, y: 5, label: 1 },
      ],
      { x: 0.1, y: 0.1 },
      3,
    );
    expect(res.predictedClass).toBe(0);
  });

  it("monotonically decreases K-means distortion objective", () => {
    const pts = [
      { x: 0, y: 0 },
      { x: 0.5, y: 0.2 },
      { x: 5, y: 5 },
      { x: 5.4, y: 4.8 },
    ];
    const initC = [{ x: 0, y: 5 }, { x: 5, y: 0 }];
    const a1 = assignClusters(pts, initC);
    const j1 = kmeansObjective(pts, a1, initC);
    const c2 = updateCentroids(pts, a1, initC);
    const j2 = kmeansObjective(pts, a1, c2);
    expect(j2).toBeLessThanOrEqual(j1);
  });
});

describe("g3: Adam, PLA, Sigmoid & Logistic", () => {
  it("takes bias-corrected Adam step toward optimum", () => {
    const st0 = createAdamState([2, -2]);
    const st1 = adamStep(st0, [4, -4], 0.1);
    expect(st1.theta[0]).toBeCloseTo(1.9, 3);
    expect(st1.theta[1]).toBeCloseTo(-1.9, 3);
  });

  it("verifies sigmoid derivative and PLA update", () => {
    expect(sigmoid(0)).toBeCloseTo(0.5);
    expect(sigmoidDerivative(0)).toBeCloseTo(0.25);
    expect(binaryCrossEntropy([1, 0], [0.9, 0.1])).toBeLessThan(0.15);
    const step = plaStep([{ x1: 2, x2: 1, y: 1 }], [0, -1, 0]);
    expect(step.updatedIndex).toBe(0);
    expect(step.misclassifiedAfter.length).toBe(0);
  });
});

describe("g4: SVD, PCA, and LDA", () => {
  it("reconstructs 2x2 matrix via SVD U * Sigma * V^T", () => {
    const A: [[number, number], [number, number]] = [[3, 1], [1, 2]];
    const { U, S, V } = svd2x2(A);
    expect(S[0]).toBeGreaterThanOrEqual(S[1]);
    expect(S[1]).toBeGreaterThan(0);
    const a00 = U[0][0] * S[0] * V[0][0] + U[0][1] * S[1] * V[0][1];
    expect(a00).toBeCloseTo(3, 4);
  });

  it("verifies PCA variance + reconstruction MSE equals total trace(S)", () => {
    const pts = [
      { x: 1, y: 1.2 },
      { x: 2, y: 1.9 },
      { x: 3, y: 3.1 },
      { x: 4, y: 4.0 },
    ];
    const model = fitPCA2D(pts);
    const proj = projectPCA2D(pts, 0.4, model);
    expect(proj.projectedVariance + proj.reconstructionMSE).toBeCloseTo(model.totalVariance, 5);
  });

  it("computes LDA direction separating two shifted classes", () => {
    const c1 = [
      { x: 0, y: 1.2 },
      { x: 1, y: 1.8 },
      { x: 2, y: 3.1 },
      { x: 1.5, y: 2.8 },
    ];
    const c2 = [
      { x: 3, y: 0.1 },
      { x: 4, y: 1.3 },
      { x: 5, y: 1.9 },
      { x: 4.5, y: 1.2 },
    ];
    const lda = fitLDA2D(c1, c2);
    expect(lda.maxFisherJ).toBeGreaterThan(1);
  });
});

describe("g5: Convexity, Polygon QP, Duality KKT & Linear SVM", () => {
  it("verifies Jensen's inequality on x^2 and strong duality with KKT slackness", () => {
    const j = evaluateJensen((x) => x * x, -1, 3, 0.4);
    expect(j.holds).toBe(true);
    expect(j.gap).toBeGreaterThan(0);

    const kkt = analyze1DLagrangian(2.2, 1.0, 2.4);
    expect(kkt.strongDualityGap).toBeCloseTo(0);
    expect(kkt.complementarySlackness).toBeCloseTo(0);
  });

  it("projects outside point onto convex polygon and solves Linear SVM", () => {
    const box = [
      { a1: 1, a2: 0, b: 2 },
      { a1: -1, a2: 0, b: 0 },
      { a1: 0, a2: 1, b: 2 },
      { a1: 0, a2: -1, b: 0 },
    ];
    const qp = solvePolygonQP({ x: 5, y: 1 }, box)!;
    expect(qp.xStar.x).toBeCloseTo(2, 4);
    expect(qp.xStar.y).toBeCloseTo(1, 4);

    const svm = solveLinearSVM(
      [
        { x1: 0, x2: 0, y: -1 },
        { x1: 2, x2: 0, y: 1 },
        { x1: 0, x2: 2, y: -1 },
        { x1: 2, x2: 2, y: 1 },
      ],
      100,
    )!;
    expect(svm.marginWidth).toBeCloseTo(2, 2);
  });
});

describe("g6: Kernel SVM, Multiclass Hinge, Metrics, ID3 & 2D Convolution", () => {
  it("separates XOR with RBF Kernel SVM", () => {
    const xor = [
      { x: [-1, -1], y: -1 as const },
      { x: [1, 1], y: -1 as const },
      { x: [-1, 1], y: 1 as const },
      { x: [1, -1], y: 1 as const },
    ];
    const model = trainKernelSvm(xor, 10, { type: "rbf", gamma: 1.0 });
    for (const p of xor) {
      expect(predictKernelSvm(model, p.x)).toBe(p.y);
    }
  });

  it("computes Multiclass Hinge, Softmax, Confusion Matrix, Entropy & 2D Conv", () => {
    expect(multiclassHingeLoss([3.5, 1.0, 0.5], 0, 1.0).loss).toBeCloseTo(0);
    const probs = softmaxProbs([1000, 1000]);
    expect(probs[0]).toBeCloseTo(0.5);

    const cm = confusionMatrix(
      [
        { score: 0.9, label: 1 },
        { score: 0.8, label: 0 },
        { score: 0.2, label: 1 },
        { score: 0.1, label: 0 },
      ],
      0.5,
    );
    expect(accuracy(cm)).toBeCloseTo(0.5);
    expect(precision(cm)).toBeCloseTo(0.5);
    expect(recall(cm)).toBeCloseTo(0.5);
    expect(f1Score(cm)).toBeCloseTo(0.5);

    expect(entropy([5, 5])).toBeCloseTo(1.0);
    expect(informationGain([9, 5], [[2, 3], [4, 0], [3, 2]])).toBeCloseTo(0.2467, 3);

    expect(outputSize(8, 3, 1, 1)).toBe(8);
    const out = convolve2D(
      [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
      ],
      [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
      ],
      0,
      1,
    );
    expect(out).toEqual([[5]]);
  });
});
