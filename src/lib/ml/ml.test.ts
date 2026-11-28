import { describe, expect, it } from "vitest";
import { dot, matMul, solve, transpose } from "./matrix";
import { fitNormalEquation, lossGradient, mseLoss, residuals } from "./linearRegression";
import { gdStep, momentumStep, objectives, runGD, statusOf } from "./gradientDescent";

describe("matrix", () => {
  it("computes dot products and transposes", () => {
    expect(dot([1, 2, 3], [4, 5, 6])).toBe(32);
    expect(transpose([[1, 2, 3]])).toEqual([[1], [2], [3]]);
    expect(matMul([[1, 2]], [[3], [4]])).toEqual([[11]]);
  });

  it("solves linear systems and detects singular matrices", () => {
    const x = solve([[2, 1], [1, 3]], [3, 5])!;
    expect(x[0]).toBeCloseTo(0.8);
    expect(x[1]).toBeCloseTo(1.4);
    expect(solve([[1, 2], [2, 4]], [1, 2])).toBeNull();
  });
});

describe("linear regression", () => {
  const line = [0, 1, 2, 3, 4].map((x) => ({ x, y: 2 * x + 1 }));

  it("recovers an exact line with the normal equation", () => {
    const w = fitNormalEquation(line)!;
    expect(w.w1).toBeCloseTo(2);
    expect(w.w0).toBeCloseTo(1);
    expect(mseLoss(line, w)).toBeCloseTo(0);
  });

  it("returns null when the problem is underdetermined", () => {
    expect(fitNormalEquation([{ x: 1, y: 1 }])).toBeNull();
    expect(fitNormalEquation([{ x: 1, y: 1 }, { x: 1, y: 3 }])).toBeNull();
  });

  it("computes loss, residuals and a zero gradient at the optimum", () => {
    const pts = [{ x: 0, y: 0 }, { x: 1, y: 2 }, { x: 2, y: 1 }];
    const w = fitNormalEquation(pts)!;
    const g = lossGradient(pts, w);
    expect(g.w0).toBeCloseTo(0);
    expect(g.w1).toBeCloseTo(0);
    expect(residuals(pts, { w0: 0, w1: 0 })).toEqual([0, 2, 1]);
    expect(mseLoss(pts, { w0: 0, w1: 0 })).toBeCloseTo(5 / 6);
  });
});

describe("gradient descent", () => {
  const book = objectives.find((o) => o.id === "book")!;

  it("applies the update rule θ ← θ − η∇J", () => {
    expect(gdStep([1, 2], [10, -10], 0.1)).toEqual([0, 3]);
  });

  it("applies the momentum update", () => {
    const r = momentumStep([1], [0.5], [2], 0.1, 0.9);
    expect(r.velocity[0]).toBeCloseTo(0.65);
    expect(r.theta[0]).toBeCloseTo(0.35);
  });

  it("converges on x² + 5sin(x) to x ≈ −1.11", () => {
    const { path, status } = runGD(book, [5], 0.1);
    expect(status).toBe("converged");
    expect(path[path.length - 1][0]).toBeCloseTo(-1.11, 2);
  });

  it("diverges with a learning rate that is too large", () => {
    const { status } = runGD(book, [5], 0.9);
    expect(["diverged", "max-iter"]).toContain(status);
  });

  it("reports status correctly", () => {
    expect(statusOf([0], [0], 1)).toBe("converged");
    expect(statusOf([1e6], [1], 1)).toBe("diverged");
    expect(statusOf([1], [1], 1)).toBe("running");
  });

  it("momentum reaches the minimum of the narrow valley", () => {
    const valley = objectives.find((o) => o.id === "narrow-valley")!;
    const { path, status } = runGD(valley, [-5.2, 2.6], 0.05, { gamma: 0.8 });
    expect(status).toBe("converged");
    const last = path[path.length - 1];
    expect(Math.abs(last[0])).toBeLessThan(0.01);
    expect(Math.abs(last[1])).toBeLessThan(0.01);
  });
});
