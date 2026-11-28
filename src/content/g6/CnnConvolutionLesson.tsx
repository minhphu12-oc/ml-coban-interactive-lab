"use client";

import { useEffect, useMemo, useState } from "react";
import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { Callout, P } from "@/components/lesson/Lesson";
import { LabButton, LabShell, Segmented } from "@/components/lab/LabShell";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";
import { useActiveToken, useLiveStore } from "@/components/math/LiveStore";
import {
  CNN_KERNELS,
  convolve2D,
  maxPool2D,
  outputSize,
  pad2D,
  type FilterPresetKey,
} from "@/lib/ml/g6";
import { clamp, fmt } from "@/lib/util";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const GREEN = "var(--green)";
const PURPLE = "var(--purple)";
const AMBER = "var(--amber)";
const INK = "var(--ink)";

type InputPatternKey = "letterT" | "diagonal" | "square";

const INPUT_PATTERNS: Record<InputPatternKey, number[][]> = {
  letterT: [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 0],
    [0, 0, 0, 1, 1, 0, 0, 0],
    [0, 0, 0, 1, 1, 0, 0, 0],
    [0, 0, 0, 1, 1, 0, 0, 0],
    [0, 0, 0, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
  ],
  diagonal: [
    [1, 1, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 0],
    [0, 0, 1, 1, 1, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 1, 1],
  ],
  square: [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 0, 0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0, 0, 1, 0],
    [0, 1, 1, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
  ],
};

const FILTER_LABELS: Record<Exclude<FilterPresetKey, "identity">, string> = {
  sobelX: "Dò cạnh dọc Sobel X",
  sobelY: "Dò cạnh ngang Sobel Y",
  laplacian: "Viền Laplacian",
  sharpen: "Làm nét Sharpen",
  boxBlur: "Làm mờ Box Blur",
};

const tokens: Record<string, TokenInfo> = {
  Yij: {
    label: "Phần tử Bản đồ đặc trưng Y_{i,j}",
    desc: "Giá trị kích hoạt tại hàng i, cột j của Feature Map đầu ra — bằng tổng tích từng phần tử giữa vùng cảm thụ 3×3 và bộ lọc K.",
    live: "curY",
    color: GREEN,
  },
  rf: {
    label: "Vùng cảm thụ cục bộ X_{iS+u, jS+v}",
    desc: "Cửa sổ con F×F trên ảnh đầu vào (đã đệm viền P) mà nơ-ron tại (i, j) 'nhìn thấy'.",
    live: "curCoord",
    color: ACCENT,
  },
  Kuv: {
    label: "Bộ lọc (Kernel / Filter) K_{u,v}",
    desc: "Ma trận trọng số nhỏ F×F trượt qua toàn bộ bức ảnh để dò tìm một mẫu hình cục bộ (cạnh dọc, cạnh ngang, góc, kết cấu).",
    live: "filterName",
    color: PURPLE,
  },
  Wout: {
    label: "Kích thước không gian đầu ra W_out",
    desc: "Chiều rộng (và chiều cao) của Feature Map sau phép tích chập.",
    live: "outDim",
    color: GREEN,
  },
  Win: {
    label: "Kích thước đầu vào W_in",
    desc: "Chiều rộng (hoặc chiều cao) ban đầu của ma trận ảnh chưa đệm viền (ở Lab là 8×8).",
    live: "inDim",
    color: INK,
  },
  Fsize: {
    label: "Kích thước bộ lọc F",
    desc: "Cạnh của cửa sổ trượt vuông F×F (thường là số lẻ 3, 5, 7 để có tâm đối xứng rõ ràng).",
    live: "fSize",
    color: PURPLE,
  },
  padTok: {
    label: "Đệm viền bằng không P (Zero-Padding)",
    desc: "Số vòng số 0 bọc quanh rìa ảnh để giữ thông tin biên ảnh và tránh làm co nhỏ kích thước Feature Map.",
    live: "padVal",
    color: AMBER,
  },
  strideTok: {
    label: "Bước trượt S (Stride)",
    desc: "Số ô mà cửa sổ Kernel nhảy qua sau mỗi phép nhân tích vô hướng; S = 2 làm giảm một nửa chiều dài & chiều rộng!",
    live: "strideVal",
    color: CORAL,
  },
  paramsCnn: {
    label: "Số tham số tầng Tích chập",
    desc: "Nhờ chia sẻ trọng số (Weight Sharing), bộ lọc dùng lại cùng F² tham số tại mọi vị trí (i, j) trên ảnh — độc lập hoàn toàn với độ phân giải ảnh!",
    color: GREEN,
  },
  paramsFc: {
    label: "Số tham số tầng Fully-Connected",
    desc: "Nối mọi pixel với mọi nơ-ron ẩn khiến số tham số nổ tung theo tích W_in × H_in.",
    color: CORAL,
  },
};

/* ---------------- Interactive 2D Convolution Sliding Receptive Field Lab ---------------- */

function CnnConvolutionLab() {
  const store = useLiveStore();
  const active = useActiveToken();

  const [patternKey, setPatternKey] = useState<InputPatternKey>("letterT");
  const [grid, setGrid] = useState<number[][]>(() =>
    INPUT_PATTERNS.letterT.map((r) => [...r]),
  );
  const [filterKey, setFilterKey] =
    useState<Exclude<FilterPresetKey, "identity">>("sobelX");
  const [padding, setPadding] = useState<0 | 1>(0);
  const [stride, setStride] = useState<1 | 2>(1);
  const [stepIdx, setStepIdx] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);

  const kernel = CNN_KERNELS[filterKey];
  const padded = useMemo(() => pad2D(grid, padding, 0), [grid, padding]);
  const featureMap = useMemo(
    () => convolve2D(grid, kernel, padding, stride),
    [grid, kernel, padding, stride],
  );
  const pooled = useMemo(
    () => (featureMap.length >= 2 ? maxPool2D(featureMap, 2, 2, 0) : []),
    [featureMap],
  );

  const wOut = outputSize(8, 3, padding, stride);
  const totalOutCells = wOut * wOut;
  const safeIdx = totalOutCells > 0 ? stepIdx % totalOutCells : 0;
  const outRow = Math.floor(safeIdx / wOut);
  const outCol = safeIdx % wOut;

  // Auto-scan timer
  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setStepIdx((prev) => (prev + 1) % Math.max(1, totalOutCells));
    }, 340);
    return () => window.clearInterval(id);
  }, [playing, totalOutCells]);

  const curVal = featureMap[outRow]?.[outCol] ?? 0;

  useEffect(() => {
    store.setValues({
      curY: fmt(curVal, 2),
      curCoord: `(${outRow}, ${outCol})`,
      filterName: FILTER_LABELS[filterKey],
      outDim: `${wOut} × ${wOut}`,
      inDim: "8 × 8",
      fSize: "3",
      padVal: String(padding),
      strideVal: String(stride),
    });
  }, [store, curVal, outRow, outCol, filterKey, wOut, padding, stride]);

  const selectPattern = (k: InputPatternKey) => {
    setPatternKey(k);
    setGrid(INPUT_PATTERNS[k].map((r) => [...r]));
    setStepIdx(0);
  };

  const toggleInputCell = (origR: number, origC: number) => {
    if (origR < 0 || origR >= 8 || origC < 0 || origC >= 8) return;
    setGrid((prev) =>
      prev.map((row, r) =>
        r === origR ? row.map((v, c) => (c === origC ? (v > 0 ? 0 : 1) : v)) : row,
      ),
    );
  };

  // Max abs value in featureMap for symmetric diverging color scale
  const maxAbsOut = useMemo(() => {
    let m = 1;
    for (const row of featureMap) {
      for (const v of row) {
        if (Math.abs(v) > m) m = Math.abs(v);
      }
    }
    return m;
  }, [featureMap]);

  const rStart = outRow * stride;
  const cStart = outCol * stride;

  const formatKernelNum = (v: number) =>
    filterKey === "boxBlur" ? "1/9" : String(Math.round(v * 100) / 100);

  return (
    <LabShell
      title="Cửa sổ trượt Tích chập 2D (Sliding Receptive Field)"
      hint="Rê chuột hoặc bấm vào bất kỳ ô nào bên Bản đồ Đặc trưng Y để soi vùng cảm thụ 3×3 tương ứng trên ảnh X · Click ô trên ảnh X để tự vẽ!"
      toolbar={
        <>
          <LabButton
            variant="primary"
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? "⏸ Tạm dừng" : "▶ Quét tự động"}
          </LabButton>
          <LabButton
            onClick={() => {
              setPlaying(false);
              setStepIdx((i) => (i + 1) % Math.max(1, totalOutCells));
            }}
          >
            +1 ô trượt
          </LabButton>
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 px-1 font-mono text-[11px] uppercase tracking-wider text-muted">
              Mẫu ảnh đầu vào 8×8
            </div>
            <Segmented
              value={patternKey}
              onChange={selectPattern}
              options={[
                { value: "letterT", label: "Chữ T" },
                { value: "diagonal", label: "Đường chéo" },
                { value: "square", label: "Khung vuông" },
              ]}
            />
          </div>

          <div>
            <div className="mb-1.5 px-1 font-mono text-[11px] uppercase tracking-wider text-muted">
              Bộ lọc 3×3 (Kernel K)
            </div>
            <div className="flex flex-col gap-1">
              {(Object.keys(FILTER_LABELS) as Array<Exclude<FilterPresetKey, "identity">>).map(
                (fk) => (
                  <button
                    key={fk}
                    type="button"
                    onClick={() => setFilterKey(fk)}
                    className={`rounded-xl border px-3 py-1.5 text-left text-[12px] font-medium transition-all ${
                      filterKey === fk
                        ? "border-accent bg-accent-soft text-ink"
                        : "border-line bg-surface text-ink-2 hover:border-ink/30"
                    }`}
                  >
                    {FILTER_LABELS[fk]}
                  </button>
                ),
              )}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2 pt-1">
            <div>
              <div className="mb-1 px-1 font-mono text-[10.5px] uppercase text-muted">
                Padding P
              </div>
              <Segmented
                value={String(padding) as "0" | "1"}
                onChange={(v) => {
                  setPadding(Number(v) as 0 | 1);
                  setStepIdx(0);
                }}
                options={[
                  { value: "0", label: "P = 0" },
                  { value: "1", label: "P = 1" },
                ]}
              />
            </div>

            <div>
              <div className="mb-1 px-1 font-mono text-[10.5px] uppercase text-muted">
                Stride S
              </div>
              <Segmented
                value={String(stride) as "1" | "2"}
                onChange={(v) => {
                  setStride(Number(v) as 1 | 2);
                  setStepIdx(0);
                }}
                options={[
                  { value: "1", label: "S = 1" },
                  { value: "2", label: "S = 2" },
                ]}
              />
            </div>
          </div>
        </>
      }
      stats={[
        {
          label: "Công thức kích thước",
          value: `⌊(8 − 3 + 2·${padding})/${stride}⌋ + 1 = ${wOut}`,
          tok: "Wout",
          color: GREEN,
        },
        {
          label: "Feature Map Y",
          value: `${wOut} × ${wOut} (${totalOutCells} ô)`,
          tok: "Yij",
        },
        {
          label: `Giá trị Y[${outRow}, ${outCol}]`,
          value: fmt(curVal, 2),
          tok: "Yij",
          color: curVal >= 0 ? GREEN : CORAL,
        },
        {
          label: "Sau MaxPool 2×2 (S=2)",
          value: pooled.length > 0 ? `${pooled.length} × ${pooled[0].length}` : "—",
        },
      ]}
    >
      <div className="flex flex-col gap-4 p-4">
        {/* Top Row: Padded Input Grid * 3x3 Kernel = Feature Map Grid */}
        <div className="grid items-center gap-4 md:grid-cols-[1fr_auto_1fr]">
          {/* 1. Padded Input Matrix X */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-ink">
                Ảnh đầu vào X ({padded.length}×{padded.length})
              </span>
              {padding === 1 && (
                <span className="rounded bg-amber/15 px-1.5 py-0.5 font-mono text-[9.5px] text-amber">
                  Viền đứt nét: Zero-Pad P=1
                </span>
              )}
            </div>
            <div
              className="grid gap-1 rounded-2xl border border-line bg-surface p-2"
              style={{
                gridTemplateColumns: `repeat(${padded.length}, minmax(0, 1fr))`,
              }}
            >
              {padded.map((row, r) =>
                row.map((val, c) => {
                  const isPadCell =
                    padding === 1 &&
                    (r === 0 ||
                      c === 0 ||
                      r === padded.length - 1 ||
                      c === padded.length - 1);
                  const inWindow =
                    r >= rStart &&
                    r < rStart + 3 &&
                    c >= cStart &&
                    c < cStart + 3;

                  return (
                    <button
                      key={`${r}-${c}`}
                      type="button"
                      disabled={isPadCell}
                      onClick={() => toggleInputCell(r - padding, c - padding)}
                      title={
                        isPadCell
                          ? "Ô đệm viền P=1 (cố định bằng 0)"
                          : `Click để đảo pixel X[${r - padding}, ${c - padding}]`
                      }
                      className={`aspect-square rounded-md font-mono text-[10px] font-semibold transition-all ${
                        inWindow
                          ? "ring-2 ring-accent ring-offset-1 ring-offset-surface"
                          : ""
                      } ${
                        isPadCell
                          ? "border border-dashed border-amber/50 bg-paper text-muted"
                          : val > 0
                            ? "bg-ink text-paper"
                            : "border border-line/70 bg-paper-2 text-muted hover:border-ink/30"
                      }`}
                    >
                      {val}
                    </button>
                  );
                }),
              )}
            </div>
          </div>

          {/* 2. Center 3x3 Kernel Matrix + Elementwise Breakdown */}
          <div className="flex flex-col items-center gap-2">
            <span className="font-mono text-[10.5px] uppercase tracking-wider text-purple">
              Bộ lọc K (3×3)
            </span>
            <div
              className={`grid grid-cols-3 gap-1 rounded-2xl border p-2 transition-colors ${
                active === "Kuv"
                  ? "border-purple bg-purple/15"
                  : "border-line bg-surface"
              }`}
            >
              {kernel.map((kRow, u) =>
                kRow.map((kVal, v) => {
                  const xVal = padded[rStart + u]?.[cStart + v] ?? 0;
                  const prod = xVal * kVal;
                  return (
                    <div
                      key={`${u}-${v}`}
                      className="flex h-11 w-11 flex-col items-center justify-center rounded-lg border border-line bg-paper text-center"
                    >
                      <span className="font-mono text-[10.5px] font-bold text-ink">
                        {formatKernelNum(kVal)}
                      </span>
                      <span
                        className={`font-mono text-[8.5px] ${
                          prod > 0
                            ? "text-green"
                            : prod < 0
                              ? "text-coral"
                              : "text-muted"
                        }`}
                      >
                        ×{xVal}
                      </span>
                    </div>
                  );
                }),
              )}
            </div>
            <span className="font-mono text-[10px] text-muted">⊛ Tích vô hướng →</span>
          </div>

          {/* 3. Output Feature Map Y */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-ink">
                Feature Map Y ({wOut}×{wOut})
              </span>
              <span className="font-mono text-[10px] text-muted">
                Xanh (+) · Cam (−)
              </span>
            </div>
            <div
              className="grid gap-1 rounded-2xl border border-line bg-surface p-2"
              style={{
                gridTemplateColumns: `repeat(${wOut}, minmax(0, 1fr))`,
              }}
            >
              {featureMap.map((row, i) =>
                row.map((yVal, j) => {
                  const isCurrent = i === outRow && j === outCol;
                  const intensity = clamp(Math.abs(yVal) / maxAbsOut, 0, 1);
                  const bgStyle =
                    Math.abs(yVal) < 1e-6
                      ? undefined
                      : {
                          backgroundColor:
                            yVal > 0
                              ? `color-mix(in srgb, var(--green) ${Math.round(14 + 58 * intensity)}%, var(--surface))`
                              : `color-mix(in srgb, var(--coral) ${Math.round(14 + 58 * intensity)}%, var(--surface))`,
                        };

                  return (
                    <button
                      key={`${i}-${j}`}
                      type="button"
                      onMouseEnter={() => {
                        setPlaying(false);
                        setStepIdx(i * wOut + j);
                      }}
                      onClick={() => {
                        setPlaying(false);
                        setStepIdx(i * wOut + j);
                      }}
                      style={bgStyle}
                      className={`aspect-square rounded-md border font-mono text-[10.5px] font-semibold transition-all ${
                        isCurrent
                          ? "scale-105 border-ink ring-2 ring-accent"
                          : "border-line/70 bg-paper-2 text-ink"
                      }`}
                    >
                      {filterKey === "boxBlur" ? yVal.toFixed(1) : Math.round(yVal)}
                    </button>
                  );
                }),
              )}
            </div>
          </div>
        </div>

        {/* Bottom Live Dot-Product Readout Bar */}
        <div className="rounded-2xl border border-line bg-paper px-4 py-3 text-[12.5px]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-mono text-[11px] uppercase tracking-wider text-muted">
              Chi tiết phép nhân tại Y[{outRow}, {outCol}] (gốc cửa sổ tại hàng {rStart}, cột {cStart})
            </span>
            <span className="font-mono font-semibold text-ink">
              Tổng = <span className={curVal >= 0 ? "text-green" : "text-coral"}>{fmt(curVal, 2)}</span>
            </span>
          </div>
          <div className="mt-1.5 overflow-x-auto font-mono text-[11.5px] text-ink-2">
            {(() => {
              const terms: string[] = [];
              for (let u = 0; u < 3; u++) {
                for (let v = 0; v < 3; v++) {
                  const xv = padded[rStart + u]?.[cStart + v] ?? 0;
                  const kv = kernel[u][v];
                  if (xv !== 0 && kv !== 0) {
                    terms.push(`(${xv} × ${formatKernelNum(kv)})`);
                  }
                }
              }
              return terms.length > 0
                ? `${terms.join(" + ")} = ${fmt(curVal, 2)}`
                : "Mọi tích phần tử khác 0 đều triệt tiêu → 0.00";
            })()}
          </div>
        </div>
      </div>
    </LabShell>
  );
}

/* ---------------- Pedagogical Lesson Content ---------------- */

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Nếu bạn duỗi phẳng một bức ảnh Full-HD màu cỡ <Tex>{"1000 \\times 1000 \\times 3"}</Tex> thành một vector{" "}
        <strong>3 triệu chiều</strong> rồi đưa vào một tầng mạng nơ-ron kết nối đầy đủ (Fully-Connected MLP) chỉ gồm
        1,000 nơ-ron ẩn, riêng tầng đầu tiên đã ngốn tới <strong>3 tỷ trọng số</strong> (~12 GB RAM)! Tệ hơn nữa, việc
        duỗi phẳng phá hủy hoàn toàn cấu trúc láng giềng 2D: một chú mèo dịch sang phải 5 pixel lại kích hoạt một tập
        trọng số khác hẳn!
      </P>
      <P>
        <strong>Mạng Nơ-ron Tích chập (Convolutional Neural Network — CNN)</strong> giải quyết triệt để cả hai điểm yếu
        bằng hai ý tưởng sinh học lấy cảm hứng từ vỏ não thị giác: <strong>Kết nối cục bộ (Local Receptive Field)</strong>{" "}
        — mỗi nơ-ron chỉ nhìn một ô cửa sổ nhỏ <Tex>{"3 \\times 3"}</Tex>; và{" "}
        <strong>Chia sẻ trọng số (Parameter Sharing)</strong> — dùng chung đúng một bộ lọc{" "}
        <Tex>{"\\mathbf{K}"}</Tex> trượt quét qua mọi vị trí trên ảnh để tìm cạnh dọc, cạnh ngang, góc và bộ phận vật thể!
      </P>
      <Callout title="Hình ảnh chiếc đèn pin dò mẫu hình (Pattern Flashlight)">
        Hãy hình dung bộ lọc <Tex>{"\\mathbf{K}"}</Tex> cỡ <Tex>{"3 \\times 3"}</Tex> như một chiếc khuôn chiếu đèn pin
        trượt từ trái sang phải, từ trên xuống dưới. Tại vị trí <Tex>{"(i, j)"}</Tex> nào mà họa tiết trên ảnh{" "}
        <strong>khớp khít với hình dáng của bộ lọc</strong>, tích vô hướng <Tex>{"Y_{i,j}"}</Tex> sẽ bật sáng rực rỡ
        (giá trị dương lớn); nơi nào trống trơn hoặc ngược pha thì tắt tối!
      </Callout>
    </>
  ),

  subtopics: [
    {
      title: "Tích chập Toán học vs Tương quan chéo (Cross-Correlation)",
      tex: "(X * K)_{i,j} = \\sum_{u,v} X_{i-u, j-v} K_{u,v} \\quad\\text{vs}\\quad \\sum_{u,v} X_{i+u, j+v} K_{u,v}",
      body: "Tích chập giải tích lật ngược ma trận K góc 180° trước khi trượt; còn mọi thư viện Deep Learning (PyTorch, TensorFlow) cài đặt phép tương quan chéo không lật — vì trọng số K được học từ dữ liệu nên lật hay không hoàn toàn tương đương!",
    },
    {
      title: "Tích chập trên ảnh đa kênh (RGB 3D Volume)",
      tex: "\\mathbf{X} \\in \\mathbb{R}^{H \\times W \\times C_{\\text{in}}}, \\quad \\mathbf{K}^{(m)} \\in \\mathbb{R}^{F \\times F \\times C_{\\text{in}}}",
      body: "Với ảnh màu 3 kênh RGB (C_in = 3), mỗi bộ lọc thực chất là một khối hộp 3×3×3 nhân cộng xuyên suốt cả 3 kênh cùng lúc để xuất ra 1 kênh Feature Map 2D. Dùng C_out bộ lọc khác nhau tạo ra khối đầu ra dày C_out kênh!",
    },
    {
      title: "Tính đồng biến dịch chuyển (Translation Equivariance)",
      tex: "f(\\text{Shift}(\\mathbf{X})) = \\text{Shift}(f(\\mathbf{X}))",
      body: "Vì dùng chung một bộ lọc K tại mọi tọa độ, nếu vật thể trong ảnh dịch sang phải 3 ô thì vùng kích hoạt sáng trên Feature Map cũng dịch sang phải đúng 3 ô thay vì phải học lại từ đầu!",
    },
    {
      title: "Tầng Gộp cực đại (Max-Pooling) & Mở rộng Vùng cảm thụ",
      tex: "P_{i,j} = \\max_{0 \\le u,v < 2} Y_{2i+u,\\; 2j+v}",
      body: "Max-Pooling 2×2 với Stride 2 giữ lại tín hiệu mạnh nhất trong mỗi ô 2×2 (không tốn thêm tham số nào!), giảm 4 lần số điểm ảnh và giúp các tầng sâu phía sau nhìn bao quát toàn bộ khuôn mặt hay chiếc xe.",
    },
  ],

  formulas: [
    {
      title: "Phép Tích chập 2D rời rạc (Cross-Correlation trong CNN)",
      caption: "Rê chuột trên các ô Feature Map Y trong Lab để thấy từng cặp X · K tương ứng!",
      tex: "\\tok{Yij}{Y_{i,j}} = \\sum_{u=0}^{\\tok{Fsize}{F}-1} \\sum_{v=0}^{\\tok{Fsize}{F}-1} \\tok{rf}{X_{i\\cdot\\tok{strideTok}{S} + u,\\; j\\cdot\\tok{strideTok}{S} + v}} \\cdot \\tok{Kuv}{K_{u,v}} + b",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao tổng các phần tử của các bộ lọc dò cạnh (như Sobel X, Sobel Y, Laplacian) luôn bằng{" "}
              <strong>0</strong> (<Tex>{"\\sum_{u,v} K_{u,v} = 0"}</Tex>), còn bộ lọc làm mờ Box Blur lại có tổng bằng{" "}
              <strong>1</strong>?
            </>
          ),
          answer: (
            <>
              Trên một vùng ảnh phẳng đồng màu có độ sáng không đổi <Tex>{"X_{r,c} = c_0"}</Tex> (ví dụ mảng tường trắng
              trơn), đầu ra tích chập bằng <Tex>{"c_0 \\sum_{u,v} K_{u,v}"}</Tex>. Bộ lọc <strong>dò cạnh</strong> cần
              cho kết quả bằng <strong>0 trên nền phẳng</strong> và chỉ bật sáng tại ranh giới chuyển màu đột ngột, nên
              tổng trọng số bắt buộc bằng 0! Ngược lại, bộ lọc <strong>làm mờ / làm nét</strong> cần bảo toàn độ sáng
              trung bình của bức ảnh nên có tổng trọng số bằng 1!
            </>
          ),
        },
        {
          question: (
            <>
              Tại sao hai tầng tích chập <Tex>{"3 \\times 3"}</Tex> xếp chồng nối tiếp nhau (như trong VGGNet / ResNet)
              lại ưu việt hơn một tầng <Tex>{"5 \\times 5"}</Tex> duy nhất?
            </>
          ),
          answer: (
            <>
              Một ô ở tầng thứ hai nhìn thấy <Tex>{"3 \\times 3"}</Tex> ô tầng một, mỗi ô tầng một nhìn{" "}
              <Tex>{"3 \\times 3"}</Tex> ô gốc — tổng hợp lại phủ đúng vùng cảm thụ hiệu dụng{" "}
              <strong><Tex>{"5 \\times 5"}</Tex></strong>! Nhưng 2 tầng <Tex>{"3 \\times 3"}</Tex> chỉ tốn{" "}
              <Tex>{"2 \\times (3^2 C^2) = 18C^2"}</Tex> tham số thay vì <Tex>{"25C^2"}</Tex> (tiết kiệm 28% bộ nhớ), lại
              được chèn <strong>2 hàm kích hoạt phi tuyến ReLU</strong> ở giữa thay vì 1!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính tay bộ lọc Sobel X phát hiện cạnh đứng thẳng",
          scenario: (
            <>
              Cho cửa sổ ảnh <Tex>{"3 \\times 3"}</Tex> nửa trái tối (0), nửa phải sáng (10):{" "}
              <Tex>{"\\mathbf{X}_{\\text{sub}} = \\begin{bmatrix}0&0&10\\\\0&0&10\\\\0&0&10\\end{bmatrix}"}</Tex> và bộ lọc
              Sobel X <Tex>{"\\mathbf{K} = \\begin{bmatrix}-1&0&1\\\\-2&0&2\\\\-1&0&1\\end{bmatrix}"}</Tex> (<Tex>{"b=0"}</Tex>).
            </>
          ),
          steps: [
            <>
              Cột 1 và cột 2 của <Tex>{"\\mathbf{X}_{\\text{sub}}"}</Tex> bằng 0 nên đóng góp 0.
            </>,
            <>
              Cột 3 nhân từng phần tử: <Tex>{"10(1) + 10(2) + 10(1) = 10 + 20 + 10 = +40"}</Tex>.
            </>,
            <>
              Nếu thử xoay sang bộ lọc ngang Sobel Y <Tex>{"\\begin{bmatrix}-1&-2&-1\\\\0&0&0\\\\1&2&1\\end{bmatrix}"}</Tex>:{" "}
              <Tex>{"10(-1) + 10(0) + 10(1) = 0"}</Tex> (hoàn toàn mù trước cạnh dọc!).
            </>,
          ],
          result: (
            <>
              Sobel X phát tín hiệu cực mạnh <strong>+40</strong> cho ranh giới tối→sáng theo phương ngang (cạnh dọc),
              trong khi Sobel Y bằng <strong>0</strong>!
            </>
          ),
        },
        {
          title: "Kiểm tra kết quả Max-Pooling 2×2 với Stride 2",
          scenario: (
            <>
              Cho Feature Map <Tex>{"4 \\times 4"}</Tex>:{" "}
              <Tex>{"\\mathbf{Y} = \\begin{bmatrix}1&3&2&0\\\\4&2&1&5\\\\0&1&6&2\\\\3&2&4&1\\end{bmatrix}"}</Tex>. Tính đầu ra
              của tầng <code className="font-mono text-xs">MaxPool2D(pool=2, stride=2)</code>.
            </>
          ),
          steps: [
            <>
              Chia ma trận thành 4 khối <Tex>{"2 \\times 2"}</Tex> không chồng lấp: góc trên-trái{" "}
              <Tex>{"\\max(1,3,4,2) = 4"}</Tex>; góc trên-phải <Tex>{"\\max(2,0,1,5) = 5"}</Tex>.
            </>,
            <>
              Góc dưới-trái <Tex>{"\\max(0,1,3,2) = 3"}</Tex>; góc dưới-phải <Tex>{"\\max(6,2,4,1) = 6"}</Tex>.
            </>,
          ],
          result: (
            <>
              Ma trận rút gọn còn <Tex>{"2 \\times 2"}</Tex>:{" "}
              <Tex>{"\\begin{bmatrix}4 & 5 \\\\ 3 & 6\\end{bmatrix}"}</Tex>.
            </>
          ),
        },
      ],
    },
    {
      title: "Công thức Kích thước Không gian Đầu ra & Chế độ Padding 'Same' vs 'Valid'",
      caption: "Đổi P ∈ {0, 1} và S ∈ {1, 2} trong Lab để kiểm chứng công thức từ 8×8 sang 6×6, 8×8, 3×3, 4×4!",
      tex: "\\tok{Wout}{W_{\\text{out}}} = \\left\\lfloor \\frac{\\tok{Win}{W_{\\text{in}}} - \\tok{Fsize}{F} + 2\\tok{padTok}{P}}{\\tok{strideTok}{S}} \\right\\rfloor + 1",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao nếu không đệm viền (<Tex>{"P = 0"}</Tex> — gọi là <em>Valid Padding</em>), mạng CNN sâu hàng chục
              tầng lại gặp rắc rối lớn, và công thức <Tex>{"P = \\frac{F - 1}{2}"}</Tex> giải quyết điều đó thế nào?
            </>
          ),
          answer: (
            <>
              Với <Tex>{"P = 0,\\; S = 1,\\; F = 3"}</Tex>, mỗi tầng làm rụng mất <Tex>{"2"}</Tex> hàng và <Tex>{"2"}</Tex>{" "}
              cột (<Tex>{"W_{\\text{out}} = W_{\\text{in}} - 2"}</Tex>): ảnh <Tex>{"32 \\times 32"}</Tex> chỉ đi qua 15
              tầng là co rúm về <Tex>{"2 \\times 2"}</Tex>, đồng thời các pixel ở góc ảnh chỉ được quét qua đúng{" "}
              <strong>1 lần</strong> so với 9 lần của pixel giữa ảnh! Khi chọn <strong>Same Padding</strong>{" "}
              <Tex>{"P = \\frac{F-1}{2}"}</Tex> (với <Tex>{"S = 1"}</Tex>), tử số trở thành{" "}
              <Tex>{"W_{\\text{in}} - F + (F - 1) = W_{\\text{in}} - 1"}</Tex> nên{" "}
              <Tex>{"W_{\\text{out}} = W_{\\text{in}}"}</Tex> — giữ nguyên kích thước ảnh qua hàng trăm tầng ResNet! (Đó
              cũng là lý do <Tex>{"F"}</Tex> luôn chọn số lẻ <Tex>{"3, 5, 7"}</Tex> để <Tex>{"(F-1)/2"}</Tex> chia chẵn!).
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính kích thước qua tầng đầu tiên kinh điển của AlexNet / ResNet",
          scenario: (
            <>
              Ảnh đầu vào chuẩn ImageNet có kích thước <Tex>{"224 \\times 224 \\times 3"}</Tex> đi qua tầng Conv đầu tiên
              với <Tex>{"64"}</Tex> bộ lọc cỡ <Tex>{"F = 7"}</Tex>, đệm viền <Tex>{"P = 3"}</Tex>, bước trượt{" "}
              <Tex>{"S = 2"}</Tex>. Tính kích thước khối Tensor đầu ra.
            </>
          ),
          steps: [
            <>
              Áp dụng công thức cho chiều rộng và chiều cao:{" "}
              <Tex>{"W_{\\text{out}} = \\left\\lfloor \\frac{224 - 7 + 2 \\times 3}{2} \\right\\rfloor + 1 = \\left\\lfloor \\frac{223}{2} \\right\\rfloor + 1"}</Tex>.
            </>,
            <>
              Vì <Tex>{"\\lfloor 111.5 \\rfloor = 111"}</Tex>, ta có <Tex>{"W_{\\text{out}} = 111 + 1 = 112"}</Tex>.
            </>,
            <>
              Số kênh đầu ra bằng đúng số lượng bộ lọc (<Tex>{"C_{\\text{out}} = 64"}</Tex>).
            </>,
          ],
          result: (
            <>
              Khối Feature Map đầu ra có kích thước <strong>112 × 112 × 64</strong> (giảm đúng một nửa chiều dài &amp;
              rộng!).
            </>
          ),
        },
        {
          title: "Trường hợp phép chia không hết (hàm phần nguyên ⌊·⌋)",
          scenario: (
            <>
              Trong Lab hiện tại: ảnh <Tex>{"W_{\\text{in}} = 8"}</Tex>, bộ lọc <Tex>{"F = 3"}</Tex>, bước trượt{" "}
              <Tex>{"S = 2"}</Tex>. Tính <Tex>{"W_{\\text{out}}"}</Tex> khi <Tex>{"P = 0"}</Tex> và khi <Tex>{"P = 1"}</Tex>.
            </>
          ),
          steps: [
            <>
              Khi <Tex>{"P = 0"}</Tex>: <Tex>{"\\lfloor (8 - 3 + 0)/2 \\rfloor + 1 = \\lfloor 2.5 \\rfloor + 1 = 2 + 1 = 3"}</Tex>{" "}
              (cột cuối thứ 8 bị bỏ qua vì cửa sổ nhảy qua các cột bắt đầu 0, 2, 4).
            </>,
            <>
              Khi <Tex>{"P = 1"}</Tex>: <Tex>{"\\lfloor (8 - 3 + 2)/2 \\rfloor + 1 = \\lfloor 3.5 \\rfloor + 1 = 3 + 1 = 4"}</Tex>.
            </>,
          ],
          result: (
            <>
              Đầu ra lần lượt là <strong>3 × 3</strong> (<Tex>{"P=0"}</Tex>) và <strong>4 × 4</strong> (<Tex>{"P=1"}</Tex>)
              — bạn có thể bấm nút P=0/1 và S=2 trong Lab để kiểm chứng ngay lập tức!
            </>
          ),
        },
      ],
    },
    {
      title: "Hiệu quả Chia sẻ Trọng số: Đếm số Tham số học được (Conv vs Fully-Connected)",
      caption: "Bí quyết giúp CNN học tốt mà không Overfit trên ảnh độ phân giải cao",
      tex: "\\tok{paramsCnn}{\\#\\Theta_{\\text{Conv}}} = C_{\\text{out}}\\big(C_{\\text{in}} \\cdot \\tok{Fsize}{F}^2 + 1\\big) \\;\\ll\\; \\tok{paramsFc}{\\#\\Theta_{\\text{FC}} = (H_{\\text{in}} W_{\\text{in}} C_{\\text{in}} + 1)\\,N_{\\text{hidden}}}",
      tokens,
      why: [
        {
          question: (
            <>
              Tại sao công thức số tham số <Tex>{"\\#\\Theta_{\\text{Conv}} = C_{\\text{out}}(C_{\\text{in}} F^2 + 1)"}</Tex>{" "}
              lại <strong>hoàn toàn không chứa <Tex>{"H_{\\text{in}}"}</Tex> và <Tex>{"W_{\\text{in}}"}</Tex></strong>?
            </>
          ),
          answer: (
            <>
              Đó chính là phép màu của <strong>Chia sẻ trọng số (Weight Sharing)</strong>! Dù bức ảnh đầu vào cỡ{" "}
              <Tex>{"32 \\times 32"}</Tex> hay ảnh vệ tinh <Tex>{"4096 \\times 4096"}</Tex>, một tầng tích chập vẫn dùng{" "}
              <em>đúng ngần ấy bộ lọc <Tex>{"F \\times F \\times C_{\\text{in}}"}</Tex></em> trượt đi trượt lại (mỗi bộ
              lọc cộng thêm đúng <Tex>{"+1"}</Tex> tham số bias dùng chung cho cả mặt phẳng kênh đó). Nhờ vậy một mạng
              Fully-Convolutional (như U-Net, YOLO) huấn luyện trên ảnh nhỏ vẫn chạy trực tiếp được trên ảnh kích thước
              bất kỳ!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Đếm chính xác số tham số của một tầng Conv2D thực tế",
          scenario: (
            <>
              Cho tầng <code className="font-mono text-xs">Conv2d(in_channels=3, out_channels=32, kernel_size=3, bias=True)</code>{" "}
              áp dụng trên ảnh RGB <Tex>{"256 \\times 256 \\times 3"}</Tex>. Tính tổng số tham số học được.
            </>
          ),
          steps: [
            <>
              Mỗi bộ lọc khối 3D có <Tex>{"C_{\\text{in}} \\times F \\times F = 3 \\times 3 \\times 3 = 27"}</Tex> trọng
              số nhân + <Tex>{"1"}</Tex> hệ số bias = <Tex>{"28"}</Tex> tham số.
            </>,
            <>
              Nhân với <Tex>{"C_{\\text{out}} = 32"}</Tex> bộ lọc: <Tex>{"32 \\times 28 = 896"}</Tex> tham số!
            </>,
            <>
              So sánh với 1 tầng Fully-Connected giữ nguyên kích thước <Tex>{"256\\times 256\\times 32"}</Tex>: cần tới{" "}
              <Tex>{"(256^2 \\times 3) \\times (256^2 \\times 32) \\approx 4.12 \\times 10^{11}"}</Tex> (412 tỷ tham số!).
            </>,
          ],
          result: (
            <>
              Tầng tích chập chỉ cần <strong>896 tham số</strong> — tiết kiệm hơn tầng kết nối đầy đủ khoảng{" "}
              <strong>460 triệu lần</strong>!
            </>
          ),
        },
        {
          title: "Vai trò của Tích chập 1×1 (Pointwise Convolution trong ResNet / Inception)",
          scenario: (
            <>
              Một khối Feature Map dày <Tex>{"28 \\times 28 \\times 256"}</Tex> quá nặng để chạy tích chập{" "}
              <Tex>{"3 \\times 3"}</Tex> trực tiếp sang 256 kênh. Người ta chèn một tầng <strong>Conv 1×1</strong> giảm
              số kênh từ 256 xuống 64 trước. Tính số tham số của tầng 1×1 này.
            </>
          ),
          steps: [
            <>
              Thay <Tex>{"F = 1,\\; C_{\\text{in}} = 256,\\; C_{\\text{out}} = 64"}</Tex> vào công thức.
            </>,
            <>
              <Tex>{"\\#\\Theta = 64 \\times (256 \\times 1^2 + 1) = 64 \\times 257 = 16{,}448"}</Tex> tham số (so với{" "}
              <Tex>{"256 \\times 256 \\times 9 \\approx 589{,}824"}</Tex> của Conv <Tex>{"3 \\times 3"}</Tex> gốc!).
            </>,
          ],
          result: (
            <>
              Tích chập <Tex>{"1 \\times 1"}</Tex> hoạt động như một mạng MLP mini phối trộn thông tin xuyên kênh tại từng
              pixel, là chìa khóa tạo nên kiến trúc <em>Bottleneck</em> của ResNet và MobileNet!
            </>
          ),
        },
      ],
    },
  ],

  lab: <CnnConvolutionLab />,

  experiments: [
    <>
      Chọn mẫu <strong>Chữ T</strong>, lần lượt bấm <strong>Dò cạnh dọc Sobel X</strong> rồi{" "}
      <strong>Dò cạnh ngang Sobel Y</strong>: Sobel X làm rực sáng hai mép đứng của thân chữ T (bên trái xanh dương, bên
      phải cam âm) mà xóa sạch thanh ngang; ngược lại Sobel Y chỉ làm rực sáng thanh ngang!
    </>,
    <>
      Bấm nút <strong>▶ Quét tự động</strong> để xem cửa sổ cảm thụ <Tex>{"3 \\times 3"}</Tex> trượt tuần tự qua toàn bộ
      bức ảnh, rồi rê chuột lên bất kỳ ô nào bên <em>Feature Map Y</em> để đóng băng và đọc phép nhân cộng từng ô ở thanh
      dưới cùng!
    </>,
    <>
      Giữ <Tex>{"S = 1"}</Tex>, bấm chuyển <strong>Padding P</strong> từ <Tex>{"P = 0"}</Tex> (<Tex>{"6 \\times 6"}</Tex>)
      sang <Tex>{"P = 1"}</Tex> (<Tex>{"8 \\times 8"}</Tex>): thấy ngay chế độ <em>Same Padding</em> bọc một vòng viền đứt
      nét số 0 quanh rìa ảnh để bảo toàn kích thước <Tex>{"8 \\times 8"}</Tex>!
    </>,
    <>
      Chuyển mẫu sang <strong>Khung vuông</strong> rồi chọn <strong>Viền Laplacian</strong> hoặc tự click chuột lên bảng{" "}
      <em>Ảnh đầu vào X</em> để vẽ thêm các chấm sáng lẻ: quan sát Laplacian làm nổi bật cực mạnh 4 góc nhọn và điểm cô
      lập!
    </>,
  ],

  applications: [
    {
      field: "Thị giác Máy tính nền tảng",
      title: "Nhận dạng & Phát hiện vật thể (ResNet, ConvNeXt, YOLO)",
      formulaLink: "\\text{Ảnh} \\xrightarrow{\\text{Conv } 3\\times 3} \\text{Cạnh} \\to \\text{Họa tiết} \\to \\text{Bộ phận} \\to \\text{Vật thể}",
      description:
        "Các tầng CNN đầu tiên tự động học các bộ lọc giống hệt Sobel/Gabor để bắt cạnh và màu sắc; các tầng giữa ghép thành mắt, bánh xe; tầng cuối nhận diện toàn cảnh thời gian thực trên xe tự hành.",
    },
    {
      field: "Y sinh & Viễn thám",
      title: "Phân đoạn điểm ảnh chính xác từng milimét với U-Net",
      formulaLink: "\\text{Encoder (Conv + Pool)} \\longleftrightarrow \\text{Decoder (UpConv + Skip)}",
      description:
        "Kiến trúc tích chập đối xứng chữ U khoanh vùng ranh giới khối u trên ảnh cộng hưởng từ MRI và bản đồ ngập lụt vệ tinh chỉ từ vài chục ảnh huấn luyện.",
    },
    {
      field: "Xử lý Âm thanh & Chuỗi thời gian",
      title: "CNN trên phổ Mel-Spectrogram & Tích chập 1D (WaveNet)",
      formulaLink: "y_t = \\sum_{u=0}^{F-1} x_{t - d \\cdot u}\\, k_u",
      description:
        "Biến đổi sóng âm thành ảnh phổ tần số – thời gian (Spectrogram) cho phép dùng trực tiếp 2D CNN để nhận diện giọng nói, phân loại nhịp tim điện tâm đồ ECG và tổng hợp âm thanh.",
    },
  ],

  exercises: [
    {
      title: "Tính kích thước và tổng số phép nhân-cộng (MACs) của một khối CNN 2 tầng",
      kind: "Tính toán",
      formulaTex: "\\text{MACs} = H_{\\text{out}} \\cdot W_{\\text{out}} \\cdot C_{\\text{out}} \\cdot (C_{\\text{in}} F^2)",
      sourceNote: "Bài tập thiết kế kiến trúc mạng CNN",
      problem: (
        <>
          Cho ảnh màu CIFAR-10 kích thước <Tex>{"32 \\times 32 \\times 3"}</Tex> đi qua: (1) Tầng{" "}
          <code className="font-mono text-xs">Conv(F=3, P=1, S=1, C_out=16)</code> + ReLU, tiếp theo là (2) Tầng{" "}
          <code className="font-mono text-xs">MaxPool(F=2, S=2)</code>. Hãy tìm kích thước Tensor sau mỗi tầng, số tham
          số của mỗi tầng, và số phép nhân-cộng (MACs) của tầng Conv!
        </>
      ),
      hint: <>Chú ý tầng Max-Pooling không có bất kỳ trọng số học được nào!</>,
      solutionSteps: [
        <>
          Sau tầng Conv (<Tex>{"P=1, F=3, S=1"}</Tex>):{" "}
          <Tex>{"W_{\\text{out}} = \\lfloor (32 - 3 + 2)/1 \\rfloor + 1 = 32"}</Tex>, nên Tensor có cỡ{" "}
          <Tex>{"32 \\times 32 \\times 16"}</Tex>.
        </>,
        <>
          Số tham số tầng Conv (kèm bias):{" "}
          <Tex>{"16 \\times (3 \\times 3^2 + 1) = 16 \\times 28 = \\mathbf{448}"}</Tex> tham số. Số phép nhân-cộng:{" "}
          <Tex>{"32 \\times 32 \\times 16 \\times 27 = \\mathbf{442{,}368}"}</Tex> MACs.
        </>,
        <>
          Sau tầng MaxPool (<Tex>{"F=2, S=2, P=0"}</Tex>):{" "}
          <Tex>{"W_{\\text{pool}} = \\lfloor (32 - 2)/2 \\rfloor + 1 = 16"}</Tex> (giữ nguyên số kênh 16) <Tex>{"\\implies"}</Tex>{" "}
          Tensor cỡ <Tex>{"16 \\times 16 \\times 16"}</Tex> với <strong>0 tham số</strong>!
        </>,
      ],
      finalAnswer: (
        <>
          Đầu ra cuối là <strong>16 × 16 × 16</strong>; tổng cộng chỉ <strong>448 tham số</strong> (Conv: 448, MaxPool:
          0) và <strong>442,368 MACs</strong>.
        </>
      ),
    },
    {
      title: "Công thức truy hồi Vùng cảm thụ hiệu dụng (Effective Receptive Field)",
      kind: "Bản chất & Chứng minh",
      formulaTex: "R_l = R_{l-1} + (F_l - 1)\\prod_{k=1}^{l-1} S_k",
      sourceNote: "Câu hỏi cốt lõi khi thiết kế Object Detection / Segmentation",
      problem: (
        <>
          Xét một chuỗi 3 tầng liên tiếp: Tầng 1 là <code className="font-mono text-xs">Conv(F=3, S=1)</code>, Tầng 2 là{" "}
          <code className="font-mono text-xs">MaxPool(F=2, S=2)</code>, Tầng 3 là{" "}
          <code className="font-mono text-xs">Conv(F=3, S=1)</code>. Một điểm đơn lẻ trên Feature Map đầu ra của Tầng 3
          phụ thuộc vào một vùng vuông cỡ bao nhiêu trên ảnh đầu vào gốc?
        </>
      ),
      hint: <>Tính ngược từ tầng 3 về tầng 0, hoặc áp dụng công thức <Tex>{"R_0 = 1,\\; R_l = R_{l-1} + (F_l - 1)\\prod_{k < l} S_k"}</Tex>!</>,
      solutionSteps: [
        <>
          Khởi tạo ở ảnh gốc: <Tex>{"R_0 = 1"}</Tex> pixel.
        </>,
        <>
          Qua Tầng 1 (<Tex>{"F_1 = 3, S_1 = 1"}</Tex>): <Tex>{"R_1 = 1 + (3 - 1) \\times 1 = 3"}</Tex> (cửa sổ{" "}
          <Tex>{"3 \\times 3"}</Tex>).
        </>,
        <>
          Qua Tầng 2 (<Tex>{"F_2 = 2, S_2 = 2"}</Tex>): <Tex>{"R_2 = 3 + (2 - 1) \\times 1 = 4"}</Tex> (gộp 2 ô liền kề
          của tầng 1 nên nhìn thấy <Tex>{"4 \\times 4"}</Tex> pixel gốc).
        </>,
        <>
          Qua Tầng 3 (<Tex>{"F_3 = 3, S_3 = 1"}</Tex>), tích bước trượt trước đó là <Tex>{"S_1 S_2 = 2"}</Tex>:{" "}
          <Tex>{"R_3 = 4 + (3 - 1) \\times 2 = 4 + 4 = \\mathbf{8}"}</Tex>!
        </>,
      ],
      finalAnswer: (
        <>
          Mỗi điểm ở Tầng 3 bao quát vùng cảm thụ <strong>8 × 8 pixel</strong> trên bức ảnh đầu vào!
        </>
      ),
    },
    {
      title: "Bẫy thực tế: Chèn BatchNorm sau Conv2D mà vẫn bật bias=True dư thừa",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\text{BN}(z + b) = \\gamma \\frac{(z + b) - (\\mu_z + b)}{\\sigma_z} + \\beta = \\text{BN}(z)",
      sourceNote: "Mẹo tối ưu hóa PyTorch / ResNet chuẩn mực",
      problem: (
        <>
          Trong kiến trúc ResNet chuẩn, ngay sau mỗi tầng <code className="font-mono text-xs">nn.Conv2d(...)</code> là
          một tầng chuẩn hóa lô <code className="font-mono text-xs">nn.BatchNorm2d(...)</code>. Tại sao mã nguồn chính
          thức của ResNet luôn đặt <code className="font-mono text-xs">bias=False</code> trong tầng{" "}
          <code className="font-mono text-xs">Conv2d</code>? Nếu để mặc định <code className="font-mono text-xs">bias=True</code>{" "}
          thì chuyện gì xảy ra với đạo hàm của <Tex>{"b"}</Tex>?
        </>
      ),
      hint: <>BatchNorm tính trung bình <Tex>{"\\mu"}</Tex> trên toàn bộ mặt phẳng không gian <Tex>{"H \\times W"}</Tex> của từng kênh — cùng nơi mà hằng số <Tex>{"b"}</Tex> được cộng vào!</>,
      solutionSteps: [
        <>
          Tầng Conv cộng cùng một hằng số <Tex>{"b_c"}</Tex> vào mọi pixel của kênh thứ <Tex>{"c"}</Tex>:{" "}
          <Tex>{"u_{n,c,i,j} = z_{n,c,i,j} + b_c"}</Tex>.
        </>,
        <>
          Ngay lập tức, BatchNorm tính kỳ vọng kênh{" "}
          <Tex>{"\\mu_c = \\mathbb{E}[z + b_c] = \\mu_z + b_c"}</Tex> rồi lấy hiệu{" "}
          <Tex>{"(z + b_c) - (\\mu_z + b_c) = z - \\mu_z"}</Tex> — hằng số <Tex>{"b_c"}</Tex> bị{" "}
          <strong>triệt tiêu sạch bách</strong>!
        </>,
        <>
          Suy ra đầu ra hoàn toàn không phụ thuộc <Tex>{"b_c"}</Tex> (<Tex>{"\\partial \\mathcal{L}/\\partial b_c \\equiv 0"}</Tex>),
          còn vai trò dịch ngưỡng đã do tham số <Tex>{"\\beta_c"}</Tex> của BatchNorm đảm nhiệm!
        </>,
      ],
      finalAnswer: (
        <>
          Luôn đặt <code className="font-mono text-xs">bias=False</code> cho tầng <code className="font-mono text-xs">Conv2d</code>{" "}
          đứng ngay trước <code className="font-mono text-xs">BatchNorm2d</code> để tránh lãng phí bộ nhớ và tham số chết!
        </>
      ),
    },
  ],

  takeaways: [
    <>
      Phép <strong>Tích chập 2D</strong> trượt một bộ lọc nhỏ <Tex>{"F \\times F"}</Tex> khắp mặt ảnh, khai thác{" "}
      <strong>tính cục bộ không gian</strong> và <strong>chia sẻ trọng số</strong> để giảm hàng triệu lần số tham số so
      với mạng kết nối đầy đủ.
    </>,
    <>
      Kích thước không gian đầu ra luôn tuân theo{" "}
      <Tex>{"W_{\\text{out}} = \\lfloor (W_{\\text{in}} - F + 2P)/S \\rfloor + 1"}</Tex>; chọn{" "}
      <strong>Same Padding <Tex>{"P = (F-1)/2"}</Tex></strong> với <Tex>{"S = 1"}</Tex> giữ nguyên kích thước ảnh.
    </>,
    <>
      Các bộ lọc cổ điển (Sobel, Laplacian, Blur) là những trọng số cố định thiết kế sẵn; trong <strong>CNN</strong>,
      chính Backpropagation tự động học hàng trăm bộ lọc tối ưu cho từng bài toán!
    </>,
    <>
      Ghép nối nhiều tầng <Tex>{"3 \\times 3"}</Tex> kèm hàm phi tuyến ReLU và giảm chiều bằng Stride / Pooling giúp vùng
      cảm thụ mở rộng dần từ cạnh mảnh tới toàn bộ vật thể.
    </>,
  ],
};

export default function CnnConvolutionLesson() {
  return <CompleteLesson data={data} />;
}
