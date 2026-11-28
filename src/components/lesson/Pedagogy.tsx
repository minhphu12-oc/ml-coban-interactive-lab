"use client";

import { useState, type ReactNode } from "react";
import { LiveProvider } from "@/components/math/LiveStore";
import { InteractiveFormula, type TokenInfo } from "@/components/math/InteractiveFormula";
import { Tex } from "@/components/math/Tex";
import { Experiments, Section, Takeaways } from "@/components/lesson/Lesson";
import { Reveal } from "@/components/ui/Reveal";

/* ---------------- Types enforcing pedagogical completeness ---------------- */

export type WhyQA = {
  question: ReactNode;
  answer: ReactNode;
};

export type WorkedExample = {
  title: string;
  scenario: ReactNode;
  steps: ReactNode[];
  result: ReactNode;
};

export type FormulaSectionItem = {
  title: string;
  caption?: string;
  tex: string;
  tokens: Record<string, TokenInfo>;
  /** At least 1 "Tại sao?" question & answer explaining the formula's essence. */
  why: [WhyQA, ...WhyQA[]];
  /** Exactly 2 worked examples demonstrating how to apply this formula. */
  examples: [WorkedExample, WorkedExample];
};

export type SubtopicCard = {
  title: string;
  tex?: string;
  body: ReactNode;
};

export type ApplicationItem = {
  field: string;
  title: string;
  formulaLink?: string;
  description: ReactNode;
};

export type ExerciseKind = "Tính toán" | "Bản chất & Chứng minh" | "Thực hành & Bẫy thường gặp";

export type ExerciseItem = {
  title: string;
  kind: ExerciseKind;
  formulaTex?: string;
  sourceNote?: string;
  problem: ReactNode;
  hint?: ReactNode;
  solutionSteps: ReactNode[];
  finalAnswer: ReactNode;
};

export type CompleteLessonData = {
  intuition: ReactNode;
  subtopics: SubtopicCard[];
  formulas: FormulaSectionItem[];
  lab: ReactNode;
  experiments: ReactNode[];
  applications: ApplicationItem[];
  exercises: ExerciseItem[];
  takeaways: ReactNode[];
};

/* ---------------- Formula Card (Formula + Why? + 2 Examples) ---------------- */

export function FormulaDeepDiveCard({
  item,
  index,
}: {
  item: FormulaSectionItem;
  index: number;
}) {
  const [exIdx, setExIdx] = useState<0 | 1>(0);
  const currentExample = item.examples[exIdx];

  return (
    <div className="my-8 rounded-3xl border border-line bg-surface p-5 shadow-[0_18px_50px_-36px_rgba(0,0,0,0.28)] sm:p-7">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3.5">
        <div className="flex items-center gap-2.5">
          <span className="grid h-6 w-6 place-items-center rounded-full bg-accent-soft font-mono text-xs font-semibold text-accent">
            F{index + 1}
          </span>
          <h3 className="text-lg font-semibold tracking-tight text-ink">{item.title}</h3>
        </div>
        <span className="font-mono text-[11px] text-muted">Chạm ký hiệu để đồng bộ với Lab</span>
      </div>

      {/* Interactive Formula */}
      <InteractiveFormula tex={item.tex} tokens={item.tokens} caption={item.caption} />

      {/* Why? Q&A Block */}
      <div className="mt-5 space-y-3">
        {item.why.map((w, i) => (
          <div
            key={i}
            className="rounded-2xl border-l-2 border-accent bg-accent-soft/45 px-4 py-3.5 sm:px-5"
          >
            <div className="flex items-start gap-2 text-[14.5px] font-semibold text-ink">
              <span className="mt-0.5 shrink-0 rounded-md bg-accent px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-white">
                Tại sao?
              </span>
              <span>{w.question}</span>
            </div>
            <div className="mt-2 text-[14.5px] leading-relaxed text-ink-2">{w.answer}</div>
          </div>
        ))}
      </div>

      {/* 2 Worked Examples */}
      <div className="mt-6 rounded-2xl border border-line bg-paper/70 p-4 sm:p-5">
        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-green" />
            <span className="font-mono text-xs uppercase tracking-[0.15em] text-muted">
              2 Ví dụ áp dụng công thức
            </span>
          </div>

          <div className="inline-flex rounded-full border border-line bg-paper-2 p-0.5 text-xs">
            {([0, 1] as const).map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setExIdx(tab)}
                className={`rounded-full px-3 py-1 font-medium transition-all duration-200 ${
                  exIdx === tab ? "bg-surface text-ink shadow-2xs" : "text-muted hover:text-ink"
                }`}
              >
                Ví dụ {tab + 1}
              </button>
            ))}
          </div>
        </div>

        <div key={exIdx} className="fade-in">
          <h4 className="text-[15px] font-semibold text-ink">
            Ví dụ {exIdx + 1}: {currentExample.title}
          </h4>
          <div className="mt-1.5 text-[14.5px] leading-relaxed text-ink-2">
            {currentExample.scenario}
          </div>

          <ol className="mt-3 space-y-2 border-l border-line pl-4">
            {currentExample.steps.map((step, sIdx) => (
              <li key={sIdx} className="text-[14px] leading-relaxed text-ink-2">
                <span className="mr-2 font-mono text-xs font-semibold text-accent">
                  B{sIdx + 1}.
                </span>
                {step}
              </li>
            ))}
          </ol>

          <div className="mt-3.5 rounded-xl border border-line bg-surface px-3.5 py-2.5 text-[14px] text-ink">
            <span className="mr-2 font-mono text-xs font-semibold text-green">⇒ Kết luận:</span>
            {currentExample.result}
          </div>
        </div>
      </div>
    </div>
  );
}

/* ---------------- Subtopics Grid ---------------- */

export function SubtopicGrid({ items }: { items: SubtopicCard[] }) {
  return (
    <div className="my-6 grid gap-4 sm:grid-cols-2">
      {items.map((st, idx) => (
        <Reveal key={idx} delay={Math.min(idx * 60, 180)}>
          <div className="flex h-full flex-col justify-between rounded-2xl border border-line bg-surface p-5 transition-all duration-300 hover:border-ink/25">
            <div>
              <div className="mb-1.5 flex items-center gap-2">
                <span className="font-mono text-[11px] text-accent">#{idx + 1}</span>
                <h3 className="text-[15.5px] font-semibold tracking-tight text-ink">{st.title}</h3>
              </div>
              <div className="text-[14.5px] leading-relaxed text-ink-2">{st.body}</div>
            </div>
            {st.tex && (
              <div className="mt-3.5 overflow-x-auto rounded-xl bg-paper-2/80 px-3 py-2 text-center text-xs">
                <Tex>{st.tex}</Tex>
              </div>
            )}
          </div>
        </Reveal>
      ))}
    </div>
  );
}

/* ---------------- ML Applications Grid ---------------- */

export function ApplicationsGrid({ items }: { items: ApplicationItem[] }) {
  return (
    <div className="my-5 grid gap-4 md:grid-cols-3">
      {items.map((app, i) => (
        <Reveal key={i} delay={i * 65}>
          <div className="group flex h-full flex-col justify-between rounded-2xl border border-line bg-surface p-5 transition-all duration-300 hover:-translate-y-0.5 hover:border-accent/40">
            <div>
              <span className="inline-block rounded-full bg-paper-2 px-2.5 py-0.5 font-mono text-[10.5px] uppercase tracking-wider text-accent">
                {app.field}
              </span>
              <h3 className="mt-2.5 text-base font-semibold tracking-tight text-ink">
                {app.title}
              </h3>
              <div className="mt-2 text-[14px] leading-relaxed text-ink-2">{app.description}</div>
            </div>
            {app.formulaLink && (
              <div className="mt-4 overflow-x-auto border-t border-line/80 pt-2.5 text-xs text-muted">
                <Tex>{app.formulaLink}</Tex>
              </div>
            )}
          </div>
        </Reveal>
      ))}
    </div>
  );
}

/* ---------------- Interactive Exercises (Click to Reveal Solution) ---------------- */

const kindBadge: Record<ExerciseKind, string> = {
  "Tính toán": "bg-accent-soft text-accent",
  "Bản chất & Chứng minh": "bg-purple/15 text-purple",
  "Thực hành & Bẫy thường gặp": "bg-coral-soft text-coral",
};

export function ExerciseAccordion({ items }: { items: ExerciseItem[] }) {
  const [openMap, setOpenMap] = useState<Record<number, boolean>>({});
  const [hintMap, setHintMap] = useState<Record<number, boolean>>({});

  const allOpen = items.length > 0 && items.every((_, i) => openMap[i]);

  const toggleAll = () => {
    if (allOpen) {
      setOpenMap({});
    } else {
      const next: Record<number, boolean> = {};
      items.forEach((_, i) => {
        next[i] = true;
      });
      setOpenMap(next);
    }
  };

  return (
    <div className="my-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-muted">
          Tự nháp trước rồi bấm <strong>Xem hướng dẫn giải</strong> để đối chiếu từng bước biến đổi.
        </p>
        <button
          type="button"
          onClick={toggleAll}
          className="rounded-full border border-line bg-surface px-3 py-1 font-mono text-[11px] text-ink-2 transition-colors hover:border-ink/30 hover:text-ink"
        >
          {allOpen ? "Thu gọn tất cả" : "Mở tất cả lời giải"}
        </button>
      </div>

      <div className="space-y-4">
        {items.map((ex, idx) => {
          const isOpen = !!openMap[idx];
          const showHint = !!hintMap[idx];

          return (
            <Reveal key={idx} delay={Math.min(idx * 55, 180)}>
              <div className="overflow-hidden rounded-2xl border border-line bg-surface transition-colors duration-300 hover:border-ink/25">
                <div className="p-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="grid h-6 w-6 place-items-center rounded-full bg-ink font-mono text-[11px] text-paper">
                        {idx + 1}
                      </span>
                      <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${kindBadge[ex.kind]}`}>
                        {ex.kind}
                      </span>
                      {ex.sourceNote && (
                        <span className="font-mono text-[11px] text-muted">· {ex.sourceNote}</span>
                      )}
                    </div>
                    {ex.formulaTex && (
                      <div className="rounded-lg bg-paper-2 px-2.5 py-1 text-xs">
                        <Tex>{ex.formulaTex}</Tex>
                      </div>
                    )}
                  </div>

                  <h3 className="mt-3 text-base font-semibold tracking-tight text-ink">{ex.title}</h3>
                  <div className="mt-2 text-[15px] leading-relaxed text-ink-2">{ex.problem}</div>

                  {/* Action Buttons */}
                  <div className="mt-4 flex flex-wrap items-center gap-2.5">
                    <button
                      type="button"
                      onClick={() => setOpenMap((m) => ({ ...m, [idx]: !m[idx] }))}
                      aria-expanded={isOpen}
                      className={`inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 text-xs font-medium transition-all duration-200 active:scale-95 ${
                        isOpen
                          ? "bg-accent text-white"
                          : "bg-ink text-paper hover:bg-accent hover:text-white"
                      }`}
                    >
                      <span>{isOpen ? "Ẩn hướng dẫn giải" : "Xem hướng dẫn giải"}</span>
                      <span
                        className={`inline-block transition-transform duration-300 ${
                          isOpen ? "rotate-180" : ""
                        }`}
                      >
                        ▾
                      </span>
                    </button>

                    {ex.hint && !isOpen && (
                      <button
                        type="button"
                        onClick={() => setHintMap((m) => ({ ...m, [idx]: !m[idx] }))}
                        className="rounded-full border border-line bg-paper px-3 py-1.5 text-xs text-ink-2 transition-colors hover:text-ink"
                      >
                        {showHint ? "Ẩn gợi ý" : "💡 Gợi ý nhanh"}
                      </button>
                    )}
                  </div>

                  {showHint && !isOpen && ex.hint && (
                    <div className="fade-in mt-3 rounded-xl border border-dashed border-line bg-paper/80 px-3.5 py-2.5 text-[13.5px] text-ink-2">
                      <strong className="text-ink">Gợi ý: </strong>
                      {ex.hint}
                    </div>
                  )}
                </div>

                {/* Expandable Solution Panel */}
                {isOpen && (
                  <div className="fade-in border-t border-line bg-paper/75 px-5 py-5">
                    <div className="mb-3 font-mono text-[11px] uppercase tracking-[0.16em] text-accent">
                      Hướng dẫn giải từng bước
                    </div>
                    <ol className="space-y-2.5">
                      {ex.solutionSteps.map((step, sIdx) => (
                        <li key={sIdx} className="flex gap-2.5 text-[14.5px] leading-relaxed text-ink-2">
                          <span className="mt-0.5 shrink-0 font-mono text-xs font-semibold text-accent">
                            Bước {sIdx + 1}:
                          </span>
                          <div className="min-w-0 flex-1 overflow-x-auto">{step}</div>
                        </li>
                      ))}
                    </ol>
                    <div className="mt-4 rounded-xl border border-green/35 bg-green/10 px-4 py-3 text-[14.5px] text-ink">
                      <span className="mr-2 font-mono text-xs font-semibold text-green">✓ Đáp số:</span>
                      {ex.finalAnswer}
                    </div>
                  </div>
                )}
              </div>
            </Reveal>
          );
        })}
      </div>
    </div>
  );
}

/* ---------------- Full Unified Lesson View ---------------- */

export function CompleteLesson({ data }: { data: CompleteLessonData }) {
  return (
    <LiveProvider>
      <Section
        id="truc-giac"
        index="01"
        title="Trực giác & Kiến thức cốt lõi"
        kicker="Nắm trọn bức tranh tổng thể và các khái niệm quan trọng trong sách trước khi đi vào biến đổi đại số."
      >
        {data.intuition}
        {data.subtopics.length > 0 && <SubtopicGrid items={data.subtopics} />}
      </Section>

      <Section
        id="cong-thuc"
        index="02"
        title="Công thức, Câu hỏi “Tại sao?” & Ví dụ"
        kicker="Mỗi công thức đều đi kèm giải thích bản chất (Tại sao?) và 2 ví dụ tính toán cụ thể."
      >
        {data.formulas.map((f, idx) => (
          <FormulaDeepDiveCard key={idx} item={f} index={idx} />
        ))}
      </Section>

      <Section
        id="lab"
        index="03"
        title="Phòng Lab & Trực quan hóa"
        kicker="Tự tay điều chỉnh tham số, thêm dữ liệu và kiểm chứng công thức ngay trên đồ thị thời gian thực."
      >
        {data.lab}
        <Experiments items={data.experiments} />
      </Section>

      <Section
        id="ung-dung"
        index="04"
        title="Liên hệ Ứng dụng trong Machine Learning"
        kicker="Từ công thức trên giấy đến các hệ thống AI và sản phẩm thực tế."
      >
        <ApplicationsGrid items={data.applications} />
      </Section>

      <Section
        id="bai-tap"
        index="05"
        title="Bài tập Thực hành & Hướng dẫn giải"
        kicker="Tham khảo từ hệ thống bài tập cuốn Machine Learning cơ bản & machinelearningcoban.com."
      >
        <ExerciseAccordion items={data.exercises} />
      </Section>

      <Section id="ghi-nho" index="06" title="Điều cần nhớ">
        <Takeaways items={data.takeaways} />
      </Section>
    </LiveProvider>
  );
}
