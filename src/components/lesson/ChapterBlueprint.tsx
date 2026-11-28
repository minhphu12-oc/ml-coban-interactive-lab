import Link from "next/link";
import { phaseLabels, type Chapter, type Part } from "@/data/curriculum";
import { Tex } from "@/components/math/Tex";
import { Reveal } from "@/components/ui/Reveal";

/**
 * Rich formula-first preview for chapters scheduled in upcoming phases:
 * displays the chapter's core mathematical equations, visual intuition summary,
 * and interactive lab blueprint rather than an empty "coming soon" screen.
 */
export function ChapterBlueprint({ chapter }: { chapter: Chapter & { part: Part } }) {
  return (
    <div className="py-6">
      {/* Core Formulas */}
      <section id="cong-thuc" className="scroll-mt-24 py-6">
        <Reveal>
          <div className="mb-4 flex items-baseline gap-3">
            <span className="font-mono text-xs text-accent">01</span>
            <h2 className="text-2xl font-semibold tracking-tight">Công thức trọng tâm</h2>
          </div>
          <p className="mb-6 text-[15.5px] leading-relaxed text-ink-2">
            Những biểu thức toán học cốt lõi tạo nên xương sống của chương{" "}
            <strong>{chapter.title}</strong> ({chapter.enTitle}):
          </p>
        </Reveal>

        <div className="grid gap-4">
          {chapter.keyFormulas.map((f, i) => (
            <Reveal key={i} delay={i * 70}>
              <div className="rounded-2xl border border-line bg-surface px-6 py-7 text-center transition-shadow duration-300 hover:shadow-[0_14px_40px_-24px_rgba(0,0,0,0.22)]">
                <div className="mb-2 font-mono text-[11px] uppercase tracking-[0.18em] text-muted">
                  Biểu thức #{i + 1}
                </div>
                <Tex display>{f}</Tex>
              </div>
            </Reveal>
          ))}
        </div>
      </section>

      {/* Lab Blueprint */}
      <section id="lab" className="scroll-mt-24 py-8">
        <Reveal>
          <div className="mb-4 flex items-baseline gap-3">
            <span className="font-mono text-xs text-accent">02</span>
            <h2 className="text-2xl font-semibold tracking-tight">Thiết kế Phòng Lab dự kiến</h2>
          </div>
        </Reveal>

        <Reveal delay={80}>
          <div className="relative overflow-hidden rounded-3xl border border-line bg-surface p-7">
            <div className="bg-grid pointer-events-none absolute inset-0 opacity-60" />
            <div className="relative">
              <div className="inline-flex items-center gap-2 rounded-full border border-line bg-paper px-3 py-1 font-mono text-xs text-ink-2">
                <span className="h-2 w-2 rounded-full bg-accent" />
                Lộ trình: {phaseLabels[chapter.phase]}
              </div>

              <h3 className="mt-4 text-lg font-semibold tracking-tight">Mô phỏng tương tác sẽ hoạt động thế nào?</h3>
              <p className="mt-2 max-w-2xl text-[15.5px] leading-relaxed text-ink-2">{chapter.labIdea}</p>

              <div className="mt-6 flex flex-wrap items-center gap-3 border-t border-line pt-5">
                <span className="text-xs text-muted">Trong lúc chờ chương này, bạn có thể thực hành ngay tại:</span>
                <Link
                  href="/learn/hoi-quy-tuyen-tinh"
                  className="arrow-link rounded-full bg-ink px-4 py-1.5 text-xs font-medium text-paper transition-colors hover:bg-accent hover:text-white"
                >
                  Lab Hồi quy tuyến tính <span className="arrow">→</span>
                </Link>
                <Link
                  href="/learn/gradient-descent"
                  className="arrow-link rounded-full border border-line bg-surface px-4 py-1.5 text-xs font-medium text-ink transition-colors hover:border-ink/30"
                >
                  Lab Gradient Descent <span className="arrow">→</span>
                </Link>
              </div>
            </div>
          </div>
        </Reveal>
      </section>
    </div>
  );
}
