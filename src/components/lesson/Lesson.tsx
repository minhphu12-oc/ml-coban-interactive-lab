import type { ReactNode } from "react";
import { Reveal } from "@/components/ui/Reveal";

/** Numbered lesson section with a scroll-reveal heading. */
export function Section({
  id,
  index,
  title,
  kicker,
  children,
}: {
  id: string;
  index: string;
  title: string;
  kicker?: string;
  children: ReactNode;
}) {
  return (
    <section id={id} className="scroll-mt-24 py-10 first:pt-4">
      <Reveal>
        <div className="mb-5 flex items-baseline gap-3">
          <span className="font-mono text-xs text-accent">{index}</span>
          <h2 className="text-2xl font-semibold tracking-tight">{title}</h2>
        </div>
        {kicker && <p className="-mt-3 mb-5 text-sm text-muted">{kicker}</p>}
      </Reveal>
      <div className="lesson-prose">{children}</div>
    </section>
  );
}

export function P({ children }: { children: ReactNode }) {
  return <p className="my-4 text-[16.5px] leading-[1.8] text-ink-2">{children}</p>;
}

export function Callout({ title, children }: { title: string; children: ReactNode }) {
  return (
    <Reveal>
      <div className="my-6 rounded-2xl border-l-2 border-accent bg-accent-soft/60 px-5 py-4">
        <div className="mb-1 text-[13px] font-semibold text-accent">{title}</div>
        <div className="text-[15px] leading-relaxed text-ink-2">{children}</div>
      </div>
    </Reveal>
  );
}

export function Experiments({ items }: { items: ReactNode[] }) {
  return (
    <ol className="my-6 grid gap-3 sm:grid-cols-2">
      {items.map((it, i) => (
        <Reveal key={i} delay={i * 70} as="li">
          <div className="group h-full rounded-2xl border border-line bg-surface p-4 transition-all duration-300 hover:-translate-y-0.5 hover:border-ink/20 hover:shadow-[0_12px_30px_-18px_rgba(0,0,0,0.3)]">
            <div className="mb-2 flex items-center gap-2">
              <span className="grid h-6 w-6 place-items-center rounded-full bg-ink font-mono text-[11px] text-paper transition-colors group-hover:bg-accent group-hover:text-white">
                {i + 1}
              </span>
              <span className="font-mono text-[11px] uppercase tracking-wider text-muted">Thí nghiệm</span>
            </div>
            <div className="text-[14.5px] leading-relaxed text-ink-2">{it}</div>
          </div>
        </Reveal>
      ))}
    </ol>
  );
}

export function Takeaways({ items }: { items: ReactNode[] }) {
  return (
    <ul className="my-4 flex flex-col gap-2.5">
      {items.map((it, i) => (
        <Reveal key={i} delay={i * 60} as="li">
          <div className="flex gap-3 text-[15.5px] leading-relaxed text-ink-2">
            <span className="mt-2.5 h-1.5 w-1.5 shrink-0 rounded-full bg-accent" />
            <span>{it}</span>
          </div>
        </Reveal>
      ))}
    </ul>
  );
}
