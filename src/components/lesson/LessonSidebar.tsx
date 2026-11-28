"use client";

import { useState } from "react";
import Link from "next/link";
import { parts } from "@/data/curriculum";

export function LessonSidebar({
  currentSlug,
  isReady,
}: {
  currentSlug: string;
  isReady: boolean;
}) {
  const [openAll, setOpenAll] = useState(false);

  const sections = isReady
    ? [
        { id: "truc-giac", index: "01", label: "Trực giác & Kiến thức" },
        { id: "cong-thuc", index: "02", label: "Công thức · Tại sao · Ví dụ" },
        { id: "lab", index: "03", label: "Phòng Lab tương tác" },
        { id: "ung-dung", index: "04", label: "Ứng dụng thực tế" },
        { id: "bai-tap", index: "05", label: "Bài tập & Lời giải" },
        { id: "ghi-nho", index: "06", label: "Điều cần nhớ" },
      ]
    : [
        { id: "cong-thuc", index: "01", label: "Công thức trọng tâm" },
        { id: "lab", index: "02", label: "Thiết kế Phòng Lab" },
      ];

  return (
    <aside className="hidden xl:block">
      <div className="sticky top-24 flex flex-col gap-6 text-xs">
        <div>
          <div className="mb-2.5 font-mono text-[10.5px] uppercase tracking-[0.18em] text-muted">
            Trong bài này
          </div>
          <ul className="flex flex-col gap-1 border-l border-line pl-3">
            {sections.map((s) => (
              <li key={s.id}>
                <a
                  href={`#${s.id}`}
                  className="flex items-center gap-2 py-1 text-ink-2 transition-colors hover:text-accent"
                >
                  <span className="font-mono text-[10px] text-muted">{s.index}</span>
                  <span>{s.label}</span>
                </a>
              </li>
            ))}
          </ul>
        </div>

        <div className="border-t border-line pt-4">
          <button
            type="button"
            onClick={() => setOpenAll((v) => !v)}
            className="flex w-full items-center justify-between font-mono text-[10.5px] uppercase tracking-[0.16em] text-muted transition-colors hover:text-ink"
          >
            <span>Chuyển chương nhanh</span>
            <span>{openAll ? "−" : "+"}</span>
          </button>

          {openAll && (
            <div className="fade-in mt-3 max-h-[52vh] space-y-3 overflow-y-auto pr-1">
              {parts.map((p) => (
                <div key={p.id}>
                  <div className="mb-1 font-mono text-[10px] font-semibold text-muted">
                    {p.roman}. {p.title}
                  </div>
                  <ul className="space-y-0.5">
                    {p.chapters.map((c) => {
                      const active = c.slug === currentSlug;
                      return (
                        <li key={c.slug}>
                          <Link
                            href={`/learn/${c.slug}`}
                            className={`flex items-center justify-between gap-2 rounded-lg px-2 py-1 transition-colors ${
                              active
                                ? "bg-accent-soft font-medium text-accent"
                                : "text-ink-2 hover:bg-paper-2 hover:text-ink"
                            }`}
                          >
                            <span className="truncate">
                              <span className="mr-1.5 font-mono text-[10px] opacity-60">
                                {String(c.number).padStart(2, "0")}
                              </span>
                              {c.title}
                            </span>
                            {c.status === "ready" && (
                              <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-green" title="Có Phòng Lab" />
                            )}
                          </Link>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </aside>
  );
}
