"use client";

import { useMemo, useState } from "react";
import Link from "next/link";
import { parts, phaseLabels, readyCount, allChapters, type Chapter } from "@/data/curriculum";
import { Tex } from "@/components/math/Tex";
import { Reveal } from "@/components/ui/Reveal";

type Filter = "all" | "ready" | "upcoming";

export function CurriculumExplorer() {
  const [filter, setFilter] = useState<Filter>("all");
  const [query, setQuery] = useState("");

  const normalizedQuery = query.trim().toLowerCase();
  const hasUpcoming = readyCount < allChapters.length;

  const filteredParts = useMemo(() => {
    return parts
      .map((p) => {
        const chapters = p.chapters.filter((c) => {
          if (filter === "ready" && c.status !== "ready") return false;
          if (filter === "upcoming" && c.status === "ready") return false;
          if (!normalizedQuery) return true;
          return (
            c.title.toLowerCase().includes(normalizedQuery) ||
            c.enTitle.toLowerCase().includes(normalizedQuery) ||
            c.summary.toLowerCase().includes(normalizedQuery) ||
            String(c.number).padStart(2, "0").includes(normalizedQuery)
          );
        });
        return { ...p, chapters };
      })
      .filter((p) => p.chapters.length > 0);
  }, [filter, normalizedQuery]);

  return (
    <section id="muc-luc" className="scroll-mt-20 border-t border-line py-20">
      <div className="mx-auto max-w-6xl px-6">
        <Reveal>
          <div className="flex flex-col justify-between gap-6 md:flex-row md:items-end">
            <div>
              <p className="font-mono text-xs uppercase tracking-[0.2em] text-accent">Mục lục toàn bộ sách</p>
              <h2 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
                {parts.length} phần · {allChapters.length} chương học thuật toán
              </h2>
              <p className="mt-2 max-w-xl text-sm leading-relaxed text-muted">
                Đi từ toán học nền tảng đến mạng nơ-ron, giảm chiều dữ liệu, tối ưu lồi và máy vector hỗ trợ — mỗi
                chương đều gắn liền với công thức toán học và phòng lab trực quan.
              </p>
            </div>

            {/* Filter & search controls */}
            <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center">
              {hasUpcoming && (
                <div className="inline-flex rounded-full border border-line bg-paper-2 p-1 text-xs">
                  {(
                    [
                      { id: "all", label: `Tất cả (${allChapters.length})` },
                      { id: "ready", label: `Có Phòng Lab (${readyCount})` },
                      { id: "upcoming", label: "Sắp mở" },
                    ] as const
                  ).map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setFilter(tab.id)}
                      className={`rounded-full px-3 py-1.5 font-medium transition-all duration-300 ${
                        filter === tab.id ? "bg-surface text-ink shadow-sm" : "text-muted hover:text-ink"
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              )}

              <div className="relative">
                <input
                  type="search"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Tìm chương, ví dụ: SVM, PCA, KNN..."
                  aria-label="Tìm chương học"
                  className="h-9 w-full rounded-full border border-line bg-surface px-4 text-xs text-ink placeholder:text-muted focus:border-accent focus:outline-none sm:w-64"
                />
              </div>
            </div>
          </div>
        </Reveal>

        {/* Quick Part Jump Pills */}
        {!normalizedQuery && filter === "all" && (
          <Reveal delay={80}>
            <div className="mt-8 flex flex-wrap gap-2">
              {parts.map((p) => (
                <a
                  key={p.id}
                  href={`#phan-${p.id}`}
                  className="rounded-full border border-line bg-surface px-3 py-1 text-xs text-ink-2 transition-all duration-200 hover:-translate-y-0.5 hover:border-ink/30 hover:text-ink"
                >
                  <span className="mr-1.5 font-mono text-muted">{p.roman}.</span>
                  {p.title}
                </a>
              ))}
            </div>
          </Reveal>
        )}

        {/* Parts List */}
        <div className="mt-12 flex flex-col gap-14">
          {filteredParts.length === 0 ? (
            <div className="rounded-3xl border border-dashed border-line bg-surface/60 py-14 text-center text-sm text-muted">
              Không tìm thấy chương nào khớp với “{query}”.{" "}
              <button
                type="button"
                onClick={() => {
                  setQuery("");
                  setFilter("all");
                }}
                className="font-medium text-accent underline underline-offset-4"
              >
                Xóa bộ lọc
              </button>
            </div>
          ) : (
            filteredParts.map((part) => (
              <div key={part.id} id={`phan-${part.id}`} className="scroll-mt-24">
                <Reveal>
                  <div className="mb-5 flex flex-col gap-1 border-b border-line pb-4 sm:flex-row sm:items-baseline sm:justify-between">
                    <div className="flex items-baseline gap-3">
                      <span className="font-mono text-sm font-semibold text-accent">Phần {part.roman}</span>
                      <h3 className="text-xl font-semibold tracking-tight">{part.title}</h3>
                    </div>
                    <p className="text-sm text-muted">{part.blurb}</p>
                  </div>
                </Reveal>

                <div className="grid gap-4 md:grid-cols-2">
                  {part.chapters.map((chapter, idx) => (
                    <Reveal key={chapter.slug} delay={Math.min(idx * 55, 220)}>
                      <ChapterCard chapter={chapter} />
                    </Reveal>
                  ))}
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </section>
  );
}

function ChapterCard({ chapter }: { chapter: Chapter }) {
  const isReady = chapter.status === "ready";

  return (
    <Link
      href={`/learn/${chapter.slug}`}
      className={`group flex h-full flex-col justify-between rounded-2xl border p-5 transition-all duration-300 hover:-translate-y-1 ${
        isReady
          ? "border-line bg-surface hover:border-accent hover:shadow-[0_22px_50px_-28px_rgba(47,91,255,0.4)]"
          : "border-line bg-surface/75 hover:border-ink/25 hover:bg-surface"
      }`}
    >
      <div>
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="font-mono text-xs text-muted">
              Chương {String(chapter.number).padStart(2, "0")}
            </span>
            <span className="text-line">·</span>
            <span className="font-mono text-[11px] text-muted">{chapter.enTitle}</span>
          </div>

          {isReady ? (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-green/10 px-2.5 py-0.5 text-[11px] font-semibold text-green">
              <span className="live-dot" />
              Interactive Lab
            </span>
          ) : (
            <span className="rounded-full bg-paper-2 px-2.5 py-0.5 font-mono text-[10.5px] text-muted">
              {phaseLabels[chapter.phase]}
            </span>
          )}
        </div>

        <h4 className="mt-2.5 text-lg font-semibold tracking-tight text-ink transition-colors group-hover:text-accent">
          {chapter.title}
        </h4>

        <p className="mt-1.5 text-[13.5px] leading-relaxed text-ink-2">{chapter.summary}</p>
      </div>

      {/* Formula strip */}
      <div className="mt-4 border-t border-line/80 pt-3">
        <div className="flex items-center justify-between gap-3">
          <div className="min-w-0 overflow-x-auto rounded-lg bg-paper-2/80 px-2.5 py-1.5 text-[12.5px]">
            <Tex>{chapter.keyFormulas[0]}</Tex>
          </div>
          <span className="arrow-link shrink-0 text-xs font-medium text-ink-2 group-hover:text-accent">
            {isReady ? "Vào học" : "Xem khung"} <span className="arrow">→</span>
          </span>
        </div>
      </div>
    </Link>
  );
}
