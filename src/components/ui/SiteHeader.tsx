import Link from "next/link";
import { ThemeToggle } from "./ThemeToggle";

export function SiteHeader() {
  return (
    <header className="sticky top-0 z-40 border-b border-line/80 bg-paper/80 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-6">
        <Link href="/" className="group flex items-center gap-2.5 font-semibold tracking-tight">
          <span className="relative grid h-7 w-7 place-items-center rounded-md bg-ink font-mono text-[13px] text-paper transition-transform duration-500 group-hover:rotate-[-8deg]">
            ∇
          </span>
          <span>
            ML cơ bản <span className="font-normal text-muted">· Lab</span>
          </span>
        </Link>
        <nav className="flex items-center gap-2 text-sm">
          <Link
            href="/#muc-luc"
            className="rounded-full px-3 py-1.5 text-ink-2 transition-colors hover:bg-paper-2 hover:text-ink"
          >
            Mục lục
          </Link>
          <ThemeToggle />
          <Link
            href="/learn/hoi-quy-tuyen-tinh"
            className="arrow-link rounded-full bg-ink px-3.5 py-1.5 text-paper transition-colors hover:bg-accent hover:text-white"
          >
            Bắt đầu học <span className="arrow">→</span>
          </Link>
        </nav>
      </div>
    </header>
  );
}
