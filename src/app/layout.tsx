import type { Metadata } from "next";
import { Be_Vietnam_Pro, JetBrains_Mono } from "next/font/google";
import "katex/dist/katex.min.css";
import "./globals.css";
import { SiteHeader } from "@/components/ui/SiteHeader";

const sans = Be_Vietnam_Pro({
  variable: "--font-sans-vn",
  subsets: ["latin", "vietnamese"],
  weight: ["300", "400", "500", "600", "700"],
});

const mono = JetBrains_Mono({
  variable: "--font-mono-vn",
  subsets: ["latin", "vietnamese"],
});

export const metadata: Metadata = {
  title: {
    default: "ML cơ bản · Lab — Hiểu Machine Learning qua công thức sống",
    template: "%s · ML cơ bản · Lab",
  },
  description:
    "Học Machine Learning theo toàn bộ 30 chương sách Machine Learning cơ bản, với công thức toán tương tác, trực quan hóa và phòng lab thí nghiệm.",
};

const themeInitScript = `(() => {
  try {
    const saved = localStorage.getItem("ml-theme");
    const dark = saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
    if (dark) document.documentElement.classList.add("dark");
  } catch {}
})();`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="vi"
      suppressHydrationWarning
      className={`${sans.variable} ${mono.variable} h-full antialiased`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeInitScript }} />
      </head>
      <body className="flex min-h-full flex-col">
        <SiteHeader />
        <div className="flex-1">{children}</div>
        <footer className="border-t border-line">
          <div className="mx-auto flex max-w-6xl flex-col gap-2 px-6 py-8 text-sm text-muted md:flex-row md:items-center md:justify-between">
            <p>
              Cấu trúc 8 phần · 30 chương dựa theo mục lục sách <em>Machine Learning cơ bản</em> của Vũ Hữu Tiệp. Nội
              dung và phòng lab được biên soạn phục vụ trực quan hóa tương tác.
            </p>
            <a
              href="https://machinelearningcoban.com"
              target="_blank"
              rel="noreferrer"
              className="arrow-link text-ink hover:text-accent"
            >
              Đọc sách gốc <span className="arrow">↗</span>
            </a>
          </div>
        </footer>
      </body>
    </html>
  );
}
