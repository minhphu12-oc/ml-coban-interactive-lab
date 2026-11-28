import Link from "next/link";
import { allChapters, parts, readyCount } from "@/data/curriculum";
import { HeroPreview } from "@/components/home/HeroPreview";
import { CurriculumExplorer } from "@/components/home/CurriculumExplorer";
import { Reveal } from "@/components/ui/Reveal";
import { Tex } from "@/components/math/Tex";

export default function HomePage() {
  return (
    <main>
      {/* ---------------- Hero ---------------- */}
      <section className="relative overflow-hidden pt-12 pb-20 sm:pt-16 sm:pb-24">
        <div className="bg-grid pointer-events-none absolute inset-0 -z-10" />

        <div className="mx-auto grid max-w-6xl items-center gap-12 px-6 lg:grid-cols-[1.15fr_0.85fr]">
          <div>
            <div
              className="rise inline-flex items-center gap-2 rounded-full border border-line bg-surface/90 px-3.5 py-1 text-xs text-ink-2 shadow-2xs"
              style={{ "--delay": "40ms" } as React.CSSProperties}
            >
              <span className="live-dot" />
              <span>
                {parts.length} phần · {allChapters.length} chương · {readyCount} phòng lab tương tác
              </span>
            </div>

            <h1 className="mt-6 text-4xl font-semibold leading-[1.14] tracking-tight sm:text-5xl lg:text-[54px]">
              <span className="rise" style={{ "--delay": "120ms" } as React.CSSProperties}>
                Hiểu bản chất
              </span>{" "}
              <span className="rise" style={{ "--delay": "210ms" } as React.CSSProperties}>
                Machine Learning
              </span>{" "}
              <span className="rise" style={{ "--delay": "300ms" } as React.CSSProperties}>
                qua{" "}
                <span
                  className="draw-underline text-accent"
                  style={{ "--delay": "760ms" } as React.CSSProperties}
                >
                  công thức sống
                </span>
                .
              </span>
            </h1>

            <p
              className="rise mt-6 max-w-xl text-base leading-relaxed text-ink-2 sm:text-lg"
              style={{ "--delay": "400ms" } as React.CSSProperties}
            >
              Dựa trên mục lục cuốn <em>Machine Learning cơ bản</em>, mỗi bài học biến ký hiệu toán học khô khan thành
              đồ thị chuyển động và phòng lab nơi bạn tự tay chạm, kéo và kiểm chứng từng công thức.
            </p>

            <div
              className="rise mt-8 flex flex-wrap items-center gap-3"
              style={{ "--delay": "500ms" } as React.CSSProperties}
            >
              <Link
                href="/learn/hoi-quy-tuyen-tinh"
                className="arrow-link inline-flex h-11 items-center gap-2 rounded-full bg-ink px-6 text-sm font-medium text-paper transition-all duration-300 hover:-translate-y-0.5 hover:bg-accent hover:text-white"
              >
                Bắt đầu với Hồi quy tuyến tính <span className="arrow">→</span>
              </Link>
              <Link
                href="/learn/gradient-descent"
                className="arrow-link inline-flex h-11 items-center gap-2 rounded-full border border-line bg-surface px-5 text-sm font-medium text-ink transition-all duration-300 hover:-translate-y-0.5 hover:border-ink/30"
              >
                Thử Lab Gradient Descent <span className="arrow">→</span>
              </Link>
              <a
                href="#muc-luc"
                className="inline-flex h-11 items-center px-3 text-sm text-muted transition-colors hover:text-ink"
              >
                Xem toàn bộ mục lục ↓
              </a>
            </div>
          </div>

          <div className="rise" style={{ "--delay": "320ms" } as React.CSSProperties}>
            <HeroPreview />
          </div>
        </div>
      </section>

      {/* ---------------- Three Pillars ---------------- */}
      <section className="border-t border-line bg-paper-2/40 py-16">
        <div className="mx-auto max-w-6xl px-6">
          <div className="grid gap-6 md:grid-cols-3">
            <Reveal delay={0}>
              <div className="group h-full rounded-2xl border border-line bg-surface p-6 transition-all duration-300 hover:-translate-y-1 hover:border-accent/40">
                <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl bg-accent-soft font-mono text-sm font-semibold text-accent transition-transform duration-300 group-hover:scale-110">
                  01
                </div>
                <h2 className="text-lg font-semibold tracking-tight">Công thức Toán học Tương tác</h2>
                <p className="mt-2 text-sm leading-relaxed text-ink-2">
                  Rê chuột hoặc bấm vào từng ký hiệu như <Tex>{"\\theta"}</Tex>, <Tex>{"\\eta"}</Tex>,{" "}
                  <Tex>{"\\nabla J(\\theta)"}</Tex> để đọc giải thích bản chất và xem ngay giá trị thực đang chạy.
                </p>
              </div>
            </Reveal>

            <Reveal delay={90}>
              <div className="group h-full rounded-2xl border border-line bg-surface p-6 transition-all duration-300 hover:-translate-y-1 hover:border-accent/40">
                <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl bg-coral-soft font-mono text-sm font-semibold text-coral transition-transform duration-300 group-hover:scale-110">
                  02
                </div>
                <h2 className="text-lg font-semibold tracking-tight">Trực quan hóa Bản chất</h2>
                <p className="mt-2 text-sm leading-relaxed text-ink-2">
                  Mọi biến đổi đại số đều gắn với hình học: lưới ma trận 2×2, miền Voronoi K-means, lề cực đại SVM,
                  thành phần chính PCA và biên quyết định mạng nơ-ron.
                </p>
              </div>
            </Reveal>

            <Reveal delay={180}>
              <div className="group h-full rounded-2xl border border-line bg-surface p-6 transition-all duration-300 hover:-translate-y-1 hover:border-accent/40">
                <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-xl bg-paper-2 font-mono text-sm font-semibold text-ink transition-transform duration-300 group-hover:scale-110">
                  03
                </div>
                <h2 className="text-lg font-semibold tracking-tight">Phòng Lab Thí nghiệm</h2>
                <p className="mt-2 text-sm leading-relaxed text-ink-2">
                  Tự thêm điểm ngoại lai, đua 4 bộ tối ưu trên điểm yên ngựa, nén ảnh bằng SVD hay huấn luyện MLP ngay
                  trên trình duyệt mà không cần cài đặt.
                </p>
              </div>
            </Reveal>
          </div>
        </div>
      </section>

      {/* ---------------- Featured Showcase Labs ---------------- */}
      <section className="border-t border-line py-16">
        <div className="mx-auto max-w-6xl px-6">
          <Reveal>
            <div className="mb-8 flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
              <div>
                <p className="font-mono text-xs uppercase tracking-[0.2em] text-green">Phòng Lab tiêu biểu</p>
                <h2 className="mt-1.5 text-2xl font-semibold tracking-tight sm:text-3xl">
                  Bắt đầu với những mô phỏng kinh điển
                </h2>
              </div>
              <p className="text-sm text-muted">Trải dài từ Hồi quy, Phân cụm, Tối ưu đến Mạng nơ-ron & SVM</p>
            </div>
          </Reveal>

          <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-3">
            {[
              {
                slug: "hoi-quy-tuyen-tinh",
                meta: "Chương 07 · Phần II",
                title: "Hồi quy tuyến tính",
                desc: "Thêm, kéo, xóa điểm dữ liệu; bật ô vuông sai số và so sánh nghiệm đóng với tự vặn trọng số.",
                tex: "\\mathbf{w}^* = (\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}})^{-1}\\bar{\\mathbf{X}}^T\\mathbf{y}",
              },
              {
                slug: "k-means",
                meta: "Chương 10 · Phần III",
                title: "Phân cụm K-means",
                desc: "Chạy từng bước gán cụm Voronoi và dịch chuyển tâm cụm, quan sát hàm mục tiêu giảm đơn điệu.",
                tex: "\\mathbf{m}_k = \\tfrac{1}{|\\mathcal{C}_k|}\\sum_{\\mathbf{x}\\in\\mathcal{C}_k}\\mathbf{x}",
              },
              {
                slug: "gradient-descent",
                meta: "Chương 12 · Phần IV",
                title: "Gradient Descent",
                desc: "Quan sát tiếp tuyến đạo hàm, kiểm chứng ngưỡng phân kỳ learning rate và Momentum 2D.",
                tex: "\\theta_{t+1} = \\theta_t - \\eta\\,\\nabla J(\\theta_t)",
              },
              {
                slug: "mlp-backprop",
                meta: "Chương 17 · Phần IV",
                title: "Mạng Neural & Backprop",
                desc: "Huấn luyện mạng đa tầng trực tiếp trên dữ liệu XOR & xoắn ốc, quan sát biên quyết định uốn cong.",
                tex: "\\mathbf{a}^{(l)} = f(\\mathbf{W}^{(l)T}\\mathbf{a}^{(l-1)}+\\mathbf{b}^{(l)})",
              },
              {
                slug: "pca",
                meta: "Chương 22 · Phần VI",
                title: "Phân tích PCA",
                desc: "Xoay trục chiếu 360° trên đám mây dữ liệu để tìm hướng cực đại hóa phương sai giữ lại.",
                tex: "\\max_{\\|\\mathbf{u}\\|_2=1} \\mathbf{u}^T\\mathbf{S}\\mathbf{u}",
              },
              {
                slug: "kernel-svm",
                meta: "Chương 29 · Phần VIII",
                title: "Kernel SVM",
                desc: "Tách dữ liệu phi tuyến bằng RBF Kernel và quan sát phép nâng không gian đặc trưng 3D.",
                tex: "k(\\mathbf{x},\\mathbf{z}) = \\exp(-\\gamma\\|\\mathbf{x}-\\mathbf{z}\\|_2^2)",
              },
            ].map((item, i) => (
              <Reveal key={item.slug} delay={i * 60}>
                <Link
                  href={`/learn/${item.slug}`}
                  className="group flex h-full flex-col justify-between rounded-3xl border border-line bg-surface p-6 transition-all duration-300 hover:-translate-y-1 hover:border-accent"
                >
                  <div>
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono text-muted">{item.meta}</span>
                      <span className="inline-flex items-center gap-1.5 rounded-full bg-green/10 px-2.5 py-0.5 font-semibold text-green">
                        <span className="live-dot" /> Lab
                      </span>
                    </div>
                    <h3 className="mt-3 text-xl font-semibold tracking-tight group-hover:text-accent">{item.title}</h3>
                    <p className="mt-2 text-sm leading-relaxed text-ink-2">{item.desc}</p>
                  </div>
                  <div className="mt-5 flex items-center justify-between gap-2 rounded-2xl bg-paper-2/70 px-3.5 py-2.5">
                    <div className="min-w-0 overflow-x-auto text-xs">
                      <Tex>{item.tex}</Tex>
                    </div>
                    <span className="arrow-link shrink-0 text-xs font-medium text-accent">
                      Mở <span className="arrow">→</span>
                    </span>
                  </div>
                </Link>
              </Reveal>
            ))}
          </div>
        </div>
      </section>

      {/* ---------------- Full Curriculum ---------------- */}
      <CurriculumExplorer />
    </main>
  );
}
