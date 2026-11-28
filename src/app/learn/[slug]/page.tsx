import type { ComponentType } from "react";
import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { allChapters, getChapter, phaseLabels } from "@/data/curriculum";
import { ScrollProgress } from "@/components/ui/ScrollProgress";
import { LessonSidebar } from "@/components/lesson/LessonSidebar";
import { ChapterBlueprint } from "@/components/lesson/ChapterBlueprint";

// Phần I: Toán cơ bản
import LinearAlgebraLesson from "@/content/g1/LinearAlgebraLesson";
import MatrixCalculusLesson from "@/content/g1/MatrixCalculusLesson";
import ProbabilityLesson from "@/content/g1/ProbabilityLesson";
import MleMapLesson from "@/content/g1/MleMapLesson";

// Phần II & III: Tổng quan, Hồi quy & Khởi động
import BasicConceptsLesson from "@/content/g2/BasicConceptsLesson";
import FeatureEngineeringLesson from "@/content/g2/FeatureEngineeringLesson";
import LinearRegressionLesson from "@/content/LinearRegressionLesson";
import OverfittingLesson from "@/content/g2/OverfittingLesson";
import KnnLesson from "@/content/g2/KnnLesson";
import KMeansLesson from "@/content/g2/KMeansLesson";
import NaiveBayesLesson from "@/content/g2/NaiveBayesLesson";

// Phần IV: Tối ưu Gradient & Mạng Neural
import GradientDescentLesson from "@/content/GradientDescentLesson";
import MomentumAdamLesson from "@/content/g3/MomentumAdamLesson";
import PerceptronLesson from "@/content/g3/PerceptronLesson";
import LogisticRegressionLesson from "@/content/g3/LogisticRegressionLesson";
import SoftmaxRegressionLesson from "@/content/g3/SoftmaxRegressionLesson";
import MlpBackpropLesson from "@/content/g3/MlpBackpropLesson";

// Phần V & VI: Hệ thống gợi ý & Giảm chiều dữ liệu
import ContentBasedLesson from "@/content/g4/ContentBasedLesson";
import CollaborativeFilteringLesson from "@/content/g4/CollaborativeFilteringLesson";
import MatrixFactorizationLesson from "@/content/g4/MatrixFactorizationLesson";
import SvdLesson from "@/content/g4/SvdLesson";
import PcaLesson from "@/content/g4/PcaLesson";
import LdaLesson from "@/content/g4/LdaLesson";

// Phần VII & VIII (Tối ưu lồi & Linear SVM)
import ConvexSetsFunctionsLesson from "@/content/g5/ConvexSetsFunctionsLesson";
import ConvexOptimizationLesson from "@/content/g5/ConvexOptimizationLesson";
import DualityKktLesson from "@/content/g5/DualityKktLesson";
import HardMarginSvmLesson from "@/content/g5/HardMarginSvmLesson";
import SoftMarginSvmLesson from "@/content/g5/SoftMarginSvmLesson";

// Phần VIII còn lại & Phần IX (Kernel/Multiclass SVM, Đánh giá, ID3, CNN)
import KernelSvmLesson from "@/content/g6/KernelSvmLesson";
import MulticlassSvmLesson from "@/content/g6/MulticlassSvmLesson";
import EvaluationMetricsLesson from "@/content/g6/EvaluationMetricsLesson";
import DecisionTreesLesson from "@/content/g6/DecisionTreesLesson";
import CnnConvolutionLesson from "@/content/g6/CnnConvolutionLesson";

const LESSON_REGISTRY: Record<string, ComponentType> = {
  "dai-so-tuyen-tinh": LinearAlgebraLesson,
  "giai-tich-ma-tran": MatrixCalculusLesson,
  "xac-suat": ProbabilityLesson,
  "mle-map": MleMapLesson,
  "khai-niem-co-ban": BasicConceptsLesson,
  "feature-engineering": FeatureEngineeringLesson,
  "hoi-quy-tuyen-tinh": LinearRegressionLesson,
  "overfitting": OverfittingLesson,
  "knn": KnnLesson,
  "k-means": KMeansLesson,
  "naive-bayes": NaiveBayesLesson,
  "gradient-descent": GradientDescentLesson,
  "momentum-adam": MomentumAdamLesson,
  "perceptron": PerceptronLesson,
  "logistic-regression": LogisticRegressionLesson,
  "softmax-regression": SoftmaxRegressionLesson,
  "mlp-backprop": MlpBackpropLesson,
  "content-based": ContentBasedLesson,
  "collaborative-filtering": CollaborativeFilteringLesson,
  "matrix-factorization": MatrixFactorizationLesson,
  "svd": SvdLesson,
  "pca": PcaLesson,
  "lda": LdaLesson,
  "tap-loi-ham-loi": ConvexSetsFunctionsLesson,
  "bai-toan-toi-uu-loi": ConvexOptimizationLesson,
  "doi-ngau": DualityKktLesson,
  "svm": HardMarginSvmLesson,
  "soft-margin-svm": SoftMarginSvmLesson,
  "kernel-svm": KernelSvmLesson,
  "multiclass-svm": MulticlassSvmLesson,
  "danh-gia-phan-lop": EvaluationMetricsLesson,
  "decision-trees": DecisionTreesLesson,
  "tich-chap-cnn": CnnConvolutionLesson,
};

export async function generateStaticParams() {
  return allChapters.map((c) => ({ slug: c.slug }));
}

export async function generateMetadata({
  params,
}: {
  params: Promise<{ slug: string }>;
}): Promise<Metadata> {
  const { slug } = await params;
  const found = getChapter(slug);
  if (!found) return { title: "Không tìm thấy chương" };
  const { chapter } = found;
  return {
    title: `Chương ${String(chapter.number).padStart(2, "0")}: ${chapter.title}`,
    description: chapter.summary,
  };
}

export default async function LessonPage({
  params,
}: {
  params: Promise<{ slug: string }>;
}) {
  const { slug } = await params;
  const found = getChapter(slug);
  if (!found) notFound();

  const { chapter, prev, next } = found;
  const LessonComponent = LESSON_REGISTRY[chapter.slug];
  const isReady = Boolean(LessonComponent) && chapter.status === "ready";

  return (
    <>
      <ScrollProgress />
      <main className="mx-auto max-w-6xl px-6 py-10 sm:py-14">
        {/* Breadcrumb */}
        <nav aria-label="Breadcrumb" className="mb-8 flex flex-wrap items-center gap-2 text-xs text-muted">
          <Link href="/#muc-luc" className="transition-colors hover:text-ink">
            Mục lục
          </Link>
          <span>/</span>
          <Link href={`/#phan-${chapter.part.id}`} className="transition-colors hover:text-ink">
            Phần {chapter.part.roman} · {chapter.part.title}
          </Link>
          <span>/</span>
          <span className="font-mono text-ink">Chương {String(chapter.number).padStart(2, "0")}</span>
        </nav>

        <div className="grid gap-12 xl:grid-cols-[minmax(0,1fr)_220px]">
          <article className="min-w-0">
            {/* Chapter Header */}
            <header className="border-b border-line pb-8">
              <div className="flex flex-wrap items-center gap-2.5 text-xs">
                <span className="rounded-full bg-ink px-2.5 py-0.5 font-mono text-paper">
                  Chương {String(chapter.number).padStart(2, "0")}
                </span>
                <span className="font-mono text-muted">{chapter.enTitle}</span>
                {isReady ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-green/10 px-2.5 py-0.5 font-semibold text-green">
                    <span className="live-dot" /> Có Phòng Lab tương tác
                  </span>
                ) : (
                  <span className="rounded-full bg-paper-2 px-2.5 py-0.5 font-mono text-muted">
                    {phaseLabels[chapter.phase]}
                  </span>
                )}
              </div>

              <h1 className="mt-4 text-3xl font-semibold tracking-tight sm:text-4xl lg:text-[42px]">
                {chapter.title}
              </h1>

              <p className="mt-3 max-w-2xl text-base leading-relaxed text-ink-2 sm:text-lg">
                {chapter.summary}
              </p>
            </header>

            {/* Body */}
            {LessonComponent ? <LessonComponent /> : <ChapterBlueprint chapter={chapter} />}

            {/* Prev / Next Chapter Navigation */}
            <nav
              aria-label="Điều hướng chương"
              className="mt-14 grid gap-4 border-t border-line pt-8 sm:grid-cols-2"
            >
              {prev ? (
                <Link
                  href={`/learn/${prev.slug}`}
                  className="group flex flex-col justify-between rounded-2xl border border-line bg-surface p-5 transition-all duration-300 hover:-translate-y-0.5 hover:border-ink/30"
                >
                  <span className="font-mono text-[11px] text-muted">← Chương trước</span>
                  <span className="mt-1.5 font-semibold tracking-tight group-hover:text-accent">
                    {String(prev.number).padStart(2, "0")}. {prev.title}
                  </span>
                </Link>
              ) : (
                <div />
              )}

              {next ? (
                <Link
                  href={`/learn/${next.slug}`}
                  className="group flex flex-col justify-between rounded-2xl border border-line bg-surface p-5 text-right transition-all duration-300 hover:-translate-y-0.5 hover:border-ink/30"
                >
                  <span className="font-mono text-[11px] text-muted">Chương tiếp theo →</span>
                  <span className="mt-1.5 font-semibold tracking-tight group-hover:text-accent">
                    {String(next.number).padStart(2, "0")}. {next.title}
                  </span>
                </Link>
              ) : (
                <div />
              )}
            </nav>
          </article>

          <LessonSidebar currentSlug={chapter.slug} isReady={isReady} />
        </div>
      </main>
    </>
  );
}
