/**
 * Mục lục toàn diện 9 phần · 33 chương bám sát sách "Machine Learning cơ bản"
 * và hệ thống bài viết trên machinelearningcoban.com (Vũ Hữu Tiệp).
 */

export type ChapterStatus = "ready" | "coming-soon";
export type Phase = 1 | 2 | 3 | 4 | 5;

export type Chapter = {
  slug: string;
  number: number;
  title: string;
  enTitle: string;
  summary: string;
  keyFormulas: string[];
  labIdea: string;
  phase: Phase;
  status: ChapterStatus;
};

export type Part = {
  id: string;
  roman: string;
  title: string;
  blurb: string;
  chapters: Chapter[];
};

export const phaseLabels: Record<Phase, string> = {
  1: "Cốt lõi",
  2: "Cơ sở",
  3: "Phân lớp",
  4: "Đa chiều",
  5: "Mở rộng",
};

type RawChapter = Omit<Chapter, "number" | "status"> & { status?: ChapterStatus };

const raw: { id: string; roman: string; title: string; blurb: string; chapters: RawChapter[] }[] = [
  {
    id: "toan-co-ban",
    roman: "I",
    title: "Kiến thức toán cơ bản",
    blurb: "Ngôn ngữ của Machine Learning: không gian tuyến tính, đạo hàm ma trận, xác suất và ước lượng tham số.",
    chapters: [
      {
        slug: "dai-so-tuyen-tinh",
        title: "Ôn tập Đại số tuyến tính",
        enTitle: "Linear Algebra",
        summary: "Vector, tích vô hướng, phép nhân ma trận, định thức, chuẩn Lp, trị riêng — vector riêng và ma trận xác định dương.",
        keyFormulas: [
          "\\mathbf{A}\\mathbf{x} = \\mathbf{b}",
          "\\|\\mathbf{x}\\|_p = \\big(\\textstyle\\sum_i |x_i|^p\\big)^{1/p}",
          "\\mathbf{A}\\mathbf{v} = \\lambda \\mathbf{v}",
        ],
        labIdea: "Biến đổi hình học mặt phẳng qua ma trận 2×2: quan sát lưới tọa độ, diện tích định thức và vector riêng.",
        phase: 1,
        status: "ready",
      },
      {
        slug: "giai-tich-ma-tran",
        title: "Giải tích ma trận",
        enTitle: "Matrix Calculus",
        summary: "Gradient, ma trận Jacobian, Hessian, đạo hàm dạng toàn phương, tính chất vết (trace) và kiểm tra đạo hàm bằng sai phân trung tâm.",
        keyFormulas: [
          "\\nabla_{\\mathbf{x}}(\\mathbf{a}^T\\mathbf{x}) = \\mathbf{a}",
          "\\nabla_{\\mathbf{x}}(\\mathbf{x}^T\\mathbf{A}\\mathbf{x}) = (\\mathbf{A} + \\mathbf{A}^T)\\mathbf{x}",
          "f'(x) \\approx \\dfrac{f(x+\\epsilon)-f(x-\\epsilon)}{2\\epsilon}",
        ],
        labIdea: "Trường vector gradient trên mặt đồng mức bậc hai và kiểm chứng đạo hàm giải tích với sai phân trung tâm.",
        phase: 1,
        status: "ready",
      },
      {
        slug: "xac-suat",
        title: "Ôn tập Xác suất",
        enTitle: "Probability",
        summary: "Xác suất đồng thời, xác suất biên, xác suất có điều kiện, định lý Bayes, kỳ vọng, hiệp phương sai và phân phối chuẩn nhiều chiều.",
        keyFormulas: [
          "P(Y \\mid X) = \\dfrac{P(X \\mid Y)\\,P(Y)}{P(X)}",
          "\\mathbb{E}[X] = \\textstyle\\sum_x x\\,P(x)",
        ],
        labIdea: "Biểu đồ diện tích định lý Bayes cho bài toán chẩn đoán y khoa và hội tụ trung bình mẫu Monte Carlo.",
        phase: 1,
        status: "ready",
      },
      {
        slug: "mle-map",
        title: "Ước lượng tham số: MLE và MAP",
        enTitle: "Maximum Likelihood & MAP",
        summary: "Ước lượng hợp lý cực đại (log-likelihood), ước lượng hậu nghiệm cực đại với phân phối tiên nghiệm liên hợp và mối liên hệ với Regularization.",
        keyFormulas: [
          "\\theta_{\\text{MLE}} = \\arg\\max_{\\theta} \\textstyle\\sum_i \\log p(x_i \\mid \\theta)",
          "\\theta_{\\text{MAP}} = \\arg\\max_{\\theta}\\big(\\textstyle\\sum_i \\log p(x_i \\mid \\theta) + \\log p(\\theta)\\big)",
        ],
        labIdea: "Tung đồng xu với tiên nghiệm Beta(α, β): quan sát đường cong Prior, Likelihood, Posterior và sự dịch chuyển từ MAP về MLE.",
        phase: 1,
        status: "ready",
      },
    ],
  },
  {
    id: "tong-quan",
    roman: "II",
    title: "Tổng quan & Hồi quy",
    blurb: "Phân nhóm các thuật toán học máy, kỹ thuật đặc trưng, hồi quy tuyến tính và kiểm soát quá khớp.",
    chapters: [
      {
        slug: "khai-niem-co-ban",
        title: "Các khái niệm & Phân nhóm ML",
        enTitle: "ML Taxonomy & Generalization",
        summary: "Supervised, Unsupervised, Semi-supervised, Reinforcement Learning; tập Train/Validation/Test và phân rã Bias–Variance.",
        keyFormulas: [
          "\\hat{y} = f(\\mathbf{x};\\,\\mathbf{w})",
          "\\mathbb{E}[(y - \\hat{f})^2] = \\text{Bias}^2 + \\text{Var} + \\sigma^2",
        ],
        labIdea: "Khám phá 3 nhóm bài toán Hồi quy · Phân lớp · Phân cụm và biểu đồ đánh đổi Bias–Variance.",
        phase: 1,
        status: "ready",
      },
      {
        slug: "feature-engineering",
        title: "Xây dựng & Chuẩn hóa đặc trưng",
        enTitle: "Feature Engineering",
        summary: "Chuẩn hóa Z-score, Min-Max scaling, chuẩn hóa L2, mã hóa One-hot, Bag-of-Words và TF-IDF.",
        keyFormulas: [
          "\\tilde{x} = \\dfrac{x - \\mu}{\\sigma}",
          "\\text{tfidf}(t,d) = \\text{tf}(t,d)\\cdot\\log\\dfrac{N}{\\text{df}(t)}",
        ],
        labIdea: "So sánh đám mây đặc trưng lệch thang đo trước & sau chuẩn hóa cùng tốc độ hội tụ trên đường đồng mức hàm mất mát.",
        phase: 2,
        status: "ready",
      },
      {
        slug: "hoi-quy-tuyen-tinh",
        title: "Hồi quy tuyến tính",
        enTitle: "Linear Regression",
        summary: "Mô hình tuyến tính, hàm mất mát bình phương trung bình, đạo hàm ma trận, phương trình chuẩn, giả nghịch đảo và độ nhạy ngoại lai.",
        keyFormulas: [
          "J(\\mathbf{w}) = \\dfrac{1}{2N}\\textstyle\\sum_{i}(y_i - \\hat{y}_i)^2",
          "\\mathbf{w}^* = (\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}})^{-1}\\bar{\\mathbf{X}}^T\\mathbf{y}",
        ],
        labIdea: "Thêm, kéo, xóa điểm dữ liệu và thấy đường hồi quy cùng các ô vuông sai số cập nhật tức thì.",
        phase: 1,
        status: "ready",
      },
      {
        slug: "overfitting",
        title: "Overfitting & Regularization (Ridge / Lasso)",
        enTitle: "Overfitting & Regularization",
        summary: "Underfitting vs Overfitting, hồi quy đa thức, Cross-validation, Ridge Regression (L2), Lasso (L1 tạo nghiệm thưa) và Early Stopping.",
        keyFormulas: [
          "J_{\\text{Ridge}}(\\mathbf{w}) = J(\\mathbf{w}) + \\dfrac{\\lambda}{2}\\|\\mathbf{w}\\|_2^2",
          "J_{\\text{Lasso}}(\\mathbf{w}) = J(\\mathbf{w}) + \\lambda\\|\\mathbf{w}\\|_1",
        ],
        labIdea: "Chỉnh bậc đa thức d và hệ số phạt λ trên dữ liệu nhiễu, theo dõi sai số Train và Validation tách nhau.",
        phase: 2,
        status: "ready",
      },
    ],
  },
  {
    id: "khoi-dong",
    roman: "III",
    title: "Láng giềng, Phân cụm & Xác suất",
    blurb: "Ba thuật toán kinh điển mở đầu: KNN dựa trên khoảng cách, K-means không giám sát và bộ phân loại Naive Bayes.",
    chapters: [
      {
        slug: "knn",
        title: "K láng giềng gần nhất",
        enTitle: "K-Nearest Neighbors",
        summary: "Lazy learning, khoảng cách L1/L2, mẹo vector hóa ma trận khoảng cách không dùng vòng lặp, trọng số khoảng cách và lời nguyền số chiều.",
        keyFormulas: [
          "\\|\\mathbf{x}-\\mathbf{z}\\|_2^2 = \\|\\mathbf{x}\\|_2^2 + \\|\\mathbf{z}\\|_2^2 - 2\\mathbf{x}^T\\mathbf{z}",
          "w_j = \\dfrac{1}{d(\\mathbf{x}, \\mathbf{x}_j)^2 + \\epsilon}",
        ],
        labIdea: "Di chuyển điểm truy vấn trên mặt phẳng, thay đổi K và chuẩn khoảng cách để quan sát láng giềng cùng biên quyết định.",
        phase: 2,
        status: "ready",
      },
      {
        slug: "k-means",
        title: "Phân cụm K-means & Ứng dụng",
        enTitle: "K-means Clustering",
        summary: "Tối ưu xen kẽ (gán nhãn và cập nhật tâm cụm), chứng minh hàm mất mát giảm đơn điệu, khởi tạo K-means++, phương pháp Elbow và nén màu ảnh.",
        keyFormulas: [
          "\\mathcal{L}(\\mathbf{Y},\\mathbf{M}) = \\textstyle\\sum_{i=1}^N\\sum_{k=1}^K y_{ik}\\|\\mathbf{x}_i - \\mathbf{m}_k\\|_2^2",
          "\\mathbf{m}_k = \\dfrac{\\sum_i y_{ik}\\mathbf{x}_i}{\\sum_i y_{ik}}",
        ],
        labIdea: "Chạy từng bước Gán cụm / Cập nhật tâm trên miền Voronoi và xem hàm mục tiêu giảm dần qua từng bước.",
        phase: 2,
        status: "ready",
      },
      {
        slug: "naive-bayes",
        title: "Bộ phân loại Naive Bayes",
        enTitle: "Naive Bayes Classifier",
        summary: "Giả định độc lập có điều kiện, Multinomial / Bernoulli / Gaussian Naive Bayes, tổng log-probability chống tràn số dưới và làm trơn Laplace.",
        keyFormulas: [
          "c^* = \\arg\\max_{c}\\Big(\\log P(c) + \\textstyle\\sum_{i=1}^d \\log P(x_i \\mid c)\\Big)",
          "\\hat{\\lambda}_{ci} = \\dfrac{N_{ci} + \\alpha}{N_c + d\\alpha}",
        ],
        labIdea: "Lọc thư rác (Spam/Ham) tiếng Việt tương tác: bật/tắt từ khóa, chỉnh hệ số làm trơn Laplace α và theo dõi hậu nghiệm.",
        phase: 3,
        status: "ready",
      },
    ],
  },
  {
    id: "mang-neural",
    roman: "IV",
    title: "Tối ưu Gradient & Mạng Neural",
    blurb: "Từ quy tắc đi ngược đạo hàm tới các bộ tối ưu hiện đại, các mô hình phân lớp tuyến tính và lan truyền ngược đa tầng.",
    chapters: [
      {
        slug: "gradient-descent",
        title: "Gradient Descent (GD, SGD, Mini-batch)",
        enTitle: "Gradient Descent",
        summary: "Đạo hàm và hướng giảm nhanh nhất, điều kiện hội tụ theo đạo hàm bậc hai, Batch GD vs Stochastic GD vs Mini-batch GD và điều kiện dừng.",
        keyFormulas: [
          "\\theta_{t+1} = \\theta_t - \\eta\\,\\nabla_{\\theta} J(\\theta_t)",
          "\\mathbf{w}_{t+1} = \\mathbf{w}_t - \\dfrac{\\eta}{|\\mathcal{B}|}\\textstyle\\sum_{i \\in \\mathcal{B}} \\nabla \\ell_i(\\mathbf{w}_t)",
        ],
        labIdea: "Thả viên bi xuống hàm mất mát 1D/2D, chỉnh η để thấy hội tụ chậm, hội tụ nhanh hoặc phân kỳ.",
        phase: 1,
        status: "ready",
      },
      {
        slug: "momentum-adam",
        title: "Momentum, Nesterov (NAG) và Adam",
        enTitle: "Momentum, NAG & Adam",
        summary: "Quán tính vượt thung lũng hẹp, nhìn trước tương lai với Nesterov Accelerated Gradient, tốc độ học thích nghi AdaGrad/RMSprop và Adam.",
        keyFormulas: [
          "\\mathbf{v}_t = \\gamma\\mathbf{v}_{t-1} + \\eta\\nabla J(\\theta - \\gamma\\mathbf{v}_{t-1})",
          "\\theta_t = \\theta_{t-1} - \\dfrac{\\eta}{\\sqrt{\\hat{\\mathbf{v}}_t} + \\epsilon}\\hat{\\mathbf{m}}_t",
        ],
        labIdea: "Đua trực tiếp 4 bộ tối ưu (SGD, Momentum, NAG, Adam) trên điểm yên ngựa và thung lũng hẹp.",
        phase: 2,
        status: "ready",
      },
      {
        slug: "perceptron",
        title: "Perceptron Learning Algorithm (PLA)",
        enTitle: "Perceptron & Binary Classifiers",
        summary: "Mô hình nơ-ron phân lớp tuyến tính đầu tiên, hàm mất mát Perceptron, định lý hội tụ Novikoff, Pocket Algorithm và chiến lược One-vs-Rest / One-vs-One.",
        keyFormulas: [
          "\\hat{y} = \\operatorname{sgn}(\\mathbf{w}^T\\bar{\\mathbf{x}})",
          "\\mathbf{w} \\leftarrow \\mathbf{w} + y_i\\bar{\\mathbf{x}}_i",
        ],
        labIdea: "Quan sát vector pháp tuyến w và đường phân chia xoay từng bước mỗi khi bắt gặp điểm bị phân loại sai.",
        phase: 3,
        status: "ready",
      },
      {
        slug: "logistic-regression",
        title: "Hồi quy Logistic",
        enTitle: "Logistic Regression",
        summary: "Hàm kích hoạt Sigmoid, diễn giải xác suất Bernoulli, suy diễn hàm mất mát Binary Cross-Entropy từ MLE, log-odds và biên quyết định tuyến tính.",
        keyFormulas: [
          "\\sigma(s) = \\dfrac{1}{1 + e^{-s}}",
          "J(\\mathbf{w}) = -\\dfrac{1}{N}\\textstyle\\sum_{i=1}^N\\big(y_i\\log z_i + (1-y_i)\\log(1-z_i)\\big)",
        ],
        labIdea: "Đồ thị Sigmoid 1D và bản đồ trường xác suất 2D huấn luyện trực tiếp bằng Gradient Descent.",
        phase: 3,
        status: "ready",
      },
      {
        slug: "softmax-regression",
        title: "Hồi quy Softmax (Đa lớp)",
        enTitle: "Softmax Regression",
        summary: "Tổng quát hóa Logistic cho C lớp, mẹo trừ max chống tràn số mũ (numerical stability), tham số nhiệt độ (Temperature) và Cross-Entropy đa lớp.",
        keyFormulas: [
          "a_i = \\dfrac{\\exp((z_i - c)/\\tau)}{\\sum_{j=1}^C \\exp((z_j - c)/\\tau)}",
          "\\mathcal{L}(\\mathbf{y}, \\mathbf{a}) = -\\textstyle\\sum_{i=1}^C y_i \\log a_i",
        ],
        labIdea: "Kéo thanh điểm số z_i cùng nhiệt độ τ và xem phân phối Softmax + miền phân vùng 3 lớp thay đổi tức thì.",
        phase: 3,
        status: "ready",
      },
      {
        slug: "mlp-backprop",
        title: "Mạng Neural đa tầng & Backpropagation",
        enTitle: "MLP & Backpropagation",
        summary: "Bài toán XOR và giới hạn tuyến tính, hàm kích hoạt phi tuyến (ReLU, Tanh), lan truyền tiến, quy tắc chuỗi lan truyền ngược và hiện tượng triệt tiêu đạo hàm.",
        keyFormulas: [
          "\\mathbf{a}^{(l)} = f\\big(\\mathbf{W}^{(l)T}\\mathbf{a}^{(l-1)} + \\mathbf{b}^{(l)}\\big)",
          "\\mathbf{e}^{(l)} = \\big(\\mathbf{W}^{(l+1)}\\mathbf{e}^{(l+1)}\\big) \\odot f'(\\mathbf{z}^{(l)})",
        ],
        labIdea: "Huấn luyện mạng MLP 2 tầng trực tiếp trên dữ liệu XOR & vòng tròn đồng tâm, quan sát biên quyết định phi tuyến hình thành.",
        phase: 4,
        status: "ready",
      },
    ],
  },
  {
    id: "goi-y",
    roman: "V",
    title: "Hệ thống gợi ý",
    blurb: "Dự đoán mức độ yêu thích sản phẩm dựa trên đặc trưng nội dung, láng giềng cộng tác và phân rã nhân tử ma trận.",
    chapters: [
      {
        slug: "content-based",
        title: "Hệ thống gợi ý dựa trên nội dung",
        enTitle: "Content-based Recommender",
        summary: "Ma trận Utility, xây dựng vector đặc trưng sản phẩm (item profile) và học hồ sơ sở thích riêng cho từng người dùng bằng Ridge Regression.",
        keyFormulas: [
          "\\hat{y}_{mn} = \\mathbf{x}_m^T\\mathbf{w}_n + b_n",
          "J(\\mathbf{W},\\mathbf{b}) = \\dfrac{1}{2}\\textstyle\\sum_{n}\\sum_{m:\\,r_{mn}=1}(\\mathbf{x}_m^T\\mathbf{w}_n + b_n - y_{mn})^2 + \\dfrac{\\lambda}{2}\\|\\mathbf{W}\\|_F^2",
        ],
        labIdea: "Chấm điểm vài bộ phim và xem vector sở thích người dùng cùng bảng xếp hạng gợi ý cập nhật ngay lập tức.",
        phase: 4,
        status: "ready",
      },
      {
        slug: "collaborative-filtering",
        title: "Lọc cộng tác lân cận (User-user & Item-item)",
        enTitle: "Neighborhood-based CF",
        summary: "Chuẩn hóa trừ trung bình đánh giá (mean-centering), độ tương tự Cosine / Pearson, dự đoán từ K láng giềng gần nhất và ưu thế của Item-item CF.",
        keyFormulas: [
          "\\operatorname{sim}(\\mathbf{u}_i, \\mathbf{u}_j) = \\dfrac{\\bar{\\mathbf{u}}_i^T\\bar{\\mathbf{u}}_j}{\\|\\bar{\\mathbf{u}}_i\\|_2\\,\\|\\bar{\\mathbf{u}}_j\\|_2}",
          "\\hat{\\bar{y}}_{i,u} = \\dfrac{\\sum_{v \\in \\mathcal{N}_k} \\operatorname{sim}(u,v)\\,\\bar{y}_{i,v}}{\\sum_{v \\in \\mathcal{N}_k} |\\operatorname{sim}(u,v)|}",
        ],
        labIdea: "Bấm vào ô trống (?) trong ma trận đánh giá để tô sáng các người dùng tương đồng nhất và công thức nội suy điểm số.",
        phase: 4,
        status: "ready",
      },
      {
        slug: "matrix-factorization",
        title: "Phân rã ma trận trong Hệ thống gợi ý",
        enTitle: "Matrix Factorization CF",
        summary: "Không gian nhân tử ẩn (latent factors), xấp xỉ hạng thấp Y ≈ XW + thiên lệch (biases) và tối ưu bằng SGD / Alternating Least Squares.",
        keyFormulas: [
          "\\hat{y}_{mn} = \\mathbf{x}_m^T\\mathbf{w}_n + b_m + d_n + \\mu",
          "J(\\mathbf{X},\\mathbf{W}) = \\dfrac{1}{2}\\textstyle\\sum_{(m,n)\\in\\Omega}(y_{mn} - \\mathbf{x}_m^T\\mathbf{w}_n)^2 + \\dfrac{\\lambda}{2}(\\|\\mathbf{X}\\|_F^2 + \\|\\mathbf{W}\\|_F^2)",
        ],
        labIdea: "Chạy tối ưu phân rã hạng K để lấp đầy toàn bộ các ô khuyết trong ma trận đánh giá và theo dõi RMSE giảm dần.",
        phase: 4,
        status: "ready",
      },
    ],
  },
  {
    id: "giam-chieu",
    roman: "VI",
    title: "Giảm chiều dữ liệu",
    blurb: "Nén dữ liệu nhiều chiều về không gian nhỏ gọn mà vẫn bảo toàn cấu trúc hình học hoặc khả năng phân lớp.",
    chapters: [
      {
        slug: "svd",
        title: "Phân tích giá trị kỳ dị (SVD)",
        enTitle: "Singular Value Decomposition",
        summary: "Ý nghĩa hình học Xoay–Co giãn–Xoay, Truncated SVD, định lý xấp xỉ hạng thấp Eckart–Young–Mirsky và nén ảnh.",
        keyFormulas: [
          "\\mathbf{A} = \\mathbf{U}\\boldsymbol{\\Sigma}\\mathbf{V}^T",
          "\\mathbf{A}_k = \\textstyle\\sum_{i=1}^k \\sigma_i \\mathbf{u}_i \\mathbf{v}_i^T",
        ],
        labIdea: "Khám phá 3 bước biến đổi hình học UΣVᵀ và kéo thanh trượt hạng k để nén ma trận ảnh trực tiếp.",
        phase: 4,
        status: "ready",
      },
      {
        slug: "pca",
        title: "Phân tích thành phần chính (PCA)",
        enTitle: "Principal Component Analysis",
        summary: "Ma trận hiệp phương sai, tương đương giữa cực đại hóa phương sai và cực tiểu hóa sai số tái tạo, tỉ lệ phương sai giữ lại.",
        keyFormulas: [
          "\\mathbf{S} = \\dfrac{1}{N}\\hat{\\mathbf{X}}\\hat{\\mathbf{X}}^T",
          "\\mathbf{u}_1 = \\arg\\max_{\\|\\mathbf{u}\\|_2=1} \\mathbf{u}^T\\mathbf{S}\\mathbf{u}",
        ],
        labIdea: "Xoay trục chiếu 180° trên đám mây dữ liệu tương quan để quan sát phương sai hình chiếu đạt đỉnh tại PC1.",
        phase: 4,
        status: "ready",
      },
      {
        slug: "lda",
        title: "Phân tích biệt thức tuyến tính (LDA)",
        enTitle: "Linear Discriminant Analysis",
        summary: "Giảm chiều có giám sát: ma trận độ phân tán giữa các lớp (S_B) và trong nội bộ lớp (S_W), tiêu chuẩn Fisher và khi nào LDA vượt trội PCA.",
        keyFormulas: [
          "J(\\mathbf{w}) = \\dfrac{\\mathbf{w}^T\\mathbf{S}_B\\mathbf{w}}{\\mathbf{w}^T\\mathbf{S}_W\\mathbf{w}}",
          "\\mathbf{w}^* \\propto \\mathbf{S}_W^{-1}(\\mathbf{m}_1 - \\mathbf{m}_2)",
        ],
        labIdea: "So sánh trực tiếp trục chiếu PCA và trục chiếu LDA trên hai đám mây dữ liệu song song nghiêng.",
        phase: 4,
        status: "ready",
      },
    ],
  },
  {
    id: "toi-uu-loi",
    roman: "VII",
    title: "Tối ưu lồi",
    blurb: "Nền tảng toán học đảm bảo cực tiểu địa phương cũng là cực tiểu toàn cục và công cụ đối ngẫu Lagrange.",
    chapters: [
      {
        slug: "tap-loi-ham-loi",
        title: "Tập lồi và Hàm lồi",
        enTitle: "Convex Sets & Functions",
        summary: "Đoạn thẳng, tổ hợp lồi, epigraph, bất đẳng thức Jensen, điều kiện bậc nhất (tiếp tuyến chặn dưới) và điều kiện bậc hai (Hessian nửa xác định dương).",
        keyFormulas: [
          "f(\\theta\\mathbf{x} + (1-\\theta)\\mathbf{y}) \\le \\theta f(\\mathbf{x}) + (1-\\theta)f(\\mathbf{y})",
          "f(\\mathbf{y}) \\ge f(\\mathbf{x}) + \\nabla f(\\mathbf{x})^T(\\mathbf{y}-\\mathbf{x}) \\;\\Longleftrightarrow\\; \\nabla^2 f(\\mathbf{x}) \\succeq 0",
        ],
        labIdea: "Kéo dây cung nối hai điểm x, y và hệ số nội suy θ để kiểm chứng bất đẳng thức Jensen trên hàm lồi và không lồi.",
        phase: 4,
        status: "ready",
      },
      {
        slug: "bai-toan-toi-uu-loi",
        title: "Bài toán tối ưu lồi (LP, QP)",
        enTitle: "Convex Optimization Problems",
        summary: "Dạng chuẩn tối ưu lồi, miền khả thi đa diện, Quy hoạch tuyến tính (LP), Quy hoạch toàn phương (QP) và phép chiếu Euclid lên tập lồi.",
        keyFormulas: [
          "\\min_{\\mathbf{x}} f_0(\\mathbf{x}) \\;\\text{ s.t. }\\; f_i(\\mathbf{x}) \\le 0,\\; \\mathbf{A}\\mathbf{x} = \\mathbf{b}",
          "\\Pi_{\\mathcal{C}}(\\mathbf{z}) = \\arg\\min_{\\mathbf{x}\\in\\mathcal{C}} \\tfrac{1}{2}\\|\\mathbf{x}-\\mathbf{z}\\|_2^2",
        ],
        labIdea: "Di chuyển tâm mục tiêu và biên ràng buộc trên mặt phẳng 2D để xem nghiệm tối ưu trượt dọc miền khả thi.",
        phase: 4,
        status: "ready",
      },
      {
        slug: "doi-ngau",
        title: "Đối ngẫu Lagrange & Điều kiện KKT",
        enTitle: "Lagrange Duality & KKT",
        summary: "Hàm Lagrange, hàm đối ngẫu luôn lõm, đối ngẫu yếu & mạnh (điều kiện Slater) và 4 nhóm điều kiện tối ưu Karush–Kuhn–Tucker.",
        keyFormulas: [
          "g(\\boldsymbol{\\lambda}, \\boldsymbol{\\nu}) = \\inf_{\\mathbf{x}} \\Big(f_0(\\mathbf{x}) + \\textstyle\\sum_i \\lambda_i f_i(\\mathbf{x}) + \\sum_j \\nu_j h_j(\\mathbf{x})\\Big)",
          "\\lambda_i^* f_i(\\mathbf{x}^*) = 0,\\quad \\lambda_i^* \\ge 0",
        ],
        labIdea: "Chỉnh nhân tử Lagrange λ và biên ràng buộc để quan sát họ đường cong Lagrangian, đỉnh đối ngẫu g(λ) và độ lệch bù KKT.",
        phase: 4,
        status: "ready",
      },
    ],
  },
  {
    id: "svm",
    roman: "VIII",
    title: "Máy vector hỗ trợ (SVM)",
    blurb: "Từ siêu phẳng lề cực đại tới lề mềm chịu nhiễu, thủ thuật nhân phi tuyến và hàm mất mát Hinge đa lớp.",
    chapters: [
      {
        slug: "svm",
        title: "Support Vector Machine (Lề cứng)",
        enTitle: "Hard-margin SVM",
        summary: "Khoảng cách hình học từ điểm tới siêu phẳng, chuẩn hóa lề bằng 1, bài toán QP lồi, đối ngẫu Lagrange và tính thưa của các Support Vector.",
        keyFormulas: [
          "\\text{margin} = \\dfrac{2}{\\|\\mathbf{w}\\|_2}",
          "\\min_{\\mathbf{w}, b} \\tfrac{1}{2}\\|\\mathbf{w}\\|_2^2 \\;\\text{ s.t. }\\; y_n(\\mathbf{w}^T\\mathbf{x}_n + b) \\ge 1",
        ],
        labIdea: "Thêm hoặc kéo các điểm dữ liệu hai lớp và chứng kiến chỉ các Support Vector nằm trên biên lề mới quyết định siêu phẳng.",
        phase: 3,
        status: "ready",
      },
      {
        slug: "soft-margin-svm",
        title: "SVM lề mềm (Soft-margin & Hinge Loss)",
        enTitle: "Soft-margin SVM",
        summary: "Biến bù ξ_n cho dữ liệu lẫn nhiễu, hệ số đánh đổi C giữa độ rộng lề và lỗi vi phạm, sự tương đương với tối ưu không ràng buộc Hinge Loss.",
        keyFormulas: [
          "\\min_{\\mathbf{w},b,\\boldsymbol{\\xi}} \\tfrac{1}{2}\\|\\mathbf{w}\\|_2^2 + C\\textstyle\\sum_{n=1}^N \\xi_n",
          "J(\\mathbf{w},b) = \\textstyle\\sum_{n=1}^N \\max\\big(0,\\, 1 - y_n(\\mathbf{w}^T\\mathbf{x}_n+b)\\big) + \\dfrac{\\lambda}{2}\\|\\mathbf{w}\\|_2^2",
        ],
        labIdea: "Kéo thanh trượt C (thang log) để thấy lề co giãn và các đoạn vi phạm ξ_n xuất hiện trên dữ liệu nhiễu.",
        phase: 3,
        status: "ready",
      },
      {
        slug: "kernel-svm",
        title: "Kernel SVM (Thủ thuật nhân)",
        enTitle: "Kernel SVM",
        summary: "Ánh xạ đặc trưng Φ(x), tính tích vô hướng ngầm định qua hàm nhân (Polynomial, RBF/Gaussian), điều kiện Mercer và ảnh hưởng của γ.",
        keyFormulas: [
          "k(\\mathbf{x}, \\mathbf{z}) = \\Phi(\\mathbf{x})^T\\Phi(\\mathbf{z})",
          "k_{\\text{RBF}}(\\mathbf{x}, \\mathbf{z}) = \\exp\\big(-\\gamma\\|\\mathbf{x}-\\mathbf{z}\\|_2^2\\big)",
        ],
        labIdea: "Phân tách dữ liệu vòng tròn phi tuyến bằng RBF Kernel và bật góc nhìn nâng không gian 3D (x₁, x₂, x₁²+x₂²).",
        phase: 4,
        status: "ready",
      },
      {
        slug: "multiclass-svm",
        title: "Multi-class SVM (Hinge Loss đa lớp)",
        enTitle: "Multi-class SVM",
        summary: "Hàm mất mát Hinge đa lớp Weston–Watkins, ngưỡng an toàn Δ, đạo hàm ma trận gọn nhẹ và so sánh bản chất với Softmax Cross-Entropy.",
        keyFormulas: [
          "\\mathcal{L}_n = \\textstyle\\sum_{j \\ne y_n} \\max\\big(0,\\, \\Delta - z_{y_n} + z_j\\big)",
          "J(\\mathbf{W}) = \\dfrac{1}{N}\\textstyle\\sum_{n=1}^N \\mathcal{L}_n + \\dfrac{\\lambda}{2}\\|\\mathbf{W}\\|_F^2",
        ],
        labIdea: "Chỉnh điểm số các lớp z_j và lề an toàn Δ để so sánh trực quan thanh phạt Hinge Loss với xác suất Softmax.",
        phase: 4,
        status: "ready",
      },
    ],
  },
  {
    id: "danh-gia-cay-cnn",
    roman: "IX",
    title: "Đánh giá, Cây quyết định & CNN",
    blurb: "Các thước đo đánh giá mô hình thực chiến, thuật toán cây quyết định ID3 và phép tích chập 2 chiều trong Thị giác máy tính.",
    chapters: [
      {
        slug: "danh-gia-phan-lop",
        title: "Đánh giá hệ thống phân lớp",
        enTitle: "Classification Metrics & ROC-AUC",
        summary: "Bẫy Accuracy trên dữ liệu mất cân bằng, Ma trận nhầm lẫn (TP, FP, FN, TN), Precision, Recall, F_β-score và đường cong ROC–AUC.",
        keyFormulas: [
          "\\text{Precision} = \\dfrac{\\text{TP}}{\\text{TP}+\\text{FP}},\\quad \\text{Recall} = \\dfrac{\\text{TP}}{\\text{TP}+\\text{FN}}",
          "F_1 = \\dfrac{2\\cdot\\text{Precision}\\cdot\\text{Recall}}{\\text{Precision}+\\text{Recall}}",
        ],
        labIdea: "Kéo ngưỡng quyết định τ trên hai phân phối điểm số, xem Confusion Matrix và điểm vận hành trên đường cong ROC di chuyển tức thì.",
        phase: 5,
        status: "ready",
      },
      {
        slug: "decision-trees",
        title: "Cây quyết định (Decision Trees — ID3)",
        enTitle: "Decision Trees & ID3",
        summary: "Độ hỗn loạn thông tin Entropy, Information Gain, chỉ số Gini, thuật toán xây dựng cây tham lam ID3 và cắt tỉa chống quá khớp.",
        keyFormulas: [
          "H(S) = -\\textstyle\\sum_{c=1}^C p_c \\log_2 p_c",
          "\\text{IG}(S, A) = H(S) - \\textstyle\\sum_{v} \\dfrac{|S_v|}{|S|} H(S_v)",
        ],
        labIdea: "Khám phá đường cong Entropy và thử chia nhánh dữ liệu theo từng thuộc tính để tìm nhánh có Information Gain cao nhất.",
        phase: 5,
        status: "ready",
      },
      {
        slug: "tich-chap-cnn",
        title: "Tích chập 2 chiều & Mạng CNN",
        enTitle: "2D Convolution & CNN",
        summary: "Chia sẻ trọng số và trường tiếp nhận cục bộ, phép tích chập 2D với các bộ lọc biên/làm mờ, Padding, Stride, Max-Pooling và kích thước đầu ra.",
        keyFormulas: [
          "Y_{i,j} = \\textstyle\\sum_{u=0}^{F-1}\\sum_{v=0}^{F-1} X_{i\\cdot S + u,\\, j\\cdot S + v}\\, K_{u,v}",
          "W_{\\text{out}} = \\Big\\lfloor\\dfrac{W_{\\text{in}} - F + 2P}{S}\\Big\\rfloor + 1",
        ],
        labIdea: "Trượt bộ lọc Kernel 3×3 (Sobel dò cạnh, Sharpen, Blur) từng ô trên ảnh ma trận, chỉnh Padding & Stride để xem Feature Map.",
        phase: 5,
        status: "ready",
      },
    ],
  },
];

let counter = 0;
export const parts: Part[] = raw.map((p) => ({
  ...p,
  chapters: p.chapters.map((c) => ({
    ...c,
    number: ++counter,
    status: c.status ?? "ready",
  })),
}));

export const allChapters: (Chapter & { part: Part })[] = parts.flatMap((p) =>
  p.chapters.map((c) => ({ ...c, part: p })),
);

export function getChapter(slug: string) {
  const idx = allChapters.findIndex((c) => c.slug === slug);
  if (idx === -1) return null;
  return {
    chapter: allChapters[idx],
    prev: allChapters[idx - 1] ?? null,
    next: allChapters[idx + 1] ?? null,
  };
}

export const readyCount = allChapters.filter((c) => c.status === "ready").length;
