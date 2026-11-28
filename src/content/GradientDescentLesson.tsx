"use client";

import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { GradientDescentLab } from "@/components/labs/GradientDescentLab";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  next: {
    label: "Tham số cập nhật θₜ₊₁",
    desc: "Vị trí mới sau bước nhảy hiện tại — nơi mũi tên xanh trên trục hoành chỉ tới.",
    live: "next",
    color: ACCENT,
  },
  theta: {
    label: "Tham số hiện tại θₜ",
    desc: "Giá trị biến tối ưu ở bước lặp thứ t.",
    live: "theta",
    color: INK,
  },
  eta: {
    label: "Tốc độ học η (Learning rate)",
    desc: "Hệ số dương quyết định độ lớn bước nhảy. Nhỏ quá thì bò chậm, lớn quá thì vọt qua đáy và phân kỳ.",
    live: "eta",
    color: ACCENT,
  },
  grad: {
    label: "Gradient ∇J(θₜ)",
    desc: "Vector đạo hàm chỉ hướng hàm tăng nhanh nhất; dấu trừ phía trước buộc thuật toán đi xuống dốc.",
    live: "grad",
    color: CORAL,
  },
  B: {
    label: "Mini-batch ℬ",
    desc: "Tập con ngẫu nhiên gồm |ℬ| mẫu dùng để ước lượng nhanh gradient ở mỗi bước cập nhật.",
    color: INK,
  },
  gamma: {
    label: "Hệ số quán tính γ",
    desc: "Tỉ lệ giữ lại vận tốc từ các bước trước (thường chọn 0.9).",
    live: "gamma",
    color: ACCENT,
  },
  v: {
    label: "Vận tốc tích lũy vₜ",
    desc: "Trung bình trượt có trọng số mũ của các gradient quá khứ.",
    live: "v",
    color: ACCENT,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Trong phần lớn các mô hình Machine Learning — từ Hồi quy Logistic, Mạng Neural đến Phân rã ma trận — phương
        trình <Tex>{"\\nabla_{\\theta} J(\\theta) = \\mathbf{0}"}</Tex> <strong>không có công thức nghiệm đóng</strong>{" "}
        (hoặc số chiều quá lớn khiến việc nghịch đảo ma trận bất khả thi). Ta cần một thuật toán lặp từng bước để tìm
        đáy thung lũng hàm mất mát.
      </P>
      <P>
        Hãy hình dung bạn bịt mắt đứng trên sườn đồi và muốn xuống chỗ thấp nhất: cảm nhận độ nghiêng ngay dưới bàn
        chân, rồi bước một bước về phía dốc xuống. Toán học gọi hướng dốc lên mạnh nhất là{" "}
        <strong>gradient <Tex>{"\\nabla J(\\theta)"}</Tex></strong>, nên hướng giảm mạnh nhất chính là{" "}
        <strong><Tex>{"-\\nabla J(\\theta)"}</Tex></strong>.
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Batch GD · Stochastic GD (SGD) · Mini-batch GD",
      tex: "|\\mathcal{B}| = N \\;\\text{(Batch)} \\quad\\text{vs}\\quad |\\mathcal{B}| = 1 \\;\\text{(SGD)} \\quad\\text{vs}\\quad |\\mathcal{B}| = 32..256",
      body: "Batch GD tính đạo hàm trên cả triệu mẫu mới đi 1 bước nên quá chậm. SGD chỉ lấy 1 mẫu ngẫu nhiên nên cập nhật cực nhanh và nhiễu giúp thoát cực tiểu nông. Thực tế hầu hết dùng Mini-batch GD để cân bằng tốc độ GPU và độ mượt.",
    },
    {
      title: "Ngưỡng hội tụ theo độ cong (Lipschitz / Hessian)",
      tex: "0 < \\eta < \\dfrac{2}{L}, \\quad L = \\lambda_{\\max}(\\nabla^2 J)",
      body: "Chiều có độ cong lớn nhất L quyết định trần của learning rate! Nếu η vượt 2/L, biên độ dao động tăng theo cấp số nhân sau mỗi bước và thuật toán nổ ra vô cùng.",
    },
    {
      title: "Cực tiểu địa phương & Điểm yên ngựa (Saddle Points)",
      tex: "\\nabla J(\\theta) = \\mathbf{0} \\;\\text{nhưng}\\; \\nabla^2 J \\text{ có cả trị riêng âm và dương}",
      body: "Trong không gian nhiều chiều của mạng neural, điểm có đạo hàm bằng 0 hiếm khi là cực tiểu địa phương mà phần lớn là điểm yên ngựa (lồi theo hướng này, lõm theo hướng kia).",
    },
    {
      title: "Điều kiện dừng (Stopping Criteria) & Learning Rate Decay",
      tex: "\\|\\nabla J(\\theta_t)\\|_2 < \\varepsilon \\quad\\text{hoặc}\\quad |J(\\theta_{t+1})-J(\\theta_t)| < \\delta",
      body: "Với SGD/Mini-batch, nhiễu ngẫu nhiên làm điểm lặp lắc lư quanh đáy chứ không dừng hẳn nếu giữ η cố định; do đó cần giảm dần η_t (cosine annealing / step decay).",
    },
  ],
  formulas: [
    {
      title: "Quy tắc cập nhật Gradient Descent cơ bản",
      caption: "Rê chuột lên từng thành phần để quan sát tiếp tuyến và mũi tên bước nhảy trên đồ thị Lab",
      tex: "\\tok{next}{\\theta_{t+1}} = \\tok{theta}{\\theta_t} - \\tok{eta}{\\eta}\\,\\tok{grad}{\\nabla_{\\theta} J(\\theta_t)}",
      tokens,
      why: [
        {
          question: <>Tại sao đi theo hướng <Tex>{"-\\nabla J(\\theta)"}</Tex> lại đảm bảo làm giảm giá trị hàm <Tex>{"J"}</Tex> khi <Tex>{"\\eta"}</Tex> đủ nhỏ?</>,
          answer: (
            <>
              Khai triển Taylor bậc nhất quanh <Tex>{"\\theta_t"}</Tex> cho ta:{" "}
              <Tex>{"J(\\theta_t - \\eta\\mathbf{g}) \\approx J(\\theta_t) - \\eta\\mathbf{g}^T\\mathbf{g} = J(\\theta_t) - \\eta\\|\\nabla J(\\theta_t)\\|_2^2"}</Tex>.
              Vì bình phương độ dài <Tex>{"\\|\\nabla J\\|_2^2 > 0"}</Tex> (khi chưa tới điểm dừng) và <Tex>{"\\eta > 0"}</Tex>,
              nên với <Tex>{"\\eta"}</Tex> đủ nhỏ, <Tex>{"J(\\theta_{t+1}) < J(\\theta_t)"}</Tex> được bảo đảm chặt chẽ!
            </>
          ),
        },
        {
          question: <>Tại sao khi gần tới đáy cực tiểu, dù giữ nguyên <Tex>{"\\eta"}</Tex>, các bước nhảy vẫn tự động ngắn dần?</>,
          answer: (
            <>
              Vì độ dài bước nhảy thực sự bằng <Tex>{"|\\eta \\cdot \\nabla J(\\theta_t)|"}</Tex>. Khi tiến sát đáy trơn,
              độ dốc <Tex>{"\\nabla J(\\theta_t) \\to 0"}</Tex>, nên bước đi tự nhiên thu nhỏ lại giúp tiếp cận mượt mà
              về điểm cực tiểu.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính 2 bước lặp đầu tiên trên hàm x² + 5sin(x) (Ví dụ sách MLCB)",
          scenario: (
            <>
              Cho <Tex>{"J(x) = x^2 + 5\\sin(x)"}</Tex> có đạo hàm <Tex>{"J'(x) = 2x + 5\\cos(x)"}</Tex>. Khởi tạo{" "}
              <Tex>{"x_0 = 5"}</Tex> (radian) với <Tex>{"\\eta = 0.1"}</Tex>.
            </>
          ),
          steps: [
            <>Bước 1: <Tex>{"J'(5) = 2(5) + 5\\cos(5) \\approx 10 + 5(0.2837) = 11.418"}</Tex>. Cập nhật <Tex>{"x_1 = 5 - 0.1(11.418) = 3.858"}</Tex>.</>,
            <>Bước 2: <Tex>{"J'(3.858) = 2(3.858) + 5\\cos(3.858) \\approx 7.716 + 5(-0.754) = 3.946"}</Tex>. Cập nhật <Tex>{"x_2 = 3.858 - 0.1(3.946) = 3.463"}</Tex>.</>,
          ],
          result: <>Hàm mục tiêu giảm nhanh từ <Tex>{"J(5) \\approx 20.21"}</Tex> xuống <Tex>{"J(3.463) \\approx 10.42"}</Tex> chỉ sau 2 bước!</>,
        },
        {
          title: "Thấy ngay hiện tượng phân kỳ khi η vượt ngưỡng 2/f''",
          scenario: (
            <>
              Xét hàm parabol đơn giản <Tex>{"J(\\theta) = 3\\theta^2"}</Tex> (cực tiểu tại <Tex>{"\\theta^* = 0"}</Tex>,{" "}
              <Tex>{"J''(\\theta) = 6 \\implies 2/J'' = 1/3 \\approx 0.333"}</Tex>). Chọn <Tex>{"\\theta_0 = 1"}</Tex> và{" "}
              <Tex>{"\\eta = 0.4 > 1/3"}</Tex>.
            </>
          ),
          steps: [
            <>Đạo hàm <Tex>{"J'(\\theta) = 6\\theta"}</Tex> nên <Tex>{"\\theta_{t+1} = \\theta_t - 0.4(6\\theta_t) = -1.4\\,\\theta_t"}</Tex>.</>,
            <>Dãy điểm lặp: <Tex>{"\\theta_0 = 1 \\to \\theta_1 = -1.4 \\to \\theta_2 = +1.96 \\to \\theta_3 = -2.744 \\dots"}</Tex></>,
          ],
          result: <>Mỗi bước văng sang sườn đối diện xa gấp <strong>1.4 lần</strong> bước trước — thuật toán phân kỳ ra vô cực!</>,
        },
      ],
    },
    {
      title: "Mini-batch Stochastic Gradient Descent",
      caption: "Ước lượng không chệch của gradient toàn cục chỉ bằng một lô nhỏ dữ liệu",
      tex: "\\tok{next}{\\mathbf{w}_{t+1}} = \\tok{theta}{\\mathbf{w}_t} - \\frac{\\tok{eta}{\\eta}}{|\\tok{B}{\\mathcal{B}_t}|} \\sum_{i \\in \\tok{B}{\\mathcal{B}_t}} \\tok{grad}{\\nabla_{\\mathbf{w}} \\ell(\\mathbf{x}_i, y_i;\\, \\mathbf{w}_t)}",
      tokens,
      why: [
        {
          question: <>Tại sao gradient tính trên một lô nhỏ <Tex>{"\\mathcal{B}_t"}</Tex> chỉ vài chục điểm lại đủ tốt để thay thế cả triệu điểm?</>,
          answer: (
            <>
              Vì các mẫu dữ liệu thường mang thông tin dư thừa cao (1,000 ảnh mèo có hướng giảm lỗi tương tự 1,000,000
              ảnh mèo). Về mặt xác suất, lấy mẫu ngẫu nhiên đều cho kỳ vọng{" "}
              <Tex>{"\\mathbb{E}_{\\mathcal{B}}[\\hat{\\mathbf{g}}_{\\mathcal{B}}] = \\nabla J(\\mathbf{w})"}</Tex> — là{" "}
              <strong>ước lượng không chệch</strong>, trong khi tốc độ cập nhật nhanh hơn hàng vạn lần!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Đếm số lần cập nhật trọng số trong 1 Epoch (Bài toán thực tế sách MLCB)",
          scenario: (
            <>
              Tập huấn luyện có <Tex>{"N = 60{,}000"}</Tex> ảnh (như MNIST). So sánh số lần cập nhật trọng số trong{" "}
              <strong>1 epoch</strong> của Batch GD, Mini-batch (<Tex>{"|\\mathcal{B}| = 100"}</Tex>) và SGD (<Tex>{"|\\mathcal{B}| = 1"}</Tex>).
            </>
          ),
          steps: [
            <>Batch GD duyệt hết 60,000 ảnh mới cập nhật <strong>1 lần</strong>.</>,
            <>Mini-batch chia thành <Tex>{"60{,}000 / 100 = 600"}</Tex> lô nên cập nhật <strong>600 lần</strong> mỗi epoch.</>,
            <>SGD cập nhật sau từng ảnh một: <strong>60,000 lần</strong> mỗi epoch.</>,
          ],
          result: <>Mini-batch cập nhật nhiều gấp 600 lần Batch GD trong cùng một lượt đọc dữ liệu, giúp hội tụ sớm hơn rất nhiều.</>,
        },
        {
          title: "Một bước cập nhật SGD cho Hồi quy tuyến tính",
          scenario: (
            <>
              Với 1 mẫu đơn lẻ <Tex>{"(x_i, y_i) = (2, 7)"}</Tex>, hàm lỗi tức thời <Tex>{"\\ell_i = \\frac{1}{2}(w_1 x_i + w_0 - y_i)^2"}</Tex>.
              Từ <Tex>{"\\mathbf{w}_0 = [0, 1]^T"}</Tex> (<Tex>{"w_0=0, w_1=1"}</Tex>) và <Tex>{"\\eta = 0.1"}</Tex>, tính <Tex>{"\\mathbf{w}_1"}</Tex>.
            </>
          ),
          steps: [
            <>Dự đoán hiện tại: <Tex>{"\\hat{y}_i = 1\\cdot 2 + 0 = 2"}</Tex>, sai số <Tex>{"e_i = \\hat{y}_i - y_i = -5"}</Tex>.</>,
            <>Gradient tức thời: <Tex>{"\\nabla \\ell_i = e_i\\bar{\\mathbf{x}}_i = -5 \\cdot [1, 2]^T = [-5, -10]^T"}</Tex>.</>,
            <>Cập nhật: <Tex>{"\\mathbf{w}_1 = [0, 1]^T - 0.1[-5, -10]^T = [0.5, 2.0]^T"}</Tex> (dự đoán mới tại <Tex>{"x=2"}</Tex> là <Tex>{"4.5"}</Tex>, tiến sát <Tex>{"7"}</Tex>!).</>,
          ],
          result: <>Trọng số mới <Tex>{"(w_0, w_1) = (0.5,\\, 2.0)"}</Tex> kéo dự đoán ngay lập tức về phía nhãn thật.</>,
        },
      ],
    },
    {
      title: "Gradient Descent với Quán tính (Momentum)",
      caption: "Tích lũy vận tốc để triệt tiêu dao động ngang và tăng tốc dọc đáy thung lũng",
      tex: "\\tok{v}{\\mathbf{v}_t} = \\tok{gamma}{\\gamma}\\,\\mathbf{v}_{t-1} + \\tok{eta}{\\eta}\\,\\tok{grad}{\\nabla_{\\theta} J(\\theta_t)}, \\qquad \\tok{next}{\\theta_{t+1}} = \\tok{theta}{\\theta_t} - \\tok{v}{\\mathbf{v}_t}",
      tokens,
      why: [
        {
          question: <>Tại sao Momentum vừa giảm được dao động zig-zag ở vách hẹp lại vừa đi nhanh hơn dọc lòng máng?</>,
          answer: (
            <>
              Dọc theo chiều vách dốc hẹp, gradient liên tục đổi dấu (<Tex>{"+, -, +, -"}</Tex>) nên khi cộng dồn vào{" "}
              <Tex>{"\\mathbf{v}_t"}</Tex> chúng tự triệt tiêu nhau. Ngược lại, dọc theo chiều đáy thung lũng thoải,
              gradient giữ nguyên một dấu qua nhiều bước nên cộng hưởng giúp vận tốc tăng lên tới hệ số{" "}
              <Tex>{"\\frac{1}{1-\\gamma}"}</Tex> (với <Tex>{"\\gamma = 0.9"}</Tex>, tăng tốc gấp 10 lần)!
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính vận tốc tích lũy dọc sườn dốc cùng chiều",
          scenario: (
            <>
              Giả sử gradient giữ xấp xỉ không đổi <Tex>{"g = 2"}</Tex> trong 3 bước đầu, <Tex>{"v_0 = 0,\\, \\gamma = 0.9,\\, \\eta = 0.1"}</Tex>.
            </>
          ),
          steps: [
            <>Bước 1: <Tex>{"v_1 = 0.9(0) + 0.1(2) = 0.20"}</Tex>.</>,
            <>Bước 2: <Tex>{"v_2 = 0.9(0.20) + 0.20 = 0.38"}</Tex>.</>,
            <>Bước 3: <Tex>{"v_3 = 0.9(0.38) + 0.20 = 0.542"}</Tex> (tiến dần tới vận tốc giới hạn <Tex>{"\\frac{0.2}{1-0.9} = 2.0"}</Tex>).</>,
          ],
          result: <>Bước đi tăng dần từ <strong>0.20 → 0.38 → 0.542</strong> dù độ dốc không đổi, giúp vượt nhanh vùng sườn thoải.</>,
        },
        {
          title: "Triệt tiêu dao động khi gradient đổi dấu",
          scenario: (
            <>
              Theo phương ngang thung lũng hẹp, bước 1 có <Tex>{"g_1 = +10"}</Tex>, bước 2 vọt sang bờ đối diện có{" "}
              <Tex>{"g_2 = -10"}</Tex> (<Tex>{"\\gamma = 0.8,\\, \\eta = 0.1"}</Tex>).
            </>
          ),
          steps: [
            <>Bước 1: <Tex>{"v_1 = 0.1(10) = 1.0"}</Tex>.</>,
            <>Bước 2: Nếu không có Momentum thì nhảy lùi <Tex>{"-1.0"}</Tex>; có Momentum: <Tex>{"v_2 = 0.8(1.0) + 0.1(-10) = -0.2"}</Tex>.</>,
          ],
          result: <>Biên độ giật ngang giảm <strong>5 lần</strong> (từ 1.0 xuống 0.2), giúp quỹ đạo mượt hơn hẳn.</>,
        },
      ],
    },
  ],
  lab: <GradientDescentLab />,
  experiments: [
    <>Trên hàm <Tex>{"x^2 + 5\\sin(x)"}</Tex>, đặt <Tex>{"\\eta = 0.01"}</Tex> (hội tụ rùa bò) rồi nâng lên <Tex>{"\\eta = 0.10"}</Tex> (hội tụ nhanh về <Tex>{"x \\approx -1.11"}</Tex>).</>,
    <>Tăng dần <Tex>{"\\eta"}</Tex> qua ngưỡng <Tex>{"0.29 \\to 0.35"}</Tex> để chứng kiến ranh giới lý thuyết <Tex>{"2/f''(x^*) \\approx 0.31"}</Tex> giữa dao động tắt dần và nổ phân kỳ.</>,
    <>Đổi sang hàm <Tex>{"x^4 - 3x^2 + x"}</Tex>: click chọn <Tex>{"\\theta_0 = +2"}</Tex> (kẹt ở cực tiểu địa phương nông bên phải) rồi click <Tex>{"\\theta_0 = -2"}</Tex> (rơi vào cực tiểu toàn cục sâu bên trái).</>,
    <>Chọn tab <strong>2D</strong>, chạy với Momentum tắt (đường zig-zag dày đặc), sau đó bật <strong>Momentum</strong> và giảm <Tex>{"\\eta \\approx 0.05"}</Tex> để xem đường lượn mượt về tâm.</>,
  ],
  applications: [
    {
      field: "Huấn luyện Mô hình Ngôn ngữ Lớn",
      title: "Xương sống của mọi mô hình Deep Learning",
      formulaLink: "\\theta_{t+1} = \\theta_t - \\eta_t \\hat{\\mathbf{g}}_t",
      description: "Từ GPT, Gemini đến Stable Diffusion với hàng trăm tỷ tham số đều được huấn luyện bằng các biến thể của Mini-batch Stochastic Gradient Descent qua hàng triệu bước lặp.",
    },
    {
      field: "Thị giác máy tính & Đồ họa",
      title: "Tối ưu hóa Neural Radiance Fields (NeRF / 3DGS)",
      formulaLink: "\\min_{\\theta} \\sum_{\\mathbf{r}}\\|\\hat{C}(\\mathbf{r};\\theta) - C(\\mathbf{r})\\|_2^2",
      description: "Dựng cảnh 3D chân thực từ vài chục bức ảnh 2D bằng cách dùng Gradient Descent tinh chỉnh trực tiếp tọa độ, độ trong suốt và màu sắc của hàng triệu hạt Gaussian.",
    },
    {
      field: "An toàn AI & Giải thích mô hình",
      title: "Tấn công đối kháng (FGSM) & Feature Visualization",
      formulaLink: "\\mathbf{x}_{\\text{adv}} = \\mathbf{x} + \\epsilon\\,\\operatorname{sgn}(\\nabla_{\\mathbf{x}} J)",
      description: "Thay vì cập nhật trọng số w để giảm lỗi, ta cố định mạng và đi cùng hướng gradient theo ảnh đầu vào x để tìm nhiễu đối kháng hoặc hiểu neuron đang nhìn gì.",
    },
  ],
  exercises: [
    {
      title: "Tìm khoảng Learning Rate η để Gradient Descent hội tụ trên hàm toàn phương",
      kind: "Bản chất & Chứng minh",
      formulaTex: "J(\\mathbf{x}) = \\tfrac{1}{2}\\mathbf{x}^T\\mathbf{A}\\mathbf{x}",
      sourceNote: "Bài toán nền tảng sách MLCB Chương 12",
      problem: (
        <>
          Cho ma trận đối xứng xác định dương <Tex>{"\\mathbf{A} \\in \\mathbb{R}^{d\\times d}"}</Tex> có các trị riêng{" "}
          <Tex>{"0 < \\lambda_{\\min} \\le \\dots \\le \\lambda_{\\max}"}</Tex>. Tìm điều kiện chính xác của{" "}
          <Tex>{"\\eta > 0"}</Tex> để quy tắc <Tex>{"\\mathbf{x}_{t+1} = \\mathbf{x}_t - \\eta \\nabla J(\\mathbf{x}_t)"}</Tex>{" "}
          hội tụ về <Tex>{"\\mathbf{0}"}</Tex> với mọi điểm xuất phát <Tex>{"\\mathbf{x}_0"}</Tex>.
        </>
      ),
      hint: <>Chéo hóa trực giao <Tex>{"\\mathbf{A} = \\mathbf{Q}\\boldsymbol{\\Lambda}\\mathbf{Q}^T"}</Tex> và yêu cầu trị tuyệt đối của mọi nhân tử co nhỏ hơn 1.</>,
      solutionSteps: [
        <>Ta có <Tex>{"\\nabla J(\\mathbf{x}) = \\mathbf{A}\\mathbf{x}"}</Tex>, nên <Tex>{"\\mathbf{x}_{t+1} = (\\mathbf{I} - \\eta\\mathbf{A})\\mathbf{x}_t = (\\mathbf{I} - \\eta\\mathbf{A})^{t+1}\\mathbf{x}_0"}</Tex>.</>,
        <>Chéo hóa <Tex>{"\\mathbf{A} = \\mathbf{Q}\\boldsymbol{\\Lambda}\\mathbf{Q}^T"}</Tex>, suy ra <Tex>{"(\\mathbf{I} - \\eta\\mathbf{A})^t = \\mathbf{Q}\\operatorname{diag}\\big((1 - \\eta\\lambda_i)^t\\big)\\mathbf{Q}^T"}</Tex>.</>,
        <>Để <Tex>{"\\mathbf{x}_t \\to \\mathbf{0}"}</Tex> với mọi <Tex>{"\\mathbf{x}_0"}</Tex>, cần <Tex>{"|1 - \\eta\\lambda_i| < 1 \\iff -1 < 1 - \\eta\\lambda_i < 1"}</Tex> với mọi <Tex>{"i"}</Tex>.</>,
        <>Vì <Tex>{"\\lambda_i > 0"}</Tex>, điều kiện mạnh nhất rơi vào <Tex>{"\\lambda_{\\max}"}</Tex>: <Tex>{"\\eta\\lambda_{\\max} < 2 \\iff \\eta < \\frac{2}{\\lambda_{\\max}}"}</Tex>.</>,
      ],
      finalAnswer: <>Gradient Descent hội tụ khi và chỉ khi <Tex>{"0 < \\eta < \\dfrac{2}{\\lambda_{\\max}(\\mathbf{A})}"}</Tex>.</>,
    },
    {
      title: "Tính tay ngưỡng phân kỳ trên thung lũng hẹp 2D trong Lab",
      kind: "Tính toán",
      formulaTex: "f(x, y) = \\tfrac{1}{2}x^2 + 5y^2",
      sourceNote: "Liên hệ trực tiếp tab 2D của Phòng Lab",
      problem: (
        <>
          Xét hàm 2 biến <Tex>{"f(x, y) = \\frac{1}{2}x^2 + 5y^2"}</Tex> đang có trong tab 2D của Phòng Lab. Hãy tính ma
          trận Hessian, số điều kiện <Tex>{"\\kappa = \\lambda_{\\max}/\\lambda_{\\min}"}</Tex>, ngưỡng <Tex>{"\\eta_{\\max}"}</Tex>{" "}
          gây phân kỳ và giá trị <Tex>{"\\eta^*"}</Tex> tối ưu tốc độ hội tụ.
        </>
      ),
      hint: <>Viết <Tex>{"f(x, y) = \\frac{1}{2}[x, y]\\begin{bmatrix}1&0\\\\0&10\\end{bmatrix}[x, y]^T"}</Tex>.</>,
      solutionSteps: [
        <>Gradient <Tex>{"\\nabla f = [x,\\, 10y]^T"}</Tex>, nên ma trận Hessian là <Tex>{"\\mathbf{H} = \\begin{bmatrix}1 & 0\\\\ 0 & 10\\end{bmatrix}"}</Tex>.</>,
        <>Hai trị riêng là <Tex>{"\\lambda_{\\min} = 1"}</Tex> và <Tex>{"\\lambda_{\\max} = 10"}</Tex>, số điều kiện <Tex>{"\\kappa = 10 / 1 = 10"}</Tex>.</>,
        <>Ngưỡng hội tụ tối đa: <Tex>{"\\eta_{\\max} = \\frac{2}{\\lambda_{\\max}} = \\frac{2}{10} = 0.20"}</Tex> (nếu đặt <Tex>{"\\eta > 0.20"}</Tex> trong Lab, tọa độ <Tex>{"y"}</Tex> sẽ nổ tung!).</>,
        <>Tốc độ co tốt nhất đạt được khi <Tex>{"1 - \\eta\\lambda_{\\min} = - (1 - \\eta\\lambda_{\\max}) \\implies \\eta^* = \\frac{2}{\\lambda_{\\min}+\\lambda_{\\max}} = \\frac{2}{11} \\approx 0.1818"}</Tex>.</>,
      ],
      finalAnswer: <><Tex>{"\\kappa = 10"}</Tex>, hội tụ khi <Tex>{"0 < \\eta < 0.20"}</Tex>, và tốc độ học tối ưu cho GD chuẩn là <Tex>{"\\eta^* = \\frac{2}{11} \\approx 0.182"}</Tex>.</>,
    },
    {
      title: "Bẫy thực hành: Tại sao hàm mất mát biến thành NaN chỉ sau vài bước lặp?",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "w_{t+1} = w_t - \\eta \\cdot \\frac{1}{N}\\sum x_i(w_t x_i - y_i)",
      sourceNote: "Lỗi kinh điển khi tự cài đặt GD trên machinelearningcoban.com",
      problem: (
        <>
          Một bạn sinh viên tự code Gradient Descent dự đoán giá nhà theo diện tích <Tex>{"x_i \\in [50,\\, 200]"}</Tex>{" "}
          (m²), đặt <Tex>{"\\eta = 0.01"}</Tex> (tưởng là đã khá nhỏ!) nhưng chỉ sau 10 vòng lặp thì{" "}
          <Tex>{"J(w)"}</Tex> báo <code>Infinity / NaN</code>. Hãy giải thích nguyên nhân toán học và cách khắc phục triệt để.
        </>
      ),
      hint: <>Tính trị riêng (đạo hàm bậc hai theo <Tex>{"w_1"}</Tex>) của <Tex>{"J(w)"}</Tex> khi <Tex>{"x_i \\approx 150"}</Tex>!</>,
      solutionSteps: [
        <>Đạo hàm bậc hai theo <Tex>{"w_1"}</Tex> là <Tex>{"\\frac{\\partial^2 J}{\\partial w_1^2} = \\frac{1}{N}\\sum_{i=1}^N x_i^2 \\approx 150^2 = 22{,}500"}</Tex>.</>,
        <>Điều kiện hội tụ yêu cầu <Tex>{"\\eta < \\frac{2}{22{,}500} \\approx 8.8 \\times 10^{-5}"}</Tex>.</>,
        <>Do đó <Tex>{"\\eta = 0.01"}</Tex> lớn gấp hơn <strong>110 lần</strong> ngưỡng cho phép, làm trọng số nhân lên hơn 200 lần sau mỗi bước và tràn kiểu số dấu phẩy động IEEE-754!</>,
        <>Khắc phục chuẩn: chuẩn hóa đặc trưng <Tex>{"\\tilde{x}_i = (x_i - \\mu)/\\sigma"}</Tex> để <Tex>{"\\frac{1}{N}\\sum \\tilde{x}_i^2 = 1"}</Tex>; khi đó dùng <Tex>{"\\eta = 0.1"}</Tex> hội tụ mượt ngay lập tức.</>,
      ],
      finalAnswer: <>Thang đo đặc trưng lớn làm <Tex>{"\\lambda_{\\max} \\propto \\overline{x^2}"}</Tex> phình to khiến <Tex>{"\\eta_{\\max}"}</Tex> cực nhỏ; cần <strong>Feature Scaling (Z-score)</strong> trước khi chạy GD.</>,
    },
  ],
  takeaways: [
    <>Gradient Descent lặp theo công thức <Tex>{"\\theta_{t+1} = \\theta_t - \\eta\\nabla_{\\theta} J(\\theta_t)"}</Tex> để giảm dần hàm mục tiêu.</>,
    <>Tốc độ học bị chặn trên bởi độ cong lớn nhất <Tex>{"\\eta < 2/\\lambda_{\\max}"}</Tex>; đặc trưng chưa chuẩn hóa làm thung lũng dẹt và ép <Tex>{"\\eta"}</Tex> phải rất nhỏ.</>,
    <>Mini-batch SGD là lựa chọn tiêu chuẩn cho dữ liệu lớn nhờ cập nhật nhanh và nhiễu ngẫu nhiên giúp thoát điểm yên ngựa.</>,
    <>Momentum cộng dồn vận tốc quá khứ để triệt tiêu dao động vuông góc và tăng tốc dọc đáy thung lũng.</>,
  ],
};

export default function GradientDescentLesson() {
  return <CompleteLesson data={data} />;
}
