"use client";

import { CompleteLesson, type CompleteLessonData } from "@/components/lesson/Pedagogy";
import { LinearRegressionLab } from "@/components/labs/LinearRegressionLab";
import { P } from "@/components/lesson/Lesson";
import { Tex } from "@/components/math/Tex";
import type { TokenInfo } from "@/components/math/InteractiveFormula";

const ACCENT = "var(--accent)";
const CORAL = "var(--coral)";
const INK = "var(--ink)";

const tokens: Record<string, TokenInfo> = {
  yhat: {
    label: "Dự đoán ŷ",
    desc: "Đầu ra liên tục do mô hình ước lượng từ vector đặc trưng mở rộng x̄.",
    color: ACCENT,
  },
  w1: {
    label: "Độ dốc w₁",
    desc: "Khi x tăng 1 đơn vị thì dự đoán ŷ thay đổi w₁ đơn vị.",
    live: "w1",
    color: ACCENT,
  },
  w0: {
    label: "Hệ số chặn w₀ (bias)",
    desc: "Giá trị nền của ŷ khi mọi đặc trưng bằng 0.",
    live: "w0",
    color: ACCENT,
  },
  x: {
    label: "Đặc trưng x",
    desc: "Biến đầu vào quan sát được (ví dụ: chiều cao cm hoặc diện tích nhà m²).",
    color: INK,
  },
  loss: {
    label: "Hàm mất mát J(w)",
    desc: "Trung bình nửa bình phương sai số trên toàn bộ N mẫu huấn luyện.",
    live: "J",
    color: CORAL,
  },
  N: {
    label: "Kích thước mẫu N",
    desc: "Số điểm dữ liệu trong tập huấn luyện.",
    live: "N",
    color: INK,
  },
  sq: {
    label: "Bình phương sai số",
    desc: "Diện tích ô vuông sai số của từng điểm dữ liệu — phạt rất nặng các điểm lệch xa.",
    color: CORAL,
  },
  res: {
    label: "Phần dư (Residual) eᵢ",
    desc: "Độ lệch thẳng đứng giữa nhãn thật yᵢ và giá trị dự đoán ŷᵢ.",
    color: CORAL,
  },
  grad: {
    label: "Gradient ∇J(w)",
    desc: "Đạo hàm theo vector trọng số w; tại điểm tối ưu lồi, vector này bằng 0.",
    color: CORAL,
  },
  X: {
    label: "Ma trận thiết kế mở rộng X̄",
    desc: "Kích thước N × (d+1), cột đầu tiên toàn số 1 để gộp hệ số chặn w₀ vào chung một phép nhân ma trận.",
    color: INK,
  },
  yv: {
    label: "Vector nhãn thật y",
    desc: "Vector cột N × 1 chứa toàn bộ giá trị đầu ra thực tế.",
    color: INK,
  },
  w: {
    label: "Nghiệm đóng w*",
    desc: "Vector trọng số tối ưu toàn cục duy nhất (khi X̄ᵀX̄ khả nghịch).",
    live: "wvec",
    color: ACCENT,
  },
};

const data: CompleteLessonData = {
  intuition: (
    <>
      <P>
        Trong bài toán mở đầu kinh điển của cuốn <em>Machine Learning cơ bản</em> — dự đoán{" "}
        <strong>cân nặng từ chiều cao</strong> hoặc <strong>giá nhà từ diện tích</strong> — đầu ra cần dự đoán là một
        con số thực liên tục. Ý tưởng tự nhiên nhất là giả sử đầu ra phụ thuộc <strong>tuyến tính</strong> vào các đặc
        trưng đầu vào.
      </P>
      <P>
        Trên mặt phẳng 2D, mô hình là một đường thẳng; trong không gian 3D là một mặt phẳng; và trong không gian{" "}
        <Tex>{"d"}</Tex> chiều là một siêu phẳng. Thuật ngữ <em>“tuyến tính”</em> trong Hồi quy tuyến tính thực chất có
        nghĩa là <strong>tuyến tính theo trọng số <Tex>{"\\mathbf{w}"}</Tex></strong> — nhờ đó hàm mất mát bình phương
        có dạng cái bát parabol lồi tuyệt đẹp với nghiệm giải tích tường minh.
      </P>
    </>
  ),
  subtopics: [
    {
      title: "Mẹo gộp hệ số tự do (Bias Trick)",
      tex: "\\bar{\\mathbf{x}} = [1, x_1, \\dots, x_d]^T,\\quad \\hat{y} = \\bar{\\mathbf{x}}^T\\mathbf{w}",
      body: "Thay vì viết rời w₁x₁ + ... + w_d x_d + w₀, ta ghép thêm số 1 vào đầu vector dữ liệu. Toàn bộ tập N điểm nằm gọn trong phép nhân ma trận X̄w.",
    },
    {
      title: "Tuyến tính theo tham số vs Phi tuyến theo x",
      tex: "\\hat{y} = w_0 + w_1 x + w_2 x^2",
      body: "Dù đồ thị theo x là parabol cong, mô hình vẫn tuyến tính theo (w₀, w₁, w₂)! Do đó Hồi quy tuyến tính vẫn học được đường cong nếu ta tạo đặc trưng đa thức.",
    },
    {
      title: "Giả nghịch đảo Moore–Penrose (X̄†)",
      tex: "\\mathbf{w}^* = (\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}})^{\\dagger}\\bar{\\mathbf{X}}^T\\mathbf{y}",
      body: "Khi có hai cột đặc trưng phụ thuộc tuyến tính (ví dụ diện tích tính bằng m² và ft²) hoặc N < d+1, X̄ᵀX̄ suy biến. Giả nghịch đảo chọn nghiệm có chuẩn ‖w‖₂ nhỏ nhất.",
    },
    {
      title: "Độ nhạy với điểm ngoại lai (Outliers)",
      tex: "e_i = 10 \\implies e_i^2 = 100",
      body: "Vì sai số bị bình phương, chỉ một điểm nhập liệu nhầm cách xa đám mây cũng tạo lực kéo khổng lồ làm nghiêng đường hồi quy. Khi dữ liệu bẩn, ta cần Huber Loss hoặc RANSAC.",
    },
  ],
  formulas: [
    {
      title: "Hàm dự đoán tuyến tính & Dạng gộp Bias",
      caption: "Mô hình hồi quy tuyến tính một biến và tổng quát ma trận",
      tex: "\\tok{yhat}{\\hat{y}} = \\tok{w1}{w_1}\\,\\tok{x}{x} + \\tok{w0}{w_0} = \\tok{X}{\\bar{\\mathbf{x}}^T}\\tok{w}{\\mathbf{w}}",
      tokens,
      why: [
        {
          question: <>Tại sao nhất thiết phải có hệ số chặn <Tex>{"w_0"}</Tex> (bias) mà không chỉ viết <Tex>{"\\hat{y} = w_1 x"}</Tex>?</>,
          answer: (
            <>
              Nếu bỏ <Tex>{"w_0"}</Tex>, đường thẳng bị ép buộc phải đi qua gốc tọa độ <Tex>{"(0, 0)"}</Tex>. Thực tế,
              khi diện tích đất hoặc biến đã chuẩn hóa bằng 0, giá trị cơ sở không nhất thiết bằng 0; có{" "}
              <Tex>{"w_0"}</Tex> giúp đường thẳng tự do tịnh tiến lên xuống để đi xuyên qua tâm đám mây dữ liệu.
            </>
          ),
        },
        {
          question: <>Tại sao lại ghép thêm cột toàn số 1 vào ma trận <Tex>{"\\bar{\\mathbf{X}}"}</Tex>?</>,
          answer: (
            <>
              Để hợp nhất phép nhân trọng số và phép cộng <Tex>{"w_0"}</Tex> thành một tích vô hướng duy nhất{" "}
              <Tex>{"\\bar{\\mathbf{x}}^T\\mathbf{w}"}</Tex>. Nhờ đó ta không phải tính đạo hàm riêng lẻ cho{" "}
              <Tex>{"w_0"}</Tex> và <Tex>{"\\mathbf{w}_{1:d}"}</Tex>, đồng thời tận dụng tối đa tốc độ nhân ma trận song
              song trên CPU/GPU.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Dự đoán cân nặng theo chiều cao (bài toán mở đầu sách MLCB)",
          scenario: (
            <>
              Giả sử mô hình đã học được <Tex>{"w_0 = -105"}</Tex> (kg) và <Tex>{"w_1 = 0.98"}</Tex> (kg/cm). Hãy dự đoán
              cân nặng người cao <Tex>{"x = 170"}</Tex> cm.
            </>
          ),
          steps: [
            <>Lập vector đặc trưng mở rộng: <Tex>{"\\bar{\\mathbf{x}} = [1,\\, 170]^T"}</Tex> và <Tex>{"\\mathbf{w} = [-105,\\, 0.98]^T"}</Tex>.</>,
            <>Tính tích vô hướng: <Tex>{"\\hat{y} = 1 \\cdot (-105) + 170 \\cdot 0.98 = -105 + 166.6 = 61.6"}</Tex> kg.</>,
          ],
          result: <>Mô hình ước lượng người cao 170 cm nặng khoảng <strong>61.6 kg</strong>.</>,
        },
        {
          title: "Dự đoán đồng thời cho nhiều căn nhà bằng nhân ma trận",
          scenario: (
            <>
              Cho mô hình giá nhà (tỷ đồng) theo diện tích (<Tex>{"x_1"}</Tex> chục m²) và số phòng ngủ (<Tex>{"x_2"}</Tex>
              ) với <Tex>{"\\mathbf{w} = [0.5,\\, 0.4,\\, 0.3]^T"}</Tex>. Tính dự đoán cho căn A (50m², 2 phòng) và căn B
              (80m², 3 phòng).
            </>
          ),
          steps: [
            <>Ghép ma trận mở rộng 2 hàng: <Tex>{"\\bar{\\mathbf{X}} = \\begin{bmatrix} 1 & 5 & 2 \\\\ 1 & 8 & 3 \\end{bmatrix}"}</Tex>.</>,
            <>Nhân ma trận: <Tex>{"\\hat{\\mathbf{y}} = \\bar{\\mathbf{X}}\\mathbf{w} = \\begin{bmatrix} 0.5 + 2.0 + 0.6 \\\\ 0.5 + 3.2 + 0.9 \\end{bmatrix} = \\begin{bmatrix} 3.1 \\\\ 4.6 \\end{bmatrix}"}</Tex>.</>,
          ],
          result: <>Giá dự đoán căn A là <strong>3.1 tỷ</strong> và căn B là <strong>4.6 tỷ đồng</strong> chỉ bằng một phép nhân ma trận.</>,
        },
      ],
    },
    {
      title: "Hàm mất mát Trung bình Bình phương Sai số (MSE Loss)",
      caption: "Rê chuột lên phần sai số để làm sáng các đoạn thẳng và ô vuông sai số trong Lab",
      tex: "\\tok{loss}{J(\\mathbf{w})} = \\frac{1}{2\\tok{N}{N}} \\sum_{i=1}^{\\tok{N}{N}} \\tok{sq}{\\big(\\tok{res}{y_i - \\hat{y}_i}\\big)^2} = \\frac{1}{2\\tok{N}{N}}\\|\\tok{yv}{\\mathbf{y}} - \\tok{X}{\\bar{\\mathbf{X}}}\\tok{w}{\\mathbf{w}}\\|_2^2",
      tokens,
      why: [
        {
          question: <>Tại sao phải lấy bình phương sai số mà không cộng trực tiếp <Tex>{"(y_i - \\hat{y}_i)"}</Tex> hay trị tuyệt đối <Tex>{"|y_i - \\hat{y}_i|"}</Tex>?</>,
          answer: (
            <>
              Nếu cộng trực tiếp thì lỗi âm và lỗi dương triệt tiêu nhau (lệch +100 và −100 cho tổng bằng 0!). Nếu dùng
              trị tuyệt đối <Tex>{"|e_i|"}</Tex>, hàm không khả vi tại 0 nên không rút được công thức nghiệm đóng. Bình
              phương giúp hàm <strong>trơn, khả vi mọi nơi, lồi chặt</strong> và đồng thời tương đương với ước lượng
              MLE khi nhiễu tuân theo phân phối chuẩn Gauss <Tex>{"\\mathcal{N}(0, \\sigma^2)"}</Tex>!
            </>
          ),
        },
        {
          question: <>Tại sao lại chia cho <Tex>{"2N"}</Tex> — số <Tex>{"2"}</Tex> và số <Tex>{"N"}</Tex> đóng vai trò gì?</>,
          answer: (
            <>
              Số <Tex>{"2"}</Tex> ở mẫu sẽ triệt tiêu đẹp với số mũ <Tex>{"2"}</Tex> khi lấy đạo hàm bậc hai (
              <Tex>{"\\frac{d}{dw}\\frac{1}{2}e^2 = e\\cdot\\frac{de}{dw}"}</Tex>). Còn chia cho <Tex>{"N"}</Tex> biến
              tổng lỗi thành <em>trung bình trên mỗi mẫu</em>, giúp độ lớn của gradient và việc chọn learning rate không
              bị phình to khi tập dữ liệu tăng từ 100 lên 1,000,000 mẫu.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Tính tay J(w) trên 3 điểm dữ liệu",
          scenario: (
            <>
              Cho 3 điểm <Tex>{"(1, 2),\\, (2, 3),\\, (3, 6)"}</Tex>. Kiểm tra độ khớp của đường thẳng thử nghiệm{" "}
              <Tex>{"\\hat{y} = 2x - 0.5"}</Tex> (<Tex>{"w_0 = -0.5,\\, w_1 = 2"}</Tex>).
            </>
          ),
          steps: [
            <>Tính dự đoán tại từng điểm: <Tex>{"\\hat{y}_1 = 1.5,\\; \\hat{y}_2 = 3.5,\\; \\hat{y}_3 = 5.5"}</Tex>.</>,
            <>Tính sai số <Tex>{"e_i = y_i - \\hat{y}_i"}</Tex>: <Tex>{"e_1 = 0.5,\\; e_2 = -0.5,\\; e_3 = 0.5"}</Tex>.</>,
            <>Thay vào công thức với <Tex>{"N = 3"}</Tex>: <Tex>{"J(\\mathbf{w}) = \\frac{1}{2\\cdot 3}(0.5^2 + (-0.5)^2 + 0.5^2) = \\frac{0.75}{6} = 0.125"}</Tex>.</>,
          ],
          result: <>Giá trị hàm mất mát là <strong>J(w) = 0.125</strong>.</>,
        },
        {
          title: "Thấy rõ tác hại của 1 điểm ngoại lai (Outlier)",
          scenario: (
            <>
              Vẫn đường thẳng <Tex>{"\\hat{y} = 2x - 0.5"}</Tex> và 3 điểm trên, nhưng giả sử điểm thứ 3 bị ghi nhầm nhãn
              từ <Tex>{"y_3 = 6"}</Tex> thành <Tex>{"y_3 = 15.5"}</Tex>.
            </>
          ),
          steps: [
            <>Sai số hai điểm đầu giữ nguyên (<Tex>{"0.5"}</Tex> và <Tex>{"-0.5"}</Tex>), riêng điểm thứ 3 có <Tex>{"e_3 = 15.5 - 5.5 = 10"}</Tex>.</>,
            <>Bình phương sai số điểm 3 vọt lên <Tex>{"10^2 = 100"}</Tex> (gấp 400 lần mỗi điểm bình thường!).</>,
            <>Hàm mất mát mới: <Tex>{"J = \\frac{1}{6}(0.25 + 0.25 + 100) = 16.75"}</Tex>.</>,
          ],
          result: <>Chỉ 1 điểm ngoại lai chiếm tới <strong>99.5% tổng hàm mất mát</strong>, buộc đường thẳng tối ưu phải nghiêng mạnh về phía nó.</>,
        },
      ],
    },
    {
      title: "Đạo hàm Ma trận & Phương trình chuẩn (Normal Equation)",
      caption: "Giải trực tiếp điều kiện gradient bằng 0 để thu nghiệm đóng trong một bước",
      tex: "\\tok{grad}{\\nabla_{\\mathbf{w}} J} = \\frac{1}{\\tok{N}{N}}\\tok{X}{\\bar{\\mathbf{X}}}^T(\\tok{X}{\\bar{\\mathbf{X}}}\\mathbf{w} - \\tok{yv}{\\mathbf{y}}) = \\mathbf{0} \\;\\Longrightarrow\\; \\tok{w}{\\mathbf{w}^*} = \\big(\\tok{X}{\\bar{\\mathbf{X}}}^T\\tok{X}{\\bar{\\mathbf{X}}}\\big)^{-1}\\tok{X}{\\bar{\\mathbf{X}}}^T\\tok{yv}{\\mathbf{y}}",
      tokens,
      why: [
        {
          question: <>Tại sao chỉ cần giải <Tex>{"\\nabla_{\\mathbf{w}} J = \\mathbf{0}"}</Tex> là chắc chắn đạt cực tiểu toàn cục chứ không phải cực đại hay điểm yên ngựa?</>,
          answer: (
            <>
              Vì ma trận đạo hàm bậc hai (Hessian) của <Tex>{"J(\\mathbf{w})"}</Tex> bằng{" "}
              <Tex>{"\\nabla^2 J = \\frac{1}{N}\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}}"}</Tex>. Với mọi vector{" "}
              <Tex>{"\\mathbf{z}"}</Tex>, ta có{" "}
              <Tex>{"\\mathbf{z}^T(\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}})\\mathbf{z} = \\|\\bar{\\mathbf{X}}\\mathbf{z}\\|_2^2 \\ge 0"}</Tex>{" "}
              (nửa xác định dương). Hàm số là lồi, nên mọi điểm dừng đều là cực tiểu toàn cục!
            </>
          ),
        },
        {
          question: <>Tại sao không rút gọn <Tex>{"(\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}})^{-1}\\bar{\\mathbf{X}}^T"}</Tex> thành <Tex>{"\\bar{\\mathbf{X}}^{-1}"}</Tex> cho gọn?</>,
          answer: (
            <>
              Bẫy đại số kinh điển! Ma trận dữ liệu <Tex>{"\\bar{\\mathbf{X}}"}</Tex> có kích thước{" "}
              <Tex>{"N \\times (d+1)"}</Tex> — nó là ma trận chữ nhật (<Tex>{"N \\gg d+1"}</Tex>), <strong>không vuông</strong>{" "}
              nên hoàn toàn không tồn tại <Tex>{"\\bar{\\mathbf{X}}^{-1}"}</Tex>! Chỉ tích{" "}
              <Tex>{"\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}}"}</Tex> mới vuông cỡ <Tex>{"(d+1)\\times(d+1)"}</Tex> để lấy nghịch đảo.
            </>
          ),
        },
      ],
      examples: [
        {
          title: "Giải trọn vẹn Phương trình chuẩn bằng tay cho 3 điểm",
          scenario: (
            <>
              Tìm đường thẳng khớp nhất đi qua 3 điểm <Tex>{"(0, 1),\\, (1, 2),\\, (2, 4)"}</Tex>.
            </>
          ),
          steps: [
            <>Lập <Tex>{"\\bar{\\mathbf{X}} = \\begin{bmatrix}1&0\\\\1&1\\\\1&2\\end{bmatrix}"}</Tex> và <Tex>{"\\mathbf{y} = \\begin{bmatrix}1\\\\2\\\\4\\end{bmatrix}"}</Tex>.</>,
            <>Tính <Tex>{"\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}} = \\begin{bmatrix}3 & 3\\\\ 3 & 5\\end{bmatrix}"}</Tex> có định thức <Tex>{"\\det = 15 - 9 = 6"}</Tex> nên <Tex>{"(\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}})^{-1} = \\frac{1}{6}\\begin{bmatrix}5 & -3\\\\ -3 & 3\\end{bmatrix}"}</Tex>.</>,
            <>Tính <Tex>{"\\bar{\\mathbf{X}}^T\\mathbf{y} = \\begin{bmatrix}1+2+4\\\\ 0+2+8\\end{bmatrix} = \\begin{bmatrix}7\\\\ 10\\end{bmatrix}"}</Tex>, suy ra <Tex>{"\\mathbf{w}^* = \\frac{1}{6}\\begin{bmatrix}35-30\\\\ -21+30\\end{bmatrix} = \\begin{bmatrix}5/6\\\\ 3/2\\end{bmatrix}"}</Tex>.</>,
          ],
          result: <>Đường hồi quy tối ưu là <Tex>{"\\hat{y} = 1.5x + \\frac{5}{6}"}</Tex> (<Tex>{"w_0 \\approx 0.833,\\, w_1 = 1.5"}</Tex>).</>,
        },
        {
          title: "Ý nghĩa hình học: hình chiếu vuông góc trong không gian N chiều",
          scenario: (
            <>
              Xét trường hợp chỉ học mô hình hằng số <Tex>{"\\hat{y} = w_0"}</Tex> (không có đặc trưng <Tex>{"x"}</Tex>)
              trên <Tex>{"N"}</Tex> nhãn <Tex>{"y_1, \\dots, y_N"}</Tex>.
            </>
          ),
          steps: [
            <>Khi đó <Tex>{"\\bar{\\mathbf{X}} = \\mathbf{1}_N"}</Tex> (vector cột gồm N số 1).</>,
            <>Ta có <Tex>{"\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}} = N"}</Tex> và <Tex>{"\\bar{\\mathbf{X}}^T\\mathbf{y} = \\sum_{i=1}^N y_i"}</Tex>.</>,
            <>Áp dụng phương trình chuẩn: <Tex>{"w_0^* = N^{-1} \\sum_{i=1}^N y_i = \\bar{y}"}</Tex>.</>,
          ],
          result: <>Trung bình cộng số học <Tex>{"\\bar{y}"}</Tex> chính là con số duy nhất tối thiểu hóa tổng bình phương khoảng cách tới mọi mẫu!</>,
        },
      ],
    },
  ],
  lab: <LinearRegressionLab />,
  experiments: [
    <>Rê chuột lên <Tex>{"y_i - \\hat{y}_i"}</Tex> trong công thức F2: các đoạn sai số trong lab sẽ sáng lên cùng giá trị <Tex>{"J(\\mathbf{w})"}</Tex> thực tế.</>,
    <>Bật <strong>Hiện bình phương sai số</strong> rồi kéo 1 điểm ra góc xa: quan sát ô vuông của riêng điểm đó nuốt trọn diện tích và kéo nghiêng cả đường thẳng.</>,
    <>Chuyển sang <strong>Tự chỉnh w</strong>, kéo <Tex>{"w_0, w_1"}</Tex> sao cho đường nét liền trùng khít đường xanh lá tối ưu (độ khớp 100%).</>,
    <>Bấm <strong>Xóa hết</strong> rồi chấm 2 điểm có cùng hoành độ <Tex>{"x"}</Tex>: ma trận <Tex>{"\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}}"}</Tex> suy biến nên hệ phương trình chuẩn không có nghiệm duy nhất.</>,
  ],
  applications: [
    {
      field: "Kinh tế & Bất động sản",
      title: "Định giá tài sản & Dự báo nhu cầu",
      formulaLink: "\\hat{y} = \\bar{\\mathbf{x}}^T\\mathbf{w}",
      description: "Ước lượng giá căn hộ từ diện tích, khoảng cách trung tâm, tuổi công trình; các hệ số w_j cho phép giải thích trực tiếp đóng góp biên của từng yếu tố.",
    },
    {
      field: "Deep Learning hiện đại",
      title: "Tầng Linear Projection / Regression Head",
      formulaLink: "\\mathbf{z} = \\mathbf{W}\\mathbf{h} + \\mathbf{b}",
      description: "Tầng cuối cùng của mọi mạng Transformer/ResNet khi giải bài toán dự báo toạ độ Bounding Box (Object Detection) hay dự đoán tuổi đều là một tầng Hồi quy tuyến tính.",
    },
    {
      field: "Thị giác máy tính & Tinh chỉnh LLM",
      title: " Hiệu chuẩn cảm biến & Quantization Calibration",
      formulaLink: "\\min_{\\mathbf{w}}\\|\\mathbf{Y} - \\mathbf{X}\\mathbf{W}\\|_F^2",
      description: "Thuật toán GPTQ dùng đúng công thức bình phương tối thiểu và nghịch đảo Hessian XᵀX để lượng tử hóa trọng số mô hình ngôn ngữ lớn xuống 4-bit mà giữ nguyên đầu ra.",
    },
  ],
  exercises: [
    {
      title: "Chứng minh đường hồi quy luôn đi qua tâm đám mây dữ liệu (x̄, ȳ)",
      kind: "Bản chất & Chứng minh",
      formulaTex: "\\nabla_{w_0} J(\\mathbf{w}^*) = 0",
      sourceNote: "Câu hỏi kinh điển sách MLCB Chương 7",
      problem: (
        <>
          Chứng minh rằng với hồi quy tuyến tính một biến <Tex>{"\\hat{y} = w_1 x + w_0"}</Tex>, đường thẳng tối ưu thu
          được từ phương trình chuẩn luôn đi qua điểm trung bình mẫu{" "}
          <Tex>{"(\\bar{x}, \\bar{y}) = \\big(\\frac{1}{N}\\sum x_i,\\, \\frac{1}{N}\\sum y_i\\big)"}</Tex>.
        </>
      ),
      hint: <>Lấy đạo hàm riêng của <Tex>{"J(w_0, w_1)"}</Tex> theo biến <Tex>{"w_0"}</Tex> và cho bằng 0.</>,
      solutionSteps: [
        <>Viết tường minh hàm mất mát: <Tex>{"J(w_0, w_1) = \\frac{1}{2N}\\sum_{i=1}^N (y_i - w_1 x_i - w_0)^2"}</Tex>.</>,
        <>Tại nghiệm tối ưu <Tex>{"(w_0^*, w_1^*)"}</Tex>, đạo hàm theo <Tex>{"w_0"}</Tex> bằng 0: <Tex>{"\\frac{\\partial J}{\\partial w_0} = -\\frac{1}{N}\\sum_{i=1}^N (y_i - w_1^* x_i - w_0^*) = 0"}</Tex>.</>,
        <>Tách tổng và chia cho <Tex>{"N"}</Tex>: <Tex>{"\\frac{1}{N}\\sum y_i - w_1^* \\big(\\frac{1}{N}\\sum x_i\\big) - w_0^* = 0 \\iff \\bar{y} = w_1^* \\bar{x} + w_0^*"}</Tex>.</>,
      ],
      finalAnswer: <>Phương trình <Tex>{"\\bar{y} = w_1^* \\bar{x} + w_0^*"}</Tex> chứng tỏ điểm trọng tâm <Tex>{"(\\bar{x}, \\bar{y})"}</Tex> luôn nằm đúng trên đường thẳng hồi quy.</>,
    },
    {
      title: "Tính nghiệm Hồi quy tuyến tính có trọng số mẫu (Weighted Least Squares)",
      kind: "Bản chất & Chứng minh",
      formulaTex: "J(\\mathbf{w}) = \\tfrac{1}{2}\\sum_{i=1}^N r_i(y_i - \\bar{\\mathbf{x}}_i^T\\mathbf{w})^2",
      sourceNote: "Mở rộng từ bài tập Đạo hàm ma trận mlcoban",
      problem: (
        <>
          Giả sử mỗi điểm dữ liệu thứ <Tex>{"i"}</Tex> có độ tin cậy dương <Tex>{"r_i > 0"}</Tex> khác nhau. Đặt ma trận
          đường chéo <Tex>{"\\mathbf{R} = \\operatorname{diag}(r_1, \\dots, r_N)"}</Tex>. Hãy viết <Tex>{"J(\\mathbf{w})"}</Tex>{" "}
          dưới dạng ma trận và tìm nghiệm đóng <Tex>{"\\mathbf{w}^*"}</Tex>.
        </>
      ),
      hint: <>Chú ý <Tex>{"\\sum r_i e_i^2 = \\mathbf{e}^T \\mathbf{R} \\mathbf{e}"}</Tex> với <Tex>{"\\mathbf{R}^T = \\mathbf{R}"}</Tex>.</>,
      solutionSteps: [
        <>Đặt vector sai số <Tex>{"\\mathbf{e} = \\bar{\\mathbf{X}}\\mathbf{w} - \\mathbf{y}"}</Tex>, ta có <Tex>{"J(\\mathbf{w}) = \\frac{1}{2}(\\bar{\\mathbf{X}}\\mathbf{w}-\\mathbf{y})^T\\mathbf{R}(\\bar{\\mathbf{X}}\\mathbf{w}-\\mathbf{y})"}</Tex>.</>,
        <>Vì <Tex>{"\\mathbf{R}"}</Tex> đối xứng, lấy gradient theo <Tex>{"\\mathbf{w}"}</Tex>: <Tex>{"\\nabla_{\\mathbf{w}} J = \\bar{\\mathbf{X}}^T\\mathbf{R}(\\bar{\\mathbf{X}}\\mathbf{w} - \\mathbf{y}) = \\mathbf{0}"}</Tex>.</>,
        <>Chuyển vế: <Tex>{"(\\bar{\\mathbf{X}}^T\\mathbf{R}\\bar{\\mathbf{X}})\\mathbf{w} = \\bar{\\mathbf{X}}^T\\mathbf{R}\\mathbf{y}"}</Tex>.</>,
      ],
      finalAnswer: <><Tex>{"\\mathbf{w}^* = (\\bar{\\mathbf{X}}^T\\mathbf{R}\\bar{\\mathbf{X}})^{-1}\\bar{\\mathbf{X}}^T\\mathbf{R}\\mathbf{y}"}</Tex> (khi <Tex>{"\\bar{\\mathbf{X}}^T\\mathbf{R}\\bar{\\mathbf{X}}"}</Tex> khả nghịch).</>,
    },
    {
      title: "Tính toán cụ thể dự báo chiều cao — cân nặng",
      kind: "Tính toán",
      formulaTex: "w_1^* = \\dfrac{\\sum (x_i - \\bar{x})(y_i - \\bar{y})}{\\sum (x_i - \\bar{x})^2}",
      sourceNote: "Theo ví dụ dữ liệu Linear Regression trên machinelearningcoban.com",
      problem: (
        <>
          Cho 4 mẫu chiều cao <Tex>{"x"}</Tex> (dm) và cân nặng <Tex>{"y"}</Tex> (chục kg):{" "}
          <Tex>{"(15, 4.9),\\, (16, 5.5),\\, (17, 6.3),\\, (18, 7.3)"}</Tex>. Hãy tìm phương trình hồi quy tuyến tính và
          dự đoán cân nặng cho người cao <Tex>{"17.5"}</Tex> dm (175 cm).
        </>
      ),
      hint: <>Tính <Tex>{"\\bar{x} = 16.5"}</Tex>, <Tex>{"\\bar{y} = 6.0"}</Tex> trước sẽ giúp nhẩm cực nhanh!</>,
      solutionSteps: [
        <>Trung bình mẫu: <Tex>{"\\bar{x} = \\frac{15+16+17+18}{4} = 16.5"}</Tex>; <Tex>{"\\bar{y} = \\frac{4.9+5.5+6.3+7.3}{4} = 6.0"}</Tex>.</>,
        <>Độ lệch <Tex>{"x_i - \\bar{x} = [-1.5, -0.5, 0.5, 1.5]"}</Tex> nên mẫu số <Tex>{"\\sum(x_i-\\bar{x})^2 = 2.25+0.25+0.25+2.25 = 5.0"}</Tex>.</>,
        <>Độ lệch <Tex>{"y_i - \\bar{y} = [-1.1, -0.5, 0.3, 1.3]"}</Tex> nên tử số <Tex>{"(-1.5)(-1.1)+(-0.5)(-0.5)+(0.5)(0.3)+(1.5)(1.3) = 1.65+0.25+0.15+1.95 = 4.0"}</Tex>.</>,
        <>Suy ra <Tex>{"w_1^* = \\frac{4.0}{5.0} = 0.8"}</Tex> và <Tex>{"w_0^* = \\bar{y} - w_1^*\\bar{x} = 6.0 - 0.8\\times 16.5 = -7.2"}</Tex>.</>,
        <>Dự đoán tại <Tex>{"x = 17.5"}</Tex>: <Tex>{"\\hat{y} = 0.8\\times 17.5 - 7.2 = 6.8"}</Tex> (chục kg) = 68 kg.</>,
      ],
      finalAnswer: <>Mô hình là <Tex>{"\\hat{y} = 0.8x - 7.2"}</Tex>; dự đoán cân nặng tại 175 cm là <strong>68 kg</strong>.</>,
    },
    {
      title: "Bẫy thực tế: Đặc trưng trùng lặp (Đa cộng tuyến hoàn hảo) & Chi phí tính toán",
      kind: "Thực hành & Bẫy thường gặp",
      formulaTex: "\\mathcal{O}(N d^2 + d^3)",
      sourceNote: "Tình huống thực chiến",
      problem: (
        <>
          Một kỹ sư đưa cả 3 cột đặc trưng vào Hồi quy tuyến tính: <Tex>{"x_1"}</Tex> (lương cơ bản), <Tex>{"x_2"}</Tex>{" "}
          (thưởng), và <Tex>{"x_3 = x_1 + x_2"}</Tex> (tổng thu nhập). Chuyện gì xảy ra khi bấm giải{" "}
          <Tex>{"(\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}})^{-1}"}</Tex>? Ngoài ra, nếu có <Tex>{"d = 50{,}000"}</Tex> đặc
          trưng thì có nên dùng Phương trình chuẩn không?
        </>
      ),
      hint: <>Kiểm tra hạng (rank) của các cột trong <Tex>{"\\bar{\\mathbf{X}}"}</Tex> và độ phức tạp nghịch đảo ma trận cỡ <Tex>{"d\\times d"}</Tex>.</>,
      solutionSteps: [
        <>Vì cột 4 bằng tổng cột 2 và cột 3 (<Tex>{"\\mathbf{c}_3 = \\mathbf{c}_1 + \\mathbf{c}_2"}</Tex>), các cột của <Tex>{"\\bar{\\mathbf{X}}"}</Tex> phụ thuộc tuyến tính.</>,
        <>Suy ra <Tex>{"\\operatorname{rank}(\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}}) < d+1"}</Tex>, tức <Tex>{"\\det(\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}}) = 0"}</Tex> — ma trận không khả nghịch! Phải loại bỏ đặc trưng dư thừa, dùng giả nghịch đảo hoặc thêm điều chuẩn Ridge <Tex>{"+\\lambda\\mathbf{I}"}</Tex>.</>,
        <>Với <Tex>{"d = 50{,}000"}</Tex>, ma trận <Tex>{"\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}}"}</Tex> chiếm ~20 GB RAM và nghịch đảo tốn <Tex>{"\\mathcal{O}(d^3) \\approx 1.25\\times 10^{14}"}</Tex> phép tính — quá chậm! Lúc này bắt buộc chuyển sang <strong>Gradient Descent / L-BFGS</strong>.</>,
      ],
      finalAnswer: <>Ma trận <Tex>{"\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}}"}</Tex> bị suy biến do đa cộng tuyến; và khi <Tex>{"d"}</Tex> lớn (<Tex>{"> 10^4"}</Tex>), phải dùng Gradient Descent thay cho nghịch đảo trực tiếp.</>,
    },
  ],
  takeaways: [
    <>Hồi quy tuyến tính giả định đầu ra là tổ hợp tuyến tính của trọng số <Tex>{"\\hat{y} = \\bar{\\mathbf{x}}^T\\mathbf{w}"}</Tex> và tối thiểu hóa trung bình bình phương sai số <Tex>{"J(\\mathbf{w})"}</Tex>.</>,
    <>Nhờ tính lồi bậc hai, nghiệm đóng duy nhất (khi các cột độc lập tuyến tính) là <Tex>{"\\mathbf{w}^* = (\\bar{\\mathbf{X}}^T\\bar{\\mathbf{X}})^{-1}\\bar{\\mathbf{X}}^T\\mathbf{y}"}</Tex>.</>,
    <>Bình phương sai số tương đương ước lượng MLE dưới nhiễu Gauss nhưng cực kỳ nhạy với ngoại lai (outliers).</>,
    <>Khi số chiều đặc trưng <Tex>{"d"}</Tex> rất lớn hoặc dữ liệu không vừa bộ nhớ, ta thay phương trình chuẩn bằng Mini-batch Gradient Descent.</>,
  ],
};

export default function LinearRegressionLesson() {
  return <CompleteLesson data={data} />;
}
