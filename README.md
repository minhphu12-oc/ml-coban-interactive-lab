# ML cơ bản · Lab — Hiểu bản chất Machine Learning qua Công thức Sống

## Học trực tiếp trên web

🌐 **[Mở ML cơ bản · Interactive Lab](https://ml-coban-interactive-lab.vercel.app/)** — không cần cài đặt.

Tiến độ hoàn thành chương và giao diện được lưu riêng trong trình duyệt hiện tại.

Nền tảng web học tập tương tác bằng tiếng Việt được thiết kế bám sát toàn bộ hệ thống kiến thức của cuốn sách **"Machine Learning cơ bản"** và trang [machinelearningcoban.com](https://machinelearningcoban.com) của TS. Vũ Hữu Tiệp.

Thay vì chỉ đọc văn bản tĩnh, mỗi chương học được cấu trúc xoay quanh **6 trụ cột sư phạm**:

1. **Trực giác & Kiến thức cốt lõi:** Bao quát các định nghĩa, trường hợp biên và kỹ thuật nền tảng trong sách.
2. **Công thức Toán học Tương tác (Interactive KaTeX):** Rê chuột hoặc bấm ghim vào từng ký hiệu ($\theta$, $\eta$, $\nabla J$, $\lambda$, $\alpha_n$...) để xem ý nghĩa và giá trị thực tế đang chạy trong Phòng Lab.
3. **Câu hỏi “Tại sao?” & 2 Ví dụ tính toán cho mỗi công thức:** Giải thích tận gốc lý do toán học đằng sau từng biểu thức (tại sao bình phương, tại sao trừ $\max z_j$, tại sao dùng chuẩn $L_1$ tạo nghiệm thưa...) kèm **2 ví dụ số cụ thể** cho từng công thức.
4. **Phòng Lab Thí nghiệm Trực quan (33/33 chương):** Mô phỏng 60fps ngay trên trình duyệt bằng TypeScript thuần & SVG tương tác — thêm/kéo điểm, chạy từng bước, đua 4 bộ tối ưu, nén ảnh SVD, xoay trục PCA/LDA, trượt nhân tích chập CNN...
5. **Liên hệ Ứng dụng thực tế trong Machine Learning & AI:** Kết nối công thức cổ điển với các hệ thống hiện đại (LLM, Transformer, Recommender Systems, Computer Vision).
6. **Bài tập Đa dạng có Hướng dẫn giải Chi tiết:** Bài tập tính toán, chứng minh đại số/giải tích và phân tích bẫy thực hành với nút bấm mở/ẩn lời giải từng bước.

---

## Tính năng Giao diện
- **Chế độ Sáng / Tối (Light & Dark Mode):** Chuyển đổi mượt mà không nhấp nháy (zero-FOUC), lưu lựa chọn vào `localStorage` và tối ưu độ tương phản cho cả KaTeX lẫn đồ thị SVG.
- **Tối giản & Chuyển động Tinh tế:** Hiệu ứng xuất hiện theo nhịp cuộn, thanh tiến độ đọc bài, tìm kiếm nhanh toàn bộ 33 chương.

---

## Cấu trúc 9 Phần · 33 Chương

| Phần | Chủ đề | Các chương tiêu biểu |
| :--- | :--- | :--- |
| **Phần I** | Kiến thức toán cơ bản | Đại số tuyến tính · Giải tích ma trận · Xác suất & Bayes · MLE & MAP |
| **Phần II** | Tổng quan & Hồi quy | Phân nhóm ML & Bias–Variance · Feature Engineering · Hồi quy tuyến tính · Overfitting, Ridge & Lasso |
| **Phần III** | Láng giềng, Phân cụm & Bayes | K-Nearest Neighbors (KNN) · Phân cụm K-means · Bộ phân loại Naive Bayes |
| **Phần IV** | Tối ưu Gradient & Mạng Neural | Gradient Descent (GD/SGD/Mini-batch) · Momentum, NAG & Adam · Perceptron (PLA & OvR/OvO) · Logistic Regression · Softmax Regression · MLP & Backpropagation |
| **Phần V** | Hệ thống gợi ý | Content-based · Neighborhood Collaborative Filtering · Matrix Factorization |
| **Phần VI** | Giảm chiều dữ liệu | Singular Value Decomposition (SVD) · Principal Component Analysis (PCA) · Linear Discriminant Analysis (LDA) |
| **Phần VII** | Tối ưu lồi | Tập lồi & Hàm lồi (Jensen) · Bài toán tối ưu lồi (LP/QP) · Đối ngẫu Lagrange & KKT |
| **Phần VIII** | Máy vector hỗ trợ (SVM) | Hard-margin SVM · Soft-margin SVM · Kernel SVM · Multi-class SVM |
| **Phần IX** | Đánh giá, Cây quyết định & CNN | Đánh giá phân lớp (Confusion Matrix, F1, ROC-AUC) · Cây quyết định ID3 · Tích chập 2 chiều & CNN |

---

## Công nghệ sử dụng
- **Framework:** Next.js 16 (App Router, Turbopack) + React 19 + TypeScript
- **Styling:** Tailwind CSS v4 + hệ biến màu ngữ nghĩa Sáng/Tối
- **Hiển thị Toán học:** KaTeX (hỗ trợ macro tương tác `\tok{key}{...}`)
- **Kiểm thử:** Vitest

---

## Khởi chạy tại máy cục bộ

```bash
# Cài đặt thư viện
npm install

# Chạy môi trường phát triển (http://localhost:3000)
npm run dev

# Chạy kiểm thử đơn vị cho các engine toán học & ML
npm test

# Kiểm tra kiểu dữ liệu & build bản production
npx tsc --noEmit
npm run build
npm start
```

---

## Ghi nhận & Tham khảo
Cấu trúc chương mục và cảm hứng bài tập dựa trên cuốn sách **Machine Learning cơ bản** và blog [machinelearningcoban.com](https://machinelearningcoban.com) của tác giả **Vũ Hữu Tiệp**. Toàn bộ nội dung diễn giải, câu hỏi bản chất, ví dụ từng bước và mã nguồn phòng lab tương tác được biên soạn mới phục vụ mục đích học tập trực quan.
