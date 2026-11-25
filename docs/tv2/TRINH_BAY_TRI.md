# Hướng dẫn trình bày · Trương Công Trí (TV2)

> **Phần:** Mở đầu & Khung bài toán (Slide 1–3) · Mức Model & Đối đầu CPU vs GPU (Slide 14–20)  
> **Màu slide chủ đạo:** 🟦 Xanh dương · **Tổng số slide:** 10 slide (1–3, 14–20) · **Thời lượng:** ~9.2 phút  
> **Tài liệu tham chiếu:** [`docs/DAN_Y_SLIDE.md`](../DAN_Y_SLIDE.md) · [`docs/tv2/BAO_CAO_TV2.md`](BAO_CAO_TV2.md) · [`docs/KET_QUA_COLAB_GIUA_KY.md`](../KET_QUA_COLAB_GIUA_KY.md) · `results/`.  
> *Lưu ý khi thuyết trình:* Không đọc nguyên văn kịch bản. Sử dụng các khung **"Điểm nhìn nhanh trên slide"** để bắt nhịp số liệu và nhấn mạnh vào các từ khóa kỹ thuật cốt lõi.

---

## 🧭 Vị trí & Phối hợp trong buổi trình bày

- **Mở đầu (Slide 1–3):** Bạn đại diện nhóm chào hội đồng, định vị bài toán và giới thiệu cấu trúc phân vai 3 mức đo, sau đó chuyển giao cho Quân:
  > *"Trước khi vào thiết kế, bạn Quân sẽ trình bày các nghiên cứu đi trước và khoảng trống nhóm muốn lấp."*
- **Quân chuyển lại cho bạn (cuối Slide 13):**
  > *"Đo tổng thời gian sạch của cả mô hình là phần của bạn Trí."*
- **Phần mức Model (Slide 14–20):** Bạn trình bày phương pháp đo sạch 2 pha, phân phối P50–P99, giải quyết 2 câu hỏi nghiên cứu CH3 & CH4, trình chiếu tab Dashboard FP16.
- **Chuyển giao cho Tuân (cuối Slide 20):**
  > *"Mô hình chỉ là một mắt xích. Bạn Tuân sẽ đưa chúng ta đến giai đoạn training và pipeline thực tế."*
- **Thứ tự cả nhóm:** 🟦 Trí (1–3) → 🟧 Quân (4–13) → 🟦 Trí (14–20) → 🟩 Tuân (21–30); Slide 31 là phụ lục tham khảo.

---

## ⏱️ Tóm tắt các slide & Phân bổ thời gian

| Slide | Tiêu đề slide | Thời gian | Ý chính cần truyền tải |
| :-: | :--- | :-: | :--- |
| **1** | VisionProf: Profiling hiệu năng học sâu | 40s | Chào hội đồng, nêu khoảng trống thực tế, giới thiệu công cụ nhẹ không sửa mã nguồn, thứ tự 3 phần. |
| **2** | Evaluation, Benchmarking hay Profiling? | 50s | Phân biệt 3 khái niệm: Evaluation (ngoài phạm vi), Benchmarking (mức Model), Profiling (trọng tâm đề tài). |
| **3** | 3 mức đo, 6 câu hỏi nghiên cứu | 60s | 3 mức ↔ 3 người (Layer / Model / Giai đoạn); 8 mô hình; phần cứng T4 & CPU; sợi chỉ đỏ CNN vs Transformer. |
| **14** | 8 mô hình, một cách đo chung, tách 2 pha | 60s | Kiến trúc `ModelAdapter` 3 hàm; Clean Benchmark (pha 1 không hook, 15 warm-up + 50 đo); bắt đỉnh VRAM chuẩn. |
| **15** | Báo cáo phân vị P50–P99, không dùng trung bình | 60s | Chuẩn MLPerf Inference (ISCA 2020); trễ đuôi ResNet-50 (P99 = 1.76× P50) vs ViT ổn định; minh bạch 2 máy CPU. |
| **16** | CH3: Ít tham số có chắc chạy nhanh hơn? | 75s | 3 phát hiện: MobileNetV3 ≈ ResNet-50 (~6 ms) do nghẽn gửi kernel; MLP CPU nhanh gấp 7× GPU; trễ 176 ms trên ARM Mac. |
| **17** | Thứ hạng tốc độ thay đổi theo phần cứng | 60s | So sánh thứ hạng Mac vs T4; giải thích khách quan (do thư viện ARM, không vội kết luận GPU đảo thứ hạng); bài học MLOps. |
| **18** | CH4 (1/2): Tăng batch & Độ dài chuỗi NLP | 65s | MobileNetV3 tăng 8.8× throughput; ViT bão hòa sớm từ batch 8; BERT tăng trễ siêu tuyến tính do Self-Attention $O(N^2)$. |
| **19** | CH4 (2/2): FP16 trên T4 — Giảm VRAM vs Tốc độ | 65s | VRAM giảm 38–49%; ViT tăng tốc 2.81× nhờ Tensor Cores GEMM; CNN batch 1 chậm hơn; lý giải Cosine không xác định. |
| **20** | Demo Dashboard: Tab CPU & T4 (FP16) | 15s | Giới thiệu bảng thực nghiệm FP16 và khung tự động kết luận trên giao diện Streamlit; câu chuyển sang Tuân. |

---

## 🎙️ Lời thoại & Hướng dẫn chi tiết từng slide

### Slide 1. VisionProf: Profiling hiệu năng học sâu 3 mức
*Thời lượng: ~40 giây · Mục tiêu: Tạo ấn tượng chuyên nghiệp, nêu rõ vấn đề và cấu trúc bài thuyết trình.*

**Lời thoại gợi ý:**
> "Kính chào thầy và các bạn. Em là Trương Công Trí, đại diện nhóm xin trình bày đề tài **VisionProf: Hệ thống phân tích và chẩn đoán hiệu năng mô hình học sâu ở 3 mức: Layer, Model và Giai đoạn Pipeline**.
> 
> Trong thực tế triển khai AI, các công cụ profiling chuyên sâu như PyTorch Profiler hay NVIDIA Nsight thường sinh ra vết theo dõi khổng lồ và can thiệp sâu vào mô hình. Nhóm xây dựng VisionProf như một **công cụ đo nhẹ (lightweight framework)** cho PyTorch: chỉ cần bọc bên ngoài mô hình có sẵn, **hoàn toàn không phải sửa mã nguồn**, là có thể nắm bắt chính xác thời gian và bộ nhớ thực sự tiêu tốn ở đâu.
> 
> Bài trình bày dự kiến 25 phút gồm 3 phần: Em mở đầu bài toán; bạn Quân trình bày mức Layer; sau đó em quay lại với mức Model và đối đầu CPU–GPU; cuối cùng bạn Tuân trình bày mức Giai đoạn, hệ thống 19 luật chẩn đoán tự động và demo dashboard."

---

### Slide 2. Đặt vấn đề: Evaluation, Benchmarking hay Profiling?
*Thời lượng: ~50 giây · Mục tiêu: Định vị ranh giới khoa học, nêu câu khẩu hiệu đắt giá của đề tài.*

**Lời thoại gợi ý:**
> "Khi nói đến 'đánh giá mô hình học sâu', cộng đồng kỹ thuật thường nhắc đến 3 khái niệm nhưng dễ bị nhầm lẫn:
> 
> - Thứ nhất là **Evaluation**: trả lời câu hỏi *'Mô hình dự đoán chính xác bao nhiêu?'* thông qua Accuracy, mAP hay F1-score. Phần này **nằm ngoài phạm vi** đề tài; toàn bộ thực nghiệm nhóm dùng trọng số khởi tạo chuẩn hóa ngẫu nhiên vì mục tiêu thuần túy là đo lường hiệu năng tính toán và bộ nhớ.
> - Thứ hai là **Benchmarking**: trả lời *'Mô hình chạy nhanh bao nhiêu?'* qua các chỉ số vĩ mô như độ trễ (latency), thông lượng (throughput) hay FPS. Đây là nhiệm vụ ở mức Model.
> - Thứ ba, trọng tâm của đề tài là **Profiling**: đi sâu vào câu hỏi *'Thời gian và bộ nhớ thực sự đi vào đâu?'*. Tầng nào tốn thời gian nhất? Tầng đó bị nghẽn do năng lực tính toán hay do băng thông bộ nhớ? Và các khâu tiền xử lý, nạp dữ liệu chiếm bao nhiêu tỷ trọng?
> 
> Thông điệp cốt lõi của đề tài: **Benchmarking cho biết mất bao lâu, còn Profiling giải thích ở đâu và vì sao**."

---

### Slide 3. Khung 3 mức đo, 6 câu hỏi nghiên cứu & Sợi chỉ đỏ
*Thời lượng: ~60 giây · Mục tiêu: Làm rõ phân công trách nhiệm khoa học (CH1–CH6), thiết bị đo và trục nghiên cứu.*

**Lời thoại gợi ý:**
> "Để giải quyết trọn vẹn bài toán, VisionProf tổ chức thành 3 mức đo độc lập, mỗi thành viên đảm nhiệm một mức và giải quyết 2 câu hỏi nghiên cứu:
> 
> - **Mức Layer (bạn Quân):** Khảo sát chi tiết thời gian, FLOPs của từng tầng mạng, dựng biểu đồ Roofline và tự kiểm chứng sai số công cụ (CH1, CH2).
> - **Mức Model (em phụ trách):** Đánh giá độ trễ toàn diện theo phân vị P50–P99, thông lượng, bộ nhớ VRAM, và khảo sát tác động của Batch size, độ dài câu, cũng như độ chính xác FP16 (CH3, CH4).
> - **Mức Giai đoạn (bạn Tuân):** Phân rã vòng lặp huấn luyện thành forward, backward, optimizer; đo lường thắt nút cổ chai tiền/hậu xử lý và kiểm định A/B (CH5, CH6).
> 
> Nhóm khảo sát trên **8 mô hình chuẩn** trải dài từ Thị giác máy tính (CV), Xử lý ngôn ngữ tự nhiên (NLP) đến Dữ liệu bảng (Tabular). Môi trường thực nghiệm chính là **NVIDIA Tesla T4 GPU trên Colab** và hệ thống **CPU Laptop**.
> 
> **Sợi chỉ đỏ xuyên suốt bài báo cáo** là cuộc đối đầu giữa kiến trúc mạng tích chập truyền thống (đại diện là ResNet-50) và kiến trúc Transformer hiện đại (đại diện là ViT và BERT)."
> 
> ➡️ **Câu chuyển cho Quân:** *"Trước khi đi vào thiết kế kỹ thuật, bạn Quân sẽ trình bày các nghiên cứu nền tảng đi trước và khoảng trống mà VisionProf hướng tới giải quyết."*

---

*(Quân trình bày Slide 4–13 về Nghiên cứu liên quan và Mức Layer. Cuối Slide 13, Quân chuyển lại: "Đo tổng thời gian sạch của cả mô hình là phần của bạn Trí.")*

---

### Slide 14. 8 mô hình, một cách đo chung, tách 2 pha
*Thời lượng: ~60 giây · Mục tiêu: Chứng minh kiến trúc đo sạch, giải thích kỹ thuật phòng chống sai số.*

**Lời thoại gợi ý:**
> "Cảm ơn bạn Quân. Em xin phép trình bày phần nghiên cứu mức Model: đánh giá hiệu năng vĩ mô toàn diện và so sánh trực diện giữa CPU và GPU.
> 
> Bên trái slide là danh mục 8 mô hình thuộc Model Zoo. Để đo đạc đồng nhất mà không làm thay đổi kiến trúc gốc, em thiết kế lớp bọc `ModelAdapter` với hợp đồng chuẩn hóa gồm 3 phương thức: `load` để nạp kiến trúc, `make_input` để sinh tensor đầu vào đúng kích thước (nhận `**kwargs` linh hoạt), và `forward` để thực thi suy luận.
> 
> Bên phải slide là thiết kế then chốt nhất của mức Model: **Đo lường tách biệt 2 pha (Two-Phase Measurement)**.
> - Ở **Pha 1 (Clean Benchmark)**: Hệ thống chạy hoàn toàn sạch, **không gắn bất kỳ profiler hook nào**. Bắt đầu bằng 15 vòng khởi động (warm-up) để nạp CUDA context và ổn định xung nhịp, tiếp theo là 50 vòng đo lặp lại. Cuối mỗi vòng đều gọi đồng bộ GPU (`torch.cuda.synchronize()`) để bấm giờ chính xác. Đỉnh VRAM được chốt trực tiếp qua `torch.cuda.max_memory_allocated()`, tránh việc luồng lấy mẫu nền 100 ms bị bỏ sót đỉnh trễ forward chỉ diễn ra trong 5–20 ms.
> - Sau khi có số đo thời gian sạch, **Pha 2** mới gắn các hook của bạn Quân và bạn Tuân để phân rã tỷ lệ.
> 
> Nhờ cơ chế 2 pha này, **overhead từ 110% đến 210% của hook mà bạn Quân vừa nêu hoàn toàn không làm sai lệch độ trễ vĩ mô** mà nhóm công bố."

> [!TIP]
> **Điểm kỹ thuật chuyên sâu (ghi điểm nếu được hỏi):**
> Trong `make_input` của adapter BERT/DistilBERT, nhóm cố tình chỉ truyền `{"input_ids": ids}` mà không truyền `attention_mask` khi tensor ngẫu nhiên không có padding. Quyết định này giúp ngăn chặn cơ chế kiểm tra mask của thư viện `transformers` kích hoạt lệnh đồng bộ CPU-GPU ngầm làm sai lệch thời gian đo.

---

### Slide 15. Báo cáo phân vị P50–P99, không dùng trung bình
*Thời lượng: ~60 giây · Mục tiêu: Khẳng định phương pháp luận khoa học, minh bạch phần cứng thực nghiệm.*

**Lời thoại gợi ý:**
> "Một đóng góp phương pháp luận quan trọng ở mức Model là: **Nhóm từ chối dùng số đo trung bình (Mean Latency), mà báo cáo đầy đủ phân bố phân vị từ P50 đến P99**.
> 
> Căn cứ theo chuẩn công nghiệp **MLPerf Inference (Reddi và cộng sự, ISCA 2020)**: Người dùng thực tế luôn cảm nhận dịch vụ qua các lần phản hồi chậm nhất (đuôi phân bố), do đó cam kết chất lượng dịch vụ (SLA) luôn neo ở phân vị P90 hoặc P99.
> 
> Biểu đồ bên trái thể hiện số đo thực nghiệm trên GPU Tesla T4 (batch 1, FP32): thanh đậm là P50 (trung vị), thanh nhạt là P99 (trễ đuôi).
> - Hãy nhìn vào **ResNet-50**: P50 chỉ mất 5.96 ms nhưng P99 vọt lên 10.46 ms, gấp tới **1.76 lần**. Nếu chỉ nhìn vào số trung bình, kỹ sư hệ thống sẽ hoàn toàn bỏ qua nguy cơ trễ đuôi nghiêm trọng này.
> - Ngược lại, **ViT-B/16** có tính ổn định cực cao: P99 (13.66 ms) chỉ chênh lệch khoảng 5% so với P50 (12.99 ms), do cấu trúc Transformer có kích thước ma trận và đồ thị tính toán tĩnh.
> 
> **Một lưu ý minh bạch về phần cứng:** Trong đề tài có 2 môi trường CPU khác nhau: Thí nghiệm mức Layer của bạn Quân đo trên laptop chip Intel x86; còn thí nghiệm mức Model của em đo trên chip Apple Silicon (arm64). Nhóm ghi chú rõ ràng trên từng slide và tuyệt đối không so sánh chéo số liệu CPU giữa 2 máy."

> **Điểm nhìn nhanh trên biểu đồ (T4, batch 1, FP32):**
> - **Phổ tốc độ P50:**
>   - *Dữ liệu bảng:* MLP (0.28 ms), XGBoost (1.56 ms) — siêu nhanh.
>   - *Thị giác:* ResNet-50 (5.96 ms) ≈ MobileNetV3 (5.99 ms) < YOLOv8n (7.52 ms) < ViT-B/16 (12.99 ms).
>   - *Ngôn ngữ:* DistilBERT (5.34 ms) nhanh hơn rõ rệt so với BERT-base (8.58 ms).
> - **Độ ổn định suy luận (P50 → P99):**
>   - *Đuôi dài (dễ trồi sụt độ trễ):* ResNet-50 (5.96 → 10.46 ms, tăng 1.76×), BERT-base (8.58 → 14.17 ms, tăng 1.65×).
>   - *Đuôi ngắn (rất ổn định):* ViT-B/16 (12.99 → 13.66 ms, lệch ~5%), YOLOv8n (7.52 → 8.75 ms, lệch ~16%).

---

### Slide 16. CH3: Ít tham số có chắc chạy nhanh hơn?
*Thời lượng: ~75 giây · Mục tiêu: Trình bày slide "đinh" với 3 phát hiện bất ngờ, đập tan định kiến lý thuyết.*

**Lời thoại gợi ý:**
> "Đây là câu hỏi nghiên cứu CH3: *Mô hình ít tham số hơn thì có chắc chắn chạy nhanh hơn không?*
> 
> Bảng bên trái tổng hợp số đo P50 ở batch 1, chuẩn FP32 giữa CPU MacBook và GPU Tesla T4. Đối chiếu số liệu này mang lại **3 phát hiện bất ngờ** được đóng khung bên phải:
> 
> **Phát hiện 1 — Trên GPU, FLOPs và tham số không quyết định tốc độ ở batch nhỏ:**  
> So sánh 2 dòng tô màu: MobileNetV3 có số phép tính ít hơn ResNet-50 tới **19 lần** (0.43 so với 8.2 GFLOPs) và số tham số ít hơn **gần 5 lần** (5.5M so với 26M). Nhưng trên GPU T4, **cả hai cùng mất đúng 6 mili-giây** (5.96 ms so với 5.99 ms).  
> *Nguyên nhân bản chất:* Ở batch 1, GPU tính toán cực nhanh nhưng kiến trúc MobileNet bị phân rã thành hàng chục tầng Depthwise Convolution nhỏ. Thời gian thực thi bị thống trị bởi **chi phí CPU điều phối và phát lệnh kernel (Kernel Launch Latency)**, làm triệt tiêu hoàn toàn ưu thế giảm phép tính. Điều này khớp hoàn hảo với phát hiện mức Layer của bạn Quân: tầng nhỏ chiếm tỷ trọng thời gian lớn trên GPU.
> 
> **Phát hiện 2 — Với mô hình siêu nhẹ, GPU chậm hơn CPU nhiều lần:**  
> Nhìn vào mô hình MLP (chỉ 0.05M tham số): Chạy trên CPU MacBook chỉ mất **0.04 ms**, nhưng chuyển sang GPU T4 mất tới **0.28 ms — tức GPU chậm hơn tới 7 lần**. Tương tự, XGBoost trên GPU chậm hơn CPU **12 lần**. Với tác vụ siêu nhẹ, chi phí đồng bộ bộ nhớ qua bus PCIe và khởi tạo context GPU còn lớn hơn rất nhiều so với thời gian tính toán thực tế.
> 
> **Phát hiện 3 — Tốc độ phụ thuộc mật thiết vào mức độ tối ưu của thư viện phần mềm:**  
> Cùng là MobileNetV3: trên T4 mất 6 ms, trên x86 mất 12 ms, nhưng trên chip ARM của Apple vọt lên tới **176 mili-giây** (chậm gấp 8 lần ResNet-50). Lý do là thư viện PyTorch tại thời điểm đo chưa được tối ưu hóa tập lệnh vectorization cho Depthwise Conv trên kiến trúc ARM Mac."

> **Điểm nhìn nhanh trên slide (Bảng bên trái → 3 mục bên phải):**
> 1. **T4, FLOPs không quyết định:** MobileNetV3 (5.5M, 0.43G FLOPs) **≈ 5.99 ms** ngang ResNet-50 (26M, 8.2G FLOPs) **≈ 5.96 ms** (nghẽn bởi CPU dispatch kernel nhỏ).
> 2. **Mô hình rất nhỏ: GPU chậm hơn CPU:** MLP GPU (0.28 ms) chậm hơn CPU (0.04 ms) **7 lần**; XGBoost GPU chậm hơn **12 lần** (nghẽn truyền dữ liệu PCIe).
> 3. **Phụ thuộc thư viện runtime:** MobileNetV3 trên Mac ARM chạm đỉnh **176.34 ms** do PyTorch thiếu tối ưu vectorization kernel.

---

### Slide 17. Thứ hạng tốc độ thay đổi theo phần cứng
*Thời lượng: ~60 giây · Mục tiêu: Thể hiện tính khách quan học thuật, đúc kết bài học thực tiễn cho kỹ sư MLOps.*

**Lời thoại gợi ý:**
> "Biểu đồ này xếp hạng độ trễ của 8 mô hình khi chuyển đổi giữa CPU MacBook (bên trái) và GPU Tesla T4 (bên phải) — hạng 1 là nhanh nhất.
> 
> Quan sát sơ bộ, thứ hạng có sự xáo trộn: MobileNetV3 từ đội sổ hạng 8 vươn lên hạng 5 trên T4; YOLOv8n từ hạng 7 lên hạng 6. Ngược lại, BERT-base tụt từ hạng 5 xuống hạng 7 và ViT tụt từ hạng 6 xuống hạng 8.
> 
> Tuy nhiên, với tinh thần nghiên cứu nghiêm túc, nhóm làm rõ: **Sự thay đổi thứ hạng này phần lớn bắt nguồn từ việc MobileNetV3 bị suy giảm hiệu năng bất thường trên CPU ARM của Mac như vừa phân tích ở slide trước**.
> 
> Do đó, nhóm không vội vàng giật tít 'GPU đảo ngược hoàn toàn thứ hạng mô hình', mà rút ra bài học đắt giá cho kỹ sư triển khai hệ thống (MLOps): **Hoàn toàn không có mô hình nào chạy nhanh nhất trên mọi nền tảng phần cứng**. Đánh giá mô hình không thể chỉ dựa vào bảng thông số lý thuyết trên paper; bắt buộc phải thực hiện đo đạc thực nghiệm (profiling) trên **chính phần cứng mục tiêu và runtime cụ thể** sẽ triển khai production."

---

### Slide 18. CH4 (1/2): Tăng batch và độ dài câu
*Thời lượng: ~65 giây · Mục tiêu: Khảo sát quy mô tải, phân tích độ phức tạp thuật toán NLP.*

**Lời thoại gợi ý:**
> "Bước sang câu hỏi CH4, phần thứ nhất: *Tăng kích thước lô (batch size) giúp tăng thông lượng xử lý bao nhiêu lần?*
> 
> Bảng bên trái thể hiện thông lượng (FPS) trên T4 khi tăng batch từ 1 lên 32:
> - **Mô hình nhẹ là đối tượng hưởng lợi lớn nhất:** MobileNetV3 tăng vọt **8.8 lần** (từ 170 lên gần 1 500 ảnh/giây). Lý do là ở batch 1, hàng nghìn nhân tính toán của GPU gần như 'ngồi chơi xơi nước'; việc gom lô lớn giúp lấp đầy các bộ đa xử lý dòng (SM) của GPU, giải quyết triệt để vấn đề nghẽn kernel launch ở CH3.
> - Ngược lại, **các mô hình nặng bão hòa rất sớm:** ViT-B/16 gần như bão hòa ngay từ batch 8 (chỉ tăng 1.3×), BERT và DistilBERT cũng chỉ tăng 1.4 đến 1.5× vì bản thân kích thước ma trận ở batch 1 đã đủ lớn để chiếm dụng phần lớn năng lực phần cứng.
> 
> Phần thứ hai là khảo sát tác động của **độ dài câu (Sequence Length)** đối với mô hình ngôn ngữ:  
> Khi cố định batch 32 trên BERT-base: Độ trễ ở chuỗi 64 token là 127 ms; tăng lên 128 token là 228 ms; và lên 256 token là 507 ms.  
> Cứ mỗi lần gấp đôi độ dài chuỗi, độ trễ tăng **1.8 lần rồi 2.2 lần — tức tăng nhanh hơn tuyến tính**. Hiện tượng này phản ánh chính xác chi phí tính toán của cơ chế Self-Attention tăng theo bình phương độ dài câu ($O(N^2)$), dù đã được bù đắp một phần bởi các lớp Feed-Forward và LayerNorm vốn chỉ tăng tuyến tính $O(N)$."

> **Điểm nhìn nhanh trên slide:**
> - **Throughput tăng khi tăng Batch (T4, batch 1 → 32):**
>   - *Mô hình nhẹ tận dụng GPU cực tốt:* MobileNetV3 tăng **8.8×** (170 → 1,499 FPS). ResNet-50 tăng **2.2×**, YOLOv8n tăng **2.0×**.
>   - *Mô hình nặng bão hòa sớm:* ViT-B/16 tăng **1.3×** (bão hòa từ batch 8), BERT-base tăng **1.4×**.
> - **Độ dài câu NLP (BERT-base, batch 32):** Trễ tăng siêu tuyến tính: 127 ms (seq 64) → 228 ms (128) → 507 ms (256) do cơ chế Self-Attention $O(N^2)$.

---

### Slide 19. CH4 (2/2): FP16 trên T4 — Luôn giảm bộ nhớ, không phải lúc nào cũng nhanh hơn
*Thời lượng: ~65 giây · Mục tiêu: Bẻ gãy lầm tưởng phổ biến về FP16, giải thích vai trò của Tensor Cores.*

**Lời thoại gợi ý:**
> "Phần thứ hai của CH4 khảo sát việc chuyển đổi từ FP32 chuẩn sang số thực nửa chính xác FP16 trên GPU Tesla T4 (batch 1):
> 
> - **Về mặt bộ nhớ:** Kết quả cực kỳ nhất quán. Chuyển sang FP16 **luôn luôn tiết kiệm từ 38% đến 49% bộ nhớ VRAM** trên mọi mô hình có trọng số lớn, vì kích thước mỗi tham số giảm trực tiếp từ 4 bytes xuống 2 bytes.
> - **Về mặt tốc độ:** Dữ liệu cho thấy bức tranh hai mặt rõ rệt:
>   - FP16 **chỉ tăng tốc vượt trội đối với kiến trúc Transformer**: ViT tăng tốc tới **2.81 lần**, DistilBERT tăng **1.55 lần**, BERT tăng **1.23 lần**. Lý do là các phép nhân ma trận khổng lồ (GEMM) trong Attention đã kích hoạt trọn vẹn 65 TFLOPS của nhân Turing Tensor Cores.
>   - Nhưng với **kiến trúc CNN ở batch 1, FP16 lại làm chậm đi**: ResNet-50 chỉ đạt 0.87× tốc độ cũ, YOLOv8n tụt xuống 0.77×. Nguyên nhân: Ở batch 1, tensor của CNN quá nhỏ không đủ lấp đầy Tensor Cores, trong khi hệ thống phải gánh thêm chi phí ép kiểu dữ liệu qua lại (casting) và trễ phát lệnh kernel.
> 
> **Về độ chính xác số học:** Nhóm đối chiếu đầu ra giữa FP16 và FP32 trên cùng trọng số và dữ liệu. Độ tương đồng Cosine đạt tới 0.999999. Riêng ViT và MobileNetV3 thể hiện 'không xác định' là vì nhóm dùng trọng số khởi tạo ngẫu nhiên, lớp phân loại cuối của ViT vô tình bằng 0 khiến output triệt tiêu về 0, không phải lỗi kỹ thuật của FP16."

> **Điểm nhìn nhanh trên slide:**
> - **VRAM:** Giảm nhất quán **38% – 49%** (tiết kiệm gần một nửa bộ nhớ cho mọi mô hình).
> - **Tốc độ (batch 1, T4):**
>   - *Transformer tăng tốc mạnh:* ViT-B/16 (**2.81×**), DistilBERT (**1.55×**), BERT (**1.23×**) — nhờ Tensor Cores xử lý nhân ma trận lớn.
>   - *CNN bị chậm đi:* ResNet-50 (**0.87×**), YOLOv8n (**0.77×**), MobileNetV3 (**0.85×**) — do tensor nhỏ không kích hoạt hiệu quả Tensor Cores và gánh thêm chi phí downcasting.

---

### Slide 20. Demo Dashboard: Tab CPU và T4 (FP16)
*Thời lượng: ~15 giây · Mục tiêu: Trình chiếu giao diện sản phẩm thực tế, chuyển giao nhịp nhàng cho Tuân.*

**Lời thoại gợi ý:**
> "Toàn bộ các phát hiện về CPU và T4 vừa rồi đều được trực quan hóa trên giao diện Dashboard của nhóm tại tab **CPU và T4**.
> 
> Tại mục FP16, bảng tổng hợp hiển thị rõ ràng độ trễ FP32, FP16, mức tăng tốc và tỷ lệ VRAM tiết kiệm. Thầy và các bạn có thể thấy ngay ViT chuyển sang màu xanh tăng tốc 2.81 lần, trong khi ResNet hiển thị màu cam cảnh báo chậm hơn. Khung tóm tắt tự động bên dưới tự động rút ra khuyến nghị cấu hình cho người dùng.
> 
> Tuy nhiên, hiệu năng toàn mô hình mới chỉ là một mắt xích trong bài toán thực tế."
> 
> ➡️ **Câu chuyển cho Tuân:** *"Để nhìn thấy bức tranh hoàn chỉnh trong quá trình huấn luyện và pipeline triển khai thực tế, bạn Tuân sẽ tiếp nối với phần Mức Giai đoạn và chẩn đoán thắt nút cổ chai."*

---

## 🛡️ Bộ câu hỏi phản biện chuyên sâu (Q&A Defense)

Dưới đây là 11 câu hỏi trọng tâm mà hội đồng phản biện có thể chất vấn bạn, kèm theo câu trả lời ngắn gọn, chuẩn xác:

#### 1. Sao MobileNetV3 trên CPU chậm hơn ResNet-50 tới gần 8 lần?
> **Trả lời:** Hiện tượng này chỉ xảy ra trên **chip Apple Silicon (176 ms)**; trên laptop x86 của bạn Quân đo được chỉ khoảng 12 ms, và trên GPU T4 cả hai bằng nhau (~6 ms). Đây là vấn đề tối ưu hóa kernel của PyTorch cho phép tích chập Depthwise trên tập lệnh CPU ARM, không phải bản chất kiến trúc mô hình.

#### 2. Nếu ở batch 1 trên GPU, FP16 làm CNN chậm hơn, vậy tại sao trong thực tế triển khai người ta vẫn khuyên dùng FP16 cho CNN?
> **Trả lời:** Hiện tượng chậm hơn chỉ xuất hiện ở **batch 1 trên mô hình nhẹ** do tensor nhỏ không đủ lấp đầy Tensor Cores và bị chi phối bởi chi phí cast kiểu. Trong triển khai thực tế:
> 1. Khi tăng batch size (từ batch 8, 16 trở lên), kích thước ma trận đủ lớn để Tensor Cores phát huy ưu thế.
> 2. Quan trọng nhất là FP16 giúp **giảm 40–50% VRAM**, cho phép hệ thống tăng gấp đôi batch size hoặc phục vụ đồng thời nhiều luồng suy luận hơn trên cùng một card đồ họa.

#### 3. Tại sao nhóm báo cáo phân vị P50, P99 mà không dùng độ trễ trung bình?
> **Trả lời:** Nhóm tuân thủ khuyến nghị từ chuẩn công nghiệp **MLPerf Inference (ISCA 2020)**. Số trung bình che giấu các đỉnh trễ ngoại lai (tail latency). Ví dụ thực nghiệm trên T4 cho thấy ResNet-50 có P99 lên tới 10.46 ms, gấp 1.76 lần P50 (5.96 ms). Kỹ sư hệ thống cần P99 để đảm bảo cam kết chất lượng dịch vụ (SLA) cho người dùng cuối.

#### 4. Cosine Similarity của ViT và MobileNetV3 trong bảng FP16 sao lại ghi "không xác định"?
> **Trả lời:** Vì đây là nghiên cứu thuần túy về hiệu năng tính toán, nhóm dùng trọng số khởi tạo ngẫu nhiên. Lớp phân loại cuối cùng của ViT trong torchvision được khởi tạo mặc định bằng 0 khiến output luôn bằng 0; còn MobileNetV3 cho output cực nhỏ cỡ $10^{-10}$ nên khi xuống FP16 bị tràn dưới (underflow) thành 0. Phép chia trong Cosine Similarity bị chia cho 0 nên không xác định. Đối với các mô hình khác, Cosine đều đạt $\ge 0.999999$, khẳng định FP16 bảo toàn độ chính xác số học.

#### 5. Tại sao độ trễ của BERT tăng nhanh hơn tuyến tính khi tăng độ dài câu, nhưng chưa vọt lên $4\times$?
> **Trả lời:** Cơ chế Self-Attention có độ phức tạp tính toán là $O(N^2)$ với $N$ là độ dài câu. Do đó khi gấp đôi chuỗi token ($64 \rightarrow 128 \rightarrow 256$), riêng phần tính ma trận Attention tăng gấp 4 lần. Tuy nhiên, tổng độ trễ BERT chỉ tăng 1.8× rồi 2.2× là vì các lớp Feed-Forward Network (MLP) và LayerNorm trong kiến trúc Transformer vẫn chiếm tỷ trọng thời gian đáng kể và các lớp này chỉ có độ phức tạp tuyến tính $O(N)$.

#### 6. Cơ chế đo 2 pha có vai trò gì và tại sao bắt buộc phải làm vậy?
> **Trả lời:** Kết quả thực nghiệm TN2 của bạn Quân chỉ ra rằng việc gắn các hook profiler làm chậm mô hình tới 110–210% trên GPU ở batch 1. Nếu đo gộp, con số latency báo cáo sẽ bị thổi phồng sai lệch hoàn toàn. Vì vậy nhóm tách thành: Pha 1 chạy sạch 100% không hook để lấy độ trễ chuẩn SLA; Pha 2 mới gắn hook để phân tích tỷ lệ phần trăm phân bổ giữa các tầng.

#### 7. Có phải toàn bộ thực nghiệm đều được chạy trên Google Colab?
> **Trả lời:** Về GPU thì đúng 100%, toàn bộ số liệu GPU là NVIDIA Tesla T4 trên Colab. Còn số liệu CPU được chia làm 2 môi trường: TN1, TN2 ở mức Layer chạy trên CPU laptop x86 của bạn Quân; còn TN3, TN4 ở mức Model chạy trên CPU Apple Silicon của em. Chân slide của nhóm luôn ghi chú xuất xứ phần cứng để bảo đảm tính minh bạch khoa học.

#### 8. Tại sao nhóm chọn Tesla T4 mà không phải card thế hệ mới hơn như A100, H100 hay RTX 4090?
> **Trả lời:** Có 2 lý do: Thứ nhất, Tesla T4 là dòng GPU phổ biến và kinh tế nhất trên các nền tảng đám mây (Google Colab, AWS g4dn) cho tác vụ suy luận đại trà hiện nay. Thứ hai, kiến trúc Turing của T4 vừa có nhân CUDA chuẩn cho FP32 vừa có nhân Tensor Cores thế hệ đầu cho FP16, là môi trường kinh điển để khảo sát sự chuyển dịch giữa Compute-bound và Memory-bound.

#### 9. Khi đo latency 50 vòng liên tiếp, nhiệt độ GPU tăng có làm GPU giảm xung nhịp (thermal throttling) làm sai số P99 không?
> **Trả lời:** Nhóm đã phòng ngừa rủi ro này bằng 2 cách:
> 1. Luôn thực hiện 15 vòng warm-up ban đầu để đưa GPU lên mức xung nhịp hoạt động ổn định.
> 2. Khối lượng đo của nhóm chỉ gồm 50 vòng inference với batch nhỏ, diễn ra trong vòng vài giây trên Colab nên nhiệt độ GPU không chạm ngưỡng giới hạn nhiệt. Độ lệch chuẩn giữa các vòng đo lặp lại rất nhỏ.

#### 10. Tại sao không dùng luôn các công cụ có sẵn như PyTorch Profiler hay NVIDIA Nsight Systems mà phải làm VisionProf?
> **Trả lời:** PyTorch Profiler và Nsight Systems là công cụ profiling mức sâu (L4–L5), xuất ra các file dấu vết (trace file) khổng lồ hàng trăm MB, độ trễ can thiệp (overhead) rất lớn, và đòi hỏi chuyên môn sâu về phần cứng. VisionProf đóng vai trò là một **harness vĩ mô gọn nhẹ**: bọc ngoài không sửa code, cho ra báo cáo tổng thể 3 mức chỉ sau vài dòng lệnh, phục vụ trực tiếp việc ra quyết định cấu hình cho kỹ sư MLOps.

#### 11. Bắt đỉnh VRAM bằng PyTorch Allocator khác gì so với đo bằng luồng nền (background thread)?
> **Trả lời:** Luồng nền lấy mẫu định kỳ 100 ms (như `nvidia-smi` hoặc `psutil`) thường có chu kỳ lấy mẫu quá thưa, sẽ bỏ sót đỉnh cấp phát bộ nhớ của forward pass vốn chỉ diễn ra chớp nhoáng trong 5 đến 20 ms. Việc gọi trực tiếp `torch.cuda.max_memory_allocated()` truy vấn trực tiếp bộ quản lý bộ nhớ của CUDA C++ bên dưới, bắt chính xác 100% đỉnh VRAM tức thời.

---

## 📋 Checklist chuẩn bị trước giờ lên thuyết trình

- [ ] **Luyện nói bấm giờ:** Tự nói to một lượt từ Slide 1–3 và Slide 14–20, căn đồng hồ đúng mốc 9 phút.
- [ ] **Khắc cốt ghi tâm 4 cặp số đối lập:**
  - *MobileNetV3 vs ResNet-50:* FLOPs lệch 19× nhưng cùng mất **~6 ms** trên T4.
  - *MLP trên Mac vs T4:* CPU (0.04 ms) nhanh hơn GPU (0.28 ms) **7 lần**.
  - *MobileNetV3 trên Mac ARM:* Bị vọt lên **176 ms** do thiếu tối ưu vectorization.
  - *ViT FP16:* Tăng tốc **2.81×** và tiết kiệm **45% VRAM** nhờ Tensor Cores.
- [ ] **Tập phối hợp câu chuyển:** Khớp nhịp chuyển giao trơn tru với Quân (Slide 3 ↔ 4 và 13 ↔ 14) và với Tuân (Slide 20 ↔ 21).
- [ ] **Tác phong trên bục:** Khi nói về Slide 16 & 18, không nhìn chằm chằm đọc bảng số liệu, hãy nhìn hội đồng và chỉ tay vào 3 khối kết luận tóm tắt bên phải màn hình.
