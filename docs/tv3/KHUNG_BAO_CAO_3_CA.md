# Khung Báo Cáo & Slide Cuối Kỳ theo 3 Ca Nghiên Cứu (`C1`)

> **Người dẫn**: TV3 (Phạm Hữu Tuân) · **Phối hợp**: TV1 (Võ Trần Anh Quân — tầng Kernel/Roofline), TV2 (Trương Công Trí — tầng Model TN8 & bảng khuyến nghị `C2`).  
> **Câu hỏi trung tâm**: *Khi chạy suy luận trên GPU, phần cứng đang bị phí ở đâu, vì sao, và mỗi cách tối ưu lấy lại được bao nhiêu?*

---

## Cấu trúc kể chuyện vòng khép kín ① $\rightarrow$ ⑥

1. **① Mức Model (TV2)**: P50/P99, FPS, `gpu_idle_pct`, Jun/ảnh, `validation_passed`. *Chuyển $\rightarrow$ "Vì sao lại chậm / GPU ngồi chờ? Hãy soi xuống tầng kernel."*
2. **② Mức Layer & Kernel (TV1)**: Roofline đo thật (`hw_calibration.json`), % Tensor Core / layout / Winograd, giải thích layer vượt trần. *Chuyển $\rightarrow$ "Ngoài mô hình và trong vòng lặp huấn luyện/pipeline thì dữ liệu tốn ở đâu?"*
3. **③ Mức Giai đoạn & Đường đi dữ liệu (TV3)**: `PhaseTimer` hai đồng hồ (`cpu_ms`, `gpu_ms`, `overlap_ms`), 6 chặng đĩa $\rightarrow$ NMS, optimizer/AMP. *Chuyển $\rightarrow$ "Bộ luật chẩn đoán tự động có bắt đúng toàn bộ các điểm nghẽn này không?"*
4. **④ Luật chẩn đoán `RH-01…RH-05` (TV3)**: Tự động bật cảnh báo và trỏ thẳng tới thí nghiệm A/B chứng minh nó.
5. **⑤ & ⑥ Tối ưu $\rightarrow$ Đo lại cả 3 mức**: Bảng trước $\rightarrow$ sau kèm CI 95% bootstrap, điểm hòa vốn, và kiểm khớp đầu ra.

---

## Tổng hợp trần phần cứng đo thật (`T1.2`) — Colab T4 vs RTX 4060 Laptop

| Chỉ số đo thật (`hw_calibration.json`) | Colab Tesla T4 (Turing `sm_75`) | RTX 4060 Laptop (Ada `sm_89`) |
|---|---:|---:|
| Trần GEMM FP32 (TFLOP/s) | **4.13** | **7.56** |
| Trần GEMM TF32 (TFLOP/s) | — *(không hỗ trợ)* | **14.72** |
| Trần GEMM FP16 Tensor Core (TFLOP/s) | **36.22** | **30.28** *(power cap laptop)* |
| Băng thông L2 (GB/s) & cỡ L2 | **444.1 GB/s** (`4 MB`) | **1301.8 GB/s** (`32 MB`) |
| Băng thông DRAM `copy_` (GB/s) | **233.0 GB/s** | **169.4 GB/s** |

---

## Ca A · ResNet-50 (Ca chính — Nghẽn gửi lệnh CPU & Kernel chuyển layout)

* **① Mức Model trên Colab T4 (`TN8`)**:
  * `bs1_fp32_eager`: P50 **`6.636 ms`** (`153.8 FPS`), `gpu_idle_pct = 42.32%`, năng lượng `0.575 J/ảnh`.
  * `bs1_fp16_eager`: P50 **`9.374 ms`** (`100.2 FPS`) — **chậm hơn FP32 1.41×**! Vì GPU ngồi chờ CPU gửi lệnh tới **`73.97%`** thời gian (`gpu_idle_pct = 73.97%`), tiêu thụ `0.517 J/ảnh`.
  * `bs32`: FP32 eager `94.450 ms` (`338.5 FPS`) vs FP16 eager `43.157 ms` (`742.5 FPS`, `idle = 0.75%`); lưu ý ở `bs32` T4 chạm giới hạn công suất 70W (`SwPowerCap` bit `4`).
* **② Mức Layer & Kernel (`T1.3`, `T1.5`, `T1.6`)**:
  * **Trên Colab T4**: `bs1_fp16_eager` có **`364` kernel/vòng**, Tensor Core chỉ chiếm **`38.33%`**, còn chuyển layout NCHW $\leftrightarrow$ NHWC tốn tới **`24.78%`** (364 kernel nhỏ khiến CPU phát lệnh chậm hơn GPU chạy).
  * **Xác nhận giả thuyết Winograd ở layer "vượt trần"**: Trên `bs32_fp32_eager` T4 (`roofline.csv`), **`layer2.1.conv2` đạt `211.5%`** trần GEMM FP32 vì **`47%` thời gian kernel chạy Winograd/FFT** (`over_roof_reason = winograd`, ít phép nhân thực hơn FLOP danh nghĩa); `layer2.0.downsample.1` và các BN/ReLU vượt trần DRAM đều có lý do `above_copy_roof` hoặc `l2_input_resident` (`3.1 MB` lọt trong `4.0 MB` L2).
  * **Trên RTX 4060 (`CH10`)**: `bs1_fp16_eager` có `345` kernel, `48.08%` Tensor Core, `22.24%` layout; khác với T4, conv FP32 chạy bằng TF32 Tensor Core (0% Winograd), còn `layer2.0.downsample.1` đạt `117.7%` do `l2_input_partial` (đã kiểm bằng L2 flush: nóng `198.1 GB/s` $\rightarrow$ xả L2 `167.4 GB/s`).
* **③ Mức Giai đoạn & Training TN6 bản 2 (`T3.1`, `T3.3`)**:
  * Trên `resnet50` batch 32 Colab T4 (`bs32_tn6_v2/tn6_v2_report.json`):
    * `adamw_default_fp32`: bước train `314.38 ms`, optimizer `21.83 ms`, Peak VRAM `3014.81 MB`.
    * `adamw_fused_fp32`: optimizer giảm xuống `4.60 ms` (**4.96×**), nhưng cả bước chỉ giảm `1.04×` (`303.24 ms`).
    * `adamw_fused_autocast`: cả bước giảm xuống **`126.16 ms`** (**2.49×**, CI 95% `[185.37, 191.70] ms`), optimizer `5.58 ms` (**4.74×**), Peak VRAM giảm xuống **`1753.25 MB`**.
    * `PhaseTimer` hai đồng hồ đo được CPU–GPU chạy chồng `overlap_ms` ~11–13 ms (`forward`) và ~20–24 ms (`backward`).
* **④ Chẩn đoán tự động (`DiagnosticEngine`)**:
  * Trên `colab_t4/resnet50/TN8/bs1_fp16_eager`: **`RH-01: FAIL`** (`idle = 73.97%`), **`RH-02: FAIL`** (`TC = 38.33%`, `layout = 24.78%`), **`RH-05: PASS`**.
  * Trên `bs1_fp16_cuda_graph+channels_last`: `RH-02` chuyển sang **`PASS`**; trên `bs1_fp16_compile`: `RH-02` **`PASS`** (`TC = 69.72%`, `layout = 0.0%`), riêng `RH-04` cảnh báo `WARN` do năng lượng lúc đo chỉ 10 vòng bị cộng dồn biên dịch (`67.27 J/ảnh`).
* **⑤ & ⑥ Trước $\rightarrow$ Sau tối ưu (`TN8` Colab T4, `validation_passed = True`)**:
  * `bs1_fp16_eager` (`9.374 ms`, `100.2 FPS`, `0.517 J/ảnh`) $\rightarrow$ `bs1_fp16_cuda_graph+channels_last` (**`3.013 ms`**, **`331.4 FPS`**, **`0.128 J/ảnh`**, **3.11×** nhanh hơn fp16 eager, **2.203×** so với fp32 eager, hòa vốn sau **5 lần gọi**, `7.79 FPS/W` — lựa chọn tốt nhất theo `c2_recommendations.md`).
  * `channels_last` trên `bs32_fp16`: `43.157 ms → 34.770 ms` (`742.5 → 917.5 FPS`), kernel `353 → 290`, layout `10.06% → 0.0%`.

---

## Ca B · YOLOv8n (Pipeline thực tế — Trong mô hình & Đường đi dữ liệu ngoài mô hình)

* **① Mức Model trên Colab T4 (`TN8`)**:
  * `bs1_fp32_eager`: P50 **`7.889 ms`** (`117.9 FPS`), `gpu_idle_pct = 45.10%`, `0.593 J/ảnh`.
  * `bs1_fp16_eager`: P50 **`13.285 ms`** (`69.5 FPS`), `gpu_idle_pct = 60.66%`, `0.588 J/ảnh`.
  * Sau tối ưu `bs1_fp16_cuda_graph+channels_last`: giảm xuống **`3.9785 ms`** (**`251.2 FPS`**, **`0.174 J/ảnh`**, **3.34×** nhanh hơn fp16 eager, **1.983×** so với fp32 eager, hòa vốn sau **4 lần gọi**, `validation_passed = True`).
* **② Mức Layer & Kernel (`T1.3`, `T1.6`)**:
  * Colab T4 `bs1_fp16_eager`: **`466` kernel/vòng**, `37.39%` Tensor Core, `19.71%` layout.
  * `channels_last` & `cuda_graph+channels_last`: xóa layout về `0.0%`, giảm kernel xuống `363` (`0.78×`); `compile`: giảm xuống `284` kernel (`0.61×`) nhưng layout vẫn còn `24.09%`.
* **③ Mức Đường đi dữ liệu 6 chặng trên `coco128` thật (`T3.2`, Colab T4)**:
  * **FP32 (`bs1_fp32_datapath/datapath_report.json`)**:
    * `cpu_baseline`: tổng trung vị **`32.42 ms`** (`preprocess` CPU `17.55 ms`, `decode` `4.40 ms`, `nms` `2.38 ms`, `h2d` `1.17 ms`, `model_forward` `8.40 ms`).
    * `pinned_async`: `32.11 ms` (`1.05×`, CI 95% `[-0.95, +1.63] ms` chứa `0` $\rightarrow$ không đủ ý nghĩa khi vẫn preprocess trên CPU).
    * `gpu_pipeline` (`uint8` H2D + preprocess GPU + `torchvision.ops.nms` GPU): giảm xuống **`12.31 ms`** (**`2.67×`**, tiết kiệm `20.11 ms`, CI 95% `[18.78, 21.26] ms`, 3/3 vòng đều nhanh hơn; `preprocess` giảm **90×** `17.55 → 0.195 ms`).
  * **FP16 (`bs1_fp16_datapath/datapath_report.json`)**: `34.77 ms → 14.15 ms` (**`2.51×`**, CI 95% `[19.32, 22.62] ms`).
  * **Kiểm khớp phát hiện**: `box_match_rate = 1.0` (FP32, `250/250` box) và `0.996` (FP16, `249/250` box, `mean_score_diff = 0.00067`).
* **④ Chẩn đoán tự động**: Trên `colab_t4/yolov8n/TN8/bs1_fp16_eager`, **`RH-01: FAIL`**, **`RH-02: WARN`**, **`RH-05: PASS`**.

---

## Ca C · BERT-base (Ca đối chứng — Đã bão hòa Tensor Core)

* **① Mức Model (`TN8`)**: `[CHỜ CHẠY LẠI BLOCK 3 + BS8 BERT SAU KHI VÁ datasets 4.x TRONG datasets.py]`
* **② Mức Layer & Kernel (`T1.3`, `T1.6` — Đã có đủ số cả T4 và RTX 4060)**:
  * **Colab T4**: `bs1_fp16_eager` có `189` kernel, **`83.22%` Tensor Core**, **`0.0%` layout**; `bs32_fp16_eager` đạt `83.61%` Tensor Core, `0.0%` layout. `torch.compile` cắt xuống `159` (`bs1`, TC `88.64%`) và `147` kernel (`bs32`, TC `89.62%`).
  * **RTX 4060**: `bs1_fp16_eager` đạt `88.13%` Tensor Core, `0.0%` layout; `compile` giảm kernel `153 → 123` (`92.79%` TC).
* **④ Chẩn đoán tự động**: `DiagnosticEngine` trả **`RH-02: PASS`** và **`RH-05: PASS`** ngay ở `eager` trên cả T4 lẫn RTX 4060 — chứng minh không báo động giả lên kiến trúc Transformer đã thân thiện với Tensor Core.
