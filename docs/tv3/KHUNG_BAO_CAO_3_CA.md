# Báo Cáo & Khung Slide Cuối Kỳ theo 3 Ca Nghiên Cứu (`C1`)

> **Người dẫn**: TV3 (Phạm Hữu Tuân) · **Phối hợp**: TV1 (Võ Trần Anh Quân — tầng Kernel/Roofline & RTX 4060), TV2 (Trương Công Trí — tầng Model TN8 & bảng khuyến nghị `C2`).  
> **Câu hỏi trung tâm**: *Khi chạy suy luận trên GPU, phần cứng đang bị phí ở đâu, vì sao, và mỗi cách tối ưu lấy lại được bao nhiêu?*

---

## Cấu trúc kể chuyện vòng khép kín ① $\rightarrow$ ⑥

Mỗi ca nghiên cứu đi trọn 6 chặng, kết thúc mỗi mục bằng một câu chuyển sang mức kế tiếp:
1. **① Mức Model (TV2)**: Đo sạch độ trễ P50/P99, FPS, `gpu_idle_pct`, Jun/ảnh, `validation_passed`. *Câu chuyển $\rightarrow$ "Vì sao chậm / GPU ngồi chờ? Hãy soi xuống tầng kernel."*
2. **② Mức Layer & Kernel (TV1)**: Đặt lên Roofline đo thật (`hw_calibration.json`), tách % Tensor Core / layout / Winograd, giải thích layer vượt trần. *Câu chuyển $\rightarrow$ "Ngoài mô hình và trong vòng lặp huấn luyện/pipeline thì dữ liệu tốn ở đâu?"*
3. **③ Mức Giai đoạn & Đường đi dữ liệu (TV3)**: `PhaseTimer` hai đồng hồ (`cpu_ms`, `gpu_ms`, `overlap_ms`), 6 chặng đĩa $\rightarrow$ NMS, optimizer/AMP. *Câu chuyển $\rightarrow$ "Bộ luật chẩn đoán tự động có bắt đúng toàn bộ các điểm nghẽn này không?"*
4. **④ Luật chẩn đoán `RH-01…RH-05` (TV3)**: Tự động bật cảnh báo và trỏ thẳng tới thí nghiệm A/B chứng minh nó.
5. **⑤ & ⑥ Tối ưu $\rightarrow$ Đo lại cả 3 mức**: Bảng trước $\rightarrow$ sau kèm CI 95% bootstrap, điểm hòa vốn, và kiểm khớp đầu ra.

---

## Tổng quan trần đo thật 2 GPU (`T1.2` + `CH10`)

| GPU | FP32 GEMM (TFLOP/s) | TF32 GEMM (TFLOP/s) | FP16 Tensor Core (TFLOP/s) | L2 Cache (GB/s · dung lượng) | DRAM `copy_` (GB/s) |
|---|---:|---:|---:|---:|---:|
| **Colab T4** (Turing, `sm_75`) | **4.13** | — *(không có)* | **36.22** | **444.1** · 4 MB | **233.0** |
| **RTX 4060 Laptop** (Ada, `sm_89`) | **7.56** | **14.72** | **30.28** | **1301.8** · 32 MB | **169.4** |

---

## Ca A · ResNet-50 (Ca chính — Nghẽn gửi lệnh CPU, chuyển layout & Winograd)

* **① Mức Model (`TN8`, Colab T4)**:
  * `bs1_fp32_eager`: P50 = `6.636 ms` (`153.8 FPS`), `gpu_idle_pct = 42.32%`, `0.575 J/sample`.
  * `bs1_fp16_eager`: P50 = **`9.374 ms`** (`100.2 FPS`, **chậm hơn FP32 1.41×**), **`gpu_idle_pct = 73.97%`** (gần 3/4 thời gian GPU ngồi chờ CPU gửi lệnh), `0.517 J/sample`.
  * `bs32_fp16_eager`: P50 = `43.157 ms` (`742.5 FPS`), `gpu_idle_pct = 0.75%` (hết nghẽn gửi lệnh khi batch lớn).
* **② Mức Layer & Kernel (`T1.3`, `T1.5`, `T1.6`)**:
  * **Vì sao FP16 bs=1 dùng phần cứng kém ở `eager`?**
    * Trên **Colab T4**: `bs1_fp16_eager` phát tới `364` kernel/vòng, Tensor Core chỉ đạt **`38.33%`**, còn kernel chuyển layout NCHW $\leftrightarrow$ NHWC chiếm **`24.78%`**.
    * Trên **RTX 4060**: `bs1_fp16_eager` có `345` kernel, Tensor Core `48.08%`, layout **`22.24%`**.
  * **Xác nhận giả thuyết "layer vượt trần" bằng tên kernel thật (`T1.3` + `T1.5`)**:
    * Trên **Colab T4 (`bs32_fp32_eager`)**: `layer2.1.conv2` đạt **`211.5%`** trần GEMM đo thật (`4.13 TFLOP/s`), và kernel thật chứng minh **`47%` thời lượng là Winograd/FFT** (ít phép nhân hơn FLOP danh nghĩa của Conv thường). Các layer BN/ReLU vượt trần DRAM là do `l2_input_resident` (nằm trong L2 4 MB) hoặc `above_copy_roof` (trong mức 320 GB/s lý thuyết).
    * Trên **RTX 4060 (`bs32_fp32_eager`)**: 0% Winograd (cuDNN chọn TF32), thay vào đó `layer2.0.downsample.1` đạt `117.7%` (`199 GB/s` vs `169 GB/s`) do `l2_input_partial` trên L2 32 MB (`l2_partial_check.json`: nóng `198.1 GB/s` $\rightarrow$ xả L2 `167.4 GB/s`).
* **③ Mức Giai đoạn & Training TN6 bản 2 (`T3.1`, `T3.3` trên Colab T4, `bs=32`)**:
  * Baseline `adamw_default_fp32`: bước train `314.38 ms`, optimizer `21.83 ms`, Peak VRAM `3014.81 MB`.
  * `adamw_fused_fp32`: optimizer giảm xuống `4.60 ms` (**4.96×**), cả bước `303.24 ms` (`1.04×`).
  * **`adamw_fused_autocast`**: cả bước giảm xuống **`126.16 ms`** (**2.49×**, CI 95% `[185.37, 191.70] ms`), optimizer `5.58 ms` (**4.74×**), Peak VRAM giảm còn **`1753.25 MB`**. `PhaseTimer` hai đồng hồ đo được `overlap_ms` ~11–13 ms (`forward`) và ~20–24 ms (`backward`).
* **④ Chẩn đoán tự động (`DiagnosticEngine`)**:
  * Trên `colab_t4/resnet50/TN8/bs1_fp16_eager`: **`RH-01: FAIL`** (`gpu_idle_pct = 73.97%`), **`RH-02: FAIL`** (`tensor_core_pct = 38.33%`, `layout_pct = 24.78%`), **`RH-05: PASS`** (`roofline.csv` đã giải thích đủ Winograd & L2).
  * Sau tối ưu (`bs1_fp16_cuda_graph+channels_last`): `RH-02` tự chuyển **`PASS`** (layout `24.78% → 0.0%`, Tensor Core `38.33% → 53.58%`).
* **⑤ & ⑥ Trước $\rightarrow$ Sau tối ưu (Colab T4 `bs=1` FP16)**:
  * `channels_last`: P50 `8.795 ms`, bỏ sạch layout (`24.78% → 0%`), kernel `364 → 280`, nhưng GPU idle vẫn `72.16%`.
  * `cuda_graph`: giữ nguyên `364` kernel nhưng cắt chi phí gửi lệnh, P50 giảm xuống `3.978 ms` (`idle = 35.57%`).
  * **`cuda_graph+channels_last`**: P50 = **`3.013 ms`** (**331.4 FPS**, **2.20×** so với `fp32_eager`, **3.11×** so với `fp16_eager`), `0.128 J/sample` (**7.79 FPS/W**), điểm hòa vốn **`5` lần gọi**, `agreement = 100%`. Kiểm định A-B-A-B (`ab_rounds.csv`): `7.200 ms → 2.912 ms`, CI 95% **`[3.611, 6.848] ms`**.
  * `bs32` FP16: `channels_last` giảm P50 `43.157 ms → 34.770 ms` (`917.5 FPS`, `0.0715 J/sample`).

---

## Ca B · YOLOv8n (Pipeline thực tế — Trong mô hình & Đường đi dữ liệu ngoài mô hình)

* **① Mức Model (`TN8`, Colab T4)**:
  * `bs1_fp32_eager`: P50 = `7.889 ms` (`117.9 FPS`, `gpu_idle_pct = 45.10%`).
  * `bs1_fp16_eager`: P50 = **`13.285 ms`** (`69.5 FPS`), `gpu_idle_pct = 60.66%`.
  * **`bs1_fp16_cuda_graph+channels_last`**: P50 = **`3.978 ms`** (**251.2 FPS**, **1.98×** vs `fp32_eager`, **3.34×** vs `fp16_eager`), `0.174 J/sample`, điểm hòa vốn **`4` lần gọi**, `validation_passed = True`. Kiểm định A-B-A-B: `9.453 ms → 3.846 ms`, CI 95% **`[5.392, 8.984] ms`**.
  * `bs32` FP16: `eager` `70.007 ms` $\rightarrow$ `channels_last` **`59.109 ms`** (`542.6 FPS`).
* **② Mức Layer & Kernel (`T1.6`)**:
  * **Colab T4 (`bs1_fp16_eager`)**: `466` kernel, `37.39%` Tensor Core, **`19.71%`** layout. `channels_last` xóa layout về `0%` (`363` kernel); `compile` giảm số kernel còn `284` (`0.61×`) nhưng vẫn giữ `24.09%` layout. (Xu hướng giống hệt RTX 4060: `447 → 362` với `channels_last`, `compile` còn `16.43%` layout).
* **③ Mức Đường đi dữ liệu 6 chặng trên `coco128` thật (`T3.2`, Colab T4)**:
  * **FP32 (`bs1_fp32_datapath/datapath_report.json`)**:
    * `cpu_baseline`: tổng P50 **`32.42 ms`** (`preprocess` CPU **`17.55 ms`**, `decode` `4.40 ms`, `nms` `2.38 ms`, `h2d` `1.17 ms`, `model_forward` `8.40 ms`).
    * `pinned_async` riêng lẻ: `32.11 ms` (`1.05×`), CI 95% `[-0.95, +1.63] ms` **chứa 0** (`statistically_faster: false`).
    * **`gpu_pipeline`** (`uint8` H2D + GPU preprocess + GPU `torchvision.ops.nms`): giảm xuống **`12.31 ms`** (**2.67×**, tiết kiệm `20.11 ms`, CI 95% `[18.78, 21.26] ms`, 3/3 vòng nhanh hơn). Chặng `preprocess` giảm **`90×`** (`17.55 → 0.195 ms`), `h2d` giảm `4.8×` (`1.17 → 0.245 ms`), `nms` giảm `2.38 → 1.38 ms`.
  * **FP16 (`bs1_fp16_datapath/datapath_report.json`)**: `34.77 ms → 14.15 ms` (**2.51×**, CI 95% `[19.32, 22.62] ms`).
  * **Khớp đầu ra phát hiện**: `box_match_rate = 1.0` (`250/250` box FP32) và `0.996` (`249/250` box FP16, `mean_score_diff = 0.00067`).
* **④ Chẩn đoán tự động**: `colab_t4/yolov8n/TN8/bs1_fp16_eager` bật **`RH-01: FAIL`** (`60.66%` idle), **`RH-02: WARN`** (`37.39%` TC, `19.71%` layout), **`RH-05: PASS`**.

---

## Ca C · BERT-base (Ca đối chứng — Đã bão hòa Tensor Core)

* **① Mức Model (`TN8`, Colab T4)**:
  * `bs1_fp32_eager`: `10.899 ms` (`80.5 FPS`, `idle = 40.16%`).
  * `bs1_fp16_eager`: `9.938 ms` (`95.0 FPS`, `idle = 76.24%`).
  * **`bs1_fp16_cuda_graph`**: P50 = **`5.063 ms`** (`189.7 FPS`, **1.96×** vs `fp16_eager`, `0.186 J/sample`, `5.38 FPS/W`, `agreement = 100%`). A-B-A-B (`eager_vs_compile`): `8.851 ms → 5.159 ms`, CI `[3.151, 5.523] ms`.
  * **`bs16` FP16 (compute-bound, đối chứng)**: `eager` `23.337 ms` (`689.8 FPS`, `idle = 3.63%`) vs `compile` `24.083 ms` (`657.5 FPS`) $\rightarrow$ **khi đã bão hòa tính toán (`idle < 5%`), `torch.compile` không nhanh hơn `eager`**.
* **② Mức Layer & Kernel (`T1.6`)**:
  * **Colab T4 (`bs1_fp16_eager`)**: `189` kernel, **`83.22%`** Tensor Core, **`0.0%`** chuyển layout; `compile` giảm còn `159` kernel (`0.84×`, `88.64%` TC). (RTX 4060: `88.13%` TC, `0.0%` layout ở `bs1_fp16_eager`).
* **④ Chẩn đoán tự động**: `RH-02` đánh giá **`PASS`** ngay từ `eager` trên cả T4 và RTX 4060 (không cảnh báo giả về layout/Tensor Core), trong khi `RH-01` chỉ bật ở `bs=1` (`76.24%` idle) và tự về **`PASS`** ở `bs=16` (`3.63%` idle).

---

## Ghi chú kỹ thuật phát hiện từ số liệu thật (`TN8` Colab T4)

1. **`RH-04` bắt đúng sai lệch đo năng lượng của `torch.compile` ở `bs=1`**: các lượt `compile` `bs=1` ghi `energy_j_per_sample` vọt lên `45–189 J/sample` vì `measure_energy` chỉ chạy 10 vòng khi biên dịch còn ảnh hưởng, làm `duration_s ≈ 22–60 s` cho 10 mẫu (`RH-04` tự bật `WARN` cảnh báo `fps_per_watt < 1.0`).
2. **`throttled = True` ở `bs=16/32` do giới hạn công suất 70 W (`SwPowerCap`)**: `summary.json` ghi `throttle_reasons: [0, 4]` (bit `4` là `nvmlClocksThrottleReasonSwPowerCap` khi T4 chạm trần 70 W ở batch lớn), dẫn tới `build_c2.py` lọc bỏ các hàng `bs=32` / `bs=16` trong [c2_recommendations.md](../../results/c2_recommendations.md) (chỉ giữ `bs=1`). Cần ghi chú rõ điều này cạnh bảng `C2` khi trình bày.
