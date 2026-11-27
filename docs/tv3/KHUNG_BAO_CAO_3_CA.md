# Khung Báo Cáo & Slide Cuối Kỳ theo 3 Ca Nghiên Cứu (`C1`)

> **Người dẫn**: TV3 (Phạm Hữu Tuân) · **Phối hợp**: TV1 (Võ Trần Anh Quân — tầng Kernel/Roofline & RTX 4060), TV2 (Trương Công Trí — tầng Model TN8 & bảng khuyến nghị `C2`).  
> **Câu hỏi trung tâm**: *Khi chạy suy luận trên GPU, phần cứng đang bị phí ở đâu, vì sao, và mỗi cách tối ưu lấy lại được bao nhiêu?*

---

## Cấu trúc kể chuyện vòng khép kín ① $\rightarrow$ ⑥

Mỗi ca nghiên cứu đi trọn 6 chặng, kết thúc mỗi mục bằng một câu chuyển sang mức kế tiếp:
1. **① Mức Model (TV2)**: Đo sạch độ trễ P50/P99, FPS, `gpu_idle_pct`, Jun/ảnh, `output_match`. *Câu chuyển $\rightarrow$ "Vì sao lại chậm / GPU ngồi chờ? Hãy soi xuống tầng kernel."*
2. **② Mức Layer & Kernel (TV1)**: Đặt lên Roofline đo thật (`hw_calibration.json`), tách % Tensor Core / layout / elementwise, giải thích layer vượt trần. *Câu chuyển $\rightarrow$ "Ngoài mô hình và trong vòng lặp huấn luyện/pipeline thì dữ liệu tốn ở đâu?"*
3. **③ Mức Giai đoạn & Đường đi dữ liệu (TV3)**: `PhaseTimer` hai đồng hồ (`cpu_ms`, `gpu_ms`, `overlap_ms`), 6 chặng đĩa $\rightarrow$ NMS, optimizer/AMP. *Câu chuyển $\rightarrow$ "Bộ luật chẩn đoán tự động có bắt đúng toàn bộ các điểm nghẽn này không?"*
4. **④ Luật chẩn đoán `RH-01…RH-05` (TV3)**: Tự động bật cảnh báo và trỏ thẳng tới thí nghiệm A/B tương ứng.
5. **⑤ & ⑥ Tối ưu $\rightarrow$ Đo lại cả 3 mức (TV2, TV1, TV3)**: Bảng trước $\rightarrow$ sau kèm CI 95% bootstrap, điểm hòa vốn, và kiểm khớp đầu ra.

---

## Ca A · ResNet-50 (Ca chính — Nghẽn gửi lệnh CPU & Kernel chuyển layout)

* **① Mức Model**:
  * *Colab T4 (số giữa kỳ)*: Batch 1 FP16 đo cả mô hình `6.88 ms` chậm hơn FP32 `5.96 ms`, dù GPU tính FP16 chỉ `3.35 ms` vs `5.68 ms` (khoảng một nửa thời gian GPU ngồi chờ).
  * *Colab T4 TN8 (`summary.json`)*: `[CHỜ SỐ COLAB T4 TỪ TV2 — chạy scripts/run_tn8_matrix.py --block 1]`
  * *RTX 4060 Laptop TN8*: `[CHỜ SỐ T2.2 TRÊN RTX 4060]`
* **② Mức Layer & Kernel (TV1 — Đã có đủ số RTX 4060 Laptop)**:
  * Trần đo thật RTX 4060 (`results/rtx4060_laptop/hw_calibration.json`): FP32 `7.56 TFLOP/s`, TF32 `14.72 TFLOP/s`, FP16 Tensor Core `30.28 TFLOP/s`; L2 `1301.8 GB/s` (32 MB), DRAM `copy_` `169.4 GB/s`.
  * **Lý do FP16 batch 1 dùng phần cứng kém ở `eager`**: Trên RTX 4060 (`tv1_variant_kernels.csv`), `bs1_fp16_eager` có `345` kernel/vòng, Tensor Core chỉ đạt `48.08%`, còn kernel chuyển layout NCHW $\leftrightarrow$ NHWC (`nchwToNhwcKernel`) ngốn tới **`22.24%`**!
  * **Giải thích layer "vượt trần"**: Trên `bs32_fp32_eager`, các layer như `layer2.0.downsample.1` đạt `117.7%` trần DRAM (`199 GB/s` vs `169 GB/s`) do phần lớn đầu vào `49 MB` còn nằm lại một phần trong `L2 32 MB` (`l2_input_partial`, được TV1 kiểm chứng thực nghiệm bằng L2 flush trong `l2_partial_check.json`: nóng `198.1 GB/s` $\rightarrow$ xả L2 `167.4 GB/s`).
  * *Colab T4 (`T1.2`–`T1.6`)*: `[CHỜ TV1 CHẠY RUNBOOK COLAB T4]`
* **③ Mức Giai đoạn & Training TN6 bản 2 (TV3 — Đã có đủ số Colab T4)**:
  * Trên `resnet50` batch 32 Colab T4 (`bs32_tn6_v2/tn6_v2_report.json`):
    * Baseline `adamw_default_fp32`: bước train `314.38 ms`, optimizer `21.83 ms`, Peak VRAM `3014.81 MB`.
    * `adamw_fused_fp32` giảm optimizer xuống `4.60 ms` (**4.96x**), nhưng cả bước chỉ giảm `1.04x` (`303.24 ms`) vì `forward+backward` chiếm >90%.
    * Kết hợp `autocast + adamw_fused`: cả bước giảm xuống `126.16 ms` (**2.49x**, CI 95% `[185.37, 191.70] ms`), optimizer `5.58 ms` (**4.74x**), Peak VRAM giảm còn `1753.25 MB`.
    * `PhaseTimer` hai đồng hồ ghi nhận phần CPU–GPU chạy chồng (`overlap_ms` ~11–13 ms ở `forward`, ~20–24 ms ở `backward`).
* **④ Chẩn đoán tự động (`DiagnosticEngine`)**:
  * Trên `rtx4060_laptop/resnet50/TN8/bs1_fp16_eager`: **`RH-02` tự bật `FAIL`** (`tensor_core_pct = 48.08%`, `layout_pct = 22.24%`, gợi ý `channels_last` + đối chiếu A/B TN8); **`RH-05` đạt `PASS`** nhờ `roofline.csv` đã gắn đủ nguyên nhân `l2_resident` / `l2_input_partial`.
  * Sau khi chuyển sang `bs1_fp16_channels_last` và `bs1_fp16_compile`: **`RH-02` tự chuyển sang `PASS`**.
* **⑤ & ⑥ Trước $\rightarrow$ Sau tối ưu**:
  * *Tầng Kernel (RTX 4060)*: `channels_last` bỏ sạch layout (`22.24% → 0%`, kernel `345 → 282`, Tensor Core `48.08% → 64.13%`); `torch.compile` giảm kernel còn `124` (`0.36x`), Tensor Core tăng lên **`74.21%`**, layout `0%`; `cuda_graph` giữ nguyên bộ kernel (`345`) vì chỉ cắt chi phí CPU phát lệnh.
  * *Tầng Model (`TN8` P50, FPS, J/ảnh, `validation_passed`)*: `[CHỜ SỐ TN8 CỦA TV2 & RTX 4060 CỦA TV1]`

---

## Ca B · YOLOv8n (Pipeline thực tế — Đường đi dữ liệu ngoài mô hình)

* **① Mức Model**: `[CHỜ SỐ TN8 COLAB T4 TỪ TV2]`
* **② Mức Layer & Kernel (TV1 — Đã có số RTX 4060 Laptop)**:
  * `bs1_fp16_eager` có `447` kernel (`44.72%` Tensor Core, `14.72%` layout). `channels_last` xóa layout về `0%`; `compile` giảm số kernel xuống `266` (`0.60x`), riêng YOLOv8n `compile` chưa tự xóa hết layout (`16.43%`).
* **③ Mức Đường đi dữ liệu 6 chặng trên `coco128` thật (TV3 — Đã có đủ số Colab T4)**:
  * **FP32 (`bs1_fp32_datapath/datapath_report.json`)**:
    * `cpu_baseline`: tổng trung vị **`32.42 ms`**, trong đó chặng ngoài mô hình chiếm đa số: `preprocess` CPU **`17.55 ms`**, `decode` `4.40 ms`, `nms_postprocess` `2.38 ms`, `h2d_transfer` `1.17 ms`, còn `model_forward` chỉ `8.40 ms`.
    * `pinned_async` (`pin_memory + non_blocking` riêng lẻ): trung vị `32.11 ms` (`1.05x`), CI 95% `[-0.95, +1.63] ms` **chứa 0** (`statistically_faster: false`) $\rightarrow$ chưa đáng kể khi CPU vẫn phải resize/normalize.
    * `gpu_pipeline` (đẩy `uint8` H2D + `preprocess` GPU + `torchvision.ops.nms` GPU): trung vị giảm xuống **`12.31 ms`** (**nhanh hơn `2.67x`**, tiết kiệm `20.11 ms`, CI 95% `[18.78, 21.26] ms`, 3/3 vòng xen kẽ đều nhanh hơn). Riêng `preprocess` giảm **`90x`** (`17.55 ms → 0.195 ms`), `h2d_transfer` giảm **`4.8x`** (`1.17 ms → 0.245 ms`), `nms_postprocess` giảm `2.38 ms → 1.38 ms`.
  * **FP16 (`bs1_fp16_datapath/datapath_report.json`)**: `34.77 ms → 14.15 ms` (**`2.51x`**, CI 95% `[19.32, 22.62] ms`).
  * **Kiểm khớp đầu ra**: `box_match_rate = 1.0` (`250/250` box ở FP32) và `0.996` (`249/250` box ở FP16, `mean_score_diff = 0.00067`).
* **④ Chẩn đoán tự động**: Trên `rtx4060_laptop/yolov8n/TN8/bs1_fp16_eager`, `RH-02` bật `WARN` (`tensor_core_pct = 44.72%`, `layout_pct = 14.72%`), `RH-05` `PASS`.
* **⑤ & ⑥ Trước $\rightarrow$ Sau**: Ghép thêm `TN8` (trong mô hình) của TV2 + `T3.2` (ngoài mô hình) của TV3 để ra bức tranh end-to-end đầy đủ.

---

## Ca C · BERT-base (Ca đối chứng — Đã bão hòa Tensor Core)

* **① Mức Model**: `[CHỜ SỐ TN8 COLAB T4 TỪ TV2]`
* **② Mức Layer & Kernel (TV1 — Đã có số RTX 4060 Laptop)**:
  * `bs1_fp16_eager` chỉ có `153` kernel, **`88.13%`** chạy trên Tensor Core, **`0.0%`** chuyển layout; `bs32_fp16_eager` đạt `83.25%` Tensor Core, `0.0%` layout.
  * `torch.compile` cắt giảm kernel `153 → 123` (`0.80x`) và nâng Tensor Core lên `92.79%` (bs1) / `85.97%` (bs32); `cuda_graph` giữ nguyên `153`/`154` kernel.
* **③–⑥ Chẩn đoán & Đối chứng**:
  * `DiagnosticEngine` đánh giá **`RH-02` là `PASS`** ngay từ `eager` (khác hẳn Ca A và Ca B!), chứng minh bộ luật không cảnh báo giả lên mô hình đã tối ưu layout sẵn.
  * Sau khi có `TN8` của TV2 sẽ đối chiếu xem ở `bs32` compute-bound thì `compile`/`cuda_graph` có vượt được chi phí biên dịch (`compile_s`) hay không.

---

## Danh mục kết quả còn thiếu để hoàn tất Chốt Cuối Kỳ (Cả nhóm)

1. **TV2 (Trí)** chạy trên Colab T4 theo [HUONG_DAN_CHAY_TN8_COLAB.md](../HUONG_DAN_CHAY_TN8_COLAB.md) và push:
   * `results/colab_t4/{resnet50,yolov8n,bert_base}/TN8/*` (`summary.json`, `validation.json`, `energy.json`, `resources.csv`, `ab_rounds.csv`)
   * `results/c2_recommendations.json` / `.csv` (bảng khuyến nghị `C2`)
2. **TV1 (Quân)** chạy lại bộ script trên Colab T4 (`README_TV1.md`) + `run_tn8` trên RTX 4060 (`T1.7`) và push:
   * `results/colab_t4/hw_calibration.json` & `results/colab_t4/*/TN8/{layer_meta.json,roofline.csv,variant_kernels.json}`
   * `results/rtx4060_laptop/*/TN8/*/summary.json` (từ `scripts/run_tn8_matrix.py --device rtx4060_laptop`) + `results/rtx4060_laptop/{yolov8n/TN7,resnet50/TN6}` (chạy `python -m src.phase.datapath --device rtx4060_laptop` & `python -m src.phase.tn6_optimizer --device rtx4060_laptop`)
3. **TV3 (Tuân)** ngay khi có đủ `summary.json` `TN8` T4 + RTX 4060:
   * Chạy lại kiểm chứng `RH-01` & `RH-04` trên toàn bộ `TN8`.
   * Điền số T4 vào khung Ca A/B/C ở trên và xuất slide hoàn chỉnh.
