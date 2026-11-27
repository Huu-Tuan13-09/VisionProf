# Kế hoạch triển khai TV3 (Phạm Hữu Tuân)

> **Căn cứ**: [KE_HOACH_CUOI_KY.md](../KE_HOACH_CUOI_KY.md) · **Câu hỏi phụ trách**: CH9 + dẫn báo cáo C1  
> **Phạm vi code**: `src/phase/`, `src/analyzer/`, `src/dashboard/`, `results/*/*/TN6/`, `results/*/*/TN7/`  
> **Nguyên tắc làm việc**: Mọi việc tự chủ làm hết ở **Giai đoạn 1** (dùng dữ liệu thật của riêng TV3 và dữ liệu mẫu khớp hợp đồng mục 7) để không bị đứng chờ **TV1 (Quân)** và **TV2 (Trí)**; sang **Giai đoạn 2** chỉ việc cắm số liệu thật để kiểm chứng, hoàn thiện Dashboard và ghép báo cáo 3 ca.

---

## Tổng quan phân chia 2 giai đoạn

```mermaid
flowchart TB
    subgraph G1["GIAI ĐOẠN 1 · TV3 tự chủ làm ngay (không đợi TV1, TV2)"]
        G11["1.1 · Chốt hợp đồng & Bootstrap CI<br/>(types.py PR riêng, ab_testing.py)"]
        G12["1.2 · T3.1: PhaseTimer hai đồng hồ<br/>(cpu_ms, gpu_ms, overlap_ms)"]
        G13["1.3 · T3.2: Đường đi dữ liệu Ca B<br/>(YOLOv8n + coco128, trước & sau)"]
        G14["1.4 · T3.3: TN6 bản 2<br/>(AdamW thường/foreach/fused ± autocast)"]
        G15["1.5 · T3.4 & T3.5 khung: Luật RH-01..05<br/>+ sửa Roofline + khung trang Ca nghiên cứu"]
        G11 --> G12 --> G13
        G11 --> G14
        G11 --> G15
    end

    subgraph G2["GIAI ĐOẠN 2 · Đợi kết quả từ TV1 & TV2"]
        G21["2.1 · Kiểm chứng RH-01..05 trên TN8 & kernels<br/>(Đợi: T1.2, T1.3, T1.5, T2.4–T2.6)"]
        G22["2.2 · Hoàn thiện Dashboard 2 GPU & 3 Ca<br/>(Đợi: T1.6, T1.7, TN8 đủ 2 GPU)"]
        G23["2.3 · C1: Báo cáo & Slide kể theo 3 ca<br/>(Đợi: C2 của Trí, C3 soát số của Quân)"]
        G21 --> G22 --> G23
    end

    G1 --> G2
```

---

## GIAI ĐOẠN 1 · Việc TV3 tự chủ làm được ngay (Không phải đợi TV1, TV2)

> Điều kiện khởi động duy nhất: Nhóm thống nhất nhanh tên trường hợp đồng dữ liệu ở Mục 7 của [KE_HOACH_CUOI_KY.md](../KE_HOACH_CUOI_KY.md) trong Giai đoạn 0.

### Giai đoạn 1.1 · Chốt schema `phases.csv` & Bổ sung Bootstrap CI (`ab_testing.py`)
* **Mục tiêu**: Chuẩn hoá hợp đồng dữ liệu đầu ra của TV3 và công cụ kiểm định A/B dùng chung cho cả TN6, TN7, TN8.
* **Việc cần làm**:
  1. Mở một **PR nhỏ riêng** (theo mục 11.3) cập nhật `PhaseRecord` trong `src/core/types.py` để hỗ trợ thêm 3 trường: `cpu_ms`, `gpu_ms`, `overlap_ms` (giữ tương thích ngược với `time_ms`).
  2. Nâng cấp `src/analyzer/ab_testing.py` (hiện mới có Mann-Whitney U và Cliff's delta): thêm hàm tính **trung vị chênh lệch kèm khoảng tin cậy 95% bootstrap** đúng giao thức mục 6.3 (`A-B-A-B` xen kẽ $\ge 3$ vòng; chỉ kết luận nhanh hơn khi CI 95% không chứa `0`).
  3. Viết unit test cho `ab_testing.py` trong `tests/`.
* **Đạt khi**: PR schema được nhóm duyệt; hàm bootstrap CI chạy ổn định và pass test.

### Giai đoạn 1.2 · `T3.1`: `PhaseTimer` hai đồng hồ CPU & GPU (`src/phase/`)
* **Mục tiêu**: Tách được thời gian CPU bận, GPU chạy kernel và phần CPU–GPU chạy chồng lên nhau.
* **Việc cần làm**:
  1. Cập nhật `src/phase/timer.py` và `src/phase/plugin.py`:
     * Giữ chế độ cũ có `torch.cuda.synchronize()` làm chế độ đối chứng.
     * Thêm chế độ đo song song hai đồng hồ: CPU (`cpu_ms` bằng `time.perf_counter()`), GPU (`gpu_ms` bằng CUDA Events), và phần chạy chồng (`overlap_ms`), ghi đủ các cột mới ra `phases.csv`.
  2. Viết unit test trong `tests/` kiểm tra tổng thời gian vòng giữa chế độ mới và cũ khớp nhau $\pm 5\%$.
  3. Kiểm chứng nhanh trên Colab T4 để chắc chắn `overlap_ms` đo hợp lý khi GPU chạy bất đồng bộ.
* **Đạt khi**: `phases.csv` có đủ `cpu_ms`, `gpu_ms`, `overlap_ms`; độ lệch tổng thời gian $\le 5\%$ so với chế độ sync cũ.

### Giai đoạn 1.3 · `T3.2`: Đường đi dữ liệu Ca B — YOLOv8n trên `coco128` (Cả trước & sau tối ưu)
* **Lý do tự làm ngay được**: Ca B dùng trực tiếp trọng số Ultralytics YOLOv8n và tập ảnh thật `coco128`, không phụ thuộc `TN8` của TV2 hay kernel map của TV1.
* **Việc cần làm**:
  1. Mở rộng pipeline đo ở `src/phase/` (tham chiếu `scripts/run_tn7_pipeline.py`, tách helper vào `src/phase/` để mỗi file $\le 300$ dòng) đo tách đủ **6 chặng**:
     `đọc đĩa → giải mã → tiền xử lý → chép sang GPU → mô hình → NMS`.
  2. Chạy trên Colab T4 (kèm cờ `--device`, tự skip cấu hình đã có kết quả, ghi ngay về Google Drive):
     * **Baseline**: Bộ nhớ thường, copy blocking, tiền xử lý & NMS trên CPU.
     * **Tối ưu A/B 1**: Bộ nhớ thường vs `pin_memory=True` + `non_blocking=True` (chặng RAM $\rightarrow$ PCIe $\rightarrow$ VRAM).
     * **Tối ưu A/B 2**: Tiền xử lý & NMS trên CPU vs trên GPU (`torchvision.ops.nms`).
  3. Kiểm tra **tính đúng đầu ra**: kết quả phát hiện (bounding boxes / mAP trên `coco128`) của bản GPU khớp với bản CPU.
* **Đạt khi**: Có bảng `%` từng chặng trước $\rightarrow$ sau (đối chiếu với mốc 41% ngoài mô hình ở giữa kỳ), có khoảng tin cậy 95% bootstrap, lưu sạch vào `results/colab_t4/yolov8n/TN7/`.

### Giai đoạn 1.4 · `T3.3`: TN6 bản 2 — Optimizer & Mixed Precision
* **Lý do tự làm ngay được**: Thí nghiệm training độc lập với `TN8` suy luận.
* **Việc cần làm**:
  1. Mở rộng phần đo training (tham chiếu `scripts/run_tn6_training.py`), chạy trên Colab T4 (hỗ trợ `--device` để Quân chạy lại trên RTX 4060):
     * So sánh 3 biến thể optimizer: `AdamW` thường vs `AdamW(foreach=True)` vs `AdamW(fused=True)`.
     * Mỗi biến thể chạy ở cả 2 chế độ: **có** và **không có** `torch.amp.autocast`.
  2. Áp dụng kiểm định A/B bootstrap 95% cho thời gian optimizer và tổng thời gian mỗi bước train.
* **Đạt khi**: Có bảng trước $\rightarrow$ sau kèm CI 95% trong `results/colab_t4/*/TN6/`.

### Giai đoạn 1.5 · Code trước `T3.4` (`RH-01…RH-05`) & Khung `T3.5` (Dùng dữ liệu mẫu)
* **Mục tiêu**: Không đợi `TN8` mới viết luật; khi TV2/TV1 có số liệu thật chỉ việc chạy kiểm chứng.
* **Việc cần làm**:
  1. Viết 5 luật phần cứng mới trong `src/analyzer/rules/` và nối vào `DiagnosticEngine` (`src/analyzer/engine.py`):
     * `RH-01`: Nghẽn do gửi lệnh CPU (`gpu_idle_pct` cao) $\rightarrow$ gợi ý `CUDA Graphs` / `torch.compile`.
     * `RH-02`: Tensor Core dùng ít (`tensor_core_pct` thấp, `layout_pct` cao) $\rightarrow$ gợi ý `channels_last` / FP16 phù hợp.
     * `RH-03`: GPU bị hạ xung / throttle (`throttled == True` hoặc tụt `sm_clock_mhz_p50`).
     * `RH-04`: Năng lượng kém (`energy_j_per_sample` cao / `fps_per_watt` thấp).
     * `RH-05`: Layer "vượt trần" (`efficiency_pct > 100%`) $\rightarrow$ gắn lý do thật từ `hw_calibration.json` & `kernels.csv` (Winograd, FLOP danh nghĩa, L2 residency).
     * Mỗi gợi ý phải **trỏ tới tên thí nghiệm A/B chứng minh nó**.
  2. Viết unit test trong `tests/`: mỗi luật có ít nhất **1 ca bật đúng** và **1 ca không bật** dùng dữ liệu mẫu khớp schema mục 7.
  3. Sửa `make_roofline_chart` trong `src/dashboard/layer_charts.py` (dòng 71 hiện đang lấy cứng `peak_gflops_fp32` / `320.0`) sang chọn trần đo thật từ `hw_calibration.json` đúng theo `precision` (FP32 hoặc FP16 Tensor Core).
  4. Dựng khung trang **"Ca nghiên cứu"** trong `src/dashboard/tabs/` và gắn vào `src/dashboard/app.py` (chạy thử trước với dữ liệu fixture/Ca B).

---

## GIAI ĐOẠN 2 · Các việc đợi kết quả từ TV1 (Quân) và TV2 (Trí)

> Mỗi bước dưới đây chỉ bắt đầu khi nhận đủ đầu vào tương ứng từ TV1 và TV2.

### Giai đoạn 2.1 · Kiểm chứng bộ luật `RH-01…RH-05` trên số liệu thật `TN8` (`T3.4` hoàn tất)
* **Đang đợi từ TV1**:
  * `hw_calibration.json` của Colab T4 và RTX 4060 (`T1.2`).
  * `kernels.csv` và `layer_meta.json` (`tensor_core_pct`, `layout_pct`) của 3 ca + lời giải thích layer 114% (`T1.3`, `T1.5`).
* **Đang đợi từ TV2**:
  * Kết quả ma trận `TN8` (`results/{device}/{model}/TN8/{config}_{variant}/summary.json` có đủ `gpu_idle_pct`, `compile_s`, `energy_j_per_sample`, `fps_per_watt`, `sm_clock_mhz_p50`, `throttled`, `output_match`, cùng bảng A/B của `T2.4`–`T2.6`).
* **Việc TV3 thực hiện ngay khi có đủ**:
  1. Chạy `DiagnosticEngine` trên toàn bộ `results/*/TN8/` và `results/*/TN7/`.
  2. Đối chiếu chéo: trên mọi cấu hình `TN8`, **luật gợi ý cách tối ưu nào thì cách đó phải thực sự nhanh hơn theo kết quả kiểm định A/B của TV2**.
  3. Hiệu chỉnh ngưỡng (nếu có cảnh báo sai hoặc bỏ sót) và bổ sung test hồi quy với số liệu thật.

### Giai đoạn 2.2 · Hoàn thiện Dashboard đa GPU & 3 Ca nghiên cứu (`T3.5` hoàn tất)
* **Đang đợi từ TV1**:
  * Toàn bộ thư mục `results/rtx4060_laptop/` (TV1 chạy lại script `TN8`, `TN6`, `TN7` trên RTX 4060 cho `T1.7` / CH10).
  * Bảng kernel trước $\rightarrow$ sau (`T1.6`) cho 3 ca ở các biến thể `channels_last`, `compile`, `cuda_graph`.
* **Đang đợi từ TV2**:
  * Đủ dữ liệu 3 ca trên `colab_t4` kèm bảng điểm hòa vốn và kiểm tra đầu ra (`T2.6`).
* **Việc TV3 thực hiện ngay khi có đủ**:
  1. Kiểm thử trang **Roofline** trên cả Colab T4 và RTX 4060 ở cả FP32 và FP16; hiển thị rõ chú thích cho các layer vượt trần danh nghĩa.
  2. Nối dữ liệu thật của **Ca A (ResNet-50)**, **Ca B (YOLOv8n)**, **Ca C (BERT-base)** vào trang **"Ca nghiên cứu"**: chọn 1 ca là xem trọn vòng ① $\rightarrow$ ⑥ (Model $\rightarrow$ Layer/Kernel $\rightarrow$ Giai đoạn/Đường đi dữ liệu $\rightarrow$ Chẩn đoán `RH` $\rightarrow$ Bảng trước/sau A/B + `output_match`).

### Giai đoạn 2.3 · Tổng hợp Báo cáo & Slide kể theo 3 ca (`C1` phối hợp `C2`, `C3`)
* **Đang đợi từ cả nhóm**:
  * Bảng **khuyến nghị vận hành** cuối bài (`C2` của Trí: cấu hình tốt nhất theo độ trễ, ảnh/giây, Jun/ảnh, kèm điểm hòa vốn).
  * Kết quả **soát chéo số liệu** cả bài (`C3` của Quân) và phân tích so sánh kiến trúc Turing T4 vs Ada RTX 4060 (CH10).
* **Việc TV3 thực hiện**:
  1. Dẫn viết báo cáo cuối kỳ và dựng slide trình bày theo **3 ca nghiên cứu** (A $\rightarrow$ B $\rightarrow$ C), mỗi ca đi hết vòng ① $\rightarrow$ ⑥ và có câu chuyển nối từ mức này sang mức kế tiếp (TV2 $\rightarrow$ TV1 $\rightarrow$ TV3).
  2. Chụp/xuất hình từ Dashboard thật đưa vào báo cáo và slide; tổ chức chạy thử phần thuyết trình cùng nhóm.

---

## Checklist quy tắc Git & Chất lượng trước mỗi PR của TV3

* [ ] Tạo nhánh từ `main` mới nhất: `<loại>/tv3-<việc>` (ví dụ `feat/tv3-dual-clock-timer`, `feat/tv3-rh-rules`). Không push thẳng lên `main`.
* [ ] Chỉ sửa file trong phạm vi TV3 (`src/phase/`, `src/analyzer/`, `src/dashboard/`, `results/*/*/TN6/`, `results/*/*/TN7/`). Nếu đụng `src/core/` hoặc `scripts/`, báo nhóm và tách PR riêng.
* [ ] Mỗi file Python $\le 300$ dòng, 100% type hints cho hàm public, dùng `logging` (không `print()` trong `src/phase/` và `src/analyzer/`).
* [ ] Rebase và kiểm tra sạch trước khi mở PR:
  ```bash
  git fetch origin && git rebase origin/main
  python3 scripts/run_tests.py
  python3 scripts/verify_rules.py
  ```
