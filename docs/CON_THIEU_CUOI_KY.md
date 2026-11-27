# Danh Mục Những Việc Còn Thiếu Để Chốt Cuối Kỳ (VisionProf)

> **Cập nhật theo trạng thái nhánh `feat/tv3-giai-doan-2` (`7172bda`)** và đối chiếu trực tiếp với [KE_HOACH_CUOI_KY.md](KE_HOACH_CUOI_KY.md).  
> Nhánh `main` (`b765100`) hiện chưa merge các nhánh tính năng; toàn bộ code + dữ liệu Colab T4 đã tích hợp nằm trên `feat/tv3-giai-doan-2`.

---

## 1. Phần thực nghiệm & dữ liệu còn thiếu (Ưu tiên cao)

### 1.1. Thiếu số liệu trên **RTX 4060 Laptop** (`T1.7` & `CH10`) — Máy Quân
Hiện `results/rtx4060_laptop/` **đã có** phần tầng Layer/Kernel của TV1 (`hw_calibration.json`, 46 cấu hình `variant_kernels.json`, 12 `roofline.csv`, `l2_partial_check.json`), nhưng **còn thiếu toàn bộ phần Model (`TN8`) và Giai đoạn (`TN6`, `TN7`)**:

- [ ] **Chạy ma trận `TN8` (TV2) trên RTX 4060 Laptop** (`0/52` `summary.json`):
  ```bash
  python scripts/run_tn8_matrix.py --device rtx4060_laptop --with-trace --skip-existing
  python scripts/run_tn8_ab.py --device rtx4060_laptop --cycles 3
  ```
- [ ] **Chạy lại phần TV3 (`T3.2`, `T3.3`) trên RTX 4060 Laptop** (`0` file `TN6`, `TN7`):
  ```bash
  python -m src.phase.datapath --device rtx4060_laptop --precision fp32
  python -m src.phase.datapath --device rtx4060_laptop --precision fp16
  python -m src.phase.tn6_optimizer --device rtx4060_laptop --model resnet50 --batch-size 32
  ```
- [ ] **Chạy lại `build_c2.py`** sau khi có `rtx4060_laptop` `TN8` để [c2_recommendations.md](../results/c2_recommendations.md) có đủ khuyến nghị cho cả **Colab T4** và **RTX 4060 Laptop**.

### 1.2. Các điểm cần rà lại ở dữ liệu **Colab T4** đã chạy (`50/52` complete + `2` unsupported)
Dữ liệu `results/colab_t4/` đã chạy đủ khung chính, nhưng còn 4 điểm kỹ thuật cần xử lý/giải thích rõ trước khi đưa vào báo cáo:

- [ ] **Bảng `C2` (`results/c2_recommendations.md`) hiện chỉ có `bs=1` (3 dòng), thiếu `bs=16/32`**:
  * *Nguyên nhân*: `31/50` lượt chạy T4 (gần hết nhóm `bs=16/32`) có `throttled: true` với `throttle_reasons: [0, 4]` (`4` = `SwPowerCap`, T4 chạm trần công suất 70 W khi tải nặng), nên `collect_valid_tn8_runs()` trong `src/model/recommendations.py` lọc bỏ toàn bộ batch lớn.
  * *Cần làm*: Nhóm thống nhất có giữ nguyên lọc hay tách riêng cờ `thermal_throttled` vs `SwPowerCap` (`reason == 4`) để bảng `C2` hiển thị được khuyến nghị cho cả `bs=32` (nơi `channels_last` giảm `43.16 → 34.77 ms` trên ResNet-50 và `70.01 → 59.11 ms` trên YOLOv8n).
- [ ] **Đo năng lượng `torch.compile` ở `bs=1` bị đội lên `45–189 J/sample`**:
  * *Nguyên nhân*: Trong `energy.json` của `bs1_*_compile`, `measure_energy()` chỉ chạy `10` iterations (`duration_s ≈ 22–60 s`) và vô tình gộp chi phí biên dịch/recompile vào phép đo năng lượng (`RH-04` đã tự động cảnh báo `WARN`).
  * *Cần làm*: Warmup ổn định graph trước `measure_energy()` ở biến thể `compile` hoặc chạy lại riêng 3 cấu hình `bs1_fp16_compile` / `bs1_fp32_compile` để số Jun/ảnh phản ánh đúng giai đoạn suy luận ổn định.
- [ ] **`9/50` cấu hình `TN8` T4 có `gpu_idle_pct: null` (`gpu_busy_ms_exceeds_clean_p50_ms`)**:
  * Do dao động VM Colab giữa lượt đo sạch (`p50_ms`) và lượt đo `torch.profiler` (`gpu_busy_ms`), đa số ở `cuda_graph` hoặc `yolov8n bs8/bs32`. Ghi rõ quy tắc không kẹp số (`no silent clamping`) hoặc chạy lại 9 cấu hình đó nếu muốn lấp đủ bảng.
- [ ] **Cập nhật `phases.csv` của `T3.2` (`yolov8n/TN7/bs1_*_datapath`)** *(tuỳ chọn)*:
  * Dữ liệu `datapath_report.json` (`2.67×` FP32, `2.51×` FP16) đã chuẩn; riêng cột `gpu_ms` và `overlap_ms` của `disk_read`/`decode` trong file `phases.csv` cũ chưa áp dụng cờ `track_gpu=False` vừa sửa sau đó (chạy lại với `--no-skip` nếu cần xuất hình từ `phases.csv`).

---

## 2. Báo cáo, Slide & Soát chéo (`Giai đoạn 4` — `C1`, `C2`, `C3`)

- [ ] **Hoàn thiện Báo cáo cuối kỳ chính thức** từ bản nháp [KHUNG_BAO_CAO_3_CA.md](tv3/KHUNG_BAO_CAO_3_CA.md):
  * Bổ sung bảng so sánh `TN8` trực tiếp **Colab T4 vs RTX 4060 Laptop** (`CH10`) ngay khi có số mục `1.1`.
  * Ghép bảng khuyến nghị vận hành `C2` hoàn chỉnh (theo độ trễ, FPS, Jun/ảnh, điểm hòa vốn).
  * Chụp/xuất hình từ Dashboard (`streamlit run src/dashboard/app.py` — đặc biệt trang **Roofline** và trang **9. Ca nghiên cứu**).
- [ ] **Dựng bộ Slide cuối kỳ theo 3 Ca nghiên cứu** (hiện `docs/DAN_Y_SLIDE.md` và `docs/tv3/BAO_CAO_TV3.md` vẫn là cấu trúc giữa kỳ):
  * Kể liền mạch Ca A (ResNet-50) $\rightarrow$ Ca B (YOLOv8n) $\rightarrow$ Ca C (BERT-base đối chứng), mỗi ca đi trọn vòng ① $\rightarrow$ ⑥ và có câu chuyển tiếp giữa TV2 $\rightarrow$ TV1 $\rightarrow$ TV3.
- [ ] **Soát chéo số liệu & trích dẫn (`C3` — Quân)**:
  * Kiểm tra lại toàn bộ số liệu trong báo cáo/slide khớp 100% với `results/`, và đọc bản gốc 5 bài báo ở mục 12 của [KE_HOACH_CUOI_KY.md](KE_HOACH_CUOI_KY.md) trước khi trích dẫn.
- [ ] **Tập dượt thuyết trình nhóm** (đóng gói demo Dashboard + luồng trình bày).

---

## 3. Hợp nhất Git & Kiểm thử (`Mục 11` của `KE_HOACH_CUOI_KY.md`)

- [ ] **Merge code về `main` qua Pull Request** (hiện `origin/main` vẫn ở `b765100`, code mới nhất nằm trên `feat/tv3-giai-doan-2`):
  * Có sự đồng thuận của cả nhóm cho các file dùng chung đã sửa (`src/core/types.py`, `src/core/constants.py`, `src/core/paths.py`, `scripts/run_tests.py`, `scripts/verify_rules.py`, `src/model/trace_idle.py`).
  * Mở PR để thành viên khác review trước khi merge vào `main`.
- [ ] **Chạy kiểm thử đầy đủ trên môi trường có đủ thư viện & GPU**:
  * Hiện trên máy Windows CPU-only: `python scripts/verify_rules.py` đạt `exit code 0` và `python -m pytest -q` đạt `192 passed, 5 skipped` (5 test GPU skip). Cần chạy lại full test trên máy có GPU CUDA (T4 / RTX 4060) và có cài đủ `plotly` / `streamlit` trước khi chốt release trên `main`.

---

## 4. Phần mở rộng (`➕` — Chỉ làm nếu còn thời gian sau khi xong lõi)

- [ ] `T1.8 ➕`: Đo Nsight Compute trên RTX 4060 cho top-5 kernel Ca A để vẽ mái L2 từ counter thật.
- [ ] `T1.9 ➕`: `TorchDispatchMode` bắt phép toán dạng hàm (`+`, `torch.cat`) để giảm `outside_layer_pct` xuống `< 2%`.
- [ ] `T2.8 ➕`: Thử nghiệm lượng tử hóa `INT8` trên Colab T4.
