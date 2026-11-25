# Đề Xuất Hướng Phát Triển Chuyên Sâu Về Phần Cứng — VisionProf

> **Mục tiêu tài liệu**: Định hướng nâng cấp **VisionProf** đi sâu vào tầng phần cứng & kiến trúc máy tính (**L3–L5**: GPU Kernel, Tensor Core, Memory Hierarchy, PCIe, Energy/Power, Compiler Fusion), đồng thời **khả thi 100%** trên tài nguyên hiện có của nhóm (**CPU máy chính + Google Colab 2 vCPU + GPU NVIDIA Tesla T4**).

---

## 1. Bối Cảnh Tài Nguyên & Ràng Buộc Kỹ Thuật Thực Tế

| Môi trường | Thông số đo thực tế (`env.json` / `hw_specs.py`) | Điểm mạnh khai thác được | Giới hạn cần né tránh |
| :--- | :--- | :--- | :--- |
| **`colab_t4`** | NVIDIA Tesla T4 (Turing `sm_75`), 40 SM, `14.56 GB` GDDR6 (`320 GB/s`), FP32 `8.1 TFLOP/s`, FP16 Tensor Core `65 TFLOP/s`, INT8 `130 TOP/s`, CUDA `13.0`, PyTorch `2.11.0` | Hỗ trợ `torch.profiler` (CUPTI trace), `pynvml`, `CUDAGraph`, `torch.compile` (Triton `sm_75`), `channels_last`, INT8 Tensor Core | Container VM khóa quyền đọc SM hardware counter (`ncu` lỗi `ERR_NVGPUCTRPERM`), không khóa được GPU clock (`-lgc`), **không có BF16/FP8 phần cứng** |
| **`colab_cpu`** | Intel Xeon `2.20 GHz`, 1 physical / 2 logical vCPU, `12.67 GB` RAM, Linux | Đo sạch chuẩn CPU, chạy được `torch.compile` CPU (`oneDNN`/OpenMP), kiểm chứng DataLoader worker contention | VM chia sẻ dễ nhiễu ("noisy neighbor"), thường bị hypervisor chặn `perf` PMU hardware counters |
| **`cpu_laptop`** | Máy chính của nhóm (x86 Windows / Apple Silicon ARM) | Đo được đối đầu kiến trúc ISA (**x86 AVX2/FMA vs ARM NEON**), thread scaling, phân tích `oneDNN` vs `QNNPACK` | Windows Inductor (`torch.compile`) thiếu Triton CUDA; không có GPU rời hoặc driver WDDM có ngưỡng sàn CUDA event ~21 µs |

---

## 2. Bốn Phát Hiện Phần Cứng Ẩn Ngay Trong Codebase & Dữ Liệu Hiện Tại

Khi đối chiếu mã nguồn với dữ liệu thật trong `results/colab_t4/`, có 4 vấn đề phần cứng giá trị cao có thể khai thác ngay:

1. **Định lượng được "CPU–GPU Launch Bubble" ngay từ dữ liệu TN3 & TN5**:
   - `DeferredCudaDispatcher` ([`src/layer/events.py`](../src/layer/events.py)) dùng `queue_prefill` (`torch.cuda._sleep`), nên `iteration_total_ms` trong `layer_meta.json` đo **thời gian GPU chạy nối đuôi liên tục (back-to-back)**, còn `p50_ms` trong `summary.json` (Pha 1 không prefill) đo **thời gian thực bị kìm bởi tốc độ CPU gửi lệnh**.
   - Đối chiếu số đo thật trên `colab_t4` (`batch = 1`):
     - **ResNet-50 FP32**: Clean P50 `5.96 ms` vs GPU back-to-back `5.67–5.72 ms` $\rightarrow$ Launch Bubble chỉ `~0.28 ms` (`~5%`).
     - **ResNet-50 FP16**: Clean P50 `6.88 ms` vs GPU back-to-back **`3.33–3.63 ms`** $\rightarrow$ **>50% (`~3.5 ms`) là thời gian GPU rảnh chờ CPU enqueue!**
     - **YOLOv8n FP16**: Clean P50 `9.76 ms` vs GPU back-to-back **`3.85–3.88 ms`** $\rightarrow$ **~60% (`~5.9 ms`) là Launch Bubble!**
   - $\rightarrow$ Bản thân nhân GPU của T4 ở FP16 chạy nhanh hơn FP32 tới **~1.6–1.7×**, nhưng Clean P50 bị chậm đi (`0.87×`, `0.77×`) vì CPU dispatch không kịp cấp kernel.

2. **Hiệu ứng L2 Cache & Thuật toán Winograd làm "vỡ trần" Roofline hiện tại**:
   - Trong `results/colab_t4/resnet50/TN4/bs32_fp32/layers_summary.csv`, `layer2.1.conv2` (`Conv2d 3×3, stride=1`) đạt **`9,234.8 GFLOP/s` (`114.01%` trần `8,100 GFLOP/s` FP32)**, trong khi `layer2.0.conv2` (`stride=2`, cùng `7.40 GFLOP`) chỉ đạt `3,778.9 GFLOP/s` (chậm hơn **2.44×**). Nguyên nhân: cuDNN chọn thuật toán **Winograd** (giảm số phép nhân thực tế) cho `3×3 stride=1` nhưng phải dùng **Implicit GEMM** cho `stride=2`.
   - `ReLU` (`inplace=True`) đạt `664.9 GB/s` (`207.8%` trần `320 GB/s` DRAM) vì [`src/layer/flops.py`](../src/layer/flops.py) vẫn cộng cả `bytes_in + bytes_out` (chưa lọc in-place như [`src/layer/memory.py`](../src/layer/memory.py)) và giả định 100% cold-miss từ DRAM, bỏ qua **L2 Cache 4 MB của T4**.

3. **Lỗi hiển thị Roofline FP16 & Hiện tượng đảo miền Bound trên Tensor Core**:
   - Hàm `make_roofline_chart()` trong [`src/dashboard/layer_charts.py`](../src/dashboard/layer_charts.py) đang lấy cứng `peak_gflops_fp32` (`8100.0`), và [`src/dashboard/tabs/tab_roofline.py`](../src/dashboard/tabs/tab_roofline.py) gọi `calculate_roofline_efficiency(..., precision="fp32")` kể cả khi xem lượt chạy FP16.
   - Thực tế khi bật FP16 Tensor Cores, điểm gãy (ridge point) của T4 tăng **8×** từ `25.3` lên **`203.1 FLOP/byte`** (`65,000 / 320`). Nhờ đó, lớp `Linear` (`mlp.0`) của `ViT-B/16` (`AI = 149.0 FLOP/byte`) bị **đảo từ `compute-bound` (ở FP32) sang `memory-bound` (ở FP16)**!

4. **Telemetry & Đồng bộ còn bỏ phí tín hiệu phần cứng**:
   - `ResourceSampler` ([`src/model/resources.py`](../src/model/resources.py)) mới lấy `gpu_util`, `vram_mb`, `power_w`; chưa lấy **xung nhịp SM/VRAM**, **bộ điều khiển bộ nhớ (`util.memory`)**, **nhiệt độ (°C)** và **lý do throttling**.
   - `PhaseTimer` ([`src/phase/timer.py`](../src/phase/timer.py)) gọi `torch.cuda.synchronize()` ở cả đầu và cuối mỗi phase, vô tình triệt tiêu khả năng đo **CPU–GPU Stream Overlap**.
   - `collect_env_metadata()` ([`src/model/env.py`](../src/model/env.py)) chưa lưu tập lệnh SIMD (`AVX2`, `FMA`, `NEON`), kích thước L1/L2/L3 cache và backend BLAS/kernel (`oneDNN`, `XNNPACK`).

---

## 3. Năm Hướng Phát Triển Sâu Về Phần Cứng (Khả Thi 100% & Ứng Dụng Thực Tế)

### Hướng 1 — Đâm xuyên L3–L4: Kernel Attribution & `TorchDispatchMode` *(TV1 · `src/layer/`)*
- **Vấn đề giải quyết**: Hook `nn.Module` chưa thấy 4–10% phép toán dạng hàm (`x + residual`, `torch.cat`, attention ops) và chưa biết layer gọi **CUDA kernel** nào bên dưới.
- **Giải pháp khả thi trên Colab T4**:
  1. **CUPTI/Kineto Kernel Classifier**: Dùng `torch.profiler` (`ProfilerActivity.CUDA`) kết hợp `torch.cuda.nvtx.range_push/pop` (chạy tách pha như TN2 để không làm bẩn số latency sạch) để ánh xạ từ `nn.Module` xuống từng nhóm kernel vật lý:
     - **Tensor Core (`turing_fp16_s884*`, `hmma`, `wmma`)** vs **CUDA Core (`sgemm`)** vs **Winograd (`winograd`)** vs **Layout/Cast Overhead (`nchwToNhwc`, `nhwcToNchw`, `elementwise`)**.
  2. Xuất metric mới **`tensor_core_pct`** (tỷ lệ % thời gian GPU thực sự chạy trên Tensor Core khi bật FP16) và **`layout_overhead_pct`**.
  3. Bổ sung tùy chọn **`TorchDispatchMode`** để bắt trọn 100% toán tử ATen (xóa phần *Unattributed Time*).
- **Ứng dụng thực tế**: Cho biết chính xác vì sao một lớp `Conv2d`/`Linear` không kích hoạt được Tensor Core (do sai memory layout NCHW hoặc kích thước channel không chia hết cho 8/16).

### Hướng 2 — Tự Hiệu Chuẩn Phần Cứng & Hierarchical Roofline *(TV1 · `src/layer/hw_specs.py`, `roofline.py`)*
- **Vấn đề giải quyết**: Thông số CPU laptop đang ước lượng thô (`cores * freq * 32`), DRAM traffic bị tính sai cho in-place/cache hit, Tab 4 chưa vẽ đúng trần FP16.
- **Giải pháp khả thi trên cả CPU & T4**:
  1. Tạo module **`src/layer/hw_calibrate.py`** (micro-benchmark ~120 dòng):
     - Đo trần **Compute thực tế** bằng GEMM lớn (`4096×4096`) cho FP32 (CPU + T4) và FP16 Tensor Core (T4).
     - Đo trần **Băng thông phân cấp bộ nhớ** bằng vector copy/triad với buffer tăng dần kích thước: vượt qua **L1/L2/L3 Cache** trên CPU, và phân tách **L2 Cache (`4 MB`)** vs **GDDR6 DRAM (`320 GB/s`)** trên Tesla T4.
  2. Nâng cấp `roofline.py` và Tab 4 ([`tab_roofline.py`](../src/dashboard/tabs/tab_roofline.py), [`layer_charts.py`](../src/dashboard/layer_charts.py)):
     - Vẽ **Hierarchical Roofline** có đủ 2 mái tính (`FP32` + `FP16 Tensor Core`) và 2–3 mái nhớ (`DRAM` + `L2 Cache`), tự đọc `precision` từ `layer_meta.json`.
     - Sửa `flops.py` loại bỏ `bytes_out` cho op in-place/view; gắn nhãn tự động các điểm vượt trần FP32 nhờ **Winograd / L2 Cache**.
- **Ứng dụng thực tế**: Cung cấp bản đồ hiệu suất phần cứng trung thực cho kỹ sư tối ưu; không còn cảnh báo giả "hiệu suất 207%".

### Hướng 3 — Thí Nghiệm Đối Chứng Tối Ưu Kiến Trúc Thực Thi (CUDA Graphs, NHWC, `torch.compile`, PCIe, GPU Pipeline) *(TV2 & TV3)*
- **Vấn đề giải quyết**: Hiện VisionProf chỉ "bắt bệnh" (đưa text recommendation), chưa chứng minh bằng thực nghiệm rằng áp dụng giải pháp phần cứng sẽ triệt tiêu điểm nghẽn đã chẩn đoán.
- **5 bài thí nghiệm đối chứng A/B chạy trực tiếp trên T4 & CPU**:
  1. **CUDA Graphs + `torch.channels_last` (NHWC) cho CNN FP16**: Đo trên ResNet-50, MobileNetV3, YOLOv8n (`batch=1`). Chứng minh xóa được `3.5–5.9 ms` **Launch Bubble** và bỏ kernel chuyển layout NCHW$\leftrightarrow$NHWC, **đảo ngược nghịch lý FP16 chậm hơn FP32 trên CNN**.
  2. **`torch.compile` (TorchInductor / Triton trên T4 & `oneDNN` trên Colab CPU)**: Đo số kernel giảm đi và vẽ **"Pre-Fusion vs Post-Fusion Roofline"** để chứng minh Operator Fusion giảm DRAM traffic nhờ giữ tensor trung gian trên SRAM/Registers.
  3. **Tối ưu phần cứng Training (mở rộng TN6)**: Đối chứng `AdamW(fused=False)` vs **`AdamW(fused=True)`** (gộp hàng trăm kernel cập nhật trọng số thành multi-tensor kernel, đánh trực tiếp vào `22.81 ms` optimizer của DistilBERT), kết hợp `torch.amp.autocast` và Activation Checkpointing (đo trade-off VRAM vs Compute).
  4. **Đo PCIe H2D/D2H & GPU Pipeline (mở rộng TN3 & TN7)**:
     - Thêm cờ `--include-h2d` trong [`src/model/benchmark.py`](../src/model/benchmark.py) để đo `Pageable` vs `pin_memory=True` + `non_blocking=True` + overlap trên `torch.cuda.Stream`.
     - Dựng biến thể **GPU Preprocess + `torchvision.ops.nms` trên GPU** cho YOLOv8n (TN7), hạ tỷ trọng ngoài mô hình từ `41.0%` xuống mức thấp nhất, và nâng cấp `PhaseTimer` dùng **CUDA Events** thay vì `synchronize()` tại biên phase.
  5. **CPU ISA & Thread Scaling (`cpu_laptop` vs `colab_cpu`)**: Mở rộng `env.py` ghi `ISA flags` (`AVX2`/`NEON`), cache L1/L2/L3, kernel backend (`torch.__config__.show()`); chạy quét `torch.set_num_threads(1, 2, 4, 8)` để lý giải tận gốc chênh lệch hiệu năng Depthwise Conv trên ARM vs x86.
- **Ứng dụng thực tế**: Biến VisionProf từ công cụ quan sát thụ động thành **bộ kiểm chứng tối ưu triển khai** cho kỹ sư MLOps.

### Hướng 4 — Telemetry Sâu, Hiệu Suất Năng Lượng (`Perf-per-Watt`) & Bộ Luật v3.0 *(TV2 & TV3)*
- **Giải pháp khả thi trên Colab T4**:
  1. **Mở rộng `ResourceSampler` ([`src/model/resources.py`](../src/model/resources.py)) qua NVML**: Thu thập thêm `gpu_mem_util_pct` (Memory Controller Util), `sm_clock_mhz`, `mem_clock_mhz`, `temp_c`, `throttle_reasons` (`nvmlDeviceGetCurrentClocksThrottleReasons`, fallback an toàn nếu VM ẩn chỉ số).
  2. **Chỉ số Green AI / Edge Deployment**: Tính **`energy_mj_per_sample`** và **`fps_per_watt`** từ `power_w` và `throughput_fps`. Phân tích bài toán đánh đổi công suất: ví dụ trên T4, Batch 1 $\rightarrow$ 32 làm `power_w` tăng (~40W $\rightarrow$ ~68W) nhưng **năng lượng tiêu tốn mỗi ảnh giảm nhiều lần**.
  3. **Mở rộng `DiagnosticEngine` lên 24 luật (thêm nhóm `RH-01..RH-05`)**:
     - `RH-01 (Launch-Bubble Bound)`: `(T_clean - T_gpu_back2back) / T_clean > 0.30` $\rightarrow$ gợi ý `CUDAGraph` / `torch.compile`.
     - `RH-02 (Tensor Core Under-utilization)`: Chạy FP16 nhưng `tensor_core_pct < 30%` hoặc CNN chậm hơn FP32 $\rightarrow$ gợi ý `channels_last`, padding channel bội 8, tăng batch.
     - `RH-03 (Clock / Power Throttling)`: Phát hiện cờ NVML Power Cap (`70W` trên T4) hoặc tụt `sm_clock_mhz > 10%` làm lệch benchmark.
     - `RH-04 (Energy Inefficiency)`: `FPS/Watt` thấp bất thường khi GPU idle power (~27W) chiếm phần lớn.
     - `RH-05 (Cache/Winograd Roofline Anomaly)`: Tự giải thích các layer có `efficiency_pct > 100%` thay vì báo lỗi giả.

### Hướng 5 — Turing INT8 Tensor Core (`130 TOP/s`) & Hardware Auto-Tuner *(TV2 & TV3 · Mở rộng nâng cao)*
- **Giải pháp khả thi trên T4 & CPU**:
  1. **Mở rộng TN5 sang INT8**: Khai thác nhân **`IMMA / DP4A` (`130 TOP/s`)** đặc trưng của Tesla T4 thông qua **ONNX Runtime (`CUDAExecutionProvider`/`TensorrtExecutionProvider`)** hoặc **`torchao` / `torch._int_mm`**, và trên CPU thông qua **`torch.ao.quantization`** (`FBGEMM`/`QNNPACK`). Khép kín chuỗi so sánh **FP32 $\rightarrow$ FP16 $\rightarrow$ INT8** (tránh BF16 và FP8 vì Turing `sm_75` không hỗ trợ phần cứng).
  2. **Single-Device Hardware Auto-Tuner**: Dựa trên hồ sơ `layers_summary.csv` + `summary.json` + `hw_calibrate`, xây dựng công cụ gợi ý bộ cấu hình tối ưu `(batch_size, precision, memory_format, num_workers, use_cuda_graph)` cực đại hóa **FPS hoặc FPS/Watt** dưới ràng buộc VRAM `14.56 GB` và ngưỡng SLA `P99`.

---

## 4. Các Hướng Chủ Động Loại Trừ (Không Khả Thi Với Tài Nguyên Hiện Có)

Để giữ tính trung thực khoa học và tránh sa lầy kỹ thuật khi bảo vệ đồ án, **không đưa các hạng mục sau vào phạm vi thực thi**:
1. **Nsight Compute (`ncu`) SM Hardware Counters & Linux `perf` PMU**: Trên Google Colab VM, quyền đọc performance counters bị khóa ở driver kernel (`ERR_NVGPUCTRPERM`) và hypervisor chặn PMU CPU. $\rightarrow$ *Thay bằng `torch.profiler` (CUPTI trace) + Micro-benchmark L2/DRAM.*
2. **Khóa xung nhịp GPU (`nvidia-smi -lgc`)**: Không có quyền bare-metal trên Colab. $\rightarrow$ *Thay bằng giám sát biến thiên xung nhịp + cờ throttle qua NVML và chạy xen kẽ A–B–A–B.*
3. **Dự đoán hiệu năng sang A100/L4/AMD ROCm (kiểu *Habitat*) hoặc Multi-GPU**: Thiếu thiết bị thật để kiểm chứng độ chính xác. $\rightarrow$ *Giới hạn Auto-Tuner & Cost Model trong phạm vi các máy có thật (`cpu_laptop`, `colab_cpu`, `colab_t4`).*

---

## 5. Bộ Câu Hỏi Nghiên Cứu Mở Rộng & Phân Công Cho Nhóm

### Câu hỏi nghiên cứu phần cứng mới (gợi ý nối tiếp CH1–CH6):
- **CH7 (TV1 — Tầng Kernel & Memory Hierarchy)**: *Khi chuyển sang FP16, bao nhiêu % thời gian GPU thực sự chạy trên Tensor Core vs bị nghẽn bởi chuyển layout/Launch Bubble; và mô hình Hierarchical Roofline (tính L2 Cache & Winograd) giải thích chính xác hơn Roofline phẳng thế nào?*
- **CH8 (TV2 — Tối ưu Kiến trúc Thực thi & Năng lượng)**: *Áp dụng `channels_last` + `CUDA Graphs` + `torch.compile` có đảo ngược được hiện tượng FP16 làm chậm CNN ở batch 1 không? Cấu hình nào tối ưu nhất theo chỉ số `FPS/Watt` trên Tesla T4?*
- **CH9 (TV3 — Phần cứng Pipeline & Training)**: *Chuyển tiền xử lý/NMS lên GPU (TN7) và bật `AdamW(fused=True)` + `autocast` (TN6) giúp giảm bao nhiêu % nút thắt cổ chai theo định luật Amdahl?*

### Lộ trình thực hiện ưu tiên (chia theo từng thành viên, tuân thủ file $\le 300$ dòng):

| Giai đoạn | 🟧 **TV1 (`src/layer/`)** | 🟦 **TV2 (`src/model/`, `src/zoo/`)** | 🟩 **TV3 (`src/phase/`, `src/analyzer/`, `dashboard/`)** |
| :--- | :--- | :--- | :--- |
| **Đợt 1 (Nền tảng — Ưu tiên cao)** | Sửa `bytes_total` in-place ở `flops.py`; viết `hw_calibrate.py` đo trần GEMM & L1/L2/DRAM; tích hợp Launch Bubble vào `layer_meta.json` | Mở rộng `ResourceSampler` (clocks, mem util, temp, throttle) + tính `mJ/sample`, `FPS/Watt`; bổ sung ISA/cache/BLAS vào `env.py` | Sửa Tab 4 vẽ đúng Roofline FP16 + đa mái; chuyển `PhaseTimer` sang CUDA Events; thêm nhóm luật `RH-01..RH-05` |
| **Đợt 2 (Thí nghiệm tối ưu phần cứng)** | Viết CUPTI Kernel Classifier (`torch.profiler` + NVTX) đo `% Tensor Core` & `TorchDispatchMode` | Chạy A/B trên T4: **CUDA Graphs + `channels_last`**, **`torch.compile`**, **PCIe `--include-h2d`**, và **CPU thread scaling** | Chạy A/B: **GPU Preprocess + GPU NMS** (TN7), **`AdamW(fused=True)` + `autocast`** (TN6); thêm Tab/biểu đồ Energy & Kernel trên Dashboard |
| **Đợt 3 (Mở rộng ăn điểm cao)** | So sánh Roofline trước vs sau `torch.compile` (Kernel Fusion) | Benchmark **INT8 (`130 TOP/s`)** qua ONNX Runtime/TensorRT trên T4 & `torch.ao.quantization` trên CPU | Xây dựng **Single-Device Auto-Tuner** đề xuất cấu hình tối ưu dưới ràng buộc VRAM & SLA `P99` |

---

## 6. Checklist Nghiệm Thu Kỹ Thuật

- [ ] Mọi module Python mới trong `src/` và `tests/` tuân thủ $\le 300$ dòng/file, 100% type hints, dùng `logging` (không `print()`), chạy `python scripts/verify_rules.py` đạt `exit code 0`.
- [ ] Mọi thực nghiệm A/B (Eager vs CUDA Graph, NCHW vs NHWC, CPU vs GPU NMS) chạy theo giao thức **xen kẽ A–B–A–B** và kiểm tra `throttle_reasons` từ NVML.
- [ ] Số liệu đo sạch (benchmark mức Model) tiếp tục tách biệt hoàn toàn khỏi lượt gắn hook `torch.profiler` / `LayerProfilerPlugin`.
- [ ] Không đưa nhận định sai kiến trúc phần cứng (ví dụ: không gán BF16/FP8 cho Turing T4, không gắn nhãn >100% hiệu suất mà không giải thích Winograd/L2 Cache).
