# Mức Layer (TV1) — đoạn README để ghép vào README tổng

## 🔬 Mức Layer: đo thời gian, bộ nhớ và hiệu suất từng layer

Gắn profiler vào bất kỳ mô hình PyTorch nào mà không sửa mã mô hình:

```python
from src.layer.plugin import LayerProfilerPlugin

profiler = LayerProfilerPlugin()
profiler.attach(model, device="cuda")               # hoặc "cpu"
with torch.no_grad():
    for i in range(50):
        profiler.start(i)
        model(x)
        profiler.stop()                              # chỉ ghi giữa start() và stop()
profiler.detach()
df = profiler.to_dataframe()                         # 1 dòng / layer / lần gọi / vòng đo
```

- **CPU:** đo bằng `time.perf_counter_ns()`. **GPU:** đo bằng CUDA event, chỉ đồng bộ 1 lần mỗi lần
  forward, có "lấp hàng đợi" để đo đúng thời gian GPU tính.
- Đo được module dùng chung (gọi nhiều lần trong 1 forward); đo `nn.MultiheadAttention` nguyên khối.
- Bộ nhớ: `activation_mb` = output của chính layer (không đếm trùng ReLU inplace / view);
  `process_rss_mb` = RAM của cả chương trình, để ở cột riêng.

### FLOPs và % hiệu suất (Roofline)

```python
from src.layer import add_efficiency, analyze_layers, detect_hardware

analysis = analyze_layers(model, x)                  # FLOPs, bytes, arithmetic intensity / layer / lần gọi
eff = add_efficiency(df, analysis, detect_hardware("cuda"), time_col="time_ms")
# → achieved_gflops, efficiency_pct, bound ("compute" / "memory") cho từng layer
```

Cách đếm byte (`bytes_total = bytes_in + bytes_out + bytes_params`, T1.1):

- **Mỗi lần gọi một dòng** (`call_index`). Module dùng chung gọi ở nhiều cỡ (ReLU của Bottleneck
  ResNet, SiLU dùng chung của YOLOv8) có byte và FLOPs riêng từng lần, ghép đúng với thời gian
  của lần đó. Trước đây lấy trung bình các lần gọi, nên lần gọi nhỏ bị gán byte của lần lớn.
- **In-place** (`access = "inplace"`): vẫn tính cả đọc lẫn ghi, vì kernel đọc rồi ghi đủ mọi phần
  tử, chỉ là ghi vào cùng chỗ. Khác với `activation_mb`, nơi in-place không tạo bộ nhớ mới.
- **View** (`access = "view"`, vd `nn.Flatten`): 0 byte, vì không có kernel nào chạy.
- **Embedding:** `bytes_params` chỉ tính số hàng được tra ra, không tính cả bảng từ vựng.

Layer nhỏ dạng elementwise (ReLU, GELU, SiLU) vẫn có thể vượt 100% trần DRAM, khi dữ liệu nằm
gọn trong L2 (T4: 4 MB) vì layer trước vừa ghi ra. Đó là cache hit có thật, không phải đếm sai;
T1.2 đo băng thông L2, T1.5 gắn nhãn lý do (mục dưới).

### Thời gian GPU bận (T1.4, cho cột `gpu_idle_pct` của TN8)

```python
from src.layer import gpu_busy_ms, gpu_busy_per_step, gpu_idle_pct

busy = gpu_busy_per_step("trace.json")   # {số step: ms} từ trace torch.profiler (export_chrome_trace)
gpu_idle_pct(busy[2], p50_ms)             # % GPU ngồi chờ; p50_ms lấy từ lượt đo sạch, không profiler
```

- Bận = **hợp** các khoảng kernel, kernel chạy chồng trên nhiều stream chỉ tính một lần.
- Mỗi step dùng khung `gpu_user_annotation` `ProfilerStep#N` (phía GPU), vì kernel chạy trễ hơn
  lúc CPU gửi lệnh. Profiler chỉ ghi kernel ở step `active` của `schedule`.

### Đo trần phần cứng thật (T1.2): `hw_calibration.json`

Roofline cần trần tính và trần băng thông **đo trên chính máy đó**, không chép từ trang quảng cáo.

```bash
python -m src.layer.hw_calibrate --device cuda            # GPU: tự đặt hw_id (colab_t4, rtx4060_laptop)
python -m src.layer.hw_calibrate --device cpu --hw-id colab_cpu
# → results/<hw_id>/hw_calibration.json (hoặc $VISIONPROF_RESULTS/<hw_id>/…); đã có file thì bỏ qua, --force để đo lại
```

Colab: sau bước clone ở mục dưới, chạy `!python -m src.layer.hw_calibrate --device cuda` (khoảng 2–3 phút trên T4).

| Đo gì | Cách đo |
| :--- | :--- |
| Trần tính FP32, TF32, FP16 | GEMM vuông 4096 (GPU) / 2048 (CPU); FP32 tắt TF32, TF32 bật (chỉ GPU từ Ampere, compute capability ≥ 8.0); GFLOP/s = 2n³ / P50 |
| Băng thông theo cỡ | `dst.copy_(src)` từ 256 KB tới 1 GB (bước ×√2), GB/s = 2 × cỡ / thời gian; cỡ nhỏ chạy bằng CUDA Graph để CPU không làm GPU chờ |
| Bậc L2 → DRAM | `l2_knee_bytes`: cỡ dữ liệu (src+dst) đầu tiên GB/s tụt dưới 75% đỉnh; `l2_cache_bytes_reported` là số máy báo |
| Sàn CUDA Event | cặp event rỗng và kernel 1 phần tử, đo khi GPU đang bận; `min_meaningful_us` = max(10 × P90 event rỗng, 2 × kernel nhỏ nhất) |
| Độ ổn định | cả bộ đo 3 lần; `spread_pct` = (max − min) / trung vị; `stable` khi mọi số chính < 5% |

Đọc lại để vẽ Roofline:

```python
from src.layer.hw_calibration_io import spec_from_calibration
spec = spec_from_calibration("results/rtx4060_laptop/hw_calibration.json")   # HardwareSpec(source="measured")
```

Mỗi lượt ghi thêm xung SM, xung bộ nhớ, nhiệt độ, cờ hạ xung (NVML) và `gpu_shared` (GPU bận > 5% khi
ta đang nghỉ, tức có chương trình khác dùng chung). `stable=false` hoặc `gpu_shared=true` thì đo lại.
Trên CPU, "L2" trong file là bậc cache cuối (LLC) đo được từ đường chép, không phải L2 của từng lõi.

Số đo RTX 4060 Laptop (WSL2, 26/11/2026, `results/rtx4060_laptop/`): FP16 ≈ 30 TFLOP/s, FP32 ≈ 6,3–7,2
TFLOP/s (dao động 6–11% giữa các lượt vì máy chạm trần công suất và nóng tới 80–84 °C), L2 ≈ 1,3 TB/s,
DRAM ≈ 169 GB/s. Khi chạy CUDA, bộ nhớ chỉ lên 6001 MHz (trần lý thuyết ở mức này là 192 GB/s, không
phải 256 GB/s ở 8001 MHz). Băng thông giữ ~1,47 TB/s tới 23 MB dữ liệu, còn ~730 GB/s ở 32 MB và 182 GB/s ở
46 MB, nên L2 dùng được gần 32 MB (số máy báo) hơn là 24 MB.

### Dùng như plugin trong script chạy chung

`scripts/run_experiment.py --profilers layer` đã gọi sẵn plugin theo hợp đồng chung:

```python
plugin = LayerProfilerPlugin()
plugin.attach(model, device)
for i in range(n_iter):
    plugin.start(i); model(x); plugin.stop()
plugin.save(out_dir)        # → layers.csv, layers_summary.csv, layer_meta.json
plugin.detach()
```

Mô hình không phải PyTorch (vd XGBoost) → plugin tự bỏ qua.

### Chạy thực nghiệm TN1, TN2

| Lệnh | Việc |
| :--- | :--- |
| `python experiments/tn1_layer_breakdown.py --device cpu` | TN1 trên laptop: phân rã thời gian theo layer, 7 mô hình |
| `python experiments/tn1_layer_breakdown.py --device cuda` | TN1 trên GPU (Colab T4) |
| `python experiments/tn1_layer_breakdown.py --analyze` | So sánh CPU–GPU → `results/analysis/TN1/<model>/report.md` |
| `python experiments/tn2_validate_profiler.py --device cpu\|cuda` | TN2: sai lệch so với `torch.profiler`, overhead, thời gian bỏ sót |
| `python experiments/tv1_figures.py` | Vẽ hình cho báo cáo → `docs/tv1/figures/` |
| `python experiments/demo_layer_profiler.py --model resnet50` | Demo nhanh: top-10 layer, tỷ trọng, FLOPs |
| `streamlit run src/dashboard/app.py` | Dashboard chung; tab "Layer" và "Roofline" là phần của TV1 |

Tuỳ chọn hay dùng: `--models resnet50 vit_b_16` (chỉ chạy vài mô hình), `--iters 50`, `--warmup 10`.
Đổi thư mục kết quả: đặt biến môi trường `VISIONPROF_RESULTS` (vd thư mục Google Drive khi chạy Colab).

### Chạy trên Google Colab

```python
from google.colab import drive; drive.mount('/content/drive')
import os; os.environ["VISIONPROF_RESULTS"] = "/content/drive/MyDrive/VisionProf/results"
!git clone https://github.com/Huu-Tuan13-09/VisionProf.git
%cd VisionProf
!pip install -q transformers ultralytics
!python experiments/tn1_layer_breakdown.py --device cuda
!python experiments/tn2_validate_profiler.py --device cuda
```

**Bộ TV1 trên T4, đúng thứ tự** (bước sau dùng kết quả bước trước). Nhánh chưa merge vào `main` thì clone
`-b feat/tv1-variant-kernels` (nhánh trên cùng, có đủ T1.2 → T1.6). Kết quả ghi thẳng lên Drive; Colab ngắt giữa
chừng thì mount lại, clone lại, chạy lại **đúng các ô dưới**: mỗi bước bỏ qua cấu hình đã có kết quả.

```python
!python -m src.layer.hw_calibrate --device cuda                              # T1.2 trần đo thật (~2–3 phút)
!python experiments/tv1_kernel_map.py --hw-id colab_t4 --min-event-ms 0.05   # T1.3 layer → kernel (~5 phút)
!python experiments/tv1_roofline.py --hw-id colab_t4                         # T1.5 roofline + lý do vượt trần
!python experiments/tv1_variant_kernels.py --hw-id colab_t4                  # T1.6 kernel trước → sau tối ưu
```

Xong thì tải thư mục `results/colab_t4/` trên Drive về máy (trace gốc `trace_kernels.json` không đưa lên git).

### Layer nào chạy kernel gì (T1.3)

```bash
python experiments/tv1_kernel_map.py                    # 3 ca × batch 1, 32 × FP32, FP16 (~6 phút trên RTX 4060)
python experiments/tv1_kernel_map.py --models resnet50 --batch-sizes 32 --precisions fp32   # chỉ ca Winograd
```

Cấu hình đã có `kernels.csv.gz` và `kernel_event_match` thì bỏ qua (Colab ngắt giữa chừng: chạy lại đúng lệnh);
`--force` để đo lại.

Mỗi cấu hình chạy 2 lượt riêng: LayerPlugin đo CUDA Event từng layer, rồi `torch.profiler` ghi kernel. Hook
mở `record_function("layer::<tên>#<lần gọi>")` quanh mỗi layer; kernel nào được phát lệnh (khớp qua
`correlation`) trong khoảng của layer nào thì thuộc layer đó. Kernel ngoài mọi layer (phép cộng shortcut
viết bằng hàm) có `layer_name` rỗng, phần này là `outside_layer_pct`.

Kết quả ở `results/{máy}/{model}/TN8/bs{B}_{prec}_eager/`:

| File | Nội dung |
| :--- | :--- |
| `kernels.csv.gz` | 1 dòng / kernel / vòng: `step, layer_name, call_index, kernel_name, group, start_us, dur_us, stream`. Nén cho nhẹ git; `pd.read_csv` đọc thẳng |
| `kernel_vs_event.csv` | 1 dòng / (layer, lần gọi): `event_ms` (trung vị CUDA Event), `kernel_ms` (trung vị tổng kernel), `ratio`, `match` (±10%) |
| `layer_meta.json` | `tensor_core_pct`, `layout_pct`, `group_pct`, `kernels_per_step`, `kernel_event_match`, `unclassified_kernels`, `env` |
| `trace_kernels.json` | trace gốc để soát tay bằng `chrome://tracing` hoặc Perfetto; không đưa lên git |

Nhóm kernel đọc từ tên (`src/layer/kernel_groups.py`, quy tắc nào khớp trước thì lấy):
`winograd` (Winograd, FFT) → `layout` (`nchwToNhwc`, transpose) → `tensor_core` (`tensorop`, `s1688`,
`h16816`, `xmma_*_tf32/f16`, flash attention) → `cuda_core_gemm` (`sgemm`, `scudnn`, `implicit_convolve`)
→ `elementwise` (activation, cộng, BN, pool, reduce) → `other`. Tên rơi vào `other` được liệt kê ở
`unclassified_kernels` để soát tay khi chạy trên GPU mới; trên RTX 4060 chỉ còn 2 hàm phụ của cuDNN
(`computeOffsetsKernel`, `kern_precompute_indices`, < 0,1% thời gian).

**Số RTX 4060 Laptop** (26/11, WSL2, torch 2.14.1+cu130; % là phần thời gian kernel mỗi vòng):

| Mô hình | Cấu hình | Kernel/vòng | Tensor Core | CUDA core GEMM | Đổi layout | Elementwise | Ngoài layer |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | bs1 FP32 | 216 | 51,9 | 13,2 | 17,9 | 16,9 | 2,3 |
| ResNet-50 | bs32 FP32 | 222 | 37,0 | 4,1 | 6,6 | 52,3 | 16,6 |
| ResNet-50 | bs1 FP16 | 345 | 47,7 | 1,5 | 22,5 | 28,2 | 1,8 |
| ResNet-50 | bs32 FP16 | 347 | 39,9 | 0,0 | 11,2 | 48,9 | 15,2 |
| YOLOv8n | bs1 FP32 | 290 | 47,0 | 6,5 | 8,8 | 25,6 | 4,5 |
| YOLOv8n | bs32 FP32 | 301 | 25,2 | 11,0 | 6,2 | 54,6 | 13,6 |
| YOLOv8n | bs1 FP16 | 447 | 42,8 | 6,4 | 15,4 | 35,4 | 4,1 |
| YOLOv8n | bs32 FP16 | 457 | 30,7 | 5,5 | 13,9 | 49,9 | 12,9 |
| BERT-base | bs1 FP32 | 177 | 0,0 | 95,0 | 0,0 | 5,0 | 7,7 |
| BERT-base | bs32 FP32 | 179 | 0,0 | 90,8 | 0,0 | 9,2 | 8,6 |
| BERT-base | bs1 FP16 | 153 | 89,5 | 0,7 | 0,0 | 9,8 | 7,2 |
| BERT-base | bs32 FP16 | 154 | 82,4 | 0,0 | 0,0 | 17,6 | 8,3 |

Điều đọc ra:

- **Conv "FP32" trên RTX 4060 chạy TF32 trên Tensor Core**: PyTorch mặc định `cudnn.allow_tf32=True`
  (còn `matmul.allow_tf32=False`, nên BERT FP32 không dùng Tensor Core). Vì vậy conv FP32 trên GPU
  Ampere/Ada vượt trần FP32 mà không cần Winograd; T1.5 phải dùng mái TF32 cho conv, không dùng mái FP32.
- **Không có kernel Winograd nào** trên RTX 4060. Conv 3×3 của ResNet-50 bs32 FP32 = 79% Tensor Core
  TF32 + 21% đổi layout NCHW → NHWC. Giả thuyết Winograd cho layer 114% của T4 **chưa kiểm**: T4 không có
  TF32 nên cuDNN chọn khác, cần trace T4 (lệnh Colab bên dưới).
- **Đổi layout chiếm 6–22% thời gian kernel** ở ResNet, YOLO (cuDNN đổi NCHW ↔ NHWC trước và sau mỗi
  conv); FP16 nhiều hơn FP32. Đây là phần `channels_last` (ca A, B) nhắm vào.

Khớp với CUDA Event (tiêu chí ±10%, chỉ xét lần gọi dài ≥ 0,25 ms, dưới đó Event chủ yếu đo phần tốn của
chính nó trên WSL):

- Batch 1: không layer nào ≥ 0,25 ms, nên không xét được trên laptop.
- Batch 32: mỗi vòng ra đúng cùng một bộ kernel cho mỗi layer (ánh xạ ổn định), nhưng tỉ lệ khớp trôi
  giữa 2 lần chạy (ResNet bs32 FP16: 81% rồi 26% thời gian), vì 3 nguồn nhiễu của máy, không phải lỗi gom:
  1. **Đồng hồ Linux trong WSL chạy nhanh ~9%** (đo 60 s: Windows 55,56 s, WSL 60,54 s; CUDA Event khớp
     Windows trong 0,5%). Trace để mốc thời gian theo đồng hồ CPU nên mọi `dur_us` dài thêm chừng ấy.
     `kernel_event_match.cpu_gpu_clock_ratio` ghi tỉ lệ đo được mỗi lượt, `clock_corrected_ge_min` là
     số khớp sau khi chia lại. `kernel_ms_per_step` trong bảng trên chưa chia.
  2. **Trần công suất laptop**: cùng một kernel `sgemm` của BERT FP32 lúc 0,65 ms, lúc 1,99 ms.
  3. **GPU dùng chung** với tiến trình khác (`other_gpu_processes`).
- Kết luận tiêu chí ±10% chấm trên **T4 Colab**. Lần chạy sạch nhất trên laptop (ResNet-50 bs32 FP32,
  chạy riêng): 95% lần gọi ≥ 0,25 ms khớp ±10%, tỉ lệ kernel/Event đều 1,066–1,10 ở mọi layer (đúng
  bằng lệch đồng hồ).

Chạy trên Colab T4: lệnh T1.3 trong bộ TV1 ở mục "Chạy trên Google Colab".

### Roofline đúng mái, lý do vượt trần (T1.5)

```bash
python experiments/tv1_roofline.py      # cần hw_calibration.json (T1.2); kernels.csv.gz (T1.3) có thì dùng làm bằng chứng
```

Cấu hình đã có `roofline.csv` thì bỏ qua; đổi quy tắc lý do hay đo lại trần thì chạy với `--force`.

Ghi `roofline.csv` (1 dòng / layer / lần gọi) và khối `roofline` trong `layer_meta.json`, cùng thư mục T1.3.
`LayerPlugin.save()` cũng ghi các cột này vào `layers_summary.csv` (khi đó chưa có bằng chứng kernel).

- **Trần lấy từ file đo thật**: `detect_hardware` đọc `results/<máy>/hw_calibration.json` trước, rồi mới tới số
  in sẵn. GPU không có cả hai thì trần để trống (NaN) và có cảnh báo, không mượn số T4 như trước.
- **Mỗi layer một mái** (cột `roof`, `peak_gflops`): FP16 → mái FP16 Tensor Core; conv FP32 trên GPU từ Ampere
  → mái **TF32** (cuDNN bật TF32 mặc định); Linear, attention FP32 → mái FP32 (matmul tắt TF32 mặc định).
- `flops_basis = nominal`: FLOP đếm theo công thức Conv thường, không theo số phép nhân kernel thật làm.
- Lần gọi vượt 100% có `over_roof_reason` + `reason_detail` (có số), lấy theo bằng chứng, quy tắc nào khớp trước thì lấy:

| Lý do | Bằng chứng |
| :--- | :--- |
| `winograd` | kernel Winograd/FFT trong lần gọi (T1.3): ít phép nhân hơn FLOP danh nghĩa |
| `tensor_core_tf32` | kernel Tensor Core mà layer đang xét theo mái FP32 |
| `above_gemm_roof` | nhanh hơn GEMM đo trần (bị trần công suất laptop ghìm sau vài giây), vẫn dưới đỉnh vật lý số SM × làn FP32 × 2 × xung |
| `l2_resident` | cả lần gọi (vào + ra + tham số) ≤ L2, tốc độ không quá băng thông L2 đo được |
| `l2_input_resident` | đầu vào ≤ L2 (layer trước vừa ghi ra), tốc độ không quá băng thông L2 |
| `above_copy_roof` | nhanh hơn mái DRAM đo bằng `copy_`, vẫn ≤ trần lý thuyết DRAM ở xung bộ nhớ lúc tải |
| `l2_input_partial` | đầu vào > L2 nhưng phần cuối (cỡ L2) layer trước vừa ghi còn trong L2; chỉ phần còn lại đọc từ DRAM, tốc độ ≤ mái `copy_` × byte ÷ (byte − L2) |
| `below_event_floor` | lần gọi ngắn hơn sàn CUDA Event của máy, % không đáng tin |
| `unexplained` | không có bằng chứng nào ở trên; giữ nguyên để soát, không giấu |

**Số RTX 4060 Laptop** (26/11 tối, chạy lại sau khi thêm `l2_input_partial`; trần đo lại có TF32: FP32 7,56, TF32 14,72, FP16 30,28 TFLOP/s; DRAM 169 GB/s
đo bằng `copy_`, 192 GB/s lý thuyết ở 6001 MHz; L2 32 MB, 1,30 TB/s; đỉnh FP32 vật lý 15,4 TFLOP/s):

| Mô hình | bs1 FP32 | bs32 FP32 | bs1 FP16 | bs32 FP16 |
| :--- | ---: | ---: | ---: | ---: |
| ResNet-50 (158 lần gọi) | 24 | 106 | 4 | 90 |
| YOLOv8n (187) | 40 | 108 | 13 | 107 |
| BERT-base (114) | 12 | 42 | 12 | 39 |

(số lần gọi vượt 100%; **mọi lần gọi đều có lý do, 0 `unexplained`**. Số lần vượt trần đổi vài đơn vị giữa các
lượt đo vì layer sát mái nhảy qua lại 100%: lượt trước ResNet bs32 FP32 108, BERT bs32 FP32 56.) Đọc ra:

- **Batch 1: mọi lần vượt trần là `l2_resident`**: dữ liệu mỗi layer vài MB, nằm gọn trong L2 32 MB.
- **Batch 32**: L2 vẫn giải thích phần lớn; phần còn lại là `l2_input_resident`, `above_copy_roof` và
  `l2_input_partial` (BN, ReLU, SiLU, GELU, Concat, vài conv 1×1: 169–287 GB/s).
- **BERT FP32: 3 Linear `above_gemm_roof`** (7,6–7,8 TFLOP/s so với GEMM đo trần 7,56, 0% Tensor Core): GEMM 4096
  đo trần chạy lâu nên chạm trần công suất; số này là trần **bền**, không phải trần vật lý. Lượt trước là 17 Linear
  ở 8,2 TFLOP/s: Linear ngắn chạy trước khi bộ hạ xung kịp ghìm, nên số này đổi theo nhiệt và công suất từng lượt.
- **`l2_input_partial` đã kiểm bằng thí nghiệm** (`python experiments/tv1_l2_partial_check.py`, ghi
  `results/rtx4060_laptop/l2_partial_check.json`): cặp conv 1×1 → BN giống hệt `layer2.0.downsample` của ResNet bs32
  FP32 (đầu vào 49 MB > L2 32 MB). BN chạy ngay sau conv: **198 GB/s**, khớp 199,3 GB/s trong `roofline.csv`; ghi
  128 MB xóa L2 giữa conv và BN: **167 GB/s**, đúng mái `copy_` 169. Lý do này còn gắn cho 2 Concat của YOLOv8n bs32
  (đầu vào 37,5 MB, 192–206 GB/s); hai ca Concat chưa kiểm riêng bằng thí nghiệm.
- **Mái DRAM giữ phép `copy_`** (169 GB/s, thấp hơn lý thuyết 12%). Đã thử đọc thuần (26/11): `amax` theo hàng đạt
  158–186 GB/s, `sum` 158–186, ghi thuần `fill_` 175–188, `copy_` 152–169 (256 MB, 3 lượt, GPU dùng chung với tiến
  trình khác nên dao động). Đọc thuần chỉ hơn `copy_` ~10% mà không giải thích được BN 199 GB/s; BN khi L2 đã xóa
  rơi đúng về mái `copy_`, nên `copy_` là mái đúng cho layer vừa đọc vừa ghi.
- Lần đo trần này `gpu_shared=true`: lượt 3 thấy GPU bận 8% ngay trước khi đo (xung đang nghỉ 300 MHz, nhiều khả năng
  là số dư của lượt chép trước); 3 lượt lệch nhau ≤ 1,64% nên không ảnh hưởng số.

### Kernel trước → sau tối ưu (T1.6)

```bash
python experiments/tv1_variant_kernels.py      # ma trận TN8 rút gọn: 46 cấu hình
python experiments/tv1_variant_kernels.py --models resnet50 --batch-sizes 1 --precisions fp16 --variants eager compile
```

Biến thể: ResNet-50, YOLOv8n chạy `eager`, `channels_last`, `cuda_graph`, `compile` (thêm `cuda_graph+channels_last`
ở FP16 bs1); BERT-base chạy `eager`, `cuda_graph`, `compile`. Mỗi biến thể khởi động ≥ 15 vòng và ≥ 3 giây (bs1 mà
khởi động ít thì xung còn thấp: lượt thử đầu `channels_last` chậm 2,6 lần chỉ vì vậy), rồi ghi 10 vòng bằng `torch.profiler`.

- **Chỉ phân nhóm theo kernel, không gán về layer**: CUDA Graph phát lại không chạy hook, `torch.compile` gộp nhiều
  layer vào một kernel Triton. Kernel Triton gộp (`triton_poi_`, `triton_red_`, `triton_per_`) xếp nhóm `elementwise`.
- Ghi vào thư mục T1.3 `results/<máy>/<model>/TN8/bs<B>_<prec>_<variant>/`: `variant_kernels.csv.gz` (1 dòng / kernel
  / vòng), `variant_kernels.json` (số kernel mỗi vòng, ms kernel mỗi vòng, % từng nhóm, top-10 kernel, xung SM và lý
  do hạ xung trước, sau khi ghi). Bảng gộp `results/<máy>/tv1_variant_kernels.csv`, cột `d_*` so với eager cùng cấu
  hình: số kernel và ms là tỉ lệ (0,36 = còn 36%), % nhóm là điểm %.
- Cấu hình đã có `variant_kernels.json` thì bỏ qua (Colab ngắt: chạy lại đúng lệnh); `--force` để đo lại.
- Biến thể dựng ngay trong script vì T2.2 (`benchmark.py` của Trí) chưa có. T2.2 merge thì chạy lại theo cách dựng
  của T2.2 để số kernel khớp đúng biến thể Trí đo độ trễ.
- Trace Kineto đôi khi hỏng khi đồng hồ WSL nhảy lùi (số âm dạng `-2614466.-165`, trace mất hết kernel):
  `kernel_trace` sửa chuỗi đó trước khi đọc, script ghi lại khi thiếu vòng (tối đa 3 lần).

**Số RTX 4060 Laptop** (26/11, 46 cấu hình, đủ 10 vòng mỗi cấu hình). Số kernel mỗi vòng, % thời gian kernel ở
Tensor Core / layout (chuyển NCHW ↔ NHWC):

| Cấu hình | eager | channels_last | cuda_graph | compile |
| :--- | :--- | :--- | :--- | :--- |
| ResNet-50 FP16 bs1 | 345 · TC 48% · layout 22% | 282 · 64% · 0% | 345 · 48% · 25% | **124** · 74% · 0% |
| ResNet-50 FP16 bs32 | 347 · 40% · 11% | 282 · 47% · 0% | 347 · 40% · 11% | **124** · 67% · 0% |
| ResNet-50 FP32 bs32 | 222 · 37% · 6% | 213 · 38% · 1% | 222 · 37% · 6% | 161 · 55% · 1% |
| YOLOv8n FP16 bs1 | 447 · 45% · 15% | 362 · 46% · 0% | 447 · 44% · 15% | 266 · 49% · 16% |
| YOLOv8n FP16 bs32 | 457 · 30% · 14% | 362 · 38% · 0% | 457 · 30% · 14% | 267 · 34% · 15% |
| BERT-base FP16 bs32 | 154 · 83% · 0% | — | 154 · 83% · 0% | 123 · 86% · 0% |

Đầy đủ 46 dòng trong `tv1_variant_kernels.csv`. Đọc ra:

- **CUDA Graph không đổi kernel nào** (tỉ lệ số kernel 1,00 ở cả 12 cấu hình): nó bỏ chi phí CPU phát lệnh, không bỏ
  việc GPU. Lợi của nó chỉ thấy ở độ trễ đầu-cuối (T2.2, TN8), không thấy ở bảng kernel.
- **`torch.compile` giảm số kernel nhiều nhất**: ResNet FP16 còn 0,36 lần (345 → 124), YOLOv8n FP16 0,58–0,60, BERT
  0,80–0,90. Inductor tự chọn channels_last cho conv của ResNet nên layout cũng về 0%; với YOLOv8n thì không (layout FP16 vẫn 15–16%).
- **`channels_last` ở FP16 xóa hẳn kernel chuyển layout** (ResNet bs1 22% → 0%, YOLOv8n 15% → 0%), bớt ~18% kernel.
- **`channels_last` ở FP32 chỉ chuyển chỗ chi phí**: kernel `nchwToNhwc` biến mất (layout 6% → 1%) nhưng cuDNN thêm
  36 kernel `convertTensor_kernel` mỗi vòng (làm tròn FP32 → TF32 cho Tensor Core, nằm ở nhóm `other`, 3,8 ms/vòng
  ở ResNet bs32). YOLOv8n FP32 còn tăng số kernel (1,10–1,12 lần).
- **ms kernel mỗi vòng chỉ để tham khảo, sai số tới ~±20%** trên laptop này: (1) xung SM giữa các lượt từ 1350 tới
  2520 MHz (cột `sm_clock_mhz`); (2) GPU dùng chung với tiến trình khác (`other_gpu_processes`): ResNet FP32 bs32
  `cuda_graph` cùng bộ kernel với eager mà các vòng nhảy 77 → 91 ms, mọi kernel cùng chậm; (3) trace lấy giờ theo
  đồng hồ CPU của WSL, nhanh ~9% so với GPU (T1.3), nên ms bị thổi lên đều (tỉ lệ giữa biến thể không đổi).
  Ở cấu hình cùng xung ≥ 2490 MHz: ResNet FP16 bs32 `compile` còn 0,51 lần, `channels_last` 0,80 lần. Số thời gian
  dùng trong báo cáo lấy từ CUDA Event của T2.2, không lấy từ bảng này.

### Kiểm thử

```bash
pytest tests/test_layer_profiler.py tests/test_layer_flops_roofline.py tests/test_layer_scientific_accuracy.py tests/test_layer_hw_calibrate.py tests/test_layer_roofline_t15.py \
       tests/test_layer_kernel_map.py tests/test_layer_variant_kernels.py -q
```

### Lưu ý

- Trên GPU, layer chỉ chạy vài µs (BatchNorm, ReLU ở batch 1) bị đo dư vì ngưỡng sàn của CUDA event
  (~6 µs trên T4, ~20 µs trên Windows/WDDM). Số liệu GPU nên lấy từ Linux (Colab). Trên RTX 4060 qua
  WSL2, T1.2 đo được cặp event rỗng P50 ≈ 2–6 µs nhưng P90 ≈ 25–30 µs, kernel 1 phần tử ≈ 15–25 µs,
  nên khoảng dưới ~250 µs (`min_meaningful_us`) có sai số trên 10%.
- Bật mức Layer làm mô hình chậm đi (CPU 5–11%, GPU ở batch 1: 109–166%) → **không** dùng nó để đo
  tổng thời gian; việc đó thuộc mức Model.
- Không truyền `attention_mask` cho BERT khi đo tốc độ nếu input không có padding: `transformers` sẽ
  đồng bộ CPU–GPU ngầm và làm sai số đo GPU.
