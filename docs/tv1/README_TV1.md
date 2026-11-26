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

analysis = analyze_layers(model, x)                  # FLOPs, bytes, arithmetic intensity / layer
eff = add_efficiency(df, analysis, detect_hardware("cuda"), time_col="time_ms")
# → achieved_gflops, efficiency_pct, bound ("compute" / "memory") cho từng layer
```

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

Chạy trên Colab T4 (khoảng 5 phút):

```python
!python experiments/tv1_kernel_map.py --hw-id colab_t4 --min-event-ms 0.05
```

### Kiểm thử

```bash
pytest tests/test_layer_profiler.py tests/test_layer_flops_roofline.py tests/test_layer_scientific_accuracy.py -q   # 29 test (2 test GPU cần CUDA)
```

### Lưu ý

- Trên GPU, layer chỉ chạy vài µs (BatchNorm, ReLU ở batch 1) bị đo dư vì ngưỡng sàn của CUDA event
  (~6 µs trên T4, ~20 µs trên Windows/WDDM). Số liệu GPU nên lấy từ Linux (Colab).
- Bật mức Layer làm mô hình chậm đi (CPU 5–11%, GPU ở batch 1: 109–166%) → **không** dùng nó để đo
  tổng thời gian; việc đó thuộc mức Model.
- Không truyền `attention_mask` cho BERT khi đo tốc độ nếu input không có padding: `transformers` sẽ
  đồng bộ CPU–GPU ngầm và làm sai số đo GPU.
