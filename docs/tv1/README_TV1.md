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
T1.2 đo băng thông L2, T1.5 gắn nhãn lý do.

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
| Trần tính FP32, FP16 | GEMM vuông 4096 (GPU) / 2048 (CPU), FP32 tắt TF32; GFLOP/s = 2n³ / P50 |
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

### Kiểm thử

```bash
pytest tests/test_layer_profiler.py tests/test_layer_flops_roofline.py tests/test_layer_scientific_accuracy.py tests/test_layer_hw_calibrate.py -q   # 38 test (3 test GPU cần CUDA)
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
