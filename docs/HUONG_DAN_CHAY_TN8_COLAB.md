# Hướng Dẫn Chạy TN8 Trên Google Colab T4 (An Toàn & Chuẩn Khoa Học)

> **Cảnh báo:** Tuyệt đối **KHÔNG** dùng `notebooks/colab_runner.ipynb` cũ (chứa `rm -rf results/`, `git checkout -f`, và hardcode token). Chỉ dùng các lệnh dưới đây trong notebook Colab mới.

## 1. Mount Google Drive & Cài Đặt Môi Trường

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/<ORG>/VisionProf.git /content/VisionProf
%cd /content/VisionProf
!git checkout <feature-branch>
!pip install -q -r requirements.txt ultralytics transformers datasets pyyaml pynvml
```

## 2. Stage 0 — Probe Khả Năng Thực Tế Của T4 (`capabilities.json`)

```bash
python3 scripts/probe_capabilities.py --probe-weights --output results/capabilities.json
```
Kiểm tra `results/capabilities.json`:
- Xác nhận `nvml.total_energy_mj.supported`
- Xác nhận `torch.torch_compile_no_cudagraphs.supported`
- Lấy `packages.bert_sst2_checkpoint.revision` (commit SHA) và điền vào `configs/tn8_matrix.yaml`.

## 3. Stage 2 — Vertical Slice ResNet-50 (Cổng Bắt Buộc)

```bash
python3 scripts/run_tn8.py \
  --model resnet50 --device colab_t4 --batch-size 1 --precision fp16 \
  --variant cuda_graph+channels_last --skip-existing \
  --drive-sync-dir /content/drive/MyDrive/VisionProf_TN8
```

Kiểm tra 11/11 tiêu chí (đủ 9 artifact trong `results/colab_t4/resnet50/TN8/bs1_fp16_cuda_graph+channels_last/`, `validation.json` đạt `agreement_pct >= 99.0`, `resources.csv` không có `0.0` giả, chạy lại với `--skip-existing` skip đúng).

## 4. Chạy Ma Trận 52 Cấu Hình Theo 4 Blocks

```bash
# Block 1: ResNet-50 (17 cấu hình)
python3 scripts/run_tn8_matrix.py --block 1 --device colab_t4 --skip-existing \
  --drive-sync-dir /content/drive/MyDrive/VisionProf_TN8

# Block 2: YOLOv8n (17 cấu hình)
python3 scripts/run_tn8_matrix.py --block 2 --device colab_t4 --skip-existing \
  --drive-sync-dir /content/drive/MyDrive/VisionProf_TN8

# Block 3: BERT-base (12 cấu hình)
python3 scripts/run_tn8_matrix.py --block 3 --device colab_t4 --skip-existing \
  --drive-sync-dir /content/drive/MyDrive/VisionProf_TN8

# Block 4: Batch 8 eager (6 cấu hình)
python3 scripts/run_tn8_matrix.py --block 4 --device colab_t4 --skip-existing \
  --drive-sync-dir /content/drive/MyDrive/VisionProf_TN8
```

## 5. Chạy Confirmatory A–B–A–B & Bảng Khuyến Nghị C2

```bash
python3 scripts/run_tn8_ab.py --device colab_t4 --cycles 3 \
  --drive-sync-dir /content/drive/MyDrive/VisionProf_TN8

python3 scripts/build_c2.py --results-dir results
```

> Lưu ý Git: Chỉ commit `results/**/TN8/*/{config,env,manifest,summary,energy,validation,complete}.json`, `benchmark.csv`, `resources.csv`, `ab_rounds.csv`, `results/c2_recommendations.*`. Không commit `*.pt`, `data/`, hay raw trace.
