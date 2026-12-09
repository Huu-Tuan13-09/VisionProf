"""Lấy dữ liệu ảnh thật cho slide: khung phát hiện YOLOv8n trên coco128, bản CPU và bản GPU (ca B, trang 20).

uv run python experiments/slide_cuoi_ky/anh_that.py   (GPU, < 1 phút; chạy qua dieuhanh chay-nang --nhe)
Dùng đúng đường chạy TN7 của Tuân (src/phase/datapath._run_one_sample), ghi docs/slide_cuoi_ky/anh/coco_khung.json:
mỗi ảnh có khung của cpu_baseline và gpu_pipeline (tọa độ trên ảnh 640×640 đã kéo giãn) và số khung khớp IoU ≥ 0,9.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.phase.datapath import _run_one_sample  # noqa: E402
from src.phase.yolo_stages import compare_detections, ensure_coco128_images, load_pretrained_yolov8n  # noqa: E402

PICK = ["000000000049", "000000000061", "000000000074", "000000000136", "000000000308", "000000000357", "000000000370"]
OUT = ROOT / "docs" / "slide_cuoi_ky" / "anh" / "coco_khung.json"


def main() -> None:
    imgs = {p.stem: p for p in ensure_coco128_images(ROOT / "data" / "coco128")}
    model = load_pretrained_yolov8n("rtx4060_laptop", "fp32")
    names = getattr(model, "names", None) or {}
    out = {"model": "yolov8n", "precision": "fp32", "size": 640, "names": {int(k): v for k, v in dict(names).items()}, "images": {}}
    for stem in PICK:
        p = imgs.get(stem)
        if p is None:
            continue
        cpu = _run_one_sample(model, p, "cuda", "fp32", "cpu_baseline")
        gpu = _run_one_sample(model, p, "cuda", "fp32", "gpu_pipeline")
        par = compare_detections([cpu], [gpu])
        out["images"][stem] = {"file": str(p.relative_to(ROOT)), "cpu_baseline": cpu, "gpu_pipeline": gpu, "parity": par}
        print(stem, len(cpu), len(gpu), {k: par[k] for k in par if not isinstance(par[k], list)})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", OUT)


if __name__ == "__main__":
    main()
