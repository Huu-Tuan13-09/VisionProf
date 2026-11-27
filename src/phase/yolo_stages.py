"""Stage helpers for Case B (YOLOv8n on real coco128 images, T3.2).

Breaks inference into 6 explicit stages:
disk_read -> decode -> preprocess -> h2d_transfer -> model_forward -> nms_postprocess
Supports CPU baseline, pinned+non_blocking H2D, and GPU preprocess+NMS variants,
plus bounding-box consistency verification against CPU baseline.
"""

import io
import logging
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

COCO128_URL = "https://ultralytics.com/assets/coco128.zip"
DEFAULT_DATA_CACHE = Path.home() / ".cache" / "visionprof"


def resolve_torch_device(device: str) -> str:
    """Map canonical VisionProf device name to PyTorch device string."""
    lower = device.lower()
    if "cuda" in lower or "t4" in lower or "rtx" in lower:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
    return "cpu"


def ensure_coco128_images(data_dir: Optional[Path] = None, max_images: int = 128) -> List[Path]:
    """Return sorted real image paths from coco128, downloading once to cache if needed."""
    root = Path(data_dir) if data_dir is not None else (DEFAULT_DATA_CACHE / "coco128")
    img_dir = root / "images" / "train2017"
    if not img_dir.exists():
        img_dir = root
    imgs = sorted(
        list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.jpeg")) + list(img_dir.glob("*.png"))
    )
    if imgs:
        return imgs[:max_images]

    if data_dir is not None and data_dir.exists():
        raise FileNotFoundError(f"No images found inside custom data_dir: {data_dir}")

    zip_path = DEFAULT_DATA_CACHE / "coco128.zip"
    DEFAULT_DATA_CACHE.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading coco128 dataset to %s ...", DEFAULT_DATA_CACHE)
    urllib.request.urlretrieve(COCO128_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DEFAULT_DATA_CACHE)

    img_dir = DEFAULT_DATA_CACHE / "coco128" / "images" / "train2017"
    imgs = sorted(img_dir.glob("*.jpg"))
    if not imgs:
        raise RuntimeError(f"Failed to locate images after extracting {zip_path}")
    return imgs[:max_images]


def load_pretrained_yolov8n(device: str, precision: str = "fp32") -> Any:
    """Load pretrained Ultralytics YOLOv8n model (falling back cleanly if offline)."""
    import torch
    torch_dev = resolve_torch_device(device)
    weights_dir = DEFAULT_DATA_CACHE / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = weights_dir / "yolov8n.pt"
    try:
        from ultralytics import YOLO
        yolo = YOLO(str(weights_path))
        model = yolo.model.to(torch_dev)
    except Exception as exc:
        logger.warning("Ultralytics pretrained load failed (%s); using fallback adapter.", exc)
        from src.zoo import get_model_adapter
        model = get_model_adapter("yolov8n").load(device=device, precision=precision)
    if precision == "fp16" and torch_dev == "cuda":
        model = model.half()
    model.eval()
    return model


def stage_disk_read(path: Path) -> bytes:
    """Stage 1: read raw compressed image bytes from disk."""
    return path.read_bytes()


def stage_decode_image(raw_bytes: bytes) -> Any:
    """Stage 2: decode compressed image bytes into uint8 CHW CPU tensor."""
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
    # Copy to contiguous CHW uint8 tensor on CPU
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()


def stage_preprocess_cpu(chw_uint8: Any, precision: str = "fp32", size: int = 640) -> Any:
    """Stage 3a: resize & normalize on CPU, returning float NCHW CPU tensor."""
    import torch
    import torch.nn.functional as F

    tensor = chw_uint8.unsqueeze(0).to(dtype=torch.float32) / 255.0
    resized = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)
    if precision == "fp16":
        return resized.half()
    return resized


def stage_preprocess_gpu(gpu_uint8: Any, precision: str = "fp32", size: int = 640) -> Any:
    """Stage 3b: resize & normalize directly on GPU from transferred uint8 tensor."""
    import torch
    import torch.nn.functional as F

    dtype = torch.float16 if precision == "fp16" and gpu_uint8.is_cuda else torch.float32
    tensor = gpu_uint8.unsqueeze(0).to(dtype=dtype) / 255.0
    return F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)


def stage_h2d_transfer(
    cpu_tensor: Any, torch_device: str, pin_memory: bool = False, non_blocking: bool = False
) -> Any:
    """Stage 4: copy tensor from host RAM to target device (blocking or pinned async)."""
    if torch_device != "cuda":
        return cpu_tensor
    src = cpu_tensor.pin_memory() if (pin_memory and not cpu_tensor.is_pinned()) else cpu_tensor
    return src.to(torch_device, non_blocking=non_blocking)


def stage_nms_postprocess(
    model_output: Any,
    use_gpu_nms: bool = False,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
) -> List[Dict[str, Any]]:
    """Stage 6: decode YOLO boxes and apply torchvision.ops.nms on CPU or GPU."""
    import torch
    from torchvision.ops import nms

    preds = model_output[0] if isinstance(model_output, (list, tuple)) else model_output
    if not isinstance(preds, torch.Tensor) or preds.ndim < 3:
        return []
    if not use_gpu_nms and preds.is_cuda:
        preds = preds.detach().cpu()

    # Ultralytics YOLOv8 output: (B, 4 + num_classes, N) -> transpose to (N, 4 + C) for batch 0
    det = preds[0].transpose(0, 1).float()
    if det.shape[1] <= 4:
        return []

    boxes_xywh = det[:, :4]
    class_scores, class_ids = det[:, 4:].max(dim=1)
    keep_mask = class_scores >= conf_thresh
    if not bool(keep_mask.any()):
        return []

    boxes_xywh = boxes_xywh[keep_mask]
    scores = class_scores[keep_mask]
    cls_ids = class_ids[keep_mask]

    cx, cy, w, h = boxes_xywh.unbind(dim=1)
    boxes_xyxy = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=1)

    # Class-aware offset NMS (standard ultralytics trick)
    max_wh = 7680.0
    offsets = cls_ids.to(boxes_xyxy.dtype) * max_wh
    keep_idx = nms(boxes_xyxy + offsets[:, None], scores, iou_thresh)[:300]

    final_boxes = boxes_xyxy[keep_idx].detach().cpu().tolist()
    final_scores = scores[keep_idx].detach().cpu().tolist()
    final_cls = cls_ids[keep_idx].detach().cpu().tolist()
    return [
        {"box": [round(float(c), 2) for c in b], "score": round(float(s), 4), "class_id": int(c_id)}
        for b, s, c_id in zip(final_boxes, final_scores, final_cls)
    ]


def _box_iou(a: List[float], b: List[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compare_detections(
    ref_dets: List[List[Dict[str, Any]]],
    cand_dets: List[List[Dict[str, Any]]],
    iou_match_thresh: float = 0.90,
) -> Dict[str, Any]:
    """Compare detection outputs between CPU baseline and optimized GPU pipeline."""
    total_ref = sum(len(x) for x in ref_dets)
    total_cand = sum(len(x) for x in cand_dets)
    matched = 0
    score_diffs: List[float] = []

    for ref_img, cand_img in zip(ref_dets, cand_dets):
        for r in ref_img:
            best_iou = 0.0
            best_score_diff = 0.0
            for c in cand_img:
                if c["class_id"] != r["class_id"]:
                    continue
                iou = _box_iou(r["box"], c["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_score_diff = abs(r["score"] - c["score"])
            if best_iou >= iou_match_thresh:
                matched += 1
                score_diffs.append(best_score_diff)

    recall = (matched / total_ref) if total_ref > 0 else 1.0
    mean_score_diff = (sum(score_diffs) / len(score_diffs)) if score_diffs else 0.0
    return {
        "num_images": len(ref_dets),
        "ref_total_boxes": total_ref,
        "cand_total_boxes": total_cand,
        "matched_boxes": matched,
        "box_match_rate": round(recall, 4),
        "mean_score_diff": round(mean_score_diff, 5),
        "iou_threshold": iou_match_thresh,
    }
