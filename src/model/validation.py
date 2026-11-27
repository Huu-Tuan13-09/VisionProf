"""Output equivalence validation against original eager FP32 baseline."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Tuple

from src.model.metrics import calculate_cosine_similarity, primary_output_tensor
from src.model.tn8_schema import ValidationResult
from src.zoo.datasets import DatasetBundle

logger = logging.getLogger(__name__)


def _collate_chunk(
    items: List[Any], target_bs: int, device: str, precision: str, channels_last: bool
) -> Tuple[Any, int]:
    """Collate a list of samples into a fixed-size batch (padding tail if needed)."""
    import torch

    actual_n = len(items)
    padded = items + [items[-1]] * max(0, target_bs - actual_n)
    first = padded[0]
    if isinstance(first, dict):
        batch = {
            k: torch.stack([it[k] for it in padded], dim=0).to(device=device)
            for k in first.keys()
        }
        return batch, actual_n

    t = torch.stack(padded, dim=0).to(device=device)
    if precision == "fp16" and t.is_floating_point():
        t = t.half()
    if channels_last and t.ndim == 4:
        t = t.to(memory_format=torch.channels_last)
    return t, actual_n


def _extract_logits(output: Any) -> Any:
    if hasattr(output, "logits"):
        return output.logits
    return primary_output_tensor(output)


def _validate_classification(
    baseline_fp32: Any,
    variant_fn: Callable[[Any], Any],
    bundle: DatasetBundle,
    batch_size: int,
    device: str,
    precision: str,
    channels_last: bool,
    agreement_min_pct: float = 99.0,
    max_drop_pp: float = 0.5,
) -> ValidationResult:
    import torch

    agree = 0
    base_correct = 0
    var_correct = 0
    cosines: List[float] = []
    total = len(bundle.inputs)

    with torch.inference_mode():
        for start in range(0, total, batch_size):
            chunk_x = bundle.inputs[start : start + batch_size]
            chunk_y = bundle.targets[start : start + batch_size]
            b_inp, actual_n = _collate_chunk(chunk_x, batch_size, device, "fp32", False)
            v_inp, _ = _collate_chunk(chunk_x, batch_size, device, precision, channels_last)

            b_logits = _extract_logits(
                baseline_fp32(**b_inp) if isinstance(b_inp, dict) else baseline_fp32(b_inp)
            ).float()[:actual_n]
            v_logits = _extract_logits(variant_fn(v_inp)).float()[:actual_n]

            b_preds = torch.argmax(b_logits, dim=-1).tolist()
            v_preds = torch.argmax(v_logits, dim=-1).tolist()
            for bp, vp, yt in zip(b_preds, v_preds, chunk_y):
                if bp == vp:
                    agree += 1
                if bp == int(yt):
                    base_correct += 1
                if vp == int(yt):
                    var_correct += 1
            cosines.append(calculate_cosine_similarity(b_logits.cpu(), v_logits.cpu()))

    agreement_pct = 100.0 * agree / max(total, 1)
    base_acc = 100.0 * base_correct / max(total, 1)
    var_acc = 100.0 * var_correct / max(total, 1)
    drop_pp = base_acc - var_acc
    passed = (agreement_pct >= agreement_min_pct) and (drop_pp <= max_drop_pp)

    return ValidationResult(
        passed=passed,
        metric_name="top1_accuracy_pct",
        dataset_name=bundle.dataset_name,
        sample_count=total,
        sample_list_hash=bundle.sample_list_hash,
        baseline_score=round(base_acc, 4),
        variant_score=round(var_acc, 4),
        score_drop=round(drop_pp, 4),
        agreement_pct=round(agreement_pct, 4),
        cosine_similarity=round(sum(cosines) / max(len(cosines), 1), 6),
    )


def _yolo_nms_boxes(
    raw_preds: Any, meta: Dict[str, Any], conf_thres: float = 0.001, iou_thres: float = 0.7
) -> List[Tuple[int, float, float, float, float, float]]:
    """Run NMS outside timed region for a single image prediction tensor."""
    import torch
    import torchvision.ops as ops

    preds = raw_preds.float()
    if preds.shape[0] < preds.shape[1] and preds.shape[0] >= 5:
        preds = preds.transpose(0, 1)
    if preds.shape[1] < 5:
        return []

    boxes_xywh = preds[:, :4]
    cls_scores = preds[:, 4:]
    confs, cls_ids = torch.max(cls_scores, dim=1)
    keep = confs >= conf_thres
    if not torch.any(keep):
        return []

    boxes_xywh, confs, cls_ids = boxes_xywh[keep], confs[keep], cls_ids[keep]
    x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
    y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0
    x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0
    y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0
    boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=1)

    kept_idx = ops.batched_nms(boxes_xyxy, confs, cls_ids, iou_thres)[:300]
    pad_x, pad_y = meta["pad_xy"]
    scale = meta["scale"]
    out: List[Tuple[int, float, float, float, float, float]] = []
    for idx in kept_idx.tolist():
        bx1, by1, bx2, by2 = boxes_xyxy[idx].tolist()
        out.append((
            int(cls_ids[idx].item()),
            float(confs[idx].item()),
            (bx1 - pad_x) / scale,
            (by1 - pad_y) / scale,
            (bx2 - pad_x) / scale,
            (by2 - pad_y) / scale,
        ))
    return out


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _compute_map(
    all_preds: List[List[Tuple[int, float, float, float, float, float]]],
    all_gts: List[List[Tuple[int, float, float, float, float]]],
) -> Tuple[float, float]:
    """Compute COCO-style (mAP50, mAP50-95) in percentage (0-100)."""
    iou_thresholds = [0.50 + 0.05 * i for i in range(10)]
    aps_by_thr: Dict[float, List[float]] = {t: [] for t in iou_thresholds}
    classes = sorted({gt[0] for gts in all_gts for gt in gts})
    if not classes:
        return 0.0, 0.0

    for cls_id in classes:
        cls_preds = []
        gt_by_img: Dict[int, List[Tuple[float, float, float, float]]] = {}
        total_gt = 0
        for img_idx, (preds, gts) in enumerate(zip(all_preds, all_gts)):
            gt_boxes = [g[1:] for g in gts if g[0] == cls_id]
            gt_by_img[img_idx] = gt_boxes
            total_gt += len(gt_boxes)
            for p in preds:
                if p[0] == cls_id:
                    cls_preds.append((img_idx, p[1], p[2:]))
        if total_gt == 0:
            continue
        cls_preds.sort(key=lambda x: x[1], reverse=True)
        for thr in iou_thresholds:
            matched: Dict[int, set[int]] = {i: set() for i in gt_by_img}
            tp = fp = 0
            precisions, recalls = [], []
            for img_idx, _, p_box in cls_preds:
                best_iou, best_j = 0.0, -1
                for j, g_box in enumerate(gt_by_img[img_idx]):
                    if j not in matched[img_idx]:
                        iou = _box_iou(p_box, g_box)
                        if iou > best_iou:
                            best_iou, best_j = iou, j
                if best_iou >= thr and best_j >= 0:
                    matched[img_idx].add(best_j)
                    tp += 1
                else:
                    fp += 1
                precisions.append(tp / max(tp + fp, 1))
                recalls.append(tp / total_gt)
            ap, prev_r = 0.0, 0.0
            for r, p in zip(recalls, precisions):
                ap += max(0.0, r - prev_r) * p
                prev_r = r
            aps_by_thr[thr].append(ap * 100.0)

    map50 = sum(aps_by_thr[0.50]) / max(len(aps_by_thr[0.50]), 1)
    all_aps = [v for vals in aps_by_thr.values() for v in vals]
    map50_95 = sum(all_aps) / max(len(all_aps), 1)
    return map50, map50_95


def validate_variant_outputs(
    baseline_fp32: Any,
    variant_fn: Callable[[Any], Any],
    bundle: DatasetBundle,
    batch_size: int = 1,
    device: str = "cpu",
    precision: str = "fp32",
    channels_last: bool = False,
) -> ValidationResult:
    """Validate variant outputs against original eager FP32 baseline on real data."""
    import torch

    if bundle.task_type == "classification":
        return _validate_classification(
            baseline_fp32=baseline_fp32, variant_fn=variant_fn, bundle=bundle,
            batch_size=batch_size, device=device, precision=precision, channels_last=channels_last,
        )

    base_preds: List[List[Tuple[int, float, float, float, float, float]]] = []
    var_preds: List[List[Tuple[int, float, float, float, float, float]]] = []
    cosines: List[float] = []
    metas = bundle.extra_meta or [{"orig_hw": (640, 640), "scale": 1.0, "pad_xy": (0, 0)}] * len(bundle.inputs)
    total = len(bundle.inputs)

    with torch.inference_mode():
        for start in range(0, total, batch_size):
            chunk_x = bundle.inputs[start : start + batch_size]
            chunk_m = metas[start : start + batch_size]
            b_inp, actual_n = _collate_chunk(chunk_x, batch_size, device, "fp32", False)
            v_inp, _ = _collate_chunk(chunk_x, batch_size, device, precision, channels_last)

            b_raw = primary_output_tensor(baseline_fp32(b_inp)).float()[:actual_n].cpu()
            v_raw = primary_output_tensor(variant_fn(v_inp)).float()[:actual_n].cpu()
            cosines.append(calculate_cosine_similarity(b_raw, v_raw))
            for idx in range(actual_n):
                base_preds.append(_yolo_nms_boxes(b_raw[idx], chunk_m[idx]))
                var_preds.append(_yolo_nms_boxes(v_raw[idx], chunk_m[idx]))

    base_50, base_95 = _compute_map(base_preds, bundle.targets)
    var_50, var_95 = _compute_map(var_preds, bundle.targets)
    drop_50, drop_95 = base_50 - var_50, base_95 - var_95
    return ValidationResult(
        passed=(drop_50 <= 0.5) and (drop_95 <= 0.5),
        metric_name="mAP50_95_pct",
        dataset_name=bundle.dataset_name,
        sample_count=total,
        sample_list_hash=bundle.sample_list_hash,
        baseline_score=round(base_95, 4),
        variant_score=round(var_95, 4),
        score_drop=round(drop_95, 4),
        map50_baseline=round(base_50, 4),
        map50_variant=round(var_50, 4),
        map50_drop=round(drop_50, 4),
        cosine_similarity=round(sum(cosines) / max(len(cosines), 1), 6),
    )
