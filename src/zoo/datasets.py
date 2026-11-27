"""Real deterministic dataset loaders for VisionProf TN8 validation."""

from __future__ import annotations

import hashlib
import json
import logging
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Standard ImageNet-1K class indices for the 10 Imagenette WordNet synsets
IMAGENETTE_SYNSET_TO_IMAGENET_IDX: Dict[str, int] = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"


@dataclass
class DatasetBundle:
    """Fixed deterministic dataset bundle for benchmarking and validation."""

    dataset_name: str
    task_type: str  # "classification" | "detection"
    inputs: List[Any]
    targets: List[Any]
    sample_ids: List[str]
    sample_list_hash: str
    dataset_hash: str
    extra_meta: Optional[List[Dict[str, Any]]] = None


def compute_sample_list_hash(sample_ids: List[str]) -> str:
    """Compute SHA-256 hash (16 hex chars) over ordered sample identifiers."""
    payload = "\n".join(sample_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _download_and_extract_imagenette(data_dir: Path) -> Path:
    val_dir = data_dir / "imagenette2-320" / "val"
    if val_dir.exists():
        return val_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    tgz_path = data_dir / "imagenette2-320.tgz"
    if not tgz_path.exists():
        logger.info("Downloading Imagenette2-320 from %s...", IMAGENETTE_URL)
        urllib.request.urlretrieve(IMAGENETTE_URL, tgz_path)
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(path=data_dir)
    if not val_dir.exists():
        raise RuntimeError(f"Imagenette val directory not found at {val_dir}")
    return val_dir


def load_imagenette_val(
    data_dir: Path = Path("data/imagenette"),
    per_class: int = 50,
) -> DatasetBundle:
    """Load fixed 500-image Imagenette val subset (50/class x 10 classes)."""
    from PIL import Image
    import torchvision.transforms as T

    val_dir = _download_and_extract_imagenette(data_dir)
    transform = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    inputs: List[Any] = []
    targets: List[int] = []
    sample_ids: List[str] = []

    for synset in sorted(IMAGENETTE_SYNSET_TO_IMAGENET_IDX.keys()):
        class_dir = val_dir / synset
        if not class_dir.exists():
            raise RuntimeError(f"Missing Imagenette synset folder: {class_dir}")
        files = sorted(
            [p for p in class_dir.iterdir() if p.suffix.lower() in (".jpeg", ".jpg", ".png")]
        )[:per_class]
        if len(files) < per_class:
            raise RuntimeError(
                f"Expected >= {per_class} images in {class_dir}, found {len(files)}"
            )
        label_idx = IMAGENETTE_SYNSET_TO_IMAGENET_IDX[synset]
        for img_path in files:
            with Image.open(img_path) as im:
                tensor = transform(im.convert("RGB"))
            inputs.append(tensor)
            targets.append(label_idx)
            sample_ids.append(f"{synset}/{img_path.name}")

    s_hash = compute_sample_list_hash(sample_ids)
    return DatasetBundle(
        dataset_name="imagenette2-320-val-500",
        task_type="classification",
        inputs=inputs,
        targets=targets,
        sample_ids=sample_ids,
        sample_list_hash=s_hash,
        dataset_hash=s_hash,
    )


def _letterbox_image(img_bgr: Any, new_shape: int = 640) -> Tuple[Any, Dict[str, Any]]:
    """Letterbox image to square (new_shape, new_shape) preserving aspect ratio."""
    import cv2  # type: ignore
    import numpy as np
    import torch

    h0, w0 = img_bgr.shape[:2]
    scale = min(new_shape / h0, new_shape / w0)
    nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw = (new_shape - nw) / 2.0
    dh = (new_shape - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    rgb = padded[:, :, ::-1].transpose(2, 0, 1)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).float() / 255.0
    meta = {"orig_hw": (h0, w0), "scale": scale, "pad_xy": (left, top), "img_size": new_shape}
    return tensor, meta


def load_coco128(
    data_dir: Path = Path("data/coco128"),
    img_size: int = 640,
) -> DatasetBundle:
    """Load all 128 images and ground-truth boxes from coco128."""
    import cv2  # type: ignore

    img_dir = data_dir / "images" / "train2017"
    lbl_dir = data_dir / "labels" / "train2017"
    if not img_dir.exists():
        try:
            from ultralytics.utils.downloads import download  # type: ignore

            data_dir.parent.mkdir(parents=True, exist_ok=True)
            download(
                "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip",
                dir=data_dir.parent,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to download coco128 dataset: {exc}") from exc

    img_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".png")])
    if not img_files:
        raise RuntimeError(f"No images found in {img_dir}")

    inputs: List[Any] = []
    targets: List[List[Tuple[int, float, float, float, float]]] = []
    sample_ids: List[str] = []
    extra_meta: List[Dict[str, Any]] = []

    for img_path in img_files:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        tensor, meta = _letterbox_image(img_bgr, new_shape=img_size)
        h0, w0 = meta["orig_hw"]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        gt_boxes: List[Tuple[int, float, float, float, float]] = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(float(parts[0]))
                    cx, cy, bw, bh = (float(parts[i]) for i in range(1, 5))
                    x1 = (cx - bw / 2.0) * w0
                    y1 = (cy - bh / 2.0) * h0
                    x2 = (cx + bw / 2.0) * w0
                    y2 = (cy + bh / 2.0) * h0
                    gt_boxes.append((cls_id, x1, y1, x2, y2))
        inputs.append(tensor)
        targets.append(gt_boxes)
        sample_ids.append(img_path.name)
        extra_meta.append(meta)

    s_hash = compute_sample_list_hash(sample_ids)
    return DatasetBundle(
        dataset_name="coco128",
        task_type="detection",
        inputs=inputs,
        targets=targets,
        sample_ids=sample_ids,
        sample_list_hash=s_hash,
        dataset_hash=s_hash,
        extra_meta=extra_meta,
    )


def load_sst2_validation(
    checkpoint_id: str = "textattack/bert-base-uncased-SST-2",
    revision: Optional[str] = None,
    seq_len: int = 128,
) -> DatasetBundle:
    """Load all 872 sentences of glue/sst2 validation split tokenized to fixed seq_len."""
    from datasets import load_dataset  # type: ignore
    from transformers import AutoTokenizer

    ds = None
    last_exc: Optional[Exception] = None
    for ds_name, ds_cfg in (("nyu-mll/glue", "sst2"), ("stanfordnlp/sst2", None), ("glue", "sst2")):
        try:
            ds = (
                load_dataset(ds_name, ds_cfg, split="validation")
                if ds_cfg is not None
                else load_dataset(ds_name, split="validation")
            )
            break
        except Exception as exc:
            last_exc = exc
    if ds is None:
        raise RuntimeError(f"Failed to load SST-2 validation split: {last_exc}") from last_exc
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_id, revision=revision)

    inputs: List[Dict[str, Any]] = []
    targets: List[int] = []
    sample_ids: List[str] = []

    for row_idx, row in enumerate(ds):
        enc = tokenizer(
            row["sentence"],
            padding="max_length",
            truncation=True,
            max_length=seq_len,
            return_tensors="pt",
        )
        inputs.append(
            {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
            }
        )
        targets.append(int(row["label"]))
        sample_ids.append(f"sst2_val_{row.get('idx', row_idx)}")

    s_hash = compute_sample_list_hash(sample_ids)
    meta_hash = hashlib.sha256(
        json.dumps({"ckpt": checkpoint_id, "rev": revision, "s_hash": s_hash}).encode("utf-8")
    ).hexdigest()[:16]
    return DatasetBundle(
        dataset_name="glue-sst2-validation",
        task_type="classification",
        inputs=inputs,
        targets=targets,
        sample_ids=sample_ids,
        sample_list_hash=s_hash,
        dataset_hash=meta_hash,
    )


def build_benchmark_batch(bundle: DatasetBundle, batch_size: int) -> Any:
    """Collate first batch_size real samples from a DatasetBundle."""
    import torch

    if not bundle.inputs:
        raise RuntimeError("DatasetBundle is empty.")
    selected = [bundle.inputs[i % len(bundle.inputs)] for i in range(batch_size)]
    first = selected[0]
    if isinstance(first, dict):
        return {k: torch.stack([item[k] for item in selected], dim=0) for k in first.keys()}
    return torch.stack(selected, dim=0)
