"""Unit tests for TN8 deterministic dataset bundles and pretrained adapter guards."""

from __future__ import annotations

from unittest.mock import patch

import torch

from src.zoo.cv import YOLOv8nAdapter
from src.zoo.datasets import (
    IMAGENETTE_SYNSET_TO_IMAGENET_IDX,
    DatasetBundle,
    build_benchmark_batch,
    compute_sample_list_hash,
)
from src.zoo.nlp import BERTBaseAdapter


def test_imagenette_synset_mapping_and_hash_determinism() -> None:
    """Synset mapping has 10 classes and sample_list_hash is deterministic."""
    assert len(IMAGENETTE_SYNSET_TO_IMAGENET_IDX) == 10
    h1 = compute_sample_list_hash(["a.jpg", "b.jpg"])
    h2 = compute_sample_list_hash(["a.jpg", "b.jpg"])
    h3 = compute_sample_list_hash(["b.jpg", "a.jpg"])
    assert h1 == h2 and h1 != h3


def test_build_benchmark_batch_collates_tensor_and_dict() -> None:
    """build_benchmark_batch stacks both image tensors and NLP token dicts."""
    img_bundle = DatasetBundle(
        dataset_name="img_test",
        task_type="classification",
        inputs=[torch.zeros(3, 224, 224), torch.ones(3, 224, 224)],
        targets=[0, 1],
        sample_ids=["0", "1"],
        sample_list_hash="abc",
        dataset_hash="abc",
    )
    batch_img = build_benchmark_batch(img_bundle, batch_size=4)
    assert batch_img.shape == (4, 3, 224, 224)

    nlp_bundle = DatasetBundle(
        dataset_name="nlp_test",
        task_type="classification",
        inputs=[{"input_ids": torch.zeros(128, dtype=torch.long), "attention_mask": torch.ones(128, dtype=torch.long)}],
        targets=[1],
        sample_ids=["0"],
        sample_list_hash="def",
        dataset_hash="def",
    )
    batch_nlp = build_benchmark_batch(nlp_bundle, batch_size=2)
    assert batch_nlp["input_ids"].shape == (2, 128)


def test_yolo_and_bert_pretrained_do_not_fallback_silently() -> None:
    """Pretrained mode raises RuntimeError on load failure instead of silent fallback."""
    yolo_adapter = YOLOv8nAdapter()
    with patch.dict("sys.modules", {"ultralytics": None}):
        raised = False
        try:
            yolo_adapter.load("cpu", precision="fp32", weights_mode="pretrained")
        except RuntimeError:
            raised = True
        assert raised

    bert_adapter = BERTBaseAdapter()
    with patch.dict("sys.modules", {"transformers": None}):
        raised_bert = False
        try:
            bert_adapter.load("cpu", precision="fp32", weights_mode="pretrained")
        except RuntimeError:
            raised_bert = True
        assert raised_bert
