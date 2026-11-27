"""Unit tests for TN8 variants, CUDA Graph guards, and benchmark prepared_inputs."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.model.benchmark import ModelBenchmark
from src.model.cuda_graph import has_active_hooks
from src.model.device import UnsupportedConfigError
from src.model.variants import prepare_variant
from src.zoo.cv import ResNet50Adapter


def test_variant_blocks_nlp_channels_last_and_cpu_cuda_graph() -> None:
    """BERT channels_last and CPU cuda_graph must raise UnsupportedConfigError."""
    mod = nn.Linear(8, 2)
    inp = {"input_ids": torch.zeros(1, 8, dtype=torch.long)}

    blocked_nlp = False
    try:
        prepare_variant(mod, inp, variant="channels_last", device="cpu", model_name="bert_base")
    except UnsupportedConfigError:
        blocked_nlp = True
    assert blocked_nlp

    blocked_cpu_graph = False
    try:
        prepare_variant(
            nn.Conv2d(3, 4, 3),
            torch.randn(1, 3, 8, 8),
            variant="cuda_graph",
            device="cpu",
            model_name="resnet50",
        )
    except UnsupportedConfigError:
        blocked_cpu_graph = True
    assert blocked_cpu_graph


def test_has_active_hooks_detects_forward_hook() -> None:
    """has_active_hooks prevents CUDA Graph capture when profiler hooks are present."""
    mod = nn.Linear(4, 4)
    assert not has_active_hooks(mod)
    handle = mod.register_forward_hook(lambda _m, _i, o: o)
    assert has_active_hooks(mod)
    handle.remove()
    assert not has_active_hooks(mod)


def test_benchmark_supports_prepared_inputs_and_forward_fn() -> None:
    """ModelBenchmark runs cleanly with prepared_inputs and custom forward_fn."""
    adapter = ResNet50Adapter()
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
    model.eval()
    x = torch.randn(1, 3, 16, 16)
    ctx = prepare_variant(model, x, variant="channels_last", device="cpu", model_name="resnet50")

    bench = ModelBenchmark(warmup_iters=1, measure_iters=3)
    bench.run_warmup(
        adapter,
        ctx.model,
        batch_size=1,
        device="cpu",
        prepared_inputs=ctx.prepared_inputs,
        forward_fn=ctx.forward_fn,
    )
    metrics = bench.measure(
        adapter,
        ctx.model,
        batch_size=1,
        device="cpu",
        prepared_inputs=ctx.prepared_inputs,
        forward_fn=ctx.forward_fn,
    )
    assert len(metrics) == 3
    summary = bench.summarize(batch_size=1)
    assert summary.p50_ms > 0
