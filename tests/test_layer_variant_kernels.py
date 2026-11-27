"""Tests for T1.6: kernel mix per variant and the before -> after table (src/layer/variant_kernels.py)."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.layer.kernel_groups import GROUPS
from src.layer.variant_kernels import before_after, top_kernels, variant_summary


def _kernels(rows):
    return pd.DataFrame(rows, columns=["step", "layer_name", "call_index", "kernel_name", "group",
                                       "start_us", "dur_us", "stream"])


def test_variant_summary_counts_per_step_and_shares() -> None:
    k = _kernels([(s, "", -1, n, g, 0.0, d, 7) for s in (1, 2) for n, g, d in
                  [("sm80_xmma_fprop_f16", "tensor_core", 600.0), ("nchwToNhwcKernel", "layout", 200.0),
                   ("vectorized_elementwise_kernel", "elementwise", 200.0)]])
    s = variant_summary(k)
    assert s["n_steps"] == 2 and s["kernels_per_step"] == 3.0 and s["kernel_ms_per_step"] == pytest.approx(1.0)
    assert s["tensor_core_pct"] == pytest.approx(60.0) and s["layout_pct"] == pytest.approx(20.0)
    assert set(f"{g}_pct" for g in GROUPS) <= set(s)


def test_variant_summary_empty() -> None:
    s = variant_summary(_kernels([]))
    assert s["n_steps"] == 0 and s["kernels_per_step"] == 0.0 and s["tensor_core_pct"] == 0.0


def test_top_kernels_sorted_per_step() -> None:
    k = _kernels([(s, "", -1, n, "other", 0.0, d, 7) for s in (1, 2) for n, d in [("a", 10.0), ("b", 30.0), ("b", 30.0)]])
    top = top_kernels(k, n=1)
    assert top == [{"kernel_name": "b", "group": "other", "ms_per_step": pytest.approx(0.06), "calls_per_step": 2.0}]


def test_before_after_against_eager_of_same_config() -> None:
    base = {f"{g}_pct": 0.0 for g in GROUPS}
    rows = pd.DataFrame([
        {"model": "m", "batch_size": 1, "precision": "fp16", "variant": "eager", "kernels_per_step": 200.0,
         "kernel_ms_per_step": 4.0, **base, "tensor_core_pct": 50.0, "layout_pct": 20.0},
        {"model": "m", "batch_size": 1, "precision": "fp16", "variant": "channels_last", "kernels_per_step": 150.0,
         "kernel_ms_per_step": 3.0, **base, "tensor_core_pct": 70.0, "layout_pct": 1.0},
        {"model": "m", "batch_size": 32, "precision": "fp16", "variant": "compile", "kernels_per_step": 50.0,
         "kernel_ms_per_step": 2.0, **base},  # no eager row for bs32
    ])
    t = before_after(rows).set_index(["batch_size", "variant"])
    assert t.loc[(1, "eager"), "d_kernels_per_step_ratio"] == 1.0
    assert t.loc[(1, "channels_last"), "d_kernels_per_step_ratio"] == pytest.approx(0.75)
    assert t.loc[(1, "channels_last"), "d_kernel_ms_per_step_ratio"] == pytest.approx(0.75)
    assert t.loc[(1, "channels_last"), "d_layout_pct_pts"] == pytest.approx(-19.0)
    assert t.loc[(1, "channels_last"), "d_tensor_core_pct_pts"] == pytest.approx(20.0)
    assert math.isnan(t.loc[(32, "compile"), "d_kernels_per_step_ratio"])


def test_profile_step_kernels_sees_kernels_inside_a_cuda_graph() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("needs a CUDA GPU")
        from src.layer.kernel_map import profile_step_kernels
        lin = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU()).cuda().eval()
        x = torch.randn(64, 256, device="cuda")
        with torch.no_grad():
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    lin(x)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                lin(x)
            eager = profile_step_kernels(lambda: lin(x), tmp_path / "eager.json", n_active=3)
            replay = profile_step_kernels(graph.replay, tmp_path / "graph.json", n_active=3)
        s_e, s_g = variant_summary(eager), variant_summary(replay)
        assert s_e["n_steps"] == 3 and s_g["n_steps"] == 3
        assert s_g["kernels_per_step"] == s_e["kernels_per_step"] >= 2  # same kernels, one graph launch
        assert (replay["layer_name"] == "").all()


def test_trace_with_kineto_broken_negative_span_still_loads() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        from src.layer.kernel_trace import kernels_from_trace
        text = ('{"traceEvents": [{"ph": "X", "cat": "Trace", "name": "PyTorch Profiler (0)", "ts": 10.5,'
                ' "dur": -2614466.-165}]}')
        path = tmp_path / "t.json"
        path.write_text(text)
        assert kernels_from_trace(path).empty
