"""T1.1: bytes moved per layer call (reused modules, in-place, views, embedding lookups)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

try:
    import pandas as pd
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    nn = None  # type: ignore

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    from src.layer import HardwareSpec, add_efficiency, analyze_layers, model_total_flops
except ImportError:
    HardwareSpec = add_efficiency = analyze_layers = model_total_flops = None  # type: ignore

F32 = 4

if HAS_TORCH:
    class SharedAct(nn.Module):
        """One ReLU module called on two sizes, like ResNet's Bottleneck.relu."""
        def __init__(self, inplace: bool = False) -> None:
            super().__init__()
            self.up = nn.Conv2d(4, 16, 1)
            self.relu = nn.ReLU(inplace=inplace)

        def forward(self, x: Any) -> Any:
            return self.relu(self.up(self.relu(x)))

    class FlatNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.flat = nn.Flatten()
            self.fc = nn.Linear(4 * 8 * 8, 2)

        def forward(self, x: Any) -> Any:
            return self.fc(self.flat(x))


def _ok() -> bool:
    return HAS_TORCH and analyze_layers is not None


def test_reused_module_gets_one_row_per_call() -> None:
    if not _ok(): return
    x = torch.randn(2, 4, 8, 8)
    a = analyze_layers(SharedAct().eval(), x)
    relu = a[a["layer_name"] == "relu"].set_index("call_index")
    small, big = x.numel() * F32, 4 * x.numel() * F32
    assert list(relu.index) == [0, 1] and (relu["n_calls"] == 2).all()
    assert relu.loc[0, "bytes_total"] == 2 * small
    assert relu.loc[1, "bytes_total"] == 2 * big
    assert relu.loc[1, "flops"] == 4 * relu.loc[0, "flops"]


def test_inplace_counts_read_and_write() -> None:
    if not _ok(): return
    x = torch.randn(2, 4, 8, 8)
    normal = analyze_layers(SharedAct(inplace=False).eval(), x)
    inplace = analyze_layers(SharedAct(inplace=True).eval(), x.clone())
    r_n, r_i = normal[normal["layer_name"] == "relu"], inplace[inplace["layer_name"] == "relu"]
    assert (r_i["access"] == "inplace").all() and (r_n["access"] == "new").all()
    # an in-place kernel still reads and writes every element, so DRAM traffic is unchanged
    assert r_i["bytes_total"].tolist() == r_n["bytes_total"].tolist()


def test_view_moves_no_bytes() -> None:
    if not _ok(): return
    a = analyze_layers(FlatNet().eval(), torch.randn(2, 4, 8, 8)).set_index("layer_name")
    assert a.loc["flat", "access"] == "view"
    assert a.loc["flat", "bytes_total"] == 0


def test_embedding_reads_only_gathered_rows() -> None:
    if not _ok(): return
    vocab, dim, tokens = 1000, 16, 6
    a = analyze_layers(nn.Embedding(vocab, dim).eval(), torch.randint(0, vocab, (1, tokens)))
    row = a.iloc[0]
    assert row["bytes_params"] == tokens * dim * F32
    assert row["bytes_params"] < vocab * dim * F32


def test_total_flops_sums_every_call() -> None:
    if not _ok() or model_total_flops is None: return
    a = analyze_layers(SharedAct().eval(), torch.randn(2, 4, 8, 8))
    assert model_total_flops(a, "all") == a["flops"].sum()


def test_roofline_pairs_each_call_with_its_own_bytes() -> None:
    if not _ok() or add_efficiency is None: return
    a = analyze_layers(SharedAct().eval(), torch.randn(2, 4, 8, 8))
    spec = HardwareSpec("t", "T", peak_gflops_fp32=100.0, peak_gflops_fp16=100.0, bandwidth_gbs=10.0, source="test")
    times = pd.DataFrame({"layer_name": ["relu", "relu"], "layer_type": ["ReLU", "ReLU"],
                          "call_index": [0, 1], "forward_time_ms": [0.01, 0.04]})
    eff = add_efficiency(times, a, spec).set_index("call_index")
    assert eff.loc[0, "bytes_total"] * 4 == eff.loc[1, "bytes_total"]
    assert eff.loc[0, "achieved_gbs"] == eff.loc[1, "achieved_gbs"]
