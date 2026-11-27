"""T1.3: kernel grouping by name, kernel -> layer mapping from a trace, kernel vs CUDA Event."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.layer.kernel_groups import classify_kernel, group_share, unknown_names
from src.layer.kernel_map import compare_with_events, match_stats
from src.layer.kernel_trace import (
    kernel_summary, kernels_from_trace, layer_kernel_time, parse_range_name, range_name,
)

# Names copied from real traces (RTX 4060 Laptop) plus T4 / Volta-era names cuDNN still ships.
KERNEL_GROUP_CASES = [
    ("void cutlass::Kernel2<cutlass_80_tensorop_s1688gemm_256x64_16x4_nn_align4>(...)", "tensor_core"),
    ("sm80_xmma_fprop_implicit_gemm_tf32f32_tf32f32_f32_nhwckrsc_nchw_tilesize128x128x16_stage4", "tensor_core"),
    ("turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_nn", "tensor_core"),
    ("sm75_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize128x128x32", "tensor_core"),
    ("pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<64, 128, 128, 4> >", "tensor_core"),
    ("fmha_cutlassF_f16_aligned_64x128_rf_sm80(...)", "tensor_core"),
    ("fmha_cutlassF_f32_aligned_64x64_rf_sm80(...)", "cuda_core_gemm"),
    ("_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1", "cuda_core_gemm"),
    ("ampere_sgemm_64x32_sliced1x4_tn", "cuda_core_gemm"),
    ("void implicit_convolve_sgemm<float, float, 128, 5, 5, 3, 3, 3, 1, false>(...)", "cuda_core_gemm"),
    ("volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1", "winograd"),
    ("void cudnn::winograd_nonfused::winogradForwardData4x4<float, float>(...)", "winograd"),
    ("void cudnn::engines_precompiled::nchwToNhwcKernel<float, float, float, false, true>(...)", "layout"),
    ("void cudnn::bn_fw_inf_1C11_kernel_NCHW<float, float, true, 1>(...)", "elementwise"),
    ("void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float> >(...)", "elementwise"),
    ("void at::native::(anonymous namespace)::max_pool_forward_nchw<float, int>(...)", "elementwise"),
    ("void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float> >(...)", "elementwise"),
    ("triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_19", "elementwise"),
    ("triton_per_fused_mean_relu_threshold_backward_52", "elementwise"),
    ("triton_poi_fused_clone_permute_3", "layout"),
    ("void cask__5x_cudnn::computeOffsetsKernel<false, false>(...)", "other"),
]


def test_classify_kernel() -> None:
    wrong = [(n, g, classify_kernel(n)) for n, g in KERNEL_GROUP_CASES if classify_kernel(n) != g]
    assert not wrong, wrong


def test_group_share_and_unknown():
    share = group_share(["tensor_core", "layout", "tensor_core"], [30.0, 10.0, 60.0])
    assert share["tensor_core"] == pytest.approx(90.0) and share["layout"] == pytest.approx(10.0)
    assert share["winograd"] == 0.0 and abs(sum(share.values()) - 100.0) < 1e-9
    assert unknown_names(["foo_kernel", "foo_kernel", "ampere_sgemm"]) == ["foo_kernel"]


def test_range_name_round_trip():
    assert parse_range_name(range_name("model.22.cv2.0#1", 3)) == ("model.22.cv2.0#1", 3)
    assert parse_range_name(range_name("relu", 0)) == ("relu", 0)


def _ann(name, ts, dur, tid=1):
    return {"ph": "X", "cat": "user_annotation", "name": name, "ts": ts, "dur": dur, "tid": tid}


def _launch(corr, ts, tid=1, cat="cuda_runtime"):
    return {"ph": "X", "cat": cat, "name": "cudaLaunchKernel", "ts": ts, "dur": 2, "tid": tid,
            "args": {"correlation": corr}}


def _kernel(corr, name, ts, dur):
    return {"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur, "args": {"correlation": corr, "stream": 7}}


def _fake_trace():
    """Two steps; relu reused twice per step; one functional add outside every layer;
    a container range around conv to check that the innermost layer wins."""
    ev = []
    for step, base in ((1, 0.0), (2, 1000.0)):
        ev += [
            _ann(f"ProfilerStep#{step}", base, 500),
            _ann("layer::block#0", base + 10, 100),
            _ann(range_name("conv", 0), base + 20, 50),
            _ann(range_name("relu", 0), base + 120, 20),
            _ann(range_name("relu", 1), base + 200, 20),
        ]
        c = step * 100
        ev += [
            _launch(c + 1, base + 25), _kernel(c + 1, "sm80_xmma_fprop_implicit_gemm_tf32f32", base + 600, 40),
            _launch(c + 2, base + 30, cat="cuda_driver"), _kernel(c + 2, "nchwToNhwcKernel", base + 640, 10),
            _launch(c + 3, base + 125), _kernel(c + 3, "vectorized_elementwise_kernel clamp", base + 650, 5),
            _launch(c + 4, base + 160), _kernel(c + 4, "vectorized_elementwise_kernel add", base + 655, 5),
            _launch(c + 5, base + 205), _kernel(c + 5, "vectorized_elementwise_kernel clamp", base + 660, 6),
        ]
    ev.append(_kernel(999, "kernel without launch event", 5000, 1))
    return {"traceEvents": ev}


def test_kernels_map_to_innermost_layer_and_step():
    k = kernels_from_trace(_fake_trace())
    assert len(k) == 10 and set(k["step"]) == {1, 2}
    s1 = k[k["step"] == 1].set_index("kernel_name")
    assert s1.loc["sm80_xmma_fprop_implicit_gemm_tf32f32", "layer_name"] == "conv"
    assert s1.loc["nchwToNhwcKernel", "layer_name"] == "conv"            # launched via the driver API
    assert s1.loc["vectorized_elementwise_kernel add", "layer_name"] == ""  # outside every layer
    relu = k[(k["step"] == 1) & (k["layer_name"] == "relu")]
    assert sorted(relu["call_index"]) == [0, 1]
    assert k.loc[k["step"] == 1, "start_us"].min() == 0.0


def test_layer_kernel_time_and_summary():
    k = kernels_from_trace(_fake_trace())
    t = layer_kernel_time(k).set_index(["layer_name", "call_index"])
    assert t.loc[("conv", 0), "kernel_ms"] == pytest.approx(0.050)
    assert t.loc[("conv", 0), "n_kernels"] == 2
    s = kernel_summary(k)
    assert s["n_steps"] == 2 and s["kernels_per_step"] == 5
    assert s["kernel_ms_per_step"] == pytest.approx(0.066)
    assert s["tensor_core_pct"] == pytest.approx(100 * 40 / 66)
    assert s["layout_pct"] == pytest.approx(100 * 10 / 66)
    assert s["outside_layer_pct"] == pytest.approx(100 * 5 / 66)


def test_compare_with_events():
    k = kernels_from_trace(_fake_trace())
    layers = pd.DataFrame([
        {"layer_name": "conv", "call_index": 0, "time_ms": 0.052},
        {"layer_name": "conv", "call_index": 0, "time_ms": 0.048},
        {"layer_name": "relu", "call_index": 0, "time_ms": 0.010},   # kernel 0.005: ratio 0.5
        {"layer_name": "relu", "call_index": 1, "time_ms": 0.006},
    ])
    cmp = compare_with_events(k, layers).set_index(["layer_name", "call_index"])
    assert cmp.loc[("conv", 0), "match"] and not cmp.loc[("relu", 0), "match"]
    assert cmp.loc[("relu", 1), "match"]
    st = match_stats(cmp.reset_index(), min_event_ms=0.02)
    assert st["n_calls"] == 1 and st["match_pct"] == 100.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_profile_kernels_on_gpu() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        from src.layer.kernel_map import profile_kernels

        act = nn.ReLU()
        model = nn.Sequential(nn.Conv2d(3, 16, 3), act, nn.Conv2d(16, 16, 3), act).cuda().eval()
        k = profile_kernels(model, torch.randn(4, 3, 32, 32, device="cuda"), tmp_path / "t.json", 2, 3)
        assert set(k["step"]) and k["step"].nunique() == 3
        named = k[k["layer_name"] != ""]
        assert {"0", "2"} <= set(named["layer_name"]) and set(named.loc[named["layer_name"] == "1", "call_index"]) == {0, 1}
        assert len(named) / len(k) > 0.9


def test_match_stats_empty_is_none():
    cmp = pd.DataFrame({"layer_name": ["a"], "call_index": [0], "event_ms": [0.01],
                        "kernel_ms": [0.002], "ratio": [0.2], "match": [False]})
    st = match_stats(cmp, min_event_ms=0.25)
    assert st["n_calls"] == 0 and st["match_pct"] is None and st["ratio_p50"] is None
