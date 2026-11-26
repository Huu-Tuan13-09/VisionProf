"""Group CUDA kernels by what hardware they use, from the kernel name alone (T1.3).

Groups (plan §7, `kernels.csv`):
- ``winograd``: cuDNN fast convolution, Winograd or FFT (fewer multiplies than the nominal Conv FLOPs).
- ``layout``: NCHW <-> NHWC conversions and transposes, pure data movement.
- ``tensor_core``: GEMM / conv / attention kernels on Tensor Cores (FP16, BF16, TF32, INT8).
- ``cuda_core_gemm``: GEMM / conv / attention kernels on ordinary FP32 cores (SIMT).
- ``elementwise``: memory-bound per-element work: activations, add, norm, pooling, reductions; also
  torch.compile's Triton pointwise / reduction kernels (``triton_poi_``, ``triton_red_``, ``triton_per_``),
  whose names list the fused ops (``..._convolution_relu``) but which run no GEMM.
- ``other``: anything else (cuDNN helpers, memset kernels).

Rules are checked in that order; the first match wins. Name fragments were read off real traces
(RTX 4060 Laptop sm_89, Colab T4 sm_75); see docs/tv1/README_TV1.md for the samples.
"""

import re
from typing import Dict, Iterable, List, Tuple

GROUPS: Tuple[str, ...] = ("tensor_core", "cuda_core_gemm", "winograd", "layout", "elementwise", "other")

_WINOGRAD = re.compile(r"winograd|fft2d|fft3d|fft_", re.I)
_LAYOUT = re.compile(r"nchwtonhwc|nhwctonchw|nchw2nhwc|nhwc2nchw|transpose|permute", re.I)
# Tensor Core markers: MMA instruction shapes (s1688, h16816, 884, tensor16x8x8), CUTLASS "tensorop",
# xmma kernels on reduced-precision inputs (tf32 / f16 / bf16 / i8), and half-precision attention.
_TRITON_ELEMENTWISE = re.compile(r"(?:^|\W)triton_(?:poi|red|per)_", re.I)
_TENSOR_CORE = re.compile(
    r"tensorop|hmma|imma|wmma|s1688|h1688|s16816|h16816|i8816|884gemm|1688gemm|16816gemm"
    r"|_tensor\d+x\d+x\d+|xmma\w*_(?:tf32|f16|bf16|h16|i8)"
    r"|flash_fwd|flash_bwd|fmha\w*(?:f16|bf16)",
    re.I,
)
_GEMM = re.compile(r"gemm|gemv|scudnn|hcudnn|convolve|fprop|implicit|xmma|cutlass|fmha|conv(?!ert)", re.I)
_ELEMENTWISE = re.compile(
    r"elementwise|reduce_kernel|bn_fw|batch_norm|layer_norm|norm_|softmax|pool|clamp|activation"
    r"|gelu|relu|silu|sigmoid|tanh|index|gather|scatter|cat_|embedding|upsample|copy|fill|where",
    re.I,
)


def classify_kernel(name: str) -> str:
    """Return the group of one kernel name."""
    if _WINOGRAD.search(name):
        return "winograd"
    if _LAYOUT.search(name):
        return "layout"
    if _TRITON_ELEMENTWISE.search(name):
        return "elementwise"
    if _TENSOR_CORE.search(name):
        return "tensor_core"
    if _GEMM.search(name):
        return "cuda_core_gemm"
    if _ELEMENTWISE.search(name):
        return "elementwise"
    return "other"


def group_share(groups: Iterable[str], durations: Iterable[float]) -> Dict[str, float]:
    """Percent of total kernel time per group; every group in GROUPS is present (0 when absent)."""
    totals: Dict[str, float] = {g: 0.0 for g in GROUPS}
    for g, d in zip(groups, durations):
        totals[g] = totals.get(g, 0.0) + float(d)
    s = sum(totals.values())
    return {g: (100.0 * v / s if s > 0 else 0.0) for g, v in totals.items()}


def unknown_names(names: Iterable[str]) -> List[str]:
    """Distinct names that fell into ``other``: the list to review by hand on a new GPU."""
    return sorted({n for n in names if classify_kernel(n) == "other"})
