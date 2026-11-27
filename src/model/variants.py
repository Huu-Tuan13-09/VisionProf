"""Optimization variant factory for VisionProf TN8."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from src.core.constants import VariantType
from src.model.compiler import compile_model
from src.model.cuda_graph import CUDAGraphRunner
from src.model.device import UnsupportedConfigError

logger = logging.getLogger(__name__)

_NLP_MODELS = {"bert_base", "distilbert"}
_VALID_VARIANTS = {v.value for v in VariantType}


@dataclass
class VariantContext:
    """Prepared model, inputs, and callable for a TN8 optimization variant."""

    variant: str
    model: Any
    prepared_inputs: Any
    forward_fn: Callable[[], Any]
    compile_s: Optional[float] = None
    capture_s: Optional[float] = None
    recompile_count: Optional[int] = None
    cudagraphs_disabled: Optional[bool] = None
    graph_runner: Optional[CUDAGraphRunner] = None


def _to_device_and_precision(obj: Any, device: str, precision: str) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        t = obj.to(device=device)
        if precision == "fp16" and t.is_floating_point():
            t = t.half()
        return t
    if isinstance(obj, dict):
        return {k: _to_device_and_precision(v, device, precision) for k, v in obj.items()}
    return obj


def _to_channels_last(obj: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor) and obj.ndim == 4:
        return obj.to(memory_format=torch.channels_last)
    return obj


def _call_model(model: Any, inputs: Any) -> Any:
    if isinstance(inputs, dict):
        return model(**inputs)
    return model(inputs)


def prepare_variant(
    model: Any,
    sample_inputs: Any,
    variant: str,
    device: str,
    model_name: str,
    precision: str = "fp32",
    warmup_iters: int = 5,
    cache_dir: Optional[Path] = None,
) -> VariantContext:
    """Prepare model + inputs for one of the 5 TN8 variants."""
    import torch

    var = variant.strip().lower()
    if var not in _VALID_VARIANTS:
        raise UnsupportedConfigError(f"Unknown TN8 variant '{variant}'.")

    is_nlp = model_name.strip().lower() in _NLP_MODELS
    if "channels_last" in var and is_nlp:
        raise UnsupportedConfigError(
            f"channels_last is unsupported for NLP/sequence model '{model_name}'."
        )

    if "cuda_graph" in var and not device.startswith("cuda"):
        raise UnsupportedConfigError(
            f"Variant '{var}' requires CUDA runtime (got '{device}')."
        )

    prepared_inputs = _to_device_and_precision(sample_inputs, device=device, precision=precision)

    if "channels_last" in var:
        model = model.to(memory_format=torch.channels_last)
        prepared_inputs = _to_channels_last(prepared_inputs)

    if var in (VariantType.EAGER.value, VariantType.CHANNELS_LAST.value):
        return VariantContext(
            variant=var,
            model=model,
            prepared_inputs=prepared_inputs,
            forward_fn=lambda: _call_model(model, prepared_inputs),
        )

    if var == VariantType.COMPILE.value:
        comp_res = compile_model(
            model=model,
            sample_inputs=prepared_inputs,
            device=device,
            cache_dir=cache_dir,
        )
        compiled_m = comp_res.compiled_model
        return VariantContext(
            variant=var,
            model=compiled_m,
            prepared_inputs=prepared_inputs,
            forward_fn=lambda: _call_model(compiled_m, prepared_inputs),
            compile_s=comp_res.compile_s,
            recompile_count=comp_res.recompile_count,
            cudagraphs_disabled=comp_res.cudagraphs_disabled,
        )

    # cuda_graph or cuda_graph+channels_last
    runner = CUDAGraphRunner(
        model=model,
        sample_inputs=prepared_inputs,
        warmup_iters=warmup_iters,
    )
    return VariantContext(
        variant=var,
        model=model,
        prepared_inputs=runner.static_inputs,
        forward_fn=lambda: runner.replay(),
        capture_s=runner.capture_s,
        graph_runner=runner,
    )
