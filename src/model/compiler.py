"""torch.compile wrapper with isolated cache and cold compile_s measurement."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class CompileResult:
    """Compiled model handle and compilation telemetry."""

    compiled_model: Any
    compile_s: float
    backend: str
    mode: str
    dynamic: bool
    cudagraphs_disabled: bool
    recompile_count: int


def _sync_if_cuda(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()


def _read_recompile_count() -> int:
    try:
        import torch._dynamo as dynamo  # type: ignore

        counters = dynamo.utils.counters
        return int(sum(counters.get("frames", {}).values()) if counters else 0)
    except Exception:
        return 0


def compile_model(
    model: Any,
    sample_inputs: Any,
    device: str = "cuda",
    backend: str = "inductor",
    mode: str = "default",
    dynamic: bool = False,
    disable_cudagraphs: bool = True,
    cache_dir: Optional[Path] = None,
    forward_callable: Optional[Callable[[Any, Any], Any]] = None,
) -> CompileResult:
    """Compile model with torch.compile and measure cold compilation time."""
    import torch

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir)

    cudagraphs_disabled = False
    compiled: Any = None
    if disable_cudagraphs:
        try:
            compiled = torch.compile(
                model,
                backend=backend,
                mode=mode,
                dynamic=dynamic,
                options={"triton.cudagraphs": False},
            )
            cudagraphs_disabled = True
        except Exception as exc:
            logger.warning(
                "triton.cudagraphs=False unsupported (%s); compiling with default options.",
                exc,
            )

    if compiled is None:
        compiled = torch.compile(model, backend=backend, mode=mode, dynamic=dynamic)

    invoke = forward_callable or (
        lambda m, inp: m(**inp) if isinstance(inp, dict) else m(inp)
    )

    _sync_if_cuda(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        _ = invoke(compiled, sample_inputs)
    _sync_if_cuda(device)
    compile_s = time.perf_counter() - t0

    return CompileResult(
        compiled_model=compiled,
        compile_s=compile_s,
        backend=backend,
        mode=mode,
        dynamic=dynamic,
        cudagraphs_disabled=cudagraphs_disabled,
        recompile_count=_read_recompile_count(),
    )
