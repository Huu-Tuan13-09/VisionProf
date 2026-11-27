"""Model-only CUDA Graph capture and replay helper for VisionProf TN8."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


def has_active_hooks(model: Any) -> bool:
    """Return True if any module in model has forward or backward hooks attached."""
    if not hasattr(model, "modules"):
        return False
    for mod in model.modules():
        if getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None):
            return True
        if getattr(mod, "_backward_hooks", None) or getattr(mod, "_full_backward_hooks", None):
            return True
    return False


def _clone_to_static(inputs: Any) -> Any:
    import torch

    if isinstance(inputs, torch.Tensor):
        return inputs.clone()
    if isinstance(inputs, dict):
        return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    if isinstance(inputs, (list, tuple)):
        cloned = [_clone_to_static(x) for x in inputs]
        return tuple(cloned) if isinstance(inputs, tuple) else cloned
    return inputs


def _copy_into_static(dst: Any, src: Any) -> None:
    import torch

    if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, dict) and isinstance(src, dict):
        for k in dst:
            if k in src and isinstance(dst[k], torch.Tensor):
                dst[k].copy_(src[k])
    elif isinstance(dst, (list, tuple)) and isinstance(src, (list, tuple)):
        for d, s in zip(dst, src):
            _copy_into_static(d, s)


class CUDAGraphRunner:
    """Side-stream CUDA Graph capture & replay with static input/output buffers."""

    def __init__(
        self,
        model: Any,
        sample_inputs: Any,
        forward_callable: Optional[Callable[[Any], Any]] = None,
        warmup_iters: int = 5,
    ) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for CUDAGraphRunner.")
        if has_active_hooks(model):
            raise RuntimeError(
                "Cannot capture CUDA Graph while forward/backward hooks are attached."
            )

        self.model = model
        self.static_inputs = _clone_to_static(sample_inputs)
        self.static_output: Any = None
        self.graph = torch.cuda.CUDAGraph()
        self.capture_s: float = 0.0
        self._call = forward_callable or (
            lambda inp: model(**inp) if isinstance(inp, dict) else model(inp)
        )
        self._capture(warmup_iters=warmup_iters)

    def _capture(self, warmup_iters: int) -> None:
        import torch

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with torch.inference_mode():
                for _ in range(max(warmup_iters, 3)):
                    _ = self._call(self.static_inputs)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.cuda.graph(self.graph, stream=stream):
            with torch.inference_mode():
                self.static_output = self._call(self.static_inputs)
        torch.cuda.synchronize()
        self.capture_s = time.perf_counter() - t0

    def replay(self, new_inputs: Any = None) -> Any:
        """Replay captured CUDA Graph, optionally copying new_inputs into static buffers."""
        if new_inputs is not None:
            _copy_into_static(self.static_inputs, new_inputs)
        self.graph.replay()
        return self.static_output
