"""Training step helpers for TN6 v2 optimizer & mixed precision (T3.3)."""

import time
from typing import Any, List, Optional, Tuple

OPTIMIZER_MODES: Tuple[str, ...] = ("default", "foreach", "fused")


def resolve_torch_device(device: str) -> str:
    """Map canonical device identifier to PyTorch runtime device."""
    lower = device.lower()
    if "cuda" in lower or "t4" in lower or "rtx" in lower:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    return "cpu"


def build_variant_specs(torch_dev: str) -> List[Tuple[str, str, bool]]:
    """Build valid (label, optimizer_mode, use_autocast) combinations for device."""
    specs: List[Tuple[str, str, bool]] = []
    amp_choices = (False, True) if torch_dev == "cuda" else (False,)
    opt_choices = OPTIMIZER_MODES if torch_dev == "cuda" else ("default", "foreach")
    for use_amp in amp_choices:
        amp_tag = "autocast" if use_amp else "fp32"
        for opt_mode in opt_choices:
            specs.append((f"adamw_{opt_mode}_{amp_tag}", opt_mode, use_amp))
    return specs


def create_adamw(params: Any, opt_mode: str, lr: float = 1e-4) -> Any:
    """Instantiate AdamW with explicit default, foreach, or fused flags."""
    import torch

    if opt_mode == "fused":
        return torch.optim.AdamW(params, lr=lr, fused=True)
    if opt_mode == "foreach":
        return torch.optim.AdamW(params, lr=lr, foreach=True, fused=False)
    return torch.optim.AdamW(params, lr=lr, foreach=False, fused=False)


def extract_loss(out: Any, torch_dev: str) -> Any:
    """Extract scalar differentiable loss tensor from arbitrary adapter output."""
    import torch

    if hasattr(out, "loss") and out.loss is not None:
        return out.loss
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state.float().sum()
    if isinstance(out, (tuple, list)):
        return out[0].float().sum()
    if hasattr(out, "sum"):
        return out.float().sum()
    return torch.tensor(0.0, device=torch_dev, requires_grad=True)


def run_training_step(
    adapter: Any,
    model: Any,
    batch: Any,
    optimizer: Any,
    torch_dev: str,
    use_amp: bool,
    scaler: Optional[Any],
    timer: Optional[Any] = None,
) -> Tuple[float, float]:
    """Execute one training step and return (step_ms, optimizer_ms) when synced."""
    import torch

    amp_on = use_amp and torch_dev == "cuda"

    def _sync() -> None:
        if torch_dev == "cuda":
            torch.cuda.synchronize()

    def _step_opt() -> None:
        if scaler is not None and amp_on:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

    def _backward(loss: Any) -> None:
        if scaler is not None and amp_on:
            scaler.scale(loss).backward()
        else:
            loss.backward()

    if timer is not None:
        optimizer.zero_grad(set_to_none=True)
        with timer.measure("forward", track_gpu=True):
            with torch.amp.autocast("cuda", enabled=amp_on):
                loss = extract_loss(adapter.forward(model, batch), torch_dev)
        with timer.measure("backward", track_gpu=True):
            _backward(loss)
        with timer.measure("optimizer", track_gpu=True):
            _step_opt()
        return 0.0, 0.0

    _sync()
    t_step0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=amp_on):
        loss = extract_loss(adapter.forward(model, batch), torch_dev)
    _backward(loss)
    _sync()
    t_opt0 = time.perf_counter()
    _step_opt()
    _sync()
    t_end = time.perf_counter()
    return round((t_end - t_step0) * 1000.0, 4), round((t_end - t_opt0) * 1000.0, 4)
