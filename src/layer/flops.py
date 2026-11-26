"""FLOPs estimation and theoretical computational load calculation per layer."""

from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import pandas as pd

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
    aten = getattr(torch.ops, "aten", None)
except ImportError:
    HAS_TORCH = False
    aten = None

try:
    from torch.utils.flop_counter import FlopCounterMode, sdpa_flop_count
    HAS_FLOP_COUNTER = True
except ImportError:
    HAS_FLOP_COUNTER = False
    FlopCounterMode = None  # type: ignore
    sdpa_flop_count = None


def _native_mha_flops(query: Any, key: Any, value: Any, embed_dim: Any, num_head: Any, *args: Any, **kwargs: Any) -> int:
    b, l, e = query
    s = key[1]
    return 4 * b * l * e * e + 4 * b * s * e * e + 4 * b * l * s * e


def _cpu_sdpa_flops(query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> int:
    if HAS_TORCH and sdpa_flop_count is not None:
        return sdpa_flop_count(query, key, value)
    return 0


_CUSTOM_FLOP_FORMULAS: Dict[Any, Callable] = {}
if HAS_TORCH and aten is not None:
    for op, fn in [
        (getattr(aten, "_native_multi_head_attention", None), _native_mha_flops),
        (getattr(aten, "_scaled_dot_product_flash_attention_for_cpu", None), _cpu_sdpa_flops),
    ]:
        if op is not None:
            _CUSTOM_FLOP_FORMULAS[op] = fn

_ANALYTIC_FLOPS: Dict[str, float] = {
    "BatchNorm1d": 2.0, "BatchNorm2d": 2.0, "BatchNorm3d": 2.0,
    "LayerNorm": 5.0, "RMSNorm": 4.0, "ReLU": 1.0, "GELU": 8.0,
    "SiLU": 4.0, "Sigmoid": 4.0, "MaxPool2d": 1.0, "AvgPool2d": 1.0,
}


def _iter_tensors(obj: Any) -> Generator[Any, None, None]:
    if not HAS_TORCH:
        return
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_tensors(item)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_tensors(v)


def _tensor_bytes(obj: Any) -> int:
    return sum(t.numel() * t.element_size() for t in _iter_tensors(obj))


def run_model(model: Any, inputs: Any) -> Any:
    """Forward-pass dispatch handling inputs as Tensor, tuple, or dict."""
    if isinstance(inputs, dict):
        return model(**inputs)
    if isinstance(inputs, (tuple, list)):
        return model(*inputs)
    return model(inputs)


class FlopsCalculator:
    """Calculates parameters and theoretical FLOPs for leaf modules."""

    @staticmethod
    def count_parameters(module: Any) -> int:
        """Count trainable and non-trainable parameters in a module."""
        if not HAS_TORCH or not isinstance(module, nn.Module):
            return 0
        return sum(p.numel() for p in module.parameters())

    @staticmethod
    def estimate_module_flops(module: Any, input_shape: Tuple[int, ...], output_shape: Tuple[int, ...]) -> int:
        """Analytical FLOPs estimation for standard Conv2d, Linear, and normalization layers."""
        if not HAS_TORCH or not isinstance(module, nn.Module):
            return 0
        mod_type = type(module).__name__
        if mod_type == "Linear" and len(output_shape) >= 2 and hasattr(module, "in_features"):
            batch_elements = 1
            for dim in output_shape[:-1]:
                batch_elements *= dim
            return 2 * batch_elements * module.in_features * module.out_features
        if mod_type == "Conv2d" and len(output_shape) == 4 and len(input_shape) == 4:
            b, c_out, h_out, w_out = output_shape
            c_in = input_shape[1]
            k_h, k_w = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)
            groups = getattr(module, "groups", 1)
            return 2 * b * c_out * h_out * w_out * (c_in // groups) * k_h * k_w
        if mod_type == "MultiheadAttention" and len(input_shape) >= 3:
            b, l, e = input_shape[:3]
            return 8 * b * l * e * e + 4 * b * l * l * e
        return 0


def select_targets(
    model: Any,
    exclude_types: Optional[Tuple[type, ...]] = None,
    atomic_types: Optional[Tuple[type, ...]] = None,
) -> List[Tuple[str, Any]]:
    """Select target layers: atomic modules (e.g. MultiheadAttention) or leaf modules, skipping children."""
    if not HAS_TORCH or not isinstance(model, nn.Module):
        return []
    exclude = exclude_types or (nn.Dropout, nn.Identity)
    atomic = atomic_types or ((nn.MultiheadAttention,) if HAS_TORCH else ())
    targets: List[Tuple[str, Any]] = []
    atomic_prefixes: List[str] = []
    for name, module in model.named_modules():
        if any(p == "" or name.startswith(p + ".") for p in atomic_prefixes):
            continue
        if isinstance(module, atomic):
            atomic_prefixes.append(name)
        elif len(list(module.children())) > 0:
            continue
        if isinstance(module, exclude):
            continue
        targets.append((name or "<root>", module))
    return targets


def _storage_ptrs(obj: Any) -> Dict[int, int]:
    """Map storage pointer -> version counter for every tensor in obj."""
    ptrs: Dict[int, int] = {}
    for t in _iter_tensors(obj):
        try:
            ptrs[t.untyped_storage().data_ptr()] = t._version
        except Exception:
            continue
    return ptrs


def _access_kind(before: Dict[int, int], inp: Any, out: Any) -> str:
    """'view' when the output only aliases unmodified inputs (no kernel runs), 'inplace' when it
    aliases an input the layer wrote to, otherwise 'new'. In-place still reads and writes every byte."""
    out_ptrs = _storage_ptrs(out)
    if not out_ptrs or not set(out_ptrs) <= set(before):
        return "new"
    after = _storage_ptrs(inp)
    return "inplace" if any(after.get(k, v) != v for k, v in before.items()) else "view"


def _call_record(mod: Any, inp: Any, out: Any, access: str, p_bytes: int) -> Dict[str, Any]:
    """Bytes and shapes moved by one forward call of a layer."""
    b_in, b_out = _tensor_bytes(inp), _tensor_bytes(out)
    if access == "view":
        b_in = b_out = 0
    if HAS_TORCH and isinstance(mod, nn.Embedding):
        p_bytes = b_out  # a lookup reads only the gathered rows, not the whole table
    return {
        "bytes_in": b_in, "bytes_out": b_out, "bytes_params": p_bytes, "access": access,
        "numel_out": sum(t.numel() for t in _iter_tensors(out)),
        "input_shape": tuple(inp[0].shape) if inp and hasattr(inp[0], "shape") else (),
        "output_shape": tuple(out.shape) if hasattr(out, "shape") else (),
    }


def _split_counted(mod: Any, calls: List[Dict[str, Any]], counted: float) -> List[float]:
    """Spread a module's FlopCounter total over its calls, weighted by each call's own size."""
    if len(calls) == 1:
        return [counted]
    w = [float(FlopsCalculator.estimate_module_flops(mod, c["input_shape"], c["output_shape"])) or float(c["numel_out"])
         for c in calls]
    total = sum(w)
    return [counted * x / total for x in w] if total > 0 else [counted / len(calls)] * len(calls)


def analyze_layers(model: Any, inputs: Any, exclude_types: Optional[Tuple[type, ...]] = None) -> pd.DataFrame:
    """One forward pass; one row per (layer, call_index) with FLOPs and bytes of that exact call.

    A module reused at several sizes (ResNet's shared ReLU, YOLO's shared SiLU) gets one row per call,
    so roofline pairs each call's bytes with that call's own measured time.
    """
    if not HAS_TORCH or not isinstance(model, nn.Module):
        return pd.DataFrame()

    targets = select_targets(model, exclude_types=exclude_types)
    calls: Dict[str, List[Dict[str, Any]]] = {}
    pending: Dict[str, List[Dict[int, int]]] = {}
    handles = []

    def _make_hooks(name: str, mod: Any) -> Tuple[Callable, Callable]:
        p_bytes = sum(p.numel() * p.element_size() for p in mod.parameters())
        def _pre(m: Any, inp: Any) -> None:
            pending.setdefault(name, []).append(_storage_ptrs(inp))
        def _post(m: Any, inp: Any, out: Any) -> None:
            before = pending[name].pop() if pending.get(name) else {}
            calls.setdefault(name, []).append(_call_record(mod, inp, out, _access_kind(before, inp, out), p_bytes))
        return _pre, _post

    for name, module in targets:
        pre, post = _make_hooks(name, module)
        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post))

    was_training = model.training
    model.eval()
    counts: Dict[str, Dict[str, Any]] = {}
    try:
        if HAS_FLOP_COUNTER and FlopCounterMode is not None:
            with torch.no_grad(), FlopCounterMode(display=False, custom_mapping=_CUSTOM_FLOP_FORMULAS) as counter:
                run_model(model, inputs)
            counts = counter.get_flop_counts()
        else:
            with torch.no_grad():
                run_model(model, inputs)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    root = type(model).__name__
    rows: List[Dict[str, Any]] = []
    for name, mod in targets:
        recs = calls.get(name)
        if not recs:
            continue
        layer_type = type(mod).__name__
        key = root if name == "<root>" else f"{root}.{name}"
        counted = float(sum(counts.get(key, {}).values()))
        counted_split = _split_counted(mod, recs, counted) if counted > 0 else []
        for i, c in enumerate(recs):
            if counted_split:
                flops, source = counted_split[i], "counter"
            elif layer_type in _ANALYTIC_FLOPS:
                flops, source = _ANALYTIC_FLOPS[layer_type] * c["numel_out"], "analytic"
            else:
                est = float(FlopsCalculator.estimate_module_flops(mod, c["input_shape"], c["output_shape"]))
                flops, source = (est, "analytic") if est > 0 else (0.0, "none")
            b_total = c["bytes_in"] + c["bytes_out"] + c["bytes_params"]
            rows.append({
                "layer_name": name, "layer_type": layer_type, "call_index": i, "n_calls": len(recs),
                "flops": flops, "flops_source": source, "access": c["access"],
                "bytes_in": c["bytes_in"], "bytes_out": c["bytes_out"], "bytes_params": c["bytes_params"],
                "bytes_total": b_total,
                "arithmetic_intensity": flops / b_total if b_total > 0 else 0.0,
            })

    df = pd.DataFrame(rows)
    df.attrs["global_flops"] = float(sum(counts.get("Global", {}).values()))
    return df


def model_total_flops(analysis: pd.DataFrame, source: str = "counter") -> float:
    """Sum total FLOPs across entire model forward pass."""
    if analysis.empty:
        return 0.0
    df = analysis if source == "all" else analysis[analysis["flops_source"] == source]
    if "call_index" in df.columns:
        return float(df["flops"].sum())
    return float((df["flops"] * df["n_calls"]).sum())
