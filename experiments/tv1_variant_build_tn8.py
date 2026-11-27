"""T1.6 với cách dựng biến thể của TN8 (T2.2, Trí): cùng trọng số đã train, dữ liệu thật và
`prepare_variant`, để số kernel ứng đúng biến thể mà TN8 đo thời gian."""

from __future__ import annotations

import time

import torch

from src.model.tn8_runner import _load_real_bundle
from src.model.tn8_schema import TN8Config
from src.model.variants import prepare_variant
from src.zoo import get_model_adapter
from src.zoo.datasets import build_benchmark_batch


def build_step_tn8(name: str, bs: int, prec: str, variant: str, n_warmup: int, warmup_s: float):
    """(step callable, seconds spent compiling / capturing, objects to keep alive), warmed up like build_step."""
    cfg = TN8Config(model=name, device="cuda", batch_size=bs, precision=prec, variant=variant,
                    seq_len=128 if name == "bert_base" else None)
    batch = build_benchmark_batch(_load_real_bundle(cfg), bs)
    model = get_model_adapter(name).load("cuda", precision=prec, weights_mode="pretrained")
    t0 = time.perf_counter()
    ctx = prepare_variant(model=model, sample_inputs=batch, variant=variant, device="cuda",
                          model_name=name, precision=prec, warmup_iters=n_warmup)
    step = ctx.forward_fn
    step()  # compile: first call compiles; cuda_graph: replay of the captured graph
    torch.cuda.synchronize()
    build_s = ctx.compile_s if ctx.compile_s is not None else time.perf_counter() - t0
    t0, i = time.perf_counter(), 0
    while i < n_warmup or time.perf_counter() - t0 < warmup_s:
        step()
        torch.cuda.synchronize()
        i += 1
    return step, build_s, (ctx, model, batch)
