"""Tra số trong dict so_lieu.all_data(); thiếu số thì trả None để slide ghi rõ "chưa có số"."""

from __future__ import annotations

from typing import Any, Dict, Optional

from bieu_do import fmt

MISSING = '<span class="mut">chưa có số</span>'


def t8(D: Dict[str, Any], model: str, bs: int, prec: str, variant: str, key: str) -> Optional[float]:
    s = D["tn8"].get(f"{model}/bs{bs}_{prec}_{variant}")
    v = s.get(key) if s else None
    return float(v) if isinstance(v, (int, float)) else None


def num(v: Optional[float], nd: int = 1, unit: str = "") -> str:
    return MISSING if v is None else fmt(v, nd) + ("" if unit in ("", "%") else " ") + unit


def vk(D: Dict[str, Any], model: str, bs: int, prec: str, variant: str) -> Optional[Dict[str, float]]:
    """Một dòng T1.6 (tv1_variant_kernels.csv) đổi sang số."""
    for r in D["variant_kernels"]:
        if (r["model"], int(r["batch_size"]), r["precision"], r["variant"]) == (model, bs, prec, variant):
            return {k: float(v) for k, v in r.items() if k not in ("model", "precision", "variant") and v not in ("", None)}
    return None


def speed(a: Optional[float], b: Optional[float]) -> str:
    return MISSING if not a or not b else f"{fmt(a / b, 2)}×"


def hot(D: Dict[str, Any], model: str, bs: int, prec: str, variant: str) -> bool:
    """Lượt TN8 bị hạ xung thật: cờ NVML có bit 8 (phần cứng), 32 (nhiệt phần mềm) hay 64 (nhiệt phần cứng).
    Cờ 1 (GPU rảnh) và 4 (trần công suất phần mềm, laptop luôn bật) không tính."""
    s = D["tn8"].get(f"{model}/bs{bs}_{prec}_{variant}") or {}
    return any(int(r) & (8 | 32 | 64) for r in s.get("throttle_reasons") or [])
