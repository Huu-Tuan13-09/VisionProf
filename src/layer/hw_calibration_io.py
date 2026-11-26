"""Summary, save/load of hw_calibration.json and conversion to HardwareSpec (T1.2)."""

import json
import logging
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from src.layer.hw_specs import HardwareSpec

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
KNEE_DROP_RATIO = 0.75  # a size is "past the knee" when GB/s falls below 75% of the plateau


def spread_pct(values: Sequence[float]) -> float:
    """(max - min) / median * 100 of repeated measurements; 0 when fewer than 2 values."""
    vals = [float(v) for v in values if v is not None]
    if len(vals) < 2:
        return 0.0
    med = statistics.median(vals)
    return (max(vals) - min(vals)) / med * 100.0 if med > 0 else 0.0


def find_l2_knee(points: List[Dict[str, float]]) -> Optional[int]:
    """
    Working-set bytes (src + dst) of the first copy size past the L2 -> DRAM knee.

    The knee is the first point after the GB/s peak that falls below KNEE_DROP_RATIO x peak
    and stays below it for every larger size. Returns None when no clear drop is seen.
    """
    pts = sorted(points, key=lambda p: p["working_set_bytes"])
    if len(pts) < 3:
        return None
    gbs = [p["gbs"] for p in pts]
    i_max = max(range(len(gbs)), key=gbs.__getitem__)
    limit = KNEE_DROP_RATIO * gbs[i_max]
    for j in range(i_max + 1, len(pts)):
        if all(g < limit for g in gbs[j:]):
            return int(pts[j]["working_set_bytes"])
    return None


def _median_in(points: List[Dict[str, float]], lo: float, hi: float, key: str = "gbs") -> Optional[float]:
    vals = [p[key] for p in points if lo <= p["working_set_bytes"] <= hi]
    return float(statistics.median(vals)) if vals else None


def l2_dram_from_curve(points: List[Dict[str, float]], boundary: float) -> Dict[str, Optional[float]]:
    """L2 = median GB/s for working sets in [boundary/8, boundary/2]; DRAM = median for >= 8 x boundary."""
    return {
        "l2_gbs": _median_in(points, boundary / 8.0, boundary / 2.0),
        "dram_gbs": _median_in(points, boundary * 8.0, float("inf")),
    }


def summarize_bandwidth(runs: List[List[Dict[str, float]]], l2_reported: Optional[int]) -> Dict[str, Any]:
    """Merge the copy sweeps of every repeat: median curve, knee, L2/DRAM plateaus and their spread."""
    sizes = [p["size_bytes"] for p in runs[0]]
    points = []
    for i, size in enumerate(sizes):
        reps = [run[i]["gbs"] for run in runs]
        points.append({
            "size_bytes": int(size),
            "working_set_bytes": int(runs[0][i]["working_set_bytes"]),
            "copies_per_interval": int(runs[0][i]["copies_per_interval"]),
            "gbs": float(statistics.median(reps)),
            "repeats": [round(r, 2) for r in reps],
            "spread_pct": round(spread_pct(reps), 2),
        })
    knee = find_l2_knee(points)
    if knee is not None:
        boundary, source = float(knee), "measured_knee"
    elif l2_reported:
        boundary, source = float(l2_reported), "reported_l2"
    else:
        boundary, source = 32.0 * 2**20, "default_32mb"
    per_rep = [l2_dram_from_curve([{**p, "gbs": run[i]["gbs"]} for i, p in enumerate(points)], boundary) for run in runs]
    merged = l2_dram_from_curve(points, boundary)
    return {
        "op": "copy_",
        "bytes_counted": "read + write (2 x size)",
        "l2_cache_bytes_reported": l2_reported,
        "l2_knee_bytes": knee,
        "l2_knee_last_fit_bytes": max((p["working_set_bytes"] for p in points if p["working_set_bytes"] < knee),
                                      default=None) if knee else None,
        "boundary_source": source,
        "boundary_bytes": int(boundary),
        "l2_gbs": merged["l2_gbs"],
        "l2_gbs_spread_pct": round(spread_pct([r["l2_gbs"] for r in per_rep if r["l2_gbs"]]), 2),
        "dram_gbs": merged["dram_gbs"],
        "dram_gbs_spread_pct": round(spread_pct([r["dram_gbs"] for r in per_rep if r["dram_gbs"]]), 2),
        "points": points,
    }


def summarize_compute(n: int, flop: float, gflops_runs: List[float]) -> Dict[str, Any]:
    """Median GFLOP/s over repeats (each repeat is already the P50 of its iterations)."""
    return {
        "n": n,
        "flop": flop,
        "gflops": float(statistics.median(gflops_runs)),
        "repeats": [round(g, 1) for g in gflops_runs],
        "spread_pct": round(spread_pct(gflops_runs), 2),
    }


def summarize_floor(floors: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Median of each event-floor field over repeats, plus the spread of min_meaningful_us."""
    out: Dict[str, Any] = {}
    for k, v in floors[0].items():
        vals = [f[k] for f in floors]
        out[k] = None if v is None else all(vals) if isinstance(v, bool) else statistics.median(vals)
    out["min_meaningful_us_spread_pct"] = round(spread_pct([f["min_meaningful_us"] for f in floors]), 2)
    return out


def describe(data: Dict[str, Any]) -> str:
    """One-line human summary of a calibration result."""
    def fmt(v: Optional[float]) -> str:
        return f"{v:.0f}" if v else "n/a"

    bw, cp = data["bandwidth"], data["compute"]
    tf32 = cp.get("tf32")
    return (f"fp32 {fmt(cp['fp32']['gflops'])}, tf32 {fmt(tf32['gflops'] if tf32 else None)}, "
            f"fp16 {fmt(cp['fp16']['gflops'] if cp['fp16'] else None)} GFLOP/s | "
            f"L2 {fmt(bw['l2_gbs'])}, DRAM {fmt(bw['dram_gbs'])} GB/s ({bw['boundary_source']}) | "
            f"floor {data['event_floor']['min_meaningful_us']:.2f} us | max spread {data['max_spread_pct']:.2f}% "
            f"stable={data['stable']} throttled={data['throttled']} power_capped={data.get('power_capped')} "
            f"gpu_shared={data.get('gpu_shared')}")


def save_calibration(data: Dict[str, Any], path: Union[str, Path]) -> Path:
    """Write the calibration dict as indented JSON, creating parent folders."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_calibration(path: Union[str, Path]) -> Dict[str, Any]:
    """Read hw_calibration.json and check its schema version."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported hw_calibration schema_version: {data.get('schema_version')}")
    return data


def spec_from_calibration(source: Union[str, Path, Dict[str, Any]]) -> HardwareSpec:
    """Build a HardwareSpec from measured ceilings (FP16 falls back to FP32 when not measured)."""
    data = source if isinstance(source, dict) else load_calibration(source)
    fp32 = data["compute"]["fp32"]["gflops"]
    fp16_block = data["compute"].get("fp16")
    fp16 = fp16_block["gflops"] if fp16_block else fp32
    tf32_block = data["compute"].get("tf32")  # absent in files measured before T1.5
    bw_block = data["bandwidth"]
    bw = bw_block["dram_gbs"] or bw_block["points"][-1]["gbs"]
    env = data.get("env", {})
    l2_bytes = bw_block.get("l2_cache_bytes_reported") or bw_block.get("l2_knee_bytes")  # CPU: LLC from the knee
    return HardwareSpec(
        hw_id=data["hw_id"],
        name=data["device_name"],
        peak_gflops_fp32=float(fp32),
        peak_gflops_fp16=float(fp16),
        bandwidth_gbs=float(bw),
        source="measured",
        peak_gflops_tf32=float(tf32_block["gflops"]) if tf32_block else None,
        l2_bandwidth_gbs=float(bw_block["l2_gbs"]) if bw_block.get("l2_gbs") else None,
        l2_bytes=int(l2_bytes) if l2_bytes else None,
        compute_capability=env.get("compute_capability"),
        event_floor_us=data.get("event_floor", {}).get("min_meaningful_us"),
        dram_theory_gbs=dram_theory_under_load(data),
        fp32_theory_gflops=fp32_theory_under_load(data),
    )


FP32_LANES_PER_SM = {"7.0": 64, "7.5": 64, "8.0": 64, "8.6": 128, "8.7": 128, "8.9": 128, "9.0": 128}


def fp32_theory_under_load(data: Dict[str, Any]) -> Optional[float]:
    """Physical FP32 peak: SMs x FP32 lanes per SM x 2 (FMA) x the SM clock NVML saw after the GEMMs."""
    env = data.get("env", {})
    lanes = FP32_LANES_PER_SM.get(str(env.get("compute_capability")))
    clocks = [s.get("after_gemm", {}).get("sm_clock_mhz") for s in data.get("gpu_state", [])]
    clocks = [c for c in clocks if c]
    if not lanes or not env.get("sm_count") or not clocks:
        return None
    return env["sm_count"] * lanes * 2 * max(clocks) / 1e3


def dram_theory_under_load(data: Dict[str, Any]) -> Optional[float]:
    """Theoretical DRAM GB/s at the memory clock NVML saw during the copy sweep (laptops downclock it)."""
    env = data.get("env", {})
    theory, max_mhz = env.get("bw_theory_gbs"), env.get("mem_clock_mhz")
    loaded = [s.get("after_copy", {}).get("mem_clock_mhz") for s in data.get("gpu_state", [])]
    loaded = [m for m in loaded if m]
    if not theory or not max_mhz:
        return None
    return float(theory) * (statistics.median(loaded) / float(max_mhz) if loaded else 1.0)


def compare_calibrations(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Percent difference (b vs a) of the headline numbers of two calibration runs."""
    def pct(x: Optional[float], y: Optional[float]) -> Optional[float]:
        return round((y - x) / x * 100.0, 2) if x and y is not None else None

    def block_pct(key: str) -> Optional[float]:
        x, y = a["compute"].get(key), b["compute"].get(key)
        return pct(x["gflops"], y["gflops"]) if x and y else None

    return {
        "fp32_gflops_pct": pct(a["compute"]["fp32"]["gflops"], b["compute"]["fp32"]["gflops"]),
        "tf32_gflops_pct": block_pct("tf32"),
        "fp16_gflops_pct": block_pct("fp16"),
        "l2_gbs_pct": pct(a["bandwidth"]["l2_gbs"], b["bandwidth"]["l2_gbs"]),
        "dram_gbs_pct": pct(a["bandwidth"]["dram_gbs"], b["bandwidth"]["dram_gbs"]),
        "event_floor_us_pct": pct(a["event_floor"]["min_meaningful_us"], b["event_floor"]["min_meaningful_us"]),
    }
