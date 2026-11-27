"""Atomic artifact persistence, hashing, and 6-condition resume logic for TN8."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

from src.model.tn8_schema import REQUIRED_COMPLETE_ARTIFACTS


def compute_config_hash(config: Dict[str, Any]) -> str:
    """Compute deterministic SHA-256 hash (16 hex chars) for a run config."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def compute_env_fingerprint(env_meta: Dict[str, Any]) -> str:
    """Compute deterministic hardware/software fingerprint for resume & CH10 matching."""
    key_fields = {
        "python_version": env_meta.get("python_version"),
        "torch_version": env_meta.get("torch_version"),
        "cuda_version": env_meta.get("cuda_version"),
        "cudnn_version": env_meta.get("cudnn_version"),
        "gpu_name": env_meta.get("gpu_name"),
        "compute_capability": env_meta.get("compute_capability"),
        "driver_version": env_meta.get("driver_version"),
        "cpu_brand": env_meta.get("cpu_brand"),
        "tf32_matmul": env_meta.get("tf32_matmul"),
        "tf32_cudnn": env_meta.get("tf32_cudnn"),
        "git_commit": env_meta.get("git_commit"),
    }
    canonical = json.dumps(key_fields, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    """Write JSON atomically via temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def atomic_write_csv(
    path: Path, fieldnames: Iterable[str], rows: Iterable[Dict[str, Any]]
) -> None:
    """Write CSV atomically via temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    fields = list(fieldnames)
    with open(tmp_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    """Return parsed JSON dict or None if missing/empty/corrupt."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _count_csv_rows(path: Path) -> int:
    """Count non-header CSV rows, returning -1 if missing or unreadable."""
    if not path.exists() or path.stat().st_size == 0:
        return -1
    try:
        with open(path, "r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header:
                return -1
            return sum(1 for _ in reader)
    except Exception:
        return -1


def should_skip_run(
    run_dir: Path,
    expected_config_hash: str,
    expected_env_fingerprint: Optional[str] = None,
    min_measure_iters: int = 50,
) -> Tuple[bool, str]:
    """Validate all 6 completion conditions before skipping an existing TN8 run."""
    complete_data = _read_json_safe(run_dir / "complete.json")
    if complete_data is None:
        return False, "missing_or_invalid_complete_json"

    manifest = _read_json_safe(run_dir / "manifest.json")
    if manifest is None:
        return False, "missing_or_invalid_manifest"

    status = manifest.get("status")
    if status == "unsupported":
        if manifest.get("config_hash") != expected_config_hash:
            return False, "config_hash_mismatch"
        return True, "already_marked_unsupported"

    if status != "complete":
        return False, f"manifest_status_is_{status}"

    if manifest.get("config_hash") != expected_config_hash:
        return False, "config_hash_mismatch"

    if expected_env_fingerprint and manifest.get("env_fingerprint") != expected_env_fingerprint:
        return False, "env_fingerprint_mismatch"

    for artifact in REQUIRED_COMPLETE_ARTIFACTS:
        art_path = run_dir / artifact
        if artifact.endswith(".json"):
            if _read_json_safe(art_path) is None:
                return False, f"invalid_or_missing_{artifact}"
        elif artifact.endswith(".csv"):
            rows = _count_csv_rows(art_path)
            if rows < 0 or (artifact == "resources.csv" and rows == 0):
                # resources.csv may have 0 rows only on ultra-fast runs if unthreaded,
                # so require readable header (>=0) for resources, and >= min_measure_iters for benchmark.csv
                if rows < 0:
                    return False, f"invalid_or_missing_{artifact}"

    bench_rows = _count_csv_rows(run_dir / "benchmark.csv")
    if bench_rows < min_measure_iters:
        return False, f"incomplete_benchmark_csv_{bench_rows}_lt_{min_measure_iters}"

    return True, "complete_verified"
