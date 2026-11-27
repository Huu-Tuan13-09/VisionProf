"""TN8 data contracts and schema definitions (tn8-v1)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = "tn8-v1"

REQUIRED_COMPLETE_ARTIFACTS = (
    "manifest.json",
    "config.json",
    "env.json",
    "benchmark.csv",
    "summary.json",
    "resources.csv",
    "energy.json",
    "validation.json",
    "complete.json",
)


@dataclass
class TN8Config:
    """Configuration for a single TN8 benchmark run."""

    model: str
    device: str
    batch_size: int
    precision: str = "fp32"
    precision_mode: str = "model_half"
    variant: str = "eager"
    seq_len: Optional[int] = None
    weights_mode: str = "pretrained"
    warmup_iters: int = 15
    measure_iters: int = 50
    energy_min_duration_s: float = 10.0
    experiment: str = "TN8"
    with_trace: bool = False
    checkpoint_id: Optional[str] = None
    checkpoint_revision: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)


@dataclass
class EnergyResult:
    """Energy measurement output for a TN8 run."""

    method: str  # "nvml_total_energy" | "power_integration" | "unsupported"
    duration_s: float
    total_samples: int
    iters_executed: int
    energy_j: Optional[float] = None
    avg_power_w: Optional[float] = None
    energy_j_per_sample: Optional[float] = None
    fps_per_watt: Optional[float] = None
    power_samples_count: int = 0
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert energy result to dictionary."""
        return asdict(self)


@dataclass
class ValidationResult:
    """Output equivalence validation against original eager FP32 baseline."""

    passed: bool
    metric_name: str
    dataset_name: str
    sample_count: int
    sample_list_hash: str
    baseline_score: Optional[float] = None
    variant_score: Optional[float] = None
    score_drop: Optional[float] = None
    map50_baseline: Optional[float] = None
    map50_variant: Optional[float] = None
    map50_drop: Optional[float] = None
    agreement_pct: Optional[float] = None
    cosine_similarity: Optional[float] = None
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert validation result to dictionary."""
        return asdict(self)


@dataclass
class TN8Summary:
    """Canonical summary schema (tn8-v1) written only for complete runs."""

    schema_version: str
    model: str
    device: str
    experiment: str
    batch_size: int
    precision: str
    precision_mode: str
    variant: str
    weights_mode: str
    seq_len: Optional[int]
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    tail_ratio: float
    throughput_fps: float
    throughput_p50_fps: float
    peak_vram_mb: Optional[float] = None
    peak_rss_mb: Optional[float] = None
    compile_s: Optional[float] = None
    capture_s: Optional[float] = None
    recompile_count: Optional[int] = None
    gpu_busy_ms: Optional[float] = None
    gpu_idle_pct: Optional[float] = None
    gpu_idle_reason: Optional[str] = None
    energy_j: Optional[float] = None
    energy_j_per_sample: Optional[float] = None
    avg_power_w: Optional[float] = None
    fps_per_watt: Optional[float] = None
    energy_method: Optional[str] = None
    throttled: Optional[bool] = None
    throttle_reasons: List[int] = field(default_factory=list)
    validation_passed: Optional[bool] = None
    agreement_pct: Optional[float] = None
    score_drop: Optional[float] = None
    config_hash: Optional[str] = None
    env_fingerprint: Optional[str] = None
    session_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert summary to dictionary."""
        return asdict(self)


@dataclass
class ManifestRecord:
    """Run lifecycle manifest (complete | unsupported | failed)."""

    schema_version: str
    status: str  # "complete" | "unsupported" | "failed"
    config_hash: str
    env_fingerprint: str
    session_id: str
    timestamp_utc: str
    reason: Optional[str] = None
    artifacts: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert manifest to dictionary."""
        return asdict(self)


@dataclass
class RoundRecord:
    """Single A-B-A-B confirmatory round record."""

    comparison_id: str
    model: str
    device: str
    baseline_variant: str
    treatment_variant: str
    round_index: int
    sequence_position: int
    baseline_median_ms: float
    treatment_median_ms: float
    baseline_p99_ms: float
    treatment_p99_ms: float
    baseline_fps: float
    treatment_fps: float
    throttled: bool
    session_id: str
    env_fingerprint: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert round record to dictionary."""
        return asdict(self)
