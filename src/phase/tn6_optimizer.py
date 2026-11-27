"""TN6 v2 Optimizer & Mixed Precision benchmark runner (T3.3).

Compares AdamW variants (default, foreach=True, fused=True) with and without
torch.amp.autocast using interleaved A-B rounds, 95% bootstrap CIs for both
optimizer_ms and full step_ms, and dual-clock PhaseProfilerPlugin breakdown.
"""

import argparse
import gc
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.analyzer.ab_testing import ABComparisonEngine
from src.core.paths import sanitize_name
from src.model.env import save_env_metadata
from src.phase.plugin import PhaseProfilerPlugin
from src.phase.tn6_steps import (
    build_variant_specs,
    create_adamw,
    resolve_torch_device,
    run_training_step,
)
from src.zoo import get_model_adapter

logger = logging.getLogger(__name__)


def _measure_variant_round(
    model_name: str,
    device: str,
    torch_dev: str,
    batch_size: int,
    seq_len: int,
    opt_mode: str,
    use_amp: bool,
    warmup: int,
    measure: int,
    phase_out_dir: Optional[Path] = None,
) -> Tuple[List[float], List[float], float]:
    """Run warmup + clean timed steps (+ optional dual-clock breakdown) for one variant."""
    import torch

    adapter = get_model_adapter(model_name)
    model = adapter.load(device=device, precision="fp32")
    model.train()
    batch = adapter.make_input(batch_size=batch_size, device=device, precision="fp32", seq_len=seq_len)
    optimizer = create_adamw(model.parameters(), opt_mode=opt_mode)
    scaler = torch.amp.GradScaler("cuda") if (use_amp and torch_dev == "cuda") else None

    if torch_dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for _ in range(warmup):
        run_training_step(adapter, model, batch, optimizer, torch_dev, use_amp, scaler, timer=None)

    step_times: List[float] = []
    opt_times: List[float] = []
    for _ in range(measure):
        s_ms, o_ms = run_training_step(
            adapter, model, batch, optimizer, torch_dev, use_amp, scaler, timer=None
        )
        step_times.append(s_ms)
        opt_times.append(o_ms)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch_dev == "cuda" else 0.0
    )

    if phase_out_dir is not None:
        plugin = PhaseProfilerPlugin(sync_mode=False)
        plugin.attach(model, device=device)
        for i in range(measure):
            plugin.start(i)
            run_training_step(
                adapter, model, batch, optimizer, torch_dev, use_amp, scaler, timer=plugin.timer
            )
            plugin.stop()
        plugin.save(phase_out_dir)

    del model, optimizer, scaler
    gc.collect()
    if torch_dev == "cuda":
        torch.cuda.empty_cache()

    return step_times, opt_times, peak_vram_mb


def run_tn6_v2_experiment(
    model_name: str = "resnet50",
    device: str = "colab_t4",
    batch_size: int = 32,
    seq_len: int = 128,
    warmup: int = 5,
    measure: int = 30,
    rounds: int = 3,
    results_dir: Optional[Path] = None,
    drive_dir: Optional[Path] = None,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Run TN6 v2 AdamW (default/foreach/fused) x (fp32/autocast) with A/B bootstrap CI."""
    results_base = Path(results_dir) if results_dir else Path("results")
    suite_dir = (
        results_base / sanitize_name(device) / sanitize_name(model_name) / "TN6" / f"bs{batch_size}_tn6_v2"
    )
    report_path = suite_dir / "tn6_v2_report.json"
    if skip_existing and report_path.exists():
        logger.info("Skipping %s TN6 v2 — tn6_v2_report.json already exists.", model_name)
        return json.loads(report_path.read_text(encoding="utf-8"))

    suite_dir.mkdir(parents=True, exist_ok=True)
    save_env_metadata(suite_dir / "env.json", target_device=device)

    torch_dev = resolve_torch_device(device)
    specs = build_variant_specs(torch_dev)
    step_rounds: Dict[str, List[List[float]]] = {lbl: [] for lbl, _, _ in specs}
    opt_rounds: Dict[str, List[List[float]]] = {lbl: [] for lbl, _, _ in specs}
    peak_vram: Dict[str, float] = {}

    for r_idx in range(rounds):
        for label, opt_mode, use_amp in specs:
            phase_dir = (suite_dir / label) if r_idx == 0 else None
            try:
                s_ms, o_ms, vram = _measure_variant_round(
                    model_name, device, torch_dev, batch_size, seq_len,
                    opt_mode, use_amp, warmup, measure, phase_out_dir=phase_dir,
                )
                step_rounds[label].append(s_ms)
                opt_rounds[label].append(o_ms)
                peak_vram[label] = max(peak_vram.get(label, 0.0), vram)
                logger.info(
                    "Round %d/%d [%s] step_med=%.3f ms opt_med=%.3f ms",
                    r_idx + 1, rounds, label, sorted(s_ms)[len(s_ms) // 2], sorted(o_ms)[len(o_ms) // 2],
                )
            except Exception as exc:
                logger.warning("Variant %s failed in round %d: %s", label, r_idx + 1, exc)

    baseline_lbl = specs[0][0]
    base_step = step_rounds[baseline_lbl]
    base_opt = opt_rounds[baseline_lbl]
    comparisons: Dict[str, Any] = {}
    for label, _, _ in specs:
        if not step_rounds[label] or not base_step:
            continue
        comparisons[label] = {
            "peak_vram_mb": peak_vram.get(label, 0.0),
            "step": ABComparisonEngine.compare_interleaved(base_step, step_rounds[label]),
            "optimizer": ABComparisonEngine.compare_interleaved(base_opt, opt_rounds[label]),
        }

    report = {
        "model": model_name,
        "device": device,
        "batch_size": batch_size,
        "warmup": warmup,
        "measure_per_round": measure,
        "rounds": rounds,
        "baseline": baseline_lbl,
        "comparisons": comparisons,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if drive_dir is not None:
        dest = drive_dir / suite_dir.relative_to(results_base)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(suite_dir, dest, dirs_exist_ok=True)
        logger.info("Synced %s -> %s", suite_dir, dest)

    return report


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for TN6 v2 optimizer & AMP benchmark."""
    p = argparse.ArgumentParser(description="T3.3: TN6 v2 AdamW & autocast A/B profiling")
    p.add_argument("--device", default="colab_t4")
    p.add_argument("--model", default="resnet50")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--measure", type=int, default=30)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--drive-dir", type=Path, default=None)
    p.add_argument("--no-skip", action="store_true")
    return p.parse_args()


def main() -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    run_tn6_v2_experiment(
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        warmup=args.warmup,
        measure=args.measure,
        rounds=args.rounds,
        results_dir=args.results_dir,
        drive_dir=args.drive_dir,
        skip_existing=not args.no_skip,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
