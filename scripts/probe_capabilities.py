#!/usr/bin/env python3
"""Colab T4 / host capability probe for VisionProf TN8."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("visionprof.probe")


def _probe_nvml(dry_run: bool = False) -> Dict[str, Any]:
    """Probe NVML metrics and energy counter availability."""
    if dry_run:
        return {"supported": False, "reason": "dry_run_mode"}
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")

        def _try(fn: Any, *args: Any) -> Dict[str, Any]:
            try:
                val = fn(*args)
                return {"supported": True, "sample": str(val)}
            except Exception as exc:
                return {"supported": False, "reason": str(exc)}

        result = {
            "supported": True,
            "device_name": name,
            "uuid": _try(pynvml.nvmlDeviceGetUUID, handle),
            "power_mw": _try(pynvml.nvmlDeviceGetPowerUsage, handle),
            "total_energy_mj": _try(pynvml.nvmlDeviceGetTotalEnergyConsumption, handle),
            "sm_clock_mhz": _try(
                pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_SM
            ),
            "mem_clock_mhz": _try(
                pynvml.nvmlDeviceGetClockInfo, handle, pynvml.NVML_CLOCK_MEM
            ),
            "temp_c": _try(
                pynvml.nvmlDeviceGetTemperature, handle, pynvml.NVML_TEMPERATURE_GPU
            ),
            "throttle_reasons": _try(
                pynvml.nvmlDeviceGetCurrentClocksThrottleReasons, handle
            ),
        }
        pynvml.nvmlShutdown()
        return result
    except Exception as exc:
        return {"supported": False, "reason": str(exc)}


def _probe_torch_features(dry_run: bool = False) -> Dict[str, Any]:
    """Probe PyTorch CUDA, channels_last, CUDAGraph, and torch.compile."""
    try:
        import torch
    except Exception as exc:
        return {"supported": False, "reason": f"torch_import_failed: {exc}"}

    info: Dict[str, Any] = {
        "supported": True,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "channels_last": {"supported": True},
        "cuda_graph": {"supported": False, "reason": "cuda_unavailable"},
        "torch_compile_inductor": {"supported": False, "reason": "skipped"},
        "torch_compile_no_cudagraphs": {"supported": False, "reason": "skipped"},
    }

    if dry_run or not torch.cuda.is_available():
        if dry_run:
            info["cuda_graph"] = {"supported": False, "reason": "dry_run_mode"}
            info["torch_compile_inductor"] = {"supported": False, "reason": "dry_run_mode"}
            info["torch_compile_no_cudagraphs"] = {"supported": False, "reason": "dry_run_mode"}
        return info

    info["device_name"] = torch.cuda.get_device_name(0)
    info["compute_capability"] = ".".join(str(x) for x in torch.cuda.get_device_capability(0))

    try:
        mod = torch.nn.Conv2d(3, 8, 3, padding=1).cuda().half()
        x = torch.randn(1, 3, 16, 16, device="cuda", dtype=torch.half).to(
            memory_format=torch.channels_last
        )
        mod = mod.to(memory_format=torch.channels_last)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(3):
                _ = mod(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = mod(x)
        graph.replay()
        torch.cuda.synchronize()
        info["cuda_graph"] = {"supported": True, "output_shape": list(y.shape)}
    except Exception as exc:
        info["cuda_graph"] = {"supported": False, "reason": str(exc)}

    try:
        mod_c = torch.nn.Linear(16, 16).cuda().half()
        x_c = torch.randn(1, 16, device="cuda", dtype=torch.half)
        compiled = torch.compile(mod_c, backend="inductor", mode="default", dynamic=False)
        _ = compiled(x_c)
        torch.cuda.synchronize()
        info["torch_compile_inductor"] = {"supported": True}
    except Exception as exc:
        info["torch_compile_inductor"] = {"supported": False, "reason": str(exc)}

    try:
        mod_ng = torch.nn.Linear(16, 16).cuda().half()
        x_ng = torch.randn(1, 16, device="cuda", dtype=torch.half)
        compiled_ng = torch.compile(
            mod_ng,
            backend="inductor",
            mode="default",
            dynamic=False,
            options={"triton.cudagraphs": False},
        )
        _ = compiled_ng(x_ng)
        torch.cuda.synchronize()
        info["torch_compile_no_cudagraphs"] = {"supported": True}
    except Exception as exc:
        info["torch_compile_no_cudagraphs"] = {"supported": False, "reason": str(exc)}

    return info


def _probe_packages_and_weights(probe_weights: bool = False) -> Dict[str, Any]:
    """Probe torchvision, ultralytics, transformers, and datasets availability."""
    out: Dict[str, Any] = {}
    for pkg in ("torchvision", "ultralytics", "transformers", "datasets", "yaml"):
        try:
            mod = __import__(pkg)
            out[pkg] = {"supported": True, "version": getattr(mod, "__version__", "unknown")}
        except Exception as exc:
            out[pkg] = {"supported": False, "reason": str(exc)}

    if not probe_weights:
        out["weights_probe"] = {"supported": False, "reason": "skipped_use_--probe-weights"}
        return out

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from huggingface_hub import model_info  # type: ignore

        ckpt = "textattack/bert-base-uncased-SST-2"
        hf_info = model_info(ckpt)
        _ = AutoTokenizer.from_pretrained(ckpt)
        _ = AutoModelForSequenceClassification.from_pretrained(ckpt)
        out["bert_sst2_checkpoint"] = {
            "supported": True,
            "repo_id": ckpt,
            "revision": getattr(hf_info, "sha", None),
        }
    except Exception as exc:
        out["bert_sst2_checkpoint"] = {"supported": False, "reason": str(exc)}

    return out


def run_probe(dry_run: bool = False, probe_weights: bool = False) -> Dict[str, Any]:
    """Run all capability checks and return a structured report."""
    return {
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "dry_run": dry_run,
        "nvml": _probe_nvml(dry_run=dry_run),
        "torch": _probe_torch_features(dry_run=dry_run),
        "packages": _probe_packages_and_weights(probe_weights=probe_weights),
    }


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for capability probing."""
    parser = argparse.ArgumentParser(description="VisionProf TN8 Capability Probe")
    parser.add_argument("--dry-run", action="store_true", help="Skip CUDA/NVML live calls")
    parser.add_argument("--probe-weights", action="store_true", help="Verify HF/YOLO weights")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "capabilities.json",
        help="Output JSON path",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    report = run_probe(dry_run=args.dry_run, probe_weights=args.probe_weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved capability report to %s", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
