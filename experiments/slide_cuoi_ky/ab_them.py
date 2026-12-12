"""A/B xen kẽ cho slide (T1.7, RTX 4060): dùng nguyên run_ab_pair của TN8 (Trí), thêm cặp FP32 vs FP16
cho nghịch lý ca A và bỏ cặp BERT khi máy chưa có gói `datasets`. Ghi results/<máy>/TN8/ab_rounds.csv
sau mỗi cặp (cặp sau hỏng không làm mất cặp trước).

python experiments/slide_cuoi_ky/ab_them.py --device rtx4060_laptop --cycles 5 [--bo-da-co]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import uuid  # noqa: E402

from scripts.run_tn8_ab import (DEFAULT_AB_PAIRS, _measure_one_round, run_ab_pair,  # noqa: E402
                                save_ab_rounds_csv)
from src.model.env import collect_env_metadata  # noqa: E402
from src.model.run_manifest import compute_env_fingerprint  # noqa: E402
from src.model.tn8_runner import _load_real_bundle  # noqa: E402
from src.model.tn8_schema import RoundRecord, TN8Config  # noqa: E402
from src.zoo import get_model_adapter  # noqa: E402
from src.zoo.datasets import build_benchmark_batch  # noqa: E402


# Ca C: TN8 đo riêng từng cấu hình cho CUDA Graph nhanh 4,9× (10,59 → 2,15 ms); cặp này kiểm lại bằng A/B cùng phiên.
EXTRA_PAIRS = [{"comparison_id": "bert_base_bs1_fp16_eager_vs_cg", "model": "bert_base", "batch_size": 1,
                "precision": "fp16", "baseline_variant": "eager", "treatment_variant": "cuda_graph"}]


def fp32_vs_fp16(device: str, cycles: int, model: str = "resnet50", bs: int = 1) -> list:
    """Nghịch lý ca A: eager FP32 (A) và eager FP16 (B) xen kẽ A-B-B-A trong cùng phiên, như run_ab_pair."""
    session = uuid.uuid4().hex[:12]
    env_fp = compute_env_fingerprint(collect_env_metadata(target_device=device, session_id=session))
    adapter = get_model_adapter(model)
    batch = build_benchmark_batch(_load_real_bundle(TN8Config(model=model, device=device, batch_size=bs,
                                                              precision="fp32", variant="eager")), bs)
    one = lambda prec: _measure_one_round(adapter, model, "cuda", bs, prec, "eager", "pretrained", 10, 30, batch)  # noqa: E731
    recs, n = [], 0
    for _ in range(cycles):
        for pos, first in ((0, "fp32"), (1, "fp16")):
            n += 1
            a, b = (one("fp32"), one("fp16")) if first == "fp32" else tuple(reversed((one("fp16"), one("fp32"))))
            recs.append(RoundRecord(comparison_id=f"{model}_bs{bs}_eager_fp32_vs_fp16", model=model, device=device,
                                    baseline_variant="eager_fp32", treatment_variant="eager_fp16", round_index=n,
                                    sequence_position=pos, baseline_median_ms=a[0], treatment_median_ms=b[0],
                                    baseline_p99_ms=a[1], treatment_p99_ms=b[1], baseline_fps=a[2], treatment_fps=b[2],
                                    throttled=bool(a[3] or b[3]), session_id=session, env_fingerprint=env_fp))
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="rtx4060_laptop")
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--bo-da-co", action="store_true", help="bỏ cặp đã có trong ab_rounds.csv (chạy nối sau khi hỏng giữa chừng)")
    a = ap.parse_args()
    pairs = [p for p in DEFAULT_AB_PAIRS if p["model"] != "bert_base"]
    try:
        import datasets  # noqa: F401
        pairs = list(DEFAULT_AB_PAIRS) + EXTRA_PAIRS
    except ImportError:
        print("! thiếu gói datasets: bỏ cặp BERT", flush=True)
    out = ROOT / "results" / a.device / "TN8" / "ab_rounds.csv"
    done = set()
    if a.bo_da_co and out.exists():
        import csv
        with out.open() as f:
            done = {r["comparison_id"] for r in csv.DictReader(f)}
    pairs = [p for p in pairs if p["comparison_id"] not in done]
    records = []
    for pair in pairs:
        print(f"== {pair['comparison_id']}", flush=True)
        recs = run_ab_pair(pair, device=a.device, cycles=a.cycles)
        save_ab_rounds_csv(out, recs)  # hàm này nối thêm vào file: chỉ ghi vòng mới
        records.extend(recs)
    for model in ("resnet50", "bert_base"):  # nghịch lý FP16 chậm hơn FP32 ở batch 1: ca A và ca C
        if f"{model}_bs1_eager_fp32_vs_fp16" in done:
            continue
        print(f"== {model}_bs1_eager_fp32_vs_fp16", flush=True)
        recs = fp32_vs_fp16(a.device, a.cycles, model=model)
        save_ab_rounds_csv(out, recs)
        records.extend(recs)
    print(f"→ {out}: {len(records)} vòng")


if __name__ == "__main__":
    main()
