"""Stage 4: Dataset sufficiency diagnostics and progressive learning-curve evaluation."""
# ============================================================================
# [4단계: 데이터 예산 진단] 04_budget_analysis.py
# - 역할: 6x4=24개 슬롯의 클래스 분포를 진단(diagnose)하고, 25%->100% 점진적
#         학습 곡선(learning-curve)으로 추가 라벨링 필요 여부를 판단합니다.
# ============================================================================

import argparse
import os
import sys
import time
from typing import Any, Dict, List

import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from absa_common import (
    ASPECTS,
    DEFAULT_ELECTRA_MODEL,
    DEFAULT_MAX_LEN,
    LABELS,
    LabeledABSADataset,
    MultiHeadElectraClassifier,
    compute_aspect_class_weights,
    evaluate_model,
    get_compute_device,
    save_json,
    set_seed,
    split_train_val_test_safe,
)
from absa_db import DEFAULT_DB_PATH, get_connection, get_labeled_reviews, init_db


# [예산 진단] 6x4 슬롯 분포, 준비 등급(insufficient/pilot/production), RTX 3060 예상 시간을 계산합니다.
def run_diagnose(
    records: List[Dict[str, Any]],
    output_dir: str,
    min_per_class: int,
    sec_per_label: float,
) -> Dict[str, Any]:
    """Compute 6x4 class distribution, sparse-class alerts, and RTX 3060 time projections."""
    total = len(records)
    aspect_dist: Dict[str, Dict[str, Any]] = {}
    sparse_classes: List[Dict[str, Any]] = []

    print(f"\n[Diagnose] Dataset size: {total} unique labeled reviews")
    print(f"{'Aspect':12s} | {'not_mentioned':>13s} | {'positive':>10s} | {'negative':>10s} | {'mixed':>10s}")
    print("-" * 68)

    # 6개 속성 x 4개 클래스(총 24개 슬롯)의 실제 표본 수와 비율을 표로 출력합니다.
    for aspect in ASPECTS:
        counts = {lbl: 0 for lbl in LABELS}
        for rec in records:
            counts[rec["labels"][aspect]] += 1
        aspect_dist[aspect] = {
            lbl: {"count": counts[lbl], "pct": round(counts[lbl] / total * 100, 2)}
            for lbl in LABELS
        }
        print(
            f"{aspect:12s} | "
            f"{counts['not_mentioned']:5d} ({counts['not_mentioned']/total*100:4.1f}%) | "
            f"{counts['positive']:4d} ({counts['positive']/total*100:4.1f}%) | "
            f"{counts['negative']:4d} ({counts['negative']/total*100:4.1f}%) | "
            f"{counts['mixed']:4d} ({counts['mixed']/total*100:4.1f}%)"
        )
        for lbl in LABELS:
            if counts[lbl] < min_per_class:
                sparse_classes.append({"aspect": aspect, "label": lbl, "count": counts[lbl]})

    min_polar = min(
        aspect_dist[a][lbl]["count"]
        for a in ASPECTS
        for lbl in ("positive", "negative")
    )
    if total < 300 or min_polar < 15:
        tier = "insufficient"
    elif total < 1000 or len(sparse_classes) > 0:
        tier = "pilot-ready"
    else:
        tier = "production-ready"

    tiers = [500, 1000, 2000, 5000]
    projections = []
    print("\n[Time Projections] RTX 3060 12GB (Stage 1 gemma4:12b-it-qat vs Stage 2 KcELECTRA):")
    for n in tiers:
        s1_min = round((n * sec_per_label) / 60.0, 1)
        s2_sec = round(max(10.0, n * 0.03), 1)
        projections.append(
            {"reviews": n, "stage1_label_min": s1_min, "stage2_train_sec_est": s2_sec}
        )
        print(f"  - {n:4d} reviews -> Stage 1: ~{s1_min:5.1f} min | Stage 2 (10 epochs): ~{s2_sec:5.1f} sec")

    if sparse_classes:
        print(f"\n[Alert] {len(sparse_classes)} aspect/class slots have < {min_per_class} samples:")
        for sc in sparse_classes[:8]:
            print(f"  - {sc['aspect']}.{sc['label']}: {sc['count']} samples")
        if len(sparse_classes) > 8:
            print(f"  ... and {len(sparse_classes) - 8} more.")

    print(f"[Readiness Tier] {tier}")

    report = {
        "total_reviews": total,
        "min_per_class": min_per_class,
        "readiness_tier": tier,
        "aspect_distribution": aspect_dist,
        "sparse_classes": sparse_classes,
        "time_projections": projections,
    }
    os.makedirs(output_dir, exist_ok=True)
    save_json(os.path.join(output_dir, "sufficiency_report.json"), report)
    return report


# [학습 곡선] 고정 Val/Test 위에서 데이터를 25%->100%로 늘려가며 F1 수확 체감 여부를 판정합니다.
def run_learning_curve(
    records: List[Dict[str, Any]],
    output_dir: str,
    fractions: List[float],
    epochs: int,
    batch_size: int,
    use_class_weights: bool,
    model_name: str,
    max_len: int,
    seed: int,
) -> Dict[str, Any]:
    """Train across progressive fractions against a fixed held-out test set."""
    if len(records) < 20:
        print(
            f"[ERROR] Need at least 20 labeled records for learning-curve evaluation (got {len(records)})."
        )
        sys.exit(1)

    set_seed(seed)
    device = get_compute_device()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    pool_recs, val_recs, test_recs = split_train_val_test_safe(records, seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    val_ds = LabeledABSADataset(val_recs, tokenizer, max_len)
    test_ds = LabeledABSADataset(test_recs, tokenizer, max_len)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    results = []
    print(f"\n[Learning Curve] Pool: {len(pool_recs)}, Fixed Val: {len(val_recs)}, Fixed Test: {len(test_recs)}")

    # 전체 학습 Pool의 25%, 50%, 75%, 100%만 사용해 성능을 순차 측정합니다.
    for frac in fractions:
        sub_n = max(4, int(round(len(pool_recs) * frac)))
        sub_recs = pool_recs[:sub_n]
        train_ds = LabeledABSADataset(sub_recs, tokenizer, max_len)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        set_seed(seed)
        model = MultiHeadElectraClassifier(model_name=model_name).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)

        if use_class_weights:
            weights = compute_aspect_class_weights(sub_recs, max_weight=5.0)
            criteria = {a: nn.CrossEntropyLoss(weight=weights[a].to(device)) for a in ASPECTS}
        else:
            criteria = {a: nn.CrossEntropyLoss() for a in ASPECTS}

        t0 = time.time()
        best_state = None
        best_val_f1 = -1.0
        for _ in range(epochs):
            model.train()
            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=(device.type == "cuda" and use_bf16),
                ):
                    logits = model(input_ids, attention_mask)
                    loss = sum(
                        criteria[a](logits[a], batch["labels"][a].to(device))
                        for a in ASPECTS
                    ) / len(ASPECTS)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            _, val_m, _, _ = evaluate_model(model, val_loader, device, use_bf16, criteria=criteria)
            if val_m["mean_macro_f1"] > best_val_f1:
                best_val_f1 = val_m["mean_macro_f1"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        _, test_m, _, _ = evaluate_model(model, test_loader, device, use_bf16, criteria=criteria)
        elapsed = round(time.time() - t0, 2)

        row = {
            "fraction": frac,
            "train_samples": sub_n,
            "test_samples": len(test_recs),
            "test_accuracy": round(test_m["mean_accuracy"], 4),
            "test_macro_f1": round(test_m["mean_macro_f1"], 4),
            "per_aspect_f1": {a: round(test_m["aspects"][a]["macro_f1"], 4) for a in ASPECTS},
            "elapsed_sec": elapsed,
        }
        results.append(row)
        print(
            f"  - frac={frac:.2f} (n={sub_n:4d}): "
            f"test_acc={row['test_accuracy']*100:5.2f}%, "
            f"test_macro_f1={row['test_macro_f1']:.4f}, time={elapsed:.2f}s"
        )

        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    last_gain = (
        round(results[-1]["test_macro_f1"] - results[-2]["test_macro_f1"], 4)
        if len(results) >= 2
        else 0.0
    )
    recommendation = "diminishing_returns" if len(results) >= 2 and last_gain < 0.005 else "continue_labeling"
    print(f"[Scaling Recommendation] last_f1_gain={last_gain:+.4f} -> {recommendation}")

    os.makedirs(output_dir, exist_ok=True)
    summary = {
        "fractions": results,
        "last_f1_gain": last_gain,
        "recommendation": recommendation,
        "class_weights": use_class_weights,
    }
    save_json(os.path.join(output_dir, "learning_curve.json"), summary)
    pd.DataFrame(
        [
            {
                "fraction": r["fraction"],
                "train_samples": r["train_samples"],
                "test_samples": r["test_samples"],
                "test_accuracy": r["test_accuracy"],
                "test_macro_f1": r["test_macro_f1"],
                "elapsed_sec": r["elapsed_sec"],
            }
            for r in results
        ]
    ).to_csv(os.path.join(output_dir, "learning_curve.csv"), index=False, encoding="utf-8-sig")
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 04_budget_analysis.py."""
    parser = argparse.ArgumentParser(
        description="Stage 4: Dataset sufficiency diagnostics and progressive learning-curve analysis."
    )
    parser.add_argument("--db", type=str, default=DEFAULT_DB_PATH, help="SQLite database path")
    parser.add_argument("--output-dir", type=str, default="outputs/budget")
    parser.add_argument(
        "--mode", type=str, choices=["diagnose", "learning-curve", "both"], default="diagnose"
    )
    parser.add_argument("--min-per-class", type=int, default=30)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--class-weights", action="store_true")
    parser.add_argument("--sec-per-label", type=float, default=1.84)
    parser.add_argument("--model-name", type=str, default=DEFAULT_ELECTRA_MODEL)
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# [진입점] SQLite의 유효 라벨(is_stale=0)을 불러와 진단 또는 학습 곡선을 실행합니다.
def main() -> None:
    """Execute sufficiency diagnostics and/or learning-curve evaluation."""
    args = parse_args()
    init_db(args.db)
    conn = get_connection(args.db)
    try:
        # DB에서 is_stale=0인 유효 라벨만 불러와 진단 및 학습 곡선에 사용합니다.
        records = get_labeled_reviews(conn, include_stale=False)
    finally:
        conn.close()
    if len(records) < 10:
        raise ValueError(f"Expected at least 10 non-stale labeled records in {args.db}, got {len(records)}.")

    if args.mode in ("diagnose", "both"):
        run_diagnose(records, args.output_dir, args.min_per_class, args.sec_per_label)

    if args.mode in ("learning-curve", "both"):
        run_learning_curve(
            records=records,
            output_dir=args.output_dir,
            fractions=args.fractions,
            epochs=args.epochs,
            batch_size=args.batch_size,
            use_class_weights=args.class_weights,
            model_name=args.model_name,
            max_len=args.max_len,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
