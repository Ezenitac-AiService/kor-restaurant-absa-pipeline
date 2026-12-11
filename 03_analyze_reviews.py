"""Stage 3: Batch inference and per-restaurant aspect summary reporting."""
# ============================================================================
# [3단계: 일괄·증분 추론] 03_analyze_reviews.py
# - 역할: 학습된 KcELECTRA 모델로 전체(또는 --incremental 신규/stale) 리뷰를 추론해
#         DB(analysis_runs/review_predictions)에 저장하고 매장별 요약 리포트를 생성합니다.
# ============================================================================

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from absa_common import (
    ASPECTS,
    ID2LABEL,
    MultiHeadElectraClassifier,
    get_compute_device,
    load_json,
    save_json,
    set_seed,
)
from absa_db import (
    DEFAULT_DB_PATH,
    complete_analysis_run,
    compute_checkpoint_hash,
    create_or_reuse_analysis_run,
    get_connection,
    get_predictions_for_run,
    get_reviews_for_analysis,
    init_db,
    upsert_review_predictions,
)


# [CLI 파서] --db, --model-dir, --output-dir, --incremental 옵션을 파싱합니다.
def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 03_analyze_reviews.py."""
    parser = argparse.ArgumentParser(
        description="Stage 3: Analyze collected restaurant reviews with fine-tuned KcELECTRA."
    )
    parser.add_argument("--db", type=str, default=DEFAULT_DB_PATH, help="SQLite database path")
    parser.add_argument("--model-dir", type=str, default="outputs/model")
    parser.add_argument("--output-dir", type=str, default="outputs/analysis")
    parser.add_argument("--incremental", action="store_true", help="Reuse latest run for same checkpoint and score only missing/stale reviews")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


# [진입점] DB에서 추론 대상을 읽어 배치 추론 후 DB 저장 및 매장별 요약 리포트를 출력합니다.
def main() -> None:
    """Run batch inference and aggregate per-restaurant aspect sentiment ratios."""
    args = parse_args()
    set_seed(42)

    config_path = os.path.join(args.model_dir, "model_config.json")
    if not os.path.exists(config_path):
        print(
            f"[ERROR] Model configuration not found: {config_path}\n"
            "        Run 02_train_electra.py first to train and save the model."
        )
        sys.exit(1)

    config = load_json(config_path)
    weights_path = os.path.join(
        args.model_dir, config.get("weights_file", "best_electra_absa.pt")
    )
    if not os.path.exists(weights_path):
        print(
            f"[ERROR] Model weights not found: {weights_path}\n"
            "        Run 02_train_electra.py first to train and save weights."
        )
        sys.exit(1)

    init_db(args.db)
    model_name = config["model_name"]
    max_len = int(config["max_len"])
    # 현재 모델 가중치 파일의 SHA-256 해시를 계산해 이전 실행과 같은 모델인지 구분합니다.
    ckpt_hash = compute_checkpoint_hash(args.model_dir)

    conn = get_connection(args.db)
    try:
        # 새 실행을 기록하거나 --incremental 시 동일 모델의 최신 run_id를 재사용합니다.
        run_id, is_reused = create_or_reuse_analysis_run(
            conn, args.model_dir, model_name, ckpt_hash, args.incremental
        )
        # 전체 추론 또는 미분석·stale 리뷰만 추론 대상으로 가져옵니다.
        reviews = get_reviews_for_analysis(conn, run_id, args.incremental)
    finally:
        conn.close()

    print(
        f"[AnalysisRun] run_id={run_id} (reused={is_reused}, incremental={args.incremental}), "
        f"reviews_to_score={len(reviews)}"
    )

    new_predictions: List[Dict[str, Any]] = []
    if reviews:
        device = get_compute_device()
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = MultiHeadElectraClassifier(model_name=model_name).to(device)
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        model.eval()
        print(f"[Model] Loaded {model_name} weights from {weights_path}")

        # 메모리 효율을 위해 64건씩 배치로 묶어 고속 추론합니다.
        for start in tqdm(range(0, len(reviews), args.batch_size), desc="Analyzing reviews"):
            batch_recs = reviews[start : start + args.batch_size]
            enc = tokenizer(
                [r["text"] for r in batch_recs],
                truncation=True,
                padding="max_length",
                max_length=max_len,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            with torch.no_grad():
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=(device.type == "cuda" and use_bf16),
                ):
                    logits = model(input_ids, attention_mask)

            # 모델 출력 로짓(logits)에 softmax를 적용해 클래스별 확률(0~1)을 구합니다.
            probs_by_aspect = {
                a: torch.softmax(logits[a].float(), dim=-1).cpu() for a in ASPECTS
            }

            for idx, rec in enumerate(batch_recs):
                pred_labels = {}
                pred_confs = {}
                for a in ASPECTS:
                    p = probs_by_aspect[a][idx]
                    # 가장 확률이 높은 클래스 ID와 그 확률값(confidence)을 추출합니다.
                    cls_id = int(torch.argmax(p).item())
                    pred_labels[a] = ID2LABEL[cls_id]
                    pred_confs[a] = round(float(p[cls_id].item()), 4)

                new_predictions.append(
                    {
                        "review_id": rec["review_id"],
                        "text_hash": rec["text_hash"],
                        "restaurant_name": rec["restaurant_name"],
                        "text": rec["text"],
                        "predictions": pred_labels,
                        "confidence": pred_confs,
                    }
                )

    conn = get_connection(args.db)
    try:
        if new_predictions:
            # 새로 추론한 결과를 DB review_predictions 테이블에 저장합니다.
            upsert_review_predictions(conn, run_id, new_predictions)
        complete_analysis_run(conn, run_id)
        # 증분 실행이어도 해당 run_id의 전체 예측을 다시 읽어 리포트 일관성을 유지합니다.
        predictions = get_predictions_for_run(conn, run_id)
    finally:
        conn.close()

    os.makedirs(args.output_dir, exist_ok=True)
    pred_jsonl = os.path.join(args.output_dir, "predictions.jsonl")
    pred_csv = os.path.join(args.output_dir, "predictions.csv")

    with open(pred_jsonl, "w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    flat_rows = []
    for row in predictions:
        flat = {
            "review_id": row["review_id"],
            "restaurant_name": row["restaurant_name"],
            "text": row["text"],
        }
        for a in ASPECTS:
            flat[f"{a}_label"] = row["predictions"][a]
            flat[f"{a}_conf"] = row["confidence"][a]
        flat_rows.append(flat)
    pd.DataFrame(flat_rows).to_csv(pred_csv, index=False, encoding="utf-8-sig")

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        grouped[row["restaurant_name"]].append(row)

    summary_rows: List[Dict[str, Any]] = []
    summary_json: Dict[str, Any] = {}

    # 매장명별로 리뷰를 묶어 속성별 언급률과 긍정/부정/복합 비율을 집계합니다.
    for rest_name, rows in grouped.items():
        total = len(rows)
        rest_summary: Dict[str, Any] = {"total_reviews": total, "aspects": {}}
        for a in ASPECTS:
            pos = sum(1 for r in rows if r["predictions"][a] == "positive")
            neg = sum(1 for r in rows if r["predictions"][a] == "negative")
            mix = sum(1 for r in rows if r["predictions"][a] == "mixed")
            mentioned = pos + neg + mix
            mention_rate = round(mentioned / total, 4) if total > 0 else 0.0
            pos_ratio = round(pos / mentioned, 4) if mentioned > 0 else 0.0
            neg_ratio = round(neg / mentioned, 4) if mentioned > 0 else 0.0
            mix_ratio = round(mix / mentioned, 4) if mentioned > 0 else 0.0

            aspect_stats = {
                "mentioned_count": mentioned,
                "mention_rate": mention_rate,
                "positive_count": pos,
                "negative_count": neg,
                "mixed_count": mix,
                "positive_ratio": pos_ratio,
                "negative_ratio": neg_ratio,
                "mixed_ratio": mix_ratio,
            }
            rest_summary["aspects"][a] = aspect_stats
            summary_rows.append(
                {
                    "restaurant_name": rest_name,
                    "total_reviews": total,
                    "aspect": a,
                    **aspect_stats,
                }
            )
        summary_json[rest_name] = rest_summary

    sum_json_path = os.path.join(args.output_dir, "restaurant_summary.json")
    sum_csv_path = os.path.join(args.output_dir, "restaurant_summary.csv")
    save_json(sum_json_path, summary_json)
    pd.DataFrame(summary_rows).to_csv(sum_csv_path, index=False, encoding="utf-8-sig")

    print(f"\n[Summary] Analyzed {len(predictions)} reviews across {len(grouped)} restaurants:")
    for rest_name, info in summary_json.items():
        print(f"\n=== {rest_name} (총 {info['total_reviews']}건) ===")
        for a in ASPECTS:
            st = info["aspects"][a]
            if st["mentioned_count"] == 0:
                print(f"  - {a:12s}: 언급 없음")
            else:
                print(
                    f"  - {a:12s}: 언급 {st['mentioned_count']}/{info['total_reviews']} "
                    f"(긍정 {st['positive_ratio']*100:.1f}%, "
                    f"부정 {st['negative_ratio']*100:.1f}%, "
                    f"복합 {st['mixed_ratio']*100:.1f}%)"
                )

    print(f"\n[Saved] {pred_jsonl}, {pred_csv}, {sum_json_path}, {sum_csv_path}")


if __name__ == "__main__":
    main()
