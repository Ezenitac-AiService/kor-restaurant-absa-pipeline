"""Compare Gemma 4 think=False vs think=True on a target slice without mutating DB."""

import argparse
import csv
import importlib
import json
import math
import os
import time
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests
from sklearn.metrics import cohen_kappa_score
from tqdm import tqdm

from absa_common import ASPECTS, LABELS, load_json, save_json
from absa_db import DEFAULT_DB_PATH, get_connection, get_labeled_reviews

_label_mod = importlib.import_module("01_label_ollama")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 08_compare_think_mode.py."""
    parser = argparse.ArgumentParser(
        description="Compare Gemma 4 think=True vs baseline SQLite labels without mutating DB."
    )
    parser.add_argument("--db", type=str, default=DEFAULT_DB_PATH)
    parser.add_argument("--split-ids", type=str, default="outputs/model/split_ids.json")
    parser.add_argument("--split", type=str, choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--output-dir", type=str, default="outputs/teacher2")
    parser.add_argument("--ollama-url", type=str, default=_label_mod.DEFAULT_OLLAMA_URL)
    parser.add_argument("--ollama-model", type=str, default=_label_mod.DEFAULT_PRIMARY_MODEL)
    parser.add_argument("--fallback-model", type=str, default=_label_mod.DEFAULT_FALLBACK_MODEL)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def compute_think_agreement(
    baseline_by_id: Dict[str, Dict[str, Any]],
    think_records: List[Dict[str, Any]],
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute per-aspect agreement, Cohen's kappa (null on NaN), and disagreement rows."""
    paired = [r for r in think_records if str(r["review_id"]) in baseline_by_id]
    per_aspect: Dict[str, Any] = {}
    exact_matches = 0
    disagreements: List[Dict[str, Any]] = []

    for r in paired:
        rid = str(r["review_id"])
        base = baseline_by_id[rid]
        diffs = [a for a in ASPECTS if base["labels"][a] != r["labels"][a]]
        if not diffs:
            exact_matches += 1
        else:
            row: Dict[str, Any] = {
                "review_id": rid,
                "restaurant_name": base.get("restaurant_name", ""),
                "text": base.get("text", ""),
                "mismatched_aspects": ",".join(diffs),
            }
            for a in ASPECTS:
                row[f"{a}_base"] = base["labels"][a]
                row[f"{a}_think"] = r["labels"][a]
                row[f"{a}_gold"] = ""
            disagreements.append(row)

    for a in ASPECTS:
        y1 = [baseline_by_id[str(r["review_id"])]["labels"][a] for r in paired]
        y2 = [r["labels"][a] for r in paired]
        agree = round(sum(1 for x, y in zip(y1, y2) if x == y) / len(paired), 4) if paired else 0.0
        dis_cnt = sum(1 for x, y in zip(y1, y2) if x != y)
        kappa: Optional[float] = None
        if paired:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                k = float(cohen_kappa_score(y1, y2, labels=LABELS))
            if not math.isnan(k):
                kappa = round(k, 4)
        per_aspect[a] = {
            "agreement_rate": agree,
            "cohen_kappa": kappa,
            "disagreement_count": dis_cnt,
        }

    elapsed_vals = [float(r.get("elapsed_sec", 0.0)) for r in paired if r.get("elapsed_sec") is not None]
    empty_thinking = sum(1 for r in paired if int(r.get("thinking_len", 0)) == 0)
    summary = {
        "compared_reviews": len(paired),
        "avg_elapsed_sec": round(sum(elapsed_vals) / len(elapsed_vals), 2) if elapsed_vals else 0.0,
        "empty_thinking_count": empty_thinking,
        "overall_exact_match_rate": round(exact_matches / len(paired), 4) if paired else 0.0,
        "aspects": per_aspect,
    }
    return summary, disagreements


def main() -> None:
    """Run think=True comparison on target split without touching SQLite review_labels."""
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    jsonl_path = os.path.join(args.output_dir, "think_labels.jsonl")
    summary_path = os.path.join(args.output_dir, "think_agreement.json")
    csv_path = os.path.join(args.output_dir, "disagreements_for_review.csv")

    conn = get_connection(args.db)
    try:
        all_labeled = get_labeled_reviews(conn, include_stale=False)
    finally:
        conn.close()

    baseline_by_id = {str(r["review_id"]): r for r in all_labeled}
    if args.split != "all" and os.path.exists(args.split_ids):
        split_data = load_json(args.split_ids)
        target_order = [str(x) for x in split_data.get(args.split, []) if str(x) in baseline_by_id]
        targets = [baseline_by_id[rid] for rid in target_order]
    else:
        targets = list(all_labeled)

    if args.limit is not None and args.limit > 0:
        targets = targets[: args.limit]

    completed_ids = _label_mod.load_completed_ids(jsonl_path)
    pending = [r for r in targets if str(r["review_id"]) not in completed_ids]
    print(f"[CompareThink] Target={len(targets)}, Already done={len(completed_ids)}, Pending={len(pending)}")

    if pending:
        installed = _label_mod.fetch_installed_models(args.ollama_url)
        active_model = _label_mod.select_initial_model(installed, args.ollama_model, args.fallback_model)
        with open(jsonl_path, "a", encoding="utf-8") as f:
            for rec in tqdm(pending, desc=f"ThinkCompare ({active_model}+think)"):
                labels = None
                thinking_len = 0
                t0 = time.perf_counter()
                for attempt in range(1, args.max_retries + 1):
                    try:
                        labels, thinking_len = _label_mod.call_ollama_label(
                            args.ollama_url,
                            active_model,
                            rec["text"],
                            args.num_ctx,
                            timeout=args.timeout,
                            think=True,
                            return_meta=True,
                        )
                        break
                    except (requests.RequestException, json.JSONDecodeError, ValueError) as exc:
                        if attempt == args.max_retries:
                            print(f"\n[WARNING] Skipped review_id={rec['review_id']}: {exc}")
                if labels is not None:
                    out_rec = {
                        "review_id": rec["review_id"],
                        "place_id": rec.get("place_id", ""),
                        "restaurant_name": rec.get("restaurant_name", ""),
                        "text": rec["text"],
                        "labels": labels,
                        "model": f"{active_model}+think",
                        "think": True,
                        "thinking_len": thinking_len,
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                        "labeled_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    }
                    f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                    f.flush()

    think_records: List[Dict[str, Any]] = []
    if os.path.exists(jsonl_path):
        target_set = {str(r["review_id"]) for r in targets}
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if str(rec.get("review_id")) in target_set:
                    think_records.append(rec)

    summary, disagreements = compute_think_agreement(baseline_by_id, think_records)
    save_json(summary_path, summary)

    fieldnames = ["review_id", "restaurant_name", "text", "mismatched_aspects"]
    for a in ASPECTS:
        fieldnames.extend([f"{a}_base", f"{a}_think", f"{a}_gold"])
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(disagreements)

    print(
        f"[CompareThink Done] Compared={summary['compared_reviews']}, "
        f"ExactMatch={summary['overall_exact_match_rate']*100:.2f}%, "
        f"AvgSec={summary['avg_elapsed_sec']}s, Disagreements={len(disagreements)} -> {args.output_dir}"
    )
    if summary["empty_thinking_count"] > 0:
        print(
            f"[WARNING] {summary['empty_thinking_count']}/{summary['compared_reviews']} "
            "responses returned empty 'thinking'."
        )


if __name__ == "__main__":
    main()
