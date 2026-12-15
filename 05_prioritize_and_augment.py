"""Prioritize negative/mixed reviews for labeling and optionally augment sparse training slots."""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
from typing import Any, Dict, List, Optional, Set

import pandas as pd
import requests
from tqdm import tqdm

from absa_common import ASPECT_KR, ASPECTS, LABELS, load_json, load_labeled_jsonl, mask_pii
from absa_db import (
    DEFAULT_DB_PATH,
    get_connection,
    get_labeled_reviews,
    get_pending_reviews,
    init_db,
    update_priority_scores,
)

NEGATIVE_MIXED_CUES = (
    "아쉽",
    "별로",
    "실망",
    "불친절",
    "짜다",
    "짜요",
    "짰",
    "싱겁",
    "비싸",
    "창렬",
    "더럽",
    "끈적",
    "냄새",
    "먼지",
    "위생",
    "시끄럽",
    "어수선",
    "불편",
    "좁",
    "적다",
    "적어",
    "부실",
    "비리",
    "질기",
    "퍽퍽",
    "최악",
    "다시는",
    "느끼",
    "딱딱",
    "늦게",
    "식어",
    "다만",
    "하지만",
    "근데",
    "반면",
    "기복",
)

AUGMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "labels": {
            "type": "object",
            "properties": {a: {"type": "string", "enum": LABELS} for a in ASPECTS},
            "required": ASPECTS,
            "additionalProperties": False,
        },
    },
    "required": ["text", "labels"],
    "additionalProperties": False,
}


def score_negative_mixed(text: str) -> int:
    """Count complaint/contrast cues in a Korean review text."""
    return sum(1 for cue in NEGATIVE_MIXED_CUES if cue in text)


def run_prioritize(
    db_path: str,
    target_total: int,
    random_ratio: float,
    seed: int = 42,
) -> None:
    """Select balanced 60:40 batch in SQLite and mark priority_score for 01_label_ollama.py."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        reviews = get_pending_reviews(conn, limit=None, include_stale=True)
        if not reviews:
            update_priority_scores(conn, {})
            print(f"[Prioritize] Selected 0 reviews (no pending reviews in {db_path}).")
            return

        for r in reviews:
            r["neg_score"] = score_negative_mixed(r["text"])

        random.seed(seed)
        n_random = min(len(reviews), max(1, int(round(target_total * random_ratio))))
        random_pool = random.sample(reviews, n_random)
        random_ids = {r["review_id"] for r in random_pool}

        remaining = [r for r in reviews if r["review_id"] not in random_ids]
        remaining.sort(key=lambda x: x["neg_score"], reverse=True)
        n_prio = max(0, min(len(remaining), target_total - len(random_pool)))
        prio_pool = remaining[:n_prio]

        scores: Dict[str, float] = {}
        for r in prio_pool:
            scores[r["review_id"]] = 10.0 + float(r["neg_score"])
        for r in random_pool:
            scores[r["review_id"]] = 1.0

        update_priority_scores(conn, scores)
        print(
            f"[Prioritize] Marked {len(scores)} pending reviews in {db_path} "
            f"(random={len(random_pool)}, prioritized={len(prio_pool)})"
        )
    finally:
        conn.close()


def _fetch_ollama_models(ollama_url: str) -> set:
    resp = requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=10)
    resp.raise_for_status()
    return {m["name"] for m in resp.json().get("models", []) if "name" in m}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _char_ngrams(norm_text: str, n: int = 3) -> Set[str]:
    if len(norm_text) <= n:
        return {norm_text} if norm_text else set()
    return {norm_text[i : i + n] for i in range(len(norm_text) - n + 1)}


def _is_near_duplicate(
    norm_text: str, existing_ngrams: List[Set[str]], threshold: float = 0.80
) -> bool:
    cand_ng = _char_ngrams(norm_text)
    if not cand_ng:
        return True
    for ref_ng in existing_ngrams:
        if not ref_ng:
            continue
        union_len = len(cand_ng | ref_ng)
        if union_len > 0 and (len(cand_ng & ref_ng) / union_len) >= threshold:
            return True
    return False


def run_augment(
    db_path: str,
    augment_out: str,
    target_per_slot: int,
    max_augment: int,
    ollama_url: str,
    primary_model: str,
    fallback_model: str,
    seed: int = 42,
    unload_after: bool = False,
    frozen_splits: Optional[str] = None,
    synthetic_ratio_cap: float = 3.0,
    zero_slot_cap: int = 18,
    jaccard_threshold: float = 0.80,
) -> None:
    """Generate train-only synthetic Korean reviews (is_synthetic=True) for sparse negative/mixed slots."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        records = get_labeled_reviews(conn, include_stale=False)
    finally:
        conn.close()
    if not records:
        print(f"[Augment] No non-stale labeled reviews found in {db_path}.")
        return

    holdout_ids: Set[str] = set()
    if frozen_splits and os.path.exists(frozen_splits):
        sp = load_json(frozen_splits)
        holdout_ids = set(sp.get("val", [])) | set(sp.get("test", []))
    train_records = [r for r in records if r["review_id"] not in holdout_ids]
    existing_aug = (
        load_labeled_jsonl(augment_out, min_records=0)
        if os.path.exists(augment_out)
        else []
    )

    installed = _fetch_ollama_models(ollama_url)
    model_name = primary_model if primary_model in installed else fallback_model
    if model_name not in installed:
        print(f"[ERROR] Neither {primary_model} nor {fallback_model} is installed in Ollama.")
        sys.exit(1)

    sparse_slots = []
    for aspect in ASPECTS:
        for lbl in ("negative", "mixed"):
            real_cnt = sum(1 for r in train_records if r["labels"][aspect] == lbl)
            existing_syn_cnt = sum(1 for r in existing_aug if r["labels"][aspect] == lbl)
            syn_cap = (
                zero_slot_cap
                if real_cnt == 0
                else int(math.floor(real_cnt * synthetic_ratio_cap))
            )
            target_need = max(0, target_per_slot - real_cnt)
            allowed_syn = max(0, min(syn_cap, target_need) - existing_syn_cnt)
            if allowed_syn > 0:
                sparse_slots.append((aspect, lbl, allowed_syn))

    if not sparse_slots:
        print("[Augment] No sparse negative/mixed slots below ratio/zero-slot cap.")
        return

    rng = random.Random(seed)
    plan: List[tuple] = []
    while len(plan) < max_augment and any(need > 0 for _, _, need in sparse_slots):
        progressed = False
        for idx, (asp, lbl, need) in enumerate(sparse_slots):
            if need > 0 and len(plan) < max_augment:
                plan.append((asp, lbl))
                sparse_slots[idx] = (asp, lbl, need - 1)
                progressed = True
        if not progressed:
            break

    os.makedirs(os.path.dirname(augment_out) or ".", exist_ok=True)
    generated = 0
    seen_texts = {_normalize_text(r["text"]) for r in records} | {
        _normalize_text(r["text"]) for r in existing_aug
    }
    existing_ngrams = [
        _char_ngrams(_normalize_text(r["text"])) for r in (train_records + existing_aug)
    ]

    with open(augment_out, "a", encoding="utf-8") as out_f:
        for asp, lbl in tqdm(plan, desc=f"Augmenting ({model_name})"):
            kr_asp = ASPECT_KR[asp]
            seed_pool = [r["text"] for r in train_records if r["labels"][asp] == lbl]
            few_shot_block = ""
            if seed_pool:
                sampled_seeds = rng.sample(seed_pool, k=min(2, len(seed_pool)))
                seed_lines = "\n".join(f"  - {s[:120]}" for s in sampled_seeds)
                few_shot_block = (
                    f"\n- 참고 어조 예시 (복사하지 말고 완전히 새로운 상황/표현으로 작성):\n{seed_lines}"
                )
            prompt = (
                f"한국어 음식점 방문자 리뷰 1개를 자연스러운 구어체로 작성하고 JSON으로 출력하세요.\n"
                f"- 필수 조건: '{asp}'({kr_asp}) 속성이 반드시 '{lbl}' 감성이어야 합니다.\n"
                f"- 'negative'는 불만/단점을, 'mixed'는 같은 속성 내 장점과 단점이 함께 나타나도록 작성하세요.\n"
                f"- 다른 속성들은 문맥에 맞게 'not_mentioned', 'positive', 'negative', 'mixed' 중 하나로 정확히 라벨링하세요."
                f"{few_shot_block}"
            )
            payload = {
                "model": model_name,
                "stream": False,
                "think": False,
                "format": AUGMENT_SCHEMA,
                "options": {"num_ctx": 1024, "temperature": round(rng.uniform(0.6, 0.9), 2)},
                "messages": [{"role": "user", "content": prompt}],
            }
            try:
                resp = requests.post(
                    f"{ollama_url.rstrip('/')}/api/chat", json=payload, timeout=120
                )
                resp.raise_for_status()
                obj = json.loads(resp.json()["message"]["content"])
                txt = mask_pii(str(obj.get("text", "")).strip())
                norm_txt = _normalize_text(txt)
                labels = obj.get("labels", {})
                if (
                    not txt
                    or norm_txt in seen_texts
                    or _is_near_duplicate(norm_txt, existing_ngrams, threshold=jaccard_threshold)
                    or labels.get(asp) != lbl
                    or not all(labels.get(a) in LABELS for a in ASPECTS)
                ):
                    continue
                seen_texts.add(norm_txt)
                existing_ngrams.append(_char_ngrams(norm_txt))
                rid = f"syn_{hashlib.sha1(txt.encode('utf-8')).hexdigest()[:12]}"
                rec = {
                    "review_id": rid,
                    "restaurant_name": "synthetic_aug",
                    "text": txt,
                    "labels": labels,
                    "model": model_name,
                    "selection_source": "synthetic",
                    "is_synthetic": True,
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                generated += 1
            except Exception:
                continue

    print(f"[Augment] Generated {generated} train-only synthetic reviews -> {augment_out}")
    if unload_after:
        try:
            requests.post(
                f"{ollama_url.rstrip('/')}/api/chat",
                json={"model": model_name, "messages": [], "keep_alive": 0},
                timeout=15,
            )
            print(f"[Ollama] Unloaded '{model_name}' from VRAM.")
        except requests.RequestException:
            pass


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 05_prioritize_and_augment.py."""
    parser = argparse.ArgumentParser(
        description="Prioritize negative/mixed reviews and optionally augment sparse training slots."
    )
    parser.add_argument(
        "--mode", type=str, choices=["prioritize", "augment", "both"], default="prioritize"
    )
    parser.add_argument("--db", type=str, default=DEFAULT_DB_PATH, help="SQLite database path")
    parser.add_argument("--target-total", type=int, default=500)
    parser.add_argument("--random-ratio", type=float, default=0.4)
    parser.add_argument("--augment-out", type=str, default="outputs/augmented_reviews.jsonl")
    parser.add_argument("--target-per-slot", type=int, default=30)
    parser.add_argument("--max-augment", type=int, default=100)
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    parser.add_argument("--ollama-model", type=str, default="gemma4:12b-it-qat")
    parser.add_argument("--fallback-model", type=str, default="gemma4:e4b-it-qat")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--frozen-splits",
        type=str,
        default=None,
        help="Optional split_ids.json path to exclude val/test IDs from augmentation counts and seeds.",
    )
    parser.add_argument(
        "--synthetic-ratio-cap",
        type=float,
        default=3.0,
        help="Maximum synthetic-to-real ratio per rare slot (default: 3.0).",
    )
    parser.add_argument(
        "--zero-slot-cap",
        type=int,
        default=18,
        help="Maximum synthetic records for slots with 0 real Train examples (default: 18).",
    )
    parser.add_argument(
        "--jaccard-threshold",
        type=float,
        default=0.80,
        help="Character 3-gram Jaccard threshold for near-duplicate rejection.",
    )
    parser.add_argument(
        "--unload-after",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Unload Ollama model (keep_alive=0) after augmentation; keep disabled on shared servers.",
    )
    return parser.parse_args()


def main() -> None:
    """Run prioritization and/or train-only augmentation."""
    args = parse_args()
    if args.mode in ("prioritize", "both"):
        run_prioritize(
            args.db,
            args.target_total,
            args.random_ratio,
            args.seed,
        )
    if args.mode in ("augment", "both"):
        run_augment(
            args.db,
            args.augment_out,
            args.target_per_slot,
            args.max_augment,
            args.ollama_url,
            args.ollama_model,
            args.fallback_model,
            args.seed,
            unload_after=args.unload_after,
            frozen_splits=args.frozen_splits,
            synthetic_ratio_cap=args.synthetic_ratio_cap,
            zero_slot_cap=args.zero_slot_cap,
            jaccard_threshold=args.jaccard_threshold,
        )


if __name__ == "__main__":
    main()
