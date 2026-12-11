"""Prioritize negative/mixed reviews for labeling and optionally augment sparse training slots."""
# ============================================================================
# [5단계: 60:40 우선 선별 및 합성 증강] 05_prioritize_and_augment.py
# - 역할: (1) 부정/대조 단서 60% + 무작위 기준선 40% 비율로 priority_score를 마킹,
#         (2) 극희소(negative/mixed) 슬롯용 학습 전용 합성 데이터를 생성합니다.
# ============================================================================

import argparse
import hashlib
import json
import os
import random
import sys
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from tqdm import tqdm

from absa_common import ASPECT_KR, ASPECTS, LABELS, mask_pii
from absa_db import (
    DEFAULT_DB_PATH,
    get_connection,
    get_labeled_reviews,
    get_pending_reviews,
    init_db,
    update_priority_scores,
)

# 한국어 리뷰에서 불만(부정) 또는 장단점 공존(복합)을 강하게 시사하는 단서 키워드 목록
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


# [단서 점수화] 한국어 불만/대조 표현(NEGATIVE_MIXED_CUES) 포함 개수를 셉니다.
def score_negative_mixed(text: str) -> int:
    """Count complaint/contrast cues in a Korean review text."""
    return sum(1 for cue in NEGATIVE_MIXED_CUES if cue in text)


# [60:40 선별] 우선순위 후보 60% + 무작위 기준선 40%를 뽑아 DB priority_score에 기록합니다.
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
        # DB에서 아직 라벨링되지 않았거나 stale 상태인 리뷰 전체를 가져옵니다.
        reviews = get_pending_reviews(conn, limit=None, include_stale=True)
        if not reviews:
            update_priority_scores(conn, {})
            print(f"[Prioritize] Selected 0 reviews (no pending reviews in {db_path}).")
            return

        for r in reviews:
            # 각 리뷰에 불만/대조 단서가 몇 개 포함되었는지 점수를 매깁니다.
            r["neg_score"] = score_negative_mixed(r["text"])

        random.seed(seed)
        n_random = min(len(reviews), max(1, int(round(target_total * random_ratio))))
        # 분포 왜곡을 막기 위해 목표 배치의 40%는 무작위 기준선으로 먼저 뽑습니다.
        random_pool = random.sample(reviews, n_random)
        random_ids = {r["review_id"] for r in random_pool}

        remaining = [r for r in reviews if r["review_id"] not in random_ids]
        # 나머지 리뷰 중 불만 단서 점수가 높은 상위 60%를 우선 후보로 뽑습니다.
        remaining.sort(key=lambda x: x["neg_score"], reverse=True)
        n_prio = max(0, min(len(remaining), target_total - len(random_pool)))
        prio_pool = remaining[:n_prio]

        scores: Dict[str, float] = {}
        for r in prio_pool:
            scores[r["review_id"]] = 10.0 + float(r["neg_score"])
        for r in random_pool:
            scores[r["review_id"]] = 1.0

        # 선별된 60:40 배치에만 양수 점수를 기록해 01단계가 LIMIT로 그대로 가져가게 합니다.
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


# [합성 증강] 희소 negative/mixed 슬롯을 채우는 학습 전용 리뷰를 생성하고 완료 시 Ollama VRAM을 언로드합니다.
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
    installed = _fetch_ollama_models(ollama_url)
    model_name = primary_model if primary_model in installed else fallback_model
    if model_name not in installed:
        print(f"[ERROR] Neither {primary_model} nor {fallback_model} is installed in Ollama.")
        sys.exit(1)

    # 목표치(target_per_slot)보다 부족한 negative/mixed 슬롯만 골라냅니다.
    sparse_slots = []
    for aspect in ASPECTS:
        for lbl in ("negative", "mixed"):
            cnt = sum(1 for r in records if r["labels"][aspect] == lbl)
            if cnt < target_per_slot:
                sparse_slots.append((aspect, lbl, target_per_slot - cnt))

    if not sparse_slots:
        print("[Augment] No sparse negative/mixed slots below target_per_slot.")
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
    seen_texts = {r["text"] for r in records}

    with open(augment_out, "a", encoding="utf-8") as out_f:
        for asp, lbl in tqdm(plan, desc=f"Augmenting ({model_name})"):
            kr_asp = ASPECT_KR[asp]
            prompt = (
                f"한국어 음식점 방문자 리뷰 1개를 자연스러운 구어체로 작성하고 JSON으로 출력하세요.\n"
                f"- 필수 조건: '{asp}'({kr_asp}) 속성이 반드시 '{lbl}' 감성이어야 합니다.\n"
                f"- 'negative'는 불만/단점을, 'mixed'는 같은 속성 내 장점과 단점이 함께 나타나도록 작성하세요.\n"
                f"- 다른 속성들은 문맥에 맞게 'not_mentioned', 'positive', 'negative', 'mixed' 중 하나로 정확히 라벨링하세요."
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
                # 합성 증강 완료 후 Ollama VRAM을 해제(keep_alive=0)해 다음 학습 OOM을 방지합니다.
                resp = requests.post(
                    f"{ollama_url.rstrip('/')}/api/chat", json=payload, timeout=120
                )
                resp.raise_for_status()
                obj = json.loads(resp.json()["message"]["content"])
                txt = mask_pii(str(obj.get("text", "")).strip())
                labels = obj.get("labels", {})
                # 빈 문장, 중복 문장, 목표 감성과 어긋난 생성 결과는 즉시 버립니다.
                if (
                    not txt
                    or txt in seen_texts
                    or labels.get(asp) != lbl
                    or not all(labels.get(a) in LABELS for a in ASPECTS)
                ):
                    continue
                seen_texts.add(txt)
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
        "--unload-after",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="증강 후 Ollama 모델 언로드(keep_alive=0). 공용 서버에서는 기본값(--no-unload-after) 유지 권장.",
    )
    return parser.parse_args()


# [진입점] --mode(prioritize/augment/both)에 따라 우선 선별 또는 합성 증강을 실행합니다.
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
        )


if __name__ == "__main__":
    main()
