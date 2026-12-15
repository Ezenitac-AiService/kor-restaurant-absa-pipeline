"""Stage 1: Bootstrap 6-aspect 4-class sentiment labels using local Ollama Gemma 4."""
# ============================================================================
# [1단계: 실버 라벨링] 01_label_ollama.py
# - 역할: SQLite의 미라벨/stale 리뷰(v_pending_reviews)를 우선순위 순으로 조회해
#         로컬 Ollama(Gemma 4 12B QAT -> 폴백 e4b)로 6속성x4클래스 라벨링합니다.
# - 핵심 포인트: JSON Schema 강제로 100% 형식 적합성 보장, 완료 후 VRAM 언로드.
# ============================================================================

import argparse
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Set

import requests
from tqdm import tqdm

from absa_common import ASPECTS, LABELS, load_reviews
from absa_db import (
    DEFAULT_DB_PATH,
    get_all_reviews,
    get_connection,
    get_db_stats,
    get_pending_reviews,
    init_db,
    upsert_review_labels,
)

DEFAULT_PRIMARY_MODEL = "gemma4:12b-it-qat"
DEFAULT_FALLBACK_MODEL = "gemma4:e4b-it-qat"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_NUM_CTX = 2048

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        aspect: {"type": "string", "enum": LABELS} for aspect in ASPECTS
    },
    "required": ASPECTS,
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are an expert Korean restaurant review annotator.\n"
    "Analyze the given Korean restaurant review and classify each of the 6 aspects:\n"
    "- taste (맛: food flavor, seasoning, quality)\n"
    "- portion (양: serving size, quantity)\n"
    "- price (가격: price level, cost-performance / 가성비)\n"
    "- cleanliness (청결도: hygiene, cleanliness of table/utensils/kitchen/restroom)\n"
    "- atmosphere (분위기: interior, noise, seating comfort, vibe)\n"
    "- kindness (친절도: staff/owner friendliness, service attitude)\n\n"
    "For EACH aspect, output exactly one label from:\n"
    '- "not_mentioned": the aspect is not mentioned or implied in the review\n'
    '- "positive": only positive sentiment is expressed for this aspect\n'
    '- "negative": only negative sentiment is expressed for this aspect\n'
    '- "mixed": BOTH explicit positive and explicit negative sentiments appear for this SAME aspect '
    '(e.g., "김치찌개는 맛있는데 반찬이 짜다" -> taste: "mixed"). '
    'Do NOT use "mixed" for purely neutral/average phrasing like "평범하다", "보통이다", or "적당하다"; '
    'treat neutral/average phrasing without clear praise or complaint as "not_mentioned".\n\n'
    "Return ONLY valid JSON matching the required schema."
)


# [Ollama 확인] 로컬 Ollama 서버에 설치된 모델 목록을 조회합니다.
def fetch_installed_models(ollama_url: str, timeout: int = 10) -> Set[str]:
    """Query local Ollama /api/tags and return installed model names."""
    url = f"{ollama_url.rstrip('/')}/api/tags"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return {m["name"] for m in data.get("models", []) if "name" in m}
    except requests.RequestException as exc:
        print(
            f"[ERROR] Cannot reach Ollama at {ollama_url}: {exc}\n"
            "        Ensure Ollama is running (e.g., `ollama serve`)."
        )
        sys.exit(1)


# [모델 선택] 1순위(gemma4:12b-it-qat)가 없으면 폴백 모델(gemma4:e4b-it-qat)을 선택합니다.
def select_initial_model(
    installed: Set[str], primary: str, fallback: str
) -> str:
    """Select primary model if installed, otherwise fall back if available."""
    if primary in installed:
        print(f"[Ollama] Selected primary model: {primary}")
        return primary
    if fallback in installed:
        print(
            f"[WARNING] Primary model '{primary}' not found locally. "
            f"Falling back to '{fallback}'."
        )
        return fallback
    print(
        f"[ERROR] Neither primary ('{primary}') nor fallback ('{fallback}') "
        f"is installed in Ollama.\n"
        f"        Installed models: {sorted(installed) if installed else 'none'}\n"
        f"        Run: `ollama pull {primary}` or `ollama pull {fallback}`"
    )
    sys.exit(1)


# [스키마 검증] LLM 응답 JSON이 6속성 x 4클래스 규칙을 정확히 지키는지 검사합니다.
def validate_labels(obj: Any) -> Optional[Dict[str, str]]:
    """Validate that parsed JSON contains all 6 aspects with valid 4-class labels."""
    # LLM 출력이 JSON 객체가 아니면 스키마 실패로 간주합니다.
    if not isinstance(obj, dict):
        return None
    if set(obj.keys()) != set(ASPECTS):
        return None
    cleaned: Dict[str, str] = {}
    for aspect in ASPECTS:
        val = obj.get(aspect)
        if val not in LABELS:
            return None
        cleaned[aspect] = val
    return cleaned


# [LLM 호출] format=JSON_SCHEMA로 구조화된 JSON 라벨을 요청합니다 (--think 시 추론 모드 활성화).
def call_ollama_label(
    ollama_url: str,
    model_name: str,
    review_text: str,
    num_ctx: int,
    timeout: int = 240,
    think: bool = False,
    return_meta: bool = False,
    latency_out: Optional[Dict[str, float]] = None,
) -> Any:
    """Send a single review to Ollama /api/chat with JSON schema enforcement."""
    url = f"{ollama_url.rstrip('/')}/api/chat"
    # think=True이면 추론(CoT) 후 JSON 출력, False이면 추론을 꺼서 빠른 라벨링을 수행합니다.
    payload = {
        "model": model_name,
        "stream": False,
        "think": bool(think),
        "format": JSON_SCHEMA,
        "options": {"num_ctx": num_ctx, "temperature": 0.0},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Review:\n{review_text}"},
        ],
    }
    # 로컬 Ollama /api/chat API를 호출해 6속성 감성 라벨 JSON을 받아오고 요청 단위 지연을 계측합니다.
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    wall_s = time.perf_counter() - t0
    resp_json = resp.json()
    if latency_out is not None:
        latency_out["wall_s"] = wall_s
        raw_dur = resp_json.get("total_duration")
        if isinstance(raw_dur, (int, float)) and raw_dur >= 0:
            latency_out["total_duration_s"] = float(raw_dur) / 1e9
    msg = resp_json.get("message", {})
    content = msg.get("content", "")
    thinking = str(msg.get("thinking") or "")
    parsed = json.loads(content)
    validated = validate_labels(parsed)
    if validated is None:
        raise ValueError(f"Schema validation failed for response: {content[:200]}")
    if return_meta:
        return validated, len(thinking)
    return validated


# [VRAM 해제] 라벨링 완료 후 keep_alive=0을 보내 후속 PyTorch 학습을 위해 GPU 메모리를 비웁니다.
def unload_ollama_model(ollama_url: str, model_name: str) -> None:
    """Ask Ollama to unload model from VRAM (keep_alive=0) before Stage 2 training."""
    try:
        requests.post(
            f"{ollama_url.rstrip('/')}/api/generate",
            json={"model": model_name, "keep_alive": 0},
            timeout=10,
        )
        print(f"[Ollama] Unloaded '{model_name}' from VRAM.")
    except requests.RequestException:
        pass


def load_completed_ids(output_path: str) -> Set[str]:
    """Read already labeled review_ids from an existing JSONL file for resume."""
    completed: Set[str] = set()
    if not os.path.exists(output_path):
        return completed
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "review_id" in rec:
                    completed.add(str(rec["review_id"]))
            except json.JSONDecodeError:
                continue
    return completed


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 01_label_ollama.py."""
    parser = argparse.ArgumentParser(
        description="Stage 1: Label restaurant reviews via local Ollama Gemma 4."
    )
    parser.add_argument("--db", type=str, default=DEFAULT_DB_PATH, help="SQLite database path")
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--ollama-model", type=str, default=DEFAULT_PRIMARY_MODEL)
    parser.add_argument("--fallback-model", type=str, default=DEFAULT_FALLBACK_MODEL)
    parser.add_argument("--num-ctx", type=int, default=None, help="Context size (default 2048, or 8192 with --think)")
    parser.add_argument("--timeout", type=int, default=None, help="Request timeout seconds (default 240, or 600 with --think)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ids-file", type=str, default=None, help="Optional file (txt/json) of review_ids to target")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Gemma 4 reasoning mode (think=True) for higher-quality silver labels.",
    )
    parser.add_argument(
        "--unload-after",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    return parser.parse_args()


# [대상 ID 로드] --ids-file이 주어지면 선별 재라벨링할 review_id 집합을 읽습니다.
def _load_target_ids(ids_file: Optional[str]) -> Optional[Set[str]]:
    if not ids_file:
        return None
    with open(ids_file, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if not raw:
        return set()
    if raw.startswith("["):
        return {str(x).strip() for x in json.loads(raw) if str(x).strip()}
    return {line.strip() for line in raw.splitlines() if line.strip()}


# [진입점] DB에서 대기 리뷰를 조회해 1건씩 라벨링하고 짧은 트랜잭션으로 SQLite에 저장합니다.
def main() -> None:
    """Run incremental Ollama labeling against SQLite with schema validation and fallback."""
    args = parse_args()
    # --think 활성화 시 생각 토큰 공간을 위해 num_ctx=8192, timeout=600초를 기본값으로 사용합니다.
    num_ctx = args.num_ctx if args.num_ctx is not None else (8192 if args.think else DEFAULT_NUM_CTX)
    timeout = args.timeout if args.timeout is not None else (600 if args.think else 240)
    target_ids = _load_target_ids(args.ids_file)
    init_db(args.db)

    conn = get_connection(args.db)
    try:
        stats = get_db_stats(conn)
        fetch_limit = None if target_ids is not None else args.limit
        if args.overwrite:
            pending = get_all_reviews(conn, limit=fetch_limit)
        else:
            # DB에서 아직 라벨이 없거나(NULL) 본문이 수정된(is_stale=1) 리뷰만 우선순위 순으로 가져옵니다.
            pending = get_pending_reviews(conn, limit=fetch_limit, include_stale=True)
        if target_ids is not None:
            pending = [r for r in pending if str(r["review_id"]) in target_ids]
            if args.limit is not None and args.limit > 0:
                pending = pending[: args.limit]
    finally:
        conn.close()

    print(
        f"[Labeling] DB reviews={stats['reviews']}, Fresh={stats['labeled_fresh']}, "
        f"Stale={stats['labeled_stale']}, Selected pending={len(pending)}, think={args.think} "
        f"(num_ctx={num_ctx}, timeout={timeout}s)"
    )

    if not pending:
        print("[Labeling] All target reviews are already labeled.")
        return

    installed = fetch_installed_models(args.ollama_url)
    active_model = select_initial_model(
        installed, args.ollama_model, args.fallback_model
    )

    success_count = 0
    fail_count = 0
    empty_thinking_count = 0
    wall_latencies: List[float] = []
    ollama_durations: List[float] = []

    # 대기 중인 리뷰를 하나씩 순회하며 Ollama로 라벨링합니다.
    for rec in tqdm(pending, desc=f"Labeling ({active_model}{'+think' if args.think else ''})"):
        labels: Optional[Dict[str, str]] = None
        thinking_len = 0
        req_latency: Dict[str, float] = {}
        # 네트워크 오류나 JSON 파싱 실패 시 최대 3회까지 재시도합니다.
        for attempt in range(1, args.max_retries + 1):
            try:
                labels, thinking_len = call_ollama_label(
                    args.ollama_url,
                    active_model,
                    rec["text"],
                    num_ctx,
                    timeout=timeout,
                    think=args.think,
                    return_meta=True,
                    latency_out=req_latency,
                )
                break
            except (requests.RequestException, json.JSONDecodeError, ValueError) as exc:
                if (
                    isinstance(exc, requests.RequestException)
                    and active_model != args.fallback_model
                    and args.fallback_model in installed
                ):
                    print(
                        f"\n[WARNING] Primary model '{active_model}' failed ({exc}). "
                        f"Switching to fallback '{args.fallback_model}'."
                    )
                    active_model = args.fallback_model
                elif attempt == args.max_retries:
                    print(
                        f"\n[WARNING] Skipped review_id={rec['review_id']} "
                        f"after {args.max_retries} retries: {exc}"
                    )

        if labels is not None:
            if args.think and thinking_len == 0:
                empty_thinking_count += 1
            # 추론 모드로 생성된 라벨은 '+think' 접미사로 모델 이력을 구분합니다.
            stored_model = f"{active_model}+think" if args.think else active_model
            out_rec = {
                "review_id": rec["review_id"],
                "labels": labels,
                "model": stored_model,
                "label_source": "ollama",
                "labeled_text_hash": rec.get("text_hash", ""),
            }
            conn = get_connection(args.db)
            try:
                # 1건 성공할 때마다 짧게 DB를 열어 저장하므로 중간에 중단돼도 작업이 유실되지 않습니다.
                upsert_review_labels(conn, [out_rec])
            finally:
                conn.close()
            success_count += 1
            if "wall_s" in req_latency:
                wall_latencies.append(req_latency["wall_s"])
            if "total_duration_s" in req_latency:
                ollama_durations.append(req_latency["total_duration_s"])
        else:
            fail_count += 1

    print(
        f"[Done] Labeled {success_count} reviews, failed {fail_count}. "
        f"Saved to: {args.db}"
    )
    if wall_latencies:
        dur_part = (
            f", ollama_total_median={statistics.median(ollama_durations):.3f}s"
            if ollama_durations
            else ""
        )
        print(
            f"[Latency] requests={len(wall_latencies)}, "
            f"wall_median={statistics.median(wall_latencies):.3f}s, "
            f"wall_mean={statistics.fmean(wall_latencies):.3f}s{dur_part}"
        )
    if args.think and empty_thinking_count > 0:
        print(
            f"[WARNING] --think was enabled, but {empty_thinking_count}/{success_count} "
            "responses returned empty 'thinking' (check Ollama version/model compatibility)."
        )
    if args.unload_after:
        unload_ollama_model(args.ollama_url, active_model)


if __name__ == "__main__":
    main()
