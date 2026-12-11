"""Stage 6: Target-driven iterative collection, prioritization, labeling, and diagnosis loop."""
# ============================================================================
# [6단계: 목표 달성 자동 루프] 06_collect_until_target.py
# - 역할: 18개 핵심 슬롯의 최소 표본 수가 --target-min-class에 도달할 때까지
#         00(수집) -> 05(선별) -> 01(라벨링) -> 04(진단) 루프를 자동 실행합니다.
# ============================================================================

import argparse
import os
import subprocess
import sys
from typing import Any, Dict, List

from absa_common import ASPECTS, save_json
from absa_db import (
    DEFAULT_DB_PATH,
    check_empty_db_with_legacy,
    get_connection,
    get_db_stats,
    get_labeled_reviews,
    get_restaurants,
    init_db,
)

# 수동 수집 루프의 종료 기준이 되는 18개 핵심 슬롯(6속성 x 3극성) 정의
CORE_LABELS = ("not_mentioned", "positive", "negative")


# [진행도 집계] SQLite 유효 라벨 기준 18개 핵심 슬롯과 6개 mixed 슬롯의 최소 표본 수를 계산합니다.
def _compute_slot_stats(db_path: str) -> Dict[str, Any]:
    """Compute minimum counts across the 18 core slots and 6 mixed slots from SQLite."""
    conn = get_connection(db_path)
    try:
        records = get_labeled_reviews(conn, include_stale=False)
    finally:
        conn.close()
    if not records:
        return {"total_labeled": 0, "min_18_slot_count": 0, "min_mixed_count": 0}

    # 18개 핵심 슬롯 중 가장 표본이 적은 슬롯 개수를 계산합니다.
    core_counts = [
        sum(1 for r in records if r["labels"][aspect] == lbl)
        for aspect in ASPECTS
        for lbl in CORE_LABELS
    ]
    # 6개 mixed 슬롯의 최소 표본 수도 별도로 추적합니다(루프 종료 후 조건부 증강용).
    mixed_counts = [
        sum(1 for r in records if r["labels"][aspect] == "mixed")
        for aspect in ASPECTS
    ]
    return {
        "total_labeled": len(records),
        "min_18_slot_count": min(core_counts),
        "min_mixed_count": min(mixed_counts),
    }


# [서브프로세스 실행] 파이프라인 각 단계 스크립트를 순차 실행하고 종료 코드를 반환합니다.
def _run_cmd(cmd: List[str]) -> int:
    print(f"\n[Loop] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 06_collect_until_target.py."""
    parser = argparse.ArgumentParser(
        description="Target-driven collection & labeling orchestrator (00 -> 05 -> 01 -> 04)."
    )
    parser.add_argument(
        "--queries",
        type=str,
        default="강남역 음식점,홍대 음식점,잠실 음식점",
        help="Comma-separated commercial-district queries",
    )
    parser.add_argument("--target-min-class", type=int, default=100)
    parser.add_argument("--max-total-reviews", type=int, default=5000)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--restaurants-per-iter", type=int, default=15)
    parser.add_argument("--batch-label-size", type=int, default=400)
    parser.add_argument("--max-reviews-per-place", type=int, default=200)
    parser.add_argument("--max-chips", type=int, default=8)
    parser.add_argument(
        "--chip-order",
        type=str,
        choices=["default", "count-desc", "count-asc", "aspect-priority"],
        default="aspect-priority",
    )
    parser.add_argument("--augment-mixed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--ignore-block-cooldown", action="store_true")
    parser.add_argument("--db", type=str, default=DEFAULT_DB_PATH, help="SQLite database path")
    parser.add_argument("--collected-dir", type=str, default="data/collected")
    parser.add_argument("--budget-dir", type=str, default="outputs/budget")
    parser.add_argument("--augment-out", type=str, default="outputs/augmented_reviews.jsonl")
    return parser.parse_args()


# [진입점] 목표 표본 도달 또는 상한 도달까지 00->05->01->04 루프를 오케스트레이션합니다.
def main() -> None:
    """Run iterative collection, prioritization, labeling, and diagnosis until target or cap."""
    args = parse_args()
    py = sys.executable
    init_db(args.db)

    conn = get_connection(args.db)
    try:
        # DB가 비어 있고 기존 레거시 JSONL 파일이 있으면 마이그레이션 안내를 출력합니다.
        check_empty_db_with_legacy(conn, collected_dir=args.collected_dir)
    finally:
        conn.close()

    queries = [q.strip() for q in args.queries.split(",") if q.strip()]
    query_idx = 0

    stats = _compute_slot_stats(args.db)
    iterations: List[Dict[str, Any]] = []
    termination_reason = "max_iterations"

    if stats["total_labeled"] > 0 and stats["min_18_slot_count"] >= args.target_min_class:
        termination_reason = "target_reached"
        print(
            f"[Loop] Target already met (min_18_slot_count={stats['min_18_slot_count']} >= "
            f"{args.target_min_class})."
        )
    else:
        for it in range(1, args.max_iterations + 1):
            conn = get_connection(args.db)
            try:
                db_stats = get_db_stats(conn)
                uncollected = len(get_restaurants(conn, only_uncollected=True))
            finally:
                conn.close()

            total_collected = db_stats["reviews"]
            # 최대 수집 상한(기본 5,000건)에 도달하면 무한 수집을 막기 위해 루프를 종료합니다.
            if total_collected >= args.max_total_reviews:
                termination_reason = "max_total_reviews"
                break

            # 미수집 매장이 부족하면 다음 상권 검색어로 Phase A(places-only)를 추가 실행합니다.
            while uncollected < args.restaurants_per_iter and query_idx < len(queries):
                q = queries[query_idx]
                query_idx += 1
                cmd_places = [
                    py,
                    "00_collect_naver.py",
                    "--stage",
                    "places-only",
                    "--db",
                    args.db,
                    "--query",
                    q,
                    "--output-dir",
                    args.collected_dir,
                    "--max-restaurants",
                    str(max(25, args.restaurants_per_iter * 2)),
                ]
                if args.headless:
                    cmd_places.append("--headless")
                if args.ignore_block_cooldown:
                    cmd_places.append("--ignore-block-cooldown")
                rc = _run_cmd(cmd_places)
                # 00단계가 차단/쿨다운으로 exit 2를 반환하면 즉시 loop_summary.json 저장 후 중단합니다.
                if rc == 2:
                    print("[Loop] Blocked/cooldown during places-only. Saving loop_summary.json and halting.")
                    save_json(
                        os.path.join(args.budget_dir, "loop_summary.json"),
                        {
                            "iterations": iterations,
                            "termination_reason": "blocked_halted",
                            "target_min_class": args.target_min_class,
                            "augment_executed": False,
                        },
                    )
                    sys.exit(2)
                conn = get_connection(args.db)
                try:
                    uncollected = len(get_restaurants(conn, only_uncollected=True))
                finally:
                    conn.close()

            if uncollected == 0 and query_idx >= len(queries):
                termination_reason = "queries_exhausted"
                break

            cmd_collect = [
                py,
                "00_collect_naver.py",
                "--stage",
                "reviews-only",
                "--db",
                args.db,
                "--output-dir",
                args.collected_dir,
                "--max-restaurants",
                str(args.restaurants_per_iter),
                "--max-reviews-per-place",
                str(args.max_reviews_per_place),
                "--max-chips",
                str(args.max_chips),
                "--chip-order",
                args.chip_order,
            ]
            if args.headless:
                cmd_collect.append("--headless")
            if args.ignore_block_cooldown:
                cmd_collect.append("--ignore-block-cooldown")
            rc = _run_cmd(cmd_collect)
            if rc == 2:
                print("[Loop] Blocked/cooldown during reviews-only. Saving loop_summary.json and halting.")
                save_json(
                    os.path.join(args.budget_dir, "loop_summary.json"),
                    {
                        "iterations": iterations,
                        "termination_reason": "blocked_halted",
                        "target_min_class": args.target_min_class,
                        "augment_executed": False,
                    },
                )
                sys.exit(2)

            _run_cmd(
                [
                    py,
                    "05_prioritize_and_augment.py",
                    "--mode",
                    "prioritize",
                    "--db",
                    args.db,
                    "--target-total",
                    str(args.batch_label_size),
                ]
            )

            conn = get_connection(args.db)
            try:
                pending_count = get_db_stats(conn)["pending_reviews"]
            finally:
                conn.close()

            before_labeled = stats["total_labeled"]
            # DB에 대기 중인 리뷰가 있을 때만 01_label_ollama.py를 호출합니다.
            if pending_count > 0:
                _run_cmd(
                    [
                        py,
                        "01_label_ollama.py",
                        "--db",
                        args.db,
                        "--limit",
                        str(args.batch_label_size),
                    ]
                )
            else:
                print("[Loop] 0 pending reviews in DB; skipping 01_label_ollama.py.")

            stats = _compute_slot_stats(args.db)
            if stats["total_labeled"] >= 10:
                _run_cmd(
                    [
                        py,
                        "04_budget_analysis.py",
                        "--db",
                        args.db,
                        "--output-dir",
                        args.budget_dir,
                        "--mode",
                        "diagnose",
                        "--min-per-class",
                        str(args.target_min_class),
                    ]
                )

            conn = get_connection(args.db)
            try:
                total_collected = get_db_stats(conn)["reviews"]
            finally:
                conn.close()

            iter_rec = {
                "iteration": it,
                "collected_total": total_collected,
                "newly_prioritized": min(args.batch_label_size, pending_count),
                "newly_labeled": max(0, stats["total_labeled"] - before_labeled),
                "min_18_slot_count": stats["min_18_slot_count"],
                "min_polar_slot_count": stats["min_18_slot_count"],
            }
            iterations.append(iter_rec)
            print(f"[Loop] Iteration {it} summary: {iter_rec}")

            if stats["min_18_slot_count"] >= args.target_min_class:
                termination_reason = "target_reached"
                break
            if total_collected >= args.max_total_reviews:
                termination_reason = "max_total_reviews"
                break

    augment_executed = False
    # 수집 루프가 끝난 뒤에도 mixed 슬롯이 부족하면 학습 전용 합성 증강을 1회 실행합니다.
    if args.augment_mixed and stats["total_labeled"] > 0:
        if stats["min_mixed_count"] < args.target_min_class:
            augment_executed = True
            _run_cmd(
                [
                    py,
                    "05_prioritize_and_augment.py",
                    "--mode",
                    "augment",
                    "--db",
                    args.db,
                    "--augment-out",
                    args.augment_out,
                    "--target-per-slot",
                    str(args.target_min_class),
                    "--max-augment",
                    str(6 * args.target_min_class),
                ]
            )

    summary = {
        "iterations": iterations,
        "termination_reason": termination_reason,
        "target_min_class": args.target_min_class,
        "augment_executed": augment_executed,
    }
    summary_path = os.path.join(args.budget_dir, "loop_summary.json")
    # 전체 반복 요약(종료 사유, 이터레이션별 통계)을 JSON으로 저장합니다.
    save_json(summary_path, summary)
    print(f"\n[Loop Done] reason={termination_reason} | summary={summary_path}")
    if augment_executed:
        print(
            "[Next] Train with augmented data:\n"
            f"  uv run 02_train_electra.py --db {args.db} "
            f"--augment-input {args.augment_out} --epochs 10 --class-weights"
        )


if __name__ == "__main__":
    main()
