"""Idempotent migration from legacy MVP JSONL/CSV files into SQLite and on-demand export CLI."""
# ============================================================================
# [데이터 적재·이관 CLI] migrate_to_sqlite.py
# - 역할: (1) 훈련생 실습용 가상 샘플 CSV(--sample-csv) 적재,
#         (2) 기존 MVP JSONL 파일의 멱등성(중복 없는) SQLite 이관,
#         (3) 필요 시 DB 내용을 CSV/JSONL로 내보내는(--export) 도구입니다.
# ============================================================================

import argparse
import hashlib
import json
import os
from typing import Any, Dict, List

from absa_common import ASPECTS, LABELS, load_reviews
from absa_db import (
    DEFAULT_DB_PATH,
    export_reviews_to_csv,
    export_table_to_jsonl,
    get_connection,
    get_db_stats,
    init_db,
    upsert_restaurants,
    upsert_review_labels,
    upsert_reviews,
)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


# [레거시 이관] 기존 JSONL 파일들을 중복 없이 멱등성 있게 SQLite로 이관합니다 (합성 데이터 제외).
def migrate_legacy_files(
    db_path: str = DEFAULT_DB_PATH,
    collected_dir: str = "data/collected",
    labeled_jsonl: str = "outputs/labeled_reviews.jsonl",
) -> Dict[str, int]:
    """Idempotently import legacy restaurants, raw/collected reviews, and labels into SQLite."""
    init_db(db_path)

    restaurants_by_id: Dict[str, Dict[str, Any]] = {}
    # restaurants.jsonl과 raw_places.jsonl을 차례로 읽어 같은 place_id 정보를 하나로 병합합니다.
    for path in (
        os.path.join(collected_dir, "restaurants.jsonl"),
        os.path.join(collected_dir, "raw_places.jsonl"),
    ):
        for rec in _read_jsonl(path):
            pid = str(rec.get("place_id") or "").strip()
            # sample_reviews.csv에 place_id가 없으면 매장명 해시로 결정적 ID(sample_...)를 만듭니다.
            if not pid:
                continue
            merged = restaurants_by_id.get(pid, {})
            # 비어 있지 않은 최신 메타데이터(영업시간, 좌표 등)가 있으면 덮어쓰고 빈 값은 기존 값을 유지합니다.
            for k, v in rec.items():
                if v not in (None, "", []):
                    merged[k] = v
                elif k not in merged:
                    merged[k] = v
            restaurants_by_id[pid] = merged

    reviews_by_id: Dict[str, Dict[str, Any]] = {}
    for path in (
        os.path.join(collected_dir, "collected_reviews.jsonl"),
        os.path.join(collected_dir, "raw_reviews.jsonl"),
    ):
        for rec in _read_jsonl(path):
            rid = str(rec.get("review_id") or "").strip()
            pid = str(rec.get("place_id") or "").strip()
            if not rid or not pid:
                continue
            merged = reviews_by_id.get(rid, {})
            for k, v in rec.items():
                if v not in (None, "", []):
                    merged[k] = v
                elif k not in merged:
                    merged[k] = v
            reviews_by_id[rid] = merged

    labels_list: List[Dict[str, Any]] = []
    extra_reviews_from_labels: List[Dict[str, Any]] = []
    for rec in _read_jsonl(labeled_jsonl):
        # 합성 증강 데이터(is_synthetic=True)는 실데이터 DB에 절대 섞이지 않도록 건너뜁니다.
        if rec.get("is_synthetic"):
            continue
        rid = str(rec.get("review_id") or "").strip()
        lbls = rec.get("labels") or {}
        if not rid or not all(lbls.get(a) in LABELS for a in ASPECTS):
            continue
        # 라벨 파일에만 있고 리뷰 파일에 없는 레코드는 임시 매장 ID로 보완해 고아 데이터를 막습니다.
        if rid not in reviews_by_id and rec.get("text"):
            extra_reviews_from_labels.append(
                {
                    "review_id": rid,
                    "place_id": str(rec.get("place_id") or "legacy_unknown"),
                    "restaurant_name": str(rec.get("restaurant_name") or "legacy_unknown"),
                    "text": rec["text"],
                }
            )
        labels_list.append(rec)

    conn = get_connection(db_path)
    try:
        # 1) 부모 테이블인 restaurants를 먼저 UPSERT하여 외래키 무결성을 지킵니다.
        rest_cnt = upsert_restaurants(conn, list(restaurants_by_id.values()))
        # 2) 리뷰 본문을 정규화·마스킹해 UPSERT합니다.
        rev_cnt, stale_cnt = upsert_reviews(
            conn, list(reviews_by_id.values()) + extra_reviews_from_labels
        )
        # 3) 기존 라벨을 review_labels 테이블에 UPSERT합니다.
        lbl_cnt = upsert_review_labels(conn, labels_list)
        stats = get_db_stats(conn)
    finally:
        conn.close()

    print(
        f"[Migrate] Processed restaurants={rest_cnt}, reviews={rev_cnt} (stale={stale_cnt}), "
        f"labels={lbl_cnt} -> {db_path}"
    )
    print(
        f"[DB Stats] restaurants={stats['restaurants']}, reviews={stats['reviews']}, "
        f"labeled_fresh={stats['labeled_fresh']}, labeled_stale={stats['labeled_stale']}, "
        f"pending={stats['pending_reviews']}"
    )
    return stats


# [훈련생 실습 적재] data/sample_reviews.csv를 읽어 SQLite에 가상 매장과 리뷰를 바로 적재합니다.
def import_sample_csv(
    db_path: str = DEFAULT_DB_PATH,
    sample_csv: str = "data/sample_reviews.csv",
) -> Dict[str, int]:
    """Import synthetic sample CSV (e.g. data/sample_reviews.csv) into SQLite for trainee labs."""
    init_db(db_path)
    rows = load_reviews(sample_csv)
    rest_map: Dict[str, Dict[str, Any]] = {}
    review_rows: List[Dict[str, Any]] = []
    for r in rows:
        rest_name = str(r.get("restaurant_name") or "sample_restaurant").strip()
        pid = str(r.get("place_id") or "").strip()
        if not pid:
            pid = f"sample_{hashlib.sha1(rest_name.encode('utf-8')).hexdigest()[:8]}"
        rest_map.setdefault(
            pid,
            {"place_id": pid, "restaurant_name": rest_name, "query": "sample_csv"},
        )
        review_rows.append(
            {
                "review_id": str(r["review_id"]).strip(),
                "place_id": pid,
                "restaurant_name": rest_name,
                "text": r["text"],
                "sort_order": "sample",
            }
        )

    conn = get_connection(db_path)
    try:
        rest_cnt = upsert_restaurants(conn, list(rest_map.values()), query="sample_csv")
        rev_cnt, stale_cnt = upsert_reviews(conn, review_rows)
        stats = get_db_stats(conn)
    finally:
        conn.close()

    print(
        f"[Sample Import] Loaded restaurants={rest_cnt}, reviews={rev_cnt} (stale={stale_cnt}) "
        f"from {sample_csv} -> {db_path}"
    )
    print(
        f"[DB Stats] restaurants={stats['restaurants']}, reviews={stats['reviews']}, "
        f"pending={stats['pending_reviews']}"
    )
    return stats


# [CLI 파서] --db, --sample-csv, --export, --export-out 인자를 정의합니다.
def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for migrate_to_sqlite.py."""
    parser = argparse.ArgumentParser(
        description="Idempotent legacy JSONL/CSV migration into SQLite and on-demand export."
    )
    parser.add_argument("--db", type=str, default=DEFAULT_DB_PATH, help="SQLite database path")
    parser.add_argument("--collected-dir", type=str, default="data/collected")
    parser.add_argument("--labeled-jsonl", type=str, default="outputs/labeled_reviews.jsonl")
    parser.add_argument(
        "--sample-csv",
        type=str,
        default=None,
        help="Optional sample CSV (e.g., data/sample_reviews.csv) to load into SQLite for labs",
    )
    parser.add_argument(
        "--export",
        type=str,
        choices=["restaurants", "reviews", "labeled_reviews", "predictions"],
        default=None,
        help="On-demand export target instead of migration",
    )
    parser.add_argument("--export-out", type=str, default=None, help="Output file path for --export")
    args = parser.parse_args()
    if args.export and not args.export_out:
        parser.error("--export-out is required when --export is specified.")
    return args


# [진입점] 옵션에 따라 온디맨드 내보내기, 샘플 CSV 적재, 또는 레거시 JSONL 이관을 실행합니다.
def main() -> None:
    """Run legacy migration or on-demand export."""
    args = parse_args()
    # --export 지정 시 DB 조회 결과를 JSONL 또는 CSV 파일로 내보냅니다.
    if args.export:
        init_db(args.db)
        conn = get_connection(args.db)
        try:
            if args.export == "reviews" and args.export_out.lower().endswith(".csv"):
                n = export_reviews_to_csv(conn, args.export_out)
            else:
                n = export_table_to_jsonl(conn, args.export, args.export_out)
        finally:
            conn.close()
        print(f"[Export] Exported {n} {args.export} rows -> {args.export_out}")
    elif args.sample_csv:
        import_sample_csv(args.db, args.sample_csv)
    else:
        migrate_legacy_files(args.db, args.collected_dir, args.labeled_jsonl)


if __name__ == "__main__":
    main()
