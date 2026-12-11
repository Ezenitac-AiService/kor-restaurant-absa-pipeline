"""SQLite persistence layer for ABSA restaurants, reviews, labels, and analysis runs."""
# ============================================================================
# [저장소 계층] absa_db.py
# - 역할: SQLite3(WAL 모드, 외래키 강제) 기반의 구조화된 영속성 계층입니다.
# - 핵심 개념: DELETE+INSERT 방식인 INSERT OR REPLACE 대신 ON CONFLICT DO UPDATE를
#              사용해 자식 테이블 연쇄 삭제를 막고, 본문(text_hash) 변경 시에만
#              is_stale=1을 전파하여 불필요한 LLM 재라벨링을 방지합니다.
# ============================================================================

import csv
import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from absa_common import ASPECTS, LABELS, mask_pii

DEFAULT_DB_PATH = "data/absa.db"
SCHEMA_VERSION = 2

_VALID_LABELS_SQL = "('not_mentioned', 'positive', 'negative', 'mixed')"

# 6개 테이블(schema_meta, restaurants, reviews, review_labels, analysis_runs, review_predictions)과 2개 뷰 정의
SCHEMA_DDL = f"""
CREATE TABLE IF NOT EXISTS schema_meta (
    version INTEGER PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS restaurants (
    place_id TEXT PRIMARY KEY,
    restaurant_name TEXT NOT NULL,
    category TEXT DEFAULT '',
    address TEXT DEFAULT '',
    road_address TEXT DEFAULT '',
    latitude REAL,
    longitude REAL,
    visitor_review_count INTEGER,
    blog_review_count INTEGER,
    source_url TEXT DEFAULT '',
    business_hours_json TEXT DEFAULT '[]',
    keyword_stats_json TEXT DEFAULT '[]',
    search_queries_json TEXT DEFAULT '[]',
    reviews_collected_at TEXT,
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reviews (
    review_id TEXT PRIMARY KEY,
    place_id TEXT NOT NULL,
    text TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    owner_reply TEXT DEFAULT '',
    visit_date TEXT DEFAULT '',
    visit_count INTEGER,
    media_count INTEGER DEFAULT 0,
    sort_order TEXT DEFAULT '',
    voted_keywords_json TEXT DEFAULT '[]',
    priority_score REAL NOT NULL DEFAULT 0.0,
    selection_source TEXT NOT NULL DEFAULT 'random' CHECK (selection_source IN ('random', 'prioritized', 'unselected')),
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (place_id) REFERENCES restaurants(place_id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_reviews_place_id ON reviews(place_id);
CREATE INDEX IF NOT EXISTS idx_reviews_priority ON reviews(priority_score DESC, first_seen_at ASC);

CREATE TABLE IF NOT EXISTS review_labels (
    review_id TEXT PRIMARY KEY,
    taste TEXT NOT NULL CHECK (taste IN {_VALID_LABELS_SQL}),
    portion TEXT NOT NULL CHECK (portion IN {_VALID_LABELS_SQL}),
    price TEXT NOT NULL CHECK (price IN {_VALID_LABELS_SQL}),
    cleanliness TEXT NOT NULL CHECK (cleanliness IN {_VALID_LABELS_SQL}),
    atmosphere TEXT NOT NULL CHECK (atmosphere IN {_VALID_LABELS_SQL}),
    kindness TEXT NOT NULL CHECK (kindness IN {_VALID_LABELS_SQL}),
    label_source TEXT NOT NULL DEFAULT 'ollama',
    model_name TEXT NOT NULL DEFAULT '',
    labeled_text_hash TEXT NOT NULL DEFAULT '',
    is_stale INTEGER NOT NULL DEFAULT 0 CHECK (is_stale IN (0, 1)),
    labeled_at TEXT NOT NULL,
    FOREIGN KEY (review_id) REFERENCES reviews(review_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_review_labels_stale ON review_labels(is_stale);

CREATE TABLE IF NOT EXISTS analysis_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_dir TEXT NOT NULL,
    model_name TEXT NOT NULL,
    checkpoint_hash TEXT NOT NULL,
    is_incremental INTEGER NOT NULL DEFAULT 0 CHECK (is_incremental IN (0, 1)),
    review_count INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_analysis_runs_ckpt ON analysis_runs(checkpoint_hash, run_id DESC);

CREATE TABLE IF NOT EXISTS review_predictions (
    run_id INTEGER NOT NULL,
    review_id TEXT NOT NULL,
    taste TEXT NOT NULL CHECK (taste IN {_VALID_LABELS_SQL}),
    portion TEXT NOT NULL CHECK (portion IN {_VALID_LABELS_SQL}),
    price TEXT NOT NULL CHECK (price IN {_VALID_LABELS_SQL}),
    cleanliness TEXT NOT NULL CHECK (cleanliness IN {_VALID_LABELS_SQL}),
    atmosphere TEXT NOT NULL CHECK (atmosphere IN {_VALID_LABELS_SQL}),
    kindness TEXT NOT NULL CHECK (kindness IN {_VALID_LABELS_SQL}),
    taste_conf REAL NOT NULL,
    portion_conf REAL NOT NULL,
    price_conf REAL NOT NULL,
    cleanliness_conf REAL NOT NULL,
    atmosphere_conf REAL NOT NULL,
    kindness_conf REAL NOT NULL,
    evaluated_text_hash TEXT NOT NULL,
    is_stale INTEGER NOT NULL DEFAULT 0 CHECK (is_stale IN (0, 1)),
    predicted_at TEXT NOT NULL,
    PRIMARY KEY (run_id, review_id),
    FOREIGN KEY (run_id) REFERENCES analysis_runs(run_id) ON DELETE CASCADE,
    FOREIGN KEY (review_id) REFERENCES reviews(review_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_review_predictions_review_id ON review_predictions(review_id);

CREATE VIEW IF NOT EXISTS v_pending_reviews AS
SELECT
    r.review_id,
    r.place_id,
    rest.restaurant_name,
    r.text,
    r.text_hash,
    r.priority_score,
    r.first_seen_at
FROM reviews r
JOIN restaurants rest ON rest.place_id = r.place_id
LEFT JOIN review_labels rl ON rl.review_id = r.review_id
WHERE rl.review_id IS NULL OR rl.is_stale = 1;

CREATE VIEW IF NOT EXISTS v_latest_predictions AS
SELECT
    rp.*,
    r.place_id,
    rest.restaurant_name,
    r.text
FROM review_predictions rp
JOIN reviews r ON r.review_id = rp.review_id
JOIN restaurants rest ON rest.place_id = r.place_id
WHERE rp.run_id = (
    SELECT MAX(run_id) FROM analysis_runs WHERE completed_at IS NOT NULL
);
"""


# [시간 유틸] 현재 UTC 시각을 ISO-8601 문자열로 반환합니다.
def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# [변경 감지] 정규화된 리뷰 본문의 SHA-256 해시를 계산해 내용 수정 여부를 판별합니다.
def compute_text_hash(text: str) -> str:
    """Return SHA-256 hex digest of normalized UTF-8 text."""
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()


# [정규화] 수집·마이그레이션 시 동일하게 PII 마스킹 및 앞뒤 공백 제거를 수행합니다.
def normalize_review_text(raw_text: str) -> str:
    """Normalize and PII-mask review text consistently across collection and migration."""
    return mask_pii(raw_text or "").strip()


# [DB 연결] WAL 모드(동시 읽기), 30초 busy_timeout, 외래키(FK) 강제가 켜진 SQLite 연결을 엽니다.
def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL mode, busy timeout, and foreign keys."""
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    # 최대 30초까지 잠금 대기를 허용해 동시 접근 시 즉시 실패하지 않도록 합니다.
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    # SQLite는 연결마다 외래키 검사가 기본 OFF이므로 매번 명시적으로 ON 설정합니다.
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    return conn


# [초기화] 테이블·인덱스·뷰(v_pending_reviews, v_latest_predictions)와 schema_meta 버전(2)을 생성합니다.
def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Initialize SQLite schema, indexes, views, and schema_meta version row."""
    conn = get_connection(db_path)
    try:
        with conn:
            # 아직 테이블이 없으면 전체 스키마·인덱스·뷰를 한 번에 생성합니다.
            conn.executescript(SCHEMA_DDL)
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(reviews)").fetchall()}
            if "selection_source" not in cols:
                conn.execute(
                    "ALTER TABLE reviews ADD COLUMN selection_source TEXT NOT NULL DEFAULT 'random' "
                    "CHECK (selection_source IN ('random', 'prioritized', 'unselected'))"
                )
                conn.execute(
                    "UPDATE reviews SET selection_source = 'prioritized' WHERE priority_score > 1.0"
                )
            conn.execute(
                """
                INSERT INTO schema_meta (version, description, applied_at)
                VALUES (?, ?, ?)
                ON CONFLICT(version) DO NOTHING
                """,
                (SCHEMA_VERSION, "Added reviews.selection_source for leakage-free split tracking", utc_now_iso()),
            )
    finally:
        conn.close()


# [안내] DB가 비어 있는데 기존 JSONL 파일이 남아 있으면 migrate_to_sqlite.py 실행 안내를 출력합니다.
def check_empty_db_with_legacy(
    conn: sqlite3.Connection,
    collected_dir: str = "data/collected",
    labeled_jsonl: str = "outputs/labeled_reviews.jsonl",
) -> bool:
    """Log a helpful notice if the database is empty while legacy MVP files exist."""
    rest_count = conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0]
    rev_count = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    # 이미 DB에 데이터가 있으면 레거시 안내를 띄우지 않고 종료합니다.
    if rest_count > 0 or rev_count > 0:
        return False

    legacy_candidates = [
        os.path.join(collected_dir, "raw_places.jsonl"),
        os.path.join(collected_dir, "restaurants.jsonl"),
        os.path.join(collected_dir, "raw_reviews.jsonl"),
        os.path.join(collected_dir, "collected_reviews.jsonl"),
        labeled_jsonl,
    ]
    found = [p for p in legacy_candidates if os.path.exists(p)]
    if found:
        print(
            "[DB Notice] SQLite database is empty while legacy files exist "
            f"({len(found)} files found, e.g. {found[0]}). "
            "Run `uv run migrate_to_sqlite.py` to backfill existing data."
        )
        return True
    return False


def _merge_json_queries(existing_json: Optional[str], incoming_queries: Iterable[str]) -> str:
    merged: List[str] = []
    seen = set()
    if existing_json:
        try:
            parsed = json.loads(existing_json)
            if isinstance(parsed, list):
                for q in parsed:
                    qs = str(q).strip()
                    if qs and qs not in seen:
                        seen.add(qs)
                        merged.append(qs)
        except json.JSONDecodeError:
            pass
    for q in incoming_queries:
        qs = str(q).strip()
        if qs and qs not in seen:
            seen.add(qs)
            merged.append(qs)
    return json.dumps(merged, ensure_ascii=False)


def _extract_coords(record: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    lat = record.get("latitude")
    lng = record.get("longitude")
    coords = record.get("coordinates")
    if isinstance(coords, dict):
        if lat is None:
            lat = coords.get("lat") if coords.get("lat") is not None else coords.get("y")
        if lng is None:
            lng = coords.get("lng") if coords.get("lng") is not None else coords.get("x")
    try:
        lat_f = float(lat) if lat not in (None, "") else None
    except (TypeError, ValueError):
        lat_f = None
    try:
        lng_f = float(lng) if lng not in (None, "") else None
    except (TypeError, ValueError):
        lng_f = None
    return lat_f, lng_f


def _to_int_or_none(val: Any) -> Optional[int]:
    if val in (None, ""):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


# [매장 UPSERT] place_id 충돌 시 삭제 없이 제자리 갱신하며, search_queries_json에 검색어를 중복 없이 병합합니다.
def upsert_restaurants(
    conn: sqlite3.Connection,
    restaurants: List[Dict[str, Any]],
    query: Optional[str] = None,
    mark_reviews_collected: bool = False,
) -> int:
    """In-place UPSERT for restaurants; merges search_queries and preserves existing rich metadata."""
    if not restaurants:
        return 0

    now = utc_now_iso()
    count = 0
    with conn:
        for rec in restaurants:
            place_id = str(rec.get("place_id") or "").strip()
            if not place_id:
                continue
            name = str(rec.get("restaurant_name") or place_id).strip()
            category = str(rec.get("category") or "").strip()
            address = str(rec.get("address") or "").strip()
            road_address = str(rec.get("road_address") or "").strip()
            lat, lng = _extract_coords(rec)
            visitor_cnt = _to_int_or_none(rec.get("visitor_review_count"))
            blog_cnt = _to_int_or_none(rec.get("blog_review_count"))
            source_url = str(rec.get("source_url") or "").strip()

            hours_val = rec.get("business_hours")
            hours_json = json.dumps(hours_val, ensure_ascii=False) if hours_val else "[]"
            kw_val = rec.get("keyword_stats")
            kw_json = json.dumps(kw_val, ensure_ascii=False) if kw_val else "[]"

            incoming_queries: List[str] = []
            if query:
                incoming_queries.append(query)
            if rec.get("query"):
                incoming_queries.append(str(rec["query"]))
            if isinstance(rec.get("search_queries"), list):
                incoming_queries.extend(str(q) for q in rec["search_queries"])

            row = conn.execute(
                "SELECT search_queries_json, reviews_collected_at FROM restaurants WHERE place_id = ?",
                (place_id,),
            ).fetchone()
            existing_queries_json = row["search_queries_json"] if row else None
            # 기존 검색어 목록과 새 검색어를 합쳐 중복 없이 JSON 배열로 유지합니다.
            merged_queries_json = _merge_json_queries(existing_queries_json, incoming_queries)

            collected_at = now if mark_reviews_collected else rec.get("reviews_collected_at")

            conn.execute(
                """
                INSERT INTO restaurants (
                    place_id, restaurant_name, category, address, road_address,
                    latitude, longitude, visitor_review_count, blog_review_count,
                    source_url, business_hours_json, keyword_stats_json,
                    search_queries_json, reviews_collected_at, first_seen_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(place_id) DO UPDATE SET
                    restaurant_name = CASE
                        WHEN excluded.restaurant_name != '' AND excluded.restaurant_name != excluded.place_id
                        THEN excluded.restaurant_name ELSE restaurants.restaurant_name END,
                    category = CASE WHEN excluded.category != '' THEN excluded.category ELSE restaurants.category END,
                    address = CASE WHEN excluded.address != '' THEN excluded.address ELSE restaurants.address END,
                    road_address = CASE WHEN excluded.road_address != '' THEN excluded.road_address ELSE restaurants.road_address END,
                    latitude = COALESCE(excluded.latitude, restaurants.latitude),
                    longitude = COALESCE(excluded.longitude, restaurants.longitude),
                    visitor_review_count = COALESCE(excluded.visitor_review_count, restaurants.visitor_review_count),
                    blog_review_count = COALESCE(excluded.blog_review_count, restaurants.blog_review_count),
                    source_url = CASE WHEN excluded.source_url != '' THEN excluded.source_url ELSE restaurants.source_url END,
                    business_hours_json = CASE
                        WHEN excluded.business_hours_json != '[]' THEN excluded.business_hours_json
                        ELSE restaurants.business_hours_json END,
                    keyword_stats_json = CASE
                        WHEN excluded.keyword_stats_json != '[]' THEN excluded.keyword_stats_json
                        ELSE restaurants.keyword_stats_json END,
                    search_queries_json = excluded.search_queries_json,
                    reviews_collected_at = COALESCE(excluded.reviews_collected_at, restaurants.reviews_collected_at),
                    updated_at = excluded.updated_at
                """,
                (
                    place_id,
                    name,
                    category,
                    address,
                    road_address,
                    lat,
                    lng,
                    visitor_cnt,
                    blog_cnt,
                    source_url,
                    hours_json,
                    kw_json,
                    merged_queries_json,
                    collected_at,
                    now,
                    now,
                ),
            )
            count += 1
    return count


# [매장 조회] 미수집 매장(reviews_collected_at IS NULL) 또는 지정 place_id 목록을 조회합니다.
def get_restaurants(
    conn: sqlite3.Connection,
    place_ids: Optional[List[str]] = None,
    only_uncollected: bool = False,
) -> List[Dict[str, Any]]:
    """Query restaurants from SQLite."""
    sql = "SELECT * FROM restaurants"
    clauses = []
    params: List[Any] = []
    if place_ids:
        placeholders = ",".join("?" for _ in place_ids)
        clauses.append(f"place_id IN ({placeholders})")
        params.extend(place_ids)
    if only_uncollected:
        clauses.append("reviews_collected_at IS NULL")
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY first_seen_at ASC"
    rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


# [리뷰 UPSERT] 부모 매장 stub을 보장하고, 본문(text_hash)이 바뀐 경우에만 라벨/예측에 is_stale=1을 전파합니다.
def upsert_reviews(
    conn: sqlite3.Connection,
    reviews: List[Dict[str, Any]],
) -> Tuple[int, int]:
    """In-place UPSERT for reviews; propagates is_stale=1 when text_hash changes."""
    if not reviews:
        return 0, 0

    now = utc_now_iso()
    upserted = 0
    stale_marked = 0

    with conn:
        for rec in reviews:
            review_id = str(rec.get("review_id") or "").strip()
            place_id = str(rec.get("place_id") or "").strip()
            if not review_id or not place_id:
                continue

            # 저장 전 PII 마스킹과 공백 정리를 수행해 해시 일관성을 맞춥니다.
            norm_text = normalize_review_text(str(rec.get("text") or ""))
            if not norm_text:
                continue

            # 마스킹된 본문 기준으로 SHA-256 해시를 계산합니다.
            text_hash = compute_text_hash(norm_text)
            rest_name = str(rec.get("restaurant_name") or place_id).strip()

            # Ensure parent restaurant stub exists to satisfy FK without clobbering richer data
            conn.execute(
                """
                INSERT INTO restaurants (place_id, restaurant_name, first_seen_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(place_id) DO NOTHING
                """,
                (place_id, rest_name, now, now),
            )

            existing = conn.execute(
                "SELECT text_hash FROM reviews WHERE review_id = ?",
                (review_id,),
            ).fetchone()

            # 본문이 실제로 바뀐 경우에만 기존 라벨과 예측을 stale(is_stale=1)로 표시합니다.
            if existing is not None and existing["text_hash"] != text_hash:
                conn.execute(
                    "UPDATE review_labels SET is_stale = 1 WHERE review_id = ?",
                    (review_id,),
                )
                conn.execute(
                    "UPDATE review_predictions SET is_stale = 1 WHERE review_id = ?",
                    (review_id,),
                )
                stale_marked += 1

            owner_reply = normalize_review_text(str(rec.get("owner_reply") or ""))
            visit_date = str(rec.get("visit_date") or "").strip()
            visit_count = _to_int_or_none(rec.get("visit_count"))
            media_count = _to_int_or_none(rec.get("media_count")) or 0
            sort_order = str(rec.get("sort_order") or "").strip()
            voted_kw = rec.get("voted_keywords")
            voted_kw_json = json.dumps(voted_kw, ensure_ascii=False) if voted_kw else "[]"

            conn.execute(
                """
                INSERT INTO reviews (
                    review_id, place_id, text, text_hash, owner_reply,
                    visit_date, visit_count, media_count, sort_order,
                    voted_keywords_json, priority_score, first_seen_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, ?, ?)
                ON CONFLICT(review_id) DO UPDATE SET
                    text = excluded.text,
                    text_hash = excluded.text_hash,
                    owner_reply = CASE
                        WHEN excluded.owner_reply != '' THEN excluded.owner_reply
                        ELSE reviews.owner_reply END,
                    visit_date = CASE
                        WHEN excluded.visit_date != '' THEN excluded.visit_date
                        ELSE reviews.visit_date END,
                    visit_count = COALESCE(excluded.visit_count, reviews.visit_count),
                    media_count = MAX(excluded.media_count, reviews.media_count),
                    sort_order = CASE
                        WHEN excluded.sort_order != '' THEN excluded.sort_order
                        ELSE reviews.sort_order END,
                    voted_keywords_json = CASE
                        WHEN excluded.voted_keywords_json != '[]' THEN excluded.voted_keywords_json
                        ELSE reviews.voted_keywords_json END,
                    updated_at = excluded.updated_at
                """,
                (
                    review_id,
                    place_id,
                    norm_text,
                    text_hash,
                    owner_reply,
                    visit_date,
                    visit_count,
                    media_count,
                    sort_order,
                    voted_kw_json,
                    now,
                    now,
                ),
            )
            upserted += 1

    return upserted, stale_marked


# [대기 리뷰 조회] priority_score DESC 순으로 미라벨 또는 stale 리뷰를 가져옵니다.
def get_pending_reviews(
    conn: sqlite3.Connection,
    limit: Optional[int] = None,
    include_stale: bool = True,
) -> List[Dict[str, Any]]:
    """Fetch unlabeled (and optionally stale) reviews ordered by priority_score DESC."""
    if include_stale:
        sql = """
            SELECT review_id, place_id, restaurant_name, text, text_hash, priority_score, first_seen_at
            FROM v_pending_reviews
            ORDER BY priority_score DESC, first_seen_at ASC
        """
    else:
        sql = """
            SELECT r.review_id, r.place_id, rest.restaurant_name, r.text, r.text_hash, r.priority_score, r.first_seen_at
            FROM reviews r
            JOIN restaurants rest ON rest.place_id = r.place_id
            LEFT JOIN review_labels rl ON rl.review_id = r.review_id
            WHERE rl.review_id IS NULL
            ORDER BY r.priority_score DESC, r.first_seen_at ASC
        """
    params: Tuple[Any, ...] = ()
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        params = (limit,)
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def get_all_reviews(conn: sqlite3.Connection, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Fetch all valid reviews ordered by priority_score DESC, first_seen_at ASC."""
    sql = """
        SELECT r.review_id, r.place_id, rest.restaurant_name, r.text, r.text_hash, r.priority_score, r.first_seen_at
        FROM reviews r
        JOIN restaurants rest ON rest.place_id = r.place_id
        ORDER BY r.priority_score DESC, r.first_seen_at ASC
    """
    params: Tuple[Any, ...] = ()
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        params = (limit,)
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


# [우선순위 마킹] 대기 리뷰 점수를 0.0으로 초기화한 뒤 05단계에서 선별한 60:40 배치에 양수 점수를 기록합니다.
def update_priority_scores(conn: sqlite3.Connection, scores: Dict[str, float]) -> int:
    """Reset pending priority_score to 0.0 and assign positive scores to selected batch."""
    with conn:
        conn.execute(
            """
            UPDATE reviews
            SET priority_score = 0.0,
                selection_source = 'unselected'
            WHERE review_id IN (SELECT review_id FROM v_pending_reviews)
            """
        )
        if not scores:
            return 0
        # 선별된 배치에 양수 priority_score와 selection_source('prioritized' 또는 'random')를 일괄 기록합니다.
        conn.executemany(
            "UPDATE reviews SET priority_score = ?, selection_source = ? WHERE review_id = ?",
            [
                (float(score), "prioritized" if float(score) > 1.0 else "random", rid)
                for rid, score in scores.items()
            ],
        )
    return len(scores)


# [라벨 UPSERT] review_id당 1개의 대표 라벨을 저장/갱신하고 is_stale=0으로 복원합니다.
def upsert_review_labels(conn: sqlite3.Connection, labels: List[Dict[str, Any]]) -> int:
    """In-place UPSERT for canonical 6-aspect review_labels, resetting is_stale=0."""
    if not labels:
        return 0
    now = utc_now_iso()
    count = 0
    with conn:
        for rec in labels:
            review_id = str(rec.get("review_id") or "").strip()
            lbls = rec.get("labels") or {}
            if not review_id or not all(lbls.get(a) in LABELS for a in ASPECTS):
                continue

            row = conn.execute(
                "SELECT text_hash FROM reviews WHERE review_id = ?",
                (review_id,),
            ).fetchone()
            if row is None:
                continue

            labeled_text_hash = str(rec.get("labeled_text_hash") or row["text_hash"])
            model_name = str(rec.get("model") or rec.get("model_name") or "").strip()
            label_source = str(rec.get("label_source") or "ollama").strip()
            labeled_at = str(rec.get("labeled_at") or now)

            conn.execute(
                """
                INSERT INTO review_labels (
                    review_id, taste, portion, price, cleanliness, atmosphere, kindness,
                    label_source, model_name, labeled_text_hash, is_stale, labeled_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(review_id) DO UPDATE SET
                    taste = excluded.taste,
                    portion = excluded.portion,
                    price = excluded.price,
                    cleanliness = excluded.cleanliness,
                    atmosphere = excluded.atmosphere,
                    kindness = excluded.kindness,
                    label_source = excluded.label_source,
                    model_name = excluded.model_name,
                    labeled_text_hash = excluded.labeled_text_hash,
                    is_stale = 0,
                    labeled_at = excluded.labeled_at
                """,
                (
                    review_id,
                    lbls["taste"],
                    lbls["portion"],
                    lbls["price"],
                    lbls["cleanliness"],
                    lbls["atmosphere"],
                    lbls["kindness"],
                    label_source,
                    model_name,
                    labeled_text_hash,
                    labeled_at,
                ),
            )
            count += 1
    return count


# [학습 데이터 조회] 기본적으로 is_stale=0인 유효 라벨만 학습/진단용으로 불러옵니다.
def get_labeled_reviews(
    conn: sqlite3.Connection,
    include_stale: bool = False,
) -> List[Dict[str, Any]]:
    """Load labeled reviews joined with restaurant_name and text."""
    # 학습/진단 시에는 기본적으로 stale=0인 유효 라벨만 조회합니다.
    where_clause = "" if include_stale else "WHERE rl.is_stale = 0"
    rows = conn.execute(
        f"""
        SELECT
            r.review_id, r.place_id, rest.restaurant_name, r.text, r.selection_source,
            rl.taste, rl.portion, rl.price, rl.cleanliness, rl.atmosphere, rl.kindness,
            rl.model_name, rl.label_source, rl.is_stale, rl.labeled_at
        FROM review_labels rl
        JOIN reviews r ON r.review_id = rl.review_id
        JOIN restaurants rest ON rest.place_id = r.place_id
        {where_clause}
        ORDER BY r.first_seen_at ASC
        """
    ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        out.append(
            {
                "review_id": r["review_id"],
                "place_id": r["place_id"],
                "restaurant_name": r["restaurant_name"],
                "text": r["text"],
                "selection_source": r["selection_source"],
                "labels": {a: r[a] for a in ASPECTS},
                "model": r["model_name"],
                "label_source": r["label_source"],
                "is_stale": r["is_stale"],
                "labeled_at": r["labeled_at"],
            }
        )
    return out


def compute_checkpoint_hash(model_dir: str) -> str:
    """Compute SHA-256 fingerprint of best_electra_absa.pt (or fallback to model_dir path)."""
    weights_path = os.path.join(model_dir, "best_electra_absa.pt")
    if os.path.exists(weights_path):
        h = hashlib.sha256()
        with open(weights_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    return hashlib.sha256(os.path.abspath(model_dir).encode("utf-8")).hexdigest()


# [실행 버전 관리] 새 AnalysisRun을 만들거나 --incremental 시 동일 체크포인트 최신 실행을 재사용합니다.
def create_or_reuse_analysis_run(
    conn: sqlite3.Connection,
    model_dir: str,
    model_name: str,
    checkpoint_hash: str,
    incremental: bool,
) -> Tuple[int, bool]:
    """Create a new AnalysisRun, or reuse the latest matching run when incremental=True."""
    # 증분 모드에서는 같은 체크포인트 해시를 가진 가장 최근 run_id를 이어받습니다.
    if incremental:
        row = conn.execute(
            """
            SELECT run_id FROM analysis_runs
            WHERE checkpoint_hash = ?
            ORDER BY run_id DESC
            LIMIT 1
            """,
            (checkpoint_hash,),
        ).fetchone()
        if row is not None:
            return int(row["run_id"]), True

    now = utc_now_iso()
    with conn:
        cur = conn.execute(
            """
            INSERT INTO analysis_runs (
                model_dir, model_name, checkpoint_hash, is_incremental, review_count, started_at
            )
            VALUES (?, ?, ?, ?, 0, ?)
            """,
            (model_dir, model_name, checkpoint_hash, 1 if incremental else 0, now),
        )
        run_id = int(cur.lastrowid)
    return run_id, False


# [추론 대상 조회] 전체 유효 리뷰 또는 해당 run_id에서 누락·stale된 리뷰만 추론 대상으로 가져옵니다.
def get_reviews_for_analysis(
    conn: sqlite3.Connection,
    run_id: int,
    incremental: bool,
) -> List[Dict[str, Any]]:
    """Fetch reviews to score in Stage 3 (all valid reviews or missing/stale for run_id)."""
    if not incremental:
        return get_all_reviews(conn)

    rows = conn.execute(
        """
        SELECT r.review_id, r.place_id, rest.restaurant_name, r.text, r.text_hash
        FROM reviews r
        JOIN restaurants rest ON rest.place_id = r.place_id
        LEFT JOIN review_predictions rp
            ON rp.review_id = r.review_id AND rp.run_id = ?
        WHERE rp.review_id IS NULL
           OR rp.is_stale = 1
           OR rp.evaluated_text_hash != r.text_hash
        ORDER BY r.first_seen_at ASC
        """,
        (run_id,),
    ).fetchall()
    return [dict(r) for r in rows]


# [예측 저장] (run_id, review_id) 단위로 6속성 예측 라벨과 신뢰도(confidence)를 저장합니다.
def upsert_review_predictions(
    conn: sqlite3.Connection,
    run_id: int,
    rows: List[Dict[str, Any]],
) -> int:
    """In-place UPSERT for review_predictions within a given analysis run."""
    if not rows:
        return 0
    now = utc_now_iso()
    with conn:
        payload = []
        for r in rows:
            preds = r["predictions"]
            confs = r["confidence"]
            payload.append(
                (
                    run_id,
                    r["review_id"],
                    preds["taste"],
                    preds["portion"],
                    preds["price"],
                    preds["cleanliness"],
                    preds["atmosphere"],
                    preds["kindness"],
                    float(confs["taste"]),
                    float(confs["portion"]),
                    float(confs["price"]),
                    float(confs["cleanliness"]),
                    float(confs["atmosphere"]),
                    float(confs["kindness"]),
                    r["text_hash"],
                    now,
                )
            )
        conn.executemany(
            """
            INSERT INTO review_predictions (
                run_id, review_id,
                taste, portion, price, cleanliness, atmosphere, kindness,
                taste_conf, portion_conf, price_conf, cleanliness_conf, atmosphere_conf, kindness_conf,
                evaluated_text_hash, is_stale, predicted_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            ON CONFLICT(run_id, review_id) DO UPDATE SET
                taste = excluded.taste,
                portion = excluded.portion,
                price = excluded.price,
                cleanliness = excluded.cleanliness,
                atmosphere = excluded.atmosphere,
                kindness = excluded.kindness,
                taste_conf = excluded.taste_conf,
                portion_conf = excluded.portion_conf,
                price_conf = excluded.price_conf,
                cleanliness_conf = excluded.cleanliness_conf,
                atmosphere_conf = excluded.atmosphere_conf,
                kindness_conf = excluded.kindness_conf,
                evaluated_text_hash = excluded.evaluated_text_hash,
                is_stale = 0,
                predicted_at = excluded.predicted_at
            """,
            payload,
        )
    return len(rows)


def complete_analysis_run(conn: sqlite3.Connection, run_id: int) -> None:
    """Update review_count and completed_at on analysis_runs."""
    now = utc_now_iso()
    with conn:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM review_predictions WHERE run_id = ?",
            (run_id,),
        ).fetchone()[0]
        conn.execute(
            "UPDATE analysis_runs SET review_count = ?, completed_at = ? WHERE run_id = ?",
            (int(cnt), now, run_id),
        )


def get_predictions_for_run(conn: sqlite3.Connection, run_id: int) -> List[Dict[str, Any]]:
    """Return all predictions for a given run_id formatted for downstream reporting."""
    rows = conn.execute(
        """
        SELECT
            rp.review_id, r.place_id, rest.restaurant_name, r.text,
            rp.taste, rp.portion, rp.price, rp.cleanliness, rp.atmosphere, rp.kindness,
            rp.taste_conf, rp.portion_conf, rp.price_conf,
            rp.cleanliness_conf, rp.atmosphere_conf, rp.kindness_conf,
            rp.is_stale, rp.predicted_at
        FROM review_predictions rp
        JOIN reviews r ON r.review_id = rp.review_id
        JOIN restaurants rest ON rest.place_id = r.place_id
        WHERE rp.run_id = ?
        ORDER BY rest.restaurant_name ASC, r.first_seen_at ASC
        """,
        (run_id,),
    ).fetchall()
    out = []
    for r in rows:
        out.append(
            {
                "review_id": r["review_id"],
                "place_id": r["place_id"],
                "restaurant_name": r["restaurant_name"],
                "text": r["text"],
                "predictions": {a: r[a] for a in ASPECTS},
                "confidence": {a: float(r[f"{a}_conf"]) for a in ASPECTS},
            }
        )
    return out


def get_db_stats(conn: sqlite3.Connection) -> Dict[str, int]:
    """Return high-level counts for orchestrator reporting."""
    restaurants = conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0]
    reviews = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    labeled_fresh = conn.execute("SELECT COUNT(*) FROM review_labels WHERE is_stale = 0").fetchone()[0]
    labeled_stale = conn.execute("SELECT COUNT(*) FROM review_labels WHERE is_stale = 1").fetchone()[0]
    pending = conn.execute("SELECT COUNT(*) FROM v_pending_reviews").fetchone()[0]
    return {
        "restaurants": int(restaurants),
        "reviews": int(reviews),
        "labeled_fresh": int(labeled_fresh),
        "labeled_stale": int(labeled_stale),
        "pending_reviews": int(pending),
    }


# [온디맨드 내보내기] 필요 시 DB 테이블을 JSONL 파일로 추출합니다.
def export_table_to_jsonl(conn: sqlite3.Connection, target: str, output_path: str) -> int:
    """On-demand export of restaurants, reviews, labeled_reviews, or predictions to JSONL."""
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    if target == "restaurants":
        rows = get_restaurants(conn)
    elif target == "reviews":
        rows = get_all_reviews(conn)
    elif target == "labeled_reviews":
        rows = get_labeled_reviews(conn, include_stale=False)
    elif target == "predictions":
        latest = conn.execute(
            "SELECT MAX(run_id) FROM analysis_runs WHERE completed_at IS NOT NULL"
        ).fetchone()[0]
        rows = get_predictions_for_run(conn, int(latest)) if latest is not None else []
    else:
        raise ValueError(f"Unsupported export target: {target}")

    with open(output_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


# [온디맨드 내보내기] 필요 시 리뷰 테이블을 UTF-8-SIG CSV로 추출합니다.
def export_reviews_to_csv(conn: sqlite3.Connection, output_path: str) -> int:
    """On-demand export of reviews to UTF-8-SIG CSV."""
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    rows = get_all_reviews(conn)
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["review_id", "place_id", "restaurant_name", "text"])
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "review_id": r["review_id"],
                    "place_id": r["place_id"],
                    "restaurant_name": r["restaurant_name"],
                    "text": r["text"],
                }
            )
    return len(rows)
