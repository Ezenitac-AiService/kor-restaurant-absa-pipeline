"""Automated unit and integration tests for absa_db and migrate_to_sqlite."""

import json
import os
import tempfile
import unittest

from absa_common import ASPECTS, split_train_val_test_safe
from absa_db import (
    complete_analysis_run,
    create_or_reuse_analysis_run,
    export_table_to_jsonl,
    get_connection,
    get_db_stats,
    get_labeled_reviews,
    get_pending_reviews,
    get_restaurants,
    get_reviews_for_analysis,
    init_db,
    update_priority_scores,
    upsert_restaurants,
    upsert_review_labels,
    upsert_review_predictions,
    upsert_reviews,
)
from migrate_to_sqlite import import_sample_csv, migrate_legacy_files


def _sample_labels(val: str = "positive") -> dict:
    return {a: val for a in ASPECTS}


class TestAbsaDb(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "test_absa.db")
        init_db(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_schema_meta_and_wal_concurrent_read(self) -> None:
        conn1 = get_connection(self.db_path)
        conn2 = get_connection(self.db_path)
        try:
            ver = conn1.execute("SELECT version FROM schema_meta").fetchone()["version"]
            self.assertEqual(ver, 2)

            mode = conn1.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(mode.lower(), "wal")

            upsert_restaurants(conn1, [{"place_id": "p1", "restaurant_name": "식당A"}])
            upsert_reviews(conn1, [{"review_id": "r1", "place_id": "p1", "text": "맛있어요"}])

            # Hold an active write transaction on conn1 and verify conn2 reads cleanly
            conn1.execute("BEGIN IMMEDIATE")
            conn1.execute(
                "UPDATE restaurants SET visitor_review_count = 10 WHERE place_id = 'p1'"
            )
            cnt = conn2.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
            self.assertEqual(cnt, 1)
            conn1.commit()
        finally:
            conn1.close()
            conn2.close()

    def test_restaurant_upsert_queries_merge_and_skip_cache(self) -> None:
        conn = get_connection(self.db_path)
        try:
            upsert_restaurants(
                conn,
                [{"place_id": "p1", "restaurant_name": "강남맛집", "category": "한식"}],
                query="강남역 음식점",
            )
            upsert_restaurants(
                conn,
                [{"place_id": "p1", "restaurant_name": "강남맛집", "visitor_review_count": 42}],
                query="신논현역 맛집",
                mark_reviews_collected=True,
            )
            rows = get_restaurants(conn)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["category"], "한식")
            self.assertEqual(rows[0]["visitor_review_count"], 42)
            self.assertEqual(
                json.loads(rows[0]["search_queries_json"]),
                ["강남역 음식점", "신논현역 맛집"],
            )
            self.assertIsNotNone(rows[0]["reviews_collected_at"])
            self.assertEqual(len(get_restaurants(conn, only_uncollected=True)), 0)
        finally:
            conn.close()

    def test_review_dedup_pii_and_staleness_propagation(self) -> None:
        conn = get_connection(self.db_path)
        try:
            upserted, stale = upsert_reviews(
                conn,
                [
                    {"review_id": "r1", "place_id": "p1", "restaurant_name": "식당A", "text": "전화 010-1234-5678 맛있어요"},
                    {"review_id": "r_empty", "place_id": "p1", "restaurant_name": "식당A", "text": "   "},
                ],
            )
            self.assertEqual(upserted, 1)
            self.assertEqual(stale, 0)

            upsert_review_labels(
                conn,
                [{"review_id": "r1", "labels": _sample_labels("positive"), "model": "gemma4"}],
            )
            run_id, _ = create_or_reuse_analysis_run(conn, "outputs/model", "kcelectra", "ckpt1", False)
            rev = get_reviews_for_analysis(conn, run_id, False)[0]
            upsert_review_predictions(
                conn,
                run_id,
                [
                    {
                        "review_id": "r1",
                        "text_hash": rev["text_hash"],
                        "predictions": _sample_labels("positive"),
                        "confidence": {a: 0.95 for a in ASPECTS},
                    }
                ],
            )
            complete_analysis_run(conn, run_id)

            # Metadata-only update must NOT mark stale
            _, stale_meta = upsert_reviews(
                conn,
                [
                    {
                        "review_id": "r1",
                        "place_id": "p1",
                        "restaurant_name": "식당A",
                        "text": "전화 010-1234-5678 맛있어요",
                        "owner_reply": "감사합니다",
                    }
                ],
            )
            self.assertEqual(stale_meta, 0)
            self.assertEqual(len(get_pending_reviews(conn)), 0)
            self.assertEqual(len(get_labeled_reviews(conn, include_stale=False)), 1)

            # Text modification MUST mark review_labels and review_predictions stale
            _, stale_edit = upsert_reviews(
                conn,
                [
                    {
                        "review_id": "r1",
                        "place_id": "p1",
                        "restaurant_name": "식당A",
                        "text": "다시 와보니 맛이 변해서 실망했어요",
                    }
                ],
            )
            self.assertEqual(stale_edit, 1)
            self.assertEqual(len(get_pending_reviews(conn)), 1)
            self.assertEqual(len(get_labeled_reviews(conn, include_stale=False)), 0)

            # Incremental analysis run picks up stale prediction
            reused_id, is_reused = create_or_reuse_analysis_run(
                conn, "outputs/model", "kcelectra", "ckpt1", incremental=True
            )
            self.assertTrue(is_reused)
            self.assertEqual(reused_id, run_id)
            to_score = get_reviews_for_analysis(conn, reused_id, incremental=True)
            self.assertEqual([r["review_id"] for r in to_score], ["r1"])
        finally:
            conn.close()

    def test_priority_score_60_40_handoff(self) -> None:
        conn = get_connection(self.db_path)
        try:
            upsert_reviews(
                conn,
                [
                    {"review_id": f"r{i}", "place_id": "p1", "restaurant_name": "식당A", "text": f"리뷰 {i}"}
                    for i in range(5)
                ],
            )
            update_priority_scores(conn, {"r3": 12.0, "r1": 1.0})
            pending = get_pending_reviews(conn, limit=2)
            self.assertEqual([r["review_id"] for r in pending], ["r3", "r1"])
        finally:
            conn.close()

    def test_idempotent_legacy_migration_and_export(self) -> None:
        collected_dir = os.path.join(self.tmp.name, "collected")
        os.makedirs(collected_dir, exist_ok=True)
        labeled_path = os.path.join(self.tmp.name, "labeled_reviews.jsonl")

        with open(os.path.join(collected_dir, "raw_places.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"place_id": "p1", "restaurant_name": "테스트식당", "query": "강남역"}) + "\n")
        with open(os.path.join(collected_dir, "raw_reviews.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"review_id": "r1", "place_id": "p1", "restaurant_name": "테스트식당", "text": "좋아요"}) + "\n")
            f.write(json.dumps({"review_id": "r2", "place_id": "p_orphan", "restaurant_name": "고아식당", "text": "괜찮아요"}) + "\n")
        with open(labeled_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"review_id": "r1", "labels": _sample_labels("positive"), "model": "gemma4"}) + "\n")
            f.write(json.dumps({"review_id": "syn1", "labels": _sample_labels("negative"), "is_synthetic": True}) + "\n")

        s1 = migrate_legacy_files(self.db_path, collected_dir, labeled_path)
        s2 = migrate_legacy_files(self.db_path, collected_dir, labeled_path)
        self.assertEqual(s1, s2)
        self.assertEqual(s2["restaurants"], 2)
        self.assertEqual(s2["reviews"], 2)
        self.assertEqual(s2["labeled_fresh"], 1)

        export_path = os.path.join(self.tmp.name, "exported.jsonl")
        conn = get_connection(self.db_path)
        try:
            n = export_table_to_jsonl(conn, "labeled_reviews", export_path)
            self.assertEqual(n, 1)
        finally:
            conn.close()

    def test_sample_csv_import(self) -> None:
        csv_path = os.path.join(self.tmp.name, "sample.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("review_id,restaurant_name,text\n")
            f.write("s1,김치찌개집,국물이 진하고 맛있어요\n")
            f.write("s2,스시집,가격은 비싼데 신선해요\n")
        stats = import_sample_csv(self.db_path, csv_path)
        self.assertEqual(stats["restaurants"], 2)
        self.assertEqual(stats["reviews"], 2)
        self.assertEqual(stats["pending_reviews"], 2)

    def test_selection_source_prioritized_leakage_guard(self) -> None:
        conn = get_connection(self.db_path)
        try:
            upsert_restaurants(conn, [{"place_id": "p1", "restaurant_name": "식당1"}])
            reviews = []
            for i in range(10):
                reviews.append({"review_id": f"rand_{i}", "place_id": "p1", "text": f"무작위 리뷰 {i} 맛있어요"})
            for i in range(4):
                reviews.append({"review_id": f"prio_{i}", "place_id": "p1", "text": f"우선 리뷰 {i} 아쉽네요"})
            upsert_reviews(conn, reviews)
            update_priority_scores(
                conn,
                {f"rand_{i}": 1.0 for i in range(10)} | {f"prio_{i}": 15.0 for i in range(4)},
            )
            upsert_review_labels(
                conn,
                [{"review_id": r["review_id"], "labels": _sample_labels("positive"), "model": "gemma4"} for r in reviews],
            )
            labeled = get_labeled_reviews(conn)
        finally:
            conn.close()

        by_id = {r["review_id"]: r for r in labeled}
        self.assertEqual(by_id["rand_0"]["selection_source"], "random")
        self.assertEqual(by_id["prio_0"]["selection_source"], "prioritized")

        train_recs, val_recs, test_recs = split_train_val_test_safe(labeled, seed=42)
        val_ids = {r["review_id"] for r in val_recs}
        test_ids = {r["review_id"] for r in test_recs}
        train_ids = {r["review_id"] for r in train_recs}
        for i in range(4):
            self.assertIn(f"prio_{i}", train_ids)
            self.assertNotIn(f"prio_{i}", val_ids)
            self.assertNotIn(f"prio_{i}", test_ids)

    def test_v1_to_v2_migration_preserves_rows(self) -> None:
        import sqlite3

        v1_db = os.path.join(self.tmp.name, "v1.db")
        raw = sqlite3.connect(v1_db)
        try:
            raw.executescript(
                """
                CREATE TABLE schema_meta (
                    version INTEGER PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );
                INSERT INTO schema_meta (version, description, applied_at) VALUES (1, 'v1', '2026-01-01T00:00:00+00:00');
                CREATE TABLE restaurants (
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
                INSERT INTO restaurants (place_id, restaurant_name, first_seen_at, updated_at)
                VALUES ('p1', '식당1', '2026-01-01', '2026-01-01');
                CREATE TABLE reviews (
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
                    first_seen_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (place_id) REFERENCES restaurants(place_id) ON DELETE RESTRICT
                );
                INSERT INTO reviews (review_id, place_id, text, text_hash, priority_score, first_seen_at, updated_at)
                VALUES ('r_rand', 'p1', '좋아요', 'h1', 0.0, '2026-01-01', '2026-01-01');
                INSERT INTO reviews (review_id, place_id, text, text_hash, priority_score, first_seen_at, updated_at)
                VALUES ('r_prio', 'p1', '비싸요', 'h2', 12.5, '2026-01-01', '2026-01-01');
                """
            )
            raw.commit()
        finally:
            raw.close()

        init_db(v1_db)
        conn = get_connection(v1_db)
        try:
            ver = conn.execute("SELECT MAX(version) FROM schema_meta").fetchone()[0]
            self.assertEqual(ver, 2)
            rows = {
                r["review_id"]: r["selection_source"]
                for r in conn.execute("SELECT review_id, selection_source FROM reviews").fetchall()
            }
            self.assertEqual(rows["r_rand"], "random")
            self.assertEqual(rows["r_prio"], "prioritized")
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO reviews (review_id, place_id, text, text_hash, selection_source, first_seen_at, updated_at) "
                    "VALUES ('r_bad', 'p1', '테스트', 'h3', 'invalid_src', '2026-01-01', '2026-01-01')"
                )
        finally:
            conn.close()

    def test_update_priority_scores_resets_unselected_and_isolates(self) -> None:
        conn = get_connection(self.db_path)
        try:
            upsert_restaurants(conn, [{"place_id": "p1", "restaurant_name": "식당1"}])
            reviews = [
                {"review_id": f"r_{i}", "place_id": "p1", "text": f"리뷰 본문 {i} 맛있어요"}
                for i in range(12)
            ]
            upsert_reviews(conn, reviews)
            # Batch 1: r_0 prioritized
            update_priority_scores(conn, {"r_0": 15.0, "r_1": 1.0})
            # Batch 2: r_0 is NOT picked -> must become 'unselected', r_2..r_11 random
            update_priority_scores(conn, {f"r_{i}": 1.0 for i in range(2, 12)})
            src_map = {
                row["review_id"]: row["selection_source"]
                for row in conn.execute("SELECT review_id, selection_source FROM reviews").fetchall()
            }
            self.assertEqual(src_map["r_0"], "unselected")
            self.assertEqual(src_map["r_1"], "unselected")
            self.assertEqual(src_map["r_2"], "random")

            upsert_review_labels(
                conn,
                [{"review_id": r["review_id"], "labels": _sample_labels("positive"), "model": "gemma4"} for r in reviews],
            )
            labeled = get_labeled_reviews(conn)
        finally:
            conn.close()

        tr, va, te = split_train_val_test_safe(labeled, seed=42)
        va_te_ids = {r["review_id"] for r in va} | {r["review_id"] for r in te}
        self.assertNotIn("r_0", va_te_ids)
        self.assertNotIn("r_1", va_te_ids)
        self.assertIn("r_0", {r["review_id"] for r in tr})
        self.assertIn("r_1", {r["review_id"] for r in tr})

    def test_init_db_closes_connection(self) -> None:
        import sqlite3
        import unittest.mock as mock
        import absa_db as db_mod

        captured = []
        orig_get_conn = db_mod.get_connection

        def spy_get_conn(path: str = db_mod.DEFAULT_DB_PATH):
            c = orig_get_conn(path)
            captured.append(c)
            return c

        with mock.patch.object(db_mod, "get_connection", side_effect=spy_get_conn):
            db_mod.init_db(os.path.join(self.tmp.name, "close_check.db"))

        self.assertEqual(len(captured), 1)
        with self.assertRaises(sqlite3.ProgrammingError):
            captured[0].execute("SELECT 1")

    def test_stratified_split_preserves_rare_classes_and_handles_singleton_fallback(self) -> None:
        # 40 random reviews: 32 all positive, 8 with rare negative taste
        records = []
        for i in range(32):
            records.append(
                {
                    "review_id": f"pos_{i}",
                    "selection_source": "random",
                    "labels": _sample_labels("positive"),
                }
            )
        for i in range(8):
            lbls = _sample_labels("positive")
            lbls["taste"] = "negative"
            records.append(
                {
                    "review_id": f"neg_{i}",
                    "selection_source": "random",
                    "labels": lbls,
                }
            )
        # Add 1 singleton mixed review (must trigger _rare_fallback safely without ValueError)
        singleton_lbls = _sample_labels("positive")
        singleton_lbls["price"] = "mixed"
        records.append(
            {
                "review_id": "single_mix",
                "selection_source": "random",
                "labels": singleton_lbls,
            }
        )
        tr, va, te = split_train_val_test_safe(records, seed=42)
        self.assertEqual(len(tr) + len(va) + len(te), len(records))
        va_neg = sum(1 for r in va if r["labels"]["taste"] == "negative")
        te_neg = sum(1 for r in te if r["labels"]["taste"] == "negative")
        self.assertGreaterEqual(va_neg, 1)
        self.assertGreaterEqual(te_neg, 1)

    def test_split_warns_when_unbiased_lt_10(self) -> None:
        import contextlib
        import io

        records = [
            {
                "review_id": f"prio_{i}",
                "selection_source": "prioritized",
                "labels": _sample_labels("positive"),
            }
            for i in range(10)
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tr, va, te = split_train_val_test_safe(records, seed=42)
        self.assertEqual(len(tr) + len(va) + len(te), 10)
        self.assertIn("[WARNING]", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
