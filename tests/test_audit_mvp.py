"""Automated unit tests for 07_audit_mvp.py."""

import importlib.util
import json
import os
import sqlite3
import tempfile
import unittest

from absa_common import ASPECTS
from absa_db import (
    complete_analysis_run,
    create_or_reuse_analysis_run,
    get_connection,
    init_db,
    upsert_restaurants,
    upsert_review_labels,
    upsert_review_predictions,
    upsert_reviews,
)

_SPEC = importlib.util.spec_from_file_location(
    "audit_mvp",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "07_audit_mvp.py"),
)
audit_mvp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit_mvp)


class TestAuditMvp(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "audit_test.db")
        self.out_dir = os.path.join(self.tmp.name, "audit_out")
        init_db(self.db_path)

        conn = get_connection(self.db_path)
        try:
            upsert_restaurants(conn, [{"place_id": "p1", "restaurant_name": "테스트식당"}])
            upsert_reviews(
                conn,
                [
                    {"review_id": "r1", "place_id": "p1", "restaurant_name": "테스트식당", "text": "맛있어요"},
                    {"review_id": "r2", "place_id": "p1", "restaurant_name": "테스트식당", "text": "너무 아쉽고 별로였어요"},
                ],
            )
            upsert_review_labels(
                conn,
                [
                    {"review_id": "r1", "labels": {a: "positive" for a in ASPECTS}, "model": "gemma4"},
                    {"review_id": "r2", "labels": {**{a: "not_mentioned" for a in ASPECTS}, "taste": "negative"}, "model": "gemma4"},
                ],
            )
            run_id, _ = create_or_reuse_analysis_run(conn, "outputs/model", "kcelectra", "ckpt", False)
            r1_hash = conn.execute("SELECT text_hash FROM reviews WHERE review_id='r1'").fetchone()[0]
            r2_hash = conn.execute("SELECT text_hash FROM reviews WHERE review_id='r2'").fetchone()[0]
            upsert_review_predictions(
                conn,
                run_id,
                [
                    {
                        "review_id": "r1",
                        "text_hash": r1_hash,
                        "predictions": {a: "positive" for a in ASPECTS},
                        "confidence": {a: 0.95 for a in ASPECTS},
                    },
                    {
                        "review_id": "r2",
                        "text_hash": r2_hash,
                        "predictions": {a: "not_mentioned" for a in ASPECTS},
                        "confidence": {a: 0.55 for a in ASPECTS},
                    },
                ],
            )
            complete_analysis_run(conn, run_id)
        finally:
            conn.close()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_readonly_connection_blocks_writes(self) -> None:
        ro = audit_mvp.get_readonly_connection(self.db_path)
        try:
            with self.assertRaises(sqlite3.OperationalError):
                ro.execute("DELETE FROM reviews")
        finally:
            ro.close()

    def test_audit_dimensions_and_skip_model_eval(self) -> None:
        ro = audit_mvp.get_readonly_connection(self.db_path)
        try:
            cons = audit_mvp.audit_consistency(ro, os.path.join(self.tmp.name, "missing_analysis"))
            self.assertTrue(cons["passed"])

            contr = audit_mvp.audit_contradictions(ro)
            self.assertEqual(contr["teacher_student_disagreements"], 1)
            self.assertEqual(contr["cue_contradictions"], 1)

            err = audit_mvp.audit_errors(ro, os.path.join(self.tmp.name, "missing_model"))
            self.assertEqual(err["short_texts_lt10"], 1)
            self.assertFalse(err["checkpoint_valid"])

            conf = audit_mvp.audit_conflicts(ro)
            self.assertEqual(conf["synthetic_in_db"], 0)

            perf, details = audit_mvp.audit_performance(ro, "missing", skip_model_eval=True)
            self.assertTrue(perf["skipped"])
            self.assertEqual(details, {})

            eff = audit_mvp.audit_efficiency(ro, self.db_path, None)
            self.assertEqual(eff["priority_vs_random_neg_mixed_yield"]["mode"], "retrospective_cue_fallback")

            ld = audit_mvp.audit_learning_difficulty(ro, perf, details, pipeline_dir=".")
            self.assertGreater(ld["code_complexity"]["total_scripts"], 0)

            hard_cnt = audit_mvp.export_hard_samples(ro, details, self.out_dir)
            self.assertEqual(hard_cnt, 1)
            self.assertTrue(os.path.exists(os.path.join(self.out_dir, "hard_samples.csv")))
        finally:
            ro.close()

    def test_audit_conflicts_detects_persisted_split_overlap(self) -> None:
        model_dir = os.path.join(self.tmp.name, "model_overlap")
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "split_ids.json"), "w", encoding="utf-8") as f:
            json.dump({"seed": 42, "train": ["r1"], "val": ["r1"], "test": ["r2", "missing_id"]}, f)

        ro = audit_mvp.get_readonly_connection(self.db_path)
        try:
            conf = audit_mvp.audit_conflicts(ro, model_dir=model_dir)
            self.assertTrue(conf["split_ids_persisted"])
            self.assertGreater(conf["split_overlap"], 0)
            self.assertGreater(conf["split_missing_in_db"], 0)
        finally:
            ro.close()

    def test_shared_server_unload_defaults_false(self) -> None:
        import importlib
        import sys
        import unittest.mock as mock

        m01 = importlib.import_module("01_label_ollama")
        m05 = importlib.import_module("05_prioritize_and_augment")
        with mock.patch.object(sys, "argv", ["01_label_ollama.py"]):
            self.assertFalse(m01.parse_args().unload_after)
        with mock.patch.object(sys, "argv", ["01_label_ollama.py", "--unload-after"]):
            self.assertTrue(m01.parse_args().unload_after)
        with mock.patch.object(sys, "argv", ["05_prioritize_and_augment.py"]):
            self.assertFalse(m05.parse_args().unload_after)
        with mock.patch.object(sys, "argv", ["05_prioritize_and_augment.py", "--unload-after"]):
            self.assertTrue(m05.parse_args().unload_after)

    def test_think_mode_args_and_payload(self) -> None:
        import importlib
        import sys
        import unittest.mock as mock

        m01 = importlib.import_module("01_label_ollama")
        with mock.patch.object(sys, "argv", ["01_label_ollama.py"]):
            args_off = m01.parse_args()
            self.assertFalse(args_off.think)
        with mock.patch.object(sys, "argv", ["01_label_ollama.py", "--think"]):
            args_on = m01.parse_args()
            self.assertTrue(args_on.think)

        fake_resp = mock.MagicMock()
        fake_resp.json.return_value = {
            "message": {
                "thinking": "step-by-step reasoning",
                "content": json.dumps({a: "not_mentioned" for a in ASPECTS}),
            }
        }
        with mock.patch.object(m01.requests, "post", return_value=fake_resp) as post_mock:
            lbls, t_len = m01.call_ollama_label(
                "http://localhost:11434", "gemma4:12b-it-qat", "리뷰 테스트", 8192, think=True, return_meta=True
            )
            self.assertEqual(t_len, len("step-by-step reasoning"))
            self.assertEqual(lbls["taste"], "not_mentioned")
            sent_payload = post_mock.call_args.kwargs["json"]
            self.assertTrue(sent_payload["think"])

    def test_compare_think_mode_nan_kappa_and_disagreements(self) -> None:
        import importlib

        m08 = importlib.import_module("08_compare_think_mode")
        base = {
            "r1": {
                "review_id": "r1",
                "restaurant_name": "식당1",
                "text": "맛있어요",
                "labels": {a: "not_mentioned" for a in ASPECTS},
            },
            "r2": {
                "review_id": "r2",
                "restaurant_name": "식당1",
                "text": "비싸요",
                "labels": {a: ("negative" if a == "price" else "not_mentioned") for a in ASPECTS},
            },
        }
        think_recs = [
            {"review_id": "r1", "labels": {a: "not_mentioned" for a in ASPECTS}, "thinking_len": 100, "elapsed_sec": 5.0},
            {
                "review_id": "r2",
                "labels": {a: ("mixed" if a == "price" else "not_mentioned") for a in ASPECTS},
                "thinking_len": 120,
                "elapsed_sec": 7.0,
            },
        ]
        summary, diffs = m08.compute_think_agreement(base, think_recs)
        self.assertEqual(summary["compared_reviews"], 2)
        self.assertIsNone(summary["aspects"]["taste"]["cohen_kappa"])
        self.assertEqual(len(diffs), 1)
        self.assertEqual(diffs[0]["review_id"], "r2")
        self.assertEqual(diffs[0]["price_base"], "negative")
        self.assertEqual(diffs[0]["price_think"], "mixed")
        self.assertEqual(diffs[0]["price_gold"], "")

    def test_audit_holdout_disagreement_value_and_metadata(self) -> None:
        model_dir = os.path.join(self.tmp.name, "model_holdout")
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "split_ids.json"), "w", encoding="utf-8") as f:
            json.dump({"seed": 42, "train": ["r1"], "val": [], "test": ["r2"]}, f)

        ro = audit_mvp.get_readonly_connection(self.db_path)
        try:
            contr = audit_mvp.audit_contradictions(ro, model_dir=model_dir)
            self.assertEqual(contr["holdout_compared_reviews"], 1)
            self.assertEqual(contr["holdout_teacher_student_disagreements"], 1)
            self.assertEqual(contr["holdout_disagreement_rate"], 1.0)
            val = audit_mvp.audit_value(ro)
            self.assertIn("confident_neg_mix_restaurants", val)
            self.assertIn("confident_actionable_ratio", val)
        finally:
            ro.close()

    def test_checkpoint_hash_and_compare_baseline_guard(self) -> None:
        from absa_db import compute_checkpoint_hash, get_connection
        m08 = importlib.import_module("08_compare_think_mode")

        model_dir = os.path.join(self.tmp.name, "model_ckpt")
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "best_electra_absa.pt"), "wb") as f:
            f.write(b"dummy-checkpoint-bytes")
        ckpt_hash = compute_checkpoint_hash(model_dir)
        self.assertIsNotNone(ckpt_hash)
        self.assertEqual(len(ckpt_hash[:12]), 12)

        # Fallback to snapshotted baseline_labels when DB row was overwritten with +think
        snap_rec = [
            {
                "review_id": "r1",
                "baseline_labels": {a: "positive" if a == "taste" else "not_mentioned" for a in ASPECTS},
                "labels": {a: "mixed" if a == "taste" else "not_mentioned" for a in ASPECTS},
                "thinking_len": 50,
                "elapsed_sec": 4.0,
            }
        ]
        summary, diffs = m08.compute_think_agreement({}, snap_rec)
        self.assertEqual(summary["compared_reviews"], 1)
        self.assertEqual(len(diffs), 1)
        self.assertEqual(diffs[0]["taste_base"], "positive")

        # Export relabel candidates excluding 'test' split ('r2')
        split_path = os.path.join(model_dir, "split_ids.json")
        with open(split_path, "w", encoding="utf-8") as f:
            json.dump({"seed": 42, "train": ["r1"], "val": [], "test": ["r2"]}, f)
        cand_path = os.path.join(self.tmp.name, "cands.txt")
        conn = get_connection(self.db_path)
        try:
            conn.execute("UPDATE reviews SET selection_source = 'prioritized', priority_score = 15.0 WHERE review_id = 'r1'")
            conn.commit()
            cnt = m08.export_relabel_candidates(
                conn, cand_path, split_ids_path=split_path, exclude_split="test", limit=10
            )
        finally:
            conn.close()
        self.assertEqual(cnt, 1)
        with open(cand_path, "r", encoding="utf-8") as f:
            cands = {line.strip() for line in f if line.strip()}
        self.assertIn("r1", cands)
        self.assertNotIn("r2", cands)

        # Verify real-DB get_labeled_reviews() returns 'model' key and +think rows are excluded
        from absa_db import get_labeled_reviews
        conn = get_connection(self.db_path)
        try:
            conn.execute("UPDATE review_labels SET model_name = 'gemma4:12b-it-qat+think' WHERE review_id = 'r1'")
            conn.commit()
            db_rows = get_labeled_reviews(conn, include_stale=False)
            non_think = [r for r in db_rows if not str(r.get("model") or "").endswith("+think")]
            self.assertEqual([r["review_id"] for r in non_think], ["r2"])
            cnt_after = m08.export_relabel_candidates(
                conn, cand_path, split_ids_path=split_path, exclude_split="test", limit=10
            )
            self.assertEqual(cnt_after, 0)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
