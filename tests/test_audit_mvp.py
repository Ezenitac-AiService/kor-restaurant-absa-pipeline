"""Automated unit tests for 07_audit_mvp.py."""

import importlib.util
import json
import os
import re
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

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

    def test_safe_mcc_and_public_md_export(self) -> None:
        import warnings
        import numpy as np
        from absa_common import safe_matthews_corrcoef

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(safe_matthews_corrcoef(np.array([0, 0, 0]), np.array([0, 0, 0])), 1.0)
            self.assertEqual(safe_matthews_corrcoef(np.array([0, 1, 0]), np.array([0, 0, 0])), 0.0)
            self.assertEqual(safe_matthews_corrcoef(np.array([]), np.array([])), 0.0)
            runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            self.assertEqual(len(runtime_warns), 0)

        dummy_report = {
            "generated_at": "2026-12-15T00:00:00+00:00",
            "db_path": "/internal/secret/absa.db",
            "run_metadata": {
                "checkpoint_hash": "abc123",
                "split_sizes": {"train": 100, "val": 10, "test": 10},
                "prio_yield_mode": "ok",
                "readiness_tier": "pilot-ready",
            },
            "dimensions": {
                "consistency": {"passed": True, "schema_version": 2, "fk_violations": 0, "summary_mismatches": 0},
                "contradiction": {"teacher_student_disagreements": 1, "compared_reviews": 10, "disagreement_rate": 0.1, "cue_contradictions": 0},
                "error": {"orphan_reviews": 0, "empty_texts": 0, "short_texts_lt10": 0, "unmasked_pii_reviews": 0, "unmasked_pii_replies": 0},
                "conflict": {"synthetic_in_db": 0, "duplicate_ids": 0, "stale_hash_mismatches": 0, "split_overlap": 0},
                "performance": {"skipped": True},
                "freshness": {"data_freshness": {"labeled_stale": 0, "labeled_fresh": 10}, "runtime_versions": {"python": "3.12", "torch": "2.15"}},
                "value": {"restaurants_with_negative_or_mixed": 2, "restaurants_analyzed": 5, "actionable_restaurant_ratio": 0.4},
                "efficiency": {"db_size_mb": 1.2, "reviews_per_restaurant": 20.0, "llm_sec_per_review": 15.0, "electra_reviews_per_sec": 100.0, "speedup_factor": 1500.0},
                "learning_difficulty": {"ml_difficulty": {"slots_lt_30": 1, "slots_lt_100": 2}, "code_complexity": {"total_loc": 100, "total_scripts": 5}, "curriculum_tradeoff_matrix": []},
            },
        }
        pub_md = os.path.join(self.tmp.name, "public_audit.md")
        _, md_path = audit_mvp.write_audit_reports(dummy_report, self.out_dir, public_md_path=pub_md)
        with open(md_path, "r", encoding="utf-8") as f:
            internal_txt = f.read()
        with open(pub_md, "r", encoding="utf-8") as f:
            public_txt = f.read()
        self.assertIn("/internal/secret/absa.db", internal_txt)
        self.assertNotIn("/internal/secret/absa.db", public_txt)
        self.assertIn("data/absa.db", public_txt)

    def test_05_near_duplicate_and_cli_flags(self) -> None:
        import importlib
        import sys
        import unittest.mock as mock

        m02 = importlib.import_module("02_train_electra")
        m05 = importlib.import_module("05_prioritize_and_augment")
        with mock.patch.object(sys, "argv", ["02_train_electra.py", "--frozen-splits", "s.json"]):
            self.assertEqual(m02.parse_args().frozen_splits, "s.json")
        with mock.patch.object(sys, "argv", ["05_prioritize_and_augment.py", "--frozen-splits", "s.json"]):
            args05 = m05.parse_args()
            self.assertEqual(args05.frozen_splits, "s.json")
            self.assertEqual(args05.synthetic_ratio_cap, 3.0)
            self.assertEqual(args05.zero_slot_cap, 18)
        ref_ng = [m05._char_ngrams(m05._normalize_text("음식이 너무 짜고 불친절해서 실망했어요"))]
        self.assertTrue(
            m05._is_near_duplicate(
                m05._normalize_text("음식이 너무 짜고 불친절해서 실망했습니다"),
                ref_ng,
                threshold=0.70,
            )
        )

    def test_llm_latency_filter_and_value_050_ref(self) -> None:
        conn = get_connection(self.db_path)
        try:
            conn.execute(
                "UPDATE review_labels SET label_source='ollama', model_name='gemma4:12b-it-qat', labeled_at='2026-12-15T00:00:00+00:00' WHERE review_id='r1'"
            )
            conn.execute(
                "UPDATE review_labels SET label_source='ollama', model_name='gemma4:12b-it-qat', labeled_at='2026-12-15T00:00:02+00:00' WHERE review_id='r2'"
            )
            conn.commit()
        finally:
            conn.close()
        ro = audit_mvp.get_readonly_connection(self.db_path)
        try:
            sec = audit_mvp._estimate_llm_sec_per_review(ro)
            self.assertEqual(sec, 2.0)
            val = audit_mvp.audit_value(ro)
            self.assertIn("confident_neg_mix_restaurants_050", val)
        finally:
            ro.close()

    def test_frozen_splits_behavioral_lock_and_missing_id_error(self) -> None:
        mod_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "02_train_electra.py"
        )
        spec = importlib.util.spec_from_file_location("train_electra_test", mod_path)
        train_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train_mod)

        db_path = os.path.join(self.tmp.name, "frozen_test.db")
        init_db(db_path)
        conn = get_connection(db_path)
        try:
            upsert_restaurants(conn, [{"place_id": "p_frz", "restaurant_name": "고정분할식당"}])
            revs = [
                {
                    "review_id": f"frz_{i}",
                    "place_id": "p_frz",
                    "restaurant_name": "고정분할식당",
                    "text": f"음식이 깔끔하고 괜찮아요 {i}",
                }
                for i in range(12)
            ]
            upsert_reviews(conn, revs)
            upsert_review_labels(
                conn,
                [
                    {
                        "review_id": f"frz_{i}",
                        "labels": {a: "positive" if a == "taste" else "not_mentioned" for a in ASPECTS},
                        "model": "gemma4:12b-it-qat",
                        "selection_source": "random",
                    }
                    for i in range(12)
                ],
            )
        finally:
            conn.close()

        frozen_path = os.path.join(self.tmp.name, "frozen_splits.json")
        with open(frozen_path, "w", encoding="utf-8") as f:
            json.dump({"val": ["frz_8", "frz_9"], "test": ["frz_10", "frz_11"]}, f)

        class _DummyTok:
            def __call__(self, texts, **kwargs):
                bs = len(texts) if isinstance(texts, list) else 1
                return {
                    "input_ids": torch.ones((bs, 8), dtype=torch.long),
                    "attention_mask": torch.ones((bs, 8), dtype=torch.long),
                }

        class _DummyModel(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.w = nn.Parameter(torch.zeros((1, 4)))

            def forward(self, input_ids, attention_mask):
                bs = input_ids.size(0)
                return {a: self.w.expand(bs, 4) for a in ASPECTS}

        out_dir = os.path.join(self.tmp.name, "frozen_model_out")
        argv = [
            "02_train_electra.py",
            "--db",
            db_path,
            "--output-dir",
            out_dir,
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--frozen-splits",
            frozen_path,
        ]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(
            train_mod, "get_compute_device", return_value=torch.device("cpu")
        ), mock.patch.object(
            train_mod.AutoTokenizer, "from_pretrained", return_value=_DummyTok()
        ), mock.patch.object(
            train_mod, "MultiHeadElectraClassifier", _DummyModel
        ):
            train_mod.main()

        with open(os.path.join(out_dir, "split_ids.json"), "r", encoding="utf-8") as f:
            saved_splits = json.load(f)
        self.assertEqual(saved_splits["val"], ["frz_8", "frz_9"])
        self.assertEqual(saved_splits["test"], ["frz_10", "frz_11"])
        self.assertEqual(set(saved_splits["train"]), {f"frz_{i}" for i in range(8)})

        bad_frozen_path = os.path.join(self.tmp.name, "bad_frozen.json")
        with open(bad_frozen_path, "w", encoding="utf-8") as f:
            json.dump({"val": ["frz_8", "missing_id"], "test": ["frz_10"]}, f)
        bad_argv = argv[:-1] + [bad_frozen_path]
        with mock.patch.object(sys, "argv", bad_argv), mock.patch.object(
            train_mod, "get_compute_device", return_value=torch.device("cpu")
        ):
            with self.assertRaises(ValueError):
                train_mod.main()

    def test_augment_ratio_cap_and_zero_slot_cap_behavioral(self) -> None:
        mod_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "05_prioritize_and_augment.py",
        )
        spec = importlib.util.spec_from_file_location("prio_aug_test", mod_path)
        aug_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(aug_mod)

        db_path = os.path.join(self.tmp.name, "aug_cap.db")
        init_db(db_path)
        conn = get_connection(db_path)
        try:
            upsert_restaurants(conn, [{"place_id": "p_cap", "restaurant_name": "상한식당"}])
            upsert_reviews(
                conn,
                [
                    {"review_id": "c1", "place_id": "p_cap", "restaurant_name": "상한식당", "text": "맛이 아쉬웠습니다."},
                    {"review_id": "c2", "place_id": "p_cap", "restaurant_name": "상한식당", "text": "맛이 조금 짰어요."},
                ],
            )
            # taste/negative has real_cnt=2 (cap = 6); all other rare slots have real_cnt=0 (cap = 18)
            upsert_review_labels(
                conn,
                [
                    {
                        "review_id": rid,
                        "labels": {
                            "taste": "negative",
                            "portion": "positive",
                            "price": "positive",
                            "cleanliness": "positive",
                            "atmosphere": "positive",
                            "kindness": "positive",
                        },
                        "model": "gemma4:12b-it-qat",
                        "selection_source": "random",
                    }
                    for rid in ("c1", "c2")
                ],
            )
        finally:
            conn.close()

        recorded_slots = []

        class _MockResp:
            def __init__(self, content):
                self._content = content

            def raise_for_status(self):
                return None

            def json(self):
                return {"message": {"content": json.dumps(self._content, ensure_ascii=False)}}

        def _fake_post(url, json=None, timeout=None):
            prompt = json["messages"][0]["content"]
            for asp in ASPECTS:
                for lbl in ("negative", "mixed"):
                    if f"'{asp}'" in prompt and f"반드시 '{lbl}'" in prompt:
                        recorded_slots.append((asp, lbl))
                        idx = len(recorded_slots)
                        return _MockResp(
                            {
                                "text": f"유니크 합성 리뷰 번호 {idx}번 {asp} {lbl} 경험이었습니다.",
                                "labels": {
                                    a: (lbl if a == asp else "not_mentioned") for a in ASPECTS
                                },
                            }
                        )
            raise AssertionError(f"Unexpected prompt: {prompt}")

        aug_out = os.path.join(self.tmp.name, "aug_cap.jsonl")
        with mock.patch.object(
            aug_mod, "_fetch_ollama_models", return_value={"gemma4:12b-it-qat"}
        ), mock.patch.object(aug_mod.requests, "post", side_effect=_fake_post):
            aug_mod.run_augment(
                db_path=db_path,
                augment_out=aug_out,
                target_per_slot=50,
                max_augment=500,
                ollama_url="http://127.0.0.1:11434",
                primary_model="gemma4:12b-it-qat",
                fallback_model="gemma4:12b-it-qat",
                synthetic_ratio_cap=3.0,
                zero_slot_cap=18,
            )

        self.assertEqual(recorded_slots.count(("taste", "negative")), 6)
        self.assertEqual(recorded_slots.count(("portion", "mixed")), 18)

    def test_10_bin_ece_and_wording_in_report(self) -> None:
        db_path = os.path.join(self.tmp.name, "ece_test.db")
        init_db(db_path)
        conn = get_connection(db_path)
        try:
            upsert_restaurants(conn, [{"place_id": "p_ece", "restaurant_name": "보정식당"}])
            revs = [
                {
                    "review_id": f"e_{i}",
                    "place_id": "p_ece",
                    "restaurant_name": "보정식당",
                    "text": f"테스트 리뷰 {i}",
                }
                for i in range(10)
            ]
            upsert_reviews(conn, revs)
            upsert_review_labels(
                conn,
                [
                    {
                        "review_id": f"e_{i}",
                        "labels": {a: "positive" for a in ASPECTS},
                        "model": "gemma4:12b-it-qat",
                        "selection_source": "random",
                    }
                    for i in range(10)
                ],
            )
        finally:
            conn.close()

        model_dir = os.path.join(self.tmp.name, "ece_model")
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "model_config.json"), "w", encoding="utf-8") as f:
            json.dump({"model_name": "beomi/KcELECTRA-base-v2022", "max_len": 32}, f)
        with open(os.path.join(model_dir, "split_ids.json"), "w", encoding="utf-8") as f:
            json.dump({"train": [], "val": [], "test": [f"e_{i}" for i in range(10)]}, f)
        with open(os.path.join(model_dir, "best_electra_absa.pt"), "w", encoding="utf-8") as f:
            f.write("stub")

        class _DummyTok:
            def __call__(self, texts, **kwargs):
                bs = len(texts)
                return {
                    "input_ids": torch.ones((bs, 4), dtype=torch.long),
                    "attention_mask": torch.ones((bs, 4), dtype=torch.long),
                }

        # Logits that yield exact p=1.0 on class 1 ('positive') -> all correct, bin 10 [0.9, 1.0], ece=0.0
        # Wait: use p=[0, 20, -20, -20] vs p=[0, log(0.8/0.2), -20, -20] -> let's test p=0.80 -> ece=0.2000
        class _CalModel(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()

            def to(self, *args, **kwargs):
                return self

            def load_state_dict(self, *args, **kwargs):
                return None

            def eval(self):
                return self

            def forward(self, input_ids, attention_mask):
                bs = input_ids.size(0)
                # softmax([0, ln(4), -30, -30]) = [0.2, 0.8, ~0, ~0] -> conf=0.80, acc=1.0 -> ECE=0.2000
                row = torch.tensor([[0.0, float(np.log(4.0)), -30.0, -30.0]], dtype=torch.float32)
                return {a: row.expand(bs, 4) for a in ASPECTS}

        ro = audit_mvp.get_readonly_connection(db_path)
        try:
            with mock.patch.object(
                audit_mvp, "get_compute_device", return_value=torch.device("cpu")
            ), mock.patch.object(
                audit_mvp.AutoTokenizer, "from_pretrained", return_value=_DummyTok()
            ), mock.patch.object(
                audit_mvp, "MultiHeadElectraClassifier", _CalModel
            ), mock.patch.object(
                audit_mvp.torch, "load", return_value={}
            ):
                perf, _ = audit_mvp.audit_performance(ro, model_dir)
            skipped_ld = audit_mvp.audit_learning_difficulty(
                ro, {"skipped": True}, {}
            )
        finally:
            ro.close()

        self.assertAlmostEqual(perf["ece"], 0.2, places=4)
        self.assertEqual(skipped_ld["curriculum_tradeoff_matrix"][-1]["performance"], "Evaluation skipped")

        fake_report = {
            "generated_at": "2026-12-15T00:00:00",
            "db_path": db_path,
            "run_metadata": {"checkpoint_hash": "abc", "split_sizes": {"train": 1, "val": 1, "test": 10}},
            "dimensions": {
                "consistency": {"passed": True, "schema_version": 2, "fk_violations": 0, "summary_mismatches": 0, "enum_violations": 0},
                "contradiction": {"compared_reviews": 1, "teacher_student_disagreements": 0, "disagreement_rate": 0.0, "cue_contradictions": 0, "cue_contradiction_rate": 0.0, "top_aspect_disagreements": {}},
                "error": {"orphan_reviews": 0, "empty_texts": 0, "short_texts_lt10": 0, "unmasked_pii_reviews": 0, "unmasked_pii_replies": 0, "checkpoint_valid": True},
                "conflict": {"synthetic_in_db": 0, "duplicate_ids": 0, "stale_hash_mismatches": 0, "split_overlap": 0},
                "performance": perf,
                "freshness": {"data_freshness": {"labeled_stale": 0, "labeled_fresh": 10}, "runtime_versions": {"python": "3.12", "torch": "2.15"}, "methodology_currency_2026": []},
                "value": {"restaurants_analyzed": 1, "restaurants_with_negative_or_mixed": 0, "confident_neg_mix_restaurants": 0, "confident_actionable_ratio": 0.0, "confidence_threshold": 0.7, "confident_neg_mix_restaurants_050": 0, "actionable_restaurant_ratio": 0.0, "aspect_mention_counts": {}, "top_risk_restaurants": []},
                "efficiency": {"db_size_mb": 0.1, "reviews_per_restaurant": 10.0, "llm_sec_per_review": 2.0, "electra_reviews_per_sec": 100.0, "speedup_factor": 200.0, "prioritization_yield": {"mode": "none"}},
                "learning_difficulty": skipped_ld,
            },
        }
        md = audit_mvp._build_audit_markdown(fake_report, public_sanitized=True)
        self.assertIn("ece=0.2000", md)
        self.assertIn("`Mean MCC` averages per-aspect multiclass MCC", md)

    def test_korean_educational_comments_preserved_in_public_repo(self) -> None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if not os.path.isdir(os.path.join(root, "docs")):
            self.skipTest("Korean comment guard applies only to public curriculum repo (docs/ present)")
        expected_mins = {
            "absa_common.py": 25,
            "02_train_electra.py": 20,
            "05_prioritize_and_augment.py": 16,
            "07_audit_mvp.py": 33,
        }
        for fname, min_lines in expected_mins.items():
            fpath = os.path.join(root, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                kr_comments = sum(1 for line in f if re.search(r"#.*[가-힣]", line))
            self.assertGreaterEqual(
                kr_comments,
                min_lines,
                f"{fname} has only {kr_comments} Korean comment lines (expected >= {min_lines})",
            )

    def test_01_latency_telemetry_preserves_tuple_contract(self) -> None:
        pipeline_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        spec01 = importlib.util.spec_from_file_location("m01", os.path.join(pipeline_dir, "01_label_ollama.py"))
        m01 = importlib.util.module_from_spec(spec01)
        spec01.loader.exec_module(m01)
        fake_resp = mock.Mock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.json.return_value = {
            "total_duration": 2_500_000_000,
            "message": {
                "content": json.dumps({a: "not_mentioned" for a in ASPECTS}),
                "thinking": "reasoning",
            },
        }
        latency_out: dict = {}
        with mock.patch.object(m01.requests, "post", return_value=fake_resp):
            lbls, t_len = m01.call_ollama_label(
                "http://localhost:11434",
                "gemma4:12b-it-qat",
                "음식이 맛있어요",
                2048,
                think=True,
                return_meta=True,
                latency_out=latency_out,
            )
        self.assertEqual(set(lbls.keys()), set(ASPECTS))
        self.assertEqual(t_len, len("reasoning"))
        self.assertIn("wall_s", latency_out)
        self.assertAlmostEqual(latency_out["total_duration_s"], 2.5, places=3)

    def test_fallback_split_excludes_synthetic_from_val_test(self) -> None:
        from absa_common import split_train_val_test_safe

        lbls = {a: "positive" if a == "taste" else "not_mentioned" for a in ASPECTS}
        records = [
            {"review_id": f"real_{i}", "selection_source": "prioritized", "is_synthetic": False, "labels": lbls}
            for i in range(6)
        ] + [
            {"review_id": f"syn_{i}", "selection_source": "random", "is_synthetic": True, "labels": lbls}
            for i in range(10)
        ]
        tr, va, te = split_train_val_test_safe(records, seed=42)
        self.assertTrue(all(not r.get("is_synthetic", False) for r in va))
        self.assertTrue(all(not r.get("is_synthetic", False) for r in te))
        self.assertEqual(sum(1 for r in tr if r.get("is_synthetic", False)), 10)
        with self.assertRaises(ValueError):
            split_train_val_test_safe(records[:2] + records[6:], seed=42)

    def test_08_exclude_split_defaults_to_test(self) -> None:
        pipeline_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        spec08 = importlib.util.spec_from_file_location("m08", os.path.join(pipeline_dir, "08_compare_think_mode.py"))
        m08 = importlib.util.module_from_spec(spec08)
        spec08.loader.exec_module(m08)
        with mock.patch.object(sys, "argv", ["08_compare_think_mode.py"]):
            args = m08.parse_args()
        self.assertEqual(args.exclude_split, "test")

        db_path = os.path.join(self.tmp.name, "test08_def.db")
        split_path = os.path.join(self.tmp.name, "split08_def.json")
        cand_path = os.path.join(self.tmp.name, "cand08_def.txt")
        with open(split_path, "w", encoding="utf-8") as f:
            json.dump({"train": ["r1"], "val": [], "test": ["r2"]}, f)
        init_db(db_path)
        conn = get_connection(db_path)
        try:
            upsert_restaurants(conn, [{"place_id": "p1", "restaurant_name": "가상식당"}])
            upsert_reviews(
                conn,
                [
                    {"review_id": "r1", "place_id": "p1", "text": "맛이 별로예요 실망입니다", "selection_source": "prioritized", "priority_score": 15.0},
                    {"review_id": "r2", "place_id": "p1", "text": "너무 불친절하고 최악이에요", "selection_source": "prioritized", "priority_score": 15.0},
                ],
            )
            hashes = {r["review_id"]: r["text_hash"] for r in conn.execute("SELECT review_id, text_hash FROM reviews").fetchall()}
            upsert_review_labels(
                conn,
                [
                    {"review_id": "r1", "labels": {a: "negative" for a in ASPECTS}, "model": "gemma4:12b-it-qat", "labeled_text_hash": hashes["r1"]},
                    {"review_id": "r2", "labels": {a: "negative" for a in ASPECTS}, "model": "gemma4:12b-it-qat", "labeled_text_hash": hashes["r2"]},
                ],
            )
            conn.execute("UPDATE reviews SET selection_source = 'prioritized', priority_score = 15.0")
            conn.commit()
            cnt = m08.export_relabel_candidates(conn, cand_path, split_ids_path=split_path, limit=10)
            self.assertEqual(cnt, 1)
            with open(cand_path, "r", encoding="utf-8") as f:
                self.assertEqual(f.read().strip(), "r1")
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
