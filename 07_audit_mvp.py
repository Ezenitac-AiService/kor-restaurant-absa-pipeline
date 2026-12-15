"""Read-only 9-dimension MVP audit, verification, and curriculum trade-off evaluator."""

# [7단계: 9대 관점 MVP 종합 감사] 07_audit_mvp.py
# - 역할: 읽기 전용(mode=ro)으로 DB를 열어 일관성·모순·오류·충돌·성능·최신성·
#         가치·효율·학습난이도(교안 3자 절충 포함)를 점검하고 리포트를 생성합니다.

import argparse
import ast
import importlib.metadata
import json
import math
import os
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import AutoTokenizer

from absa_common import (
    ASPECTS,
    EMAIL_RE,
    ID2LABEL,
    LABELS,
    MultiHeadElectraClassifier,
    PHONE_RE,
    get_compute_device,
    load_json,
    load_labeled_jsonl,
    safe_matthews_corrcoef,
    set_seed,
    split_train_val_test_safe,
    supports_native_bf16,
)
from absa_db import DEFAULT_DB_PATH, SCHEMA_VERSION, compute_checkpoint_hash, compute_text_hash, get_labeled_reviews, get_predictions_for_run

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


# [읽기 전용 보장] mode=ro URI로 열어 감사 중 운영 DB가 절대 수정되지 않도록 합니다.
def get_readonly_connection(db_path: str) -> sqlite3.Connection:
    """Open SQLite database in strict read-only URI mode."""
    abs_path = os.path.abspath(db_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Database not found: {abs_path}")
    uri = f"file:{abs_path}?mode=ro"
    # SQLite URI 읽기 전용(?mode=ro)으로 열어 감사 중 데이터 변경을 원천 차단합니다.
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def _latest_completed_run_id(conn: sqlite3.Connection) -> Optional[int]:
    row = conn.execute(
        "SELECT MAX(run_id) AS rid FROM analysis_runs WHERE completed_at IS NOT NULL"
    ).fetchone()
    return int(row["rid"]) if row and row["rid"] is not None else None


# [1. 일관성] 스키마 버전, FK 무결성, enum 및 restaurant_summary.json 집계 일치를 검증합니다.
def audit_consistency(conn: sqlite3.Connection, analysis_dir: str) -> Dict[str, Any]:
    """Check schema version, FK integrity, enum validity, and summary aggregation parity."""
    ver_row = conn.execute("SELECT MAX(version) AS v FROM schema_meta").fetchone()
    schema_version = int(ver_row["v"]) if ver_row and ver_row["v"] is not None else 0
    # 부모(restaurants) 없는 고아 리뷰 등 외래키 위반 건수를 점검합니다.
    fk_violations = len(conn.execute("PRAGMA foreign_key_check;").fetchall())

    valid_list = ",".join(f"'{lbl}'" for lbl in LABELS)
    enum_violations = 0
    for a in ASPECTS:
        enum_violations += int(
            conn.execute(
                f"SELECT COUNT(*) FROM review_labels WHERE {a} NOT IN ({valid_list})"
            ).fetchone()[0]
        )
        enum_violations += int(
            conn.execute(
                f"SELECT COUNT(*) FROM review_predictions WHERE {a} NOT IN ({valid_list})"
            ).fetchone()[0]
        )

    summary_mismatches = 0
    details: List[str] = []
    run_id = _latest_completed_run_id(conn)
    sum_path = os.path.join(analysis_dir, "restaurant_summary.json")
    if run_id is not None and os.path.exists(sum_path):
        # DB 예측과 restaurant_summary.json의 매장 목록·건수가 100% 일치하는지 검증합니다.
        preds = get_predictions_for_run(conn, run_id)
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for p in preds:
            grouped[p["restaurant_name"]].append(p)
        summary_json = load_json(sum_path)
        if set(grouped.keys()) != set(summary_json.keys()):
            summary_mismatches += 1
            details.append(
                f"Restaurant key set mismatch: DB={len(grouped)} vs JSON={len(summary_json)}"
            )
        for rest_name, rows in grouped.items():
            if rest_name not in summary_json:
                continue
            s_entry = summary_json[rest_name]
            if int(s_entry.get("total_reviews", -1)) != len(rows):
                summary_mismatches += 1
                details.append(
                    f"{rest_name}: total_reviews DB={len(rows)} vs JSON={s_entry.get('total_reviews')}"
                )
            for a in ASPECTS:
                pos = sum(1 for r in rows if r["predictions"][a] == "positive")
                neg = sum(1 for r in rows if r["predictions"][a] == "negative")
                mix = sum(1 for r in rows if r["predictions"][a] == "mixed")
                s_asp = s_entry.get("aspects", {}).get(a, {})
                if (
                    int(s_asp.get("positive_count", -1)) != pos
                    or int(s_asp.get("negative_count", -1)) != neg
                    or int(s_asp.get("mixed_count", -1)) != mix
                ):
                    summary_mismatches += 1
                    details.append(f"{rest_name}.{a} counts mismatch")

    passed = (
        schema_version == SCHEMA_VERSION
        and fk_violations == 0
        and enum_violations == 0
        and summary_mismatches == 0
    )
    return {
        "passed": passed,
        "schema_version": schema_version,
        "fk_violations": fk_violations,
        "enum_violations": enum_violations,
        "summary_mismatches": summary_mismatches,
        "details": details[:20],
    }


# [2. 모순] 교사-학생 불일치율(전체/홀드아웃)과 부정 단서 포함 리뷰의 미포착 모순을 탐지합니다.
def audit_contradictions(
    conn: sqlite3.Connection,
    model_dir: str = "outputs/model",
) -> Dict[str, Any]:
    """Check teacher-student disagreements (full & holdout) and cue-level contradictions."""
    run_id = _latest_completed_run_id(conn)
    if run_id is None:
        return {
            "compared_reviews": 0,
            "teacher_student_disagreements": 0,
            "disagreement_rate": 0.0,
            "holdout_compared_reviews": 0,
            "holdout_teacher_student_disagreements": 0,
            "holdout_disagreement_rate": 0.0,
            "cue_contradictions": 0,
            "top_aspect_disagreements": {},
        }

    rows = conn.execute(
        """
        SELECT
            r.review_id, r.text,
            rl.taste AS t_taste, rl.portion AS t_portion, rl.price AS t_price,
            rl.cleanliness AS t_cleanliness, rl.atmosphere AS t_atmosphere, rl.kindness AS t_kindness,
            rp.taste AS s_taste, rp.portion AS s_portion, rp.price AS s_price,
            rp.cleanliness AS s_cleanliness, rp.atmosphere AS s_atmosphere, rp.kindness AS s_kindness
        FROM review_labels rl
        JOIN reviews r ON r.review_id = rl.review_id
        JOIN review_predictions rp ON rp.review_id = rl.review_id AND rp.run_id = ?
        WHERE rl.is_stale = 0
        """,
        (run_id,),
    ).fetchall()

    # 학습 시 저장된 split_ids.json의 test 집합을 읽어 홀드아웃 불일치율을 별도 집계합니다.
    split_ids_path = os.path.join(model_dir, "split_ids.json")
    holdout_ids: set[str] = set()
    if os.path.exists(split_ids_path):
        try:
            holdout_ids = {str(x) for x in load_json(split_ids_path).get("test", [])}
        except Exception:
            holdout_ids = set()

    disagreed_reviews = 0
    holdout_compared = 0
    holdout_disagreed = 0
    aspect_disagree = {a: 0 for a in ASPECTS}
    for row in rows:
        any_diff = False
        for a in ASPECTS:
            if row[f"t_{a}"] != row[f"s_{a}"]:
                aspect_disagree[a] += 1
                any_diff = True
        if any_diff:
            disagreed_reviews += 1
        if str(row["review_id"]) in holdout_ids:
            holdout_compared += 1
            if any_diff:
                holdout_disagreed += 1

    # Cue contradictions across all predictions in latest run
    pred_rows = conn.execute(
        """
        SELECT r.text, rp.taste, rp.portion, rp.price, rp.cleanliness, rp.atmosphere, rp.kindness
        FROM review_predictions rp
        JOIN reviews r ON r.review_id = rp.review_id
        WHERE rp.run_id = ?
        """,
        (run_id,),
    ).fetchall()
    cue_contradictions = 0
    for pr in pred_rows:
        txt = pr["text"]
        # 강한 부정/대조 단서가 있는데도 6개 속성 모두 negative/mixed가 아닌 모순 사례를 셉니다.
        if any(cue in txt for cue in NEGATIVE_MIXED_CUES):
            if not any(pr[a] in ("negative", "mixed") for a in ASPECTS):
                cue_contradictions += 1

    compared = len(rows)
    return {
        "compared_reviews": compared,
        "teacher_student_disagreements": disagreed_reviews,
        "disagreement_rate": round(disagreed_reviews / compared, 4) if compared > 0 else 0.0,
        "holdout_compared_reviews": holdout_compared,
        "holdout_teacher_student_disagreements": holdout_disagreed,
        "holdout_disagreement_rate": round(holdout_disagreed / holdout_compared, 4) if holdout_compared > 0 else 0.0,
        "cue_contradictions": cue_contradictions,
        "cue_contradiction_rate": round(cue_contradictions / len(pred_rows), 4) if pred_rows else 0.0,
        "top_aspect_disagreements": dict(
            sorted(aspect_disagree.items(), key=lambda x: x[1], reverse=True)
        ),
    }


# [3. 오류] 고아 리뷰, 빈 텍스트, 10자 미만 단문, 미마스킹 PII 및 체크포인트 유효성을 검사합니다.
def audit_errors(conn: sqlite3.Connection, model_dir: str) -> Dict[str, Any]:
    """Scan for orphan reviews, empty/short texts, unmasked PII, and checkpoint validity."""
    orphan_reviews = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM reviews r
            LEFT JOIN restaurants rest ON rest.place_id = r.place_id
            WHERE rest.place_id IS NULL
            """
        ).fetchone()[0]
    )

    rows = conn.execute("SELECT text, owner_reply FROM reviews").fetchall()
    empty_texts = 0
    short_texts_lt10 = 0
    # 마스킹되지 않은 전화번호·이메일이 DB 본문이나 답글에 남아 있는지 스캔합니다.
    unmasked_pii_reviews = 0
    unmasked_pii_replies = 0
    for r in rows:
        txt = (r["text"] or "").strip()
        rep = (r["owner_reply"] or "").strip()
        if not txt:
            empty_texts += 1
        elif len(txt) < 10:
            short_texts_lt10 += 1
        if PHONE_RE.search(txt) or EMAIL_RE.search(txt):
            unmasked_pii_reviews += 1
        if rep and (PHONE_RE.search(rep) or EMAIL_RE.search(rep)):
            unmasked_pii_replies += 1

    cfg_path = os.path.join(model_dir, "model_config.json")
    ckpt_path = os.path.join(model_dir, "best_electra_absa.pt")
    checkpoint_valid = os.path.exists(cfg_path) and os.path.exists(ckpt_path)

    return {
        "orphan_reviews": orphan_reviews,
        "empty_texts": empty_texts,
        "short_texts_lt10": short_texts_lt10,
        "unmasked_pii_reviews": unmasked_pii_reviews,
        "unmasked_pii_replies": unmasked_pii_replies,
        "checkpoint_valid": checkpoint_valid,
    }


# [4. 충돌] DB 내 합성 데이터 유입 여부, 중복 ID, stale 해시 불일치, 분할 누수를 점검합니다.
def audit_conflicts(
    conn: sqlite3.Connection,
    model_dir: str = "outputs/model",
    seed: int = 42,
) -> Dict[str, Any]:
    """Check synthetic isolation in DB, duplicate IDs, stale hash mismatches, and persisted split integrity."""
    # 학습 전용 합성 리뷰(syn_)가 실데이터 DB에 섞여 들어갔는지 확인합니다.
    synthetic_in_db = int(
        conn.execute(
            "SELECT COUNT(*) FROM reviews WHERE review_id LIKE 'syn_%' OR place_id = 'synthetic_aug'"
        ).fetchone()[0]
    )
    dup_rest = int(
        conn.execute(
            "SELECT COUNT(*) FROM (SELECT place_id FROM restaurants GROUP BY place_id HAVING COUNT(*) > 1)"
        ).fetchone()[0]
    )
    dup_rev = int(
        conn.execute(
            "SELECT COUNT(*) FROM (SELECT review_id FROM reviews GROUP BY review_id HAVING COUNT(*) > 1)"
        ).fetchone()[0]
    )
    stale_hash_mismatches = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM review_labels rl
            JOIN reviews r ON r.review_id = rl.review_id
            WHERE rl.is_stale = 0 AND rl.labeled_text_hash != '' AND rl.labeled_text_hash != r.text_hash
            """
        ).fetchone()[0]
    )

    real_labels = get_labeled_reviews(conn, include_stale=False)
    real_id_set = {r["review_id"] for r in real_labels}
    # split_ids.json이 있으면 학습 시점과 완전히 동일한 테스트셋 ID를 우선 사용하고, 없으면 seed 기반 분할로 폴백합니다.
    split_path = os.path.join(model_dir, "split_ids.json")
    split_ids_persisted = os.path.exists(split_path)
    split_overlap = 0
    split_missing_in_db = 0

    if split_ids_persisted:
        split_data = load_json(split_path)
        tr_ids = set(split_data.get("train", []))
        va_ids = set(split_data.get("val", []))
        te_ids = set(split_data.get("test", []))
        split_overlap = len(tr_ids & va_ids) + len(tr_ids & te_ids) + len(va_ids & te_ids)
        split_missing_in_db = len((va_ids | te_ids) - real_id_set)
    elif len(real_labels) >= 10:
        tr, va, te = split_train_val_test_safe(real_labels, seed=seed)
        tr_ids = {r["review_id"] for r in tr}
        va_ids = {r["review_id"] for r in va}
        te_ids = {r["review_id"] for r in te}
        split_overlap = len(tr_ids & va_ids) + len(tr_ids & te_ids) + len(va_ids & te_ids)

    return {
        "synthetic_in_db": synthetic_in_db,
        "duplicate_ids": dup_rest + dup_rev,
        "stale_hash_mismatches": stale_hash_mismatches,
        "split_ids_persisted": split_ids_persisted,
        "split_overlap": split_overlap,
        "split_missing_in_db": split_missing_in_db,
    }


# [5. 성능] 실데이터 홀드아웃 테스트셋의 속성·클래스별 F1, MCC, 혼동행렬, 10구간 ECE 캘리브레이션을 계산합니다.
def audit_performance(
    conn: sqlite3.Connection,
    model_dir: str,
    seed: int = 42,
    skip_model_eval: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Evaluate real-only held-out test split with zero-support safety and calibration."""
    if skip_model_eval:
        return {"skipped": True}, {}

    cfg_path = os.path.join(model_dir, "model_config.json")
    if not os.path.exists(cfg_path):
        return {"skipped": True, "reason": "model_config.json missing"}, {}

    config = load_json(cfg_path)
    weights_path = os.path.join(model_dir, config.get("weights_file", "best_electra_absa.pt"))
    if not os.path.exists(weights_path):
        return {"skipped": True, "reason": "weights missing"}, {}

    real_labels = get_labeled_reviews(conn, include_stale=False)
    if len(real_labels) < 10:
        return {"skipped": True, "reason": "insufficient labeled reviews"}, {}

    # split_ids.json이 있으면 학습 시점과 완전히 동일한 테스트셋 ID를 우선 사용하고, 없으면 seed 기반 분할로 폴백합니다.
    split_path = os.path.join(model_dir, "split_ids.json")
    if os.path.exists(split_path):
        test_ids = set(load_json(split_path).get("test", []))
        test_recs = [r for r in real_labels if r["review_id"] in test_ids]
    else:
        _, _, test_recs = split_train_val_test_safe(real_labels, seed=seed)
    if not test_recs:
        return {"skipped": True, "reason": "empty test split"}, {}

    set_seed(seed)
    device = get_compute_device()
    use_bf16 = supports_native_bf16(device)
    model_name = config["model_name"]
    max_len = int(config["max_len"])

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = MultiHeadElectraClassifier(model_name=model_name).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()

    # 정밀 타이머로 KcELECTRA의 실제 추론 속도(reviews/sec)를 측정합니다.
    t0 = time.perf_counter()
    probs_all: Dict[str, List[np.ndarray]] = {a: [] for a in ASPECTS}
    batch_size = 64
    for start in range(0, len(test_recs), batch_size):
        batch = test_recs[start : start + batch_size]
        enc = tokenizer(
            [r["text"] for r in batch],
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        with torch.no_grad():
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda" and use_bf16),
            ):
                logits = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        for a in ASPECTS:
            probs_all[a].append(torch.softmax(logits[a].float(), dim=-1).cpu().numpy())
    elapsed = max(1e-6, time.perf_counter() - t0)
    electra_reviews_per_sec = round(len(test_recs) / elapsed, 2)

    per_aspect: Dict[str, Any] = {}
    accs: List[float] = []
    bal_accs: List[float] = []
    macro_f1s: List[float] = []
    present_f1s: List[float] = []
    mccs: List[float] = []
    all_confs: List[float] = []
    all_correct: List[int] = []
    test_details: Dict[str, Dict[str, Any]] = {}

    for i, r in enumerate(test_recs):
        test_details[r["review_id"]] = {
            "review_id": r["review_id"],
            "place_id": r["place_id"],
            "restaurant_name": r["restaurant_name"],
            "text": r["text"],
            "teacher_labels": r["labels"],
            "student_predictions": {},
            "student_confidence": {},
            "entropies": [],
        }

    for a in ASPECTS:
        prob_mat = np.vstack(probs_all[a])
        y_pred = np.argmax(prob_mat, axis=1)
        y_true = np.array([LABELS.index(r["labels"][a]) for r in test_recs], dtype=int)
        confs = np.max(prob_mat, axis=1)

        for idx, r in enumerate(test_recs):
            rid = r["review_id"]
            p_vec = np.clip(prob_mat[idx], 1e-12, 1.0)
            ent = float(-np.sum(p_vec * np.log(p_vec)))
            test_details[rid]["student_predictions"][a] = ID2LABEL[int(y_pred[idx])]
            test_details[rid]["student_confidence"][a] = round(float(confs[idx]), 4)
            test_details[rid]["entropies"].append(ent)

        all_confs.extend(confs.tolist())
        all_correct.extend((y_pred == y_true).astype(int).tolist())

        acc = float(np.mean(y_pred == y_true))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
            bal_acc = float(balanced_accuracy_score(y_true, y_pred))
        # zero_division=0으로 표본이 0건인 희소 클래스도 오류 없이 안전하게 계산합니다.
        p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1, 2, 3], zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist()
        # Macro F1 across classes present in y_true (and overall 4-class)
        macro_f1_4 = float(np.mean(f1_arr))
        present_scores = [float(f1_arr[i]) for i in range(len(LABELS)) if sup_arr[i] > 0]
        present_f1 = float(np.mean(present_scores)) if present_scores else 0.0
        mcc = safe_matthews_corrcoef(y_true, y_pred)
        accs.append(acc)
        bal_accs.append(bal_acc)
        macro_f1s.append(macro_f1_4)
        present_f1s.append(present_f1)
        mccs.append(mcc)

        per_class = {}
        for cls_idx, cls_name in enumerate(LABELS):
            per_class[cls_name] = {
                "precision": round(float(p_arr[cls_idx]), 4),
                "recall": round(float(r_arr[cls_idx]), 4),
                "f1": round(float(f1_arr[cls_idx]), 4),
                "support": int(sup_arr[cls_idx]),
            }
        per_aspect[a] = {
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "macro_f1": round(macro_f1_4, 4),
            "present_macro_f1": round(present_f1, 4),
            "mcc": round(mcc, 4),
            "per_class": per_class,
            "confusion_matrix": cm,
        }

    # 모델의 예측 신뢰도(Confidence) 구간별로 실제 정답률이 일치하는지 캘리브레이션을 확인합니다.
    bins = [(0.0, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 1.01)]
    calibration_bins = []
    confs_np = np.array(all_confs)
    corr_np = np.array(all_correct)
    for lo, hi in bins:
        mask = (confs_np >= lo) & (confs_np < hi)
        cnt = int(np.sum(mask))
        calibration_bins.append(
            {
                "range": f"[{lo:.2f}, {min(hi, 1.0):.2f}]",
                "count": cnt,
                "mean_confidence": round(float(np.mean(confs_np[mask])), 4) if cnt else 0.0,
                "empirical_accuracy": round(float(np.mean(corr_np[mask])), 4) if cnt else 0.0,
            }
        )

    # 표준 10구간([0.0, 0.1), ..., [0.9, 1.0]) Expected Calibration Error(ECE)를 직접 계산합니다.
    total_preds = len(confs_np)
    ece = 0.0
    if total_preds > 0:
        for bin_idx in range(10):
            lo_10 = bin_idx / 10.0
            hi_10 = (bin_idx + 1) / 10.0
            if bin_idx == 9:
                mask_10 = (confs_np >= lo_10) & (confs_np <= 1.0)
            else:
                mask_10 = (confs_np >= lo_10) & (confs_np < hi_10)
            cnt_10 = int(np.sum(mask_10))
            if cnt_10 > 0:
                ece += (cnt_10 / total_preds) * abs(
                    float(np.mean(corr_np[mask_10])) - float(np.mean(confs_np[mask_10]))
                )

    return (
        {
            "skipped": False,
            "test_size": len(test_recs),
            "mean_accuracy": round(float(np.mean(accs)), 4),
            "mean_balanced_accuracy": round(float(np.mean(bal_accs)), 4),
            "mean_macro_f1": round(float(np.mean(macro_f1s)), 4),
            "mean_present_macro_f1": round(float(np.mean(present_f1s)), 4),
            "mean_mcc": round(float(np.mean(mccs)), 4),
            "ece": round(float(ece), 4),
            "electra_reviews_per_sec": electra_reviews_per_sec,
            "per_aspect": per_aspect,
            "calibration_bins": calibration_bins,
        },
        test_details,
    )


def _pkg_version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


# [6. 최신성] 데이터 stale 비율과 2026.12 기준 라이브러리·방법론 트렌드 적합성을 평가합니다.
def audit_freshness(conn: sqlite3.Connection, model_dir: str) -> Dict[str, Any]:
    """Audit data freshness and Dec 2026 library/methodology currency."""
    total_reviews = int(conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])
    labeled_fresh = int(
        conn.execute("SELECT COUNT(*) FROM review_labels WHERE is_stale = 0").fetchone()[0]
    )
    labeled_stale = int(
        conn.execute("SELECT COUNT(*) FROM review_labels WHERE is_stale = 1").fetchone()[0]
    )
    total_labels = labeled_fresh + labeled_stale
    stale_ratio = round(labeled_stale / total_labels, 4) if total_labels > 0 else 0.0

    run_id = _latest_completed_run_id(conn)
    unanalyzed = total_reviews
    latest_analysis_at = None
    if run_id is not None:
        scored = int(
            conn.execute(
                "SELECT COUNT(*) FROM review_predictions WHERE run_id = ? AND is_stale = 0",
                (run_id,),
            ).fetchone()[0]
        )
        unanalyzed = max(0, total_reviews - scored)
        latest_analysis_at = conn.execute(
            "SELECT completed_at FROM analysis_runs WHERE run_id = ?", (run_id,)
        ).fetchone()["completed_at"]

    latest_collection_at = conn.execute(
        "SELECT MAX(updated_at) FROM reviews"
    ).fetchone()[0]
    latest_label_at = conn.execute(
        "SELECT MAX(labeled_at) FROM review_labels"
    ).fetchone()[0]

    legacy_nb_present = os.path.exists(os.path.join("..", "01.bert.ipynb"))
    model_cfg = {}
    cfg_path = os.path.join(model_dir, "model_config.json")
    if os.path.exists(cfg_path):
        model_cfg = load_json(cfg_path)

    # 2026년 12월 최신 한국어 ABSA 증류 표준 대비 현재 MVP의 강점과 개선 여지를 기록합니다.
    methodology_currency_2026 = [
        {
            "area": "LLM -> Encoder Distillation",
            "current": "Gemma 4 (12B QAT) structured JSON hard-labels -> KcELECTRA-base-v2022",
            "dec_2026_status": "Modern core architecture, partial gap",
            "gap": "Hard-label only; lacks soft-label/logit distillation or label smoothing for noisy boundaries",
        },
        {
            "area": "Synthetic Minority Augmentation",
            "current": "Ollama structured generation + exact-text deduplication",
            "dec_2026_status": "Functional, partial gap",
            "gap": "No semantic dual-filtering (SBERT/MSP) to prune noisy synthetic samples",
        },
        {
            "area": "Imbalance Mitigation",
            "current": "Clamped inverse-frequency class weights (max=5.0) + synthetic oversampling",
            "dec_2026_status": "Adequate baseline, partial gap",
            "gap": "Double-boost risk on minority classes; focal loss or label smoothing recommended as next upgrade",
        },
        {
            "area": "Collection & Persistence",
            "current": "Playwright API interception + filter chips + SQLite WAL in-place UPSERT",
            "dec_2026_status": "Up-to-date (2026.12 standard)",
            "gap": "None for single-node curriculum scope",
        },
    ]

    return {
        "data_freshness": {
            "total_reviews": total_reviews,
            "labeled_fresh": labeled_fresh,
            "labeled_stale": labeled_stale,
            "stale_ratio": stale_ratio,
            "unanalyzed_in_latest_run": unanalyzed,
            "latest_collection_at": latest_collection_at,
            "latest_label_at": latest_label_at,
            "latest_analysis_at": latest_analysis_at,
        },
        "runtime_versions": {
            "python": sys.version.split()[0],
            "sqlite": sqlite3.sqlite_version,
            "torch": torch.__version__,
            "transformers": _pkg_version("transformers"),
            "scikit_learn": _pkg_version("scikit-learn"),
            "playwright": _pkg_version("playwright"),
            "student_backbone": model_cfg.get("model_name", "unknown"),
            "legacy_tf_notebook_present": legacy_nb_present,
        },
        "methodology_currency_2026": methodology_currency_2026,
    }


# [7. 가치] 신뢰도(conf>=0.70, 참고치 0.50) 및 리뷰 비율 기준으로 실행 가능한 부정/복합 인사이트 매장을 산출합니다.
def audit_value(conn: sqlite3.Connection, conf_threshold: float = 0.70) -> Dict[str, Any]:
    """Assess business utility across analyzed restaurants with confidence-gated ratio metrics."""
    run_id = _latest_completed_run_id(conn)
    if run_id is None:
        return {
            "restaurants_analyzed": 0,
            "total_predictions": 0,
            "restaurants_with_negative_or_mixed": 0,
            "actionable_restaurant_ratio": 0.0,
            "confident_neg_mix_restaurants": 0,
            "confident_actionable_ratio": 0.0,
            "confidence_threshold": conf_threshold,
            "aspect_mention_rates": {},
            "top_risk_restaurants": [],
        }

    preds = get_predictions_for_run(conn, run_id)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in preds:
        grouped[p["restaurant_name"]].append(p)

    rest_with_neg_mix = 0
    confident_neg_mix_restaurants = 0
    confident_neg_mix_restaurants_050 = 0
    aspect_mentions = {a: 0 for a in ASPECTS}
    risk_rows = []
    for rest_name, rows in grouped.items():
        neg_mix_total = 0
        confident_neg_mix_reviews = 0
        confident_050_reviews = 0
        for r in rows:
            has_conf_signal = False
            has_conf_050_signal = False
            confs = r.get("confidence", {})
            for a in ASPECTS:
                lbl = r["predictions"][a]
                if lbl != "not_mentioned":
                    aspect_mentions[a] += 1
                if lbl in ("negative", "mixed"):
                    neg_mix_total += 1
                    cval = float(confs.get(a, 0.0))
                    if cval >= conf_threshold:
                        has_conf_signal = True
                    if cval >= 0.50:
                        has_conf_050_signal = True
            if has_conf_signal:
                confident_neg_mix_reviews += 1
            if has_conf_050_signal:
                confident_050_reviews += 1
        if neg_mix_total > 0:
            rest_with_neg_mix += 1
        neg_mix_review_ratio = round(confident_neg_mix_reviews / len(rows), 4) if rows else 0.0
        ratio_050 = round(confident_050_reviews / len(rows), 4) if rows else 0.0
        # 1건 우연 포착 과대집계를 막기 위해 신뢰도>=0.70 리뷰가 3% 이상이거나 3건 이상인 매장만 집계합니다.
        if neg_mix_review_ratio >= 0.03 or confident_neg_mix_reviews >= 3:
            confident_neg_mix_restaurants += 1
        if ratio_050 >= 0.03 or confident_050_reviews >= 3:
            confident_neg_mix_restaurants_050 += 1
        risk_rows.append(
            {
                "restaurant_name": rest_name,
                "total_reviews": len(rows),
                "neg_or_mix_signals": neg_mix_total,
                "confident_neg_mix_reviews": confident_neg_mix_reviews,
                "confident_050_reviews": confident_050_reviews,
                "neg_mix_review_ratio": neg_mix_review_ratio,
            }
        )

    risk_rows.sort(key=lambda x: x["neg_or_mix_signals"], reverse=True)
    n_preds = len(preds)
    n_rest = len(grouped)
    return {
        "restaurants_analyzed": n_rest,
        "total_predictions": n_preds,
        "restaurants_with_negative_or_mixed": rest_with_neg_mix,
        "actionable_restaurant_ratio": round(rest_with_neg_mix / n_rest, 4) if n_rest else 0.0,
        "confident_neg_mix_restaurants": confident_neg_mix_restaurants,
        "confident_actionable_ratio": round(confident_neg_mix_restaurants / n_rest, 4) if n_rest else 0.0,
        "confident_neg_mix_restaurants_050": confident_neg_mix_restaurants_050,
        "confident_actionable_ratio_050": round(confident_neg_mix_restaurants_050 / n_rest, 4) if n_rest else 0.0,
        "confidence_threshold": conf_threshold,
        "aspect_mention_rates": {
            a: round(aspect_mentions[a] / n_preds, 4) if n_preds else 0.0 for a in ASPECTS
        },
        "top_risk_restaurants": risk_rows[:5],
    }


def _estimate_llm_sec_per_review(conn: sqlite3.Connection) -> float:
    rows = conn.execute(
        """
        SELECT labeled_at FROM review_labels
        WHERE COALESCE(label_source, 'ollama') = 'ollama'
          AND COALESCE(model_name, '') NOT LIKE '%+think'
        ORDER BY labeled_at ASC
        """
    ).fetchall()
    if len(rows) < 2:
        rows = conn.execute(
            """
            SELECT labeled_at FROM review_labels
            WHERE COALESCE(label_source, 'ollama') = 'ollama'
            ORDER BY labeled_at ASC
            """
        ).fetchall()
    if len(rows) < 2:
        rows = conn.execute(
            "SELECT labeled_at FROM review_labels ORDER BY labeled_at ASC"
        ).fetchall()
    deltas = []
    prev_dt = None
    for r in rows:
        try:
            dt = datetime.fromisoformat(r["labeled_at"])
        except Exception:
            continue
        if prev_dt is not None:
            diff = (dt - prev_dt).total_seconds()
            if 0.1 <= diff <= 30.0:
                deltas.append(diff)
        prev_dt = dt
    if deltas:
        return round(float(np.median(deltas)), 2)
    budget_report = os.path.join("outputs", "budget", "sufficiency_report.json")
    if os.path.exists(budget_report):
        try:
            return float(load_json(budget_report).get("sec_per_label", 2.0))
        except Exception:
            pass
    return 2.0


# [8. 효율] 매장당 수집량, LLM 대비 KcELECTRA 추론 가속비, 우선순위 적중률을 계산합니다.
def audit_efficiency(
    conn: sqlite3.Connection,
    db_path: str,
    electra_reviews_per_sec: Optional[float],
) -> Dict[str, Any]:
    """Measure collection yield, DB footprint, speedup, and prioritization neg/mixed yield."""
    n_rest = int(conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0])
    n_rev = int(conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0])
    db_size_mb = round(os.path.getsize(db_path) / (1024 * 1024), 2) if os.path.exists(db_path) else 0.0

    llm_sec = _estimate_llm_sec_per_review(conn)
    if electra_reviews_per_sec is None or electra_reviews_per_sec <= 0:
        electra_reviews_per_sec = 0.0
    speedup = round(electra_reviews_per_sec * llm_sec, 1) if electra_reviews_per_sec > 0 else 0.0

    labeled = conn.execute(
        """
        SELECT r.text, r.priority_score,
               rl.taste, rl.portion, rl.price, rl.cleanliness, rl.atmosphere, rl.kindness
        FROM review_labels rl
        JOIN reviews r ON r.review_id = rl.review_id
        WHERE rl.is_stale = 0
        """
    ).fetchall()

    # priority_score가 기록되어 있으면 직접 비교하고, 레거시 이관 DB면 사후 단서 적중률로 폴백합니다.
    prio_rows = [r for r in labeled if float(r["priority_score"]) > 1.0]
    rand_rows = [r for r in labeled if float(r["priority_score"]) == 1.0]

    def _neg_mix_rate(subset: List[sqlite3.Row]) -> float:
        if not subset:
            return 0.0
        hits = sum(
            1 for r in subset if any(r[a] in ("negative", "mixed") for a in ASPECTS)
        )
        return round(hits / len(subset), 4)

    if prio_rows or rand_rows:
        prio_yield: Dict[str, Any] = {
            "mode": "tracked_priority_score",
            "prioritized_count": len(prio_rows),
            "prioritized_neg_mix_rate": _neg_mix_rate(prio_rows),
            "random_count": len(rand_rows),
            "random_neg_mix_rate": _neg_mix_rate(rand_rows),
        }
    else:
        cued = [r for r in labeled if any(c in r["text"] for c in NEGATIVE_MIXED_CUES)]
        uncued = [r for r in labeled if not any(c in r["text"] for c in NEGATIVE_MIXED_CUES)]
        prio_yield = {
            "mode": "retrospective_cue_fallback",
            "note": "legacy_migrated_priority_score_unavailable (all priority_score=0.0)",
            "cued_count": len(cued),
            "cued_neg_mix_rate": _neg_mix_rate(cued),
            "uncued_count": len(uncued),
            "uncued_neg_mix_rate": _neg_mix_rate(uncued),
        }

    return {
        "reviews_per_restaurant": round(n_rev / n_rest, 2) if n_rest else 0.0,
        "db_size_mb": db_size_mb,
        "llm_sec_per_review": llm_sec,
        "electra_reviews_per_sec": electra_reviews_per_sec,
        "speedup_factor": speedup,
        "priority_vs_random_neg_mixed_yield": prio_yield,
    }


def _analyze_code_complexity(pipeline_dir: str = ".") -> Dict[str, Any]:
    py_files = sorted(
        p for p in Path(pipeline_dir).glob("*.py") if p.is_file()
    )
    per_file = []
    total_loc = 0
    for p in py_files:
        src = p.read_text(encoding="utf-8")
        loc = len(src.splitlines())
        total_loc += loc
        # 파이썬 AST(추상 구문 트리)를 파싱해 함수·클래스 수와 코드 줄 수(LOC)를 객관적으로 측정합니다.
        tree = ast.parse(src)
        funcs = sum(isinstance(n, ast.FunctionDef) for n in ast.walk(tree))
        classes = sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree))
        cli_flags = src.count("add_argument(")
        per_file.append(
            {
                "file": p.name,
                "loc": loc,
                "functions": funcs,
                "classes": classes,
                "cli_flags": cli_flags,
                "high_cognitive_load": loc > 400 or cli_flags > 12,
            }
        )
    return {
        "total_scripts": len(py_files),
        "total_loc": total_loc,
        "high_load_files": [f["file"] for f in per_file if f["high_cognitive_load"]],
        "per_file": per_file,
    }


# [9. 학습 난이도] ML 클래스 불균형 + AST 코드 복잡도 + 교안 3자 절충 매트릭스를 생성합니다.
def audit_learning_difficulty(
    conn: sqlite3.Connection,
    perf: Dict[str, Any],
    test_details: Dict[str, Dict[str, Any]],
    pipeline_dir: str = ".",
    efficiency: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Quantify ML difficulty, pedagogical code complexity, and 3-way curriculum trade-off."""
    real_labels = get_labeled_reviews(conn, include_stale=False)
    imbalance_ratios: Dict[str, float] = {}
    slots_lt_30 = 0
    slots_lt_100 = 0
    for a in ASPECTS:
        counts = [sum(1 for r in real_labels if r["labels"][a] == lbl) for lbl in LABELS]
        non_zero = [c for c in counts if c > 0]
        imbalance_ratios[a] = round(max(counts) / min(non_zero), 2) if non_zero else 0.0
        for c in counts:
            if c < 30:
                slots_lt_30 += 1
            if c < 100:
                slots_lt_100 += 1

    entropies = [e for d in test_details.values() for e in d.get("entropies", [])]
    mean_entropy = round(float(np.mean(entropies)), 4) if entropies else 0.0

    borderline_nm_vs_pos = 0
    if not perf.get("skipped", True):
        for a in ASPECTS:
            cm = perf["per_aspect"][a]["confusion_matrix"]
            borderline_nm_vs_pos += int(cm[0][1]) + int(cm[1][0])

    code_complexity = _analyze_code_complexity(pipeline_dir)
    by_file = {f["file"]: f for f in code_complexity["per_file"]}
    f00 = by_file.get("00_collect_naver.py", {"loc": 0, "cli_flags": 0})
    fdb = by_file.get("absa_db.py", {"loc": 0})
    f01 = by_file.get("01_label_ollama.py", {"loc": 0})
    f02 = by_file.get("02_train_electra.py", {"loc": 0})
    f03 = by_file.get("03_analyze_reviews.py", {"loc": 0})

    if perf.get("skipped"):
        perf_str = "Evaluation skipped"
    else:
        rps = (efficiency or {}).get("electra_reviews_per_sec", perf.get("electra_reviews_per_sec", 0.0))
        perf_str = (
            f"Macro-F1 {perf['mean_macro_f1']:.4f}, Bal-Acc {perf.get('mean_balanced_accuracy', 0.0)*100:.2f}%, "
            f"Acc {perf['mean_accuracy']*100:.2f}%, {rps} rev/s (batch=64)"
        )

    # 훈련생 교안 관점에서 성능 x 2026.12 최신성 x 학습 난이도의 3자 절충 평가를 동적으로 생성합니다.
    tradeoff_matrix = [
        {
            "stage": "00_collect_naver.py",
            "performance": "High (filter-chip + API interception)",
            "currency_2026": "High (Playwright network interception)",
            "trainee_difficulty": f"High ({f00['loc']} LOC, {f00['cli_flags']} CLI flags, Playwright listeners)",
            "verdict": "Instructor Appendix — exceeds beginner ceiling; keep for demo/reference",
        },
        {
            "stage": "absa_db.py + migrate",
            "performance": "High (WAL, UPSERT, staleness tracking)",
            "currency_2026": "High (SQLite 3.53 WAL, no heavy ORM)",
            "trainee_difficulty": f"Medium-High ({fdb['loc']} LOC repository, pure stdlib sqlite3)",
            "verdict": "Instructor-provided storage module; trainees learn SQLite patterns",
        },
        {
            "stage": "01_label_ollama.py",
            "performance": "High (Gemma 4 12B QAT + structured JSON)",
            "currency_2026": "High (local QAT LLM + fallback)",
            "trainee_difficulty": f"Low-Medium ({f01['loc']} LOC, clean REST + JSON schema)",
            "verdict": "Curriculum sweet spot (Core Lab; run on team RTX 3060 server)",
        },
        {
            "stage": "02_train + 03_analyze",
            "performance": perf_str,
            "currency_2026": "High (PyTorch 2.15 + native bf16 guard + KcELECTRA)",
            "trainee_difficulty": f"Low-Medium ({f02['loc']}-{f03['loc']} LOC, standard PyTorch loop)",
            "verdict": "Curriculum sweet spot (Core Lab; runs on Ubuntu RTX 3060 CUDA 13.x / Ampere+ or CPU)",
        },
    ]

    return {
        "ml_difficulty": {
            "imbalance_ratios": imbalance_ratios,
            "slots_lt_30": slots_lt_30,
            "slots_lt_100": slots_lt_100,
            "test_mean_entropy": mean_entropy,
            "borderline_nm_vs_pos_errors": borderline_nm_vs_pos,
        },
        "code_complexity": code_complexity,
        "curriculum_tradeoff_matrix": tradeoff_matrix,
    }


# [하드샘플 추출] 교사-학생 불일치 및 저신뢰도 경계 사례를 JSONL/CSV로 내보냅니다.
def export_hard_samples(
    conn: sqlite3.Connection,
    test_details: Dict[str, Dict[str, Any]],
    output_dir: str,
    max_samples: int = 100,
    low_conf_threshold: float = 0.65,
) -> int:
    """Export top teacher-student disagreements and low-confidence boundary reviews."""
    records: List[Dict[str, Any]] = []
    if test_details:
        for rid, d in test_details.items():
            mismatches = [
                a for a in ASPECTS if d["teacher_labels"][a] != d["student_predictions"][a]
            ]
            min_conf = min(d["student_confidence"].values())
            mean_ent = float(np.mean(d["entropies"])) if d["entropies"] else 0.0
            is_disagree = len(mismatches) > 0
            is_low_conf = min_conf < low_conf_threshold
            if not (is_disagree or is_low_conf):
                continue
            reason = (
                "both"
                if (is_disagree and is_low_conf)
                else ("teacher_student_disagreement" if is_disagree else "low_confidence_boundary")
            )
            records.append(
                {
                    "review_id": rid,
                    "place_id": d["place_id"],
                    "restaurant_name": d["restaurant_name"],
                    "text": d["text"],
                    "reason": reason,
                    "mismatched_aspects": mismatches,
                    "min_confidence": round(min_conf, 4),
                    "mean_entropy": round(mean_ent, 4),
                    "teacher_labels": d["teacher_labels"],
                    "student_predictions": d["student_predictions"],
                    "student_confidence": d["student_confidence"],
                }
            )
    else:
        run_id = _latest_completed_run_id(conn)
        if run_id is not None:
            rows = conn.execute(
                """
                SELECT r.review_id, r.place_id, rest.restaurant_name, r.text,
                       rl.taste AS t_taste, rl.portion AS t_portion, rl.price AS t_price,
                       rl.cleanliness AS t_cleanliness, rl.atmosphere AS t_atmosphere, rl.kindness AS t_kindness,
                       rp.taste AS s_taste, rp.portion AS s_portion, rp.price AS s_price,
                       rp.cleanliness AS s_cleanliness, rp.atmosphere AS s_atmosphere, rp.kindness AS s_kindness,
                       rp.taste_conf, rp.portion_conf, rp.price_conf,
                       rp.cleanliness_conf, rp.atmosphere_conf, rp.kindness_conf
                FROM review_labels rl
                JOIN reviews r ON r.review_id = rl.review_id
                JOIN restaurants rest ON rest.place_id = r.place_id
                JOIN review_predictions rp ON rp.review_id = rl.review_id AND rp.run_id = ?
                WHERE rl.is_stale = 0
                """,
                (run_id,),
            ).fetchall()
            for row in rows:
                t_lbls = {a: row[f"t_{a}"] for a in ASPECTS}
                s_lbls = {a: row[f"s_{a}"] for a in ASPECTS}
                s_conf = {a: float(row[f"{a}_conf"]) for a in ASPECTS}
                mismatches = [a for a in ASPECTS if t_lbls[a] != s_lbls[a]]
                min_conf = min(s_conf.values())
                if mismatches or min_conf < low_conf_threshold:
                    reason = (
                        "both"
                        if (mismatches and min_conf < low_conf_threshold)
                        else ("teacher_student_disagreement" if mismatches else "low_confidence_boundary")
                    )
                    records.append(
                        {
                            "review_id": row["review_id"],
                            "place_id": row["place_id"],
                            "restaurant_name": row["restaurant_name"],
                            "text": row["text"],
                            "reason": reason,
                            "mismatched_aspects": mismatches,
                            "min_confidence": round(min_conf, 4),
                            "mean_entropy": 0.0,
                            "teacher_labels": t_lbls,
                            "student_predictions": s_lbls,
                            "student_confidence": s_conf,
                        }
                    )

    # 불일치 속성이 많고 신뢰도가 낮은 어려운 샘플부터 우선 정렬해 내보냅니다.
    records.sort(key=lambda x: (-len(x["mismatched_aspects"]), x["min_confidence"]))
    selected = records[:max_samples]

    os.makedirs(output_dir, exist_ok=True)
    jsonl_path = os.path.join(output_dir, "hard_samples.jsonl")
    csv_path = os.path.join(output_dir, "hard_samples.csv")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    flat = [
        {
            "review_id": r["review_id"],
            "restaurant_name": r["restaurant_name"],
            "reason": r["reason"],
            "mismatched_aspects": ",".join(r["mismatched_aspects"]),
            "min_confidence": r["min_confidence"],
            "mean_entropy": r["mean_entropy"],
            "text": r["text"],
        }
        for r in selected
    ]
    pd.DataFrame(
        flat,
        columns=[
            "review_id",
            "restaurant_name",
            "reason",
            "mismatched_aspects",
            "min_confidence",
            "mean_entropy",
            "text",
        ],
    ).to_csv(csv_path, index=False, encoding="utf-8-sig")
    return len(selected)


# [리포트 출력] 9대 관점 종합 결과를 audit_report.json 및 audit_report.md(--public-md 시 경로 가림)로 저장합니다.
def _build_audit_markdown(report: Dict[str, Any], public_sanitized: bool = False) -> str:
    """Build Markdown audit report (full internal or sanitized public)."""
    d = report["dimensions"]
    c = d["consistency"]
    ct = d["contradiction"]
    er = d["error"]
    cf = d["conflict"]
    pf = d["performance"]
    fr = d["freshness"]
    vl = d["value"]
    ef = d["efficiency"]
    ld = d["learning_difficulty"]

    perf_summary = (
        "skipped"
        if pf.get("skipped")
        else (
            f"test={pf['test_size']}, macro_f1={pf['mean_macro_f1']:.4f} "
            f"(present={pf.get('mean_present_macro_f1', pf['mean_macro_f1']):.4f}), "
            f"mcc={pf.get('mean_mcc', 0.0):.4f}, ece={pf.get('ece', 0.0):.4f}, "
            f"bal_acc={pf.get('mean_balanced_accuracy', 0.0)*100:.2f}%, acc={pf['mean_accuracy']*100:.2f}%"
        )
    )

    meta = report.get("run_metadata", {})
    splits_meta = meta.get("split_sizes") or {}
    split_str = (
        f"train={splits_meta.get('train', '?')}, val={splits_meta.get('val', '?')}, test={splits_meta.get('test', '?')}"
        if splits_meta
        else "not-persisted"
    )
    holdout_str = (
        f", holdout={ct['holdout_teacher_student_disagreements']}/{ct['holdout_compared_reviews']} "
        f"({ct['holdout_disagreement_rate']*100:.1f}%)"
        if ct.get("holdout_compared_reviews", 0) > 0
        else ""
    )

    db_display = "data/absa.db" if public_sanitized else report["db_path"]
    header_note = (
        ["> [!NOTE]", "> 공개 교안용으로 내부 운영 경로 및 세부 수집 이력을 제외한 집계 감사 리포트입니다.", ""]
        if public_sanitized
        else []
    )
    lines = [
        "# MVP Comprehensive Audit & Evaluation Report",
        "",
        *header_note,
        f"- **Generated At**: {report['generated_at']}",
        f"- **Database**: `{db_display}` ({ef['db_size_mb']} MB)",
        f"- **Run Metadata**: `checkpoint_hash={meta.get('checkpoint_hash', 'none')}`, `splits=({split_str})`, `prio_yield={meta.get('prio_yield_mode', 'unknown')}`, `readiness_tier={meta.get('readiness_tier', 'unknown')}`",
        "",
        "## 1. Executive Scorecard (9 Dimensions)",
        "",
        "| Dimension | Key Finding |",
        "|-----------|-------------|",
        f"| 1. Consistency | passed={c['passed']}, schema_v={c['schema_version']}, fk_err={c['fk_violations']}, summary_mismatch={c['summary_mismatches']} |",
        f"| 2. Contradiction | teacher-student disagree={ct['teacher_student_disagreements']}/{ct['compared_reviews']} ({ct['disagreement_rate']*100:.1f}%){holdout_str}, cue_contradictions={ct['cue_contradictions']} |",
        f"| 3. Error | orphans={er['orphan_reviews']}, empty={er['empty_texts']}, short(<10)={er['short_texts_lt10']}, pii_rev={er['unmasked_pii_reviews']}, pii_rep={er['unmasked_pii_replies']} |",
        f"| 4. Conflict | synthetic_in_db={cf['synthetic_in_db']}, dup_ids={cf['duplicate_ids']}, stale_hash_mismatch={cf['stale_hash_mismatches']}, split_overlap={cf['split_overlap']} |",
        f"| 5. Performance | {perf_summary} |",
        f"| 6. Freshness (2026.12) | stale={fr['data_freshness']['labeled_stale']}/{fr['data_freshness']['labeled_fresh']+fr['data_freshness']['labeled_stale']}, Python {fr['runtime_versions']['python']}, PyTorch {fr['runtime_versions']['torch']} |",
        f"| 7. Value | {vl.get('confident_neg_mix_restaurants', vl['restaurants_with_negative_or_mixed'])}/{vl['restaurants_analyzed']} restaurants ({vl.get('confident_actionable_ratio', vl['actionable_restaurant_ratio'])*100:.1f}%) have conf>={vl.get('confidence_threshold', 0.7):.2f} actionable risk (ref conf>=0.50: {vl.get('confident_neg_mix_restaurants_050', 0)}/{vl['restaurants_analyzed']}, raw>=1: {vl['restaurants_with_negative_or_mixed']}/{vl['restaurants_analyzed']}) |",
        f"| 8. Efficiency | {ef['reviews_per_restaurant']} rev/place, LLM {ef['llm_sec_per_review']}s/rev vs KcELECTRA {ef['electra_reviews_per_sec']} rev/s ({ef['speedup_factor']}x) |",
        f"| 9. Learning Difficulty | slots<30={ld['ml_difficulty']['slots_lt_30']}, slots<100={ld['ml_difficulty']['slots_lt_100']}, code={ld['code_complexity']['total_loc']} LOC ({ld['code_complexity']['total_scripts']} files) |",
        "",
    ]

    if not pf.get("skipped", True):
        lines.extend(
            [
                "## 2. Per-Aspect & Per-Class Performance (Held-Out Real Test Split)",
                "",
                "| Aspect | Macro-F1 | MCC | Bal-Acc | Acc | Negative F1 (supp) | Mixed F1 (supp) |",
                "|--------|----------|-----|---------|-----|--------------------|-----------------|",
            ]
        )
        for a in ASPECTS:
            ap = pf["per_aspect"][a]
            neg = ap["per_class"]["negative"]
            mix = ap["per_class"]["mixed"]
            # 표본이 10건 미만인 희소 클래스는 신뢰구간이 넓으므로 (n<10) 표시를 함께 남깁니다.
            neg_tag = f"{neg['support']}, n<10" if neg["support"] < 10 else f"{neg['support']}"
            mix_tag = f"{mix['support']}, n<10" if mix["support"] < 10 else f"{mix['support']}"
            lines.append(
                f"| {a} | {ap['macro_f1']:.4f} | {ap.get('mcc', 0.0):.4f} | {ap.get('balanced_accuracy', 0.0)*100:.2f}% | "
                f"{ap['accuracy']*100:.2f}% | {neg['f1']:.4f} ({neg_tag}) | {mix['f1']:.4f} ({mix_tag}) |"
            )
        lines.extend(
            [
                "",
                "> Aggregation note: `Macro-F1` averages all 4 classes (including 0-support classes as `0.0`), whereas `Balanced Accuracy` averages recall only over classes present in `y_true`, `Mean MCC` averages per-aspect multiclass MCC (each aspect's MCC is weighted toward majority-class agreement), and scalar `ece` uses 10 uniform bins `[0.0, 0.1), ..., [0.9, 1.0]` (separate from the 4-bin summary table below).",
                "",
                "### Full 4-Class Breakdown (Support, Precision, Recall, F1)",
                "",
                "| Aspect | Class | Support | Precision | Recall | F1 |",
                "|--------|-------|---------|-----------|--------|----|",
            ]
        )
        for a in ASPECTS:
            ap = pf["per_aspect"][a]
            for cls_name in LABELS:
                cm_cls = ap["per_class"][cls_name]
                lines.append(
                    f"| {a} | {cls_name} | {cm_cls['support']} | {cm_cls['precision']:.4f} | {cm_cls['recall']:.4f} | {cm_cls['f1']:.4f} |"
                )
        lines.append("")

    lines.extend(
        [
            "## 3. Curriculum 3-Way Trade-off (Performance × Dec 2026 Currency × Trainee Learning Difficulty)",
            "",
            "| Stage | Performance | Dec 2026 Currency | Trainee Learning Difficulty | Verdict |",
            "|-------|-------------|-------------------|---------------------------|---------|",
        ]
    )
    for row in ld["curriculum_tradeoff_matrix"]:
        lines.append(
            f"| {row['stage']} | {row['performance']} | {row['currency_2026']} | "
            f"{row['trainee_difficulty']} | {row['verdict']} |"
        )
    return "\n".join(lines) + "\n"


def write_audit_reports(
    report: Dict[str, Any],
    output_dir: str,
    public_md_path: Optional[str] = None,
) -> Tuple[str, str]:
    """Emit audit_report.json, internal audit_report.md, and optional sanitized public Markdown."""
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "audit_report.json")
    md_path = os.path.join(output_dir, "audit_report.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_build_audit_markdown(report, public_sanitized=False))

    if public_md_path:
        os.makedirs(os.path.dirname(public_md_path) or ".", exist_ok=True)
        with open(public_md_path, "w", encoding="utf-8") as f:
            f.write(_build_audit_markdown(report, public_sanitized=True))

    return json_path, md_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 07_audit_mvp.py."""
    parser = argparse.ArgumentParser(
        description="Read-only 9-dimension MVP audit, evaluation, and curriculum trade-off tool."
    )
    parser.add_argument("--db", type=str, default=DEFAULT_DB_PATH)
    parser.add_argument("--model-dir", type=str, default="outputs/model")
    parser.add_argument("--analysis-dir", type=str, default="outputs/analysis")
    parser.add_argument("--augment-input", type=str, default="outputs/augmented_reviews.jsonl")
    parser.add_argument("--output-dir", type=str, default="outputs/audit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-hard-samples", type=int, default=100)
    parser.add_argument("--low-conf-threshold", type=float, default=0.65)
    parser.add_argument("--skip-model-eval", action="store_true")
    parser.add_argument(
        "--public-md",
        type=str,
        default=None,
        help="Optional output path for sanitized public Markdown audit report.",
    )
    return parser.parse_args()


def main() -> None:
    """Run all 9 audit dimensions and write JSON/Markdown reports and hard-sample exports."""
    args = parse_args()
    conn = get_readonly_connection(args.db)
    try:
        consistency = audit_consistency(conn, args.analysis_dir)
        contradiction = audit_contradictions(conn, model_dir=args.model_dir)
        error = audit_errors(conn, args.model_dir)
        conflict = audit_conflicts(conn, model_dir=args.model_dir, seed=args.seed)
        performance, test_details = audit_performance(
            conn, args.model_dir, seed=args.seed, skip_model_eval=args.skip_model_eval
        )
        freshness = audit_freshness(conn, args.model_dir)
        value = audit_value(conn)
        efficiency = audit_efficiency(
            conn, args.db, performance.get("electra_reviews_per_sec")
        )
        learning_difficulty = audit_learning_difficulty(
            conn, performance, test_details, pipeline_dir=".", efficiency=efficiency
        )
        hard_count = export_hard_samples(
            conn,
            test_details,
            args.output_dir,
            max_samples=args.max_hard_samples,
            low_conf_threshold=args.low_conf_threshold,
        )
        real_labels = get_labeled_reviews(conn, include_stale=False)
    finally:
        conn.close()

    total_lbl = len(real_labels)
    polar_counts = [
        sum(1 for r in real_labels if r["labels"][a] == lbl)
        for a in ASPECTS
        for lbl in ("positive", "negative")
    ]
    min_polar = min(polar_counts) if polar_counts else 0
    sparse_slots = sum(
        1
        for a in ASPECTS
        for lbl in ("positive", "negative", "mixed")
        if sum(1 for r in real_labels if r["labels"][a] == lbl) < 100
    )
    readiness_tier = (
        "insufficient"
        if (total_lbl < 300 or min_polar < 15)
        else ("pilot-ready" if (total_lbl < 1000 or sparse_slots > 0) else "production-ready")
    )
    split_sizes = None
    split_ids_path = os.path.join(args.model_dir, "split_ids.json")
    if os.path.exists(split_ids_path):
        try:
            sp = load_json(split_ids_path)
            split_sizes = {k: len(sp.get(k, [])) for k in ("train", "val", "test")}
        except Exception:
            split_sizes = None
    ckpt_hash = compute_checkpoint_hash(args.model_dir) or "none"
    run_metadata = {
        "checkpoint_hash": ckpt_hash[:12] if isinstance(ckpt_hash, str) and ckpt_hash != "none" else "none",
        "split_sizes": split_sizes,
        "prio_yield_mode": efficiency.get("priority_vs_random_neg_mixed_yield", {}).get("mode", "unknown"),
        "readiness_tier": readiness_tier,
    }

    report = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "db_path": args.db,
        "model_dir": args.model_dir,
        "analysis_dir": args.analysis_dir,
        "augment_path": args.augment_input,
        "hard_samples_exported": hard_count,
        "run_metadata": run_metadata,
        "dimensions": {
            "consistency": consistency,
            "contradiction": contradiction,
            "error": error,
            "conflict": conflict,
            "performance": performance,
            "freshness": freshness,
            "value": value,
            "efficiency": efficiency,
            "learning_difficulty": learning_difficulty,
        },
    }
    json_path, md_path = write_audit_reports(
        report, args.output_dir, public_md_path=args.public_md
    )
    print(f"[Audit Done] JSON={json_path} | Markdown={md_path} | HardSamples={hard_count}")


if __name__ == "__main__":
    main()
