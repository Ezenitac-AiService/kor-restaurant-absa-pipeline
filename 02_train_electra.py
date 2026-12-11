"""Stage 2: Fine-tune and evaluate MultiHeadElectraClassifier on RTX 3060 CUDA."""
# ============================================================================
# [2단계: 모델 파인튜닝] 02_train_electra.py
# - 역할: 교사(LLM)가 만든 실버 라벨로 경량 한국어 인코더(KcELECTRA)를 학습합니다.
# - 핵심 포인트: 실데이터만으로 Val/Test를 구성해 데이터 누수를 막고,
#                bfloat16 AMP, 클래스 가중치, 조기 종료(Early Stopping)를 적용합니다.
# ============================================================================

import argparse
import os

import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from absa_common import (
    ASPECTS,
    DEFAULT_ELECTRA_MODEL,
    DEFAULT_MAX_LEN,
    ID2LABEL,
    LABEL2ID,
    LabeledABSADataset,
    MultiHeadElectraClassifier,
    compute_aspect_class_weights,
    evaluate_model,
    get_compute_device,
    load_labeled_jsonl,
    save_json,
    set_seed,
    split_train_val_test_safe,
)
from absa_db import DEFAULT_DB_PATH, get_connection, get_labeled_reviews, init_db


# [CLI 파서] 학습 하이퍼파라미터(--db, --augment-input, --epochs, --class-weights)를 파싱합니다.
def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 02_train_electra.py."""
    parser = argparse.ArgumentParser(
        description="Stage 2: Fine-tune multi-head KcELECTRA on labeled restaurant reviews."
    )
    parser.add_argument("--db", type=str, default=DEFAULT_DB_PATH, help="SQLite database path")
    parser.add_argument("--augment-input", type=str, default=None, help="Optional train-only synthetic JSONL")
    parser.add_argument("--output-dir", type=str, default="outputs/model")
    parser.add_argument("--model-name", type=str, default=DEFAULT_ELECTRA_MODEL)
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-errors", type=int, default=5)
    parser.add_argument("--class-weights", action="store_true")
    parser.add_argument("--max-class-weight", type=float, default=5.0)
    return parser.parse_args()


# [진입점] 실데이터(is_stale=0) + 선택적 학습 전용 합성 데이터로 6-Head KcELECTRA를 파인튜닝합니다.
def main() -> None:
    """Train, checkpoint, and evaluate the multi-head ELECTRA ABSA classifier."""
    args = parse_args()
    set_seed(args.seed)
    device = get_compute_device()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        print(f"[GPU] AMP bfloat16 enabled: {use_bf16}")

    init_db(args.db)
    conn = get_connection(args.db)
    try:
        records = get_labeled_reviews(conn, include_stale=False)
    finally:
        conn.close()
    if len(records) < 10:
        raise ValueError(f"Expected at least 10 non-stale labeled records in {args.db}, got {len(records)}.")
    if args.augment_input and os.path.exists(args.augment_input):
        aug_recs = load_labeled_jsonl(args.augment_input, min_records=0)
        for r in aug_recs:
            r["is_synthetic"] = True
        records.extend(aug_recs)
        print(f"[Augment] Loaded {len(aug_recs)} train-only synthetic records from {args.augment_input}")
    train_recs, val_recs, test_recs = split_train_val_test_safe(records, seed=args.seed)
    has_synthetic = any(bool(r.get("is_synthetic", False)) for r in train_recs)
    print(
        f"[Split] Train: {len(train_recs)}, Val: {len(val_recs)} (real-only), "
        f"Test: {len(test_recs)} (real-only, leakage-free)"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_ds = LabeledABSADataset(train_recs, tokenizer, args.max_len)
    val_ds = LabeledABSADataset(val_recs, tokenizer, args.max_len)
    test_ds = LabeledABSADataset(test_recs, tokenizer, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = MultiHeadElectraClassifier(model_name=args.model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)

    if args.class_weights:
        if has_synthetic:
            print(
                "[WARNING] --class-weights is enabled together with synthetic (is_synthetic=True) "
                "records; this may double-boost minority classes."
            )
        aspect_weights = compute_aspect_class_weights(
            train_recs, max_weight=args.max_class_weight
        )
        criteria = {
            a: nn.CrossEntropyLoss(weight=aspect_weights[a].to(device))
            for a in ASPECTS
        }
        print(f"[Train] Enabled clamped inverse-frequency class weights (max={args.max_class_weight}).")
    else:
        criteria = {a: nn.CrossEntropyLoss() for a in ASPECTS}

    os.makedirs(args.output_dir, exist_ok=True)
    weights_path = os.path.join(args.output_dir, "best_electra_absa.pt")
    config_path = os.path.join(args.output_dir, "model_config.json")
    report_path = os.path.join(args.output_dir, "eval_report.json")

    best_val_f1 = -1.0
    patience_counter = 0
    patience = 3

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda" and use_bf16),
            ):
                logits = model(input_ids, attention_mask)
                loss = sum(
                    criteria[a](logits[a], batch["labels"][a].to(device))
                    for a in ASPECTS
                ) / len(ASPECTS)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item() * input_ids.size(0)

        train_loss = running_loss / len(train_ds)
        val_loss, val_metrics, _, _ = evaluate_model(
            model, val_loader, device, use_bf16, criteria=criteria
        )
        val_f1 = val_metrics["mean_macro_f1"]
        print(
            f"[Epoch {epoch}] train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_macro_f1={val_f1:.4f} "
            f"val_acc={val_metrics['mean_accuracy']:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            torch.save(model.state_dict(), weights_path)
            print(f"  -> Saved best weights to {weights_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[EarlyStopping] Stopped at epoch {epoch}.")
                break

    save_json(
        config_path,
        {
            "model_name": args.model_name,
            "max_len": args.max_len,
            "batch_size": args.batch_size,
            "aspects": ASPECTS,
            "label2id": LABEL2ID,
            "class_weights": args.class_weights,
            "weights_file": "best_electra_absa.pt",
        },
    )

    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    test_loss, test_metrics, y_true_np, y_pred_np = evaluate_model(
        model, test_loader, device, use_bf16, criteria=criteria
    )
    save_json(report_path, test_metrics)

    print(
        f"\n[Test Eval] Loss={test_loss:.4f} | "
        f"Mean Acc={test_metrics['mean_accuracy']*100:.2f}% | "
        f"Mean Macro-F1={test_metrics['mean_macro_f1']:.4f}"
    )
    for a in ASPECTS:
        am = test_metrics["aspects"][a]
        print(f"  - {a:12s}: acc={am['accuracy']*100:.2f}%, macro_f1={am['macro_f1']:.4f}")

    print(f"\n[Error Analysis] Sample misclassified test reviews (up to {args.num_errors}):")
    shown = 0
    for idx, rec in enumerate(test_recs):
        diffs = [
            f"{a}(true={ID2LABEL[int(y_true_np[a][idx])]}, pred={ID2LABEL[int(y_pred_np[a][idx])]})"
            for a in ASPECTS
            if y_true_np[a][idx] != y_pred_np[a][idx]
        ]
        if diffs:
            print(f"- {rec['text'][:80]}...")
            print(f"  Mismatches: {', '.join(diffs)}")
            shown += 1
            if shown >= args.num_errors:
                break


if __name__ == "__main__":
    main()
