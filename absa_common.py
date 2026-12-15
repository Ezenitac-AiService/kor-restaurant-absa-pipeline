"""Shared constants, hardware/seed utilities, I/O, dataset, and multi-head ELECTRA model."""

# [공통 모듈] absa_common.py
# - 역할: 6개 음식점 속성(맛·양·가격·청결·분위기·친절)과 4개 감성 클래스 상수,
#         개인정보(전화번호/이메일) 마스킹, 누수 방지 데이터 분할,
#         PyTorch Dataset 및 6-Head KcELECTRA 분류기 모델을 제공합니다.

import json
import math
import os
import random
import re
import sys
import warnings
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel

PHONE_RE = re.compile(r"(?:0\d{1,2}[-.\s]?\d{3,4}[-.\s]?\d{4}|\b1[568]\d{2}[-.\s]?\d{4}\b)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


# [보안/개인정보] 한국어 전화번호(010 등)와 이메일 주소를 [PHONE], [EMAIL]로 마스킹합니다.
def mask_pii(text: str) -> str:
    """Mask Korean phone numbers and email addresses in text."""
    if not text:
        return ""
    # 전화번호를 '[PHONE]' 문자열로 가려 개인정보 노출을 막습니다.
    masked = PHONE_RE.sub("[PHONE]", text)
    # 이메일 주소를 '[EMAIL]' 문자열로 가립니다.
    masked = EMAIL_RE.sub("[EMAIL]", masked)
    return masked

ASPECTS = ["taste", "portion", "price", "cleanliness", "atmosphere", "kindness"]
ASPECT_KR = {
    "taste": "맛",
    "portion": "양",
    "price": "가격",
    "cleanliness": "청결도",
    "atmosphere": "분위기",
    "kindness": "친절도",
}

LABELS = ["not_mentioned", "positive", "negative", "mixed"]
# 문자열 라벨을 PyTorch 모델이 학습할 숫자 ID(0~3)로 변환하는 사전
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
# 모델이 예측한 숫자 ID(0~3)를 다시 사람이 읽을 수 있는 문자열로 변환하는 사전
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}

DEFAULT_ELECTRA_MODEL = "beomi/KcELECTRA-base-v2022"
DEFAULT_MAX_LEN = 128


# [재현성] Python, NumPy, PyTorch의 난수 시드를 고정해 실험 결과를 재현 가능하게 합니다.
def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # GPU가 사용 가능하면 모든 CUDA 장치의 난수 시드도 함께 고정합니다.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# [하드웨어] CUDA GPU(예: RTX 3060)가 있으면 사용하고, 없으면 CPU로 폴백합니다.
def get_compute_device() -> torch.device:
    """Return CUDA device if available and log hardware info, otherwise fall back to CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        name = torch.cuda.get_device_name(0)
        cc = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(
            f"[GPU] Using {name} (Compute Capability {cc[0]}.{cc[1]}, "
            f"{vram_gb:.1f} GB VRAM)"
        )
        return device
    print("[WARNING] CUDA GPU not detected. Falling back to CPU execution.")
    return torch.device("cpu")


# [정밀도 판정] Ampere(SM 8.0, 예: RTX 3060) 이상 GPU에서만 네이티브 bfloat16을 활성화합니다.
def supports_native_bf16(device: torch.device) -> bool:
    """Return True only on Ampere+ GPUs (Compute Capability >= 8.0) with native bf16 support."""
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 8:
        return False
    return bool(torch.cuda.is_bf16_supported())


# [입력 로더] CSV 또는 JSONL 리뷰 파일을 읽어 빈 본문과 중복을 제거해 반환합니다.
def load_reviews(
    filepath: str,
    text_col: str = "text",
    restaurant_col: str = "restaurant_name",
    id_col: str = "review_id",
) -> List[Dict[str, str]]:
    """Load collected reviews from CSV or JSONL with null/empty text filtering."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Input review file not found: {filepath} "
            f"(abs: {os.path.abspath(filepath)})"
        )

    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".jsonl":
        df = pd.read_json(filepath, lines=True)
    elif ext in {".csv", ".tsv"}:
        sep = "\t" if ext == ".tsv" else ","
        df = pd.read_csv(filepath, sep=sep)
    else:
        raise ValueError(f"Unsupported input format '{ext}'. Use .csv, .tsv, or .jsonl.")

    if text_col not in df.columns:
        raise ValueError(
            f"Required text column '{text_col}' not found in {filepath}. "
            f"Available columns: {list(df.columns)}"
        )

    initial_len = len(df)
    df = df.dropna(subset=[text_col]).copy()
    df[text_col] = df[text_col].astype(str).str.strip()
    df = df[df[text_col] != ""].reset_index(drop=True)
    dropped = initial_len - len(df)
    if dropped > 0:
        print(f"[Data] Filtered {dropped} empty/null review rows ({initial_len} -> {len(df)}).")

    records: List[Dict[str, str]] = []
    for idx, row in df.iterrows():
        rid = str(row[id_col]) if id_col in df.columns and pd.notna(row[id_col]) else f"row_{idx:05d}"
        rest = (
            str(row[restaurant_col])
            if restaurant_col in df.columns and pd.notna(row[restaurant_col])
            else "default_restaurant"
        )
        rec_out: Dict[str, Any] = {
            "review_id": rid,
            "restaurant_name": rest,
            "text": str(row[text_col]),
        }
        if "place_id" in df.columns and pd.notna(row["place_id"]):
            rec_out["place_id"] = str(row["place_id"])
        if "selection_source" in df.columns and pd.notna(row["selection_source"]):
            rec_out["selection_source"] = str(row["selection_source"])
        if "is_synthetic" in df.columns and pd.notna(row["is_synthetic"]):
            rec_out["is_synthetic"] = bool(row["is_synthetic"])
        records.append(rec_out)
    return records


# [PyTorch Dataset] 리뷰 문장을 KcELECTRA 토큰 ID와 6개 속성 정답 텐서로 변환합니다.
class LabeledABSADataset(Dataset):
    """PyTorch Dataset holding tokenized reviews and 6-aspect integer labels."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer: Any,
        max_len: int,
    ) -> None:
        self.records = records
        texts = [r["text"] for r in records]
        enc = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = {
            aspect: torch.tensor(
                [LABEL2ID[r["labels"][aspect]] for r in records], dtype=torch.long
            )
            for aspect in ASPECTS
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": {aspect: self.labels[aspect][idx] for aspect in ASPECTS},
        }


# [라벨 로더] 6속성 x 4클래스 스키마가 유효한 JSONL 레코드만 필터링해 불러옵니다.
def load_labeled_jsonl(filepath: str, min_records: int = 10) -> List[Dict[str, Any]]:
    """Load and deduplicate Stage 1 labeled JSONL records."""
    if not os.path.exists(filepath):
        print(
            f"[ERROR] Labeled dataset not found: {filepath}\n"
            "        Run 01_label_ollama.py first to generate labeled data."
        )
        sys.exit(1)

    records: List[Dict[str, Any]] = []
    seen_texts = set()
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            text = str(rec.get("text", "")).strip()
            labels = rec.get("labels", {})
            if not text or text in seen_texts:
                continue
            if not all(aspect in labels and labels[aspect] in LABEL2ID for aspect in ASPECTS):
                continue
            seen_texts.add(text)
            records.append(rec)

    if len(records) < min_records:
        print(
            f"[ERROR] Insufficient valid labeled records ({len(records)}). "
            f"Need at least {min_records} records."
        )
        sys.exit(1)
    return records


def _build_rare_stratify_keys(records: List[Dict[str, Any]]) -> List[str]:
    """Build per-record stratification keys using the rarest non-not_mentioned aspect-label."""
    pair_counts: Counter = Counter()
    for r in records:
        lbls = r.get("labels", {})
        for a in ASPECTS:
            val = lbls.get(a, "not_mentioned")
            if val != "not_mentioned":
                pair_counts[(a, val)] += 1

    raw_keys: List[str] = []
    for r in records:
        lbls = r.get("labels", {})
        candidates = [
            (pair_counts[(a, lbls.get(a, "not_mentioned"))], a, lbls.get(a, "not_mentioned"))
            for a in ASPECTS
            if lbls.get(a, "not_mentioned") != "not_mentioned"
        ]
        if not candidates:
            raw_keys.append("all_not_mentioned")
        else:
            candidates.sort(key=lambda x: (x[0], ASPECTS.index(x[1])))
            raw_keys.append(f"{candidates[0][1]}:{candidates[0][2]}")

    key_counts = Counter(raw_keys)
    return [k if key_counts[k] >= 4 else "_rare_fallback" for k in raw_keys]


def _safe_stratified_split(
    items: List[Any],
    keys: List[str],
    test_size: float,
    seed: int,
) -> Tuple[List[Any], List[Any]]:
    """Run stratified train_test_split when strata satisfy scikit-learn bounds, else unstratified."""
    counts = Counter(keys)
    if len(counts) >= 2 and min(counts.values()) < 2:
        largest_key = counts.most_common(1)[0][0]
        keys = [k if counts[k] >= 2 else largest_key for k in keys]
        counts = Counter(keys)
    n_test = int(math.ceil(len(items) * test_size))
    if (
        len(counts) >= 2
        and min(counts.values()) >= 2
        and n_test >= len(counts)
        and (len(items) - n_test) >= len(counts)
    ):
        return train_test_split(items, test_size=test_size, random_state=seed, stratify=keys)
    return train_test_split(items, test_size=test_size, random_state=seed)


# [대표성 편향 방지 & 층화 분할] 합성(is_synthetic) 및 우선선별 샘플은 오직 Train에만 넣고 Val/Test는 순수 무작위 실데이터를 희소 클래스 층화 분할합니다.
def split_train_val_test_safe(
    records: List[Dict[str, Any]],
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split records so validation and test contain ONLY unbiased random real reviews.

    Records with ``is_synthetic=True`` or ``selection_source != 'random'``
    (e.g., ``'prioritized'`` or ``'unselected'``) are assigned strictly to the
    training split to prevent test-set representativeness bias.
    Uses rare-class-preserving stratification on ``unbiased_real`` with safe fallback.
    """
    # 1) 합성 데이터(is_synthetic)와 비무작위 데이터(prioritized/unselected)는 검증/테스트셋에서 제외합니다.
    unbiased_real = [
        r
        for r in records
        if not bool(r.get("is_synthetic", False))
        and r.get("selection_source", "random") == "random"
    ]
    train_only = [
        r
        for r in records
        if bool(r.get("is_synthetic", False))
        or r.get("selection_source", "random") != "random"
    ]

    if len(unbiased_real) >= 10:
        strat_keys = _build_rare_stratify_keys(unbiased_real)
        paired = list(zip(unbiased_real, strat_keys))
        # 2) 순수 실데이터를 희소 클래스 보존형 층화 키로 70% 학습(train) / 30% 임시(val+test)로 나눕니다.
        train_pairs, temp_pairs = _safe_stratified_split(paired, strat_keys, 0.3, seed)
        temp_recs_raw = [p[0] for p in temp_pairs]
        temp_keys = [p[1] for p in temp_pairs]
        # 3) 임시 30%를 절반씩 나누어 최종 Val 15% / Test 15%를 만듭니다.
        val_recs, test_recs = _safe_stratified_split(temp_recs_raw, temp_keys, 0.5, seed)
        train_base = [p[0] for p in train_pairs]
    else:
        # 무작위 실데이터가 10건 미만인 폴백에서도 합성 데이터는 절대 Val/Test에 넣지 않습니다.
        real_records = [r for r in records if not bool(r.get("is_synthetic", False))]
        synthetic_train_only = [r for r in records if bool(r.get("is_synthetic", False))]
        if len(real_records) < 3:
            raise ValueError(
                f"실데이터가 3건 미만이어서 분할할 수 없습니다 (현재 {len(real_records)}건)."
            )
        print(
            f"[WARNING] Only {len(unbiased_real)} unbiased 'random' records (< 10); "
            "falling back to splitting non-synthetic records (synthetic rows remain train-only)."
        )
        train_base, temp_recs = train_test_split(
            real_records, test_size=0.3, random_state=seed
        )
        val_recs, test_recs = train_test_split(
            temp_recs, test_size=0.5, random_state=seed
        )
        train_only = synthetic_train_only

    train_recs = list(train_base) + train_only
    rng = random.Random(seed)
    rng.shuffle(train_recs)
    return train_recs, val_recs, test_recs


# [불균형 보정] 속성별 클래스 빈도의 역수로 가중치를 계산하되 폭주를 막기 위해 max_weight(5.0)로 제한합니다.
def compute_aspect_class_weights(
    records: List[Dict[str, Any]],
    max_weight: float = 5.0,
) -> Dict[str, torch.Tensor]:
    """Compute clamped inverse-frequency class weights per aspect for imbalanced data."""
    total = len(records)
    num_classes = len(LABELS)
    weights: Dict[str, torch.Tensor] = {}

    for aspect in ASPECTS:
        counts = [0] * num_classes
        for rec in records:
            counts[LABEL2ID[rec["labels"][aspect]]] += 1
        aspect_w = []
        for cnt in counts:
            if cnt <= 0:
                aspect_w.append(1.0)
            else:
                raw_w = total / (num_classes * cnt)
                aspect_w.append(float(min(max_weight, max(1.0, raw_w))))
        weights[aspect] = torch.tensor(aspect_w, dtype=torch.float32)

    return weights


# [핵심 모델] 1개의 KcELECTRA 인코더 위에 6개 속성별 독립 분류 헤드(Linear)를 얹은 Multi-Head 구조입니다.
class MultiHeadElectraClassifier(nn.Module):
    """Single-pass multi-head 4-class classifier over a shared Korean ELECTRA encoder."""

    def __init__(
        self,
        model_name: str = DEFAULT_ELECTRA_MODEL,
        aspects: Optional[List[str]] = None,
        num_classes: int = len(LABELS),
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.aspects = aspects or list(ASPECTS)
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout_rate)
        self.heads = nn.ModuleDict(
            {aspect: nn.Linear(hidden_size, num_classes) for aspect in self.aspects}
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])
        return {aspect: head(cls_repr) for aspect, head in self.heads.items()}


# [상관계수 지표] 다중 클래스 매튜 상관계수(MCC)를 계산하며 분산 0 경고를 억제하고 0.0으로 안전 폴백합니다.
def safe_matthews_corrcoef(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute multi-class MCC with RuntimeWarning suppression and 0.0 zero-variance fallback."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.size == 0:
        return 0.0
    if len(np.unique(yt)) == 1 and np.array_equal(yt, yp):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        val = float(matthews_corrcoef(yt, yp))
    return 0.0 if math.isnan(val) else val


# [평가] 검증/테스트셋에서 속성별 정확도, Macro-F1, MCC, 손실값을 계산합니다.
def evaluate_model(
    model: MultiHeadElectraClassifier,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    criteria: Optional[Dict[str, nn.Module]] = None,
) -> Tuple[float, Dict[str, Any], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Evaluate multi-head model and return loss, per-aspect metrics, y_true, y_pred."""
    model.eval()
    default_criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    y_true: Dict[str, List[int]] = {a: [] for a in ASPECTS}
    y_pred: Dict[str, List[int]] = {a: [] for a in ASPECTS}

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda" and use_bf16),
            ):
                logits = model(input_ids, attention_mask)
                loss = sum(
                    (criteria[a] if criteria else default_criterion)(
                        logits[a], batch["labels"][a].to(device)
                    )
                    for a in ASPECTS
                ) / len(ASPECTS)
            total_loss += loss.item() * input_ids.size(0)

            for a in ASPECTS:
                preds = torch.argmax(logits[a], dim=-1).cpu().tolist()
                trues = batch["labels"][a].cpu().tolist()
                y_pred[a].extend(preds)
                y_true[a].extend(trues)

    avg_loss = total_loss / len(loader.dataset)
    metrics: Dict[str, Any] = {"loss": avg_loss, "aspects": {}}
    f1_list = []
    acc_list = []
    bal_acc_list = []
    mcc_list = []

    y_true_np = {a: np.array(y_true[a]) for a in ASPECTS}
    y_pred_np = {a: np.array(y_pred[a]) for a in ASPECTS}

    for a in ASPECTS:
        acc = float(accuracy_score(y_true_np[a], y_pred_np[a]))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
            bal_acc = float(balanced_accuracy_score(y_true_np[a], y_pred_np[a]))
        macro_f1 = float(
            f1_score(
                y_true_np[a],
                y_pred_np[a],
                labels=list(range(len(LABELS))),
                average="macro",
                zero_division=0,
            )
        )
        mcc = safe_matthews_corrcoef(y_true_np[a], y_pred_np[a])
        report = classification_report(
            y_true_np[a],
            y_pred_np[a],
            labels=list(range(len(LABELS))),
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        )
        per_class = {
            cls_name: {
                "precision": float(report[cls_name]["precision"]),
                "recall": float(report[cls_name]["recall"]),
                "f1": float(report[cls_name]["f1-score"]),
                "support": int(report[cls_name]["support"]),
            }
            for cls_name in LABELS
        }
        metrics["aspects"][a] = {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "mcc": mcc,
            "per_class": per_class,
            "classification_report": report,
        }
        f1_list.append(macro_f1)
        acc_list.append(acc)
        bal_acc_list.append(bal_acc)
        mcc_list.append(mcc)

    metrics["mean_accuracy"] = float(np.mean(acc_list))
    metrics["mean_balanced_accuracy"] = float(np.mean(bal_acc_list))
    metrics["mean_macro_f1"] = float(np.mean(f1_list))
    metrics["mean_mcc"] = float(np.mean(mcc_list))
    return avg_loss, metrics, y_true_np, y_pred_np


# [유틸] 딕셔너리 데이터를 UTF-8 JSON 파일로 저장합니다 (인자 순서: path, data).
def save_json(path: str, data: Any) -> None:
    """Write JSON data to disk with UTF-8 encoding."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# [유틸] UTF-8 JSON 파일을 읽어 파이썬 객체로 반환합니다.
def load_json(path: str) -> Any:
    """Read UTF-8 JSON data from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
