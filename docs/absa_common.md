[← README로 돌아가기](../README.md) | [소스 코드 보기: `absa_common.py`](../absa_common.py)

# 공통 모듈 및 6-Head 모델 (`absa_common.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)

여러 파이프라인 스크립트(`00`~`07`)가 각자 따로 속성 이름(`taste`, `portion`...)이나 라벨 이름(`positive`, `negative`...)을 정의하면 오타 하나만으로 학습과 추론이 어긋납니다.
`absa_common.py`는 프로젝트 전체가 공유하는 **단일 기준**(공통 상수 · 개인정보 마스킹 · 데이터 분할 · PyTorch 모델 정의)을 한곳에 모아둔 핵심 기반 파일입니다.

- **선수 개념**: Python 딕셔너리/리스트, 정규표현식 기초, PyTorch `Dataset` 및 `nn.Module` 기본 구조

---

## 2. 파일의 기본 뼈대 (전체 구조)

```text
absa_common.py
├── [1] 상수 정의: ASPECTS(6개), LABELS(4개), LABEL2ID / ID2LABEL
├── [2] 보안/유틸: mask_pii(), set_seed(), get_compute_device(), save_json(), load_json()
├── [3] 데이터 로더 & 분할: load_reviews(), load_labeled_jsonl(), split_train_val_test_safe()
├── [4] PyTorch Dataset & 가중치: LabeledABSADataset, compute_aspect_class_weights()
└── [5] 모델 & 평가: MultiHeadElectraClassifier, evaluate_model()
```

```mermaid
classDiagram
    class MultiHeadElectraClassifier {
        +AutoModel encoder
        +Dropout dropout
        +ModuleDict heads
        +forward(input_ids, attention_mask) Dict
    }
    class LabeledABSADataset {
        +List records
        +AutoTokenizer tokenizer
        +int max_len
        +__getitem__(idx) Dict
    }
    class DataPipelineHelpers {
        +mask_pii(text) str
        +split_train_val_test_safe(records, seed) Tuple
        +compute_aspect_class_weights(records) Dict
        +evaluate_model(model, loader, device) Tuple
    }
    DataPipelineHelpers --> LabeledABSADataset : "누수 없는 Train/Val/Test 제공"
    LabeledABSADataset --> MultiHeadElectraClassifier : "토큰 텐서 + 6속성 정답 입력"
```

---

## 3. 핵심 구성요소 상세 해설

| 이름 | 종류 | 역할 및 훈련생이 꼭 알아야 할 이유 |
|------|------|----------------------------------|
| `ASPECTS` / `LABELS` | 상수 | `taste, portion, price, cleanliness, atmosphere, kindness` × `not_mentioned, positive, negative, mixed` |
| `mask_pii(text)` | 함수 | 한국어 전화번호(`010-...`)와 이메일을 `[PHONE]`, `[EMAIL]`로 치환해 개인정보 유출 방지 |
| `split_train_val_test_safe()` | 함수 | `is_synthetic=True` 또는 `selection_source != "random"`(`"prioritized"`, `"unselected"`)은 **Train에만** 넣고, `Val`/`Test`는 순수 무작위 실데이터를 희소 클래스 보존형 층화 분할(`stratify`, 소규모 안전 폴백 포함) |
| `supports_native_bf16()` | 함수 | `compute_capability >= 8.0` (Ampere 이상, 예: RTX 3060)에서만 네이티브 `bfloat16` AMP를 허용해 구형 GPU 에뮬레이션 오작동 방지 |
| `evaluate_model()` | 함수 | `labels=[0, 1, 2, 3]` 고정 4클래스 `Macro-F1`과 `Balanced Accuracy`(`balanced_accuracy_score`)를 함께 산출 |
| `compute_aspect_class_weights()` | 함수 | 빈도가 적은 클래스(`negative`, `mixed`)의 손실 비중을 높이되, 폭주를 막기 위해 최대 `5.0`으로 제한(clamp) |
| `MultiHeadElectraClassifier` | 클래스 | `beomi/KcELECTRA-base-v2022` 인코더 1개 위에 `nn.ModuleDict`로 6개 선형 헤드를 얹어 한 번에 6속성을 동시 분류 |

---

## 4. 단계별 완성 과정 (어떻게 만들어졌을까?)

1. **1단계: 공통 상수와 안전장치 만들기**
   - `ASPECTS`, `LABELS`, `LABEL2ID`를 먼저 고정해 모든 스크립트가 같은 숫자 매핑(`0~3`)을 쓰도록 합니다.
   - `set_seed(42)`로 실험 재현성을 확보하고, `mask_pii()`로 원문 저장 전 개인정보를 가립니다.
2. **2단계: 테스트셋 대표성 편향 방지 & 희소 클래스 층화 분할**
   - 단순 `train_test_split()`을 쓰면 합성 리뷰나 불만 단서로 우선선별된 리뷰(`prioritized`)가 검증/테스트셋에 섞여 **대표성 편향**(Representativeness Bias)을 일으킵니다.
   - `split_train_val_test_safe()`는 먼저 `unbiased_real`(`random` 실데이터만)과 `train_only`를 분리한 뒤, `unbiased_real`만 희소 `(속성, 라벨)` 키 기반 층화 분할(`min_count >= 4` 병합 및 소규모 비층화 폴백)로 70/15/15로 나눕니다.
   - 만약 `random` 실데이터가 `10건` 미만이면 전체 레코드 폴백으로 전환하면서 `[WARNING]`을 출력해 `prioritized`/`unselected`/합성 데이터가 평가셋에 섞일 수 있음을 알립니다. (또한 반복 배치 시 선행 우선선별에 의한 잔여 풀 편향 한계가 있으므로 대규모 평가 시 초기 평가셋 사전 고정을 권장합니다.)
3. **3단계: Multi-Head 모델 얹기**
   - 속성마다 BERT 모델을 6개 학습하면 VRAM과 시간이 6배로 듭니다.
   - 대신 인코더의 `[CLS]` 벡터(768차원) 1개를 뽑아 6개의 `nn.Linear(768, 4)` 헤드에 동시에 통과시킵니다.

---

## 5. 코드 핵심 읽기 & 동작 확인

```python
# MultiHeadElectraClassifier.forward() 핵심 아이디어
outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
cls_hidden = self.dropout(outputs.last_hidden_state[:, 0, :])  # 문장 전체 요약 벡터([CLS])
return {aspect: self.heads[aspect](cls_hidden) for aspect in ASPECTS}  # 6개 속성 동시 예측
```

```bash
# 파이썬 문법 및 import 정상 확인
uv run python -c "import absa_common as c; print(c.ASPECTS, c.LABELS)"
```

---

## 6. 자주 하는 실수 & FAQ

- **Q. `save_json(data, path)` 순서로 호출했더니 `TypeError`가 납니다.**
  - `save_json(path, data)` 순서입니다! 경로가 첫 번째 인자입니다.
- **Q. 왜 `KcELECTRA`를 쓰나요?**
  - 네이버 리뷰에는 구어체, 줄임말, 오탈자, 이모지가 많아 댓글·구어체 코퍼스로 사전학습된 `KcELECTRA`가 일반 뉴스 코퍼스 기반 모델보다 유리합니다.

---
다음 교안: [SQLite WAL 저장소 설계 (`absa_db.md`)](absa_db.md)
