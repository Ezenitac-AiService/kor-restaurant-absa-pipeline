[← README로 돌아가기](../README.md) | [소스 코드 보기: `absa_common.py`](../absa_common.py)

# 공통 모듈 및 6-Head 모델 (`absa_common.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)
여러 파이프라인 스크립트(`00`~`07`)가 각자 따로 속성 이름(`taste`, `portion`...)이나 라벨 이름(`positive`, `negative`...)을 정의하면 오타 하나만으로 학습과 추론이 어긋납니다.
`absa_common.py`는 프로젝트 전체가 공유하는 **단일 기준(공통 상수 · 개인정보 마스킹 · 데이터 분할 · PyTorch 모델 정의)**을 한곳에 모아둔 핵심 기반 파일입니다.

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
| `split_train_val_test_safe()` | 함수 | `is_synthetic=True` 또는 `selection_source="prioritized"` 데이터는 **무조건 Train에만** 넣고 Val/Test는 순수 실데이터만 사용 |
| `compute_aspect_class_weights()` | 함수 | 빈도가 적은 클래스(`negative`, `mixed`)의 손실 비중을 높이되, 폭주를 막기 위해 최대 `5.0`으로 제한(clamp) |
| `MultiHeadElectraClassifier` | 클래스 | `beomi/KcELECTRA-base-v2022` 인코더 1개 위에 `nn.ModuleDict`로 6개 선형 헤드를 얹어 한 번에 6속성을 동시 분류 |

---

## 4. 단계별 완성 과정 (어떻게 만들어졌을까?)

1. **1단계: 공통 상수와 안전장치 만들기**
   - `ASPECTS`, `LABELS`, `LABEL2ID`를 먼저 고정해 모든 스크립트가 같은 숫자 매핑(`0~3`)을 쓰도록 합니다.
   - `set_seed(42)`로 실험 재현성을 확보하고, `mask_pii()`로 원문 저장 전 개인정보를 가립니다.
2. **2단계: 데이터 누수(Leakage) 막기**
   - 단순 `train_test_split()`을 쓰면 합성 리뷰나 우선순위 편향 리뷰가 검증/테스트셋에 섞여 점수가 가짜로 높아집니다.
   - `split_train_val_test_safe()`는 먼저 `unbiased_real`과 `train_only`를 분리한 뒤, `unbiased_real`만 70/15/15로 나눕니다.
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
