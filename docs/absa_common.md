[← README로 돌아가기](../README.md) | [소스 코드 보기: `absa_common.py`](../absa_common.py)

# 공통 모듈 및 Multi-Head 모델 (`absa_common.py`)

## 1. 학습 목표
- 파이프라인 전체가 공유하는 **6속성 × 4클래스 상수(`ASPECTS`, `LABELS`)**, 한국어 개인정보 마스킹(`mask_pii`), GPU/시드 설정(`get_compute_device`, `set_seed`)의 일관된 관리 방식을 이해합니다.
- `MultiHeadElectraClassifier`: 단일 `KcELECTRA` 인코더 백본 위에 6개의 독립 선형 분류 헤드(`nn.ModuleDict`)를 얹어 한 번의 순전파로 6개 속성을 동시에 예측하는 구조를 배웁니다.
- `split_train_val_test_safe()`: `is_synthetic=True` 또는 `selection_source="prioritized"` 데이터를 검증/테스트셋에서 원천 차단하는 누수 방지 분할을 익힙니다.

## 2. 클래스 및 컴포넌트 구조 (Mermaid)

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
    class Helpers {
        +mask_pii(text) str
        +split_train_val_test_safe(records, seed) Tuple
        +compute_aspect_class_weights(records) Dict
        +evaluate_model(model, loader, device) Tuple
    }
    LabeledABSADataset --> MultiHeadElectraClassifier : "배치 텐서 입력"
    Helpers --> LabeledABSADataset : "누수 없는 분할 제공"
```

---
다음: [SQLite WAL 저장소 설계 (`absa_db.md`)](absa_db.md)
