[← README로 돌아가기](../README.md) | [소스 코드 보기: `02_train_electra.py`](../02_train_electra.py)

# 2단계: KcELECTRA 파인튜닝 (`02_train_electra.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)
1단계의 Gemma 4 12B 모델은 똑똑하지만 리뷰 1건당 약 2초가 걸려, 5,800건을 분석하려면 3시간 넘게 필요합니다.
반면 경량 인코더(**KcELECTRA-base-v2022**)를 1단계 실버 라벨로 파인튜닝(지식 증류)하면 **초당 395건 이상**(약 791배 빠름!)으로 수천 건을 몇 초 만에 분석할 수 있습니다.

---

## 2. 파일의 기본 뼈대와 흐름 (Mermaid)

```text
02_train_electra.py
├── [1] parse_args(): --db, --augment-input, --epochs, --class-weights 등 CLI 인자
└── [2] main():
    ├── DB에서 is_stale=0 실데이터 로드 + 선택적 --augment-input 결합
    ├── split_train_val_test_safe() -> Val/Test는 순수 실데이터만 유지
    ├── 6개 속성별 CrossEntropyLoss (+ 선택적 역빈도 클래스 가중치)
    ├── bfloat16 AMP 학습 루프 + Val Macro-F1 기준 최적 가중치 저장 + EarlyStopping
    └── 홀드아웃 Test셋 최종 평가 및 오답 샘플 출력
```

```mermaid
flowchart LR
    DB[("data/absa.db (is_stale=0)")] --> S["split_train_val_test_safe(seed=42)"]
    AUG["augmented_reviews.jsonl (선택)"] --> TR["Train Split"]
    S --> TR
    S --> VA["Val Split (Real Only)"]
    S --> TE["Test Split (Real Only)"]
    TR --> M["MultiHeadElectraClassifier (6-Head)"]
    VA --> ES["Val Macro-F1 체크포인트 & EarlyStopping"]
    M --> ES
    ES --> CKPT["outputs/model/best_electra_absa.pt"]
    CKPT --> EVAL["Test Eval & 오답 분석"]
    TE --> EVAL
```

---

## 3. 핵심 구성요소 상세 해설

| 요소 | 역할 | 훈련생 포인트 |
|------|------|---------------|
| `get_labeled_reviews(include_stale=False)` | DB 조회 | 본문이 수정되어 무효화된 `is_stale=1` 라벨은 자동으로 학습에서 제외 |
| `--augment-input` | 합성 증강 결합 | `is_synthetic=True`로 표시되므로 `Val`/`Test`에는 절대 들어가지 않음 |
| `--class-weights` | 불균형 보정 | 소수 클래스(`negative`, `mixed`) 손실에 최대 `5.0`배 가중치 부여 |
| `EarlyStopping (patience=3)` | 과적합 방지 | `val_macro_f1`이 3에폭 연속 개선되지 않으면 학습을 조기 종료 |

---

## 4. 단계별 완성 과정

1. **1단계: 누수 없는 데이터 분할**
   - `Val`과 `Test`는 오직 실데이터만 사용해야 모델의 진짜 일반화 성능을 믿을 수 있습니다.
2. **2단계: 6-Head 손실 합산 학습**
   - 매 배치마다 6개 속성의 `CrossEntropyLoss`를 각각 구해 평균(`loss = sum(...) / 6`)내어 역전파합니다.
   - RTX 3060(Ampere, Compute Capability 8.6)에서는 `torch.bfloat16` AMP로 속도와 메모리를 절약합니다.
3. **3단계: 최적 체크포인트 저장 및 오답 분석**
   - `outputs/model/best_electra_absa.pt`와 `model_config.json`, `split_ids.json`, `eval_report.json`을 저장하고, 마지막에 테스트셋 오답 예시 5건을 출력합니다.

---

## 5. 실행 예시
```bash
# 기본 학습
uv run 02_train_electra.py --db data/absa.db --epochs 10 --class-weights

# 합성 증강 데이터 포함 학습
uv run 02_train_electra.py --db data/absa.db --augment-input outputs/augmented_reviews.jsonl --epochs 10 --class-weights
```

---

## 6. 자주 하는 실수 & FAQ
- **Q. `CUDA out of memory`가 발생합니다.**
  - 직전 `ollama` 모델이 VRAM을 점유하고 있을 수 있습니다. `nvidia-smi`로 확인하거나 `ollama stop gemma4:12b-it-qat` 실행 후 다시 시도하세요.

---
이전: [1단계 (`01_label_ollama.md`)](01_label_ollama.md) | 다음: [3단계: 버전·증분 추론 및 리포트 (`03_analyze_reviews.md`)](03_analyze_reviews.md)
