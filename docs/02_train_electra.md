[← README로 돌아가기](../README.md) | [소스 코드 보기: `02_train_electra.py`](../02_train_electra.py)

# 2단계: KcELECTRA 파인튜닝 (`02_train_electra.py`)

## 1. 학습 목표
- 교사 LLM 라벨로 **학생(Student) 인코더** `beomi/KcELECTRA-base-v2022`를 지식 증류(파인튜닝)하여 추론 속도를 수백 배 높이는 이유를 이해합니다.
- **데이터 누수 방지 분할(`split_train_val_test_safe`)**: 합성 데이터(`is_synthetic=True`)나 우선순위 편향 샘플이 검증·테스트셋에 절대 섞이지 않도록 격리하는 원칙을 배웁니다.
- `bfloat16` AMP, 속성별 역빈도 클래스 가중치(`--class-weights`, `max=5.0`), Early Stopping 및 테스트셋 오답 분석을 익힙니다.

## 2. 동작 흐름 (Mermaid)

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

## 3. MVP 실측 결과 (1,652건 실데이터 + 599건 합성 증강)
- **Test 평균 정확도**: `95.03%` | **4클래스 Macro-F1**: `0.6717` (`kindness` 0.9301, `atmosphere` 0.8807)
- **학습 팁**: 합성 증강(`--augment-input`)과 `--class-weights`를 함께 쓰면 소수 클래스가 이중 부스트될 수 있으므로 경고가 출력됩니다.

## 4. 주요 실행 예시
```bash
# 실데이터만 사용해 학습
uv run 02_train_electra.py --db data/absa.db --epochs 10 --class-weights

# 학습 전용 합성 증강 데이터 결합 학습
uv run 02_train_electra.py --db data/absa.db --augment-input outputs/augmented_reviews.jsonl --epochs 10 --class-weights
```

---
이전 단계: [1단계 (`01_label_ollama.md`)](01_label_ollama.md) | 다음 단계: [3단계: 버전·증분 추론 및 리포트 (`03_analyze_reviews.md`)](03_analyze_reviews.md)
