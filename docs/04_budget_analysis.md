[← README로 돌아가기](../README.md) | [소스 코드 보기: `04_budget_analysis.py`](../04_budget_analysis.py)

# 4단계: 라벨링 예산 진단 및 학습 곡선 (`04_budget_analysis.py`)

## 1. 학습 목표
- 라벨링 데이터가 "너무 적을 때(과소적합)"와 "너무 많을 때(수집/라벨링 시간 낭비)" 사이의 최적 규모를 데이터 기반으로 판단하는 방법을 배웁니다.
- 6속성 × 4클래스(24개 슬롯) 분포표, **Readiness Tier**(`insufficient` / `pilot-ready` / `production-ready`), RTX 3060 소요 시간 예측, 점진적 학습 곡선(`25%→50%→75%→100%`)을 해석합니다.

## 2. 동작 흐름 (Mermaid)

```mermaid
flowchart TD
    DB[("data/absa.db (review_labels, is_stale=0)")] --> M{"실행 모드 (--mode)"}
    M -- "diagnose / both" --> D["6x4 슬롯 빈도표 + 부족 슬롯(<min-per-class) + 소요시간 예측"]
    M -- "learning-curve / both" --> LC["고정 Val/Test 분할 후 Pool 25%->50%->75%->100% 학습"]
    D --> R1["outputs/budget/sufficiency_report.json"]
    LC --> R2["outputs/budget/learning_curve.json & .csv"]
    LC --> REC{"마지막 구간 F1 상승폭"}
    REC -- ">= +0.02" --> C1["continue_labeling"]
    REC -- "< +0.02" --> C2["diminishing_returns"]
```

## 3. 주요 실행 예시
```bash
# 데이터 분포 및 준비 등급(Readiness Tier) 진단
uv run 04_budget_analysis.py --db data/absa.db --mode diagnose --min-per-class 100

# 분포 진단 + 점진적 학습 곡선(Learning Curve) 실행
uv run 04_budget_analysis.py --db data/absa.db --mode both --class-weights
```

---
이전 단계: [3단계 (`03_analyze_reviews.md`)](03_analyze_reviews.md) | 다음 단계: [5단계: 60:40 우선 선별 및 합성 증강 (`05_prioritize_and_augment.md`)](05_prioritize_and_augment.md)
