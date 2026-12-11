[← README로 돌아가기](../README.md) | [소스 코드 보기: `04_budget_analysis.py`](../04_budget_analysis.py)

# 4단계: 라벨링 예산 진단 및 학습 곡선 (`04_budget_analysis.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)
머신러닝 실무에서 가장 흔한 고민은 **"라벨링 데이터를 몇 개까지 모아야 충분할까?"**입니다.
너무 적으면 정확도가 낮고, 무조건 많이 모으면 수집·라벨링 시간만 길어집니다. `04_budget_analysis.py`는 현재 DB의 6속성 × 4클래스(24개 슬롯) 분포를 진단하고, 데이터를 `25% → 50% → 75% → 100%`로 늘려가며 **성능 향상 폭(수확 체감 여부)**을 실측합니다.

---

## 2. 파일의 기본 뼈대와 흐름 (Mermaid)

```text
04_budget_analysis.py
├── [1] run_diagnose(): 6x4 슬롯 빈도표 + 부족 슬롯 경고 + Readiness Tier + RTX 3060 소요시간 예측
├── [2] run_learning_curve(): 고정 Val/Test 위에서 학습 Pool 비율(25%~100%)별 Macro-F1 비교
└── [3] parse_args() & main(): DB(is_stale=0) 로드 후 diagnose / learning-curve / both 실행
```

```mermaid
flowchart TD
    DB[("data/absa.db (review_labels, is_stale=0)")] --> M{"실행 모드 (--mode)"}
    M -- "diagnose / both" --> D["6x4 슬롯 빈도표 + 부족 슬롯(<min-per-class) + 소요시간 예측"]
    M -- "learning-curve / both" --> LC["고정 Val/Test 분할 후 Pool 25%->50%->75%->100% 학습"]
    D --> R1["outputs/budget/sufficiency_report.json"]
    LC --> R2["outputs/budget/learning_curve.json & .csv"]
    LC --> REC{"마지막 구간 F1 상승폭"}
    REC -- ">= +0.005" --> C1["continue_labeling (더 모으면 성능 상승)"]
    REC -- "< +0.005" --> C2["diminishing_returns (수확 체감)"]
```

---

## 3. 핵심 구성요소 상세 해설

| 요소 | 역할 | 훈련생 포인트 |
|------|------|---------------|
| `Readiness Tier` | 준비 등급 | 총 라벨 건수(300·1000)와 최소 긍정·부정 건수(15)·희소 슬롯 수에 따라 `insufficient` / `pilot-ready` / `production-ready` 판정 |
| `Time Projections` | 예산 예측 | 500/1000/2000/5000건 기준 Stage 1 LLM vs Stage 2 학습 예상 시간 출력 |
| `run_learning_curve()` | 수확 체감 분석 | 테스트셋을 고정해 공정하게 데이터 양의 효과를 비교 |

---

## 4. 단계별 완성 과정

1. **1단계: 분포 진단 (`run_diagnose`)** — 어떤 속성·클래스(`mixed`, `negative`)가 비어 있는지 표로 출력합니다.
2. **2단계: 공정한 학습 곡선 (`run_learning_curve`)** — `Val`과 `Test`를 먼저 고정한 뒤, 학습 데이터(`Pool`)만 `25%→100%`로 늘려 비교합니다.
3. **3단계: 의사결정 자동 권고** — 마지막 구간의 Macro-F1 상승폭이 `+0.005` 이상이면 `continue_labeling`을 권고하고, 미만이면 `diminishing_returns`를 권고합니다. (준비 등급은 총 건수 `< 300` 또는 최소 긍정/부정 `< 15`면 `insufficient`, 총 건수 `< 1000` 또는 희소 슬롯 `> 0`이면 `pilot-ready`, 그 외 `production-ready`로 판정합니다.)

---

## 5. 실행 예시
```bash
# 분포 진단만 빠르게 확인
uv run 04_budget_analysis.py --db data/absa.db --mode diagnose --min-per-class 100

# 분포 진단 + 학습 곡선 동시 실행
uv run 04_budget_analysis.py --db data/absa.db --mode both --class-weights
```

---

## 6. 자주 하는 실수 & FAQ
- **Q. `Expected at least 10 non-stale labeled records` 오류가 납니다.**
  - 최소 10건 이상 라벨링된 데이터가 DB에 있어야 분할과 진단이 가능합니다.

---
이전: [3단계 (`03_analyze_reviews.md`)](03_analyze_reviews.md) | 다음: [5단계: 60:40 우선 선별 및 합성 증강 (`05_prioritize_and_augment.md`)](05_prioritize_and_augment.md)
