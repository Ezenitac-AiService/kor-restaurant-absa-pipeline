[← README로 돌아가기](../README.md) | [소스 코드 보기: `03_analyze_reviews.py`](../03_analyze_reviews.py)

# 3단계: 버전·증분 추론 및 리포트 (`03_analyze_reviews.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)

2단계에서 모델을 학습했다면, 이제 라벨링되지 않은 나머지 수천 건의 리뷰까지 포함해 **전체 매장 리뷰를 분석하고 매장별 요약 리포트**를 만들어야 합니다.
또한 나중에 리뷰가 새로 수집되었을 때, 모델이 같다면 **신규/변경(`is_stale=1`) 리뷰만 추가 추론**(`--incremental`)하고 기존 예측과 합쳐 리포트를 다시 만들 수 있어야 효율적입니다.

---

## 2. 파일의 기본 뼈대와 흐름 (Mermaid)

```text
03_analyze_reviews.py
├── [1] parse_args(): --db, --model-dir, --output-dir, --incremental, --batch-size
└── [2] main():
    ├── model_config.json / best_electra_absa.pt 확인 및 checkpoint_hash 계산
    ├── create_or_reuse_analysis_run() + get_reviews_for_analysis()
    ├── 배치 추론 (softmax 확률 -> 예측 클래스 + confidence 저장)
    ├── upsert_review_predictions() + complete_analysis_run()
    └── get_predictions_for_run() -> predictions.{jsonl,csv} & restaurant_summary.{json,csv}
```

```mermaid
flowchart TD
    A["checkpoint_hash 계산 (best_electra_absa.pt)"] --> B{"--incremental 옵션 여부"}
    B -- "기본 (False)" --> C["새 AnalysisRun 생성 + 전체 유효 리뷰 조회"]
    B -- "증분 (True)" --> D["동일 checkpoint_hash 최신 Run 재사용 + 미분석/stale 리뷰만 조회"]
    C --> E["KcELECTRA 배치 추론 (bf16 AMP)"]
    D --> E
    E --> F["upsert_review_predictions() + complete_analysis_run()"]
    F --> G["get_predictions_for_run(run_id) 전체 예측 로드"]
    G --> H["predictions.{jsonl,csv} & restaurant_summary.{json,csv} 출력"]
```

---

## 3. 핵심 구성요소 상세 해설

| 요소 | 역할 | 훈련생 포인트 |
|------|------|---------------|
| `compute_checkpoint_hash()` | 모델 지문 | 가중치 파일의 SHA-256 해시를 계산해 모델이 바뀌었는지 정확히 판별 |
| `--incremental` | 증분 추론 | 동일 모델로 신규 리뷰가 추가되었을 때만 재사용(모델이 바뀌었으면 새 `run_id` 생성) |
| `restaurant_summary.json` | 매장별 집계 | 매장명 단위로 6개 속성의 언급률(`mention_rate`)과 긍정/부정/복합 비율 계산 |

---

## 4. 단계별 완성 과정

1. **1단계: 실행 버전(`analysis_runs`) 기록**
   - 어떤 모델 체크포인트로 언제 몇 건을 분석했는지 DB에 남겨 이전 모델과 새 모델 결과를 비교할 수 있습니다.
2. **2단계: 고속 배치 추론**
   - `batch_size=64`와 `torch.no_grad()` + `bfloat16`으로 5,829건을 약 8초 만에 추론합니다.
3. **3단계: 매장별 요약 리포트 생성**
   - DB에서 해당 `run_id`의 전체 예측을 다시 읽어 `predictions.csv`와 `restaurant_summary.csv`까지 한 번에 출력합니다.

---

## 5. 실행 예시

```bash
# 전체 리뷰 분석 (새 run_id)
uv run 03_analyze_reviews.py --db data/absa.db --model-dir outputs/model --output-dir outputs/analysis

# 신규/수정 리뷰만 증분 분석
uv run 03_analyze_reviews.py --db data/absa.db --model-dir outputs/model --output-dir outputs/analysis --incremental
```

---

## 6. 자주 하는 실수 & FAQ

- **Q. `--incremental`을 줬는데 `reviews_to_score=0`으로 나옵니다.**
  - 이미 해당 모델 체크포인트로 모든 리뷰가 최신 상태로 분석되었다는 뜻이며, 요약 리포트는 기존 DB 예측을 읽어 정상 생성됩니다.

---
이전: [2단계 (`02_train_electra.md`)](02_train_electra.md) | 다음: [4단계: 라벨링 예산 진단 및 학습 곡선 (`04_budget_analysis.md`)](04_budget_analysis.md)
