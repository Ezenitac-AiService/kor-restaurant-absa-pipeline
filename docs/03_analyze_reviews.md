[← README로 돌아가기](../README.md) | [소스 코드 보기: `03_analyze_reviews.py`](../03_analyze_reviews.py)

# 3단계: 버전·증분 추론 및 리포트 (`03_analyze_reviews.py`)

## 1. 학습 목표
- 파인튜닝된 `best_electra_absa.pt`로 수천 건의 리뷰를 수 초 만에 일괄 추론하는 배치 파이프라인을 이해합니다.
- `analysis_runs` 테이블로 **체크포인트 해시별 실행 이력**을 관리하고, `--incremental` 모드로 신규·수정(`is_stale=1`) 리뷰만 추가 추론하는 원리를 익힙니다.
- 예측 결과를 매장명(`restaurant_name`) 단위로 집계하여 실무 리포트(`predictions.{jsonl,csv}`, `restaurant_summary.{json,csv}`)를 생성합니다.

## 2. 동작 흐름 (Mermaid)

```mermaid
flowchart TD
    A["checkpoint_hash 계산 (best_electra_absa.pt)"] --> B{"--incremental 옵션 여부"}
    B -- "기본 (False)" --> C["새 AnalysisRun 생성 + 전체 유효 리뷰 조회"]
    B -- "증분 (True)" --> D["동일 checkpoint_hash 최신 Run 재사용 + 미분석/stale 리뷰만 조회"]
    C --> E["KcELECTRA 배치 추론 (bf16 AMP)"]
    D --> E
    E --> F["upsert_review_predictions() + complete_analysis_run()"]
    F --> G["run_id 전체 예측 로드"]
    G --> H["predictions.{jsonl,csv} & restaurant_summary.{json,csv} 출력"]
```

## 3. 핵심 설계 포인트
- **증분 모드에서도 완전한 리포트 출력**: `--incremental` 실행 시 새 리뷰만 추론해 DB에 저장한 뒤, 리포트는 해당 `run_id`의 전체 예측을 다시 읽어 생성하므로 항상 전체 매장 통계가 유지됩니다.

## 4. 주요 실행 예시
```bash
# 전체 리뷰 신규 분석 실행 (새 run_id 생성)
uv run 03_analyze_reviews.py --db data/absa.db --model-dir outputs/model --output-dir outputs/analysis

# 동일 모델로 신규/변경된 리뷰만 증분 분석
uv run 03_analyze_reviews.py --db data/absa.db --model-dir outputs/model --output-dir outputs/analysis --incremental
```

---
이전 단계: [2단계 (`02_train_electra.md`)](02_train_electra.md) | 다음 단계: [4단계: 라벨링 예산 진단 및 학습 곡선 (`04_budget_analysis.md`)](04_budget_analysis.md)
