[← README로 돌아가기](../README.md) | [소스 코드 보기: `05_prioritize_and_augment.py`](../05_prioritize_and_augment.py)

# 5단계: 60:40 우선 선별 및 합성 증강 (`05_prioritize_and_augment.py`)

## 1. 학습 목표
- 음식점 리뷰의 극심한 긍정 편향 속에서 희소한 **`negative`·`mixed` 리뷰를 먼저 찾아 라벨링**하면서도, 분포 왜곡을 막기 위해 **무작위 기준선 40%**를 혼합하는 능동 선별 전략을 이해합니다.
- SQLite `reviews.priority_score`를 통해 `05`와 `01`이 파일 부산물 없이 60:40 배치를 주고받는 구조를 배웁니다.
- 극희소 슬롯(`mixed` 등)을 채우기 위한 합성 리뷰(`is_synthetic=True`) 생성 및 **실데이터 DB 격리 원칙**을 익힙니다.

## 2. 동작 흐름 (Mermaid)

```mermaid
flowchart LR
    DB[("v_pending_reviews")] --> S["부정/대조 단서 점수화 (NEGATIVE_MIXED_CUES)"]
    S --> R["40% 무작위 기준선 (priority_score = 1.0)"]
    S --> P["60% 고점수 우선 후보 (priority_score = 10.0 + score)"]
    R --> U["update_priority_scores() -> data/absa.db"]
    P --> U
    DB2[("review_labels (is_stale=0)")] --> AUG["희소 negative/mixed 슬롯 탐색"]
    AUG --> OLL["Ollama 생성 + keep_alive=0 VRAM 언로드"]
    OLL --> JSONL["outputs/augmented_reviews.jsonl (DB 유입 차단)"]
```

## 3. 주요 실행 예시
```bash
# 미라벨 리뷰 중 60:40 혼합 배치 400건 우선순위 마킹
uv run 05_prioritize_and_augment.py --mode prioritize --db data/absa.db --target-total 400 --random-ratio 0.4

# 희소 negative/mixed 슬롯 합성 증강 (학습 전용 JSONL 출력)
uv run 05_prioritize_and_augment.py --mode augment --db data/absa.db --target-per-slot 100 --max-augment 600
```

---
이전 단계: [4단계 (`04_budget_analysis.md`)](04_budget_analysis.md) | 다음 단계: [6단계: 목표 달성 자동 루프 (`06_collect_until_target.md`)](06_collect_until_target.md)
