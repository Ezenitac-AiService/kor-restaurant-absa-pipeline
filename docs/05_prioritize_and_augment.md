[← README로 돌아가기](../README.md) | [소스 코드 보기: `05_prioritize_and_augment.py`](../05_prioritize_and_augment.py)

# 5단계: 60:40 우선 선별 및 합성 증강 (`05_prioritize_and_augment.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)
음식점 리뷰는 80% 이상이 칭찬(`positive`)이거나 언급 없음(`not_mentioned`)입니다.
무작위로만 라벨링하면 `negative`와 `mixed` 데이터가 너무 적어 모델이 불만 표현을 못 배웁니다. 반대로 부정 표현만 100% 골라 라벨링하면 데이터 분포가 왜곡됩니다.
그래서 `05_prioritize_and_augment.py`는 **(1) 60% 부정/복합 후보 + 40% 무작위 기준선 혼합 선별**, **(2) 극희소 슬롯용 학습 전용 합성 리뷰 생성**을 담당합니다.

---

## 2. 파일의 기본 뼈대와 흐름 (Mermaid)

```text
05_prioritize_and_augment.py
├── [1] NEGATIVE_MIXED_CUES & score_negative_mixed(): 불만/대조 표현 점수화
├── [2] run_prioritize(): 60:40 배치 선정 후 DB priority_score 마킹 (01단계 연동)
├── [3] run_augment(): 희소 negative/mixed 슬롯용 합성 리뷰 생성 -> outputs/augmented_reviews.jsonl
└── [4] parse_args() & main(): --mode (prioritize / augment / both)
```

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

---

## 3. 핵심 구성요소 상세 해설

| 요소 | 역할 | 훈련생 포인트 |
|------|------|---------------|
| `NEGATIVE_MIXED_CUES` | 휴리스틱 단서 | `"아쉽"`, `"짜다"`, `"비싸"`, `"다만"`, `"하지만"` 등 불만/복합 신호 키워드 |
| `update_priority_scores()` | DB 배치 인계 | 선별된 배치에만 양수 점수를 주어 `01`이 `LIMIT N`으로 60:40 배치를 그대로 가져가게 함 |
| `outputs/augmented_reviews.jsonl` | 합성 데이터 격리 | `is_synthetic=True`로 별도 파일에 저장해 실데이터 DB와 평가셋을 절대 오염시키지 않음 |

---

## 4. 단계별 완성 과정

1. **1단계: 60:40 혼합 배치 마킹 (`run_prioritize`)** — 먼저 40% 무작위 샘플을 뽑아 `1.0`점을 주고, 나머지 중 불만 점수가 높은 상위 60%에 `10.0 + score`를 줍니다.
2. **2단계: 희소 슬롯 합성 생성 (`run_augment`)** — 목표치(`--target-per-slot`)에 모자란 `negative`/`mixed` 슬롯만 라운드 로빈으로 생성합니다.
3. **3단계: 완료 후 VRAM 언로드** — 증강이 끝나면 `keep_alive: 0`으로 Ollama 모델을 내려 후속 학습 OOM을 예방합니다.

---

## 5. 실행 예시
```bash
# 60:40 혼합 배치 400건 마킹
uv run 05_prioritize_and_augment.py --mode prioritize --db data/absa.db --target-total 400 --random-ratio 0.4

# 희소 negative/mixed 슬롯 합성 증강
uv run 05_prioritize_and_augment.py --mode augment --db data/absa.db --target-per-slot 100 --max-augment 600
```

---

## 6. 자주 하는 실수 & FAQ
- **Q. 합성 증강 데이터를 `migrate_to_sqlite.py`로 DB에 넣어도 되나요?**
  - 안 됩니다! 합성 데이터는 오직 `02_train_electra.py --augment-input`으로 학습(Train) 단계에만 들어가야 합니다.

---
이전: [4단계 (`04_budget_analysis.md`)](04_budget_analysis.md) | 다음: [6단계: 목표 달성 자동 루프 (`06_collect_until_target.md`)](06_collect_until_target.md)
