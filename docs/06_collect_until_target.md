[← README로 돌아가기](../README.md) | [소스 코드 보기: `06_collect_until_target.py`](../06_collect_until_target.py)

# 6단계: 목표 달성 자동 루프 오케스트레이터 (`06_collect_until_target.py`)

## 1. 학습 목표
- 단발성 스크립트 실행(`00`→`05`→`01`→`04`)을 **목표 기반 반복 루프**로 묶어, 18개 핵심 슬롯(`not_mentioned`/`positive`/`negative`)의 최소 표본 수가 목표치(`--target-min-class`)에 도달할 때까지 자동 수집·라벨링하는 오케스트레이션 패턴을 이해합니다.
- 상한 제어(`--max-total-reviews`, `--max-iterations`), 차단 시 즉시 중단(`blocked_halted`, `exit 2`), 루프 종료 후 조건부 합성 증강(`--augment-mixed`) 흐름을 익힙니다.

## 2. 동작 흐름 (Mermaid)

```mermaid
flowchart TD
    ST["시작: init_db() & check_empty_db_with_legacy()"] --> CHK{"min_18_slot_count >= target?"}
    CHK -- "Yes" --> END1["종료 (target_reached)"]
    CHK -- "No" --> CAP{"reviews >= max_total 또는 max_iter?"}
    CAP -- "Yes" --> AUG["조건부 05 --mode augment 실행"]
    CAP -- "No" --> PL["미수집 매장 부족 시 00 --stage places-only"]
    PL --> RV["00 --stage reviews-only (차단 시 exit 2)"]
    RV --> PR["05 --mode prioritize (60:40 priority_score)"]
    PR --> LB["01_label_ollama.py (--limit batch_label_size)"]
    LB --> DG["04_budget_analysis.py (--mode diagnose)"]
    DG --> CHK
    AUG --> SUM["outputs/budget/loop_summary.json 저장"]
    END1 --> SUM
```

## 3. 주요 실행 예시
```bash
uv run 06_collect_until_target.py \
  --db data/absa.db \
  --queries "강남역 음식점,홍대 음식점,잠실 음식점" \
  --target-min-class 100 \
  --max-total-reviews 5000
```

---
이전 단계: [5단계 (`05_prioritize_and_augment.md`)](05_prioritize_and_augment.md) | 다음 단계: [7단계: 9대 관점 MVP 종합 감사 (`07_audit_mvp.md`)](07_audit_mvp.md)
