[← README로 돌아가기](../README.md) | [소스 코드 보기: `06_collect_until_target.py`](../06_collect_until_target.py)

# 6단계: 목표 달성 자동 루프 오케스트레이터 (`06_collect_until_target.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)

데이터 수집(`00`) → 우선 선별(`05`) → 라벨링(`01`) → 분포 진단(`04`)을 매번 사람이 손으로 반복 실행하는 것은 번거롭습니다.
`06_collect_until_target.py`는 18개 핵심 슬롯(`not_mentioned`/`positive`/`negative`)의 최소 표본 수가 목표치(`--target-min-class`)에 도달하거나 상한(`--max-total-reviews`, `--max-iterations`)에 닿을 때까지 **파이프라인을 자동으로 반복 제어**하는 지휘자 스크립트입니다.

---

## 2. 파일의 기본 뼈대와 흐름 (Mermaid)

```text
06_collect_until_target.py
├── [1] _compute_slot_stats(): DB에서 18개 핵심 슬롯과 6개 mixed 슬롯 최소 표본 수 집계
├── [2] _run_cmd(): 00 / 05 / 01 / 04 서브프로세스 실행 및 종료 코드 확인
└── [3] main(): 초기 안내 -> 반복 루프 -> 차단 시 blocked_halted -> 조건부 합성 증강 -> loop_summary.json
```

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

---

## 3. 핵심 구성요소 상세 해설

| 요소 | 역할 | 훈련생 포인트 |
|------|------|---------------|
| `--queries` | 상권 순회 목록 | 쉼표로 여러 상권(`강남역,홍대,잠실`)을 넘기면 미수집 매장이 떨어질 때마다 다음 상권을 자동 검색 |
| `--target-min-class` | 종료 목표 | 18개 핵심 슬롯의 최소 건수가 이 값 이상이 되면 수집/라벨링 루프를 종료 |
| `rc == 2` | 차단 전파 | `00`이 차단(`exit 2`)을 반환하면 `loop_summary.json`에 `blocked_halted`를 기록하고 즉시 안전 정지 |

---

## 4. 단계별 완성 과정

1. **1단계: 시작 시 빈 DB·레거시 파일 안내** — DB가 비어 있는데 예전 JSONL이 있으면 마이그레이션 안내를 먼저 출력합니다.
2. **2단계: 자동 수집·선별·라벨·진단 루프** — 매 반복마다 DB 현황을 읽어 부족한 만큼만 추가 수집/라벨링합니다.
3. **3단계: 종료 후 조건부 증강** — `mixed` 슬롯이 부족할 때만 `05 --mode augment`를 마지막에 1회 실행합니다.

---

## 5. 실행 예시

```bash
uv run 06_collect_until_target.py \
  --db data/absa.db \
  --queries "강남역 음식점,홍대 음식점,잠실 음식점" \
  --target-min-class 100 \
  --max-total-reviews 5000
```

---

## 6. 자주 하는 실수 & FAQ

- **Q. 루프가 중간에 차단(`exit 2`)으로 멈추면 처음부터 다시 해야 하나요?**
  - 아니요! 이미 수집·라벨링된 데이터는 SQLite에 커밋되어 있으므로, 쿨다운 이후 동일 명령을 다시 실행하면 이어서 진행됩니다.

---
이전: [5단계 (`05_prioritize_and_augment.md`)](05_prioritize_and_augment.md) | 다음: [7단계: 9대 관점 MVP 종합 감사 (`07_audit_mvp.md`)](07_audit_mvp.md)
