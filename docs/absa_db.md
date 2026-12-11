[← README로 돌아가기](../README.md) | [소스 코드 보기: `absa_db.py`](../absa_db.py)

# SQLite WAL 저장소 설계 (`absa_db.py`)

## 1. 학습 목표
- 평면 CSV/JSONL 파일의 한계(전체 재작성 병목, 중복·갱신 추적 불가, 관계 무결성 부재)를 **내장 관계형 DB(`sqlite3`)**로 해결하는 아키텍처를 이해합니다.
- `WAL(Write-Ahead Logging)` 모드 + `busy_timeout=30.0` + `PRAGMA foreign_keys = ON` + `ON CONFLICT DO UPDATE`(in-place `UPSERT`, `INSERT OR REPLACE`의 연쇄 삭제 방지) 실무 패턴을 배웁니다.
- 리뷰 본문(`text_hash`)이 바뀔 때만 `is_stale = 1`을 전파하고, 메타데이터만 바뀔 때는 기존 라벨/예측을 보존하는 갱신 정책을 익힙니다.

## 2. 데이터베이스 ERD 및 Stale 상태 전이 (Mermaid)

```mermaid
erDiagram
    restaurants ||--o{ reviews : "place_id"
    reviews ||--o| review_labels : "review_id"
    reviews ||--o{ review_predictions : "review_id"
    analysis_runs ||--o{ review_predictions : "run_id"

    restaurants {
        TEXT place_id PK
        TEXT restaurant_name
        TEXT search_queries_json
        TEXT reviews_collected_at
        TEXT updated_at
    }
    reviews {
        TEXT review_id PK
        TEXT place_id FK
        TEXT text
        TEXT text_hash
        REAL priority_score
        TEXT updated_at
    }
    review_labels {
        TEXT review_id PK
        TEXT taste
        TEXT labeled_text_hash
        INTEGER is_stale
        TEXT labeled_at
    }
    analysis_runs {
        INTEGER run_id PK
        TEXT checkpoint_hash
        INTEGER is_incremental
        INTEGER review_count
    }
    review_predictions {
        INTEGER run_id PK
        TEXT review_id PK
        TEXT evaluated_text_hash
        INTEGER is_stale
    }
```

```mermaid
stateDiagram-v2
    [*] --> Unlabeled: "신규 리뷰 UPSERT"
    Unlabeled --> Fresh: "01_label_ollama.py 라벨링 (is_stale=0)"
    Fresh --> Fresh: "메타데이터(owner_reply 등)만 갱신"
    Fresh --> Stale: "리뷰 본문 text_hash 변경 감지 (is_stale=1)"
    Stale --> Fresh: "01_label_ollama.py 재라벨링 완료"
```

---
이전: [공통 모듈 (`absa_common.md`)](absa_common.md) | 다음: [샘플 적재 및 데이터 이관 (`migrate_to_sqlite.md`)](migrate_to_sqlite.md)
