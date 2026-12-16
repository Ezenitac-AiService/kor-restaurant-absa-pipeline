[← README로 돌아가기](../README.md) | [소스 코드 보기: `absa_db.py`](../absa_db.py)

# SQLite WAL 저장소 설계 (`absa_db.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)

초기 MVP에서는 수집한 리뷰를 CSV/JSONL 파일에 계속 이어 붙이거나 통째로 다시 썼습니다. 하지만 데이터가 수천 건으로 늘어나면:
1. 매번 파일 전체를 읽고 다시 쓰는 **속도 병목**이 생기고,
2. 이미 수집한 매장의 영업시간·리뷰 수가 바뀌었을 때 **부분 갱신**이 어려우며,
3. 리뷰 본문이 수정되어도 기존 라벨이 **옛날 문장 기준인지 아닌지(Stale)** 알 수 없습니다.

`absa_db.py`는 파이썬 기본 내장 `sqlite3`만으로 이 문제를 해결하는 **구조화된 로컬 관계형 저장소**입니다.

---

## 2. 데이터베이스 뼈대와 ERD (Mermaid)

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
    Fresh --> Fresh: "메타데이터(owner_reply 등)만 갱신 -> 라벨 보존"
    Fresh --> Stale: "리뷰 본문 text_hash 변경 감지 -> is_stale=1"
    Stale --> Fresh: "01_label_ollama.py 재라벨링 완료"
```

---

## 3. 핵심 구성요소 상세 해설

| 함수 | 역할 | 핵심 포인트 |
|------|------|-------------|
| `get_connection()` | DB 연결 생성 | `WAL` 모드(읽기/쓰기 동시성), `timeout=30.0`, `PRAGMA foreign_keys = ON` 설정 |
| `init_db()` | 스키마 초기화 | 6개 테이블(`schema_meta` 포함) + 2개 뷰(`v_pending_reviews`, `v_latest_predictions`) + `schema_meta(version=2)` 생성 |
| `upsert_restaurants()` | 매장 저장·갱신 | `search_queries_json`에 검색어를 중복 없이 합치고, `reviews_collected_at`으로 수집 완료 여부 추적 |
| `upsert_reviews()` | 리뷰 저장·갱신 | 부모 매장 stub 보장, PII 마스킹 후 `text_hash` 계산, 본문 변경 시에만 `is_stale=1` 전파 |
| `update_priority_scores()` | 배치 선별 마킹 | `05`가 뽑은 60:40 배치에 양수 점수 기록 → `01`이 `ORDER BY priority_score DESC`로 그대로 조회 |
| `create_or_reuse_analysis_run()` | 분석 실행 버전 | 새 모델이면 새 `run_id`, `--incremental`이면 동일 체크포인트 최신 `run_id` 재사용 |

---

## 4. 단계별 완성 과정 (왜 이렇게 설계했을까?)

1. **1단계: 동시성과 무결성 확보 (`get_connection`, `init_db`)**
   - SQLite는 기본 설정에서 외래키 검사가 꺼져 있으므로 매 연결마다 `PRAGMA foreign_keys = ON`을 실행합니다.
   - `WAL` 모드를 켜면 여러 프로세스가 동시에 읽기(`SELECT`)를 수행할 수 있지만, **WAL 파일이 하나이므로 쓰기(Write)는 한 번에 1개 트랜잭션만 가능**합니다.
   - **네트워크 파일시스템(NFS/SMB) 주의**: SQLite WAL은 로컬 공유 메모리(`-shm`)가 필요해 네트워크 드라이브에서는 동작하지 않으므로 `data/absa.db`는 반드시 로컬 디스크에 두어야 합니다.
   - **`synchronous = NORMAL` 트레이드오프**: 커밋마다 디스크 동기화(`fsync`)를 생략해 속도가 빠르지만, 갑작스러운 정전 시 직전 커밋이 유실될 수 있습니다(실습·연구용으로 적합).
   - Python `sqlite3`의 `with conn:` 컨텍스트는 트랜잭션만 처리하고 연결을 닫지 않으므로, `init_db()`는 `try...finally: conn.close()`로 연결을 명시적으로 닫습니다.
2. **2단계: `INSERT OR REPLACE` 피하기 (`ON CONFLICT DO UPDATE`)**
   - `INSERT OR REPLACE`는 내부적으로 `DELETE` 후 `INSERT`를 하므로 자식 테이블(`review_labels`)이 연쇄 삭제될 위험이 큽니다.
   - `ON CONFLICT(pk) DO UPDATE SET ...`를 사용하면 행을 지우지 않고 제자리 갱신(`first_seen_at` 보존, `updated_at`만 갱신)합니다.
3. **3단계: 본문 변경 시에만 `is_stale = 1` 전파**
   - 사장님 답글(`owner_reply`)만 추가된 리뷰를 다시 LLM으로 라벨링하면 GPU 시간이 낭비됩니다.
   - `text_hash`(SHA-256)가 달라진 경우에만 `review_labels.is_stale = 1`과 `review_predictions.is_stale = 1`을 표시합니다.

---

## 5. 동작 확인 예시

```bash
# DB 초기화 및 상태 확인
uv run python -c "import absa_db as db; db.init_db('data/absa.db'); c = db.get_connection('data/absa.db'); print(db.get_db_stats(c)); c.close()"
```

---

## 6. 자주 하는 실수 & FAQ

- **Q. `00`이나 `01`을 실행하는 동안 DB 연결을 계속 열어두나요?**
  - 아니요! Playwright 브라우저 대기나 Ollama HTTP 응답 대기 시간에는 DB 연결을 닫아두고, 데이터를 저장할 때만 짧게 열어 원자적으로 커밋합니다.

---
이전: [공통 모듈 (`absa_common.md`)](absa_common.md) | 다음: [샘플 적재 및 데이터 이관 (`migrate_to_sqlite.md`)](migrate_to_sqlite.md)
