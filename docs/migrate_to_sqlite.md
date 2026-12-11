[← README로 돌아가기](../README.md) | [소스 코드 보기: `migrate_to_sqlite.py`](../migrate_to_sqlite.py)

# 샘플 적재 및 데이터 이관 (`migrate_to_sqlite.py`)

## 1. 학습 목표
- 기존 JSONL 파일(`raw_places.jsonl`, `raw_reviews.jsonl`, `labeled_reviews.jsonl`)을 여러 번 실행해도 중복이 생기지 않는 **멱등성(Idempotent) 마이그레이션** 원리를 이해합니다.
- 훈련생이 크롤링 없이 바로 실습할 수 있도록 `--sample-csv` 옵션으로 가상 샘플 CSV를 SQLite에 적재하는 방법을 익힙니다.
- SQLite를 단일 원본으로 쓰되, 필요 시 `--export`로 CSV/JSONL 스냅샷을 추출하는 온디맨드 내보내기 패턴을 배웁니다.

## 2. 동작 흐름 (Mermaid)

```mermaid
flowchart LR
    CSV["가상 샘플 (--sample-csv data/sample_reviews.csv)"] --> DB[("SQLite (data/absa.db)")]
    JSONL["레거시 JSONL (raw_places / raw_reviews / labeled_reviews)"] --> DB
    DB --> EXP["온디맨드 Export (--export {restaurants,reviews,labeled_reviews,predictions})"]
    EXP --> OUT["CSV / JSONL 스냅샷"]
```

## 3. 주요 실행 예시
```bash
# 1) 훈련생 실습용: 가상 샘플 CSV 60건을 SQLite에 적재
uv run migrate_to_sqlite.py --sample-csv data/sample_reviews.csv

# 2) 기존 JSONL 데이터 일괄 이관 (여러 번 실행해도 안전)
uv run migrate_to_sqlite.py --db data/absa.db

# 3) 온디맨드 JSONL/CSV 내보내기
uv run migrate_to_sqlite.py --db data/absa.db --export labeled_reviews --export-out outputs/exported_labels.jsonl
```

---
[← README로 돌아가기](../README.md)
