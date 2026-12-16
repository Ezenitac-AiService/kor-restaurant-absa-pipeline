[← README로 돌아가기](../README.md) | [소스 코드 보기: `migrate_to_sqlite.py`](../migrate_to_sqlite.py)

# 샘플 적재 및 데이터 이관 (`migrate_to_sqlite.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)

훈련생이 GitHub 저장소를 처음 클론하면 `data/absa.db`가 비어 있습니다. 크롤링(`00`)을 바로 돌리지 않고도 전체 파이프라인을 안전하게 실습하려면 가상 샘플(`data/sample_reviews.csv`)을 DB에 넣어야 합니다.
또한 기존 MVP에서 모은 JSONL 파일(`raw_places.jsonl`, `raw_reviews.jsonl`, `labeled_reviews.jsonl`)을 중복 없이 DB로 옮기거나, 반대로 DB 내용을 CSV/JSONL로 꺼낼 때도 이 스크립트를 사용합니다.

---

## 2. 파일의 기본 뼈대와 흐름 (Mermaid)

```mermaid
flowchart LR
    CSV["가상 샘플 CSV (--sample-csv data/sample_reviews.csv)"] --> DB[("SQLite (data/absa.db)")]
    JSONL["레거시 JSONL (raw_places / raw_reviews / labeled_reviews)"] --> DB
    DB --> EXP["온디맨드 Export (--export {restaurants,reviews,labeled_reviews,predictions})"]
    EXP --> OUT["CSV / JSONL 스냅샷 파일"]
```

---

## 3. 핵심 구성요소 상세 해설

| 함수 | 역할 | 핵심 포인트 |
|------|------|-------------|
| `import_sample_csv()` | 실습용 CSV 적재 | `restaurant_name`을 기반으로 결정적 `place_id`(`sample_...`)를 만들어 매장과 리뷰를 함께 적재 |
| `migrate_legacy_files()` | JSONL 일괄 이관 | 여러 번 실행해도 중복이 생기지 않으며(멱등성), `is_synthetic=True` 데이터는 DB 유입을 차단 |
| `main()` | CLI 분기 | `--export` / `--sample-csv` / 기본(레거시 이관) 3가지 모드 중 선택 실행 |

---

## 4. 단계별 완성 과정

1. **1단계: 가상 샘플 적재 경로 만들기 (`import_sample_csv`)**
   - `sample_reviews.csv`에는 `place_id` 컬럼이 없을 수 있으므로 식당 이름의 SHA-1 앞 8자리로 `sample_<hash>`를 자동 생성합니다.
2. **2단계: 레거시 JSONL 병합 이관 (`migrate_legacy_files`)**
   - `restaurants.jsonl`과 `raw_places.jsonl`에 흩어진 매장 정보를 `place_id` 기준으로 합친 뒤 `upsert_restaurants()`로 한 번에 넣습니다.
   - 만약 `labeled_reviews.jsonl`에만 있고 `raw_reviews.jsonl`에 없는 리뷰가 있다면 최소 매장 stub을 만들어 외래키 오류를 방지합니다.
3. **3단계: 온디맨드 Export (`--export`)**
   - 평상시에는 SQLite를 단일 원본으로 쓰고, 엑셀이나 외부 공유가 필요할 때만 JSONL/CSV로 내보냅니다.

---

## 5. 실행 예시 및 예상 출력

```bash
# 1) 훈련생 실습용: 가상 샘플 60건 적재
uv run migrate_to_sqlite.py --sample-csv data/sample_reviews.csv
# [Sample Import] Loaded restaurants=4, reviews=60 (stale=0) from data/sample_reviews.csv -> data/absa.db

# 2) 온디맨드 내보내기
uv run migrate_to_sqlite.py --db data/absa.db --export labeled_reviews --export-out outputs/exported_labels.jsonl
```

---

## 6. 자주 하는 실수 & FAQ

- **Q. `--sample-csv`를 두 번 실행하면 리뷰가 120건으로 늘어나나요?**
  - 아니요! `review_id` 기본키 기반 `UPSERT`이므로 몇 번을 실행해도 60건 그대로 유지됩니다.

---
이전: [SQLite WAL 저장소 (`absa_db.md`)](absa_db.md) | 다음: [0단계 수집기 (`00_collect_naver.md`)](00_collect_naver.md)
