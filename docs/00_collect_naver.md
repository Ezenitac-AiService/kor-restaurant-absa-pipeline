[← README로 돌아가기](../README.md) | [소스 코드 보기: `00_collect_naver.py`](../00_collect_naver.py)

# 0단계: 2단계 수집기 및 차단 방어 (`00_collect_naver.py`)

> [!WARNING]
> **강사 시연·참고 부록 및 법적 준수 고지 (무단 자동 수집 금지)**
> 본 모듈은 Playwright 네트워크 인터셉션 패턴을 이해하기 위한 **강사 시연·참고용 부록**입니다. 네이버 등 대상 플랫폼의 이용약관은 CAPTCHA/로그인 벽 우회 여부와 무관하게 **사전 허락 없는 자동화 수단을 통한 수집 시도 자체를 금지**합니다.
>
> 국내 판례에서도 형사 사건은 무죄로 확정되었으나(대법원 2022.5.12. 선고 `2021도1533`), 민사 사건에서는 부정경쟁행위 및 손해배상 책임이 인정되었습니다(서울고법 `2021나2034740`).
>
> 실제 리뷰를 외부 LLM으로 전송할 때는 개인정보보호법 준수 여부를 검토해야 하며, 안전한 실습에는 `migrate_to_sqlite.py --sample-csv data/sample_reviews.csv`만 사용하세요.

## 1. 이 모듈은 왜 필요할까? (배경과 역할)

현대 웹 서비스는 HTML에 리뷰를 미리 그려두지 않고 브라우저가 백그라운드에서 **GraphQL/JSON API**를 호출해 화면을 채웁니다.
따라서 CSS 선택자만 긁는 방식은 HTML 구조가 조금만 바뀌어도 깨집니다. `00_collect_naver.py`는 브라우저의 네트워크 응답을 직접 가로채(<strong>API 인터셉션</strong>) 깨끗한 JSON 데이터를 얻고, **2단계 수집**(Phase A: 매장 ID 확보 → Phase B: 리뷰 수집)과 **예의 바른 속도 제한**을 결합한 수집기입니다.

---

## 2. 파일의 기본 뼈대와 흐름 (Mermaid)

```text
00_collect_naver.py
├── [1] 차단/지연 안전장치: polite_sleep(), is_blocked_page(), check_block_cooldown(), apply_place_cooldown()
├── [2] JSON 파서: _extract_restaurants_from_json(), _normalize_review_item(), _extract_reviews_from_json()
├── [3] Phase A (목록 수집): collect_district_restaurants()
├── [4] Phase B (상세 수집): discover_filter_chips(), order_filter_chips(), _paginate_reviews(), collect_place_reviews()
└── [5] 진입점: parse_args(), main() -> 매장별 짧은 SQLite UPSERT
```

```mermaid
sequenceDiagram
    participant CLI as "00_collect_naver.py"
    participant PW as "Playwright Browser"
    participant DB as "SQLite (absa.db)"

    Note over CLI,DB: "Phase A: 상권 매장 목록 확보 (places-only)"
    CLI->>PW: "네이버 지도 검색 페이지 접속"
    PW-->>CLI: "place_id, 매장명, 카테고리, 주소 추출"
    CLI->>DB: "upsert_restaurants(search_queries 병합)"

    Note over CLI,DB: "Phase B: 리뷰 상세 수집 (reviews-only)"
    CLI->>DB: "get_restaurants(only_uncollected=True)"
    loop "미수집 매장별 순회 (4~8초 쿨다운, 10곳마다 휴식)"
        CLI->>PW: "플레이스 리뷰 탭 이동 + 필터칩 클릭"
        PW-->>CLI: "GraphQL API 응답 JSON 인터셉트"
        CLI->>CLI: "mask_pii() 적용 및 review_id 해시 생성"
        CLI->>DB: "upsert_restaurants(reviews_collected_at) + upsert_reviews()"
    end
```

```mermaid
stateDiagram-v2
    [*] --> Normal: "수집 시작 (block_state.json 확인)"
    Normal --> Cooldown: "매장 완료 (4~8s 대기)"
    Cooldown --> SessionBreak: "10개 매장마다 (20~35s 휴식)"
    SessionBreak --> Normal: "재개"
    Normal --> Backoff: "API 429 / 503 응답"
    Backoff --> Normal: "지수 백오프 후 재시도 (최대 3회)"
    Normal --> Blocked: "CAPTCHA / 403 / 로그인 벽 감지"
    Backoff --> Blocked: "재시도 한도 초과"
    Blocked --> [*]: "block_state.json 저장 후 즉시 종료 (exit 2, 우회 금지)"
```

---

## 3. 핵심 구성요소 상세 해설

| 함수 | 역할 | 훈련생 포인트 |
|------|------|---------------|
| `collect_district_restaurants()` | Phase A | 상권 검색어(`--query`)로 매장 `place_id` 목록만 먼저 확보 |
| `discover_filter_chips()` | 필터칩 탐색 | "더보기" 스크롤 한계를 넘기 위해 리뷰 상단의 메뉴/특징 칩 버튼을 자동 탐색 |
| `order_filter_chips()` | 칩 우선순위 | `aspect-priority` 모드로 양·가격·청결·친절·분위기 키워드 칩을 먼저 클릭 |
| `collect_place_reviews()` | Phase B | 매장 1곳의 리뷰와 메타데이터(좌표, 영업시간, 답글, 방문일 등)를 구조화해 수집 |
| `check_block_cooldown()` | 재실행 보호 | 이전 차단 후 15분 이내 재실행을 막아 계정/IP 보호 (`--ignore-block-cooldown` 제외) |

---

## 4. 단계별 완성 과정

1. **1단계: Phase A/B 분리와 스킵 캐시**
   - Phase A에서 `restaurants` 테이블에 `reviews_collected_at = NULL`로 매장을 먼저 넣고, Phase B는 `reviews_collected_at IS NULL`인 매장만 골라 수집한 뒤 완료 시각을 기록합니다.
   - `--overwrite`는 DB를 지우지 않고 이 스킵 체크만 우회해 기존 정보를 `UPSERT`로 새로고침합니다.
2. **2단계: 필터칩 순회와 중복 제거**
   - `aspect-priority`로 최대 8개 칩을 순회하며 `pid::text` 기반 SHA-1 `review_id`를 만들어 칩 간 중복 리뷰를 자동 제거합니다.
3. **3단계: 무우회(Zero-Bypass) 안전장치**
   - 429/503은 최대 3회 지수 백오프로 재시도하고, CAPTCHA/403 감지 시 우회를 시도하지 않고 즉시 `block_state.json`을 저장한 뒤 `exit 2`로 종료합니다.

---

## 5. 실행 예시

```bash
# 사전 준비: Chromium 설치
uv run playwright install chromium

# Phase A: 상권 음식점 place_id 확보
uv run 00_collect_naver.py --stage places-only --query "강남역 음식점" --max-restaurants 25

# Phase B: 미수집 매장 리뷰 수집
uv run 00_collect_naver.py --stage reviews-only --sort latest --max-restaurants 15 --max-reviews-per-place 200
```

---

## 6. 자주 하는 실수 & FAQ

- **Q. `Executable doesn't exist` 오류가 납니다.**
  - `uv run playwright install chromium`을 먼저 실행해 주세요.
- **Q. `--overwrite`를 주면 기존에 라벨링한 데이터도 날아가나요?**
  - 아니요! SQLite 전환 이후 `--overwrite`는 절대 DB를 삭제하지 않고 재수집 `UPSERT`만 수행합니다.

---
다음 교안: [1단계: Gemma 4 구조화 실버 라벨링 (`01_label_ollama.md`)](01_label_ollama.md)
