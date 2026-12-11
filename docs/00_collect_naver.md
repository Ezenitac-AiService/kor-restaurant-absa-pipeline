[← README로 돌아가기](../README.md) | [소스 코드 보기: `00_collect_naver.py`](../00_collect_naver.py)

# 0단계: 2단계 수집기 및 차단 방어 (`00_collect_naver.py`)

> [!WARNING]
> **교육·연구 목적 및 법적 준수 고지**
> 본 모듈은 Playwright 네트워크 인터셉션과 예의 바른(Polite) 속도 제한 패턴을 학습하기 위한 교육용 예제입니다. 실제 서비스 대상 실행 시 이용약관, 저작권법(DB 제작자 권리), 부정경쟁방지법을 준수해야 하며, CAPTCHA/로그인 벽 우회나 상업적 대량 수집에 사용해서는 안 됩니다.

## 1. 학습 목표
- 검색 목록(Phase A)과 상세 리뷰(Phase B)를 분리하는 **2단계 수집 아키텍처**를 이해합니다.
- DOM 스크래핑 대신 Playwright `page.on("response")` **GraphQL/API 응답 인터셉션**을 활용하는 이유를 배웁니다.
- 메뉴/특징 필터칩(`--use-filter-chips`) 순회로 단일 스크롤 한계를 넘어 리뷰 커버리지를 높이는 방법을 익힙니다.
- `429`/`503` 백오프, 매장 간 쿨다운, 차단 시 즉시 중단(`block_state.json`) 등 **무우회(Zero-Bypass) 안전장치**를 이해합니다.

## 2. 동작 흐름 (Mermaid)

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

## 3. 핵심 설계 포인트
- **`--overwrite` 안전 동작**: SQLite 전환 이후 `--overwrite`는 기존 DB를 삭제하지 않고 `reviews_collected_at` 스킵 캐시만 우회하여 최신 정보로 `UPSERT` 갱신합니다.
- **짧은 트랜잭션 유지**: Playwright 대기/스크롤 중에는 DB 연결을 열지 않고, 매장 1곳 수집이 끝난 직후에만 짧게 `UPSERT` 커밋합니다.

## 4. 주요 실행 예시
```bash
# 사전 준비: Chromium 설치
uv run playwright install chromium

# Phase A: 상권 음식점 place_id 확보
uv run 00_collect_naver.py --stage places-only --query "강남역 음식점" --max-restaurants 25

# Phase B: 미수집 매장 리뷰 수집 (최신순 + 필터칩)
uv run 00_collect_naver.py --stage reviews-only --sort latest --max-restaurants 15 --max-reviews-per-place 200
```

---
다음 단계: [1단계: Gemma 4 구조화 실버 라벨링 (`01_label_ollama.md`)](01_label_ollama.md)
