"""Stage 0: Two-phase Naver Map place_id + rich Naver Place visitor review collector."""
# ============================================================================
# [0단계: 강사 시연·참고 부록] 00_collect_naver.py (무단 라이브 수집 금지)
# - 역할: Phase A(상권 매장 place_id 확보)와 Phase B(상세 리뷰 수집)로 나누어
#         Playwright 네트워크 응답 인터셉션 및 필터칩 순회 원리를 설명합니다.
# - 법적 주의: 네이버 이용약관은 CAPTCHA 우회 여부가 아니라 사전 허락 없는 자동화
#              수단 수집 자체를 금지합니다. 국내 판례에서도 형사 사건은 무죄가
#              확정되었으나(대법원 2022.5.12. 선고 2021도1533), 민사 사건에서는
#              부정경쟁행위·손해배상 책임이 인정되었습니다(서울고법 2021나2034740).
#              또한 실제 리뷰(닉네임·문맥상 식별정보)를 외부 클라우드 LLM으로
#              전송할 때는 개인정보보호법(제3자 제공·국외 이전) 준수 여부를 반드시
#              검토해야 합니다. 허락 없는 실서비스 수집은 금지합니다.
# - 안전장치: 매장 간 4~8초 쿨다운, 10곳마다 세션 휴식, 429/503 백오프,
#             CAPTCHA/로그인 벽 감지 시 block_state.json 저장 후 즉시 중단.
# ============================================================================

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

import pandas as pd
from playwright.sync_api import Page, Response, sync_playwright

from absa_common import mask_pii
from absa_db import (
    DEFAULT_DB_PATH,
    get_connection,
    get_db_stats,
    get_restaurants,
    init_db,
    upsert_restaurants,
    upsert_reviews,
)

# 네이버 차단/보안문자/로그인 벽을 감지하기 위한 문자열 패턴 목록 (우회 금지)
CAPTCHA_MARKERS = (
    "nid.naver.com",
    "captcha",
    "보안문자",
    "자동입력 방지",
    "비정상적인 접근",
)

# aspect-priority 정렬 시 우선 선택할 음식점 속성(가격·양·청결·친절·분위기) 키워드
ASPECT_CHIP_KEYWORDS = (
    "가성비",
    "가격",
    "비싸",
    "저렴",
    "양",
    "푸짐",
    "배부르",
    "청결",
    "깔끔",
    "위생",
    "깨끗",
    "친절",
    "서비스",
    "응대",
    "분위기",
    "인테리어",
    "조용",
    "데이트",
    "뷰",
    "넓",
)


# [예의 바른 지연] 요청 간 무작위 대기 시간을 두어 서버 부하를 줄입니다.
def polite_sleep(min_delay: float, max_delay: float) -> None:
    """Sleep for a randomized polite interval between requests."""
    time.sleep(random.uniform(min_delay, max_delay))


# [차단 감지] 403/429 응답이나 CAPTCHA·로그인 벽 문구가 나타나면 즉시 True를 반환합니다.
def is_blocked_page(page: Page, status_code: Optional[int] = None) -> bool:
    """Detect whether Naver returned a CAPTCHA, login wall, or rate-limit block."""
    # HTTP 403(접근 금지) 또는 429(요청 과다) 시 차단 상태로 판단합니다.
    if status_code in (403, 429):
        return True
    url = page.url.lower()
    # 로그인 페이지(nid.naver.com)나 CAPTCHA URL로 이동하면 차단으로 간주합니다.
    if any(marker in url for marker in ("nid.naver.com", "captcha")):
        return True
    try:
        body_text = page.locator("body").inner_text(timeout=2000)
        return any(marker in body_text for marker in CAPTCHA_MARKERS)
    except Exception:
        return False


def _clean_field(val: Any, keys: Tuple[str, ...]) -> str:
    """Normalize dict or string metadata fields into a clean single string."""
    if isinstance(val, dict):
        for k in keys:
            if val.get(k):
                return str(val[k]).strip()
        return ""
    if val is None:
        return ""
    return str(val).strip()


def _extract_restaurants_from_json(obj: Any, query: str, out: Dict[str, Dict[str, str]]) -> None:
    """Recursively extract restaurant place_id and clean metadata from Naver Map JSON."""
    if isinstance(obj, dict):
        pid = obj.get("id") or obj.get("placeId") or obj.get("place_id")
        name = obj.get("name") or obj.get("title")
        has_place_fields = any(
            k in obj
            for k in (
                "roadAddress",
                "address",
                "category",
                "businessCategory",
                "visitorReviewCount",
                "fullAddress",
            )
        )
        if pid and name and str(pid).isdigit() and len(str(pid)) >= 6 and has_place_fields:
            pid_str = str(pid)
            if pid_str not in out:
                cat = _clean_field(obj.get("category") or obj.get("businessCategory"), ("category", "name"))
                addr = _clean_field(
                    obj.get("roadAddress") or obj.get("address") or obj.get("fullAddress"),
                    ("roadAddress", "address", "formattedAddress"),
                )
                out[pid_str] = {
                    "place_id": pid_str,
                    "restaurant_name": re.sub(r"<[^>]+>", "", str(name)).strip(),
                    "category": cat,
                    "address": addr,
                    "query": query,
                    "source_url": f"https://pcmap.place.naver.com/restaurant/{pid_str}/home",
                }
        for val in obj.values():
            _extract_restaurants_from_json(val, query, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_restaurants_from_json(item, query, out)


def _normalize_review_item(item: Dict[str, Any], apply_pii_mask: bool) -> Optional[Dict[str, Any]]:
    """Extract rich review fields while masking PII and omitting author identifiers."""
    body = item.get("body") or item.get("content") or item.get("text")
    if not isinstance(body, str) or not body.strip():
        return None
    clean_body = re.sub(r"\s+", " ", body).strip()
    # 저장 전 전화번호/이메일 개인정보를 마스킹합니다.
    if apply_pii_mask:
        clean_body = mask_pii(clean_body)

    reply_raw = ""
    reply_obj = item.get("reply")
    if isinstance(reply_obj, dict):
        reply_raw = str(reply_obj.get("body") or reply_obj.get("content") or "").strip()
    elif isinstance(reply_obj, str):
        reply_raw = reply_obj.strip()
    if reply_raw:
        reply_raw = re.sub(r"\s+", " ", reply_raw).strip()
        if apply_pii_mask:
            reply_raw = mask_pii(reply_raw)

    voted_kw = []
    for kw in item.get("votedKeywords") or []:
        if isinstance(kw, dict) and kw.get("name"):
            voted_kw.append(str(kw["name"]))
        elif isinstance(kw, str):
            voted_kw.append(kw)

    media_list = item.get("media") or []
    media_count = len(media_list) if isinstance(media_list, list) else 0

    return {
        "text": clean_body,
        "owner_reply": reply_raw,
        "visit_date": str(item.get("visitDate") or item.get("created") or ""),
        "visit_count": item.get("visitCount"),
        "media_count": media_count,
        "voted_keywords": voted_kw,
    }


def _extract_reviews_from_json(
    obj: Any, out: List[Dict[str, Any]], apply_pii_mask: bool
) -> None:
    """Recursively extract rich visitor review objects from Naver Place GraphQL JSON."""
    if isinstance(obj, dict):
        if "visitorReviews" in obj and isinstance(obj["visitorReviews"], dict):
            for item in obj["visitorReviews"].get("items", []):
                if isinstance(item, dict):
                    norm = _normalize_review_item(item, apply_pii_mask)
                    if norm:
                        out.append(norm)
        for val in obj.values():
            _extract_reviews_from_json(val, out, apply_pii_mask)
    elif isinstance(obj, list):
        for item in obj:
            _extract_reviews_from_json(item, out, apply_pii_mask)


def load_existing_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load existing JSONL records if present."""
    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def export_reviews_csv(output_dir: str, reviews: List[Dict[str, Any]]) -> None:
    """Project collected_reviews.csv once from collected reviews."""
    cols = ["review_id", "place_id", "restaurant_name", "text"]
    rows = [{k: r.get(k, "") for k in cols} for r in reviews]
    pd.DataFrame(rows, columns=cols).to_csv(
        os.path.join(output_dir, "collected_reviews.csv"),
        index=False,
        encoding="utf-8-sig",
    )


# [Phase A] 네이버 지도 검색 결과에서 상권 음식점 목록과 place_id를 확보합니다.
def collect_district_restaurants(
    page: Page,
    query: str,
    max_restaurants: int,
    min_delay: float,
    max_delay: float,
) -> List[Dict[str, str]]:
    """Phase A: Search Naver Map for a commercial district and extract unique place_ids."""
    found: Dict[str, Dict[str, str]] = {}

    def on_response(resp: Response) -> None:
        url = resp.url
        if any(k in url for k in ("map.naver.com/p/api", "pcmap-api.place.naver.com", "/graphql")):
            try:
                if "application/json" in (resp.headers.get("content-type") or ""):
                    _extract_restaurants_from_json(resp.json(), query, found)
            except Exception:
                pass

    # 브라우저가 백그라운드에서 받는 API JSON 응답을 가로채는 리스너를 등록합니다.
    page.on("response", on_response)
    search_url = f"https://map.naver.com/p/search/{quote(query)}"
    print(f"[Phase A] Searching Naver Map: {search_url}")
    resp = page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
    if is_blocked_page(page, resp.status if resp else None):
        page.remove_listener("response", on_response)
        raise PermissionError(f"Blocked or CAPTCHA detected at {page.url}")

    polite_sleep(min_delay, max_delay)
    try:
        page.frame_locator("iframe#searchIframe").locator("#_pcmap_list_scroll_container").wait_for(
            timeout=10000
        )
    except Exception:
        pass

    for _ in range(6):
        if len(found) >= max_restaurants:
            break
        try:
            frame = page.frame_locator("iframe#searchIframe")
            container = frame.locator("#_pcmap_list_scroll_container")
            if container.count() > 0:
                container.evaluate("el => el.scrollBy(0, 1500)")
        except Exception:
            page.mouse.wheel(0, 1500)
        polite_sleep(min_delay, max_delay)

        try:
            links = page.frame_locator("iframe#searchIframe").locator('a[href*="/place/"]').all()
            for link in links:
                href = link.get_attribute("href") or ""
                m = re.search(r"/place/(\d{6,})", href)
                if m:
                    pid = m.group(1)
                    if pid not in found:
                        name = (link.inner_text() or "").strip().splitlines()[0]
                        found[pid] = {
                            "place_id": pid,
                            "restaurant_name": name or f"place_{pid}",
                            "category": "",
                            "address": "",
                            "query": query,
                            "source_url": f"https://pcmap.place.naver.com/restaurant/{pid}/home",
                        }
        except Exception:
            pass

    page.remove_listener("response", on_response)
    return list(found.values())[:max_restaurants]


def extract_rich_place_metadata(page: Page, place: Dict[str, str]) -> Dict[str, Any]:
    """Extract rich restaurant metadata from window.__APOLLO_STATE__."""
    pid = place["place_id"]
    meta: Dict[str, Any] = dict(place)
    try:
        apollo = page.evaluate(
            """(pid) => {
                const s = window.__APOLLO_STATE__ || {};
                const base = s['PlaceDetailBase:' + pid] || {};
                const stats = s['VisitorReviewStatsResult:' + pid] || {};
                return { base, stats };
            }""",
            pid,
        )
        base = apollo.get("base") or {}
        stats = apollo.get("stats") or {}
        if base:
            meta["category"] = meta.get("category") or str(base.get("category") or "")
            meta["address"] = meta.get("address") or str(base.get("address") or "")
            meta["road_address"] = str(base.get("roadAddress") or "")
            meta["visitor_review_count"] = base.get("visitorReviewsTotal")
            meta["blog_review_count"] = base.get("blogReviewsTotal")
            meta["coordinates"] = base.get("coordinate") or {}
            meta["business_hours"] = base.get("businessHours") or ""
        if stats:
            meta["keyword_stats"] = stats.get("analysis") or {}
    except Exception:
        pass
    return meta


# [필터칩 탐색] 리뷰 상단의 메뉴/특징 키워드 버튼을 탐지해 추가 수집 경로를 확보합니다.
def discover_filter_chips(page: Page, min_delay: float, max_delay: float) -> List[Dict[str, Any]]:
    """Discover menu/feature filter chips (label + integer count) above the review list."""
    try:
        expander = page.locator('a[role="button"]:has-text("더보기"), button:has-text("더보기")')
        for idx in range(expander.count()):
            btn = expander.nth(idx)
            txt = (btn.inner_text(timeout=500) or "").strip()
            if "펼쳐서" not in txt and btn.is_visible(timeout=500):
                btn.click()
                polite_sleep(min_delay * 0.5, max_delay * 0.5)
                break
    except Exception:
        pass

    chips: List[Dict[str, Any]] = []
    seen_labels: Set[str] = set()
    try:
        loc = page.locator('a[role="button"][aria-pressed]')
        for idx in range(loc.count()):
            raw = " ".join((loc.nth(idx).inner_text(timeout=500) or "").split())
            m = re.match(r"^(.+?)\s+(\d[\d,]*)$", raw)
            if not m:
                continue
            label = m.group(1).strip()
            count = int(m.group(2).replace(",", ""))
            if label and label not in seen_labels:
                seen_labels.add(label)
                chips.append({"label": label, "count": count})
    except Exception:
        pass
    return chips


# [필터칩 정렬] aspect-priority 전략에 따라 양·가격·청결·친절·분위기 관련 칩을 우선 정렬합니다.
def order_filter_chips(chips: List[Dict[str, Any]], chip_order: str) -> List[Dict[str, Any]]:
    """Order discovered filter chips according to selection strategy."""
    if chip_order == "default":
        return list(chips)
    if chip_order == "count-desc":
        return sorted(chips, key=lambda c: c["count"], reverse=True)
    if chip_order == "count-asc":
        return sorted(chips, key=lambda c: c["count"])
    # aspect-priority: prioritize chips matching under-represented ABSA keywords, then count desc
    return sorted(
        chips,
        key=lambda c: (
            sum(1 for kw in ASPECT_CHIP_KEYWORDS if kw in c["label"]),
            c["count"],
        ),
        reverse=True,
    )


def load_resume_state(
    reviews_jsonl_path: str, raw_places_path: str
) -> Tuple[Dict[str, int], Dict[Tuple[str, str], bool]]:
    """Load per-place unique review counts and last-known chip_expanded flags."""
    unique_counts: Dict[str, int] = {}
    if os.path.exists(reviews_jsonl_path):
        with open(reviews_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                pid = str(rec.get("place_id", ""))
                if pid:
                    unique_counts[pid] = unique_counts.get(pid, 0) + 1

    chip_expanded_map: Dict[Tuple[str, str], bool] = {}
    if os.path.exists(raw_places_path):
        with open(raw_places_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                pid = str(rec.get("place_id", ""))
                sort_ord = str(rec.get("sort_order", "latest"))
                if pid:
                    chip_expanded_map[(pid, sort_ord)] = bool(rec.get("chip_expanded", False))
    return unique_counts, chip_expanded_map


def _paginate_reviews(
    page: Page,
    captured: List[Dict[str, Any]],
    existing_texts: Set[str],
    max_reviews: int,
    min_delay: float,
    max_delay: float,
    max_scrolls: int = 20,
    throttle_state: Optional[Dict[str, int]] = None,
) -> None:
    """Scroll and click '펼쳐서 더보기' until ceiling, target, or stagnation."""
    prev_len = -1
    for _ in range(max_scrolls):
        if throttle_state and throttle_state.get("flagged"):
            throttle_state["flagged"] = 0
            attempt = throttle_state.get("consecutive", 0) + 1
            throttle_state["consecutive"] = attempt
            if attempt > 3:
                raise PermissionError(
                    f"Persistent soft-throttle (429/503) at {getattr(page, 'url', 'unknown')} after 3 backoff retries."
                )
            wait_sec = random.uniform(min_delay, max_delay) * (2 ** attempt)
            print(f"  [Throttle] API 429/503 detected; backing off {wait_sec:.1f}s (attempt {attempt}/3)...")
            time.sleep(wait_sec)

        total_unique = len(existing_texts | {r["text"] for r in captured})
        if total_unique >= max_reviews or total_unique == prev_len:
            break
        prev_len = total_unique
        page.mouse.wheel(0, 3500)
        polite_sleep(min_delay, max_delay)
        if is_blocked_page(page):
            raise PermissionError(f"Blocked or CAPTCHA detected at {page.url}")
        try:
            more_btn = page.locator(
                'a:has-text("펼쳐서 더보기"), button:has-text("펼쳐서 더보기")'
            ).first
            if more_btn.is_visible(timeout=1000):
                more_btn.click()
                polite_sleep(min_delay, max_delay)
            else:
                break
        except Exception:
            break


# [재실행 보호] 직전 차단 기록(block_state.json)이 15분 이내면 무리한 재접속을 막기 위해 대기/중단합니다.
def check_block_cooldown(
    block_state_path: str, cooldown_min: int, ignore_cooldown: bool
) -> None:
    """Exit cleanly if a recent block_state.json is within cooldown_min unless overridden."""
    if ignore_cooldown or cooldown_min <= 0 or not os.path.exists(block_state_path):
        return
    try:
        with open(block_state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        blocked_at = datetime.fromisoformat(state["blocked_at"])
        if blocked_at.tzinfo is None:
            blocked_at = blocked_at.replace(tzinfo=timezone.utc)
        elapsed_sec = (datetime.now(timezone.utc) - blocked_at).total_seconds()
        cooldown_sec = cooldown_min * 60
        if elapsed_sec < cooldown_sec:
            rem_min = (cooldown_sec - elapsed_sec) / 60.0
            print(
                f"[Cooldown] Recent block recorded at {state.get('blocked_at')} "
                f"({state.get('reason', 'unknown')}).\n"
                f"           Wait ~{rem_min:.1f} more min before retrying, "
                "or pass --ignore-block-cooldown to resume manually."
            )
            sys.exit(2)
    except SystemExit:
        raise
    except Exception:
        pass


def save_block_checkpoint(
    block_state_path: str, reason: str, last_place_id: str, total_unique_reviews: int
) -> None:
    """Persist structured block_state.json checkpoint on hard block/CAPTCHA."""
    payload = {
        "blocked_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "last_place_id": last_place_id,
        "total_unique_reviews": total_unique_reviews,
        "resume_hint": (
            "Wait at least 15 minutes, then re-run without --overwrite to smart-resume."
        ),
    }
    os.makedirs(os.path.dirname(block_state_path) or ".", exist_ok=True)
    with open(block_state_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# [속도 제한] 매장 완료마다 4~8초 대기, 10곳마다 20~35초 세션 휴식을 적용합니다.
def apply_place_cooldown(
    collected_in_run: int,
    idx: int,
    total_places: int,
    place_cooldown_min: float,
    place_cooldown_max: float,
    session_break_every: int,
    session_break_min: float,
    session_break_max: float,
) -> None:
    """Sleep inter-restaurant cooldown and periodic session rest breaks."""
    if idx >= total_places:
        return
    if session_break_every > 0 and collected_in_run > 0 and collected_in_run % session_break_every == 0:
        rest_sec = random.uniform(session_break_min, session_break_max)
        print(f"[Session Break] {collected_in_run} restaurants collected; resting {rest_sec:.1f}s...")
        time.sleep(rest_sec)
    else:
        polite_sleep(place_cooldown_min, place_cooldown_max)


# [Phase B] 단일 매장의 리뷰 탭을 열고 GraphQL 응답을 인터셉트해 구조화된 리뷰를 모읍니다.
def collect_place_reviews(
    page: Page,
    place: Dict[str, str],
    max_reviews: int,
    sort_order: str,
    min_delay: float,
    max_delay: float,
    apply_pii_mask: bool,
    use_filter_chips: bool = True,
    max_chips: int = 8,
    chip_order: str = "aspect-priority",
    max_scrolls_per_chip: int = 10,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Phase B: Collect rich place info, unfiltered reviews, and optional filter-chip reviews."""
    captured: List[Dict[str, Any]] = []
    throttle_state: Dict[str, int] = {"flagged": 0, "consecutive": 0}

    def on_response(resp: Response) -> None:
        url = resp.url
        if "pcmap-api.place.naver.com" in url or "/graphql" in url:
            if resp.status in (429, 503):
                throttle_state["flagged"] = 1
                return
            try:
                if "application/json" in (resp.headers.get("content-type") or ""):
                    _extract_reviews_from_json(resp.json(), captured, apply_pii_mask)
                    throttle_state["consecutive"] = 0
            except Exception:
                pass

    page.on("response", on_response)
    url = f"https://pcmap.place.naver.com/restaurant/{place['place_id']}/review/visitor"
    resp = page.goto(url, wait_until="domcontentloaded", timeout=30000)
    if is_blocked_page(page, resp.status if resp else None):
        page.remove_listener("response", on_response)
        raise PermissionError(f"Blocked or CAPTCHA detected at {page.url}")

    polite_sleep(min_delay, max_delay)
    rich_place = extract_rich_place_metadata(page, place)

    # Clear pre-sort SSR cache if switching to latest ('최신순')
    switched_sort = False
    if sort_order == "latest":
        try:
            sort_btn = page.locator('a.place_button_option:has-text("최신순")').first
            if sort_btn.is_visible(timeout=3000):
                captured.clear()
                sort_btn.click()
                switched_sort = True
                polite_sleep(min_delay, max_delay)
        except Exception:
            pass

    # If still recommended or sort button not switched, read initial SSR VisitorReview items
    if not switched_sort or not captured:
        try:
            apollo_items = page.evaluate(
                """() => {
                    const s = window.__APOLLO_STATE__ || {};
                    return Object.keys(s)
                        .filter(k => k.startsWith('VisitorReview:'))
                        .map(k => s[k])
                        .filter(Boolean);
                }"""
            )
            for item in apollo_items or []:
                if isinstance(item, dict):
                    norm = _normalize_review_item(item, apply_pii_mask)
                    if norm:
                        captured.append(norm)
        except Exception:
            pass

    seen_texts: Set[str] = set()
    _paginate_reviews(
        page,
        captured,
        seen_texts,
        max_reviews,
        min_delay,
        max_delay,
        max_scrolls=20,
        throttle_state=throttle_state,
    )

    all_raw_items: List[Dict[str, Any]] = []
    pass_seen: Set[str] = set()
    for item in captured:
        if item["text"] not in pass_seen:
            pass_seen.add(item["text"])
            seen_texts.add(item["text"])
            tagged = dict(item)
            tagged["sort_order"] = sort_order
            tagged["filter_chip"] = "all"
            all_raw_items.append(tagged)

    filter_chips = discover_filter_chips(page, min_delay, max_delay)
    rich_place["filter_chips"] = filter_chips
    rich_place["sort_order"] = sort_order

    if use_filter_chips and len(seen_texts) < max_reviews and filter_chips:
        ordered_chips = order_filter_chips(filter_chips, chip_order)[:max_chips]
        for chip in ordered_chips:
            if len(seen_texts) >= max_reviews:
                break
            chip_label = chip["label"]
            try:
                chip_btn = page.locator(
                    f'a[role="button"][aria-pressed]:has-text("{chip_label}")'
                ).first
                if not chip_btn.is_visible(timeout=1500):
                    continue
                captured.clear()
                chip_btn.click()
                polite_sleep(min_delay, max_delay)
                if is_blocked_page(page):
                    page.remove_listener("response", on_response)
                    raise PermissionError(f"Blocked or CAPTCHA detected at {page.url}")
                if chip_btn.get_attribute("aria-pressed") != "true":
                    continue

                _paginate_reviews(
                    page,
                    captured,
                    seen_texts,
                    max_reviews,
                    min_delay,
                    max_delay,
                    max_scrolls=max_scrolls_per_chip,
                    throttle_state=throttle_state,
                )

                chip_seen: Set[str] = set()
                for item in captured:
                    if item["text"] not in chip_seen:
                        chip_seen.add(item["text"])
                        seen_texts.add(item["text"])
                        tagged = dict(item)
                        tagged["sort_order"] = sort_order
                        tagged["filter_chip"] = chip_label
                        all_raw_items.append(tagged)

                if chip_btn.get_attribute("aria-pressed") == "true":
                    chip_btn.click()
                    polite_sleep(min_delay * 0.5, max_delay * 0.5)
            except PermissionError:
                raise
            except Exception:
                continue
        rich_place["chip_expanded"] = True
    else:
        rich_place["chip_expanded"] = (
            (len(seen_texts) >= max_reviews) or (not filter_chips) or (not use_filter_chips)
        )

    page.remove_listener("response", on_response)
    return rich_place, all_raw_items


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for 00_collect_naver.py."""
    parser = argparse.ArgumentParser(
        description="Stage 0: Two-phase Naver Map place_id + rich Naver Place review collector."
    )
    parser.add_argument(
        "--stage", type=str, choices=["all", "places-only", "reviews-only"], default="all"
    )
    parser.add_argument("--query", type=str, default=None, help="Commercial district query")
    parser.add_argument("--db", type=str, default=DEFAULT_DB_PATH, help="SQLite database path")
    parser.add_argument("--output-dir", type=str, default="data/collected", help="Directory for block_state.json")
    parser.add_argument("--max-restaurants", type=int, default=20)
    parser.add_argument("--max-reviews-per-place", type=int, default=200)
    parser.add_argument("--sort", type=str, choices=["latest", "recommended"], default="latest")
    parser.add_argument("--use-filter-chips", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-chips", type=int, default=8)
    parser.add_argument(
        "--chip-order",
        type=str,
        choices=["default", "count-desc", "count-asc", "aspect-priority"],
        default="aspect-priority",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--mask-pii", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-delay", type=float, default=1.5)
    parser.add_argument("--max-delay", type=float, default=3.0)
    parser.add_argument("--place-cooldown-min", type=float, default=4.0)
    parser.add_argument("--place-cooldown-max", type=float, default=8.0)
    parser.add_argument("--session-break-every", type=int, default=10)
    parser.add_argument("--session-break-min", type=float, default=20.0)
    parser.add_argument("--session-break-max", type=float, default=35.0)
    parser.add_argument("--max-scrolls-per-chip", type=int, default=10)
    parser.add_argument("--block-cooldown-min", type=int, default=15)
    parser.add_argument("--ignore-block-cooldown", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.stage in ("all", "places-only") and not args.query:
        parser.error("--query is required when --stage is 'all' or 'places-only'.")
    if args.max_delay < args.min_delay:
        parser.error("--max-delay must be >= --min-delay.")
    if args.place_cooldown_max < args.place_cooldown_min:
        parser.error("--place-cooldown-max must be >= --place-cooldown-min.")
    if args.session_break_max < args.session_break_min:
        parser.error("--session-break-max must be >= --session-break-min.")
    return args


# [진입점] Phase A/B 실행 및 매장 단위로 짧은 SQLite UPSERT 커밋을 수행합니다.
def main() -> None:
    """Run two-phase Naver Map/Place collection with direct SQLite persistence."""
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    init_db(args.db)
    block_state_path = os.path.join(args.output_dir, "block_state.json")
    check_block_cooldown(block_state_path, args.block_cooldown_min, args.ignore_block_cooldown)

    # SQLite 모드에서 --overwrite는 DB를 지우지 않고 스킵 캐시만 우회해 UPSERT 갱신합니다.
    if args.overwrite:
        print("[Overwrite] Bypassing reviews_collected_at skip-cache; existing DB rows will be updated via UPSERT.")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=args.headless, args=["--lang=ko-KR"])
        context = browser.new_context(
            locale="ko-KR",
            user_agent=(
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 900},
        )
        page = context.new_page()

        current_place_id = ""
        try:
            if args.stage in ("all", "places-only"):
                new_places = collect_district_restaurants(
                    page, args.query, args.max_restaurants, args.min_delay, args.max_delay
                )
                conn = get_connection(args.db)
                try:
                    # Phase A 결과를 DB에 저장해 search_queries를 누적 병합합니다.
                    upserted_places = upsert_restaurants(conn, new_places, query=args.query)
                    stats = get_db_stats(conn)
                finally:
                    conn.close()
                print(
                    f"[Saved] Upserted {upserted_places} restaurants into {args.db} "
                    f"(total restaurants: {stats['restaurants']})"
                )
                if args.stage == "places-only":
                    browser.close()
                    return
                target_ids = [str(pl["place_id"]) for pl in new_places if pl.get("place_id")]
                conn = get_connection(args.db)
                try:
                    places = get_restaurants(
                        conn,
                        place_ids=target_ids,
                        only_uncollected=not args.overwrite,
                    )
                finally:
                    conn.close()
            else:
                conn = get_connection(args.db)
                try:
                    stats = get_db_stats(conn)
                    if stats["restaurants"] == 0:
                        print(f"[ERROR] No restaurants found in {args.db}. Run with --stage places-only first.")
                        browser.close()
                        sys.exit(1)
                    places = get_restaurants(conn, only_uncollected=not args.overwrite)[: args.max_restaurants]
                finally:
                    conn.close()
                print(
                    f"[Phase B] Selected {len(places)} restaurants from {args.db} "
                    f"(total restaurants: {stats['restaurants']}, overwrite={args.overwrite})"
                )

            collected_in_run = 0
            for idx, place in enumerate(places, start=1):
                pid = str(place["place_id"])
                current_place_id = pid
                if not args.overwrite and place.get("reviews_collected_at"):
                    print(f"[{idx}/{len(places)}] Skipping already collected ({pid})")
                    continue

                print(
                    f"[{idx}/{len(places)}] Collecting ({args.sort}, chips={args.use_filter_chips}) for "
                    f"{place['restaurant_name']} ({pid})..."
                )
                rich_place, rich_items = collect_place_reviews(
                    page,
                    place,
                    args.max_reviews_per_place,
                    args.sort,
                    args.min_delay,
                    args.max_delay,
                    args.mask_pii,
                    use_filter_chips=args.use_filter_chips,
                    max_chips=args.max_chips,
                    chip_order=args.chip_order,
                    max_scrolls_per_chip=args.max_scrolls_per_chip,
                )

                review_records: List[Dict[str, Any]] = []
                for item in rich_items:
                    key = f"{pid}::{item['text']}"
                    rid = f"{pid}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:12]}"
                    review_records.append(
                        {
                            "review_id": rid,
                            "place_id": pid,
                            "restaurant_name": place["restaurant_name"],
                            **item,
                        }
                    )

                conn = get_connection(args.db)
                try:
                    upsert_restaurants(
                        conn,
                        [rich_place],
                        query=args.query,
                        mark_reviews_collected=True,
                    )
                    # Phase B 수집 완료 후 짧은 트랜잭션으로 리뷰를 DB에 저장합니다.
                    upserted_rev, stale_cnt = upsert_reviews(conn, review_records)
                    stats = get_db_stats(conn)
                finally:
                    conn.close()

                collected_in_run += 1
                print(
                    f"  -> Upserted {upserted_rev} reviews (stale_marked={stale_cnt}, "
                    f"DB total reviews: {stats['reviews']})"
                )
                apply_place_cooldown(
                    collected_in_run,
                    idx,
                    len(places),
                    args.place_cooldown_min,
                    args.place_cooldown_max,
                    args.session_break_every,
                    args.session_break_min,
                    args.session_break_max,
                )

        except PermissionError as exc:
            conn = get_connection(args.db)
            try:
                total_revs = get_db_stats(conn)["reviews"]
            finally:
                conn.close()
            save_block_checkpoint(block_state_path, str(exc), current_place_id, total_revs)
            print(
                f"\n[BLOCKED] {exc}\n"
                f"          Saved checkpoint -> {block_state_path}\n"
                f"          DB currently holds {total_revs} unique reviews before halting.\n"
                "          No anti-bot/CAPTCHA bypass attempted."
            )
            browser.close()
            sys.exit(2)

        browser.close()

    if os.path.exists(block_state_path):
        os.remove(block_state_path)
    conn = get_connection(args.db)
    try:
        stats = get_db_stats(conn)
    finally:
        conn.close()
    print(
        f"[Done] Collection complete: {stats['reviews']} total unique reviews across "
        f"{stats['restaurants']} restaurants in {args.db}"
    )


if __name__ == "__main__":
    main()
