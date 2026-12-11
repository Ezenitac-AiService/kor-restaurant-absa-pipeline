# 한국어 음식점 리뷰 속성 기반 감성 분석(ABSA) 파이프라인 교안

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![SQLite 3.53 WAL](https://img.shields.io/badge/SQLite-3.53%20WAL-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![License: MIT (Educational AS-IS)](https://img.shields.io/badge/License-MIT%20(Educational%20AS--IS)-green.svg)](LICENSE)
[![Educational Use](https://img.shields.io/badge/Purpose-Educational%20%26%20Research-blue.svg)](#라이선스-및-이용-조건)
[![No Maintenance](https://img.shields.io/badge/Maintenance-None%20(AS--IS)-lightgrey.svg)](LICENSE)

로컬 LLM(**Gemma 4 12B QAT**)의 구조화 라벨링(Teacher)과 경량 한국어 인코더(**KcELECTRA-base-v2022**) 파인튜닝(Student)을 결합하고, **SQLite WAL 저장소**로 중복·갱신·증분 학습/분석을 관리하는 **6속성 × 4클래스 한국어 음식점 리뷰 ABSA(Aspect-Based Sentiment Analysis)** 교육용 파이프라인입니다.

> [!IMPORTANT]
> **교육·연구 목적 및 법적 준수 안내 (Educational & Research Use Only)**
> - 본 저장소는 머신러닝·NLP 파이프라인 학습 및 교안 목적으로만 제공됩니다.
> - 수집 모듈(`00_collect_naver.py`)을 사용할 경우 대상 서비스(네이버 등)의 이용약관과 대한민국 저작권법(데이터베이스 제작자 권리)·부정경쟁방지법·정보통신망법을 반드시 준수해야 하며, 상업적 대량 수집이나 CAPTCHA/접근 제한 우회는 엄격히 금지됩니다.
> - 본 공개 저장소에는 실제 크롤링된 매장/리뷰 원문 데이터(`data/absa.db`, `data/collected/`)가 전혀 포함되어 있지 않으며, 훈련생 실습에는 자체 제작한 가상 샘플(`data/sample_reviews.csv`)을 사용하도록 설계되었습니다.

---

## 1. 문제 정의: 6속성 × 4클래스 ABSA

일반 감성 분석이 리뷰 전체를 `"긍정/부정"` 1개로만 분류하는 것과 달리, ABSA는 리뷰 안의 **6가지 음식점 핵심 속성**별로 **4가지 감성 상태**를 동시에 분류합니다.

- **6개 속성(Aspects)**: `taste`(맛), `portion`(양), `price`(가격), `cleanliness`(청결도), `atmosphere`(분위기), `kindness`(친절도)
- **4개 클래스(Labels)**: `not_mentioned`(언급 없음), `positive`(긍정), `negative`(부정), `mixed`(복합)

---

## 2. 전체 파이프라인 아키텍처

```mermaid
flowchart TD
    S["가상 샘플 CSV (data/sample_reviews.csv)"] --> M["migrate_to_sqlite.py (--sample-csv)"]
    N["00_collect_naver.py (선택: Playwright 수집)"] --> DB[("SQLite WAL Store (data/absa.db)")]
    M --> DB
    DB --> P["05_prioritize_and_augment.py (60:40 priority_score)"]
    P --> DB
    DB --> L["01_label_ollama.py (Gemma 4 12B QAT -> e4b 폴백)"]
    L --> DB
    DB --> B["04_budget_analysis.py (분포 진단 & 학습 곡선)"]
    DB --> T["02_train_electra.py (KcELECTRA 6-Head 학습)"]
    P -. "학습 전용 합성 증강 (DB 격리)" .-> AUG["augmented_reviews.jsonl"]
    AUG -.-> T
    T --> CKPT["best_electra_absa.pt"]
    DB --> A["03_analyze_reviews.py (전체/증분 추론)"]
    CKPT --> A
    A --> DB
    A --> RPT["outputs/analysis/ (매장별 요약 리포트)"]
    DB --> AUD["07_audit_mvp.py (읽기 전용 9대 관점 감사)"]
    CKPT --> AUD
    RPT --> AUD
```

---

## 3. MVP 실증 및 9대 관점 감사 성과

실제 실증 환경(RTX 3060 12GB, `5,829`건 리뷰 / `1,652`건 라벨 / `31`개 매장) 기준 검증 결과는 [audit_report.md](outputs/audit/audit_report.md)에서 확인할 수 있습니다.

| 평가 항목 | 검증 결과 |
|-----------|-----------|
| **데이터 정합성 (`Consistency`/`Conflict`)** | 외래키 오류 `0건`, 요약 집계 불일치 `0건`, 합성 데이터 DB 유입 `0건`, 분할 누수 `0건` |
| **테스트 정확도 (`02_train_electra.py`)** | 실데이터 홀드아웃(`248건`) 평균 정확도 **`95.03%`**, 4클래스 Macro-F1 `0.6066` |
| **추론 가속비 (`Efficiency`)** | Stage 1 LLM (`2.0s/건`) 대비 Stage 3 KcELECTRA (`395.65건/s`) **약 791.3배 가속** |
| **실행 가치 (`Value`)** | 분석 매장 `25/31곳 (80.7%)`에서 부정/복합 개선 신호 포착 |

---

## 4. 빠른 시작 (Quickstart: 크롤링 없이 안전 실습)

### 사전 환경 준비
```bash
# 1) Python 의존성 설치 (uv 권장)
uv sync

# 2) (선택) 00_collect_naver.py 실습 시에만 브라우저 바이너리 설치
uv run playwright install chromium

# 3) Ollama 로컬 LLM 모델 준비 (1단계 라벨링 / 증강용)
ollama pull gemma4:12b-it-qat
ollama pull gemma4:e4b-it-qat
```

### 가상 샘플(`data/sample_reviews.csv`)로 전체 파이프라인 완주하기
```bash
# 1) 가상 샘플 60건을 SQLite(data/absa.db)에 적재
uv run migrate_to_sqlite.py --sample-csv data/sample_reviews.csv

# 2) 60:40 우선순위 배치 마킹 + Gemma 4 초기 라벨링
uv run 05_prioritize_and_augment.py --mode prioritize --db data/absa.db --target-total 60
uv run 01_label_ollama.py --db data/absa.db --limit 60

# 3) 데이터 분포 진단 및 KcELECTRA 파인튜닝
uv run 04_budget_analysis.py --db data/absa.db --mode diagnose --min-per-class 10
uv run 02_train_electra.py --db data/absa.db --epochs 10 --class-weights

# 4) 전체 리뷰 추론 리포트 생성 및 읽기 전용 9대 관점 감사
uv run 03_analyze_reviews.py --db data/absa.db --model-dir outputs/model --output-dir outputs/analysis
uv run 07_audit_mvp.py --db data/absa.db --model-dir outputs/model --analysis-dir outputs/analysis

# 5) 단위/통합 테스트 실행
uv run python -m unittest discover -s tests -v
```

---

## 5. 교안 목차 (`.py` ↔ `.md` 1:1 매칭)

| 단계 | 파이썬 모듈 | 교안 문서 | 핵심 학습 내용 |
|------|-------------|-----------|----------------|
| **공통** | [`absa_common.py`](absa_common.py) | [공통 모듈 및 Multi-Head 모델](docs/absa_common.md) | 6×4 상수, PII 마스킹, 누수 방지 데이터 분할, `MultiHeadElectraClassifier` |
| **저장소** | [`absa_db.py`](absa_db.py) | [SQLite WAL 저장소 설계](docs/absa_db.md) | `WAL` 모드, `ON CONFLICT DO UPDATE`, `text_hash` 기반 `is_stale` 전파 |
| **이관** | [`migrate_to_sqlite.py`](migrate_to_sqlite.py) | [샘플 적재 및 데이터 이관](docs/migrate_to_sqlite.md) | `--sample-csv` 실습 적재, 멱등성 JSONL 마이그레이션, 온디맨드 Export |
| **0단계** | [`00_collect_naver.py`](00_collect_naver.py) | [2단계 수집기 및 차단 방어](docs/00_collect_naver.md) | Phase A/B 분리, API 인터셉션, 필터칩 순회, 쿨다운·차단 체크포인트 |
| **1단계** | [`01_label_ollama.py`](01_label_ollama.py) | [Gemma 4 구조화 실버 라벨링](docs/01_label_ollama.md) | Structured JSON Schema 강제, 12B→e4b 폴백, VRAM 언로드 |
| **2단계** | [`02_train_electra.py`](02_train_electra.py) | [KcELECTRA 파인튜닝](docs/02_train_electra.md) | 클래스 가중치(`max=5.0`), `bf16 AMP`, 조기 종료, 오답 분석 |
| **3단계** | [`03_analyze_reviews.py`](03_analyze_reviews.py) | [버전·증분 추론 및 리포트](docs/03_analyze_reviews.md) | `AnalysisRun` 이력 관리, `--incremental` 추론, 매장별 집계 |
| **4단계** | [`04_budget_analysis.py`](04_budget_analysis.py) | [라벨링 예산 진단 및 학습 곡선](docs/04_budget_analysis.md) | 6×4 희소 슬롯 진단, RTX 3060 소요 시간 예측, 점진적 학습 곡선 |
| **5단계** | [`05_prioritize_and_augment.py`](05_prioritize_and_augment.py) | [60:40 우선 선별 및 합성 증강](docs/05_prioritize_and_augment.md) | 부정/복합 단서 60% + 무작위 40% 혼합, 학습 전용 합성 데이터 격리 |
| **6단계** | [`06_collect_until_target.py`](06_collect_until_target.py) | [목표 달성 자동 루프 오케스트레이터](docs/06_collect_until_target.md) | `00→05→01→04→05` 반복 제어 및 조기 종료 조건 |
| **7단계** | [`07_audit_mvp.py`](07_audit_mvp.py) | [9대 관점 MVP 종합 감사](docs/07_audit_mvp.md) | 일관성·모순·오류·충돌·성능·최신성·가치·효율·교안 난이도 3자 절충 평가 |

---

## 라이선스 및 이용 조건

- 본 프로젝트는 **[MIT License](LICENSE)** 를 기반으로 **교육·학습 목적의 자유 이용**이 허용됩니다.
- 본 자료와 코드는 **"있는 그대로(AS-IS)"** 배포되며, **어떠한 보증(Warranty)이나 지속적인 유지보수(Maintenance)·기술 지원도 제공하지 않습니다.**
