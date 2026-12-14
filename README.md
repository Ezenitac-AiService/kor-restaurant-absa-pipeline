# 한국어 음식점 리뷰 속성 기반 감성 분석(ABSA) 파이프라인 교안

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![SQLite 3.53 WAL](https://img.shields.io/badge/SQLite-3.53%20WAL-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![License: MIT (Educational AS-IS)](https://img.shields.io/badge/License-MIT%20(Educational%20AS--IS)-green.svg)](LICENSE)
[![Educational Use](https://img.shields.io/badge/Purpose-Educational%20%26%20Research-blue.svg)](#라이선스-및-이용-조건)
[![No Maintenance](https://img.shields.io/badge/Maintenance-None%20(AS--IS)-lightgrey.svg)](LICENSE)

로컬 LLM(**Gemma 4 12B QAT**)의 구조화 라벨링(Teacher)과 경량 한국어 인코더(**KcELECTRA-base-v2022**) 파인튜닝(Student)을 결합하고, **SQLite WAL 저장소**로 중복·갱신·증분 학습/분석을 관리하는 **6속성 × 4클래스 한국어 음식점 리뷰 ABSA(Aspect-Based Sentiment Analysis)** 교육용 파이프라인입니다.

> [!IMPORTANT]
> **교안의 목적과 목표 범위 (Transfer Learning & Knowledge Distillation)**
> - 본 저장소는 **전이학습(Transfer Learning)과 지식 증류(Knowledge Distillation)**를 통해 무거운 교사 LLM(`Gemma 4 12B QAT`)의 판단을 경량 인코더(`KcELECTRA-base-v2022`)로 옮겨 **실용적인 추론 속도(`~827배` 가속)와 재현 가능한 파이프라인**을 구현하는 과정을 가르치는 **교육용 교안**입니다.
> - 따라서 완성 모델의 **절대 정확도 80~90% 달성은 본 교안의 목표가 아니며**, 추가 데이터 확보와 성능 고도화는 훈련생이 직접 프로젝트를 수행하며 달성해야 할 과제입니다.

> [!IMPORTANT]
> **교육·연구 목적 및 법적 준수 안내 (Educational & Research Use Only)**
> - 본 저장소는 머신러닝·NLP 파이프라인 학습 및 교안 목적으로만 제공됩니다.
> - 수집 모듈(`00_collect_naver.py`)은 **강사 시연·참고용 부록**입니다. 네이버 등 대상 플랫폼의 이용약관은 CAPTCHA/접근 제한 우회 여부와 무관하게 **사전 허락 없는 매크로·로봇·스크래퍼 등 자동화 수단을 통한 수집 시도 자체를 금지**하며, 국내 민사 판례에서도 무단 크롤링 DB에 대한 손해배상 및 데이터 삭제 명령이 인정된 바 있습니다. 허락 없는 실서비스 수집은 엄격히 금지합니다.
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

실제 실증 환경(RTX 3060 12GB, 정제 후 `5,505`건 리뷰 / `2,541`건 유효 라벨 / `31`개 분석 매장) 기준 검증 결과는 [audit_report.md](outputs/audit/audit_report.md)에서 확인할 수 있습니다.

| 평가 항목 | 검증 결과 |
|-----------|-----------|
| **핵심 분류 성능 (`02_train_electra.py`)** | 실데이터 홀드아웃(`287건`, `random` 전용·층화 분할) **4클래스 Macro-F1 `0.6346`**, **Balanced Accuracy `79.23%`** (참고: 평균 정확도 `96.69%`) |
| **데이터 정합성 (`Consistency`/`Conflict`)** | `schema_v=2`, 단문(`10자 미만`) `0건`, 외래키 오류 `0건`, 요약 집계 불일치 `0건`, 합성 데이터 DB 유입 `0건`, 분할 누수 `0건` |
| **추론 모드 일치도 비교 (`08_compare_think_mode.py`)** | 홀드아웃 `287건` `think=False` vs `think=True` 비교(`empty_thinking_count=0`, 평균 `15.85초/건`, 완전 일치율 `88.15%`, 속성별 `kappa=0.8389~0.9684`) + 고가치 `500건` 선별 재라벨링 후 `05→02→03→07` 재학습·재감사 |
| **추론 가속비 (`Efficiency`)** | Stage 1 LLM (`2.0s/건`, `think=false` 순차) 대비 Stage 3 KcELECTRA (`413.5건/s`, `batch_size=64`) **약 827.0배 가속** |
| **실행 가치 (`Value`)** | 고신뢰(`conf>=0.70`) 부정/복합 리뷰 비율 기준 위험 매장 **`15/31곳 (48.4%)`** 포착 (원시 `>=1건` 기준 `28/31곳`) |

> [!NOTE]
> **성능 수치 해석 시 반드시 알아야 할 3가지 단서 (Caveats)**
> 1. **실버 라벨(Silver Label) & 학습 데이터 구성 단서**: 테스트 정답은 사람이 직접 단 골드 라벨이 아니라 `Gemma 4 12B QAT`가 생성한 자동 라벨이므로 "교사 LLM과 학생 ELECTRA의 일치도"에 가깝습니다 (`2,541건` 실라벨 중 초기 `1,487건` 레거시 `random`, 신규 `1,054건` `60:40` 추적; 선별 `500건`은 `--think` 재라벨링 후 `05→02→03→07` 재학습 완료). 또한 학습셋(`train=3,763건`)에는 **실데이터 `1,965건` 외에 학습 전용 합성 증강 데이터 `1,798건`이 포함**되어 있으며, `val=286건`·`test=287건`은 순수 실데이터만 사용합니다.
> 2. **다수 클래스(`not_mentioned`) 착시 & 등장 클래스 상한**: 전체 정확도 `96.69%`는 대부분 `not_mentioned`를 맞힌 결과입니다. 테스트셋(`287건`) 내 희소 표본(`negative 1~2건`, `mixed 0~3건`, `n<10`) 중 표본 0건인 `mixed` 4개 속성을 0점으로 포함한 값이 **4클래스 `Macro-F1` (`0.6346`)**이며, 실제 등장한 클래스만 평균한 상한은 **`0.7801`**입니다. 또한 테스트셋 구성이 직전(`248건`, `0.6974`)에서 바뀌었으므로 두 수치는 직접 비교할 수 없습니다. (선별 재라벨링 후보 추출은 `08_compare_think_mode.py --export-relabel-candidates`로 재현 가능하며 `--exclude-split test`로 테스트셋 제외도 선택할 수 있습니다.)
> 3. **비교 조건이 다른 가속비**: `827.0배` 가속은 LLM(`think=false`)이 1건씩 순차 추론한 속도와 ELECTRA가 64건씩 묶어(Batch=64) 추론한 속도를 비교한 수치입니다. (`--think` 사용 시 교사 추론은 평균 `15.85초/건`)

### 3.1 추론 모드(`--think`) 적용 평가: 좋은 점 vs 한계점

| 구분 | 핵심 관찰 내용 | 근거 수치 (`eval_report.json` / `audit_report.md`) |
|------|----------------|---------------------------------------------------|
| **좋은 점 (강점)** | **희소 클래스 재현율 대폭 개선**: 선별 `500건` `--think` 재라벨링 + 재증강·재학습 후 균형 정확도와 Macro-F1이 크게 상승 | `Balanced Accuracy` **`65.51% → 79.23%` (`+13.72%p`)**, `Mean Macro-F1` **`0.5425 → 0.6346` (`+0.0921`)**, `Accuracy` `96.69%` |
| **좋은 점 (강점)** | **추론 모드 안정성·주요 부정 포착**: Ollama `0.40.21`에서 JSON Schema와 `think=True` 병용이 100% 동작했고, 일부 희소 부정/복합 포착 확인 | `empty_thinking_count = 0` (`287건`, 평균 `15.85초/건`, 완전 일치율 `88.15%`, `kappa 0.8389~0.9684`), `portion`·`cleanliness` 부정 F1 `1.0000`, `kindness` 부정 `0.8000`, `taste` 복합 `0.4444` |
| **좋은 점 (강점)** | **무결성·보수적 가치 필터 확보**: 분할 누수 없이 홀드아웃 불일치율 분리 집계 및 고신뢰(`conf>=0.70`) 위험 매장 산출 | `fk_err=0`, `summary_mismatch=0`, `synthetic_in_db=0`, `split_overlap=0`, 홀드아웃 불일치율 `17.4%` (전체 `4.1%`), 위험 매장 `15/31곳 (48.4%)` |
| **한계점** | **극희소 표본(`n<10`) 및 `0.0` F1 슬롯 잔존**: 테스트셋(`287건`) 내 `negative` `1~2건`, `mixed` `0~3건`뿐이라 일부 속성이 `0.0`이고 통계적 신뢰구간이 넓음 | `taste` 부정(`2건`), `price` 부정(`1건`), `atmosphere` 복합(`1건`) 및 4개 속성 `mixed`(`0건`) F1 `0.0000`, `slots<30 = 12`, `slots<100 = 12` (`readiness_tier=insufficient`) |
| **한계점** | **실버 라벨 상한 & 부분 적용**: 테스트 정답 자체가 `Gemma 4` 실버 라벨이며, 추론 속도 제약(`~15.85초/건`)으로 전체 `2,541건` 중 `500건`만 `--think`로 보강됨 | `gemma4:12b-it-qat` `2,041건` + `gemma4:12b-it-qat+think` `500건` (절대 정확도는 사람 골드 라벨 검수 필요) |

### 3.2 한계 극복을 위한 우선순위 개선 방안

1. **사람 골드 라벨 검수(200~300건)**: `08_compare_think_mode.py`가 생성한 `outputs/teacher2/disagreements_for_review.csv`의 `*_gold` 컬럼과 무작위 표본을 2인 교차 검수(`Cohen's kappa`)하여 교사·학생 모델의 절대 정확도를 측정합니다.
2. **약한 희소 슬롯 집중 보강 (`readiness_tier` 상향)**: `04_budget_analysis.py`로 부족 슬롯(`taste`·`price` 부정, `atmosphere` 등 `mixed`)을 확인한 뒤 `05_prioritize_and_augment.py`로 부정/복합 단서 리뷰를 추가 확보해 `pilot-ready`(`>=300건`, 최소 극성 `>=15건`) 및 `production-ready`(`>=1000건`, `slots<100 = 0`)를 달성합니다.
3. **비혼잡 시간대 `--think` 점진 확대**: 공용 팀 서버 유휴 시간대에 `01_label_ollama.py --think --overwrite --ids-file ...`로 나머지 불일치·무작위 구간을 추가 재라벨링합니다.
4. **표본 확보 후 임계값·손실 튜닝**: 속성별 `negative`/`mixed` 테스트 표본이 `n >= 10` 이상 확보된 뒤 클래스별 확률 임계값 보정이나 손실 가중치 튜닝을 진행합니다.

### 3.3 의도적 범위 제외 및 타당성 (Scope Boundaries & Rationale)

외부 검토에서 제안된 항목 중 아래 두 가지는 **교안의 교육 목적과 범위**를 기준으로 의도적으로 기본 구현에서 제외했습니다.

| 제외 항목 | 제외 근거 및 타당성 |
|---|---|
| **완성 모델 절대 정확도 80~90% 목표 설정** | 본 교안은 **전이학습·지식 증류(`2.0초/건 → 413.5건/s`, `~827배` 가속)** 파이프라인이 실제로 작동함을 증명하는 것이 목적이며, 도메인 특화 데이터 확충·하이퍼파라미터 튜닝을 통한 고성능 달성은 훈련생이 직접 수행할 프로젝트 목표입니다. |
| **100~200건 사람 골드 도전 세트 / 불일치 34건 필수 검수 차단** | `08_compare_think_mode.py`가 이미 `disagreements_for_review.csv` (`*_gold` 컬럼)를 생성하므로, 사람 골드 라벨 검수 및 희소 클래스 전용 도전 세트 구축은 **수업 중 2인 1조 실습 또는 훈련생 심화 과제**로 남겨두는 것이 교육적으로 적절합니다. |

> 상세한 속성별 F1 표와 실행 커맨드는 [8단계: 추론 모드 비교 (`docs/08_compare_think_mode.md`)](docs/08_compare_think_mode.md)에서 확인할 수 있습니다.

---

## 4. 빠른 시작 (Quickstart: 크롤링 없이 안전 실습)

### 실행 환경 가이드 (Ubuntu + RTX 3060 12GB 팀 공용 서버 기준)

| 항목 | 권장 운영 방식 | 주의사항 |
|---|---|---|
| **기본 실행 환경** | **Ubuntu + NVIDIA RTX 3060 12GB** (드라이버 `>= 580`, 최대 5인 공용 팀 서버) | `uv sync` 실행 시 Linux CUDA 13.2 PyTorch 2.15가 설치되며, Ampere(CC 8.6) 기반 `bf16` AMP를 네이티브로 사용합니다. |
| **공용 Ollama 모델 유지** | `01_label_ollama.py` · `05_prioritize_and_augment.py` 기본값 `--no-unload-after` | 공용 서버에는 `gemma4:12b-it-qat`(및 `bge-m3` 등)이 상주하므로 기본값은 모델을 언로드하지 않습니다. (`e4b` 폴백은 로컬에 `gemma4:e4b-it-qat`이 설치된 경우에만 동작) |
| **공용 VRAM OOM 회피** | `02_train_electra.py --batch-size 8` 또는 `16` 사용, 또는 팀원 간 학습 시간대 조율 | 다른 팀원이 `gemma4:12b-it-qat`을 사용 중일 때 `ollama stop`을 실행하지 마세요. 배치 크기를 `8`~`16`으로 줄이거나 `nvidia-smi`로 여유 VRAM을 확인한 뒤 실행하세요. |
| **SQLite DB 위치** | `data/absa.db`는 반드시 **서버 로컬 디스크**(각자 홈 로컬 경로)에 생성 | SQLite WAL 모드는 NFS/SMB 같은 **네트워크 파일시스템에서 동작하지 않습니다.** 또한 동시 읽기는 가능하지만 쓰기는 한 번에 1건만 허용됩니다. |

### 사전 환경 준비
```bash
# 1) Python 의존성 설치 (Ubuntu 서버, uv 권장)
uv sync

# 2) (선택) 00_collect_naver.py 강사용 부록 시연 시에만 브라우저 바이너리 설치
uv run playwright install chromium

# 3) Ollama 모델 확인 (팀 공용 서버에는 gemma4:12b-it-qat 기본 제공)
ollama list
```

### 가상 샘플(`data/sample_reviews.csv`, 300건)로 전체 파이프라인 완주하기
```bash
# 1) 가상 샘플 300건을 SQLite(data/absa.db)에 적재
uv run migrate_to_sqlite.py --sample-csv data/sample_reviews.csv

# 2) 60:40 우선순위 배치 마킹 + Gemma 4 초기 라벨링 (팀 서버, 60건 또는 300건 선택)
uv run 05_prioritize_and_augment.py --mode prioritize --db data/absa.db --target-total 300
uv run 01_label_ollama.py --db data/absa.db --limit 300

# 3) 데이터 분포 진단 및 KcELECTRA 파인튜닝
uv run 04_budget_analysis.py --db data/absa.db --mode diagnose --min-per-class 10
uv run 02_train_electra.py --db data/absa.db --epochs 10 --class-weights

# 4) 전체 리뷰 추론 리포트 생성 및 읽기 전용 9대 관점 감사
uv run 03_analyze_reviews.py --db data/absa.db --model-dir outputs/model --output-dir outputs/analysis
uv run 07_audit_mvp.py --db data/absa.db --model-dir outputs/model --analysis-dir outputs/analysis

# 5) 단위/통합 테스트 실행
uv run python -m unittest discover -s tests -v
```

> [!TIP]
> **가상 샘플 빠른 시작 시 예상되는 정상 결과 (`300건` vs `60건` 배치)**
> - `--target-total 300`(기본 권장) 실행 시 무작위 40%(`120건`)와 우선선별 60%(`180건`)로 나뉘어 **`Val 18건`, `Test 18건`**이 확보되며, `04_budget_analysis.py`의 `pilot-ready` 경계(`300건`)까지 실습할 수 있습니다.
> - 시간을 아끼려 `--target-total 60`만 라벨링하면 무작위 `24건`에서 분할되어 `Val 4건`, `Test 4건`에 불과해 지표가 크게 흔들릴 수 있습니다(정상 동작).

---

## 5. 교안 목차 (수업 트랙별 `.py` ↔ `.md` 1:1 매칭)

### [본편 핵심 트랙] 비전공자 실습 필수 (`샘플 CSV → 01 → 02 → 03`)

| 단계 | 파이썬 모듈 | 교안 문서 | 핵심 학습 내용 |
|------|-------------|-----------|----------------|
| **공통** | [`absa_common.py`](absa_common.py) | [공통 모듈 및 Multi-Head 모델](docs/absa_common.md) | 6×4 상수, PII 마스킹, 누수 방지 분할, `supports_native_bf16`, `MultiHeadElectraClassifier` |
| **저장소** | [`absa_db.py`](absa_db.py) | [SQLite WAL 저장소 설계](docs/absa_db.md) | `WAL` 모드, `ON CONFLICT DO UPDATE`, `selection_source`, `text_hash` 기반 `is_stale` 전파 |
| **이관** | [`migrate_to_sqlite.py`](migrate_to_sqlite.py) | [샘플 적재 및 데이터 이관](docs/migrate_to_sqlite.md) | `--sample-csv` 실습 적재, 멱등성 JSONL 마이그레이션, 온디맨드 Export |
| **1단계** | [`01_label_ollama.py`](01_label_ollama.py) | [Gemma 4 구조화 실버 라벨링](docs/01_label_ollama.md) | Structured JSON Schema 강제, `--think` / `--ids-file` 선별 재라벨링, 12B→e4b 폴백 |
| **2단계** | [`02_train_electra.py`](02_train_electra.py) | [KcELECTRA 파인튜닝](docs/02_train_electra.md) | 클래스 가중치(`max=5.0`), 네이티브 `bf16` 가드, `split_ids.json` 저장, 조기 종료 |
| **3단계** | [`03_analyze_reviews.py`](03_analyze_reviews.py) | [버전·증분 추론 및 리포트](docs/03_analyze_reviews.md) | `AnalysisRun` 이력 관리, `--incremental` 추론, 매장별 집계 |

### [심화 트랙] 데이터 부족 해결 & 학습 전략 (`04 · 05`)

| 단계 | 파이썬 모듈 | 교안 문서 | 핵심 학습 내용 |
|------|-------------|-----------|----------------|
| **4단계** | [`04_budget_analysis.py`](04_budget_analysis.py) | [라벨링 예산 진단 및 학습 곡선](docs/04_budget_analysis.md) | 6×4 희소 슬롯 진단, RTX 3060 소요 시간 예측, 점진적 학습 곡선 |
| **5단계** | [`05_prioritize_and_augment.py`](05_prioritize_and_augment.py) | [60:40 우선 선별 및 합성 증강](docs/05_prioritize_and_augment.md) | 부정/복합 단서 60% + 무작위 40% 혼합, 학습 전용 합성 데이터 격리 |

### [강사 시연·운영 부록] 대규모 수집 & 자동화·감사 (`00 · 06 · 07`)

> [!WARNING]
> 아래 3개 모듈은 코드 분량·비동기 네트워크 처리·법적 준수 사항 때문에 **본편 실습이 아닌 강사 시연 및 참고용 부록**으로 분류됩니다.

| 단계 | 파이썬 모듈 | 교안 문서 | 핵심 학습 내용 |
|------|-------------|-----------|----------------|
| **0단계** | [`00_collect_naver.py`](00_collect_naver.py) | [2단계 수집기 및 차단 방어](docs/00_collect_naver.md) | Phase A/B 분리, API 인터셉션, 필터칩 순회, 쿨다운·차단 체크포인트 |
| **6단계** | [`06_collect_until_target.py`](06_collect_until_target.py) | [목표 달성 자동 루프 오케스트레이터](docs/06_collect_until_target.md) | `00→05→01→04→05` 반복 제어 및 조기 종료 조건 |
| **7단계** | [`07_audit_mvp.py`](07_audit_mvp.py) | [9대 관점 MVP 종합 감사](docs/07_audit_mvp.md) | 일관성·모순(홀드아웃)·오류·충돌·성능(`n<10`)·최신성·가치(`conf>=0.70`)·효율·교안 난이도 평가 |
| **8단계** | [`08_compare_think_mode.py`](08_compare_think_mode.py) | [Gemma 4 추론 모드 비교](docs/08_compare_think_mode.md) | `think=False` vs `think=True` 일치율·`Cohen's kappa`·속도 비교 및 골드 검수용 CSV 추출 |

---

## 6. 비전공자를 위한 핵심 용어 해설 (Glossary)

| 용어 | 쉬운 설명 |
|---|---|
| **WAL (Write-Ahead Logging)** | SQLite에서 데이터를 수정하는 동안에도 다른 프로그램이 동시에 안전하게 읽기(`SELECT`)를 할 수 있도록 변경 내역을 별도 로그 파일에 먼저 기록하는 방식입니다. 단, **쓰기는 한 번에 1개만 가능**하며 **네트워크 파일시스템(NFS/SMB)에서는 동작하지 않습니다.** (`synchronous=NORMAL`은 체크포인트 시점에만 디스크 동기화를 수행하므로, 정전·시스템 장애 시 마지막 체크포인트 이후의 커밋 여러 건이 롤백될 수 있습니다.) |
| **UPSERT (`ON CONFLICT DO UPDATE`)** | DB에 같은 ID가 없으면 새로 넣고(`INSERT`), 이미 있으면 기존 행을 지우지 않고 필요한 컬럼만 덮어쓰는(`UPDATE`) 기법입니다. |
| **외래키 연쇄 삭제 (`ON DELETE CASCADE`)** | 부모 테이블(예: `reviews`)의 행이 지워질 때 연결된 자식 테이블(예: `review_labels`)의 라벨까지 자동으로 함께 지워지는 기능입니다. 이를 막기 위해 본 저장소는 `UPSERT`를 사용합니다. |
| **AMP (`bfloat16`)** | 32비트 실수(`float32`) 대신 16비트 실수(`bfloat16`)를 섞어 계산해 GPU 메모리 사용량을 줄이고 학습 속도를 높이는 기법입니다. RTX 3060(Ampere) 이상 GPU에서 네이티브로 동작합니다. |
| **Macro-F1 & Balanced Accuracy** | `Macro-F1`은 4개 클래스(`언급없음/긍정/부정/복합`)의 F1 점수를 동일 비중으로 평균 낸 지표이고, `Balanced Accuracy`는 각 클래스별 재현율(정답률)을 동일 비중으로 평균 낸 지표입니다. 다수 클래스(`언급없음`) 착시를 피하기 위해 일반 정확도보다 우선 사용합니다. |
| **대표성 편향 vs 데이터 누수** | **대표성 편향**은 불만 키워드로 우선선별한 데이터가 평가셋에 섞여 실제 분포를 왜곡하는 문제이고, **데이터 누수**는 학습에 쓰인 리뷰가 감사/평가 시점 재분할로 테스트셋에 재유입되는 문제입니다. |
| **지식 증류 (Knowledge Distillation)** | 크고 느리지만 똑똑한 교사 모델(`Gemma 4 12B`)이 만든 정답 데이터를 학습해, 작고 빠른 학생 모델(`KcELECTRA`)에게 능력을 물려주는 방법입니다. |
| **실버 라벨 (Silver Label)** | 사람이 한 땀 한 땀 검수한 정답(골드 라벨)이 아니라, LLM이나 규칙 기반으로 자동 생성한 학습용 라벨을 뜻합니다. |

---

## 라이선스 및 이용 조건

- 본 프로젝트는 **[MIT License](LICENSE)** 를 기반으로 **교육·학습 목적의 자유 이용**이 허용됩니다.
- 본 자료와 코드는 **"있는 그대로(AS-IS)"** 배포되며, **어떠한 보증(Warranty)이나 지속적인 유지보수(Maintenance)·기술 지원도 제공하지 않습니다.**
