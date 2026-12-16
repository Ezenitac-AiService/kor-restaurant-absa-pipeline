# 한국어 음식점 리뷰 속성 기반 감성 분석(ABSA) 파이프라인 교안

[![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![SQLite 3.53 WAL](https://img.shields.io/badge/SQLite-3.53%20WAL-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Educational Use](https://img.shields.io/badge/Purpose-Educational%20%26%20Research-blue.svg)](#라이선스-및-이용-조건)
[![No Maintenance](https://img.shields.io/badge/Maintenance-None%20(AS--IS)-lightgrey.svg)](#라이선스-및-이용-조건)

로컬 LLM(**Gemma 4 12B QAT**)의 구조화 라벨링(Teacher)과 경량 한국어 인코더(**KcELECTRA-base-v2022**, 교안 기준선 재현성을 위해 고정) 파인튜닝(Student)을 결합한 **6속성 × 4클래스 한국어 음식점 리뷰 ABSA(Aspect-Based Sentiment Analysis)** 교육용 파이프라인입니다.

중복 제거, 변경 감지, 증분 학습과 추론 이력 관리는 **SQLite WAL 저장소**로 처리합니다.

---

## 교안의 목적과 목표 범위

본 저장소는 **전이학습과 지식 증류**(Transfer Learning & Knowledge Distillation)를 통해 무거운 교사 LLM(`Gemma 4 12B QAT`)의 판단을 경량 인코더(`KcELECTRA-base-v2022`)로 옮기는 과정을 다루는 **교육용 교안**입니다.

핵심 학습 목표는 두 가지입니다.

- **실용적인 배치 추론 속도**: 순차 LLM 대비 **수백 배** 수준의 처리 효율 구현(측정 조건 상이)
- **재현 가능한 엔지니어링 파이프라인**: 누수 없는 분할, 감사 자동화, 운영 안전장치 학습

따라서 완성 모델의 **절대 정확도 80–90% 달성은 본 교안의 목표가 아니며**, 추가 데이터 확보와 성능 고도화는 훈련생이 직접 프로젝트를 수행하며 달성해야 할 과제입니다.

> [!IMPORTANT]
> **교육·연구 목적 및 법적 준수 안내 (Educational & Research Use Only)**
>
> - 본 저장소는 머신러닝·NLP 파이프라인 학습 및 교안 목적으로만 제공됩니다.
>
> - 수집 모듈(`00_collect_naver.py`)은 **강사 시연·참고용 부록**입니다. 네이버 등 플랫폼 이용약관은 CAPTCHA 우회 여부와 무관하게 **사전 허락 없는 자동화 수단 수집 시도 자체를 금지**합니다.
>
> - 국내 판례에서도 형사 사건은 무죄로 확정되었으나(대법원 2022.5.12. 선고 `2021도1533`), 민사 사건에서는 부정경쟁행위 및 손해배상 책임이 인정되었습니다(서울고법 `2021나2034740`).
>
> - 실제 리뷰 원문(닉네임·문맥상 식별정보)을 외부 클라우드 LLM으로 전송할 때는 **개인정보보호법(제3자 제공·국외 이전)** 준수 여부를 반드시 검토해야 합니다. 허락 없는 실서비스 수집은 엄격히 금지합니다.
>
> - 본 공개 저장소에는 실제 크롤링된 매장/리뷰 원문(`data/absa.db`, `data/collected/`)이 전혀 포함되어 있지 않으며, 훈련생 실습에는 가상 샘플(`data/sample_reviews.csv`)을 사용합니다.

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
    DB --> T["02_train_electra.py (KcELECTRA-base-v2022 파인튜닝)"]
    P -->|학습 전용 합성 증강| T
    T --> CKPT["best_electra_absa.pt + split_ids.json"]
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

실제 실증 환경(RTX 3060 12GB, 정제 후 `5,505`건 리뷰 / `3,917`건 유효 라벨 / DB 전체 `95`개 매장 중 분석 기준 충족 `31`개 매장) 기준 검증 결과는 [audit_report.md](outputs/audit/audit_report.md)에서 확인할 수 있습니다.

| 평가 항목 | 핵심 결과 | 요약 |
|-----------|-----------|------|
| **핵심 분류 성능 (`02_train_electra.py`)** | `Macro-F1` **`0.5363`** / `Bal-Acc` **`68.52%`** | 고정 `Test=323`, `--frozen-splits --class-weights --seed 42` |
| **데이터 정합성 (`Consistency`/`Conflict`)** | 오류·누수 **`0건`** | `schema_v=2`, 단문·외래키·집계 불일치·분할 누수 `0건` |
| **추론 모드 비교 (`08_compare_think_mode.py`)** | 완전 일치 **`88.15%`** (`test=287`) | `kappa=0.8389~0.9684`, 유효 라벨 총 `3,917건` 재학습 |
| **추론 가속비 (`Efficiency`)** | **`약 420건/s`** (`batch_size=64`) | 순차 LLM 대비 **수백 배** (측정 조건 상이) |
| **실행 가치 (`Value`)** | 위험 매장 **`4/31곳 (12.9%)`** | `conf>=0.70` 기준 (`conf>=0.50` `9/31곳`, 원시 `24/31곳`) |

**표 세부 수치 안내**

- **분류 성능 세부**: 등장 클래스 기준(present-only) `0.6283`, `Mean MCC 0.8322`(속성별 다중클래스 MCC 평균 시 희소 클래스가 묻힘), 평균 정확도 `95.77%`, 10-bin `ECE=0.0421`.
- **이전 기준 대비 & 대조군**: `021` 이전 동일 분할(`Macro-F1 0.6197` · `Bal-Acc 76.19%`) 대비 하락했으며, `--class-weights` 미사용 시 `Macro-F1 0.5604` · `ECE=0.0139`이나 `Value`는 `0/31곳`으로 떨어집니다.
- **무결성 & 라벨 구성**: `checkpoint_hash=666df9e889e4`, `empty_thinking_count=0`(평균 `15.85초/건`), `1:3`/`<= 18` 비율 상한 합성 `150건` 혼합.
- **유효 라벨 `3,917`건 출처**: `think=False` `1,960건` + `--think` `1,603건` + `gemini_curated` `354건`(`gemini-4-hydrogen` 외부 LLM 라벨링, 사람 검수 아님, Train 전용).

> [!NOTE]
> **성능 수치 해석 시 반드시 알아야 할 4가지 단서 (Caveats)**
>
> 1. **실버 라벨 & 고정 분할(`Test=323`) 구성**: 테스트 정답은 사람 골드 라벨이 아니라 교사 LLM 자동 라벨이므로 "교사-학생 일치도"에 가깝습니다. `Test=323`은 `gemma4:12b-it-qat` `250건` + `...+think` `73건` 혼합이며 `gemini_curated`는 `0건`입니다.
>
>    `Val=322건`·`Test=323건`은 `--frozen-splits`로 고정한 채 학습셋(`train=3,422건`)만 `+1,376건` 확장하고, <strong>`1:3` / `<= 18` 비율 상한 합성 증강 `150건`</strong>만 혼합했습니다.
>
> 2. **`MCC`·`ECE` 편중 & 집계 기준 차이**: `Accuracy 95.77%`, `Mean MCC 0.8322`, `ECE 0.0421`은 `not_mentioned` 비중이 큰 탓에 희소 클래스 부진이 묻힙니다(예: `cleanliness` 부정·복합 F1 `0.0000`이어도 `MCC=0.9132`).
>
>    또한 `Macro-F1`은 표본 0건 클래스를 `0점`으로 포함해 평균하고(`0.5363`), `Balanced Accuracy`는 등장한 클래스 재현율만 평균하므로(`68.52%`) 기준이 다릅니다.
>
> 3. **보정 대 탐지 트레이드오프 & 단일 시드**: `--class-weights` 미사용 시 `ECE=0.0139`·`Macro-F1=0.5604`였으나 위험 매장이 `0/31곳`이었고, 적용 시 `Value`가 `4/31곳`으로 회복된 대신 `ECE=0.0421`·`Macro-F1=0.5363`으로 변했습니다.
>
>    이 비교는 단일 시드(`--seed 42`) 결과이며, 보정 성능은 사후 보정 기법 등으로 별도 조정할 수 있습니다.
>
> 4. **비교 조건이 다른 가속비 & 요청 단위 실측**: 가속비(`수백 배`)는 순차 LLM 추론과 ELECTRA 배치 추론(`Batch=64`, `약 420건/s`)을 비교한 값입니다.
>
>    `01_label_ollama.py` 요청 단위 `perf_counter` 실측에서는 `think=False`(10건) 중앙값 **`1.878초/건`**(평균 `1.906초/건`, `total_duration` `1.877초/건`)이 측정됐습니다.
>
>    같은 조건의 `--think`(5건) 실측은 중앙값 **`16.830초/건`**(평균 `22.744초/건`, `total_duration` `16.828초/건`)이며, 직전 `2.0초/건`·`420.39 rev/s` 원시 실측값은 [audit_report.md](outputs/audit/audit_report.md)에 기록되어 있습니다.

### 3.1 추론 모드(`--think`) 적용 평가: 동일 테스트셋(`323건`) 변화와 한계점

| 구분 | 핵심 관찰 내용 | 핵심 근거 수치 |
|------|----------------|----------------|
| **동일 분할(`test=323`) 변화** | `021` 이전(`0.6197` / `76.19%`) 대비 소수 클래스 지표 하락 (`--seed 42`) | `Macro-F1` **`0.5363`** (present `0.6283`), `Bal-Acc` **`68.52%`** |
| **주요 부정 포착 & 위험 탐지** | `kindness`·`price`·`taste` 부정 포착 및 `--class-weights` 탐지 회복 | `kindness` `0.6667`, `price` `0.4000`, 위험 매장 `4/31곳` |
| **무결성·추적성** | 체크포인트 해시 기록, 누수 0건, 홀드아웃 불일치율 분리 집계 | `hash=666df9e889e4`, `split_overlap=0`, 불일치 `18.9%` |
| **한계: 극희소 표본 (`n<10`)** | `test=323` 중 부정 `14건`·복합 `6건`뿐이라 F1 변동이 크고 `0.0` 슬롯 잔존 | `slots<30 = 12` (`readiness_tier=insufficient`) |
| **한계: 실버 라벨·다수 지배** | 속성별 `MCC` 평균은 다수 클래스 영향이 커 사람 골드 검수 필요 | 유효 라벨 `3,917건` (`Test=323`은 `250`+`73` 혼합) |

- **극희소 `0.0000` F1 슬롯**: `portion` 부정(`4건`), `cleanliness` 부정(`1건`)·복합(`1건`), `taste` 복합(`4건`), `atmosphere` 복합(`1건`) 및 `mixed` 3개(`0건`).
- **기타 근거**: `empty_thinking_count=0` (`287건` `88.15%` 일치), `conf>=0.50` 위험 매장 `9/31곳` (원시 `24/31곳`), 전체 불일치율 `13.9%`, `fk_err=0`.

### 3.2 한계 극복을 위한 우선순위 개선 방안

1. **수업 권장 실습 — 사람 골드 라벨 교차 검수**: 수업 중 2인 1조로 `08_compare_think_mode.py`가 생성한 `outputs/teacher2/disagreements_for_review.csv`의 `*_gold` 컬럼을 채워(`Cohen's kappa` 측정) 실버 라벨의 한계를 직접 확인합니다.

2. **약한 희소 슬롯 집중 보강 (`readiness_tier` 상향)**: `04_budget_analysis.py`로 부족 슬롯(`portion`·`cleanliness` 부정, `mixed` 전체)을 확인한 뒤 `05_prioritize_and_augment.py`로 부정/복합 단서 리뷰를 추가 확보해 `pilot-ready`·`production-ready`를 달성합니다.

3. **비혼잡 시간대 `--think` 점진 확대**: 공용 팀 서버 유휴 시간대에 `--export-relabel-candidates`를 실행하면 기본값으로 `test` 분할을 제외한 후보만 추출해 추가 재라벨링할 수 있습니다.

4. **표본 확보 후 임계값·손실 튜닝**: 속성별 `negative`/`mixed` 테스트 표본이 `n >= 10` 이상 확보된 뒤 클래스별 확률 임계값 보정이나 손실 가중치 튜닝을 진행합니다.

### 3.3 가상 샘플 실습(`sample_reviews.csv` 300건) 샌드박스 검증 예시

공개 저장소의 비중복·다중 속성 가상 샘플([sample_reviews.csv](data/sample_reviews.csv))은 `300/300` 고유 문장(쌍별 3-gram Jaccard `< 0.78`, 가상 업소 12곳 × 25건)으로 구성되어 있습니다.

전체 파이프라인(`01 think=False` → `02 --class-weights` → `03` → `07`)을 격리 실행하면, 리뷰 단위 중복 없이 `Test=45` 기준 **`Macro-F1` `0.9538`**, **`MCC` `0.9596`**, **Balanced Accuracy** `94.64%`가 관찰됩니다.

이때 12곳 모두에서 고신뢰(`conf >= 0.70`) 위험 매장이 탐지되며, 추론 속도는 `129.32건/s`입니다.

> **주의**: 이 수치는 **파이프라인 동작 확인용이며 실제 모델 일반화 성능 지표가 아닙니다.** 속성 문장 템플릿 재사용으로 인해 실제 데이터 `Macro-F1 0.5363`과 성격이 다릅니다.

| 가상 업소 (25건/곳) | 주요 강점 속성 (`긍정`) | 주요 개선 위험 속성 (`부정`/`복합`) |
|---------------------|-------------------------|-------------------------------------|
| **가상고깃집 불꽃화로** | 맛(`6`), 가격(`5`), 양(`4`) | 분위기(`부정 5`), 위생(`복합 4`), 친절(`부정 3`) |
| **가상한식당 해오름** | 맛(`3`), 가격(`5`), 분위기(`2`) | 위생(`부정 4`·`복합 2`), 친절(`부정 4`·`복합 3`), 양(`부정 5`) |
| **가상일식 달빛카츠** | 맛(`6`), 가격(`4`), 분위기(`3`) | 위생(`부정 5`), 친절(`부정 5`), 양(`부정 3`) |
| **가상초밥 은하수스시** | 분위기(`5`), 맛(`5`), 친절(`5`) | 위생(`부정 4`), 맛(`부정 5`), 친절(`복합 4`) |

### 3.4 의도적 범위 제외 및 타당성 (Scope Boundaries & Rationale)

외부 검토에서 제안된 항목 중 아래 두 가지는 **교안의 교육 목적과 범위**를 기준으로 의도적으로 기본 구현에서 제외했습니다.

| 제외 항목 | 제외 근거 요약 |
|---|---|
| **절대 정확도 80–90% 목표 설정** | 전이학습·지식 증류(수백 배 가속) 파이프라인 실증이 목적이며, 고성능 달성은 훈련생 과제입니다. |
| **골드 도전 세트 / 검수 필수 게이트화** | `disagreements_for_review.csv` 기반 수업 실습 및 심화 과제로 남겨두는 편이 교육적으로 적합합니다. |

> 상세한 속성별 F1 표, 실행 커맨드, 그리고 `--class-weights` 사용/미사용 보정-탐지 트레이드오프 비교표는 [8단계: 추론 모드 비교 (`docs/08_compare_think_mode.md`)](docs/08_compare_think_mode.md#53-보정과-탐지의-맞바꿈-실습---class-weights-사용-vs-미사용-비교)에서 확인할 수 있습니다.

---

## 4. 빠른 시작 (Quickstart: 크롤링 없이 안전 실습)

### 실행 환경 가이드 (Ubuntu + RTX 3060 12GB 팀 공용 서버 기준)

| 항목 | 권장 운영 방식 | 주의사항 |
|---|---|---|
| **기본 실행 환경** | **Ubuntu + NVIDIA RTX 3060 12GB** (드라이버 `>= 580`, 최대 5인 공용 팀 서버) | `uv sync`로 Linux CUDA 13.2 PyTorch 2.15가 설치되며, Ampere `bf16` AMP를 사용합니다. |
| **공용 Ollama 모델 유지** | `01_label_ollama.py` · `05_prioritize_and_augment.py` 기본값 `--no-unload-after` | 공용 서버에 `gemma4:12b-it-qat` 등이 상주하므로 기본값은 모델을 언로드하지 않습니다. |
| **공용 VRAM OOM 회피** | `02_train_electra.py --batch-size 8` 또는 `16` 사용 | Ollama 상주 중에는 `--batch-size 8`이 안전하며 `ollama stop`을 임의로 실행하지 마세요. |
| **SQLite DB 위치** | `data/absa.db`는 반드시 **서버 로컬 디스크**에 생성 | WAL 모드는 NFS/SMB에서 동작하지 않으며 쓰기는 한 번에 1건만 허용됩니다. |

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
>
> - `--target-total 300`(기본 권장) 실행 시 무작위 40%(`120건`)와 우선선별 60%(`180건`)로 나뉘어 <strong>`Val 18건`, `Test 18건`</strong>이 확보되며, `04_budget_analysis.py`의 `pilot-ready` 경계(`300건`)까지 실습할 수 있습니다.
>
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
| **WAL (Write-Ahead Logging)** | 변경 내역을 별도 로그에 먼저 기록해 쓰기 중에도 동시 읽기(`SELECT`)를 허용하는 SQLite 모드입니다. 단, **쓰기는 1개만 가능**하고 **NFS/SMB에서는 불가**하며 `synchronous=NORMAL`은 정전 시 마지막 체크포인트 이후 커밋이 롤백될 수 있습니다. |
| **UPSERT (`ON CONFLICT DO UPDATE`)** | DB에 같은 ID가 없으면 새로 넣고(`INSERT`), 이미 있으면 기존 행을 지우지 않고 필요한 컬럼만 덮어쓰는(`UPDATE`) 기법입니다. |
| **외래키 연쇄 삭제 (`ON DELETE CASCADE`)** | 부모 테이블(`reviews`) 행이 지워질 때 자식 테이블(`review_labels`) 라벨까지 자동 삭제되는 기능입니다. 이를 막기 위해 본 저장소는 `UPSERT`를 사용합니다. |
| **AMP (`bfloat16`)** | `float32` 대신 16비트 `bfloat16`을 섞어 GPU 메모리와 속도를 개선하는 기법으로, RTX 3060(Ampere) 이상에서 네이티브 동작합니다. |
| **Macro-F1 & Balanced Accuracy** | `Macro-F1`은 4개 클래스 F1 평균, `Balanced Accuracy`는 클래스별 재현율 평균으로 다수 클래스(`언급없음`) 착시를 피하기 위해 사용합니다. |
| **대표성 편향 vs 데이터 누수** | **대표성 편향**은 우선선별 데이터가 평가셋에 섞여 분포를 왜곡하는 문제, **데이터 누수**는 학습 리뷰가 재분할로 테스트셋에 재유입되는 문제입니다. |
| **지식 증류 (Knowledge Distillation)** | 크고 느린 교사 모델(`Gemma 4 12B`)이 만든 라벨을 학습해 작고 빠른 학생 모델(`KcELECTRA`)로 능력을 옮기는 방법입니다. |
| **실버 라벨 (Silver Label)** | 사람이 직접 검수한 정답(골드 라벨)이 아니라 LLM이나 규칙 기반으로 자동 생성한 학습용 라벨을 뜻합니다. |

---

## AI 활용 및 감사 표기 (AI Tooling & Credits)

본 교안은 인간 작성자·유지관리자의 기획과 검증 아래, 아래와 같이 AI 도구를 보조 수단으로 활용했습니다(AI 모델은 GitHub `Contributors`에 등재하지 않고 역할을 분리 표기합니다).

- **교안·코드 작성 보조**: `Gemini 4 Hydrogen`
- **외부 비판 감사 기준 검증**: `Claude Opus 5.5` (`2026-12-15` 외부 비판 감사 반영)
- **실버 라벨링**: `gemma4:12b-it-qat` (로컬 Ollama `think=False` / `--think`), `gemini-4-hydrogen` (`gemini_curated 354건`, Train 전용)

---

## 라이선스 및 이용 조건

- 본 프로젝트는 교육·학습·연구 목적으로 제작되었으며, **[MIT License](LICENSE)** 조건에 따라 누구나 자유롭게 열람, 복제, 수정, 활용할 수 있습니다.

- 본 자료와 코드는 **"있는 그대로"(AS-IS)** 로 배포되며, **어떠한 보증(Warranty)이나 지속적인 유지보수(Maintenance)·기술 지원도 제공하지 않습니다.**
