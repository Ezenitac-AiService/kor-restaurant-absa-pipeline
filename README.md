# 한국어 음식점 리뷰 속성 기반 감성 분석(ABSA) 파이프라인 교안

[![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%E2%80%933.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![SQLite 3.53 WAL](https://img.shields.io/badge/SQLite-3.53%20WAL-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Educational Use](https://img.shields.io/badge/Purpose-Educational%20%26%20Research-blue.svg)](#라이선스-및-이용-조건)
[![No Maintenance](https://img.shields.io/badge/Maintenance-None%20(AS--IS)-lightgrey.svg)](#라이선스-및-이용-조건)

로컬 LLM(**Gemma 4 12B QAT**)의 구조화 라벨링(Teacher)과 경량 한국어 인코더(**KcELECTRA-base-v2022**, 교안 기준선 재현성을 위해 고정) 파인튜닝(Student)을 결합하고, **SQLite WAL 저장소**로 중복·갱신·증분 학습/분석을 관리하는 **6속성 × 4클래스 한국어 음식점 리뷰 ABSA(Aspect-Based Sentiment Analysis)** 교육용 파이프라인입니다.

> [!IMPORTANT]
> **교안의 목적과 목표 범위 (Transfer Learning & Knowledge Distillation)**
> - 본 저장소는 **전이학습과 지식 증류**(Transfer Learning & Knowledge Distillation)를 통해 무거운 교사 LLM(`Gemma 4 12B QAT`)의 판단을 경량 인코더(`KcELECTRA-base-v2022`)로 옮겨 **실용적인 배치 추론 속도**(순차 LLM 대비 **수백 배** 수준, 측정 조건 상이)와 **재현 가능한 파이프라인**을 구현하는 과정을 가르치는 **교육용 교안**입니다.
> - 따라서 완성 모델의 **절대 정확도 80–90% 달성은 본 교안의 목표가 아니며**, 추가 데이터 확보와 성능 고도화는 훈련생이 직접 프로젝트를 수행하며 달성해야 할 과제입니다.

> [!IMPORTANT]
> **교육·연구 목적 및 법적 준수 안내 (Educational & Research Use Only)**
> - 본 저장소는 머신러닝·NLP 파이프라인 학습 및 교안 목적으로만 제공됩니다.
> - 수집 모듈(`00_collect_naver.py`)은 **강사 시연·참고용 부록**입니다. 네이버 등 대상 플랫폼의 이용약관은 CAPTCHA/접근 제한 우회 여부와 무관하게 **사전 허락 없는 매크로·로봇·스크래퍼 등 자동화 수단을 통한 수집 시도 자체를 금지**합니다. 국내 판례에서도 형사 사건은 무죄로 확정되었으나(대법원 2022.5.12. 선고 `2021도1533`), 민사 사건에서는 부정경쟁행위 및 손해배상 책임이 인정되었습니다(서울고법 `2021나2034740`). 또한 실제 리뷰 원문(닉네임·문맥상 식별정보)을 외부 클라우드 LLM으로 전송할 때는 **개인정보보호법(제3자 제공·국외 이전)** 준수 여부를 반드시 검토해야 합니다. 허락 없는 실서비스 수집은 엄격히 금지합니다.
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

실제 실증 환경(RTX 3060 12GB, 정제 후 `5,505`건 리뷰 / `3,917`건 유효 라벨 / DB 전체 `95`개 매장 중 분석 기준 충족 `31`개 매장) 기준 검증 결과는 [audit_report.md](outputs/audit/audit_report.md)에서 확인할 수 있습니다.

| 평가 항목 | 검증 결과 |
|-----------|-----------|
| **핵심 분류 성능 (`02_train_electra.py`)** | 고정 실데이터 홀드아웃(`323건`, `--frozen-splits --class-weights --seed 42`) **4클래스 Macro-F1 `0.5363`** (등장 클래스 기준(present-only) `0.6283`), **Balanced Accuracy `68.52%`**, **Mean MCC `0.8322`**(속성별 다중클래스 MCC 평균 시 희소 클래스가 묻힘, 평균 정확도 `95.77%`, 10-bin `ECE=0.0421`; `021` 이전 동일 분할 `Macro-F1 0.6197`·`Bal-Acc 76.19%` 대비 하락; `--class-weights` 미사용 시 `Macro-F1 0.5604`, `ECE=0.0139`) |
| **데이터 정합성 (`Consistency`/`Conflict`)** | `schema_v=2`, 단문(`10자 미만`) `0건`, 외래키 오류 `0건`, 요약 집계 불일치 `0건`, 합성 데이터 DB 유입 `0건`, 분할 누수 `0건` (`checkpoint_hash=666df9e889e4`) |
| **추론 모드 일치도 비교 (`08_compare_think_mode.py`)** | 직전 홀드아웃 `287건` `think=False` vs `think=True` 비교(`empty_thinking_count=0`, 평균 `15.85초/건`, 완전 일치율 `88.15%`, 속성별 `kappa=0.8389~0.9684`) + 유효 라벨 `3,917건`(`think=False` `1,960건` + `--think` `1,603건` + `gemini_curated` `354건`: `gemini-4-hydrogen` 외부 LLM 라벨링, 사람 검수 아님, Train 전용) 및 `1:3`/`<= 18` 비율 상한 정제(`150건`)·`--frozen-splits` 재학습 |
| **추론 가속비 (`Efficiency`)** | KcELECTRA 배치(`batch_size=64`) **`약 420건/s`** (요청 단위 `gemma4:12b-it-qat` `think=False` 10건 실측 중앙값 `1.878s/건` 대비 **수백 배**, 측정 조건 상이; 정밀 실측은 [audit_report.md](outputs/audit/audit_report.md) 참고) |
| **실행 가치 (`Value`)** | 고신뢰(`conf>=0.70`) 부정/복합 리뷰 기준 위험 매장 **`4/31곳 (12.9%)`** (참고 `conf>=0.50`: `9/31곳`, 원시 `>=1건`: `24/31곳`; `--class-weights` 미사용 시 `0/31곳`으로 소수 클래스 탐지력 상실) |

> [!NOTE]
> **성능 수치 해석 시 반드시 알아야 할 4가지 단서 (Caveats)**
> 1. **실버 라벨(Silver Label) & 고정 분할(`Test=323`) 구성**: 테스트 정답은 사람이 직접 단 골드 라벨이 아니라 교사 LLM이 생성한 자동 라벨이므로 "교사-학생 일치도"에 가깝습니다(`Test=323`은 `gemma4:12b-it-qat` `250건` + `...+think` `73건` 혼합, `gemini_curated` `0건`). `Val=322건`·`Test=323건`은 `--frozen-splits`로 동일 ID를 유지한 채 학습셋(`train=3,422건`)만 확장(`3,917건` = `think=False` `1,960` + `--think` `1,603` + `gemini_curated` `354` (`gemini-4-hydrogen` 외부 LLM 라벨링, 사람 검수 아님, Train 전용), 기존 `2,541건` 대비 `+1,376건`)하고 <strong>`1:3` / `<= 18` 비율 상한 합성 증강 `150건`</strong>만 혼합했습니다.
> 2. **`MCC`·`ECE`의 다수 클래스 편중 & 집계 차이**: 전체 정확도 `95.77%`, `Mean MCC 0.8322`, 10-bin `ECE 0.0421`은 속성별 다중클래스 지표를 평균할 때 표본의 대다수인 `not_mentioned` 영향으로 희소 클래스 부진이 묻힙니다(예: `cleanliness` 부정·복합 F1이 모두 `0.0000`이어도 `MCC=0.9132`). 또한 `Macro-F1`은 표본 0건 클래스를 `0점`으로 포함해 평균하고(`0.5363`), `Balanced Accuracy`는 실제 등장한 클래스 재현율만 평균하므로(`68.52%`) 두 지표의 집계 기준이 다릅니다.
> 3. **보정 대 탐지 트레이드오프 & 단일 시드(`--seed 42`)**: `--class-weights` 미사용 시 `ECE=0.0139`·`Macro-F1=0.5604`였으나 고신뢰 위험 매장이 `0/31곳`으로 떨어졌고, `--class-weights` 적용 시 `Value`가 `4/31곳`(`conf>=0.50` 기준 `9/31곳`)으로 회복된 대신 `ECE=0.0421`·`Macro-F1=0.5363`으로 변했습니다(단, 사후 보정 기법 등으로 별도 조정 가능하며 단일 시드 `--seed 42` 기반 결과입니다).
> 4. **비교 조건이 다른 가속비 & 요청 단위 실측값**: 가속비(`수백 배`)는 순차 LLM 추론과 ELECTRA 배치 추론(`Batch=64`, `약 420건/s`)을 비교한 값입니다. `01_label_ollama.py` 요청 단위 `perf_counter`/`total_duration` 실측에서는 `think=False`(10건 표본) 중앙값 **`1.878초/건`**(평균 `1.906초/건`, Ollama `total_duration` `1.877초/건`), `--think`(5건 표본, `num_ctx=8192`) 중앙값 **`16.830초/건`**(평균 `22.744초/건`, Ollama `total_duration` `16.828초/건`)이 측정되었습니다. 직전 감사 보고서의 `2.0초/건`(1초 해상도 타임스탬프 추정치)·`420.39 rev/s` 원시 실측값은 [audit_report.md](outputs/audit/audit_report.md)에 기록되어 있습니다.

### 3.1 추론 모드(`--think`) 적용 평가: 동일 테스트셋(`323건`) 변화와 한계점

| 구분 | 핵심 관찰 내용 | 근거 수치 (`eval_report.json` / `eval_report.pre_021.json`) |
|------|----------------|-------------------------------------------------------------|
| **동일 분할(`test=323`) 변화** | **`021` 이전 대비 소수 클래스 지표 하락 (`--seed 42`)**: 라벨 확장 및 `--class-weights` 재학습 후 `021` 이전(`Macro-F1 0.6197` / `Bal-Acc 76.19%`) 대비 전체 Macro-F1이 하락함 | `test=323` 기준 **4클래스 `Macro-F1` `0.5363`** (등장 클래스 기준(present-only) `0.6283`), **`Balanced Accuracy` `68.52%`**, `Accuracy` `95.77%`, **`약 420건/s` (`수백 배`)** |
| **관찰된 지표** | **주요 부정 포착 및 `--class-weights` 위험 탐지 회복**: `kindness` 부정(`0.6667`), `price` 부정(`0.4000`), `taste` 부정(`0.3333`) 포착 및 위험 매장 `4/31곳` 회복 | `empty_thinking_count = 0` (`287건` 기준 `88.15%` 일치), `conf>=0.70` 위험 매장 `4/31곳` (`conf>=0.50`: `9/31곳`, 원시 `24/31곳`) |
| **무결성·추적성** | **체크포인트 해시 기록, 분할 누수 0건, 홀드아웃 불일치율 분리 집계** | `checkpoint_hash=666df9e889e4`, `fk_err=0`, `split_overlap=0`, 홀드아웃 불일치율 `18.9%` (전체 `13.9%`) |
| **한계점** | **극희소 표본(`n<10`) 및 `0.0` F1 슬롯 잔존**: 테스트셋(`323건`) 내 부정 `14건`·복합 `6건`뿐이라 표본 1~4건 변동에도 F1이 크게 흔들리며 일부 슬롯은 `0.0`임 | `portion` 부정(`4건`), `cleanliness` 부정(`1건`)·복합(`1건`), `taste` 복합(`4건`), `atmosphere` 복합(`1건`) 및 3개 `mixed`(`0건`) F1 `0.0000`, `slots<30 = 12` (`readiness_tier=insufficient`) |
| **한계점** | **실버 라벨 상한 & 다수 클래스 지배**: 속성별 `MCC 0.8322` 평균은 다수 클래스 영향으로 희소 클래스 부진이 묻히며 사람 골드 검수가 필요함 | 전체 `3,917건` 유효 라벨(`think=False` `1,960` + `--think` `1,603` + `gemini_curated` `354`), `Test=323`은 `250`+`73` 혼합 |

### 3.2 한계 극복을 위한 우선순위 개선 방안

1. **수업 권장 실습 — 사람 골드 라벨 교차 검수**: 수업 중 2인 1조로 `08_compare_think_mode.py`가 생성한 `outputs/teacher2/disagreements_for_review.csv`의 `*_gold` 컬럼을 채워(`Cohen's kappa` 측정) 실버 라벨의 한계를 직접 확인합니다.
2. **약한 희소 슬롯 집중 보강 (`readiness_tier` 상향)**: `04_budget_analysis.py`로 부족 슬롯(`portion`·`cleanliness` 부정, `mixed` 전체)을 확인한 뒤 `05_prioritize_and_augment.py`로 부정/복합 단서 리뷰를 추가 확보해 `pilot-ready`·`production-ready`를 달성합니다.
3. **비혼잡 시간대 `--think` 점진 확대**: 공용 팀 서버 유휴 시간대에 `--export-relabel-candidates --exclude-split test`로 테스트셋을 제외한 후보만 추가 재라벨링합니다.
4. **표본 확보 후 임계값·손실 튜닝**: 속성별 `negative`/`mixed` 테스트 표본이 `n >= 10` 이상 확보된 뒤 클래스별 확률 임계값 보정이나 손실 가중치 튜닝을 진행합니다.

### 3.3 가상 샘플 실습(`sample_reviews.csv` 300건) 샌드박스 검증 예시

공개 저장소의 완전 비중복·다중 속성 가상 샘플([sample_reviews.csv](data/sample_reviews.csv), `300/300` 고유 문장, 쌍별 3-gram Jaccard `< 0.78`, 가상 업소 12곳 × 25건)로 전체 파이프라인(`01 think=False` → `02 --class-weights` → `03` → `07`)을 격리 실행하면, 리뷰 단위 중복 없이 `Test=45` 기준 **`Macro-F1 0.9538`**, **`MCC 0.9596`**, **`Balanced Accuracy 94.64%`**(`12/12`곳 `conf >= 0.70` 위험 탐지, `129.32건/s`)와 함께 각 업소별 강점·개선 위험을 명확히 확인할 수 있습니다. (단, 이 수치는 **파이프라인 동작 확인용이며 실제 모델 일반화 성능 지표가 아닙니다** — 속성 문장 템플릿 재사용으로 실제 데이터 `Macro-F1 0.5363`과 성격이 다릅니다.)

| 가상 업소 (25건/곳) | 주요 강점 속성 (`긍정`) | 주요 개선 위험 속성 (`부정`/`복합`) |
|---------------------|-------------------------|-------------------------------------|
| **가상고깃집 불꽃화로** | 맛(`6`), 가격(`5`), 양(`4`) | 분위기(`부정 5`), 위생(`복합 4`), 친절(`부정 3`) |
| **가상한식당 해오름** | 맛(`3`), 가격(`5`), 분위기(`2`) | 위생(`부정 4`·`복합 2`), 친절(`부정 4`·`복합 3`), 양(`부정 5`) |
| **가상일식 달빛카츠** | 맛(`6`), 가격(`4`), 분위기(`3`) | 위생(`부정 5`), 친절(`부정 5`), 양(`부정 3`) |
| **가상초밥 은하수스시** | 분위기(`5`), 맛(`5`), 친절(`5`) | 위생(`부정 4`), 맛(`부정 5`), 친절(`복합 4`) |

### 3.4 의도적 범위 제외 및 타당성 (Scope Boundaries & Rationale)

외부 검토에서 제안된 항목 중 아래 두 가지는 **교안의 교육 목적과 범위**를 기준으로 의도적으로 기본 구현에서 제외했습니다.

| 제외 항목 | 제외 근거 및 타당성 |
|---|---|
| **완성 모델 절대 정확도 80–90% 목표 설정** | 본 교안은 **전이학습·지식 증류(순차 LLM 대비 배치 추론 수백 배 가속)** 파이프라인이 실제로 작동함을 보여주는 것이 목적이며, 도메인 특화 데이터 확충·하이퍼파라미터 튜닝을 통한 고성능 달성은 훈련생이 직접 수행할 프로젝트 목표입니다. |
| **100~200건 사람 골드 도전 세트 / 불일치 검수 필수 게이트화** | `08_compare_think_mode.py`가 이미 `disagreements_for_review.csv` (`*_gold` 컬럼)를 생성하므로, 사람 골드 라벨 검수는 파이프라인 차단 게이트가 아닌 **수업 권장 실습 활동**으로, 희소 클래스 도전 세트 구축은 **훈련생 심화 과제**로 남겨두는 것이 교육적으로 적절합니다. |

> 상세한 속성별 F1 표, 실행 커맨드, 그리고 `--class-weights` 사용/미사용 보정-탐지 트레이드오프 비교표는 [8단계: 추론 모드 비교 (`docs/08_compare_think_mode.md`)](docs/08_compare_think_mode.md#53-보정과-탐지의-맞바꿈-실습---class-weights-사용-vs-미사용-비교)에서 확인할 수 있습니다.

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
> - `--target-total 300`(기본 권장) 실행 시 무작위 40%(`120건`)와 우선선별 60%(`180건`)로 나뉘어 <strong>`Val 18건`, `Test 18건`</strong>이 확보되며, `04_budget_analysis.py`의 `pilot-ready` 경계(`300건`)까지 실습할 수 있습니다.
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

## AI 활용 및 감사 표기 (AI Tooling & Credits)

본 교안은 인간 작성자·유지관리자의 기획과 검증 아래, 아래와 같이 AI 도구를 보조 수단으로 활용했습니다(AI 모델은 GitHub `Contributors`에 등재하지 않고 역할을 분리 표기합니다).

- **교안·코드 작성 보조**: `Gemini 4 Hydrogen`
- **외부 비판 감사 기준 검증**: `Claude Opus 5.5` (`2026-12-15` 외부 비판 감사 반영)
- **실버 라벨링**: `gemma4:12b-it-qat` (로컬 Ollama `think=False` / `--think`), `gemini-4-hydrogen` (`gemini_curated 354건`, Train 전용)

---

## 라이선스 및 이용 조건

- 본 프로젝트는 교육·학습·연구 목적으로 제작되었으며, **[MIT License](LICENSE)** 조건에 따라 누구나 자유롭게 열람, 복제, 수정, 활용할 수 있습니다.
- 본 자료와 코드는 **"있는 그대로"(AS-IS)** 로 배포되며, **어떠한 보증(Warranty)이나 지속적인 유지보수(Maintenance)·기술 지원도 제공하지 않습니다.**
