[← README로 돌아가기](../README.md) | [소스 코드 보기: `08_compare_think_mode.py`](../08_compare_think_mode.py)

# 8단계: Gemma 4 추론 모드(`--think`) 비교 및 골드 라벨 후보 추출 (`08_compare_think_mode.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)
`01_label_ollama.py`의 기본 실행은 `think=False`로 빠르게(건당 ~2초) 실버 라벨을 만듭니다. 반면 `think=True`를 켜면 모델이 내부적으로 단계별 추론(`thinking`)을 거친 뒤 JSON을 출력해 정확도가 올라갈 수 있지만, 건당 약 15초 이상이 걸립니다.

`08_compare_think_mode.py`는 **DB의 기존 라벨(`review_labels`)을 절대 덮어쓰지 않고** 지정된 분할(예: `split_ids.json`의 `test` 분할)에 대해서만 `think=True` 추론을 수행한 뒤, 기존 라벨과의 일치율·Cohen's `kappa`·건당 소요 시간 및 불일치 리뷰 CSV(`*_gold` 검수용)를 생성합니다.

---

## 2. 파일의 기본 뼈대와 흐름 (Mermaid)

```mermaid
flowchart LR
    DB[("data/absa.db (review_labels 읽기 전용)")] --> CMP["08_compare_think_mode.py"]
    SP["outputs/model/split_ids.json (--split test)"] --> CMP
    CMP -- "think=True, num_ctx=8192" --> OLL["Ollama (gemma4:12b-it-qat)"]
    OLL --> JSONL["outputs/teacher2/think_labels.jsonl (이어하기 지원)"]
    JSONL --> MET["outputs/teacher2/think_agreement.json (일치율·kappa·속도)"]
    JSONL --> CSV["outputs/teacher2/disagreements_for_review.csv (*_gold 칸 제공)"]
```

---

## 3. 핵심 구성요소 상세 해설

| 요소 | 역할 | 훈련생 포인트 |
|---|---|---|
| `--split-ids` / `--split` | 비교 대상 고정 | `test` 분할을 지정해 기존 학습셋과 무관한 홀드아웃 구간만 비교 가능 |
| `think=True` + `num_ctx=8192` | 추론 토큰 수용 | 추론(`thinking`) 토큰이 컨텍스트를 차지하므로 기본 `num_ctx=8192`, `timeout=600` 사용 |
| `compute_think_agreement()` | 일치도 및 `kappa` 계산 | 소규모 분할에서 단일 클래스만 나와 `kappa`가 `NaN`이면 JSON `null`로 안전 변환 |
| `disagreements_for_review.csv` | 골드 라벨 검수 시트 | `<속성>_base`, `<속성>_think`가 다른 행만 추려 `<속성>_gold` 컬럼 제공 |

---

## 4. 실행 예시
```bash
# 1) 테스트셋 5건으로 추론 모드 속도 및 empty_thinking_count 점검
uv run 08_compare_think_mode.py --split-ids outputs/model/split_ids.json --split test --limit 5

# 2) 테스트셋 전체 비교 및 불일치 CSV 생성 (중단 시 자동 이어하기, +think 기준 행 자동 제외 및 baseline_labels 스냅샷 저장)
uv run 08_compare_think_mode.py --split-ids outputs/model/split_ids.json --split test

# 3) 선별 --think 재라벨링 후보 500건 추출 (불일치 -> 우선선별 -> 부정단서 순, 기본값으로 --exclude-split test 적용; 비활성화는 --exclude-split none)
#    참고: 내부 운영 DB의 실제 review_id 목록 파일은 비공개 데이터 보호를 위해 공개 저장소에서 제외되었으며,
#    훈련생은 자신의 DB에서 아래 명령으로 재라벨링 후보 ID 목록을 직접 생성합니다.
uv run 08_compare_think_mode.py --db data/absa.db --split-ids outputs/model/split_ids.json --export-relabel-candidates outputs/teacher2/relabel_candidates.txt --candidate-limit 500
```

---

## 5. 실증 비교·재학습 평가 결과 (이번 실행에서 관찰된 변화와 한계점)

`split_ids.json`의 직전 홀드아웃 테스트셋(`287건`)에 대해 `08_compare_think_mode.py`를 실행하고, 선별 `500건`(당시 `test` 분할과 `44건` 겹침) 및 기존 DB 미라벨 풀 `600건`(`random=240`, `prioritized=360`)을 `01_label_ollama.py --think`로 추가 라벨링한 뒤 `05`(합성 증강) → `02` → `03` → `07`을 순차 재실행한 실측 결과입니다.

### 5.1 교사 모델 추론 모드 일치도 비교 (`think=False` vs `think=True`, `test=287`)
- `empty_thinking_count = 0` (287건 모두 정상 추론 생성), 평균 소요 시간 **`15.85초/건`**, 전체 완전 일치율 **`88.15%`** (두 모드의 일치도이며 절대 정확도는 아님)
- 속성별 일치율 / `Cohen's kappa`: `taste` `96.86% / 0.8612`, `portion` `96.52% / 0.8389`, `price` `99.30% / 0.9549`, `cleanliness` `99.30% / 0.9684`, `atmosphere` `96.17% / 0.9242`, `kindness` `98.26% / 0.9588`

### 5.2 학생 모델(KcELECTRA) 평가: 이번 실행에서 관찰된 변화와 한계점
- **동일 고정 분할(`test=323`) 이전 대비 변화 (`--seed 42` 단일 시드)**:
  - `021` 이전 기준선(`eval_report.pre_021.json`: `Macro-F1 0.6197`, `Balanced Accuracy 76.19%`) 대비, 라벨 확장 및 `--class-weights` 재학습 후 현재 실행(`Macro-F1 0.5363`, `Balanced Accuracy 68.52%`)에서는 **소수 클래스(`n=1~4`) 지표가 하락**했습니다(`Test=323` 라벨 구성: `gemma4:12b-it-qat` `250건` + `...+think` `73건`, `gemini_curated` `0건`).
- **관찰된 지표 및 무결성**:
  - **재현 가능한 고정 분할·속도·위험 탐지 회복**: `test=323` 기준(`--frozen-splits --class-weights --seed 42`) **4클래스 `Macro-F1` `0.5363`** (등장 클래스 기준(present-only) `0.6283`), **`Balanced Accuracy` `68.52%`**, `Mean MCC` `0.8322`(속성별 다중클래스 MCC 평균 시 희소 클래스가 묻힘), `Accuracy` `95.77%`, 10-bin `ECE` `0.0421`를 기록했으며, 경량 학생 모델(`약 420건/s`, `batch_size=64`, `01_label_ollama.py` 요청 단위 실측 중앙값 `think=False` 10건 `1.878초/건`·`--think` 5건 `16.830초/건` 대비 **수백 배** 이상이며 순차 대 배치 조건 상이 — 정밀 실측은 [audit_report.md](../outputs/audit/audit_report.md) 참고)로 대규모 리뷰를 빠르게 처리합니다.
  - **주요 부정 포착 및 위험 매장 탐지**: `kindness` 부정 `0.6667` (`4건, n<10`), `price` 부정 `0.4000` (`1건, n<10`), `taste` 부정 `0.3333` (`1건, n<10`), `conf>=0.70` 위험 매장 `4/31곳` (`conf>=0.50`: `9/31곳`, 원시 `24/31곳`; `--class-weights` 미사용 시 `0/31곳`)
  - **무결성·추적성**: `checkpoint_hash=666df9e889e4`, `fk_err=0`, `summary_mismatch=0`, `synthetic_in_db=0`, `split_overlap=0`, 홀드아웃 불일치율(`18.9%`)과 전체 불일치율(`13.9%`) 분리 집계
- **한계점**:
  - **학습셋 내 비율 상한 합성 증강**: `train=3,422건`에는 실데이터 외에 `1:3` / `<= 18` 비율 상한을 준수한 학습 전용 합성 증강 데이터 `150건`(`augmented_reviews.jsonl`)이 포함됩니다(`val=322`, `test=323`은 `--frozen-splits` 순수 실데이터).
  - **극희소 표본(`n<10`) 및 `0.0` F1 슬롯**: 테스트셋(`323건`) 내 `negative` `14건`, `mixed` `6건`뿐이라 표본 1~4건 차이에도 지표가 크게 움직이며 `portion`·`cleanliness` 부정 및 3개 `mixed`(`0건`) F1이 `0.0000`입니다. (`--class-weights` 미사용 시 10-bin `ECE=0.0139`·`Macro-F1=0.5604`이나 `Value 0/31곳`으로 보정과 탐지 간 맞바꿈이 발생)
  - **데이터 준비 등급 미달**: 전체 유효 라벨 `3,917건`(`think=False` `1,960` + `--think` `1,603` + `gemini_curated` `354`건 — `gemini-4-hydrogen` 외부 LLM 라벨링, 사람 검수 아님, Train 전용) 중 `slots<30 = 12`, `slots<100 = 12`로 **`readiness_tier = insufficient`** 상태가 유지됩니다.
  - **실버 라벨 상한 & 다수 클래스 지배**: 테스트 정답 역시 교사 LLM 실버 라벨이므로 절대 정확도가 아니라 교사-학생 일치도를 측정한 값이며, 속성별 다중클래스 `MCC`를 평균할 때 다수 클래스(`not_mentioned`) 영향으로 희소 클래스 부진이 묻힐 수 있습니다.

### 5.3 보정과 탐지의 맞바꿈 실습 (`--class-weights` 사용 vs 미사용 비교)

동일한 고정 분할(`--frozen-splits`, `Train=3,422 / Val=322 / Test=323`)에서 `--class-weights` 옵션 유무에 따른 **확률 보정(`ECE`) 대 소수 클래스 위험 탐지(`Value`) 트레이드오프**를 나란히 비교한 기준표입니다.

| 설정 (`Setting`) | 실행 명령 (`CLI`) | 체크포인트 해시 | `Macro-F1` | `Bal-Acc` | `MCC` | `10-bin ECE` | `Value (conf>=0.70)` | `Value (conf>=0.50)` |
|---|---|---|---|---|---|---|---|---|
| **`--class-weights` 사용 (기본 권장)** | `uv run 02_train_electra.py --db data/absa.db --augment-input outputs/augmented_reviews.jsonl --frozen-splits outputs/model/split_ids.json --class-weights --epochs 10 --seed 42` | `666df9e889e4` | `0.5363` | `68.52%` | `0.8322` | `0.0421` | `4/31곳` | `9/31곳` |
| **`--class-weights` 미사용 (대조군)** | `uv run 02_train_electra.py --db data/absa.db --augment-input outputs/augmented_reviews.jsonl --frozen-splits outputs/model/split_ids.json --epochs 10 --seed 42` | `e2f520eeff63` | `0.5604` | `65.81%` | `0.8548` | `0.0139` | `0/31곳` *(직전 `03` DB 실행 기준)* | `미집계` *(당시 `conf>=0.70`만 기록)* |

- **실습 포인트**: `--class-weights`를 끄면 다수 클래스 중심 보정(`ECE=0.0139`)과 `Macro-F1`(`0.5604`)은 소폭 높아지지만 소수 클래스 확신도가 떨어져 고신뢰 위험 매장이 `0/31곳`이 됩니다. 반대로 `--class-weights`를 켜면 `Bal-Acc`(`68.52%`)와 위험 매장 탐지(`4/31곳`, `conf>=0.50` `9/31곳`)가 회복되는 대신 `ECE`가 `0.0421`로 상승하는 맞바꿈이 일어납니다. (원시 감사 실행 지표는 [audit_report.md](../outputs/audit/audit_report.md) 참고)

### 5.4 의도적 범위 제외 및 타당성 (Scope Boundaries & Rationale)
- **절대 정확도 80–90% 목표 미설정**: 본 교안은 전이학습·지식 증류 파이프라인의 구조와 배치 추론 효율(순차 LLM 대비 **수백 배**, 측정 조건 상이)을 보여주는 교육용 프로젝트이며, 정확도를 80–90%까지 끌어올리는 고도화는 훈련생이 직접 프로젝트를 수행하며 달성할 목표입니다.
- **사람 골드 도전 세트 및 불일치 검수 필수 게이트 미포함**: `disagreements_for_review.csv` (`*_gold` 컬럼)가 이미 준비되어 있으므로, 골드 라벨 검수는 **수업 권장 실습 활동**(2인 1조)으로, 도전 세트 구축은 **심화 과제**로 활용합니다.

---

## 6. 한계 극복을 위한 단계별 개선 가이드

1. **골드 라벨 검수 시트 작성 (수업 실습 과제)**:
   - `outputs/teacher2/disagreements_for_review.csv`의 `*_gold` 컬럼과 무작위 표본을 2인이 독립 라벨링(`Cohen's kappa` 측정)하여 교사·학생 모델의 절대 정확도를 확인합니다.
2. **약한 희소 슬롯 집중 보강 (`portion`·`cleanliness` 부정, `mixed` 전체)**:
   ```bash
   # 부족 슬롯 진단 후 부정/복합 단서 리뷰 우선 선별 및 학습 전용 증강
   uv run 04_budget_analysis.py --db data/absa.db --mode diagnose --min-per-class 15
   uv run 05_prioritize_and_augment.py --mode augment --db data/absa.db --target-per-slot 100 --max-augment 600
   ```
3. **비혼잡 시간대 `--think` 점진 확대 (고정 분할 유지)**:
   ```bash
   # 추가 선별 ID 목록(기본값으로 test 분할 제외)을 만들어 --think 재라벨링 후 --frozen-splits로 재학습·재감사
   uv run 01_label_ollama.py --db data/absa.db --think --overwrite --ids-file outputs/teacher2/relabel_candidates.txt
   uv run 02_train_electra.py --db data/absa.db --augment-input outputs/augmented_reviews.jsonl --frozen-splits outputs/model/split_ids.json --epochs 10 --class-weights
   uv run 07_audit_mvp.py --db data/absa.db --model-dir outputs/model --analysis-dir outputs/analysis
   ```
4. **표본 확보(`n >= 10`) 후 임계값·손실 튜닝**: 각 속성 테스트셋의 `negative`/`mixed` 표본이 `10건` 이상 확보된 뒤 클래스별 확률 임계값 보정을 적용해 정밀도·재현율 균형을 맞춥니다.

---
이전: [7단계: 9대 관점 MVP 종합 감사 (`07_audit_mvp.md`)](07_audit_mvp.md) | [← README로 돌아가기](../README.md)
