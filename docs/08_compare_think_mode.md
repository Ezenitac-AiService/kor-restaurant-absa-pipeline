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

# 3) 선별 --think 재라벨링 후보 500건 추출 (불일치 -> 우선선별 -> 부정단서 순, --exclude-split test 선택 가능)
uv run 08_compare_think_mode.py --db data/absa.db --split-ids outputs/model/split_ids.json --exclude-split test --export-relabel-candidates outputs/teacher2/relabel_candidates.txt --candidate-limit 500
```

---

## 5. 실증 비교·재학습 평가 결과 (좋은 점 vs 한계점)

`split_ids.json`의 홀드아웃 테스트셋(`287건`)에 대해 `08_compare_think_mode.py`를 실행하고, 고가치 후보 `500건`을 `01_label_ollama.py --think --overwrite`로 재라벨링한 뒤 `05` → `02` → `03` → `07`을 재실행한 실측 결과입니다.

### 5.1 교사 모델 추론 모드 비교 (`think=False` vs `think=True`, `test=287`)
- `empty_thinking_count = 0` (287건 모두 정상 추론 생성), 평균 소요 시간 **`15.85초/건`**, 전체 완전 일치율 **`88.15%`**
- 속성별 일치율 / `Cohen's kappa`: `taste` `96.86% / 0.8612`, `portion` `96.52% / 0.8389`, `price` `99.30% / 0.9549`, `cleanliness` `99.30% / 0.9684`, `atmosphere` `96.17% / 0.9242`, `kindness` `98.26% / 0.9588`

### 5.2 학생 모델(KcELECTRA) 평가: 좋은 점과 한계점
- **좋은 점 (강점)**:
  - **전이학습·지식 증류 효과 입증**: 선별 `500건` `--think` 재라벨링 후 `05 → 02 → 03 → 07`을 순차 재실행한 결과, `Balanced Accuracy` **`65.51% → 79.23%` (`+13.72%p`)**, `Mean Macro-F1` **`0.5425 → 0.6346` (`+0.0921`)**, 등장 클래스 상한 `Macro-F1` **`0.7801`**을 달성해 경량 학생 모델(`413.5건/s`, `~827배` 가속)의 실효성을 입증했습니다. (단, 테스트셋 구성이 직전 `248건`에서 `287건`으로 달라졌으므로 직전 `0.6974`와 직접 비교하지 않습니다.)
  - **주요 부정·복합 포착**: `portion` 부정 F1 `1.0000` (`2건, n<10`), `cleanliness` 부정 F1 `1.0000` (`1건, n<10`), `kindness` 부정 F1 `0.8000` (`2건, n<10`), `taste` 복합 F1 `0.4444` (`3건, n<10`)
  - **무결성·가치 분리**: `fk_err=0`, `summary_mismatch=0`, `synthetic_in_db=0`, `split_overlap=0`, 홀드아웃 불일치율(`17.4%`)과 전체 불일치율(`4.1%`) 분리 집계, 고신뢰(`conf>=0.70`) 위험 매장 `15/31곳 (48.4%)` 산출
- **한계점**:
  - **학습셋 내 합성 증강 비중**: `train=3,763건` 중 **`1,798건`이 학습 전용 합성 증강 데이터**(실데이터 `1,965건`)입니다(`val=286`, `test=287`은 순수 실데이터).
  - **극희소 표본(`n<10`) 및 `0.0` F1 슬롯**: 테스트셋(`287건`) 내 `negative` `1~2건`, `mixed` `0~3건`뿐이라 `taste` 부정(`2건`), `price` 부정(`1건`), `atmosphere` 복합(`1건`) 및 4개 속성 `mixed`(`0건`)의 F1이 `0.0000`이며 통계적 신뢰구간이 매우 넓습니다.
  - **데이터 준비 등급 미달**: 전체 유효 라벨 `2,541건` 중 `slots<30 = 12`, `slots<100 = 12`로 **`readiness_tier = insufficient`** 상태가 유지됩니다.
  - **실버 라벨 상한 & 부분 적용**: 테스트 정답 역시 `Gemma 4` 실버 라벨(`2,041건` `think=False` + `500건` `think=True`)이므로 절대 정확도가 아니라 교사-학생 일치도를 측정한 값이며, `--think` 속도(`15.85초/건`) 제약으로 일부만 보강되었습니다.

### 5.3 의도적 범위 제외 및 타당성 (Scope Boundaries & Rationale)
- **절대 정확도 80~90% 목표 미설정**: 본 교안은 전이학습·지식 증류 파이프라인의 구조와 효율(`~827배` 가속)을 증명하는 교육용 프로젝트이며, 정확도를 80~90%까지 끌어올리는 고도화는 훈련생이 직접 프로젝트를 수행하며 달성할 목표입니다.
- **사람 골드 도전 세트(100~200건) 및 불일치 34건 필수 검수 미포함**: `disagreements_for_review.csv` (`*_gold` 컬럼)가 이미 준비되어 있으므로, 골드 라벨 검수·도전 세트 구축은 **수업 중 선택 실습(2인 1조) 또는 심화 과제**로 활용합니다.

---

## 6. 한계 극복을 위한 단계별 개선 가이드

1. **골드 라벨 검수 시트 작성 (200~300건)**:
   - `outputs/teacher2/disagreements_for_review.csv`의 `*_gold` 컬럼과 무작위 표본을 2인이 독립 라벨링(`Cohen's kappa` 측정)하여 교사·학생 모델의 절대 정확도를 확인합니다.
2. **약한 희소 슬롯 집중 보강 (`taste`·`price` 부정, `mixed` 전체)**:
   ```bash
   # 부족 슬롯 진단 후 부정/복합 단서 리뷰 우선 선별 및 학습 전용 증강
   uv run 04_budget_analysis.py --db data/absa.db --mode diagnose --min-per-class 15
   uv run 05_prioritize_and_augment.py --mode augment --db data/absa.db --target-per-slot 100 --max-augment 600
   ```
3. **비혼잡 시간대 `--think` 점진 확대**:
   ```bash
   # 추가 선별 ID 목록을 만들어 --think 재라벨링 후 재학습·재감사
   uv run 01_label_ollama.py --db data/absa.db --think --overwrite --ids-file outputs/teacher2/relabel_candidates.txt
   uv run 02_train_electra.py --db data/absa.db --augment-input outputs/augmented_reviews.jsonl --epochs 10 --class-weights
   uv run 07_audit_mvp.py --db data/absa.db --model-dir outputs/model --analysis-dir outputs/analysis
   ```
4. **표본 확보(`n >= 10`) 후 임계값·손실 튜닝**: 각 속성 테스트셋의 `negative`/`mixed` 표본이 `10건` 이상 확보된 뒤 클래스별 확률 임계값 보정을 적용해 정밀도·재현율 균형을 맞춥니다.

---
이전: [7단계: 9대 관점 MVP 종합 감사 (`07_audit_mvp.md`)](07_audit_mvp.md) | [← README로 돌아가기](../README.md)
