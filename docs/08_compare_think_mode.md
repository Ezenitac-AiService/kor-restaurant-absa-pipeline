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

# 2) 테스트셋 전체 비교 및 불일치 CSV 생성 (중단 시 자동 이어하기)
uv run 08_compare_think_mode.py --split-ids outputs/model/split_ids.json --split test
```

---
이전: [7단계: 9대 관점 MVP 종합 감사 (`07_audit_mvp.md`)](07_audit_mvp.md) | [← README로 돌아가기](../README.md)
