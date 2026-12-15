[← README로 돌아가기](../README.md) | [소스 코드 보기: `02_train_electra.py`](../02_train_electra.py)

# 2단계: KcELECTRA 파인튜닝 (`02_train_electra.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)
1단계의 Gemma 4 12B 모델은 똑똑하지만 1건씩 순차 추론 시 시간이 오래 걸려, 정제 후 `5,505`건을 모두 분석하려면 수 시간이 필요합니다.
반면 경량 인코더(**KcELECTRA-base-v2022**, 교안 기준선 `666df9e889e4` 재현성 유지를 위해 고정)를 1단계 실버 라벨로 파인튜닝(지식 증류)하면 배치 추론 시 순차 LLM 대비 **수백 배** 빠르게 수천 건을 몇 초 만에 분석할 수 있습니다(측정 조건 상이).

---

## 2. 파일의 기본 뼈대와 흐름 (Mermaid)

```text
02_train_electra.py
├── [1] parse_args(): --db, --augment-input, --epochs, --class-weights 등 CLI 인자
└── [2] main():
    ├── DB에서 is_stale=0 실데이터 로드 + 선택적 --augment-input 결합
    ├── split_train_val_test_safe() -> Val/Test는 순수 실데이터만 유지
    ├── 6개 속성별 CrossEntropyLoss (+ 선택적 역빈도 클래스 가중치)
    ├── bfloat16 AMP 학습 루프 + Val Macro-F1 기준 최적 가중치 저장 + EarlyStopping
    └── 홀드아웃 Test셋 최종 평가 및 오답 샘플 출력
```

```mermaid
flowchart LR
    DB[("data/absa.db (is_stale=0)")] --> S["split_train_val_test_safe(seed=42)"]
    AUG["augmented_reviews.jsonl (선택)"] --> TR["Train Split"]
    S --> TR
    S --> VA["Val Split (Real Only)"]
    S --> TE["Test Split (Real Only)"]
    TR --> M["MultiHeadElectraClassifier (6-Head)"]
    VA --> ES["Val Macro-F1 체크포인트 & EarlyStopping"]
    M --> ES
    ES --> CKPT["outputs/model/best_electra_absa.pt"]
    CKPT --> EVAL["Test Eval & 오답 분석"]
    TE --> EVAL
```

---

## 3. 핵심 구성요소 상세 해설

| 요소 | 역할 | 훈련생 포인트 |
|------|------|---------------|
| `get_labeled_reviews(include_stale=False)` | DB 조회 | 본문이 수정되어 무효화된 `is_stale=1` 라벨은 자동으로 학습에서 제외 |
| `--augment-input` | 합성 증강 결합 | `is_synthetic=True`로 표시되므로 `Val`/`Test`에는 절대 들어가지 않음 |
| `--class-weights` | 불균형 보정 | 소수 클래스(`negative`, `mixed`) 손실에 최대 `5.0`배 가중치 부여 |
| `EarlyStopping (patience=3)` | 과적합 방지 | `val_macro_f1`이 3에폭 연속 개선되지 않으면 학습을 조기 종료 |

---

## 4. 단계별 완성 과정

1. **1단계: 대표성 편향 방지 & 희소 클래스 층화 분할**
   - `selection_source="prioritized"`와 `is_synthetic=True`를 `Val`/`Test`에서 제외하는 이유는 **테스트셋 대표성 편향(불만 키워드 과대표) 방지**이며, `split_ids.json` 고정은 **감사 재분할 데이터 누수 방지**입니다.
   - 순수 무작위 실데이터는 희소(`negative`/`mixed`) 클래스 보존형 층화 분할(`stratify`, 소규모 샘플 안전 폴백 포함)을 거쳐 `Val`/`Test`에 균형 있게 배치됩니다.
2. **2단계: 6-Head 손실 합산 학습**
   - 매 배치마다 6개 속성의 `CrossEntropyLoss`를 각각 구해 평균(`loss = sum(...) / 6`)내어 역전파합니다.
   - RTX 3060(Ampere, Compute Capability 8.6)에서는 `torch.bfloat16` AMP로 속도와 메모리를 절약합니다.
3. **3단계: 최적 체크포인트 저장 및 `Macro-F1`·`MCC`·`Balanced Accuracy` 평가**
   - `outputs/model/best_electra_absa.pt`와 `model_config.json`, `split_ids.json`, `eval_report.json`을 저장하고, **Macro-F1**, **다중 클래스 MCC**, **Balanced Accuracy**(클래스별 재현율 평균)를 함께 출력합니다.
   - 최신 실행(고정 홀드아웃 `323건`, `--frozen-splits --class-weights --seed 42`)에서 **4클래스 `Macro-F1` `0.5363`** (등장 클래스 기준(present-only) `0.6283`), <strong>`Balanced Accuracy` `68.52%`</strong>, **Mean `MCC` `0.8322`**(속성별 다중클래스 MCC 평균 시 희소 클래스가 묻힘, `Accuracy` `95.77%`, 10-bin `ECE` `0.0421`)가 관찰되었으며, `021` 이전 동일 분할(`0.6197`) 대비 변화와 `--class-weights` 미사용(`ECE=0.0139`) 트레이드오프는 [README 평가 요약](../README.md#3-mvp-실증-및-9대-관점-감사-성과) 및 [8단계 추론 비교 문서](08_compare_think_mode.md)를 참고하세요.

---

## 5. 실행 예시
```bash
# 기본 학습
uv run 02_train_electra.py --db data/absa.db --epochs 10 --class-weights

# 합성 증강 데이터 포함 학습
uv run 02_train_electra.py --db data/absa.db --augment-input outputs/augmented_reviews.jsonl --epochs 10 --class-weights
```

---

## 6. 자주 하는 실수 & FAQ
- **Q. `CUDA out of memory`가 발생합니다.**
  - 공용 팀 서버에서 다른 팀원이 `gemma4:12b-it-qat`을 사용 중일 수 있으므로 `ollama stop`으로 남의 모델을 내리지 말고 `--batch-size 8` 또는 `--batch-size 16`으로 낮추거나 학습 시간대를 조율하세요. (`nvidia-smi`로 여유 VRAM 확인 가능)

---
이전: [1단계 (`01_label_ollama.md`)](01_label_ollama.md) | 다음: [3단계: 버전·증분 추론 및 리포트 (`03_analyze_reviews.md`)](03_analyze_reviews.md)
