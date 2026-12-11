[← README로 돌아가기](../README.md) | [소스 코드 보기: `01_label_ollama.py`](../01_label_ollama.py)

# 1단계: Gemma 4 구조화 실버 라벨링 (`01_label_ollama.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)
리뷰 1,600건을 사람이 직접 읽고 6개 속성 × 4클래스로 라벨링하려면 며칠이 걸립니다.
대신 로컬 GPU(RTX 3060 12GB)에서 **Gemma 4 12B QAT** 모델을 **교사(Teacher)**로 사용해 초기 정답지(실버 라벨)를 자동 생성합니다. 이때 LLM이 자유 문장으로 답하면 파싱이 깨지므로 Ollama의 **Structured JSON Schema** 기능으로 출력 형식을 100% 고정합니다.

---

## 2. 파일의 기본 뼈대와 흐름 (Mermaid)

```text
01_label_ollama.py
├── [1] 스키마 & 프롬프트: LABEL_SCHEMA (6속성 x 4클래스 JSON Schema), SYSTEM_PROMPT
├── [2] 모델 선택 & 폴백: fetch_installed_models(), select_initial_model() (12B -> e4b)
├── [3] LLM 호출 & 검증: call_ollama_label(), validate_labels()
├── [4] 자원 해제: unload_ollama_model() (keep_alive=0)
└── [5] 진입점: main() -> DB 조회 -> 추론 루프 -> 건별 짧은 커밋
```

```mermaid
flowchart TD
    A["SQLite 조회 (v_pending_reviews)"] --> B["우선순위 정렬 (priority_score DESC, --limit)"]
    B --> C{"Ollama 모델 선택"}
    C -- "12B 설치됨" --> D["gemma4:12b-it-qat"]
    C -- "미설치/연결 오류" --> E["gemma4:e4b-it-qat (폴백)"]
    D --> F["/api/chat (format=LABEL_SCHEMA, think=false)"]
    E --> F
    F --> G{"6속성 x 4클래스 스키마 검증"}
    G -- "통과" --> H["upsert_review_labels() (is_stale=0, labeled_text_hash 저장)"]
    G -- "실패" --> I["최대 3회 재시도 후 스킵"]
    H --> J["완료 후 keep_alive=0 VRAM 언로드"]
```

---

## 3. 핵심 구성요소 상세 해설

| 요소 | 역할 | 훈련생 포인트 |
|------|------|---------------|
| `LABEL_SCHEMA` | JSON Schema | Ollama가 토큰 생성 단계에서 6개 속성 키와 4개 enum 값 외에는 출력하지 못하게 제한 |
| `think: false` | 추론 비활성화 | 불필요한 생각(CoT) 토큰 생성을 꺼서 건당 라벨링 속도를 ~2초로 단축 |
| `select_initial_model()` | 폴백 전략 | 12B 모델이 없거나 HTTP 실패 시 더 가벼운 `gemma4:e4b-it-qat`으로 자동 전환 |
| `unload_ollama_model()` | VRAM 해제 | Ollama가 `8.6GB` VRAM을 계속 잡고 있으면 다음 `02_train_electra.py`가 OOM으로 죽으므로 필수 |

---

## 4. 단계별 완성 과정

1. **1단계: JSON Schema로 100% 파싱 안정성 확보**
   - `additionalProperties: False`를 걸어 LLM이 임의 키를 추가하지 못하게 막습니다.
2. **2단계: DB 잠금 없는 건별 저장**
   - 먼저 `get_pending_reviews()`로 작업 목록만 메모리로 읽은 뒤 **DB 연결을 닫고** Ollama 호출을 진행합니다.
   - 응답이 올 때마다 잠깐 DB를 열어 `upsert_review_labels()`로 저장하므로 중간에 멈춰도 작업이 보존됩니다.
3. **3단계: 완료 후 VRAM 언로드**
   - `--no-unload-after`를 주지 않는 한 종료 직전 `keep_alive: 0`을 보내 GPU 메모리를 깨끗이 비웁니다.

---

## 5. 실행 예시 및 예상 출력
```bash
uv run 01_label_ollama.py --db data/absa.db --limit 60
# [Labeling] DB reviews=60, Fresh=0, Stale=0, Selected pending=60
# Labeling (gemma4:12b-it-qat): 100%|██████| 60/60 [01:58<00:00, 1.97s/it]
# [Done] Labeled 60 reviews, failed 0. Saved to: data/absa.db
# [Ollama] Unloaded 'gemma4:12b-it-qat' from VRAM.
```

---

## 6. 자주 하는 실수 & FAQ
- **Q. Ollama 연결 거부(`ConnectionRefusedError`)가 뜹니다.**
  - 별도 터미널이나 서비스에서 `ollama serve`가 실행 중인지, `ollama list`에 `gemma4:12b-it-qat` 또는 `gemma4:e4b-it-qat`이 있는지 확인하세요.

---
이전: [0단계 수집기 (`00_collect_naver.md`)](00_collect_naver.md) | 다음: [2단계: KcELECTRA 파인튜닝 (`02_train_electra.md`)](02_train_electra.md)
