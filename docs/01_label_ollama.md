[← README로 돌아가기](../README.md) | [소스 코드 보기: `01_label_ollama.py`](../01_label_ollama.py)

# 1단계: Gemma 4 구조화 실버 라벨링 (`01_label_ollama.py`)

## 1. 학습 목표
- 로컬 LLM(**Gemma 4 12B QAT**)을 교사(Teacher) 모델로 활용해 6개 속성 × 4개 클래스 실버 라벨을 생성하는 원리를 이해합니다.
- Ollama `format` JSON Schema + `think: false` 옵션으로 **100% 스키마 적합 출력**을 강제하는 방법을 익힙니다.
- Primary 모델(`gemma4:12b-it-qat`) 실패 시 경량 Fallback 모델(`gemma4:e4b-it-qat`)로 자동 전환하고, 종료 시 VRAM을 언로드하는 자원 관리 패턴을 배웁니다.

## 2. 동작 흐름 (Mermaid)

```mermaid
flowchart TD
    A["SQLite 조회 (v_pending_reviews)"] --> B["우선순위 정렬 (priority_score DESC, limit 적용)"]
    B --> C{"Ollama 모델 선택"}
    C -- "설치됨" --> D["gemma4:12b-it-qat"]
    C -- "미설치/오류" --> E["gemma4:e4b-it-qat (폴백)"]
    D --> F["/api/chat (format=LABEL_SCHEMA, think=false)"]
    E --> F
    F --> G{"6속성 x 4클래스 스키마 검증"}
    G -- "유효" --> H["upsert_review_labels() (is_stale=0, labeled_text_hash 기록)"]
    G -- "실패" --> I["최대 3회 재시도 후 스킵"]
    H --> J["완료 후 keep_alive=0 VRAM 언로드"]
```

## 3. 핵심 설계 포인트
- **증분 & Stale 재라벨링**: `v_pending_reviews` 뷰를 통해 미라벨 리뷰뿐 아니라 본문이 수정되어 `is_stale = 1`이 된 리뷰만 자동으로 선별해 라벨링합니다.
- **VRAM 경합 방지**: 라벨링 완료 후 `keep_alive: 0` 요청으로 Ollama 모델을 VRAM에서 내려, 이후 2단계 PyTorch 학습 시 `CUDA out of memory`를 방지합니다.

## 4. 주요 실행 예시
```bash
# 우선순위가 높은 미라벨/stale 리뷰 400건 라벨링
uv run 01_label_ollama.py --db data/absa.db --limit 400

# 모델 지정 및 완료 후 VRAM 언로드 비활성화 옵션
uv run 01_label_ollama.py --db data/absa.db --ollama-model gemma4:12b-it-qat --no-unload-after
```

---
이전 단계: [0단계 (`00_collect_naver.md`)](00_collect_naver.md) | 다음 단계: [2단계: KcELECTRA 파인튜닝 (`02_train_electra.md`)](02_train_electra.md)
