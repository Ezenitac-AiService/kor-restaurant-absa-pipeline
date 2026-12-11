[← README로 돌아가기](../README.md) | [소스 코드 보기: `07_audit_mvp.py`](../07_audit_mvp.py)

# 7단계: 9대 관점 MVP 종합 감사 (`07_audit_mvp.py`)

## 1. 학습 목표
- 완성된 ML 파이프라인을 **일관성·모순·오류·충돌·성능·최신성·가치·효율·학습난이도**의 9가지 기준으로 객관적으로 검증하는 감사 프레임워크를 이해합니다.
- SQLite **읽기 전용 URI(`mode=ro`)**를 사용해 운영 DB를 전혀 건드리지 않고 검증하는 안전 패턴을 배웁니다.
- 훈련생 교안 관점에서 **성능 × 최신성(2026.12) × 학습 난이도**의 **3자 절충(Trade-off)** 평가 방법을 익힙니다.

## 2. 동작 흐름 (Mermaid)

```mermaid
flowchart TD
    DB[("data/absa.db (mode=ro 읽기 전용)")] --> G1["1~4. 무결성 감사 (Consistency/Contradiction/Error/Conflict)"]
    DB --> G2["5. 성능 감사 (Test 248건 6x4 F1, 혼동행렬, 캘리브레이션)"]
    CKPT["outputs/model/best_electra_absa.pt"] --> G2
    DB --> G3["6~8. 최신성(2026.12) · 비즈니스 가치 · 효율(가속비)"]
    CODE["*.py (AST 코드 복잡도)"] --> G4["9. ML 난이도 + 교안 3자 절충 매트릭스"]
    G1 --> RPT["outputs/audit/audit_report.{json,md}"]
    G2 --> RPT
    G3 --> RPT
    G4 --> RPT
    G2 --> HS["outputs/audit/hard_samples.{jsonl,csv}"]
```

## 3. 주요 실행 예시
```bash
# 전체 9대 관점 감사 및 하드샘플 추출
uv run 07_audit_mvp.py --db data/absa.db --model-dir outputs/model --analysis-dir outputs/analysis --output-dir outputs/audit

# 모델 추론 생략 후 DB 무결성·가치·효율·코드 복잡도만 빠르게 점검
uv run 07_audit_mvp.py --db data/absa.db --skip-model-eval
```

---
이전 단계: [6단계 (`06_collect_until_target.md`)](06_collect_until_target.md) | 참고: [공통 모듈 (`absa_common.md`)](absa_common.md)
