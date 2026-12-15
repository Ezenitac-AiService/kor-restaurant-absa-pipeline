[← README로 돌아가기](../README.md) | [소스 코드 보기: `07_audit_mvp.py`](../07_audit_mvp.py)

# 7단계: 9대 관점 MVP 종합 감사 (`07_audit_mvp.py`)

## 1. 이 모듈은 왜 필요할까? (배경과 역할)
모델 학습이 끝나고 `"정확도 95%!"`가 나왔다고 해서 프로젝트가 끝난 것이 아닙니다.
실제로 데이터 누수는 없는지, 드문 클래스(`negative`, `mixed`) 성능은 괜찮은지, 최신(2026년 12월) 방법론에 맞는지, 그리고 **훈련생 교안으로 쓰기에 코드가 너무 어렵지는 않은지**까지 종합적으로 점검해야 합니다.
`07_audit_mvp.py`는 운영 DB를 전혀 건드리지 않는 **읽기 전용(`mode=ro`) 9대 관점 감사 도구**입니다.

---

## 2. 파일의 기본 뼈대와 흐름 (Mermaid)

```text
07_audit_mvp.py
├── [1] get_readonly_connection(): SQLite file:...?mode=ro 읽기 전용 연결
├── [2] 1~4 무결성 감사: audit_consistency(), audit_contradictions(), audit_errors(), audit_conflicts()
├── [3] 5~8 성능·최신성·가치·효율: audit_performance(), audit_freshness(), audit_value(), audit_efficiency()
├── [4] 9 학습 난이도 & 3자 절충: _analyze_code_complexity(), audit_learning_difficulty()
└── [5] 산출물 출력: export_hard_samples() & write_audit_reports()
```

```mermaid
flowchart TD
    DB[("data/absa.db (mode=ro 읽기 전용)")] --> G1["1~4. 무결성 감사 (일관성/모순/오류/충돌)"]
    DB --> G2["5. 성능 감사 (실데이터 Test 6x4 F1, 혼동행렬, 캘리브레이션)"]
    CKPT["outputs/model/best_electra_absa.pt"] --> G2
    DB --> G3["6~8. 최신성(2026.12) · 비즈니스 가치 · 효율(가속비)"]
    CODE["*.py (AST 코드 복잡도)"] --> G4["9. ML 난이도 + 교안 3자 절충 매트릭스"]
    G1 --> RPT["outputs/audit/audit_report.{json,md}"]
    G2 --> RPT
    G3 --> RPT
    G4 --> RPT
    G2 --> HS["outputs/audit/hard_samples.{jsonl,csv}"]
```

---

## 3. 9대 감사 관점 한눈에 보기

| 번호 | 관점 | 점검 내용 |
|------|------|-----------|
| 1 | **일관성 (`Consistency`)** | `schema_meta(version=2)`, FK 무결성, enum 유효성, `restaurant_summary.json` 수치 일치 |
| 2 | **모순 (`Contradiction`)** | 교사(Gemma 4)-학생(KcELECTRA) 전체 및 **홀드아웃(`holdout`)** 불일치율, 부정 단서(`NEGATIVE_MIXED_CUES`) 미포착 건수 |
| 3 | **오류 (`Error`)** | 고아 리뷰, 빈 텍스트, 10자 미만 단문, 미마스킹 PII(`PHONE_RE`/`EMAIL_RE`), 체크포인트 유효성 |
| 4 | **충돌 (`Conflict`)** | DB 내 합성 데이터(`syn_`) 유입 여부, 중복 ID, `stale` 해시 불일치, `split_ids.json` 기준 분할 겹침·누락 |
| 5 | **성능 (`Performance`)** | `split_ids.json` 고정 홀드아웃 Test셋 4클래스 `Macro-F1` · `Balanced Accuracy` · `Acc`, 혼동행렬, `support<10`(`n<10`) 표기 |
| 6 | **최신성 (`Freshness`)** | 데이터 `is_stale` 비율 + 2026.12 라이브러리·방법론 트렌드(Soft-label, Dual Filtering 등) 대조 |
| 7 | **가치 (`Value`)** | `conf >= 0.70` 고신뢰 부정/복합 리뷰 비율(`>=3%` 또는 `>=3건`) 기준 실행 가능한 위험 매장 비율 (원시 1건 이상 참고치 병기) |
| 8 | **효율 (`Efficiency`)** | 매장당 리뷰 수, DB 용량, LLM 순차(1건) 대비 KcELECTRA 배치(64건) 추론 가속비, 우선순위 적중률 |
| 9 | **학습 난이도 (`Learning Difficulty`)** | ML 클래스 불균형 + 파이썬 AST 코드 복잡도 + **성능×최신성×교안 난이도 3자 절충표** |

> [!NOTE]
> 최신 감사(`audit_report.md`)에서는 `holdout` 불일치율(`18.9%`), `conf >= 0.70` 위험 매장(`4/31곳`, `12.9%`; `conf >= 0.50` 참고치 `9/31곳`), 그리고 희소 슬롯 부족(`slots<30 = 12`, `readiness_tier = insufficient`)이 함께 진단됩니다. 평가의 좋은 점·한계점 및 단계별 개선 가이드는 [8단계 추론 모드 비교 (`08_compare_think_mode.md`)](08_compare_think_mode.md)를 참고하세요.

---

## 4. 실행 예시
```bash
# 전체 9대 관점 감사 + 하드샘플(불일치/저신뢰 경계) 추출
uv run 07_audit_mvp.py --db data/absa.db --model-dir outputs/model --analysis-dir outputs/analysis --output-dir outputs/audit

# 모델 평가 생략 후 DB 무결성·코드 복잡도만 빠르게 점검
uv run 07_audit_mvp.py --db data/absa.db --skip-model-eval
```

---

## 5. 자주 하는 실수 & FAQ
- **Q. 감사 실행 중 실수로 DB가 수정될 위험은 없나요?**
  - `file:<path>?mode=ro` URI 모드로 열기 때문에 SQLite 엔진 차원에서 쓰기(`INSERT`/`UPDATE`/`DELETE`)가 물리적으로 차단됩니다.

---
이전: [6단계 (`06_collect_until_target.md`)](06_collect_until_target.md) | [추론 모드 비교 (`08_compare_think_mode.md`)](08_compare_think_mode.md) | [← README로 돌아가기](../README.md)
