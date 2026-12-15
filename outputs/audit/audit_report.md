# MVP Comprehensive Audit & Evaluation Report

> [!NOTE]
> 공개 교안용으로 내부 운영 경로 및 세부 수집 이력을 제외한 집계 감사 리포트입니다.

- **Generated At**: 2026-12-15T07:04:15+00:00
- **Database**: `data/absa.db` (17.22 MB)
- **Run Metadata**: `checkpoint_hash=666df9e889e4`, `splits=(train=3422, val=322, test=323)`, `prio_yield=tracked_priority_score`, `readiness_tier=insufficient`

## 1. Executive Scorecard (9 Dimensions)

| Dimension | Key Finding |
|-----------|-------------|
| 1. Consistency | passed=True, schema_v=2, fk_err=0, summary_mismatch=0 |
| 2. Contradiction | teacher-student disagree=544/3917 (13.9%), holdout=61/323 (18.9%), cue_contradictions=216 |
| 3. Error | orphans=0, empty=0, short(<10)=0, pii_rev=0, pii_rep=0 |
| 4. Conflict | synthetic_in_db=0, dup_ids=0, stale_hash_mismatch=0, split_overlap=0 |
| 5. Performance | test=323, macro_f1=0.5363 (present=0.6283), mcc=0.8322, ece=0.0421, bal_acc=68.52%, acc=95.77% |
| 6. Freshness (2026.12) | stale=6/3923, Python 3.12.16, PyTorch 2.15.0+cu132 |
| 7. Value | 4/31 restaurants (12.9%) have conf>=0.70 actionable risk (ref conf>=0.50: 9/31, raw>=1: 24/31) |
| 8. Efficiency | 57.95 rev/place, LLM 2.0s/rev vs KcELECTRA 420.39 rev/s (840.8x) |
| 9. Learning Difficulty | slots<30=12, slots<100=12, code=6083 LOC (12 files) |

## 2. Per-Aspect & Per-Class Performance (Held-Out Real Test Split)

| Aspect | Macro-F1 | MCC | Bal-Acc | Acc | Negative F1 (supp) | Mixed F1 (supp) |
|--------|----------|-----|---------|-----|--------------------|-----------------|
| taste | 0.5160 | 0.7005 | 66.70% | 91.95% | 0.3333 (1, n<10) | 0.0000 (4, n<10) |
| portion | 0.4430 | 0.7251 | 57.51% | 94.43% | 0.0000 (4, n<10) | 0.0000 (0, n<10) |
| price | 0.5578 | 0.8069 | 92.61% | 97.21% | 0.4000 (1, n<10) | 0.0000 (0, n<10) |
| cleanliness | 0.4842 | 0.9132 | 48.51% | 98.14% | 0.0000 (1, n<10) | 0.0000 (1, n<10) |
| atmosphere | 0.5619 | 0.9014 | 56.28% | 95.05% | 0.3333 (3, n<10) | 0.0000 (1, n<10) |
| kindness | 0.6549 | 0.9461 | 89.54% | 97.83% | 0.6667 (4, n<10) | 0.0000 (0, n<10) |

> Aggregation note: `Macro-F1` averages all 4 classes (including 0-support classes as `0.0`), whereas `Balanced Accuracy` averages recall only over classes present in `y_true`, `Mean MCC` averages per-aspect multiclass MCC (each aspect's MCC is weighted toward majority-class agreement), and scalar `ece` uses 10 uniform bins `[0.0, 0.1), ..., [0.9, 1.0]` (separate from the 4-bin summary table below).

### Full 4-Class Breakdown (Support, Precision, Recall, F1)

| Aspect | Class | Support | Precision | Recall | F1 |
|--------|-------|---------|-----------|--------|----|
| taste | not_mentioned | 49 | 0.8718 | 0.6939 | 0.7727 |
| taste | positive | 269 | 0.9424 | 0.9740 | 0.9580 |
| taste | negative | 1 | 0.2000 | 1.0000 | 0.3333 |
| taste | mixed | 4 | 0.0000 | 0.0000 | 0.0000 |
| portion | not_mentioned | 284 | 0.9621 | 0.9824 | 0.9721 |
| portion | positive | 35 | 0.8667 | 0.7429 | 0.8000 |
| portion | negative | 4 | 0.0000 | 0.0000 | 0.0000 |
| portion | mixed | 0 | 0.0000 | 0.0000 | 0.0000 |
| price | not_mentioned | 298 | 0.9866 | 0.9866 | 0.9866 |
| price | positive | 24 | 0.9048 | 0.7917 | 0.8444 |
| price | negative | 1 | 0.2500 | 1.0000 | 0.4000 |
| price | mixed | 0 | 0.0000 | 0.0000 | 0.0000 |
| cleanliness | not_mentioned | 283 | 0.9860 | 0.9929 | 0.9894 |
| cleanliness | positive | 38 | 0.9474 | 0.9474 | 0.9474 |
| cleanliness | negative | 1 | 0.0000 | 0.0000 | 0.0000 |
| cleanliness | mixed | 1 | 0.0000 | 0.0000 | 0.0000 |
| atmosphere | not_mentioned | 181 | 0.9613 | 0.9613 | 0.9613 |
| atmosphere | positive | 138 | 0.9496 | 0.9565 | 0.9531 |
| atmosphere | negative | 3 | 0.3333 | 0.3333 | 0.3333 |
| atmosphere | mixed | 1 | 0.0000 | 0.0000 | 0.0000 |
| kindness | not_mentioned | 235 | 0.9832 | 0.9957 | 0.9894 |
| kindness | positive | 84 | 0.9875 | 0.9405 | 0.9634 |
| kindness | negative | 4 | 0.6000 | 0.7500 | 0.6667 |
| kindness | mixed | 0 | 0.0000 | 0.0000 | 0.0000 |

## 3. Curriculum 3-Way Trade-off (Performance × Dec 2026 Currency × Trainee Learning Difficulty)

| Stage | Performance | Dec 2026 Currency | Trainee Learning Difficulty | Verdict |
|-------|-------------|-------------------|---------------------------|---------|
| 00_collect_naver.py | High (filter-chip + API interception) | High (Playwright network interception) | High (895 LOC, 23 CLI flags, Playwright listeners) | Instructor Appendix — exceeds beginner ceiling; keep for demo/reference |
| absa_db.py + migrate | High (WAL, UPSERT, staleness tracking) | High (SQLite 3.53 WAL, no heavy ORM) | Medium-High (934 LOC repository, pure stdlib sqlite3) | Instructor-provided storage module; trainees learn SQLite patterns |
| 01_label_ollama.py | High (Gemma 4 12B QAT + structured JSON) | High (local QAT LLM + fallback) | Low-Medium (328 LOC, clean REST + JSON schema) | Curriculum sweet spot (Core Lab; run on team RTX 3060 server) |
| 02_train + 03_analyze | Macro-F1 0.5363, Bal-Acc 68.52%, Acc 95.77%, 420.39 rev/s (batch=64) | High (PyTorch 2.15 + native bf16 guard + KcELECTRA) | Low-Medium (253-244 LOC, standard PyTorch loop) | Curriculum sweet spot (Core Lab; runs on Ubuntu RTX 3060 CUDA 13.x / Ampere+ or CPU) |
