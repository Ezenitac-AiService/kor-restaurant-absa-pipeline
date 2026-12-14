# MVP Comprehensive Audit & Evaluation Report

- **Generated At**: 2026-12-14T10:34:25+00:00
- **Database**: `data/absa.db` (13.42 MB)
- **Run Metadata**: `checkpoint_hash=730acd13c52d`, `splits=(train=5286, val=322, test=323)`, `prio_yield=tracked_priority_score`, `readiness_tier=insufficient`

## 1. Executive Scorecard (9 Dimensions)

| Dimension | Key Finding |
|-----------|-------------|
| 1. Consistency | passed=True, schema_v=2, fk_err=0, summary_mismatch=0 |
| 2. Contradiction | teacher-student disagree=141/3141 (4.5%), holdout=62/323 (19.2%), cue_contradictions=205 |
| 3. Error | orphans=0, empty=0, short(<10)=0, pii_rev=0, pii_rep=0 |
| 4. Conflict | synthetic_in_db=0, dup_ids=0, stale_hash_mismatch=0, split_overlap=0 |
| 5. Performance | test=323, macro_f1=0.6197, bal_acc=76.19%, acc=95.67% |
| 6. Freshness (2026.12) | stale=10/3151, Python 3.12.16, PyTorch 2.15.0+cu132 |
| 7. Value | 14/31 restaurants (45.2%) have conf>=0.70 actionable risk (raw>=1: 29/31) |
| 8. Efficiency | 57.95 rev/place, LLM 10.0s/rev vs KcELECTRA 442.02 rev/s (4420.2x) |
| 9. Learning Difficulty | slots<30=12, slots<100=12, code=5819 LOC (12 files) |

## 2. Per-Aspect & Per-Class Performance (Held-Out Real Test Split)

| Aspect | Macro-F1 | Bal-Acc | Acc | Negative F1 (supp) | Mixed F1 (supp) |
|--------|----------|---------|-----|--------------------|-----------------|
| taste | 0.7610 | 89.20% | 92.88% | 0.6667 (1, n<10) | 0.6000 (4, n<10) |
| portion | 0.4496 | 63.47% | 94.74% | 0.0000 (4, n<10) | 0.0000 (0, n<10) |
| price | 0.7201 | 94.33% | 98.45% | 1.0000 (1, n<10) | 0.0000 (0, n<10) |
| cleanliness | 0.4850 | 49.08% | 98.14% | 0.0000 (1, n<10) | 0.0000 (1, n<10) |
| atmosphere | 0.6535 | 71.70% | 92.88% | 0.7500 (3, n<10) | 0.0000 (1, n<10) |
| kindness | 0.6491 | 89.37% | 96.90% | 0.6667 (4, n<10) | 0.0000 (0, n<10) |

## 3. Curriculum 3-Way Trade-off (Performance × Dec 2026 Currency × Trainee Learning Difficulty)

| Stage | Performance | Dec 2026 Currency | Trainee Learning Difficulty | Verdict |
|-------|-------------|-------------------|---------------------------|---------|
| 00_collect_naver.py | High (filter-chip + API interception) | High (Playwright network interception) | High (895 LOC, 23 CLI flags, Playwright listeners) | Instructor Appendix — exceeds beginner ceiling; keep for demo/reference |
| absa_db.py + migrate | High (WAL, UPSERT, staleness tracking) | High (SQLite 3.53 WAL, no heavy ORM) | Medium-High (934 LOC repository, pure stdlib sqlite3) | Instructor-provided storage module; trainees learn SQLite patterns |
| 01_label_ollama.py | High (Gemma 4 12B QAT + structured JSON) | High (local QAT LLM + fallback) | Low-Medium (328 LOC, clean REST + JSON schema) | Curriculum sweet spot (Core Lab; run on team RTX 3060 server) |
| 02_train + 03_analyze | Macro-F1 0.6197, Bal-Acc 76.19%, Acc 95.67%, 442.02 rev/s (batch=64) | High (PyTorch 2.15 + native bf16 guard + KcELECTRA) | Low-Medium (224-244 LOC, standard PyTorch loop) | Curriculum sweet spot (Core Lab; runs on Ubuntu RTX 3060 CUDA 13.x / Ampere+ or CPU) |
