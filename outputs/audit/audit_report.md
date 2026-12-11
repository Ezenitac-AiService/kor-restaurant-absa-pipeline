# MVP Comprehensive Audit & Evaluation Report

- **Generated At**: 2026-12-11T07:26:57+00:00
- **Database**: `data/absa.db` (7.43 MB)

## 1. Executive Scorecard (9 Dimensions)

| Dimension | Key Finding |
|-----------|-------------|
| 1. Consistency | passed=True, schema_v=2, fk_err=0, summary_mismatch=0 |
| 2. Contradiction | teacher-student disagree=174/1652 (10.5%), cue_contradictions=209 |
| 3. Error | orphans=0, empty=0, short(<10)=265, pii_rev=0, pii_rep=0 |
| 4. Conflict | synthetic_in_db=0, dup_ids=0, stale_hash_mismatch=0, split_overlap=0 |
| 5. Performance | test=248, macro_f1=0.6974, bal_acc=79.08%, acc=94.83% |
| 6. Freshness (2026.12) | stale=0/1652, Python 3.12.16, PyTorch 2.15.0+cu132 |
| 7. Value | 25/31 restaurants (80.7%) have actionable neg/mix signals |
| 8. Efficiency | 124.02 rev/place, LLM 2.0s/rev vs KcELECTRA 376.69 rev/s (753.4x) |
| 9. Learning Difficulty | slots<30=12, slots<100=12, code=5352 LOC (11 files) |

## 2. Per-Aspect & Per-Class Performance (Held-Out Real Test Split)

| Aspect | Macro-F1 | Bal-Acc | Acc | Negative F1 (supp) | Mixed F1 (supp) |
|--------|----------|---------|-----|--------------------|-----------------|
| taste | 0.8264 | 75.21% | 92.34% | 0.6667 (2) | 0.8889 (5) |
| portion | 0.6195 | 81.77% | 94.35% | 0.7500 (4) | 0.0000 (0) |
| price | 0.6342 | 59.67% | 96.77% | 0.6667 (2) | 0.0000 (1) |
| cleanliness | 0.7344 | 98.62% | 98.39% | 1.0000 (3) | 0.0000 (0) |
| atmosphere | 0.7076 | 70.58% | 91.13% | 1.0000 (2) | 0.0000 (1) |
| kindness | 0.6624 | 88.63% | 95.97% | 0.7500 (4) | 0.0000 (0) |

## 3. Curriculum 3-Way Trade-off (Performance × Dec 2026 Currency × Trainee Learning Difficulty)

| Stage | Performance | Dec 2026 Currency | Trainee Learning Difficulty | Verdict |
|-------|-------------|-------------------|---------------------------|---------|
| 00_collect_naver.py | High (filter-chip + API interception) | High (Playwright network interception) | High (895 LOC, 23 CLI flags, Playwright listeners) | Instructor Appendix — exceeds beginner ceiling; keep for demo/reference |
| absa_db.py + migrate | High (WAL, UPSERT, staleness tracking) | High (SQLite 3.53 WAL, no heavy ORM) | Medium-High (933 LOC repository, pure stdlib sqlite3) | Instructor-provided storage module; trainees learn SQLite patterns |
| 01_label_ollama.py | High (Gemma 4 12B QAT + structured JSON) | High (local QAT LLM + fallback) | Low-Medium (277 LOC, clean REST + JSON schema) | Curriculum sweet spot (Core Lab; run on team RTX 3060 server) |
| 02_train + 03_analyze | Macro-F1 0.6974, Bal-Acc 79.08%, Acc 94.83%, 376.69 rev/s (batch=64) | High (PyTorch 2.15 + native bf16 guard + KcELECTRA) | Low-Medium (224-244 LOC, standard PyTorch loop) | Curriculum sweet spot (Core Lab; runs on Ubuntu RTX 3060 CUDA 13.x / Ampere+ or CPU) |
