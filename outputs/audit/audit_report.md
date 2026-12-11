# MVP Comprehensive Audit & Evaluation Report

- **Generated At**: 2026-12-11T09:48:49+00:00
- **Database**: `data/absa.db` (9.66 MB)

## 1. Executive Scorecard (9 Dimensions)

| Dimension | Key Finding |
|-----------|-------------|
| 1. Consistency | passed=True, schema_v=2, fk_err=0, summary_mismatch=0 |
| 2. Contradiction | teacher-student disagree=313/2541 (12.3%), cue_contradictions=210 |
| 3. Error | orphans=0, empty=0, short(<10)=0, pii_rev=0, pii_rep=0 |
| 4. Conflict | synthetic_in_db=0, dup_ids=0, stale_hash_mismatch=0, split_overlap=0 |
| 5. Performance | test=287, macro_f1=0.5425, bal_acc=65.51%, acc=95.06% |
| 6. Freshness (2026.12) | stale=13/2554, Python 3.12.16, PyTorch 2.15.0+cu132 |
| 7. Value | 27/31 restaurants (87.1%) have actionable neg/mix signals |
| 8. Efficiency | 57.95 rev/place, LLM 2.0s/rev vs KcELECTRA 424.81 rev/s (849.6x) |
| 9. Learning Difficulty | slots<30=12, slots<100=12, code=5357 LOC (11 files) |

## 2. Per-Aspect & Per-Class Performance (Held-Out Real Test Split)

| Aspect | Macro-F1 | Bal-Acc | Acc | Negative F1 (supp) | Mixed F1 (supp) |
|--------|----------|---------|-----|--------------------|-----------------|
| taste | 0.5261 | 52.66% | 93.73% | 0.0000 (1) | 0.3333 (3) |
| portion | 0.4266 | 62.22% | 92.68% | 0.0000 (2) | 0.0000 (0) |
| price | 0.7087 | 71.31% | 97.56% | 1.0000 (1) | 0.0000 (1) |
| cleanliness | 0.4833 | 63.68% | 98.26% | 0.0000 (1) | 0.0000 (0) |
| atmosphere | 0.4612 | 45.93% | 91.29% | 0.0000 (1) | 0.0000 (1) |
| kindness | 0.6493 | 97.29% | 96.86% | 0.6667 (2) | 0.0000 (0) |

## 3. Curriculum 3-Way Trade-off (Performance × Dec 2026 Currency × Trainee Learning Difficulty)

| Stage | Performance | Dec 2026 Currency | Trainee Learning Difficulty | Verdict |
|-------|-------------|-------------------|---------------------------|---------|
| 00_collect_naver.py | High (filter-chip + API interception) | High (Playwright network interception) | High (895 LOC, 23 CLI flags, Playwright listeners) | Instructor Appendix — exceeds beginner ceiling; keep for demo/reference |
| absa_db.py + migrate | High (WAL, UPSERT, staleness tracking) | High (SQLite 3.53 WAL, no heavy ORM) | Medium-High (934 LOC repository, pure stdlib sqlite3) | Instructor-provided storage module; trainees learn SQLite patterns |
| 01_label_ollama.py | High (Gemma 4 12B QAT + structured JSON) | High (local QAT LLM + fallback) | Low-Medium (277 LOC, clean REST + JSON schema) | Curriculum sweet spot (Core Lab; run on team RTX 3060 server) |
| 02_train + 03_analyze | Macro-F1 0.5425, Bal-Acc 65.51%, Acc 95.06%, 424.81 rev/s (batch=64) | High (PyTorch 2.15 + native bf16 guard + KcELECTRA) | Low-Medium (224-244 LOC, standard PyTorch loop) | Curriculum sweet spot (Core Lab; runs on Ubuntu RTX 3060 CUDA 13.x / Ampere+ or CPU) |
