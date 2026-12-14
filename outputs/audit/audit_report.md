# MVP Comprehensive Audit & Evaluation Report

- **Generated At**: 2026-12-14T06:37:01+00:00
- **Database**: `data/absa.db` (11.45 MB)
- **Run Metadata**: `checkpoint_hash=6f8e7c9201ab`, `splits=(train=3763, val=286, test=287)`, `prio_yield=tracked_priority_score`, `readiness_tier=insufficient`

## 1. Executive Scorecard (9 Dimensions)

| Dimension | Key Finding |
|-----------|-------------|
| 1. Consistency | passed=True, schema_v=2, fk_err=0, summary_mismatch=0 |
| 2. Contradiction | teacher-student disagree=104/2541 (4.1%), holdout=50/287 (17.4%), cue_contradictions=203 |
| 3. Error | orphans=0, empty=0, short(<10)=0, pii_rev=0, pii_rep=0 |
| 4. Conflict | synthetic_in_db=0, dup_ids=0, stale_hash_mismatch=0, split_overlap=0 |
| 5. Performance | test=287, macro_f1=0.6346, bal_acc=79.23%, acc=96.69% |
| 6. Freshness (2026.12) | stale=13/2554, Python 3.12.16, PyTorch 2.15.0+cu132 |
| 7. Value | 15/31 restaurants (48.4%) have conf>=0.70 actionable risk (raw>=1: 28/31) |
| 8. Efficiency | 57.95 rev/place, LLM 2.0s/rev vs KcELECTRA 255.58 rev/s (511.2x) |
| 9. Learning Difficulty | slots<30=12, slots<100=12, code=5821 LOC (12 files) |

## 2. Per-Aspect & Per-Class Performance (Held-Out Real Test Split)

| Aspect | Macro-F1 | Bal-Acc | Acc | Negative F1 (supp) | Mixed F1 (supp) |
|--------|----------|---------|-----|--------------------|-----------------|
| taste | 0.5431 | 59.72% | 92.33% | 0.0000 (2, n<10) | 0.4444 (3, n<10) |
| portion | 0.7103 | 96.13% | 96.52% | 1.0000 (2, n<10) | 0.0000 (0, n<10) |
| price | 0.4803 | 63.37% | 98.61% | 0.0000 (1, n<10) | 0.0000 (0, n<10) |
| cleanliness | 0.7379 | 97.30% | 98.95% | 1.0000 (1, n<10) | 0.0000 (0, n<10) |
| atmosphere | 0.6444 | 60.40% | 95.12% | 0.6667 (2, n<10) | 0.0000 (1, n<10) |
| kindness | 0.6913 | 98.47% | 98.61% | 0.8000 (2, n<10) | 0.0000 (0, n<10) |

## 3. Curriculum 3-Way Trade-off (Performance × Dec 2026 Currency × Trainee Learning Difficulty)

| Stage | Performance | Dec 2026 Currency | Trainee Learning Difficulty | Verdict |
|-------|-------------|-------------------|---------------------------|---------|
| 00_collect_naver.py | High (filter-chip + API interception) | High (Playwright network interception) | High (895 LOC, 23 CLI flags, Playwright listeners) | Instructor Appendix — exceeds beginner ceiling; keep for demo/reference |
| absa_db.py + migrate | High (WAL, UPSERT, staleness tracking) | High (SQLite 3.53 WAL, no heavy ORM) | Medium-High (934 LOC repository, pure stdlib sqlite3) | Instructor-provided storage module; trainees learn SQLite patterns |
| 01_label_ollama.py | High (Gemma 4 12B QAT + structured JSON) | High (local QAT LLM + fallback) | Low-Medium (328 LOC, clean REST + JSON schema) | Curriculum sweet spot (Core Lab; run on team RTX 3060 server) |
| 02_train + 03_analyze | Macro-F1 0.6346, Bal-Acc 79.23%, Acc 96.69%, 255.58 rev/s (batch=64) | High (PyTorch 2.15 + native bf16 guard + KcELECTRA) | Low-Medium (224-244 LOC, standard PyTorch loop) | Curriculum sweet spot (Core Lab; runs on Ubuntu RTX 3060 CUDA 13.x / Ampere+ or CPU) |
