# MVP Comprehensive Audit & Evaluation Report

- **Generated At**: 2026-12-11T04:47:57+00:00
- **Database**: `data/absa.db` (7.43 MB)

## 1. Executive Scorecard (9 Dimensions)

| Dimension | Key Finding |
|-----------|-------------|
| 1. Consistency | passed=True, schema_v=1, fk_err=0, summary_mismatch=0 |
| 2. Contradiction | teacher-student disagree=174/1652 (10.5%), cue_contradictions=209 |
| 3. Error | orphans=0, empty=0, short(<10)=265, pii_rev=0, pii_rep=0 |
| 4. Conflict | synthetic_in_db=0, dup_ids=0, stale_hash_mismatch=0, split_overlap=0 |
| 5. Performance | test=248, acc=95.03%, macro_f1=0.6066 |
| 6. Freshness (2026.12) | stale=0/1652, Python 3.12.16, PyTorch 2.15.0+cu132 |
| 7. Value | 25/31 restaurants (80.7%) have actionable neg/mix signals |
| 8. Efficiency | 124.02 rev/place, LLM 2.0s/rev vs KcELECTRA 395.65 rev/s (791.3x) |
| 9. Learning Difficulty | slots<30=12, slots<100=12, code=5111 LOC (11 files) |

## 2. Per-Aspect & Per-Class Performance (Held-Out Real Test Split)

| Aspect | Acc | Macro-F1 | Negative F1 (supp) | Mixed F1 (supp) |
|--------|-----|----------|--------------------|-----------------|
| taste | 89.52% | 0.5413 | 0.0000 (1) | 0.5000 (3) |
| portion | 95.97% | 0.5650 | 0.4444 (6) | 0.0000 (0) |
| price | 97.98% | 0.4812 | 0.0000 (1) | 0.0000 (0) |
| cleanliness | 96.77% | 0.4741 | 0.0000 (1) | 0.0000 (0) |
| atmosphere | 92.74% | 0.8807 | 0.6667 (2) | 1.0000 (2) |
| kindness | 97.18% | 0.6976 | 0.8571 (4) | 0.0000 (0) |

## 3. Curriculum 3-Way Trade-off (Performance × Dec 2026 Currency × Trainee Learning Difficulty)

| Stage | Performance | Dec 2026 Currency | Trainee Learning Difficulty | Verdict |
|-------|-------------|-------------------|---------------------------|---------|
| 00_collect_naver.py | High (filter-chip + API interception) | High (Playwright network interception) | High (889 LOC, 22+ CLI flags, async-like Playwright listeners) | Exceeds curriculum ceiling — consider splitting/simplifying for lab exercises |
| absa_db.py + migrate | High (WAL, UPSERT, staleness tracking) | High (SQLite 3.53 WAL, no heavy ORM) | Medium-High (911 LOC repository, but pure stdlib sqlite3) | Acceptable as instructor-provided storage module; trainees learn SQLite patterns |
| 01_label_ollama.py | High (Gemma 4 12B QAT + structured JSON) | High (local QAT LLM + fallback) | Low-Medium (282 LOC, clean REST + JSON schema) | Curriculum sweet spot |
| 02_train + 03_analyze | High (95.03% Acc, 0.6717 F1, 700+ rev/s) | High (PyTorch 2.15 bf16 AMP + KcELECTRA) | Low-Medium (209-243 LOC, standard PyTorch loop) | Curriculum sweet spot (next lesson: Focal Loss / Label Smoothing) |
