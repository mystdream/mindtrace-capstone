# Project guide

A 5-minute guide to MindTrace's scope, methods, caveats, and reproducibility. Every cited number lives in [results/metrics_summary.csv](../results/metrics_summary.csv).

This repository holds 31 core files: shared code in `src/`, compact sample and aggregate data in `data/`, five executed notebooks, offline tests, three figures embedded in [README.md](../README.md), this guide, and the presentation PDF (12 main slides plus 1 backup slide). Editable PPTX decks stay local, and the student web app stays in a separate local deployment.

## Scope and architecture

MindTrace covers Grades 8 and 9 Math and Science across 8 topics, 24 question templates (8 topics by 3 levels), and 31 named misconceptions. In `data/sample/synthetic_events.jsonl.gz`, those 24 cells expand into 72 generated variant IDs (3 per cell).

- **Math:** Integers (`m_int`), Fractions (`m_frac`), Expressions (`m_expr`), Linear equations (`m_lineq`).
- **Science:** Motion (`s_motion`), Force and laws of motion (`s_force`), Particle model (`s_matter`), Atoms (`s_atom`).

Work splits into two lanes:

- **Web app (separate local deployment):** follows a five-step cycle (diagnose, trace, learn, practice, reassess) and logs anonymous JSONL events with no live LLM calls. The 151 observed events contain no names or free text.
- **Offline analytics (this repo):** five notebooks read 24 Dec exported snapshots, constructed sets, simulated logs, and public records. Because checks read exported snapshots rather than app source files, unexercised handlers (`upload`, `video_play`, `guided_turn`, all 0 logged events) still need direct code inspection before a student pilot.

## Evidence layers

1. **Frozen bank (24 Dec):** structural metadata for 2,671 imported questions (1,288 Math, 1,383 Science); no text or item IDs.
2. **Site logs (24 Dec):** anonymous counts from 151 events (7 to 20 Dec 2026), 4 internal team testers, 9 sessions, and 24 answers.
3. **Constructed set:** 74 unique algebra solutions (75 raw rows, 1 duplicate removed: 64 flawed, 10 valid).
4. **Simulated students:** 400 synthetic learners (1,069 sessions, 36,521 events, 24,047 answers, 18,617 first attempts, 17,928 effortful first attempts).
5. **Public records:** ASSISTments 2017 (US Math), MRBench V2 (math tutoring dialogues), and PARAKH 2024 (NCERT context only: Grade 9 averages of 37% Math and 40% Science across 852,801 students).

Supporting CSV rows also use `Team files`, `Team candidate list`, or `Planning assumption` tags so non-measured inputs stay separate.

## Scope limits

- No classroom learning-gain study has run yet; live logs come strictly from 4 internal team testers.
- Public interaction logs are US Math rather than Indian Grade 8-9 Science, and Science priors start from defaults or a math-rate proxy.
- Live GenAI hint generation stays off, and display option shuffling remains unverified in app code.

## Five notebooks

Each notebook imports shared logic from `src/` and has one owner.

### 01 Diagnostic analytics (`notebooks/01_diagnostic_analytics.ipynb`)

- **Lead:** Charu Garg
- **Results:** Deduplicated 75 rows to 74 unique (64 flawed, 10 of 10 valid cleared). The checker located 64 of 64 broken steps and matched 60 of 64 expected labels (50 named misconceptions, 10 `careless`).
- **Caveats:** Counts come from saved 7 Dec site-checker runs. Total `careless` outputs equal 14 (10 expected plus 4 mislabeled partial-multiplication errors, out of 54 misconception-labeled flawed items). Cases cover only 5 of 31 taxonomy misconceptions (elementary algebra, no science cases).

### 02 Learning analytics (`notebooks/02_learning_analytics.ipynb`)

- **Lead:** Abhay Sharma
- **Results (AUC/ECE):** Learner-disjoint 5-fold CV on ASSISTments 2017 (US Math, 17 Sep 2004 to 26 May 2007). Across 234,552 records: Rasch 0.833 AUC (ECE 0.009) vs fitted BKT 0.721 (0.017) and fixed BKT 0.695. Across 154,109 records without a hint flag: Rasch 0.760 (ECE 0.010) vs fitted BKT 0.658 (0.004) and fixed BKT 0.604.
- **Results (within-item and cold start):** Same-question AUC was 0.661 (Rasch) vs 0.651 (ability-only). Cold-start sizing: 120 to 160 core items (15 to 20/topic) need 2,400 to 8,000 answers at 20 to 50 answers each.
- **Caveats:** Removing 80,443 hint-flagged rows (only 3 correct) is a subset filter, not a randomized hint test; 744 unflagged rows still have `hint_count > 0`. Same-question AUC tracks global ability rather than per-skill mastery, and fitted BKT within-item AUC was omitted. On the unflagged slice, Rasch ECE (0.010) is looser than fitted BKT (0.004).

### 03 Content and item analytics (`notebooks/03_content_item_analytics.ipynb`)

- **Lead:** Abhishek Sahoo
- **Results:** 2,671 items across 6 public sources; 20 of 24 topic-by-level cells have 10+ items and 4 are thin (Expressions: easy 3, medium 4, hard 7; Integers: easy 7; 14 Expressions total). 1,162 of 1,288 Math items (90%, including all 811 GSM8K items) are tagged Fractions. All 604 SciQ items store the right answer at index 0. Also tracks 5 duplicate-stem pairs, 4 duplicate-option items, and 0 misconception tags.
- **Caveats:** Zero of 110 items in the team review sheet are hand-labeled. Subject and format are completely confounded: all 1,288 Math items are open-ended (`n_options = 0`), while all 1,383 Science items are multiple-choice (3 to 5 options). Science difficulty maps 1:1 to source dataset (`arc_easy` easy, `sciq` medium, `arc_challenge` hard), so do not compare raw Math and Science accuracy directly.

### 04 Engagement analytics (`notebooks/04_engagement_analytics.ipynb`)

- **Lead:** Chanikya Annabathuni
- **Results:** Of 236,700 ASSISTments first attempts, 11,547 were under 2.5 s and 10,633 (92%) carried a hint flag (914 unflagged). Unflagged MCQ accuracy was 27% when fast (86 of 313) vs 50% when slower (33,566 of 66,784); open-response was 38% (228 of 601) vs 52% (45,433 of 86,731). In team-tester logs (3 diagnostic starts, 2 completions, 24 total answers), both logged scores match round two only (diag 1: 4/6 round 1, 3/6 round 2, logged 3 vs 7 counted; diag 2: 5/6 round 1, 0/6 round 2, logged 0 vs 5 counted).
- **Caveats:** The response-time file has no timestamp column. In team-tester logs, 4 imported-bank answers lack a `source` field, and all 8 checker runs came from 1 tester in 1 session (plus 3 `guided_start` and 2 `checker_to_tutor` events). Both completed live diagnostics were interleaved across 6 Grade 8 topics (one switched Grade 8 to 9 mid-run), while all 180 completed simulated diagnostics were blocked (2 per topic).

### 05 Recommendation and UX analytics (`notebooks/05_recommendation_ux_analytics.ipynb`)

- **Lead:** Arfa Pathan
- **Results:** 17 candidate videos across 8 topics, 0 rated (Integers and Expressions have 3; five topics have 2; Particle model has 1). Across 377 tested simulated pairs (373 eligible learners, 10+ shared learners), 48 exceeded global lift 1.5, 7 co-attempt lift 1.5, and 0 met both co-attempt lift and Benjamini-Hochberg (BH) `q < 0.05`.
- **Caveats:** Global and co-attempt counts are not nested subsets. One pair clears BH alone (`q = 0.026`) at co-attempt lift 1.5 or below; 0 clear both cutoffs.

### Pinned cleaning rules (`src/`)

1. Deduplicate the gold set (75 rows to 74 unique).
2. Track 4 imported-bank answers missing a `source` field.
3. Freeze the 24 Dec bank snapshot.
4. Remove 1,589 V1 rows from MRBench by version.
5. Require 10+ shared learners per pair with BH adjustment.
6. Skip blank video ratings.
7. Guard against empty logs.

## Methods and sensitivity checks

### Effortful filter definitions

- Simulation applies the 2,500 ms gate from `data/sample/priors.json` (effortful: 2,503 ms and up; non-effortful: 2,488 ms and below).
- Team-tester logs split into 19 effortful and 5 rushed answers.
- ASSISTments 2017 uses the upstream prepared `sb_effortful` flag, dropping 2,148 of 236,700 first attempts rather than applying a 2.5 s cutoff, so fast hint-flagged rows remain inside the 234,552-row set.

### Pair-lift sensitivity

- `misconception_pair_lift` (`src/metrics.py`) filters topic co-attempt sets on `effortful == True` while keeping all first attempts in misconception sets.
- Filtering both sides to effortful-only drops 277 rushed first-attempt rows across 31 distinct learners (reducing misconception sets for 30 learners) and shifts counts from `377/48/7/0/1` to `363/47/6/0/0`, erasing the lone `q = 0.026` pair.
- Before simulation, `synthetic_ground_truth.csv` has 0 of 465 BH-significant pairs, so this run stress-tests filter specificity rather than proving real pairs do not exist.

### MRBench V2 intervals

- `data/aggregates/mrbench_v2_counts.csv` holds 9 tutors (8 with 200 rated replies, plus Novice with 55).
- Row-level IID 95% Wilson intervals (200 replies, 195 unique conversations, 5 repeated Bridge IDs): GPT-4 38.3% to 51.9% (90/200), Gemini 4.6% to 12.0% (15/200), Sonnet 1.4% to 6.4% (6/200), and Human expert 0.78% to 5.03% (4/200; deduplicated 4/195: 0.80% to 5.15%).
- The 4 omitted open-weight models (`Mistral`, `Llama31405B`, `Phi3`, `Llama318B`) revealed answers in 23 to 46 of 200 replies (11.5% to 23.0%).
- Checking a 5% upper bound around a 3% leak rate needs roughly 457 to 631 independent prompts depending on criterion and power.

### Legacy BKT priors (`data/sample/priors.json`)

- Exploratory EM fits on ASSISTments 2009 skill-builder (corrected, original first attempts), separate from ASSISTments 2017.
- Four of five fitted topics hit the 0.30 bound (`pG` or `pS`) and scored lower 5-fold CV AUC than default priors; `s_motion` used math-rate skills, and the other 3 Science topics use defaults.
- Only `notebooks/03_content_item_analytics.ipynb` and `tests/test_numbers.py` load `priors.json` (for the 8-topic list); the Slide 7 Rasch vs BKT comparison fits models directly on ASSISTments 2017.

## Planned roadmap

- **Phase 1 (core fixes):** fix the score counter, retag Fractions, verify option shuffling, add a partial-multiplication rule and one-step prompt, align the pair-lift filter, add BKT within-item AUC, rate all 17 videos, collect expert labels, and rerun the notebooks.
- **Phase 2 (consented pilot):** run with parental consent, keep names and free text out of logs, and measure learning on fresh questions with a comparison group.
- **Phase 3 (gated expansion):** enable GenAI hint wording only after clearing the 5% leak target with a guidance floor, then add offline bank tagging and Grade 10 coverage.

## Metrics ledger

All 231 rows live in [results/metrics_summary.csv](../results/metrics_summary.csv): 213 active rows and 18 historical Eedi `saved_only` rows kept for archive and schema parity.

| Status | Rows | Meaning |
|---|---:|---|
| `recomputed` | 119 | Computed from sample, aggregate, or excluded internal files |
| `needs_download` | 79 | Backed by ASSISTments 2017 or MRBench V2; full rerun needs prepared raw files |
| `saved_only` | 18 | Historical Eedi reference checks (never placed on slide faces) |
| `assumption` | 12 | Cold-start sizing figures and proposed 5% leak target |
| `cited_official` | 3 | PARAKH 2024 Grade 9 context figures |

The `used_on` column marks where each metric appears across the deck, README, and guide (all 18 `saved_only` rows are tagged `guide` and kept out of slide faces). Archived Eedi rows summarize:

- **Eedi MAP 2025:** 15,999 rows across 15 questions; seen AUC 0.706 to 0.867, unseen 0.668 pooled.
- **Eedi NeurIPS 2020:** 1,382,727 UK Math rows; confidence ECE 0.187 to 0.013 calibrated; Rasch 0.776 vs fixed BKT 0.660.

## Local reproduction

- **Offline tests:** `python3 -m pytest` (after `python3 -m pip install -r requirements.txt`, no downloads) runs 236 checks at tolerance 0.001:
  - **48 passed:** 5 schema/helper and 43 live-recomputed metrics from `data/sample/`.
  - **188 skipped:** 79 `needs_download`, 73 aggregate-backed rows (drift-checked against `data/aggregates/` before skipping), 18 `saved_only`, 12 `assumption`, 3 `cited_official`, and 3 internal-file rows.
- **Raw reruns:** [DATA_SETUP.md](../DATA_SETUP.md) lists the prepared schemas for raw reruns; the separate preprocessing scripts that converted upstream downloads into those extracts are not bundled.
