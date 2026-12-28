# Project guide

Detailed notes on MindTrace's scope, five notebooks, cleaning rules, sensitivity checks, legacy priors, and next steps. See [README.md](../README.md) for the summary table, figures, file tree, scope limits, and test breakdown, and [DATA_SETUP.md](../DATA_SETUP.md) for excluded files, licenses, and raw-rerun schemas.

The 231 core metrics live in [results/metrics_summary.csv](../results/metrics_summary.csv). Extended notebook metrics live in `data/aggregates/parakh2024_grade9_competencies.csv` and `data/aggregates/eda_modeling_extensions.json`. The presentation PDF in `presentation/MindTrace_Final_Presentation.pdf` is 12 slides (no backup slide); editable PPTX files stay local, and the student web app runs as a separate local prototype.

## Scope

MindTrace covers Grades 8 and 9 Math and Science across 8 topics, 24 question templates (8 topics by 3 levels), and 31 named error types. In `data/sample/synthetic_events.jsonl.gz`, those 24 cells expand into 72 generated variant IDs (3 per cell).

- **Math:** Integers (`m_int`), Fractions (`m_frac`), Expressions (`m_expr`), Linear equations (`m_lineq`).
- **Science:** Motion (`s_motion`), Force and laws of motion (`s_force`), Particle model (`s_matter`), Atoms (`s_atom`).

The separate web app follows a five-step cycle (diagnose, trace, learn, practice, reassess) and logs anonymous JSONL events with no live LLM calls (the 151 observed events hold no names or free text). Supporting CSV rows also use `Team files`, `Team candidate list`, or `Planning assumption` tags alongside the dataset table in [README.md](../README.md).

## Five notebooks

Each notebook imports shared helpers from `src/` and has one owner.

### 01 Diagnostic analytics (`notebooks/01_diagnostic_analytics.ipynb`)

- **Lead:** Charu Garg
- **Results:** Deduplicated 75 rows to 74 unique (64 flawed, 10 of 10 valid cleared). The checker located 64 of 64 broken steps and matched 60 of 64 expected labels (50 named misconceptions, 10 `careless`).
- **Caveats:** Counts come from saved 7 Dec site-checker runs. Total `careless` outputs equal 14 (10 expected plus 4 mislabeled partial-multiplication errors, out of 54 misconception-labeled flawed items). Cases cover only 5 of 31 taxonomy error types (elementary algebra, no science cases).
- **Extended context:** Adds the official 24-competency NCERT PARAKH 2024 Grade 9 profile (Math 36.2% unweighted mean / 37% headline, Science 40.0%, across 852,801 students and 36 states/UTs; 783 API districts vs 781 in the national report) and notes the archived Eedi MAP 2025 explanation-AUC check (`saved_only`).

### 02 Learning analytics (`notebooks/02_learning_analytics.ipynb`)

- **Lead:** Abhay Sharma
- **Results (AUC/ECE):** Learner-disjoint 5-fold CV on ASSISTments 2017 (US Math, 17 Sep 2004 to 26 May 2007). Across 234,552 records: Rasch 0.833 AUC (ECE 0.009) vs fitted BKT 0.721 (0.017) and fixed BKT 0.695. Across 154,109 records without a hint flag: Rasch 0.760 (ECE 0.010) vs fitted BKT 0.658 (0.004) and fixed BKT 0.604.
- **Results (within-item and cold start):** Same-question AUC was 0.661 (Rasch) vs 0.651 (ability-only). Cold-start sizing: 120 to 160 core items (15 to 20/topic) need 2,400 to 8,000 answers at 20 to 50 answers each.
- **Caveats:** Removing 80,443 hint-flagged rows (only 3 right) is a subset filter, not a randomized hint test; 744 unflagged rows still have `hint_count > 0`. Same-question AUC tracks global ability rather than per-skill mastery, and fitted BKT within-item AUC was omitted. On the unflagged slice, Rasch ECE (0.010) is looser than fitted BKT (0.004).
- **Extended modeling sections:** Adds (1) the empirical ASSISTments 2017 cold-start curve (`k = 0..full` on unflagged and all rows; 82.9% of difficulty gain recovered at 20 answers and 93.5% at 50 on unflagged rows), plus a Kaplan-Meier reference line; (2) tie-independent Eedi 2020 confidence calibration (`ECE 0.187` to `0.013`, `BSS -0.117` to `+0.077`, 346,428 rated rows) and ability-quartile overconfidence at 100% confidence among the 3,985 of 4,918 students who are partial raters with at least 10 unrated answers (287,683 rated rows; 133,589 rows at 100% confidence; 44.5% wrong in Q1 vs 16.1% in Q4; Q3 is 26.9%); and (3) exact paired-`t` sizing (computed inline in `NB02`: 107 matched pairs, or 214 students) and exact cluster-RCT (`df = 2*(c-1)`) power (`src/metrics.py`: ANCOVA 11/17/23 classes per arm at ICC 0.05/0.10/0.15; gain-score DiD 18/28/37), using fixed illustrative baseline SD constants (`0.2916`, `0.22277`, `0.28604`) taken from an earlier synthetic-cohort run rather than recomputed inline.

### 03 Content and item analytics (`notebooks/03_content_item_analytics.ipynb`)

- **Lead:** Abhishek Sahoo
- **Results:** 2,671 items across 6 public sources; 20 of 24 topic-by-level cells have 10+ items and 4 are thin (Expressions: easy 3, medium 4, hard 7; Integers: easy 7; 14 Expressions total). 1,162 of 1,288 Math items (90%, including all 811 GSM8K items) are tagged Fractions. All 604 SciQ items store the right answer at index 0. Also tracks 5 duplicate-stem pairs, 4 duplicate-option items, and 0 misconception tags.
- **Caveats:** Zero of 110 items in the team review sheet are hand-labeled. Subject and format are completely confounded: all 1,288 Math items are open-ended (`n_options = 0`), while all 1,383 Science items are multiple-choice (3 to 5 options). Science difficulty maps 1:1 to source dataset (`arc_easy` easy, `sciq` medium, `arc_challenge` hard), so do not compare raw Math and Science accuracy directly.
- **Extended pipeline check:** Evaluates classical difficulty, item-rest correlation, level monotonicity, and L2-regularized 1PL Rasch item easiness on the 72 generated template variants in `data/sample/synthetic_events.jsonl.gz` (badged as simulated).

### 04 Engagement analytics (`notebooks/04_engagement_analytics.ipynb`)

- **Lead:** Chanikya Annabathuni
- **Results:** Of 236,700 ASSISTments first attempts, 11,547 were under 2.5 s and 10,633 (92%) carried a hint flag (914 unflagged). Unflagged MCQ accuracy was 27% when fast (86 of 313) vs 50% when slower (33,566 of 66,784); open-response was 38% (228 of 601) vs 52% (45,433 of 86,731). In team-tester logs (3 diagnostic starts, 2 completions, 24 total answers), both logged scores match round 2 only (diag 1: 4/6 round 1, 3/6 round 2, logged 3 vs 7 counted; diag 2: 5/6 round 1, 0/6 round 2, logged 0 vs 5 counted).
- **Caveats:** The response-time file has no timestamp column. In team-tester logs, 4 imported-bank answers lack a `source` field, and all 8 checker runs came from 1 tester in 1 session (plus 3 `guided_start` and 2 `checker_to_tutor` events). Both completed live diagnostics were interleaved across 6 Grade 8 topics (one switched Grade 8 to 9 mid-run), while all 180 completed simulated diagnostics were blocked (2 per topic).
- **Extended recovery check:** Summarizes second-attempt clue recovery in the simulated cohort against both 3-option (50.0%) and 4-option (33.3%) remaining-choice guessing floors, beside the ASSISTments 2017 attempt-2 comparison (46.5% unflagged accuracy, 15,292 of 32,902, vs 3 of 71,315 hinted rows scored right due to the dataset's auto-zero hint rule).

### 05 Recommendation and UX analytics (`notebooks/05_recommendation_ux_analytics.ipynb`)

- **Lead:** Arfa Pathan
- **Results:** 17 candidate videos across 8 topics, 0 rated (Integers and Expressions have 3; five topics have 2; Particle model has 1). Across 377 tested simulated pairs (373 eligible learners, 10+ shared learners), 48 exceeded global lift 1.5, 7 co-attempt lift 1.5, and 0 met both co-attempt lift and Benjamini-Hochberg (BH) `q < 0.05`.
- **Caveats:** Global and co-attempt counts are not nested subsets (4 of the 7 overlap the 48; 3 are new). One pair clears BH alone (`q = 0.026`) at co-attempt lift 1.5 or below; 0 clear both cutoffs.
- **Extended metric check:** Compares `metrics.anchored_ndcg_at_k` against unanchored NDCG@3, showing how anchoring the denominator to 3 ideal slots drops a single weak video (rating 1 of 3) from 1.000 to 0.067 before real ratings exist.

## Pipeline cleaning rules

1. Deduplicate the gold set (75 rows to 74 unique; `src/metrics.py`).
2. Track 4 imported-bank answers missing a `source` field (summary metadata).
3. Freeze the 24 Dec bank snapshot (metadata CSV).
4. Filter out 1,589 older V1 rows from MRBench by version (`notebooks/02`, `tests/test_numbers.py`).
5. Require 10+ shared learners per pair with BH adjustment (`src/metrics.py`).
6. Skip blank video ratings (upstream export check).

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
- The 4 open-weight models (`Mistral`, `Llama31405B`, `Phi3`, `Llama318B`) revealed answers in 23 to 46 of 200 replies (11.5% to 23.0%).
- Checking a 5% upper bound around a 3% leak rate needs roughly 457 to 631 independent prompts depending on criterion and power.

### Legacy BKT priors (`data/sample/priors.json`)

- Exploratory EM fits on ASSISTments 2009 skill-builder (corrected, original first attempts), separate from ASSISTments 2017.
- Four of five fitted topics hit the 0.30 bound (`s_motion`, `m_frac`, `m_lineq`, `m_int`), and a different four (all except `m_int`) scored lower 5-fold CV AUC than default priors: `m_int` hit `pG = 0.30` yet beat defaults (0.633 vs 0.615), while `m_expr` stayed below the bound yet scored lower (0.583 vs 0.597, low data: 396 responses). `s_motion` used math-rate skills, and the other 3 Science topics use defaults.
- Only `notebooks/03_content_item_analytics.ipynb` and `tests/test_numbers.py` load `priors.json` (for the 8-topic list); the Slide 7 Rasch vs BKT comparison fits models directly on ASSISTments 2017.

## Next steps (in order)

1. **Step 1 - Fix bugs and data gaps:** fix the two-round diagnostic score counter, add the partial-multiplication rule and one-step follow-up prompt, log help clicks separately, retag existing Math items, verify MCQ option shuffling in app code, align the pair-lift filter symmetrically, and add BKT within-item AUC.
2. **Step 2 - Rate videos and run a small pilot:** have humans rate all 17 candidate videos (0 to 3), collect expert labels for the bank review sample, and run a consented student pilot on fresh questions with a comparison group, parental consent, and no names or free text in logs.
3. **Step 3 - Test gated additions:** pilot 1PL Rasch difficulty scoring (15 to 20 items per topic), then test LLM hint wording and offline human-reviewed tagging for new items only after passing the Slide 8 gates (score counter fixed, 5% or lower answer leaks with a guidance floor on our own prompts, no minor PII sent externally, and working template fallback).

## CSV `status` and `used_on` columns

`results/metrics_summary.csv` holds 231 rows (119 `recomputed`, 79 `needs_download`, 18 `saved_only`, 12 `assumption`, 3 `cited_official`). The `used_on` column tracks where each metric appears across slides (`S01` through `S12`), `README`, and `guide`. All 18 `saved_only` Eedi rows are kept out of slide faces and are summarized only in [README.md](../README.md) and notebooks 01 and 02 (Eedi MAP 2025: 15,999 rows, 15 questions, seen AUC 0.706 to 0.867, unseen 0.668 pooled; Eedi NeurIPS 2020: 1,382,727 rows, ECE 0.187 to 0.013 calibrated, Rasch 0.776 vs fixed BKT 0.660).
