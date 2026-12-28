# MindTrace

**Offline data analysis, mastery modeling, and diagnostic auditing for Grades 8 and 9 Math and Science.**

Registered as *MindTrace - Adaptive AI Tutoring Platform*, this capstone checks **why** a student misses a step and **which** modeling and recommendation rules hold up before turning on adaptive features. The team's student web app stays in a separate local prototype (4 teammates, 151 logged events) and is not stored in this repository.

- **Presentation:** [MindTrace_Final_Presentation.pdf](presentation/MindTrace_Final_Presentation.pdf) (12 slides)
- **Project notes:** [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) · **Data and licenses:** [DATA_SETUP.md](DATA_SETUP.md) · **Metrics table:** [results/metrics_summary.csv](results/metrics_summary.csv) (231 core rows)

---

## Problem statement

Standard quiz platforms score answers right or wrong and often repeat the same explanation for every wrong attempt. For national scale context, NCERT's **PARAKH 2024** survey tested **852,801 Grade 9 students** across India and reported averages of **37% in Mathematics** and **40% in Science** (that survey provides baseline context; it does not evaluate MindTrace or explain what caused those scores).

When grading checks only the final answer, two different mistakes look identical:

| Example (`x/2 + 4 = 10`) | Step 1 | Final answer | First broken step | Follow-up needed |
| :--- | :--- | :--- | :--- | :--- |
| Learner A (constructed) | `x + 4 = 20` | `16` | Forgot to double `+4` when clearing the denominator | Check multiplication across every term |
| Learner B (illustration) | `x + 8 = 20` | `16` | Wrote `20 - 8 = 16` after a clean Step 1 | Re-check the final subtraction |

We audited step-level error detection, mastery modeling, question-bank quality, fast-click timing, LLM answer leakage, and misconception-pair rules offline while keeping each dataset separate.

---

## Research questions

| # | Question | Primary data | Core methods | Notebook | Lead |
| :--- | :--- | :--- | :--- | :--- | :--- |
| RQ1 | How well does the checker locate and name broken steps, and where do national Grade 9 scores sit? | Gold set (74 unique), PARAKH 2024 (24 competencies) | Deduplication, error-label audit, state-range chart | [01_diagnostic_analytics.ipynb](notebooks/01_diagnostic_analytics.ipynb) | Charu Garg |
| RQ2 | Does item difficulty beat BKT, and how often do LLMs give away answers? | ASSISTments 2017 (234,552 rows), MRBench V2, Eedi 2020 agg. | 5-fold learner-disjoint CV (EM-BKT vs 1PL Rasch), hint ablation, cold-start curve, Wilson CIs, calibration, pilot power | [02_learning_analytics.ipynb](notebooks/02_learning_analytics.ipynb) | Abhay Sharma |
| RQ3 | Is the imported question bank balanced and free of answer-position bias? | Frozen 24 Dec bank (2,671 items), simulation (72 variants) | Topic-by-level audit, duplicate and answer-index checks, item-rest correlation, 1PL Rasch | [03_content_item_analytics.ipynb](notebooks/03_content_item_analytics.ipynb) | Abhishek Sahoo |
| RQ4 | Are sub-2.5 s clicks guessing or hint taps, and do logs save both diagnostic rounds? | ASSISTments 2017 RT (236,700 rows), site logs (151 events), simulation | Response-time split, hint-flag check, stage reach, attempt-2 recovery | [04_engagement_analytics.ipynb](notebooks/04_engagement_analytics.ipynb) | Chanikya Annabathuni |
| RQ5 | Which simulated misconception pairs pass FDR control, and are the 17 candidate videos rated? | Simulation (377 pairs), video list (17 candidates) | Co-attempt lift, Fisher's exact test, Benjamini-Hochberg FDR, anchored NDCG@3 | [05_recommendation_ux_analytics.ipynb](notebooks/05_recommendation_ux_analytics.ipynb) | Arfa Pathan |

---

## Analysis workflow

```mermaid
flowchart LR
  subgraph Inputs["Inputs (kept separate)"]
    I1["Frozen bank (24 Dec)<br/>2,671 items (metadata only)"]
    I2["Site logs (24 Dec)<br/>151 events, 4 teammates"]
    I3["Constructed gold set<br/>74 unique algebra cases"]
    I4["Simulated cohort<br/>400 learners, 36,521 events"]
    I5["Public & archived summaries<br/>ASSISTments 17, MRBench V2,<br/>PARAKH 2024, Eedi 2020"]
  end

  subgraph Core["Shared modules (src/)"]
    S1["io.py<br/>data loading"]
    S2["mastery.py<br/>EM-BKT & 1PL Rasch"]
    S3["metrics.py<br/>stats & checks"]
    S4["plots.py<br/>chart styling"]
  end

  subgraph Out["Outputs"]
    N["5 executed notebooks"]
    M["metrics_summary.csv<br/>231 core rows"]
    T["tests/test_numbers.py"]
    D["Presentation PDF<br/>12 slides"]
  end

  I1 & I2 & I3 & I4 & I5 --> S1
  S1 --> S2 & S3
  S2 & S3 & S4 --> N
  S1 & S2 & S3 & S4 --> T
  N -. checked against .-> M
  T --> M
  N --> D
```

---

## Datasets

Each dataset stays labeled by source so internal prototype logs, public benchmarks, and simulated runs are not combined. Raw third-party tables, question text, and user or session IDs are excluded (see [DATA_SETUP.md](DATA_SETUP.md)).

| Dataset | Scale and window | How shipped | Primary purpose | Key caveat |
| :--- | :--- | :--- | :--- | :--- |
| **ASSISTments 2017** (US Math) | 234,552 effortful rows; 236,700 first-attempt RT rows (Sep 2004 to May 2007) | Aggregate JSON; optional raw rerun | Mastery CV, hint ablation, cold-start curve, timing and retry checks | US Math only (no Science); RT file omits timestamps |
| **MRBench V2** (math tutoring) | 1,655 V2 rows (1,589 older V1 rows filtered out by version); 8x200 + 55 novice (195 unique convs) | Aggregate counts CSV (CC BY-SA 4.0) | Answer-leak baseline before enabling LLM hints | Older public model versions, not our own prompt; 5 repeated Bridge IDs |
| **PARAKH 2024** (NCERT) | 852,801 Grade 9 students, 31,406 schools, 36 states/UTs; 24 competencies | 24-row CSV + summary metadata | National Math and Science context | Context only, not evidence about MindTrace |
| **Frozen question bank** | 2,671 items across 6 public splits (24 Dec 2026) | Metadata-only CSV (no text or item IDs) | Coverage heatmap, tagging skew, duplicates, answer-index audit | Math is open-ended; Science is MCQ |
| **Site event logs** | 151 events, 4 internal team testers, 9 sessions, 24 answers (7 to 20 Dec 2026) | Count-only summary JSON | Telemetry audit and score-counter check | Small internal team sample; 0 classroom students |
| **Constructed gold set** | 75 raw rows, 74 unique (64 flawed, 10 valid) | Sample CSV (saved 7 Dec checker runs) | Step-checker location and label audit | Algebra only; covers 5 of 31 taxonomy error types |
| **Simulated cohort** | 400 learners, 1,069 sessions, 36,521 events, 72 template variants | Gzipped JSONL + ground-truth CSV | Pipeline testing, pair-lift FDR stress test, item-calibration check | Synthetic; 0 of 465 ground-truth BH-significant pairs |
| **Archived Eedi prior runs** *(separate)* | Eedi 2020: 1,382,727 rows (346,428 rated); MAP 2025: 15,999 wrong-answer rows (15 items) | `saved_only` CSV rows + Eedi 2020 calibration JSON (no raw rows) | Tie-independent confidence calibration and written-explanation reference | Raw tables excluded for license terms (CC BY-NC-ND / Kaggle); kept out of slide faces |

---

## Key findings and next steps

The 231 core metrics live in [results/metrics_summary.csv](results/metrics_summary.csv). Extended notebook metrics (PARAKH 24 competencies, cold-start curves, Eedi confidence quartiles, and attempt-2 retry summaries) live in [data/aggregates/parakh2024_grade9_competencies.csv](data/aggregates/parakh2024_grade9_competencies.csv) and [data/aggregates/eda_modeling_extensions.json](data/aggregates/eda_modeling_extensions.json).

| Area | Main finding | Data source | Next step |
| :--- | :--- | :--- | :--- |
| **Mastery modeling (RQ2)** | Online 1PL Rasch reached **0.833 AUC** vs **0.721** for fitted EM-BKT across 234,552 records, and **0.760 vs 0.658** across 154,109 unflagged records (same-question AUC **0.661 vs 0.651** vs ability-only). | ASSISTments 2017 (5-fold learner-disjoint CV) | Pilot difficulty scoring on 15 to 20 items per topic (120 to 160 items) after retagging. |
| **Fast-attempt confound (RQ4)** | **10,633 of 11,547** first attempts under 2.5 s (**92%**) carried a hint flag (auto-scored 0). Without a hint flag, MCQ accuracy was **27%** when fast (86 of 313) vs **50%** when slower (33,566 of 66,784). | ASSISTments 2017 RT (236,700 rows) | Log help clicks as a separate event before any 2.5 s threshold labels an attempt as guessing. |
| **LLM hint leakage (RQ2)** | On 200 rated replies per tutor, older public LLMs revealed answers in **3.0% (Sonnet)**, **7.5% (Gemini)**, and **45.0% (GPT-4)** of replies vs **2.0% (human expert)** (95% Wilson CIs overlap 5% for Sonnet, Gemini, and expert). | MRBench V2 (CC BY-SA 4.0) | **Keep live LLM hints off** until rules own scoring and any candidate model stays at or below 5% leaks with a guidance floor on our own prompts. |
| **Question bank audit (RQ3)** | **1,162 of 1,288 Math items (90%)**, including all 811 GSM8K items, are tagged `Fractions`; 4 of 24 topic-by-level cells have fewer than 10 items (Expressions has 14 total). **604 of 604 SciQ** items store the right answer at index 0. | Frozen bank (24 Dec, 2,671 items) | Retag existing Math items before adding new questions, and verify whether the app shuffles MCQ options on screen. |
| **Step checker & score log (RQ1, RQ4)** | Checker located **64 of 64** broken steps and matched **60 of 64** labels (50 misconception, 10 `careless`); all 4 misses were partial-multiplication errors labeled `careless`. In site logs, **2 of 2** completed diagnostics recorded round 2 only (3 vs 7 counted; 0 vs 5 counted). | Constructed set (74 unique) & site logs (24 Dec) | **First fix:** inspect and fix the score counter so both rounds sum cleanly; add a partial-multiplication rule and one-step check. |
| **Pairs & videos (RQ5)** | Across 377 simulated pairs, **48** exceeded global lift 1.5, **7** exceeded co-attempt lift 1.5 (separate checks, not nested), 1 passed BH-FDR alone (`q = 0.026`), and **0** met both co-attempt lift and `q < 0.05`. All **17** candidate videos have **0** ratings (Particle model has 1 candidate). | Simulated cohort & video list | **Keep pair suggestions off**; have humans rate all 17 videos (0 to 3) before ranking with anchored NDCG@3. |

### Visual summary

These six figures follow the order of the findings table above (the presentation combines the bank and timing charts onto Slide 6).

![Held-out ROC AUC comparing Online 1PL Rasch and fitted BKT](results/figures/fig_s10_rasch_vs_bkt.png)
*1. Mastery modeling (RQ2): Online 1PL Rasch vs fitted EM-BKT on ASSISTments 2017.*

![Fast first attempts under 2.5 s and unflagged MCQ accuracy](results/figures/fig_s09_fast_attempts.png)
*2. Fast-attempt confound (RQ4): share of sub-2.5 s attempts carrying a hint flag and unflagged MCQ accuracy.*

![Answer-reveal rates on MRBench V2 with 95% Wilson confidence intervals](results/figures/fig_s11_mrbench_reveal.png)
*3. LLM hint leakage (RQ2): answer-reveal rates on MRBench V2 (200 replies/tutor).*

![Question bank counts across topics and difficulty levels](results/figures/fig_s08_bank_heatmap.png)
*4. Question bank audit (RQ3): 2,671 items by topic and difficulty level.*

![Step checker counts on 64 flawed algebra cases](results/figures/fig_s12_checker_gold.png)
*5. Step checker audit (RQ1): step location and label match on 64 flawed algebra cases.*

![Simulated misconception pair-lift threshold checks (separate, not nested)](results/figures/fig_s13_pair_funnel.png)
*6. Pair-lift controls (RQ5): separate threshold checks (not nested subsets) across 377 simulated pairs.*

### Extra analyses in the notebooks

- **PARAKH 2024 24-competency profile (`NB01`):** plots national means and min-to-max state ranges across 36 states and UTs for 12 Math (36.2% unweighted mean, 37% headline) and 12 Science (40.0%) competencies, highlighting the 11 mapped to MindTrace (6 Math, 5 Science), plus an archived reference to Eedi MAP 2025 (0.706 to 0.867 seen AUC; 0.668 unseen pooled).
- **Empirical cold-start curve (`NB02`):** 5-fold learner-disjoint ASSISTments 2017 check showing **20 answers per item** recovers **82.9%** of item-difficulty ranking AUC gain and **50 answers** recovers **93.5%** on unflagged rows (0.6522 at `k = 0` to 0.7521 full; 136,375 eval rows).
- **Confidence calibration (`NB02`):** tie-independent Eedi 2020 calibration across 346,428 rated rows (25.1% rated; raw **ECE 0.187 to 0.013**, **BSS -0.117 to +0.077**). Among the **3,985 of 4,918 students** with at least 10 unrated answers (287,683 rated rows; ranked on unrated items to avoid circularity), lowest-quartile students (Q1) are wrong **44.5%** of the time when 100% confident vs **16.1%** for Q4 (Q3: 26.9%).
- **Cluster-RCT pilot power (`NB02`):** exact noncentral-`t` sizing for a +8 pp gain (80% power, alpha = 0.05) using fixed illustrative baseline SDs from an earlier synthetic-cohort run: **107 matched pairs (214 students)** individually, or **11 / 17 / 23 classes per arm** under ANCOVA (**18 / 28 / 37** under gain-score DiD) at `m = 30` students/class and ICC `0.05 / 0.10 / 0.15` (`df = 2 * (c - 1)`).
- **Pipeline checks (`NB03` to `NB05`):** simulated 72-variant difficulty, item-rest correlation, monotonicity, and 1PL Rasch check (`NB03`); second-try clue recovery against 3-option (50.0%) and 4-option (33.3%) guessing floors plus ASSISTments 2017 attempt-2 accuracy (46.5% unflagged vs 3 of 71,315 hinted rows right) (`NB04`); and anchored `NDCG@3` verification showing anchoring to 3 ideal slots drops a single weak video (rating 1 of 3) from 1.000 to **0.067** (`NB05`).

---

## Repository structure

36 tracked files total (only `data/raw/.gitkeep` sits inside `data/raw/`):

```text
mindtrace-capstone/
├── README.md
├── DATA_SETUP.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── sample/          gold_set_results.csv, priors.json, synthetic_events.jsonl.gz, synthetic_ground_truth.csv
│   ├── aggregates/      bank_metadata_24dec.csv, site_log_summary_24dec.json, assistments2017_summary.json,
│   │                    mrbench_v2_counts.csv, video_topic_counts.csv, parakh2024_grade9_competencies.csv,
│   │                    eda_modeling_extensions.json
│   └── raw/             .gitkeep (gitignored folder for optional preprocessed public extracts)
├── src/
│   ├── __init__.py      package marker
│   ├── io.py            dual-mode loader (reads data/raw/ if present, else data/aggregates/; lazy pyarrow)
│   ├── mastery.py       EM-BKT, online 1PL Rasch, 5-fold GroupKFold CV, within-item AUC
│   ├── metrics.py       ROC AUC, ECE, Wilson CIs, Fisher exact, BH-FDR, pair lift, anchored NDCG@k, RCT power
│   └── plots.py         shared matplotlib styling and annotations
├── notebooks/           01_diagnostic_analytics.ipynb through 05_recommendation_ux_analytics.ipynb (executed)
├── tests/               test_numbers.py (metrics parity, aggregate drift/hygiene, and helper unit tests)
├── results/
│   ├── metrics_summary.csv
│   └── figures/         6 PNG charts embedded above (fig_s08 through fig_s13)
├── docs/                PROJECT_GUIDE.md
└── presentation/        MindTrace_Final_Presentation.pdf (12 pages)
```

---

## Quickstart and offline tests

All notebooks and tests run offline after installing `requirements.txt` (no dataset downloads required):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest
```

An offline run reports **51 passed, 188 skipped** (0 failed). The 188 skipped checks break down into three distinct groups:

- **73 checked-then-skipped:** verified equal against `data/aggregates/` (bank, site logs, videos) inside the test before calling `pytest.skip` because the underlying raw exports are not bundled.
- **79 awaiting preprocessed raw files:** 76 of 79 are asserted equal against shipped `assistments2017_summary.json` and `mrbench_v2_counts.csv` before skipping offline (3 count rows need the combined V1+V2 export). Full recomputation requires placing 3 preprocessed files in `data/raw/` (see [DATA_SETUP.md](DATA_SETUP.md); the conversion scripts that produced them from upstream downloads are not bundled).
- **36 static or archived:** never recomputed even with downloads (18 archived Eedi `saved_only` rows, 12 planning `assumption` rows, 3 `cited_official` PARAKH rows, and 3 excluded internal-file rows).

---

## Scope limits

- **No classroom study yet:** live logs come from 4 internal team testers, not school students. Measuring learning gains requires a consented study with fresh items and a comparison group.
- **Public math benchmarks, not Indian Science logs:** ASSISTments 2017 is US Math and Eedi is UK Math; Science mastery priors currently use defaults or a math-rate proxy.
- **Separate app code:** the student web app source is not in this repository, so display option shuffling and 0-event handlers (`upload`, `video_play`, `guided_turn`) still need direct inspection in the app repo.
- **Live GenAI stays off:** generative hints remain disabled until the score counter is fixed and prompt leakage stays at or below 5% with a guidance floor.

## Authors

Charu Garg, Abhay Sharma, Abhishek Sahoo, Chanikya Annabathuni, Arfa Pathan
