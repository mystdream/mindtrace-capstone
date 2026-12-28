# MindTrace

Two learners solve `x/2 + 4 = 10` and both write `16`: one forgot to double `+4`, and the other subtracted `20 - 8` wrongly. Registered as `MindTrace - Adaptive AI Tutoring Platform`, this repository holds the offline analytics, five executed notebooks, tests, and the presentation PDF (the team's student web app stays in a separate local deployment).

## Quickstart

Run the offline test suite (no dataset downloads):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest
```

This runs 48 passing offline checks and skips 188 rows requiring excluded raw files or historical records.

Open [the presentation deck (PDF)](presentation/MindTrace_Final_Presentation.pdf).

## Key findings

- **Step checker (74 unique algebra cases, 64 flawed):** Located 64 of 64 broken steps (saved 7 Dec runs) and output `careless` 14 times (10 matched expected labels, 4 mislabeled partial-multiplication errors).

  ![Step checker counts on 64 flawed algebra cases](results/figures/fig_s12_checker_gold.png)

- **Diagnostic score counter (4 internal team testers, 151 events):** Both logged scores match round two only (3 recorded vs 7 counted; 0 recorded vs 5 counted).

- **Question bank (2,671 imported items):** 1,162 of 1,288 Math items (90%, including all 811 GSM8K items) are tagged Fractions, and all 604 SciQ items store the right answer first. Four of 24 topic-by-level cells have fewer than 10 items.

  ![Question bank counts across topics and difficulty levels](results/figures/fig_s08_bank_heatmap.png)

- **Fast attempts (ASSISTments 2017, US Math):** 10,633 of 11,547 first attempts under 2.5 s (92%) carried a hint flag. Without a hint flag, MCQ accuracy was 27% when fast (86 of 313) vs 50% when slower (33,566 of 66,784).

  ![Fast first attempts and unflagged MCQ accuracy](results/figures/fig_s09_fast_attempts.png)

- **Mastery scoring and generated hints:** On ASSISTments 2017 (5-fold learner-disjoint CV), Rasch reached 0.83 AUC vs 0.72 for fitted BKT (0.76 vs 0.66 without hint-flagged rows). On MRBench V2 (200 replies/tutor), older public LLMs revealed answers in 3% to 45% of replies, so generated hints stay off until our own prompts stay at or below 5% leaks.

- **Recommendations:** Pair suggestions stay off. In a 400-learner simulation across 377 pairs, 48 exceeded global lift 1.5, 7 co-attempt lift 1.5, and 0 met both co-attempt lift and adjusted significance. All 17 candidate videos need rating before display.

## Notebooks

| Notebook | Focus | Key output |
|---|---|---|
| [01_diagnostic_analytics.ipynb](notebooks/01_diagnostic_analytics.ipynb) | Diagnostic | 64/64 errors located, 4 partial-multiply misses |
| [02_learning_analytics.ipynb](notebooks/02_learning_analytics.ipynb) | Learning | Rasch vs BKT CV and MRBench V2 leak counts |
| [03_content_item_analytics.ipynb](notebooks/03_content_item_analytics.ipynb) | Content and item | 2,671-item grid, Fractions skew, SciQ index |
| [04_engagement_analytics.ipynb](notebooks/04_engagement_analytics.ipynb) | Engagement | Fast-attempt hint flags and diagnostic scores |
| [05_recommendation_ux_analytics.ipynb](notebooks/05_recommendation_ux_analytics.ipynb) | Recommendation and UX | 17 unrated videos and pair-lift checks |

## Limits

Live logs come from 4 internal team testers, and no classroom learning-gain study has run yet. Public interaction logs are US Math rather than Indian Grade 8-9 Science, and Science priors start from defaults or a math-rate proxy. Raw datasets, question text, and raw site logs stay excluded.

## Documentation

- [DATA_SETUP.md](DATA_SETUP.md): excluded files, licenses, attribution, and optional raw-rerun schemas.
- [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md): methods, caveats, sensitivity checks, and test breakdown.
- [results/metrics_summary.csv](results/metrics_summary.csv): 231-row metrics ledger backing cited numbers.

## AI assistance

Much of the code and drafting was done with AI assistants; this is separate from GenAI in the product.

## Authors

Authors: Charu Garg, Abhay Sharma, Abhishek Sahoo, Chanikya Annabathuni, Arfa Pathan
