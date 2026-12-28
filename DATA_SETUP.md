# Data setup

This repository runs offline in aggregate mode using team-built sample files in `data/sample/` and compact summaries in `data/aggregates/`. Offline tests and notebooks read those shipped files, need a one-time package install (`python3 -m pip install -r requirements.txt`), and require no dataset downloads.

## Excluded raw files

Raw public datasets, full question text, and raw site logs stay out of this repository for three reasons:

1. **Third-party licenses:** Upstream datasets carry separate terms, including non-commercial, share-alike, non-derivative, and copyright limits on redistributing raw text or tables.
2. **Privacy:** Public interaction logs come from school-age learners. The raw site log has no names or free text, but it does hold user and session IDs from 4 internal team testers, so we ship counts only.
3. **Repository size:** Raw longitudinal logs and full question exports are multi-megabyte files. Keeping them out keeps this repository under 5 MiB.

## Sources and licenses

Every shipped data file and external source cited in the slides, [README.md](README.md), or [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) is listed below. Follow the upstream URLs to check each dataset's original terms.

| Source | Role in this repository | License or terms | Official location |
|---|---|---|---|
| `data/sample/gold_set_results.csv` | Team-built constructed set (75 rows, deduplicated to 74 unique: 64 flawed, 10 valid) with saved 7 Dec site-checker labels. | Team-authored artifact (no root OSS license) | Shipped in this repository |
| `data/sample/priors.json` | Exploratory BKT starting parameters across 8 topics: 5 fitted on ASSISTments 2009 skill-builder (corrected, original first attempts; separate from ASSISTments 2017), 3 Science topics use defaults. | Team-authored artifact (see priors note below) | Shipped in this repository |
| `data/sample/synthetic_events.jsonl.gz` and `synthetic_ground_truth.csv` | Team-built simulated cohort of 400 learners (1,069 sessions, 36,521 events) for pipeline and pair-lift checks. | Team-authored artifact | Shipped in this repository |
| `data/aggregates/bank_metadata_24dec.csv` | Structural metadata for 2,671 imported questions (24 Dec snapshot): source, topic, level, option count, answer index, duplicate flags, tag flag. No question text or item IDs. | Derived counts and flags only | Shipped in this repository |
| `data/aggregates/site_log_summary_24dec.json` | Anonymous summary of 151 site events (4 internal team testers, 9 sessions, 7 to 20 Dec 2026). No user IDs, session IDs, or free text. | Derived counts only | Shipped in this repository |
| `data/aggregates/video_topic_counts.csv` | Counts of 17 candidate, unrated videos across 8 topics (0 rated). No titles, IDs, or URLs. | Derived counts only | Shipped in this repository |
| `data/aggregates/parakh2024_grade9_competencies.csv` | 24 official NCERT PARAKH 2024 Grade 9 competency percentages (12 Math, 12 Science) across 36 states and UTs (national mean, min/max state, IQR, topic map). | Public Government of India report (NCERT) | Shipped in this repository |
| `data/aggregates/eda_modeling_extensions.json` | Compact summary-only aggregates for the extended notebook sections: PARAKH 2024 metadata, ASSISTments 2017 cold-start curves (all and unflagged), ASSISTments 2017 attempt-2 recovery counts, Kaplan-Meier reference medians, and Eedi 2020 confidence calibration summaries. No raw rows, IDs, or demographics. | Derived summary statistics only (see upstream Eedi and ASSISTments terms below) | Shipped in this repository |
| GSM8K (OpenAI) | Upstream source for 811 Math questions counted in the 24 Dec bank metadata. | MIT License | https://github.com/openai/grade-school-math |
| SciQ (Allen Institute for AI) | Upstream source for 604 Science questions counted in the 24 Dec bank metadata. | CC BY-NC 3.0 | https://allenai.org/data/sciq |
| ARC-Easy (Allen Institute for AI) | Upstream source for 426 Science questions counted in the 24 Dec bank metadata. | CC BY-SA 4.0 | https://allenai.org/data/arc |
| ARC-Challenge (Allen Institute for AI) | Upstream source for 353 Science questions counted in the 24 Dec bank metadata. | CC BY-SA 4.0 | https://allenai.org/data/arc |
| MATH, algebra and prealgebra (Hendrycks et al.) | Upstream source for 244 algebra and 233 prealgebra questions counted in the 24 Dec bank metadata. | Repo lists MIT; upstream contest problems carry third-party copyright and redistribution limits (some mirrors removed). No question text is shipped. | https://github.com/hendrycks/math |
| ASSISTments 2017 | Public US Math interaction records for mastery checks (234,552 effortful first attempts, timestamps 17 Sep 2004 to 26 May 2007) and response-time checks (236,700 first attempts; no timestamp column). Summarized in `data/aggregates/assistments2017_summary.json`. | Public research use (competition terms) | https://sites.google.com/view/assistmentsdatamining |
| MRBench V1 and V2 (Maurya et al., NAACL 2025) | Public math tutoring dialogue ratings for answer-reveal checks: 1,589 V1 rows plus 1,655 V2 rows, or 3,244 combined (V2 counts come from filtering the combined export by version to remove the 1,589 V1 rows; 200 rated replies per LLM or expert tutor, 55 novice; 195 unique V2 conversations, 5 repeated IDs). Summarized in `data/aggregates/mrbench_v2_counts.csv`. | CC BY-SA 4.0 | https://github.com/kaushal0494/UnifyingAITutorEvaluation |
| PARAKH Rashtriya Sarvekshan 2024 (NCERT) | Grade 9 national context on Slide 2 and 24-competency profile in notebook 01 (Math 37% headline / 36.2% unweighted 12-competency mean; Science 40%; 852,801 students, 31,406 schools, 36 states/UTs; 783 API districts vs 781 in national report). Not evidence about MindTrace. | Public Government of India report (NCERT) | https://parakh.ncert.gov.in |
| Eedi NeurIPS 2020 (Tasks 3 and 4) | Reference checks (1,382,727 UK Math rows; 346,428 confidence-rated rows): archived as saved_only rows in `results/metrics_summary.csv`, with non-personal calibration summaries in `data/aggregates/eda_modeling_extensions.json`. Raw table (including `Gender`, `DateOfBirth`, `PremiumPupil`) is excluded and not redistributed. | CC BY-NC-ND 4.0 (no derivatives; aggregate summary statistics only, no raw rows) | https://eedi.com/projects/neurips-education-challenge |
| Eedi MAP 2025 | Reference checks only (misconception-detection AUC on student explanations); archived as saved_only rows in results/metrics_summary.csv. | Kaggle competition terms | https://www.kaggle.com/competitions/map-charting-student-math-misunderstandings |

MRBench V1 and V2 attribution: Maurya, Srivatsa, Petukhova, and Kochmar (2025), "Unifying AI Tutor Evaluation: An Evaluation Taxonomy for Pedagogical Ability Assessment of LLM-Powered AI Tutors" (NAACL 2025, https://aclanthology.org/2025.naacl-long.57/), releasing `MRBench_V1.json` and `MRBench_V2.json` under CC BY-SA 4.0. The shipped `data/aggregates/mrbench_v2_counts.csv` holds aggregated V2 counts across 195 unique conversations (5 repeated conversation IDs) and keeps CC BY-SA 4.0 attribution.

Eedi NeurIPS 2020 attribution: Wang et al. (2020), NeurIPS Education Challenge (CC BY-NC-ND 4.0). Only count-level calibration and accuracy summaries are published; no raw student response rows or modified dataset tables are redistributed.

## Priors note

The fitted entries in `data/sample/priors.json` come from exploratory EM fits on the ASSISTments 2009 skill-builder dataset (corrected, original first attempts), which is separate from the ASSISTments 2017 extracts below. The Slide 7 BKT-vs-Rasch comparison does not use `priors.json`; it fits models directly on ASSISTments 2017.

The Motion prior (`s_motion`) was fitted on math rate skills rather than Science records. The other 3 Science topics (Force and laws of motion, Particle model, and Atoms) use default subject-matter priors without learner behavior data. Treat all Science priors as starting placeholders until real Science responses exist.

## Optional downloads

Full reruns of `notebooks/02_learning_analytics.ipynb`, `notebooks/04_engagement_analytics.ipynb`, and `tests/test_numbers.py` require three **preprocessed** parquet or CSV files in `data/raw/` matching the schemas below, rather than untouched upstream downloads. The separate conversion scripts that built these extracts from upstream releases are not bundled in this repository. Git ignores `data/raw/` (only `data/raw/.gitkeep` is tracked).

1. **ASSISTments 2017 prepared extracts:** Download the ASSISTments 2017 longitudinal dataset from the competition site above, preprocess it into the two parquet files below, and place them in `data/raw/`:
   - `data/raw/assistments2017_effortful.parquet`: 234,552 effortful first-attempt rows. Required columns: `sid`, `skill`, `item_id`, `y`, `ts_sec`, `orig_order`, `used_hint`, `hint_count`. Optional: `rt_ms`, `is_mcq`, `bottom_hint`. Filter `used_hint == 0` for the 154,109-row subset.
   - `data/raw/assistments2017_rt_and_hints.parquet`: 340,917 response-time and attempt-1-to-2 rows (no timestamp column). Required columns: `y`, `rt_ms`, `is_mcq`, `used_hint`, `attempt_count`. Optional: `sb_effortful`. Filter `attempt_count == 1` for the 236,700 first attempts and `rt_ms < 2500` for fast attempts.
2. **MRBench V1 and V2 prepared CSV:** Download `MRBench_V1.json` (1,589 annotated tutor turns) and `MRBench_V2.json` (1,655 annotated tutor turns) from the MRBench repository above. Flatten them into `data/raw/mrbench_tutor_turns.csv` with 3,244 rows total (one annotated tutor turn per row, keeping repeated rows within each version). Required columns: `version` (`V1` or `V2`), `conversation_id`, `source_dataset` (from the dialogue `Data` field, used by notebook 02 for the repeated-ID check), `tutor`, `reveal_answer`, and `guidance`. Both versions are required because notebook 02 and raw-mode tests check the 1,589 `V1` rows removed when filtering the combined export by version.
3. Re-run the test suite or execute notebooks 02 and 04 from the repository root:

```bash
python3 -m pytest
```

When a prepared file exists in `data/raw/`, the loaders in `src/io.py` read it automatically and print one relative-path line confirming raw mode. When a file is absent, they load the matching file from `data/aggregates/` and print a line noting aggregate mode. The loader imports `pyarrow` only when reading a parquet file.

## Repository licensing

This repository has no root open-source `LICENSE` file. Upstream datasets keep their original licenses and terms listed above. Check those terms before reusing any external dataset or using derived outputs outside academic review.
