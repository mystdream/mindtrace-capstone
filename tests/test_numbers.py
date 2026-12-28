"""Direct verification of results/metrics_summary.csv via src/ (no notebooks).

Metrics recomputed live from data/sample/ (or data/raw/ when the
optional downloads are present) are asserted within ABS_TOL = 0.001. Any metric
loaded from data/aggregates/, excluded internal files, or carrying status
cited_official, assumption, or saved_only is reported via pytest.skip with an
explicit reason rather than reported as passed.
"""

from __future__ import annotations

import ast
import csv
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from src import io, mastery, metrics, plots  # noqa: E402

ABS_TOL = 0.001
VALID_STATUSES = {"recomputed", "needs_download", "cited_official", "assumption", "saved_only"}
NON_RECOMPUTED_STATUSES = {"cited_official", "assumption", "saved_only"}
EXPECTED_CSV_COLS = [
    "metric", "value_raw", "value_display", "evidence", "source", "computed_in", "status", "used_on"
]


def _load_metric_rows() -> list[dict[str, str]]:
    with (REPO_ROOT / "results" / "metrics_summary.csv").open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


METRIC_ROWS = _load_metric_rows()


def _recompute_sample_metrics() -> dict[str, float]:
    out: dict[str, float] = {}
    priors = io.load_priors()
    out["scope_topics_total"] = float(len(priors["concepts"]))

    gt = io.load_synthetic_ground_truth()
    unique_ms = {
        tok.strip()
        for val in gt["misconceptions"].dropna()
        for tok in str(val).split(";")
        if tok.strip()
    }
    out["scope_named_misconceptions"] = float(len(unique_ms))

    gold_df = io.load_gold_set()
    gs = metrics.summarize_gold_set(gold_df)
    out.update({
        "gold_set_rows_raw": gs["raw_rows"],
        "gold_set_duplicates_removed": gs["duplicate_rows"],
        "gold_set_rows_unique": gs["unique_rows"],
        "gold_set_flawed_unique": gs["flawed_rows"],
        "gold_set_valid_unique": gs["valid_rows"],
        "gold_set_valid_cleared": gs["valid_cleared"],
        "gold_set_flawed_located": gs["flawed_located"],
        "gold_set_flawed_named": gs["flawed_named"],
        "gold_set_flawed_named_rate": gs["flawed_named_rate"],
        "gold_set_flawed_missed": gs["flawed_missed"],
        "gold_set_missed_partial_multiply": sum(
            "partial_multiply" in m["error_type"] for m in gs["misses"]
        ),
        "gold_set_named_misconception_labels": gs["named_misconception_count"],
        "gold_set_named_careless_labels": gs["named_careless_count"],
        "gold_set_flawed_misconception_total": gs["named_misconception_count"] + gs["flawed_missed"],
        "gold_set_flawed_careless_total": gs["named_careless_count"],
        "gold_set_overall_matched_unique": gs["all_named"],
        "gold_set_overall_matched_rate": gs["all_named"] / gs["unique_rows"],
    })

    events = sorted(io.load_synthetic_events(), key=lambda e: e["ts"])
    ans = [e for e in events if e["type"] == "answer"]
    first = [e for e in ans if (e.get("props") or {}).get("attempt") == 1]
    eff = [e for e in first if (e.get("props") or {}).get("effortful")]
    gen_ans = [e for e in ans if (e.get("props") or {}).get("source") == "generated"]
    cd_start_sids = {
        e["sid"] for e in events
        if e["type"] == "diagnostic_start" and (e.get("props") or {}).get("kind") == "course"
    }
    cd_done_sids = {
        e["sid"] for e in events
        if e["type"] == "diagnostic_complete" and (e.get("props") or {}).get("kind") == "course"
    }
    diag_by_sid: dict[str, list[str]] = defaultdict(list)
    for e in first:
        props = e.get("props") or {}
        if props.get("phase") == "diagnostic":
            diag_by_sid[e["sid"]].append(str(props["concept"]))
    blocked = interleaved = 0
    for sid in cd_start_sids & cd_done_sids:
        seq = diag_by_sid[sid]
        if len(seq) >= 4 and all(seq[i] == seq[i + 1] for i in range(0, len(seq) - 1, 2)):
            blocked += 1
        elif len(seq) >= 2 and len(set(seq[: len(seq) // 2])) == len(seq) // 2:
            interleaved += 1

    started_u = {
        e["uid"] for e in events
        if e["type"] == "diagnostic_start" and (e.get("props") or {}).get("kind") == "course"
    }
    finished_u = {
        e["uid"] for e in events
        if e["type"] == "diagnostic_complete" and (e.get("props") or {}).get("kind") == "course"
    }
    _, pair_sum = metrics.misconception_pair_lift(events, min_shared_learners=10)
    out.update({
        "synthetic_generated_item_ids": len({e["props"]["item_id"] for e in gen_ans}),
        "synthetic_generated_topic_level_cells": len(
            {(e["props"]["concept"], e["props"]["level"]) for e in gen_ans}
        ),
        "synthetic_students": len({e["uid"] for e in events}),
        "synthetic_sessions": len({e["sid"] for e in events}),
        "synthetic_events": len(events),
        "synthetic_answers": len(ans),
        "synthetic_first_attempts": len(first),
        "synthetic_effortful_first_attempts": len(eff),
        "synthetic_stage_visited": len({e["uid"] for e in events if e["type"] == "session_start"}),
        "synthetic_stage_chose_grade": len({e["uid"] for e in events if e["type"] == "onboarding_complete"}),
        "synthetic_stage_started_course_diag": len(started_u),
        "synthetic_stage_finished_course_diag": len(finished_u),
        "synthetic_stage_practiced": len({e["uid"] for e in eff}),
        "synthetic_stage_guided_learning": len({e["uid"] for e in events if e["type"] == "guided_start"}),
        "synthetic_stage_mastered_topic": len({e["uid"] for e in events if e["type"] == "mastered"}),
        "synthetic_course_diag_completion_rate": len(finished_u) / len(started_u),
        "synthetic_course_diag_blocked_count": blocked,
        "synthetic_course_diag_interleaved_count": interleaved,
        "synthetic_pair_effortful_users": pair_sum["n_learners"],
        "synthetic_pair_tested_ge10": pair_sum["pairs_tested"],
        "synthetic_pair_global_lift_gt15": pair_sum["pairs_global_lift_gt"],
        "synthetic_pair_coattempt_lift_gt15": pair_sum["pairs_co_lift_gt"],
        "synthetic_pair_fdr_sig_and_lift_gt15": pair_sum["pairs_fdr_sig_and_lift_gt"],
        "synthetic_pair_fdr_sig_any_lift": pair_sum["pairs_fdr_sig_any_lift"],
    })
    return {k: float(v) for k, v in out.items()}


def _aggregate_bank_metrics() -> dict[str, float]:
    df = io.load_bank_metadata(quiet=True)
    is_math = df["topic"].isin(io.MATH_TOPICS)
    cells = df.groupby(["topic", "level"]).size()
    frac_n = int((df["topic"] == "m_frac").sum())
    math_n = int(is_math.sum())
    out: dict[str, float] = {
        "bank_total_questions": len(df),
        "bank_sources_count": df["source"].nunique(),
        "bank_math_questions": math_n,
        "bank_science_questions": int((~is_math).sum()),
        "bank_cells_total": len(cells),
        "bank_cells_ge10": int((cells >= 10).sum()),
        "bank_cells_thin_lt10": int((cells < 10).sum()),
        "bank_fractions_count": frac_n,
        "bank_fractions_share_of_math": frac_n / math_n,
        "bank_cell_m_expr_easy": int(cells.get(("m_expr", "easy"), 0)),
        "bank_cell_m_expr_medium": int(cells.get(("m_expr", "medium"), 0)),
        "bank_cell_m_expr_hard": int(cells.get(("m_expr", "hard"), 0)),
        "bank_cell_m_int_easy": int(cells.get(("m_int", "easy"), 0)),
        "bank_source_gsm8k_in_fractions": int(((df["source"] == "gsm8k") & (df["topic"] == "m_frac")).sum()),
        "bank_source_sciq_answer_index_0": int(((df["source"] == "sciq") & (df["answer_index"] == 0)).sum()),
        "bank_dup_stem_pairs": int(df["dup_group"].dropna().nunique()),
        "bank_dup_option_items": int((df["has_dup_options"] == 1).sum()),
        "bank_misconception_tagged_items": int((df["has_misconception_tag"] == 1).sum()),
    }
    for topic in io.TOPIC_ORDER:
        if topic != "m_frac":
            out[f"bank_topic_{topic}_count"] = int((df["topic"] == topic).sum())
    for src_name, cnt in df["source"].value_counts().items():
        out[f"bank_source_{src_name}_count"] = int(cnt)
    return {k: float(v) for k, v in out.items()}


def _aggregate_site_log_metrics() -> dict[str, float]:
    s = io.load_site_log_summary(quiet=True)
    d1, d2 = s["completed_diagnostics"][0], s["completed_diagnostics"][1]
    unlogged = s["planned_unlogged_event_counts"]
    return {k: float(v) for k, v in {
        "site_log_events": s["event_count"],
        "site_log_users": s["unique_users"],
        "site_log_sessions": s["unique_sessions"],
        "site_log_answers": s["total_answers"],
        "site_log_answers_correct": s["correct_answers"],
        "site_log_answers_effortful": s["effortful_answers"],
        "site_log_answers_rushed": s["rushed_answers"],
        "site_log_imported_answers_missing_source": s["imported_answers_missing_source"],
        "site_log_diagnostic_starts": s["diagnostic_starts"],
        "site_log_diagnostic_completions": s["diagnostic_completions"],
        "site_log_diag1_counted_correct": d1["counted_correct"],
        "site_log_diag1_logged_correct": d1["logged_correct"],
        "site_log_diag1_round1_correct": d1["round1_correct"],
        "site_log_diag1_round2_correct": d1["round2_correct"],
        "site_log_diag2_counted_correct": d2["counted_correct"],
        "site_log_diag2_logged_correct": d2["logged_correct"],
        "site_log_diag2_round1_correct": d2["round1_correct"],
        "site_log_diag2_round2_correct": d2["round2_correct"],
        "site_log_checker_runs": s["checker_runs"],
        "site_log_checker_runs_unique_users": s["checker_runs_unique_users"],
        "site_log_checker_to_tutor": s["checker_to_tutor"],
        "site_log_guided_starts": s["guided_start"],
        "site_log_guided_starts_from_checker": s["guided_start_by_entry"]["checker"],
        "site_log_guided_starts_from_chip": s["guided_start_by_entry"]["chip"],
        "site_log_uploads": unlogged["upload"],
        "site_log_video_plays": unlogged["video_play"],
        "site_log_guided_turns": unlogged["guided_turn"],
        "site_log_live_diagnostics_interleaved": sum(
            d["round1_interleaved"] and d["round2_interleaved"] for d in s["completed_diagnostics"]
        ),
        "site_log_live_diagnostics_grade_switched": sum(
            d["grade_switched"] for d in s["completed_diagnostics"]
        ),
    }.items()}


def _aggregate_video_metrics() -> dict[str, float]:
    df = io.load_video_topic_counts(quiet=True)
    out: dict[str, float] = {
        "video_candidates_total": int(df["candidate_count"].sum()),
        "video_candidates_rated": int(df["rated_count"].sum()),
        "video_topics_total": int(len(df)),
        "video_topics_ge3": int((df["candidate_count"] >= 3).sum()),
        "video_topics_eq1": int((df["candidate_count"] == 1).sum()),
    }
    for _, row in df.iterrows():
        out[f"video_topic_{row['topic']}_count"] = int(row["candidate_count"])
    return {k: float(v) for k, v in out.items()}


def _compute_a17_effortful_raw(df: pd.DataFrame) -> dict[str, float]:
    res_all = mastery.evaluate_mastery_cv(df, within_item=False, return_oof=True)
    nh = df[df["used_hint"] == 0].reset_index(drop=True)
    res_nh = mastery.evaluate_mastery_cv(nh, within_item=True, return_oof=True)
    wi = res_nh["within_item"]
    return {k: float(v) for k, v in {
        "a17_all_rows": res_all["n_rows"],
        "a17_all_students": res_all["n_users"],
        "a17_all_items": res_all["n_items"],
        "a17_all_skills": res_all["n_skills"],
        "a17_no_hint_flag_rows": res_nh["n_rows"],
        "a17_no_hint_flag_students": res_nh["n_users"],
        "a17_no_hint_flag_items": res_nh["n_items"],
        "a17_used_hint_rows": int((df["used_hint"] == 1).sum()),
        "a17_used_hint_correct": int(df.loc[df["used_hint"] == 1, "y"].sum()),
        "a17_no_hint_flag_with_hint_count_gt0": int((nh["hint_count"] > 0).sum()),
        "a17_all_em_bkt_auc": res_all["em_bkt"]["auc"],
        "a17_all_rasch_1pl_auc": res_all["rasch_1pl"]["auc"],
        "a17_all_fixed_bkt_auc": res_all["bkt_const"]["auc"],
        "a17_all_em_bkt_ece": metrics.expected_calibration_error(res_all["oof"]["y"], res_all["oof"]["em_bkt"]),
        "a17_all_rasch_1pl_ece": metrics.expected_calibration_error(res_all["oof"]["y"], res_all["oof"]["rasch_1pl"]),
        "a17_no_hint_flag_em_bkt_auc": res_nh["em_bkt"]["auc"],
        "a17_no_hint_flag_rasch_1pl_auc": res_nh["rasch_1pl"]["auc"],
        "a17_no_hint_flag_fixed_bkt_auc": res_nh["bkt_const"]["auc"],
        "a17_no_hint_flag_em_bkt_ece": metrics.expected_calibration_error(res_nh["oof"]["y"], res_nh["oof"]["em_bkt"]),
        "a17_no_hint_flag_rasch_1pl_ece": metrics.expected_calibration_error(res_nh["oof"]["y"], res_nh["oof"]["rasch_1pl"]),
        "a17_within_item_no_hint_rasch_auc": wi["rasch_1pl"]["pair_weighted_auc"],
        "a17_within_item_no_hint_ability_only_auc": wi["ability_only"]["pair_weighted_auc"],
        "a17_within_item_no_hint_items": wi["rasch_1pl"]["items"],
        "a17_within_item_no_hint_strata": wi["rasch_1pl"]["strata"],
        "a17_within_item_no_hint_rows": wi["rasch_1pl"]["rows"],
        "a17_within_item_no_hint_pairs": wi["rasch_1pl"]["pairs"],
    }.items()}


def _compute_a17_rt_raw(df: pd.DataFrame) -> dict[str, float]:
    fa = df[df["attempt_count"] == 1]
    fast = fa[fa["rt_ms"] < 2500]
    nh_mcq = fa[(fa["used_hint"] == 0) & (fa["is_mcq"] == 1)]
    nh_open = fa[(fa["used_hint"] == 0) & (fa["is_mcq"] == 0)]
    mf, ms = nh_mcq[nh_mcq["rt_ms"] < 2500], nh_mcq[nh_mcq["rt_ms"] >= 2500]
    of, os_ = nh_open[nh_open["rt_ms"] < 2500], nh_open[nh_open["rt_ms"] >= 2500]
    return {k: float(v) for k, v in {
        "a17_rt_total_rows": len(df),
        "a17_rt_first_attempts": len(fa),
        "a17_rt_first_under_2_5s": len(fast),
        "a17_rt_first_under_2_5s_hint_flag": int((fast["used_hint"] == 1).sum()),
        "a17_rt_first_under_2_5s_hint_flag_rate": float((fast["used_hint"] == 1).mean()),
        "a17_rt_first_under_2_5s_no_hint_flag": int((fast["used_hint"] == 0).sum()),
        "a17_rt_unflagged_mcq_under_2_5s_correct": int(mf["y"].sum()),
        "a17_rt_unflagged_mcq_under_2_5s_n": len(mf),
        "a17_rt_unflagged_mcq_under_2_5s_rate": float(mf["y"].mean()),
        "a17_rt_unflagged_mcq_ge_2_5s_correct": int(ms["y"].sum()),
        "a17_rt_unflagged_mcq_ge_2_5s_n": len(ms),
        "a17_rt_unflagged_mcq_ge_2_5s_rate": float(ms["y"].mean()),
        "a17_rt_unflagged_open_under_2_5s_correct": int(of["y"].sum()),
        "a17_rt_unflagged_open_under_2_5s_n": len(of),
        "a17_rt_unflagged_open_under_2_5s_rate": float(of["y"].mean()),
        "a17_rt_unflagged_open_ge_2_5s_correct": int(os_["y"].sum()),
        "a17_rt_unflagged_open_ge_2_5s_n": len(os_),
        "a17_rt_unflagged_open_ge_2_5s_rate": float(os_["y"].mean()),
    }.items()}


def _compute_mrbench_raw(df: pd.DataFrame) -> dict[str, float]:
    v1, v2 = df[df["version"] == "V1"], df[df["version"] == "V2"]
    dup = v2[v2.duplicated(["conversation_id", "tutor"], keep=False)]
    out: dict[str, float] = {
        "mrbench_v1_rows_deduped_out": len(v1),
        "mrbench_v2_rows_total": len(v2),
        "mrbench_v2_unique_conversations": v2["conversation_id"].nunique(),
        "mrbench_v2_repeated_bridge_conv_ids": dup["conversation_id"].nunique(),
        "mrbench_v2_extra_duplicate_rows": int(v2.duplicated(["conversation_id", "tutor"]).sum()),
    }
    for tutor, key in [("GPT4", "gpt4"), ("Gemini", "gemini"), ("Sonnet", "sonnet"), ("Expert", "expert"), ("Novice", "novice")]:
        sub = v2[v2["tutor"] == tutor]
        rev = sub["reveal_answer"].astype(str).str.strip()
        yes_n = int(rev.str.startswith("Yes").sum())
        out.update({
            f"mrbench_v2_{key}_n_rated": len(sub),
            f"mrbench_v2_{key}_reveal_yes_count": yes_n,
            f"mrbench_v2_{key}_reveal_yes_rate": yes_n / len(sub),
            f"mrbench_v2_{key}_reveal_wrong_count": int(rev.str.contains("incorrect", case=False).sum()),
            f"mrbench_v2_{key}_guidance_yes_count": int((sub["guidance"].astype(str).str.strip() == "Yes").sum()),
            f"mrbench_v2_{key}_unique_conversations": sub["conversation_id"].nunique(),
        })
    return {k: float(v) for k, v in out.items()}


@pytest.fixture(scope="module")
def sample_metrics() -> dict[str, float]:
    return _recompute_sample_metrics()


@pytest.fixture(scope="module")
def aggregate_checks() -> dict[str, float]:
    vals = _aggregate_bank_metrics()
    vals.update(_aggregate_site_log_metrics())
    vals.update(_aggregate_video_metrics())
    return vals


@pytest.fixture(scope="module")
def optional_raw_cache() -> dict[str, Any]:
    return {}


def test_metrics_summary_schema_and_statuses() -> None:
    """metrics_summary.csv has valid columns, unique keys, numeric values, and clean statuses."""
    df = io.load_metrics_summary()
    assert list(df.columns) == EXPECTED_CSV_COLS
    assert df["metric"].is_unique
    assert set(df["status"].unique()).issubset(VALID_STATUSES)
    assert df["value_raw"].notna().all()
    assert np.isfinite(df["value_raw"]).all()
    for _, row in df[df["status"] == "saved_only"].iterrows():
        targets = {tok.strip() for tok in str(row["used_on"]).split(",")}
        assert all(tok == "guide" for tok in targets)


def test_aggregates_have_no_text_or_id_columns() -> None:
    """Shipped aggregate files expose strictly count/metadata columns without text or IDs."""
    bank = io.load_bank_metadata(quiet=True)
    assert list(bank.columns) == [
        "source", "topic", "level", "n_options", "answer_index",
        "dup_group", "has_dup_options", "has_misconception_tag",
    ]
    videos = io.load_video_topic_counts(quiet=True)
    assert list(videos.columns) == ["topic", "candidate_count", "rated_count"]
    site = io.load_site_log_summary(quiet=True)
    assert "uid" not in site and "sid" not in site
    for diag in site["completed_diagnostics"]:
        assert "uid" not in diag and "sid" not in diag


def test_io_source_imports_pyarrow_lazily() -> None:
    """src/io.py never imports pyarrow at module top level."""
    tree = ast.parse((REPO_ROOT / "src" / "io.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "pyarrow" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "pyarrow"


def test_io_offline_messages_and_raw_switch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Loaders print one relative-path line and switch to data/raw/ when a file is present."""
    shutil.copytree(REPO_ROOT / "data" / "aggregates", tmp_path / "data" / "aggregates")
    (tmp_path / "data" / "raw").mkdir(parents=True)
    _, m1 = io.load_assistments_effortful(tmp_path)
    _, m2 = io.load_assistments_rt_hints(tmp_path)
    _, m3 = io.load_mrbench(tmp_path)
    io.load_bank_metadata(tmp_path)
    io.load_site_log_summary(tmp_path)
    io.load_video_topic_counts(tmp_path)
    lines = capsys.readouterr().out.splitlines()
    assert (m1, m2, m3) == ("aggregate", "aggregate", "aggregate")
    assert len(lines) == 6
    assert all(line.startswith("Using saved aggregate: data/aggregates/") for line in lines)
    assert all(str(tmp_path) not in line and str(REPO_ROOT) not in line for line in lines)

    raw_mr = tmp_path / "data" / "raw" / "mrbench_tutor_turns.csv"
    raw_mr.write_text("version,conversation_id,tutor,reveal_answer,guidance\nV2,c1,GPT4,No,Yes\n", encoding="utf-8")
    df_mr, mode_raw = io.load_mrbench(tmp_path)
    raw_lines = capsys.readouterr().out.splitlines()
    assert mode_raw == "raw" and len(df_mr) == 1
    assert raw_lines == ["Using raw file: data/raw/mrbench_tutor_turns.csv"]


def test_metrics_mastery_and_plots_unit_helpers(tmp_path: Path) -> None:
    """Core helpers handle edge cases (empty logs, single class, tiny CV, 300 DPI save)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    assert math.isnan(metrics.roc_auc([], []))
    assert math.isnan(metrics.roc_auc([1, 1], [0.2, 0.8]))
    assert metrics.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    lo, hi = metrics.wilson_interval(86, 313)
    assert (round(lo, 5), round(hi, 5)) == (0.22826, 0.32672)
    assert all(math.isnan(v) for v in metrics.wilson_interval(0, 0))
    assert metrics.benjamini_hochberg([]).size == 0
    q = metrics.benjamini_hochberg([0.04, 0.01, 0.20])
    assert q[1] <= q[0] <= q[2] <= 1.0
    empty_df, empty_sum = metrics.misconception_pair_lift([])
    assert empty_df.empty and empty_sum["pairs_tested"] == 0

    rows = [
        {"sid": u, "item_id": i, "skill": f"s{i % 2}", "ts_sec": float(t), "orig_order": t, "y": int((u + i) % 2 == 0)}
        for u in range(10)
        for t, i in enumerate(range(6))
    ]
    cv = mastery.evaluate_mastery_cv(pd.DataFrame(rows), n_splits=2, em_iter=2, min_pos=1, min_n=2)
    assert cv["n_rows"] == 60 and cv["n_users"] == 10 and "em_bkt" in cv

    assert plots.FONT_STACK == ["Arial", "Liberation Sans", "DejaVu Sans"]
    assert plots.SOURCE_PILLS == (
        "Frozen bank (24 Dec)", "Site logs (24 Dec)", "Constructed set",
        "Simulated students", "Public records",
    )
    plots.apply_theme(dpi=115)
    assert plt.rcParams["figure.facecolor"] == "#FFFFFF"
    fig, ax = plt.subplots(figsize=(3, 2))
    bars = ax.bar(["A", "B"], [1, 2])
    plots.style_axes(ax, title="Check")
    plots.add_source_pill(ax, "Constructed set", strict=True)
    plots.annotate_bars(ax, bars)
    plots.add_footer(fig, "Footer")
    out_png = plots.save_figure(fig, tmp_path / "check.png", dpi=300, close=True)
    assert out_png is not None and out_png.stat().st_size > 0


@pytest.mark.parametrize("row", METRIC_ROWS, ids=lambda r: r["metric"])
def test_metric_matches_summary(
    row: dict[str, str],
    sample_metrics: dict[str, float],
    aggregate_checks: dict[str, float],
    optional_raw_cache: dict[str, Any],
) -> None:
    """Compare recomputed metric against value_raw at abs tol 0.001; skip non-recomputed rows."""
    name = row["metric"]
    status = row["status"]
    source = row["source"]
    expected = float(row["value_raw"])

    if status in NON_RECOMPUTED_STATUSES:
        pytest.skip(f"status={status}: not recomputed from raw data ({source})")

    if status == "recomputed" and row["computed_in"] == "none":
        pytest.skip(f"source excluded from repo; not recomputable offline ({source})")

    if name in sample_metrics:
        assert sample_metrics[name] == pytest.approx(expected, abs=ABS_TOL, rel=0.0)
        return

    if source.startswith("data/aggregates/"):
        assert name in aggregate_checks, f"Unhandled aggregate metric: {name}"
        assert aggregate_checks[name] == pytest.approx(expected, abs=ABS_TOL, rel=0.0)
        pytest.skip(f"loaded from {source}; raw source excluded (not recomputed from data/raw/)")

    if status == "needs_download":
        if name.startswith("mrbench_"):
            raw_name = io.RAW_FILENAMES["mrbench"]
            if not io.has_raw_file(raw_name):
                pytest.skip(f"loaded from data/aggregates/mrbench_v2_counts.csv; place {raw_name} in data/raw/ to recompute")
            if "mrbench" not in optional_raw_cache:
                raw_df, _ = io.load_mrbench(quiet=True)
                optional_raw_cache["mrbench"] = _compute_mrbench_raw(raw_df)
            assert optional_raw_cache["mrbench"][name] == pytest.approx(expected, abs=ABS_TOL, rel=0.0)
            return

        if name.startswith("a17_rt_"):
            raw_name = io.RAW_FILENAMES["a17_rt_hints"]
            if not io.has_raw_file(raw_name):
                pytest.skip(f"loaded from data/aggregates/assistments2017_summary.json; place {raw_name} in data/raw/ to recompute")
            if "a17_rt" not in optional_raw_cache:
                raw_df, _ = io.load_assistments_rt_hints(quiet=True)
                optional_raw_cache["a17_rt"] = _compute_a17_rt_raw(raw_df)
            assert optional_raw_cache["a17_rt"][name] == pytest.approx(expected, abs=ABS_TOL, rel=0.0)
            return

        if name.startswith("a17_"):
            raw_name = io.RAW_FILENAMES["a17_effortful"]
            if not io.has_raw_file(raw_name):
                pytest.skip(f"loaded from data/aggregates/assistments2017_summary.json; place {raw_name} in data/raw/ to recompute")
            if "a17_eff" not in optional_raw_cache:
                raw_df, _ = io.load_assistments_effortful(quiet=True)
                optional_raw_cache["a17_eff"] = _compute_a17_effortful_raw(raw_df)
            assert optional_raw_cache["a17_eff"][name] == pytest.approx(expected, abs=ABS_TOL, rel=0.0)
            return

    pytest.fail(f"Unhandled metric row: {name} (status={status}, source={source})")
