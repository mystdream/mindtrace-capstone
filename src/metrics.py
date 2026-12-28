"""Core evaluation, interval, multiple-testing, and gold-set helpers."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

MISCONCEPTION_TO_TOPIC: dict[str, str] = {
    "int": "m_int", "frac": "m_frac", "expr": "m_expr", "lineq": "m_lineq",
    "motion": "s_motion", "force": "s_force", "matter": "s_matter", "atom": "s_atom",
}

PAIR_LIFT_COLUMNS: list[str] = [
    "misconception_a", "misconception_b", "n_shared", "n_co_shared", "n_co_learners",
    "same_topic", "lift_global", "lift_co", "p_value", "q_bh",
    "p_b_given_a", "p_a_given_b",
]


def roc_auc(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    """Compute binary ROC AUC, returning NaN when only one class is present."""
    y, s = np.asarray(y_true, dtype=np.int8), np.asarray(y_score, dtype=np.float64)
    return float("nan") if y.size == 0 or np.unique(y).size < 2 else float(roc_auc_score(y, s))


def expected_calibration_error(y_true: Iterable[int], y_prob: Iterable[float], n_bins: int = 10) -> float:
    """Compute equal-width expected calibration error (ECE)."""
    y, p = np.asarray(y_true, dtype=np.float64), np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if y.size == 0:
        return float("nan")
    idx = np.minimum(n_bins - 1, (p * n_bins).astype(np.int64))
    cnt = np.bincount(idx, minlength=n_bins)
    ps, ys = np.bincount(idx, weights=p, minlength=n_bins), np.bincount(idx, weights=y, minlength=n_bins)
    return float(np.sum(np.abs(ps[cnt > 0] - ys[cnt > 0])) / y.size)


def wilson_interval(
    successes: int, total: int, confidence: float = 0.95, *, z: float | None = None
) -> tuple[float, float]:
    """Compute the two-sided Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (float("nan"), float("nan"))
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must lie in [0, {total}]")
    z_val = float(stats.norm.ppf(0.5 + confidence / 2.0)) if z is None else float(z)
    p_hat = successes / total
    z2 = z_val * z_val
    denom = 1.0 + z2 / total
    center = p_hat + z2 / (2.0 * total)
    radius = z_val * math.sqrt(p_hat * (1.0 - p_hat) / total + z2 / (4.0 * total * total))
    return (float(max(0.0, (center - radius) / denom)), float(min(1.0, (center + radius) / denom)))


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    """Return Benjamini-Hochberg FDR-adjusted q-values in input order."""
    p = np.asarray(list(p_values), dtype=np.float64)
    if p.size == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order] * p.size / np.arange(1, p.size + 1, dtype=np.float64)
    adjusted = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    q_values = np.empty(p.size, dtype=np.float64)
    q_values[order] = adjusted
    return q_values


def _empty_pair_summary(n_learners: int, min_shared: int) -> dict[str, int | float]:
    return {
        "n_learners": int(n_learners), "min_shared_learners": int(min_shared),
        "pairs_tested": 0, "pairs_global_lift_gt": 0, "pairs_co_lift_gt": 0,
        "pairs_fdr_sig_and_lift_gt": 0, "pairs_fdr_sig_any_lift": 0,
        "max_lift_global": float("nan"), "max_lift_co": float("nan"),
    }


def misconception_pair_lift(
    events: Iterable[Mapping[str, Any]], *,
    min_shared_learners: int = 10, lift_threshold: float = 1.5, fdr_alpha: float = 0.05,
    excluded_labels: tuple[str, ...] = ("careless", "unclassified"),
    topic_map: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Compute global vs co-attempted misconception pair lift with BH-FDR.

    Keeps pairs held by at least ``min_shared_learners`` learners on first-attempt
    answers outside ``excluded_labels``. Co-attempted denominators count learners
    with at least one effortful first-attempt answer in both topics.
    """
    tmap = MISCONCEPTION_TO_TOPIC if topic_map is None else topic_map
    held: dict[str, set[str]] = defaultdict(set)
    topics: dict[str, set[str]] = defaultdict(set)

    for event in events:
        if event.get("type") != "answer":
            continue
        props = event.get("props") or {}
        uid = str(event.get("uid", ""))
        if props.get("attempt") != 1 or not uid:
            continue
        if props.get("effortful") and props.get("concept"):
            topics[uid].add(str(props["concept"]))
        label = props.get("misconception")
        if label and str(label) not in excluded_labels:
            held[uid].add(str(label))

    n_learners = len(topics)
    if n_learners == 0 or not held:
        return pd.DataFrame(columns=PAIR_LIFT_COLUMNS), _empty_pair_summary(n_learners, min_shared_learners)

    single = Counter(m for labels in held.values() for m in labels)
    pairs: Counter[tuple[str, str]] = Counter()
    for labels in held.values():
        ordered = sorted(labels)
        pairs.update((a, b) for i, a in enumerate(ordered) for b in ordered[i + 1 :])

    rows: list[tuple[Any, ...]] = []
    for (ma, mb), n_shared in sorted(pairs.items()):
        if n_shared < min_shared_learners:
            continue
        ta, tb = tmap.get(ma.split("_")[0]), tmap.get(mb.split("_")[0])
        if ta is None or tb is None:
            continue
        co_users = [u for u, seen in topics.items() if ta in seen and tb in seen]
        n_co = len(co_users)
        if n_co == 0:
            continue
        na_co = sum(ma in held[u] for u in co_users)
        nb_co = sum(mb in held[u] for u in co_users)
        nab_co = sum(ma in held[u] and mb in held[u] for u in co_users)
        lift_global = (n_shared / n_learners) / ((single[ma] / n_learners) * (single[mb] / n_learners))
        lift_co = (nab_co / n_co) / ((na_co / n_co) * (nb_co / n_co)) if na_co and nb_co else 0.0
        table = [[nab_co, na_co - nab_co], [nb_co - nab_co, n_co - na_co - nb_co + nab_co]]
        _, p_val = stats.fisher_exact(table, alternative="greater")
        rows.append((
            ma, mb, int(n_shared), int(nab_co), int(n_co), bool(ta == tb),
            float(lift_global), float(lift_co), float(p_val), 0.0,
            float(nab_co / na_co) if na_co else 0.0, float(nab_co / nb_co) if nb_co else 0.0,
        ))

    if not rows:
        return pd.DataFrame(columns=PAIR_LIFT_COLUMNS), _empty_pair_summary(n_learners, min_shared_learners)

    df = pd.DataFrame(rows, columns=PAIR_LIFT_COLUMNS)
    df["q_bh"] = benjamini_hochberg(df["p_value"])
    df = df.sort_values(["p_value", "misconception_a", "misconception_b"]).reset_index(drop=True)
    summary: dict[str, int | float] = {
        "n_learners": int(n_learners), "min_shared_learners": int(min_shared_learners),
        "pairs_tested": int(len(df)),
        "pairs_global_lift_gt": int((df["lift_global"] > lift_threshold).sum()),
        "pairs_co_lift_gt": int((df["lift_co"] > lift_threshold).sum()),
        "pairs_fdr_sig_and_lift_gt": int(((df["lift_co"] > lift_threshold) & (df["q_bh"] < fdr_alpha)).sum()),
        "pairs_fdr_sig_any_lift": int((df["q_bh"] < fdr_alpha).sum()),
        "max_lift_global": float(df["lift_global"].max()),
        "max_lift_co": float(df["lift_co"].max()),
    }
    return df, summary


def _norm_step(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none"):
        return ""
    try:
        num = float(text)
        return str(int(num)) if num.is_integer() else text
    except ValueError:
        return text


def deduplicate_gold_set(gold_df: pd.DataFrame) -> tuple[pd.DataFrame, list[list[str]]]:
    """Drop duplicate (problem, steps) rows and return duplicate ID groups."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    keys = [(str(p).strip(), str(s).strip()) for p, s in zip(gold_df["problem"], gold_df["steps"])]
    for row_id, key in zip(gold_df["id"], keys):
        groups[key].append(str(row_id).strip())
    seen: set[tuple[str, str]] = set()
    keep = [not (k in seen or seen.add(k)) for k in keys]
    return gold_df.loc[keep].reset_index(drop=True), [ids for ids in groups.values() if len(ids) > 1]


def _as_str_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def summarize_gold_set(gold_df: pd.DataFrame) -> dict[str, Any]:
    """Deduplicate the saved gold-set checker CSV and tally accuracy metrics."""
    unique_df, dup_groups = deduplicate_gold_set(gold_df)
    err_true, err_pred = _as_str_series(unique_df["error_type"]), _as_str_series(unique_df["checker_error"])
    step_true, step_pred = unique_df["broken_step"].map(_norm_step), unique_df["checker_broken_step"].map(_norm_step)
    is_valid = err_true == "none"
    is_flawed = ~is_valid
    located, named = is_flawed & (step_true == step_pred), is_flawed & (err_true == err_pred)
    valid_cleared = is_valid & (err_pred == "none") & (step_pred == "")
    missed_df = unique_df.loc[is_flawed & ~named]
    named_counts = Counter(err_true.loc[named])
    n_flawed, n_valid = int(is_flawed.sum()), int(is_valid.sum())
    return {
        "raw_rows": int(len(gold_df)), "unique_rows": int(len(unique_df)),
        "duplicate_rows": int(len(gold_df) - len(unique_df)), "duplicate_groups": dup_groups,
        "flawed_rows": n_flawed, "valid_rows": n_valid,
        "flawed_located": int(located.sum()), "flawed_named": int(named.sum()),
        "flawed_missed": int(len(missed_df)), "valid_cleared": int(valid_cleared.sum()),
        "all_named": int(named.sum() + valid_cleared.sum()),
        "named_careless_count": int(named_counts.get("careless", 0)),
        "named_misconception_count": int(named.sum() - named_counts.get("careless", 0)),
        "flawed_located_rate": float(located.sum() / n_flawed) if n_flawed else float("nan"),
        "flawed_named_rate": float(named.sum() / n_flawed) if n_flawed else float("nan"),
        "valid_cleared_rate": float(valid_cleared.sum() / n_valid) if n_valid else float("nan"),
        "miss_ids": [str(x).strip() for x in missed_df["id"].tolist()],
        "misses": missed_df[["id", "set", "problem", "error_type", "checker_error"]].to_dict("records"),
        "named_by_error_type": dict(sorted(named_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def anchored_ndcg_at_k(relevances: Iterable[float], k: int = 3, max_rel: float = 3.0) -> float:
    """Compute NDCG@k normalized against k ideal slots at max_rel (prevents 1-item inflation)."""
    vals = [float(r) for r in list(relevances)[:k]]
    if k <= 0 or max_rel <= 0.0:
        return 0.0
    dcg = sum((2.0 ** r - 1.0) / math.log2(i + 2.0) for i, r in enumerate(vals))
    idcg = sum((2.0 ** max_rel - 1.0) / math.log2(i + 2.0) for i in range(k))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def cluster_rct_power_t(
    clusters_per_arm: int,
    cluster_size: int,
    effect: float,
    sigma: float,
    icc: float,
    alpha: float = 0.05,
) -> float:
    """Two-arm cluster-RCT power using exact noncentral t with df = 2 * (c - 1)."""
    if clusters_per_arm < 2 or cluster_size < 1 or sigma <= 0.0:
        return 0.0
    deff = 1.0 + (cluster_size - 1.0) * icc
    se = sigma * math.sqrt(2.0 * deff / (clusters_per_arm * cluster_size))
    df = 2 * (clusters_per_arm - 1)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    ncp = abs(effect) / se
    return float(stats.nct.sf(t_crit, df, ncp) + stats.nct.cdf(-t_crit, df, ncp))
