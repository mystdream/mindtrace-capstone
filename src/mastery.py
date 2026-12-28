"""Mastery model helpers: fitted EM-BKT, online 1PL Rasch, CV, same-item AUC."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold


def _sigmoid(x: np.ndarray, bound: float = 15.0) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -bound, bound)))


def _as_row(value: float | np.ndarray, length: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    return np.full(length, float(arr), dtype=np.float64) if arr.ndim == 0 else arr


def _group_steps(codes: np.ndarray) -> np.ndarray:
    if len(codes) == 0:
        return np.empty(0, dtype=np.int32)
    order = np.argsort(codes, kind="mergesort")
    starts = np.flatnonzero(np.r_[True, codes[order][1:] != codes[order][:-1]])
    steps = np.empty(len(codes), dtype=np.int32)
    steps[order] = np.arange(len(codes), dtype=np.int32) - np.repeat(starts, np.diff(np.r_[starts, len(codes)]))
    return steps


def _step_splits(step: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(step, kind="mergesort")
    step_s = step[order]
    return order, np.searchsorted(step_s, np.arange(int(step_s[-1]) + 2))


def prepare_sequences(
    df: pd.DataFrame, *, user_col: str = "sid", item_col: str = "item_id",
    skill_col: str = "skill", time_col: str = "ts_sec",
    order_col: str | None = "orig_order", target_col: str = "y",
    drill_col: str | None = None,
) -> dict[str, Any]:
    """Sort interaction rows chronologically per learner and encode dense IDs."""
    u_raw, ts_raw = df[user_col].to_numpy(), df[time_col].to_numpy(dtype=np.float64)
    ord_raw = df[order_col].to_numpy(dtype=np.int64) if order_col and order_col in df.columns else np.arange(len(df), dtype=np.int64)
    sort_idx = np.lexsort((ord_raw, ts_raw, u_raw))
    n = len(sort_idx)
    user, u_uniq = pd.factorize(u_raw[sort_idx], sort=True)
    item, i_uniq = pd.factorize(df[item_col].to_numpy()[sort_idx], sort=True)
    skill, sk_uniq = pd.factorize(df[skill_col].to_numpy(dtype=str)[sort_idx], sort=True)
    user, item, skill = user.astype(np.int32), item.astype(np.int32), skill.astype(np.int32)
    y = df[target_col].to_numpy(dtype=np.int8)[sort_idx]
    is_drill = df[drill_col].to_numpy(dtype=bool)[sort_idx] if drill_col and drill_col in df.columns else np.ones(n, dtype=bool)
    n_skills = len(sk_uniq)
    user_skill = pd.factorize(user.astype(np.int64) * max(1, n_skills) + skill, sort=False)[0].astype(np.int32)
    return {
        "n": int(n), "n_users": int(len(u_uniq)), "n_items": int(len(i_uniq)),
        "n_skills": int(n_skills), "n_user_skills": int(user_skill.max()) + 1 if n else 0,
        "user": user, "item": item, "skill": skill, "user_skill": user_skill,
        "step": _group_steps(user), "us_step": _group_steps(user_skill),
        "y": y, "is_drill": is_drill, "sort_idx": sort_idx,
    }


def replay_bkt(
    user_skill: np.ndarray, us_step: np.ndarray, y: np.ndarray, is_drill: np.ndarray,
    p_init: float | np.ndarray, p_learn: float | np.ndarray,
    p_slip: float | np.ndarray, p_guess: float | np.ndarray, n_user_skills: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Replay causal BKT step by step and return (p_correct, p_mastery_after)."""
    n = len(y)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    order, splits = _step_splits(us_step)
    l0_s, pt_s = _as_row(p_init, n)[order], _as_row(p_learn, n)[order]
    ps_s, pg_s = _as_row(p_slip, n)[order], _as_row(p_guess, n)[order]
    us_s, y_s, dr_s = user_skill[order], y[order] == 1, is_drill[order]
    state = np.empty(n_user_skills, dtype=np.float64)
    pred_s, post_s = np.empty(n), np.empty(n)
    for t in range(len(splits) - 1):
        lo, hi = splits[t], splits[t + 1]
        keys = us_s[lo:hi]
        prior = l0_s[lo:hi] if t == 0 else state[keys]
        slip, guess, learn = ps_s[lo:hi], pg_s[lo:hi], pt_s[lo:hi]
        prob = prior * (1.0 - slip) + (1.0 - prior) * guess
        pred_s[lo:hi] = np.clip(prob, 1e-6, 1.0 - 1e-6)
        post = np.where(y_s[lo:hi], (prior * (1.0 - slip)) / np.maximum(prob, 1e-12), (prior * slip) / np.maximum(1.0 - prob, 1e-12))
        post = np.clip(post, 1e-6, 1.0 - 1e-6)
        state[keys] = post_s[lo:hi] = np.clip(np.where(dr_s[lo:hi], post + (1.0 - post) * learn, post), 1e-6, 1.0 - 1e-6)
    pred, post_out = np.empty(n), np.empty(n)
    pred[order], post_out[order] = pred_s, post_s
    return pred, post_out


def fit_em_bkt(
    user: np.ndarray, skill: np.ndarray, y: np.ndarray, n_skills: int, *,
    n_iter: int = 10, max_len: int = 40, min_skill_seqs: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-skill BKT via Baum-Welch EM with pooled fallback for thin skills."""
    us_key = user.astype(np.int64) * n_skills + skill
    order = np.argsort(us_key, kind="mergesort")
    ks, ys, sks = us_key[order], y[order], skill[order]
    if len(ks) == 0:
        return (
            np.full(n_skills, 0.50),
            np.full(n_skills, 0.12),
            np.full(n_skills, 0.12),
            np.full(n_skills, 0.22),
        )
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    ends = np.r_[starts[1:], len(ks)]
    seq_sk = sks[starts]
    sk_cnt = np.bincount(seq_sk, minlength=n_skills)
    bsum = lambda w: np.bincount(seq_sk, weights=w, minlength=n_skills)

    seqs = [ys[a : min(b, a + max_len)] for a, b in zip(starts, ends)]
    n_seq, max_t = len(seqs), max(len(s) for s in seqs)
    y_mat, mask = np.zeros((n_seq, max_t), dtype=np.int8), np.zeros((n_seq, max_t), dtype=bool)
    for idx, seq in enumerate(seqs):
        y_mat[idx, : len(seq)], mask[idx, : len(seq)] = seq, True

    g0_init = float(np.clip(y_mat[:, 0].mean(), 0.10, 0.85))
    ok_sk = sk_cnt >= min_skill_seqs
    l0 = np.where(ok_sk, np.clip(bsum(y_mat[:, 0].astype(float)) / np.maximum(sk_cnt, 1), 0.10, 0.85), g0_init)
    pt, ps, pg = np.full(n_skills, 0.12), np.full(n_skills, 0.12), np.full(n_skills, 0.22)
    y1 = y_mat == 1
    y0m, y1m = (~y1) & mask, y1 & mask
    a0, a1, scale = np.empty((n_seq, max_t)), np.empty((n_seq, max_t)), np.empty((n_seq, max_t))
    b0, b1 = np.empty((n_seq, max_t)), np.empty((n_seq, max_t))

    for _ in range(n_iter):
        l0_r, pt_r = l0[seq_sk], pt[seq_sk]
        ps_r, pg_r = ps[seq_sk][:, None], pg[seq_sk][:, None]
        e0, e1 = np.where(y1, pg_r, 1.0 - pg_r), np.where(y1, 1.0 - ps_r, ps_r)
        f0, f1 = (1.0 - l0_r) * e0[:, 0], l0_r * e1[:, 0]
        sc = np.maximum(f0 + f1, 1e-300)
        a0[:, 0], a1[:, 0], scale[:, 0] = f0 / sc, f1 / sc, sc
        for t in range(1, max_t):
            mt = mask[:, t]
            f0 = a0[:, t - 1] * (1.0 - pt_r) * e0[:, t]
            f1 = (a0[:, t - 1] * pt_r + a1[:, t - 1]) * e1[:, t]
            sc = np.maximum(f0 + f1, 1e-300)
            a0[:, t], a1[:, t], scale[:, t] = np.where(mt, f0 / sc, 0.0), np.where(mt, f1 / sc, 0.0), np.where(mt, sc, 1.0)
        b0[:, -1] = b1[:, -1] = mask[:, -1].astype(float)
        for t in range(max_t - 2, -1, -1):
            mt, is_last, inv_c = mask[:, t], mask[:, t] & (~mask[:, t + 1]), 1.0 / scale[:, t + 1]
            nb0 = ((1.0 - pt_r) * e0[:, t + 1] * b0[:, t + 1] + pt_r * e1[:, t + 1] * b1[:, t + 1]) * inv_c
            nb1 = e1[:, t + 1] * b1[:, t + 1] * inv_c
            b0[:, t], b1[:, t] = np.where(is_last, 1.0, np.where(mt, nb0, 0.0)), np.where(is_last, 1.0, np.where(mt, nb1, 0.0))
        g0, g1 = a0 * b0, a1 * b1
        gn = np.maximum(g0 + g1, 1e-300)
        g0, g1 = np.where(mask, g0 / gn, 0.0), np.where(mask, g1 / gn, 0.0)
        if max_t > 1:
            mp = mask[:, 1:]
            xi = np.where(mp, a0[:, :-1] * pt_r[:, None] * e1[:, 1:] * b1[:, 1:] / scale[:, 1:], 0.0).sum(1)
            pt = np.where(ok_sk, np.clip(bsum(xi) / np.maximum(bsum(np.where(mp, g0[:, :-1], 0.0).sum(1)), 1e-9), 0.01, 0.40), 0.12)
        l0 = np.where(ok_sk, np.clip(bsum(g1[:, 0]) / np.maximum(sk_cnt, 1), 0.05, 0.90), g0_init)
        ps = np.where(ok_sk, np.clip(bsum(np.where(y0m, g1, 0.0).sum(1)) / np.maximum(bsum(g1.sum(1)), 1e-9), 0.02, 0.30), 0.12)
        pg = np.where(ok_sk, np.clip(bsum(np.where(y1m, g0, 0.0).sum(1)) / np.maximum(bsum(g0.sum(1)), 1e-9), 0.05, 0.40), 0.22)
    return l0, pt, ps, pg


def fit_rasch_1pl(
    user: np.ndarray, item: np.ndarray, y: np.ndarray, n_users: int, n_items: int, *,
    c_reg: float = 1.0, dtype: Any = np.float32, tol: float = 1e-4, max_iter: int = 200,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit L2-regularized 1PL Rasch via sparse logistic regression."""
    n = len(y)
    indptr = np.arange(0, 2 * n + 1, 2, dtype=np.int32)
    indices = np.empty(2 * n, dtype=np.int32)
    indices[0::2], indices[1::2] = user, n_users + item
    data = np.empty(2 * n, dtype=dtype)
    data[0::2], data[1::2] = 1.0, -1.0
    design = sparse.csr_matrix((data, indices, indptr), shape=(n, n_users + n_items))
    model = LogisticRegression(C=c_reg, solver="lbfgs", tol=tol, max_iter=max_iter).fit(design, y)
    coef = model.coef_.ravel()
    return float(model.intercept_[0]), coef[:n_users].astype(float), coef[n_users:].astype(float)


def online_rasch_predict(
    user: np.ndarray, step: np.ndarray, item_offset: np.ndarray, y: np.ndarray,
    n_users: int, *, lr: float = 0.45, decay: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict causally with online SGD updates to each learner's ability theta."""
    n = len(y)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    order, splits = _step_splits(step)
    u_s, b_s, y_s = user[order], item_offset[order], y[order].astype(float)
    theta, pred_s, post_s = np.zeros(n_users), np.empty(n), np.empty(n)
    for t in range(len(splits) - 1):
        lo, hi = splits[t], splits[t + 1]
        ut = u_s[lo:hi]
        tu = theta[ut]
        prob = _sigmoid(tu - b_s[lo:hi])
        pred_s[lo:hi] = prob
        theta[ut] = post_s[lo:hi] = tu + (lr / (1.0 + decay * (t + 1))) * (y_s[lo:hi] - prob)
    pred, post_out = np.empty(n), np.empty(n)
    pred[order], post_out[order] = pred_s, post_s
    return pred, post_out


def within_fold_item_auc(
    fold: np.ndarray, item: np.ndarray, user: np.ndarray, y: np.ndarray, score: np.ndarray, *,
    min_pos: int = 5, min_n: int = 20, n_splits: int = 5,
) -> dict[str, Any]:
    """Compute same-question within-(fold, item) AUC via rank Mann-Whitney U."""
    frame = pd.DataFrame({"f": fold, "i": item, "u": user, "y": y, "s": score})
    tot_u = row_sum = 0.0
    tot_pairs = tot_rows = same_user_pairs = 0
    aucs: list[float] = []
    item_pairs: dict[int, int] = {}
    users_kept: set[int] = set()
    fold_u, fold_p = np.zeros(n_splits), np.zeros(n_splits, dtype=np.int64)
    for (fv, iv), grp in frame.groupby(["f", "i"], sort=False):
        n, yv = len(grp), grp["y"].to_numpy()
        n1 = int(yv.sum())
        if n < min_n or n1 < min_pos or (n - n1) < min_pos:
            continue
        u_stat = float(rankdata(grp["s"].to_numpy(), method="average")[yv == 1].sum() - n1 * (n1 + 1) / 2.0)
        pairs = n1 * (n - n1)
        tot_u += u_stat; tot_pairs += pairs; row_sum += (u_stat / pairs) * n; tot_rows += n
        aucs.append(u_stat / pairs)
        item_pairs[int(iv)] = item_pairs.get(int(iv), 0) + pairs
        users_kept.update(int(x) for x in grp["u"].to_numpy())
        fold_u[int(fv)] += u_stat; fold_p[int(fv)] += pairs
        if grp["u"].nunique() < n:
            for _, sg in grp.groupby("u", sort=False):
                if len(sg) > 1:
                    s1 = int(sg["y"].sum())
                    same_user_pairs += s1 * (len(sg) - s1)
    auc_arr = np.asarray(aucs, dtype=float)
    top50 = sum(sorted(item_pairs.values(), reverse=True)[:50])
    nan = float("nan")
    return {
        "strata": len(aucs), "items": len(item_pairs), "students": len(users_kept),
        "rows": tot_rows, "row_share": tot_rows / len(y) if len(y) else nan, "pairs": int(tot_pairs),
        "same_student_pair_share": same_user_pairs / tot_pairs if tot_pairs else nan,
        "top50_item_pair_share": top50 / tot_pairs if tot_pairs else nan,
        "pair_weighted_auc": tot_u / tot_pairs if tot_pairs else nan,
        "row_weighted_auc": row_sum / tot_rows if tot_rows else nan,
        "macro_auc": float(auc_arr.mean()) if auc_arr.size else nan,
        "share_strata_gt_0_5": float((auc_arr > 0.5).mean()) if auc_arr.size else nan,
        "fold_pair_weighted_aucs": [float(fold_u[k] / fold_p[k]) if fold_p[k] else nan for k in range(n_splits)],
    }


def evaluate_mastery_cv(
    df: pd.DataFrame, *, n_splits: int = 5, run_em_bkt: bool = True, em_iter: int = 10,
    em_max_len: int = 40, c_reg: float = 1.0, bkt_guess: float = 0.25,
    within_item: bool = True, min_pos: int = 5, min_n: int = 20,
    return_oof: bool = False, **prep_kwargs: Any,
) -> dict[str, Any]:
    """Run learner-disjoint GroupKFold CV comparing fitted EM-BKT and online Rasch."""
    arr = prepare_sequences(df, **prep_kwargs)
    u, it, sk, us = arr["user"], arr["item"], arr["skill"], arr["user_skill"]
    st, ust, y, dr = arr["step"], arr["us_step"], arr["y"], arr["is_drill"]
    n, nu, ni, nsk, n_us = arr["n"], arr["n_users"], arr["n_items"], arr["n_skills"], arr["n_user_skills"]
    fold, oof_rasch, oof_b, oof_ab = np.empty(n, dtype=np.int32), np.empty(n), np.empty(n), np.empty(n)
    oof_em = np.empty(n) if run_em_bkt else None
    p_const, _ = replay_bkt(us, ust, y, dr, 0.30, 0.12, 0.10, bkt_guess, n_us)

    for fi, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(u, y, u)):
        if set(u[tr].tolist()) & set(u[te].tolist()):
            raise RuntimeError(f"Learner overlap detected in fold {fi}")
        if not bool((pd.Series(st[te]).groupby(u[te]).min() == 0).all()) or not bool((pd.Series(ust[te]).groupby(us[te]).min() == 0).all()):
            raise RuntimeError(f"Held-out learner sequence does not start at 0 in fold {fi}")
        intercept, _, diff = fit_rasch_1pl(u[tr], it[tr], y[tr], nu, ni, c_reg=c_reg)
        b_te = diff[it[te]] - intercept
        oof_rasch[te], _ = online_rasch_predict(u[te], st[te], b_te, y[te], nu)
        oof_b[te] = _sigmoid(-b_te)
        oof_ab[te], _ = online_rasch_predict(u[te], st[te], np.zeros(len(te)), y[te], nu)
        if oof_em is not None:
            l0, pt, ps, pg = fit_em_bkt(u[tr], sk[tr], y[tr], nsk, n_iter=em_iter, max_len=em_max_len)
            oof_em[te], _ = replay_bkt(us[te], ust[te], y[te], dr[te], l0[sk[te]], pt[sk[te]], ps[sk[te]], pg[sk[te]], n_us)
        fold[te] = fi

    summ = lambda p: {"auc": float(roc_auc_score(y, p)), "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), "fold_aucs": [float(roc_auc_score(y[fold == k], p[fold == k])) for k in range(n_splits)]}
    res: dict[str, Any] = {
        "n_rows": n, "n_users": nu, "n_items": ni, "n_skills": nsk,
        "base_rate": float(y.mean()) if n else float("nan"), "n_splits": int(n_splits),
        "bkt_const": summ(p_const), "rasch_difficulty_only": summ(oof_b),
        "ability_only": summ(oof_ab), "rasch_1pl": summ(oof_rasch),
    }
    if oof_em is not None:
        res["em_bkt"] = summ(oof_em)
    if within_item:
        res["within_item"] = {k: within_fold_item_auc(fold, it, u, y, s, min_pos=min_pos, min_n=min_n, n_splits=n_splits) for k, s in [("rasch_1pl", oof_rasch), ("ability_only", oof_ab), ("rasch_difficulty_only", oof_b)]}
    if return_oof:
        res["oof"] = {"fold": fold, "y": y, "rasch_1pl": oof_rasch, "ability_only": oof_ab, "rasch_difficulty_only": oof_b, "bkt_const": p_const, "em_bkt": oof_em}
        res["prepared"] = arr
    return res
