"""Data loaders and canonical labels for the MindTrace capstone repository.

Public-record loaders prefer optional files placed under ``data/raw/`` and fall
back to shipped summaries under ``data/aggregates/``, printing one line with a
relative path only. ``pyarrow`` is imported lazily only when reading parquet.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

TOPIC_LABELS: dict[str, str] = {
    "m_int": "Integers",
    "m_frac": "Fractions",
    "m_expr": "Expressions",
    "m_lineq": "Linear equations",
    "s_motion": "Motion",
    "s_force": "Force & laws of motion",
    "s_matter": "Particle model",
    "s_atom": "Atoms",
}

TOPIC_ORDER: tuple[str, ...] = tuple(TOPIC_LABELS.keys())
MATH_TOPICS: tuple[str, ...] = ("m_int", "m_frac", "m_expr", "m_lineq")
SCIENCE_TOPICS: tuple[str, ...] = ("s_motion", "s_force", "s_matter", "s_atom")
LEVEL_ORDER: tuple[str, ...] = ("easy", "medium", "hard")

RAW_FILENAMES: dict[str, str] = {
    "a17_effortful": "assistments2017_effortful.parquet",
    "a17_rt_hints": "assistments2017_rt_and_hints.parquet",
    "mrbench": "mrbench_tutor_turns.csv",
}


def find_repo_root(start: str | Path | None = None) -> Path:
    """Return the repository root containing ``data/`` and ``src/``."""
    if start is None:
        return REPO_ROOT
    cur = Path(start).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / "data").is_dir() and (candidate / "src").is_dir():
            return candidate
    raise FileNotFoundError(f"Could not locate repository root (data/ and src/) from {start}")


def _resolve_root(repo_root: str | Path | None) -> Path:
    return REPO_ROOT if repo_root is None else Path(repo_root)


def _announce(message: str, quiet: bool) -> None:
    if not quiet:
        print(message)


def _read_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a parquet file with pyarrow imported lazily inside this function."""
    import pyarrow  # noqa: F401

    return pd.read_parquet(path, engine="pyarrow", columns=columns)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def has_raw_file(filename: str, repo_root: str | Path | None = None) -> bool:
    """Return True when ``data/raw/<filename>`` exists as a file."""
    return (_resolve_root(repo_root) / "data" / "raw" / filename).is_file()


def load_metrics_summary(repo_root: str | Path | None = None) -> pd.DataFrame:
    """Load ``results/metrics_summary.csv`` with numeric ``value_raw``."""
    path = _resolve_root(repo_root) / "results" / "metrics_summary.csv"
    df = pd.read_csv(path)
    df["value_raw"] = df["value_raw"].astype(float)
    return df


def load_gold_set(repo_root: str | Path | None = None) -> pd.DataFrame:
    """Load the saved 75-row gold-set checker results CSV (dedupe in code)."""
    path = _resolve_root(repo_root) / "data" / "sample" / "gold_set_results.csv"
    return pd.read_csv(path)


def load_priors(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Load ``data/sample/priors.json`` (Motion prior is a math-rate proxy)."""
    path = _resolve_root(repo_root) / "data" / "sample" / "priors.json"
    return _read_json(path)


def load_synthetic_events(repo_root: str | Path | None = None) -> list[dict[str, Any]]:
    """Load simulated learner events from ``data/sample/synthetic_events.jsonl.gz``."""
    path = _resolve_root(repo_root) / "data" / "sample" / "synthetic_events.jsonl.gz"
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                events.append(json.loads(text))
    return events


def load_synthetic_ground_truth(repo_root: str | Path | None = None) -> pd.DataFrame:
    """Load ``data/sample/synthetic_ground_truth.csv``."""
    path = _resolve_root(repo_root) / "data" / "sample" / "synthetic_ground_truth.csv"
    return pd.read_csv(path)


def load_bank_metadata(
    repo_root: str | Path | None = None, *, quiet: bool = False
) -> pd.DataFrame:
    """Load the text-free frozen bank metadata CSV (24 Dec snapshot)."""
    rel = "data/aggregates/bank_metadata_24dec.csv"
    _announce(f"Using saved aggregate: {rel}", quiet)
    return pd.read_csv(_resolve_root(repo_root) / rel)


def load_site_log_summary(
    repo_root: str | Path | None = None, *, quiet: bool = False
) -> dict[str, Any]:
    """Load the ID-free site log summary JSON (24 Dec snapshot)."""
    rel = "data/aggregates/site_log_summary_24dec.json"
    _announce(f"Using saved aggregate: {rel}", quiet)
    return _read_json(_resolve_root(repo_root) / rel)


def load_video_topic_counts(
    repo_root: str | Path | None = None, *, quiet: bool = False
) -> pd.DataFrame:
    """Load candidate video counts by topic (no titles, IDs, or URLs)."""
    rel = "data/aggregates/video_topic_counts.csv"
    _announce(f"Using saved aggregate: {rel}", quiet)
    return pd.read_csv(_resolve_root(repo_root) / rel)


def load_assistments_effortful(
    repo_root: str | Path | None = None,
    *,
    columns: list[str] | None = None,
    quiet: bool = False,
) -> tuple[pd.DataFrame | dict[str, Any], str]:
    """Load raw ASSISTments 2017 effortful parquet if present, else JSON summary."""
    root = _resolve_root(repo_root)
    raw_name = RAW_FILENAMES["a17_effortful"]
    raw_rel = f"data/raw/{raw_name}"
    raw_path = root / raw_rel
    if raw_path.is_file():
        _announce(f"Using raw file: {raw_rel}", quiet)
        return _read_parquet(raw_path, columns=columns), "raw"
    agg_rel = "data/aggregates/assistments2017_summary.json"
    _announce(
        f"Using saved aggregate: {agg_rel} (place {raw_name} in data/raw/ to recompute)",
        quiet,
    )
    return _read_json(root / agg_rel), "aggregate"


def load_assistments_rt_hints(
    repo_root: str | Path | None = None,
    *,
    columns: list[str] | None = None,
    quiet: bool = False,
) -> tuple[pd.DataFrame | dict[str, Any], str]:
    """Load raw ASSISTments 2017 RT-and-hints parquet if present, else JSON summary."""
    root = _resolve_root(repo_root)
    raw_name = RAW_FILENAMES["a17_rt_hints"]
    raw_rel = f"data/raw/{raw_name}"
    raw_path = root / raw_rel
    if raw_path.is_file():
        _announce(f"Using raw file: {raw_rel}", quiet)
        return _read_parquet(raw_path, columns=columns), "raw"
    agg_rel = "data/aggregates/assistments2017_summary.json"
    _announce(
        f"Using saved aggregate: {agg_rel} (place {raw_name} in data/raw/ to recompute)",
        quiet,
    )
    return _read_json(root / agg_rel), "aggregate"


def load_mrbench(
    repo_root: str | Path | None = None, *, quiet: bool = False
) -> tuple[pd.DataFrame, str]:
    """Load raw MRBench tutor turns CSV if present, else shipped V2 counts CSV."""
    root = _resolve_root(repo_root)
    raw_name = RAW_FILENAMES["mrbench"]
    raw_rel = f"data/raw/{raw_name}"
    raw_path = root / raw_rel
    if raw_path.is_file():
        _announce(f"Using raw file: {raw_rel}", quiet)
        return pd.read_csv(raw_path), "raw"
    agg_rel = "data/aggregates/mrbench_v2_counts.csv"
    _announce(
        f"Using saved aggregate: {agg_rel} (place {raw_name} in data/raw/ to recompute)",
        quiet,
    )
    return pd.read_csv(root / agg_rel), "aggregate"
