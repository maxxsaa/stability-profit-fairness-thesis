"""Save and load fitted models and per-loan score files between pipeline steps."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config

SCORES_DIR = config.ANALYSIS_DIR / "scores"
MODELS_DIR = config.ANALYSIS_DIR / "models"


def scores_path(model: str, window: str) -> Path:
    return SCORES_DIR / f"{model}__{window}.parquet"


def model_path(model: str, tag: str = "train_only") -> Path:
    return MODELS_DIR / f"{model}__{tag}.joblib"


def borrower_columns(part: pd.DataFrame, *, id_prefix: str = "row") -> dict:
    """Borrower descriptors aligned to `part` rows, for score files.

    Username (cluster id), age, country, new-customer flag, and loan date.
    Blank usernames become unique ids so they are not treated as one borrower.
    """
    if config.USERNAME_COL not in part.columns:
        raise KeyError(f"Missing {config.USERNAME_COL} on the analysis frame")
    user = part[config.USERNAME_COL].astype("string")
    missing = user.isna() | user.str.strip().eq("")
    if bool(missing.any()):
        user = user.copy()
        for loc in np.flatnonzero(missing.to_numpy()):
            user.iloc[loc] = f"__missing_{id_prefix}_{loc}"
    age = pd.to_numeric(part[config.AGE_COL], errors="coerce").to_numpy()
    out = {"username": user.astype(str).to_numpy(), "age": age}
    if config.COUNTRY_COL in part.columns:
        out["country"] = part[config.COUNTRY_COL].astype(str).to_numpy()
    if config.NEW_CUSTOMER_COL in part.columns:
        out["new_customer"] = part[config.NEW_CUSTOMER_COL].astype(bool).to_numpy()
    if "LoanDate" in part.columns:
        out["loan_date"] = pd.to_datetime(part["LoanDate"], errors="coerce").to_numpy()
    if "Interest" in part.columns:
        out["interest"] = pd.to_numeric(part["Interest"], errors="coerce").to_numpy()
    return out


def save_scores(
    *,
    model: str,
    window: str,
    y_true,
    y_score,
    sensitive,
    amount,
    extra: dict | None = None,
) -> Path:
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "y_true": y_true,
            "y_score": y_score,
            "sensitive": sensitive,
            "amount": amount,
        }
    )
    if extra:
        for k, v in extra.items():
            frame[k] = v
    path = scores_path(model, window)
    frame.to_parquet(path, index=False)
    return path


def load_scores(model: str, window: str) -> pd.DataFrame:
    path = scores_path(model, window)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing scores at {path}. Run scripts/run_baseline_frontier.py first."
        )
    return pd.read_parquet(path)


def list_score_keys() -> list[tuple[str, str]]:
    """Return (model_tag, window) keys.

    Files are named ``{model_tag}__{window}.parquet`` where window has no ``__``.
    model_tag may itself contain ``__`` (e.g. ``xgboost__adapt_oot_only``).
    """
    if not SCORES_DIR.exists():
        return []
    keys = []
    for p in sorted(SCORES_DIR.glob("*.parquet")):
        stem = p.stem
        if "__" not in stem:
            continue
        model_tag, window = stem.rsplit("__", 1)
        keys.append((model_tag, window))
    return keys


def save_model(model_obj, model_name: str, tag: str = "train_only") -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = model_path(model_name, tag)
    joblib.dump(model_obj, path)
    return path


def load_model(model_name: str, tag: str = "train_only"):
    path = model_path(model_name, tag)
    if not path.exists():
        raise FileNotFoundError(f"Missing model at {path}")
    return joblib.load(path)
