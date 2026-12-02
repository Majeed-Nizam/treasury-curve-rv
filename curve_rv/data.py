"""Load FRED constant-maturity Treasury yields (DGS1, DGS2, ...) and convert to bp.

CMT yields are interpolated from on-the-run bonds, so they describe the curve
well but aren't tradeable prices.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

# FRED series -> tenor label
SERIES = {
    "DGS3MO": "3M",
    "DGS1": "1Y",
    "DGS2": "2Y",
    "DGS3": "3Y",
    "DGS5": "5Y",
    "DGS7": "7Y",
    "DGS10": "10Y",
    "DGS20": "20Y",
    "DGS30": "30Y",
}

# 20Y and 30Y left out of the PCA, the 30Y wasn't issued 2002-2006
PCA_TENORS = ("1Y", "2Y", "3Y", "5Y", "7Y", "10Y")


def _read_one(path: Path) -> pd.DataFrame:
    # older FRED files use "." for missing days, newer ones leave it empty
    df = pd.read_csv(path, na_values=[".", ""])
    date_col = df.columns[0]  # "DATE" or "observation_date" depending on the file
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df.index.name = "date"
    return df.apply(pd.to_numeric, errors="coerce")


def load_fred(paths: str | Path | Iterable[str | Path]) -> pd.DataFrame:
    """One combined FRED CSV or several single-series ones -> yields in bp by tenor."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    frames = [_read_one(Path(p)) for p in paths]
    df = pd.concat(frames, axis=1)
    df = df.loc[:, ~df.columns.duplicated()]
    known = [c for c in df.columns if c in SERIES]
    if not known:
        raise ValueError(f"No FRED Treasury series found in columns {list(df.columns)}")
    df = df[known].rename(columns=SERIES)
    order = [t for t in SERIES.values() if t in df.columns]
    return df[order] * 100.0  # percent -> basis points


def curve_panel(yields_bp: pd.DataFrame, tenors: Iterable[str] = PCA_TENORS,
                start: str | None = "1990-01-01", end: str | None = None) -> pd.DataFrame:
    """Chosen tenors, only on days where all of them are quoted."""
    tenors = list(tenors)
    missing = [t for t in tenors if t not in yields_bp.columns]
    if missing:
        raise ValueError(f"Missing tenors in data: {missing}")
    return yields_bp.loc[start:end, tenors].dropna()
