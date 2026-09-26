"""Load US Treasury constant-maturity yields downloaded from FRED.

FRED series DGS1, DGS2, ... are daily constant-maturity Treasury (CMT) yields in
percent. CMT yields are interpolated by the Treasury from on-the-run securities,
so they describe the curve well but are not prices you can trade directly.

Everything downstream works in basis points (1bp = 0.01%), because that is the
unit rates traders think in and the unit P&L is quoted in here.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

# FRED series id -> tenor label used everywhere else in the code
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

# Tenors used for the PCA. 20Y and 30Y are left out on purpose: the 30Y was not
# issued between 2002 and 2006, so it has a four-year hole in the data.
PCA_TENORS = ("1Y", "2Y", "3Y", "5Y", "7Y", "10Y")


def _read_one(path: Path) -> pd.DataFrame:
    # Older FRED files mark missing days with "."; newer ones leave the cell empty.
    df = pd.read_csv(path, na_values=[".", ""])
    date_col = df.columns[0]  # "DATE" or "observation_date" depending on vintage
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df.index.name = "date"
    return df.apply(pd.to_numeric, errors="coerce")


def load_fred(paths: str | Path | Iterable[str | Path]) -> pd.DataFrame:
    """Read one combined FRED CSV or several single-series CSVs.

    Returns yields in basis points, one column per tenor ("1Y", "2Y", ...).
    """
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
    """Keep the chosen tenors and only the days where every one of them is quoted."""
    tenors = list(tenors)
    missing = [t for t in tenors if t not in yields_bp.columns]
    if missing:
        raise ValueError(f"Missing tenors in data: {missing}")
    return yields_bp.loc[start:end, tenors].dropna()
