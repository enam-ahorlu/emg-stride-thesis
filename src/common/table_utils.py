"""
src/common/table_utils.py

Small table helpers shared by the data, training and reporting scripts.
"""
from __future__ import annotations

from typing import List, Optional

import pandas as pd


def pick_first_existing_column(
    df: pd.DataFrame,
    candidates: List[str],
    what: str,
    required: bool = True
) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(
            f"Could not find a {what} column. Tried: {candidates}. "
            f"Available columns: {list(df.columns)}"
        )
    return None


def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    return None
