"""Hierarchical context filtering for candidate-space reduction (Sec. 4.3).

Narrows the target-value pool by mapping table, dimension, and source system
before value-level feature engineering and re-ranking are applied.
"""

from typing import Any, Dict

import pandas as pd


def filter_candidates(targets_df: pd.DataFrame, scope: Dict[str, Any]) -> pd.DataFrame:
    """Return candidate target values for the selected mapping scope."""
    if targets_df is None or targets_df.empty:
        return pd.DataFrame()

    if scope.get("mapping_table_name"):
        filtered = targets_df[
            targets_df["mapping_table_name"] == scope["mapping_table_name"]
        ]
    elif scope.get("dimension"):
        filtered = targets_df[targets_df["dimension"] == scope["dimension"]]
    else:
        filtered = targets_df

    if filtered.empty:
        filtered = targets_df

    if scope.get("source_system_hint"):
        sys_filtered = filtered[
            filtered["source_system_hint"] == scope["source_system_hint"]
        ]
        if not sys_filtered.empty:
            filtered = sys_filtered

    return (
        filtered.sort_values("target_frequency", ascending=False)
        .drop_duplicates(subset=["candidate_target_value"], keep="first")
        .reset_index(drop=True)
    )
