from __future__ import annotations

import pandas as pd


def add_missingness_indicators(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    suffix: str = "__reported",
) -> tuple[pd.DataFrame, list[str]]:
    if not feature_cols:
        return df, feature_cols

    out = df.copy()
    indicator = out.loc[:, feature_cols].notna().astype(float)
    indicator.columns = [f"{col}{suffix}" for col in feature_cols]
    out = pd.concat([out, indicator], axis=1)
    return out, feature_cols + indicator.columns.tolist()
