import pandas as pd

from cybercore.config import TARGET_COLUMN


def add_binary_target(
    df: pd.DataFrame,
    *,
    source_col: str | None = None,
    target_col: str | None = None,
    drop_old: bool = True,
) -> pd.DataFrame:

    source_col = "Label" if source_col is None else source_col
    target_col = TARGET_COLUMN if target_col is None else target_col

    if source_col not in df.columns:
        raise ValueError(f"source label column not found: {source_col}")
    if source_col == target_col:
        raise ValueError("source_col and target_col must be different")

    df[target_col] = df[source_col] != "Benign"

    if drop_old:
        df = df.drop(columns=[source_col])

    return df
