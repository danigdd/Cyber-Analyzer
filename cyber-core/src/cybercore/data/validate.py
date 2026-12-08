import pandas as pd


def validate_binary_dataset(df: pd.DataFrame, *, target_col: str = "Target") -> bool:
    errors = []

    if target_col not in df.columns:
        errors.append(
            f"Missing target column: {target_col} is not inside the DataFrame"
        )

    # NOTE: Poner mas comprobaciones si vemos que es necesario

    if errors:
        raise ValueError("Dataset validation failed:\n" + "\n- ".join(errors))
        return False

    return True
