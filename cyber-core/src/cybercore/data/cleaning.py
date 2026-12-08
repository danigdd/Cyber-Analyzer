import pandas as pd


def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    # NOTE: Molaria indicar de alguna forma cuantos eliminamos y tal.
    # En un futuro habría que modificar esto en caso de que decidamos que
    # un "duplicado" es otra cosa más allá de una copia exacta
    return df.drop_duplicates(keep="first").reset_index(drop=True)
