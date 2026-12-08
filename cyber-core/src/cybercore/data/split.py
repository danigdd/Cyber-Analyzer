import pandas as pd
from sklearn.model_selection import train_test_split

from cybercore.config import RANDOM_STATE, TEST_SIZE


def create_split(
    df: pd.DataFrame,
    *,
    target_column: str = "Target",
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    stratify: bool = True,
):
    # NOTE: Añadir mas cosas si vemos que es necesario, de momento esta funcion se puede no usar
    strat = df[target_column] if stratify else None

    return train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=strat
    )
