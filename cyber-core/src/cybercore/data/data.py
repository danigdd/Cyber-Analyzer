import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cybercore import config


def load_dataset(
    path: str | Path, *, random_reduce: bool = False, random_state: int | None = None
):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    suffix = path.suffix.lower()
    if random_reduce:

        if suffix == ".parquet":
            table = pq.ParquetFile(path)
        else:
            raise ValueError(f"Extension file {suffix} is not supported")

        if random_state == None:
            random_state = config.RANDOM_STATE
        rng = np.random.default_rng(random_state)
        selected = []

        for batch in table.iter_batches(batch_size=config.BATCH_SIZE):
            df = batch.to_pandas()

            mask = rng.random(len(df)) < (
                100_000 / table.metadata.num_rows
            )  # [0.02, 0.7, 0.23] => [True, False, False]

            selected.append(df.loc[mask])

        return pd.concat(selected, ignore_index=True)

    else:
        if suffix == ".parquet":
            return pd.read_parquet(path)
        else:
            raise ValueError(f"Extension file {suffix} is not supported")


def save_dataset(df: pd.DataFrame, path: str | Path, compression: str = "zstd") -> Path:

    path = Path(path)
    if path.suffix.lower() != ".parquet":
        raise ValueError("save_dataset currently writes Parquet files only")

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.stem}.writing{path.suffix}")

    try:
        df.to_parquet(temp_path, index=False, engine="pyarrow", compression=compression)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    return path
