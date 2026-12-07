from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATASET_CSV_FILENAME: str = "cic-collection.parquet"


@dataclass
class config:
    data_dir: Path = ROOT_DIR / "dataset"
    data_file: str = DATASET_CSV_FILENAME
    random_seed: int = 58


def load_dataset(
    filename: str = DATASET_CSV_FILENAME,
) -> pd.DataFrame:
    file_path = config.data_dir / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"[Error]: Dataset was not found at {file_path}. "
            + "\n"
            + f"Make sure that {filename} is inside {config.data_dir}"
        )

    if filename.endswith("parquet"):
        return pd.read_parquet(file_path)
    else:
        return pd.read_csv(file_path)
