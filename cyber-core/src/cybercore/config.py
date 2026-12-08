from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parent.parent.parent

DATASET_PATH: Path = ROOT_DIR / "dataset"
DATASET_RAW_PATH: Path = DATASET_PATH / "raw"
DATASET_RAW_FILE_NAME: str = "cic-collection.parquet"
DATASET_RAW_FILE_PATH: Path = DATASET_RAW_PATH / DATASET_RAW_FILE_NAME
TARGET_COLUMN: str = "Target"
RANDOM_STATE: int = 1234
BATCH_SIZE: int = 100_000
TEST_SIZE: float = 0.20
