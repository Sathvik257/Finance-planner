import os
from typing import Dict
import pandas as pd


def ensure_dir(path: str) -> None:
	os.makedirs(path, exist_ok=True)


def save_dataframe_csv(df: pd.DataFrame, path: str) -> None:
	ensure_dir(os.path.dirname(path) or ".")
	df.to_csv(path, index=False)


def load_dataframe_csv(path: str) -> pd.DataFrame:
	return pd.read_csv(path)


def get_project_paths() -> Dict[str, str]:
	base = os.getcwd()
	return {
		"data_raw": os.path.join(base, "data", "raw"),
		"data_processed": os.path.join(base, "data", "processed"),
		"models": os.path.join(base, "artifacts", "models"),
		"reports": os.path.join(base, "artifacts", "reports"),
	}
