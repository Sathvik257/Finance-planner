from __future__ import annotations
import os
from typing import List, Tuple
import pandas as pd
from src.utils.io import ensure_dir, load_dataframe_csv, save_dataframe_csv, get_project_paths


EXPENSE_CATEGORIES: List[str] = [
	"rent",
	"groceries",
	"transport",
	"utilities",
	"entertainment",
	"eating_out",
	"health",
	"education",
]


FEATURE_COLUMNS: List[str] = [
	"monthly_income",
	"part_time_job",
	"scholarship",
	"age",
	"city_tier",
	"roommates",
	"month_index",
]


def preprocess(raw_csv_path: str | None = None) -> Tuple[str, List[str]]:
	paths = get_project_paths()
	if raw_csv_path is None:
		raw_csv_path = os.path.join(paths["data_raw"], "student_finances.csv")

	df = load_dataframe_csv(raw_csv_path)

	# Clip outliers and fix dtypes
	for c in EXPENSE_CATEGORIES:
		df[c] = df[c].clip(lower=0)

	df["part_time_job"] = df["part_time_job"].astype(int)
	df["scholarship"] = df["scholarship"].astype(int)
	df["city_tier"] = df["city_tier"].astype(int)
	df["roommates"] = df["roommates"].astype(int)

	# Save processed dataset
	ensure_dir(paths["data_processed"])
	processed_path = os.path.join(paths["data_processed"], "student_finances_processed.csv")
	save_dataframe_csv(df, processed_path)
	return processed_path, EXPENSE_CATEGORIES


if __name__ == "__main__":
	path, cats = preprocess()
	print(f"Processed data saved to {path} with categories: {cats}")
