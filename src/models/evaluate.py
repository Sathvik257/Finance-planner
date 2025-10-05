from __future__ import annotations
import os
from typing import Dict, List
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score
from src.utils.io import ensure_dir, load_dataframe_csv, save_dataframe_csv, get_project_paths
from src.data.preprocess import FEATURE_COLUMNS
from src.utils.logging import setup_logging


logger = setup_logging("evaluate")


def _plot_residuals(residuals: np.ndarray, title: str, out_path: str) -> None:
	plt.figure(figsize=(7, 4))
	plt.hist(residuals, bins=30, color="#4e79a7")
	plt.title(title)
	plt.xlabel("Residual (y - y_pred)")
	plt.ylabel("Count")
	plt.tight_layout()
	plt.savefig(out_path)
	plt.close()


def _plot_actual_vs_pred(y: np.ndarray, y_pred: np.ndarray, title: str, out_path: str) -> None:
	plt.figure(figsize=(5, 5))
	plt.scatter(y, y_pred, alpha=0.4)
	minv = float(min(y.min(), y_pred.min()))
	maxv = float(max(y.max(), y_pred.max()))
	plt.plot([minv, maxv], [minv, maxv], "r--", linewidth=1)
	plt.title(title)
	plt.xlabel("Actual")
	plt.ylabel("Predicted")
	plt.tight_layout()
	plt.savefig(out_path)
	plt.close()


def evaluate_models(processed_csv_path: str, categories: List[str], model_paths: Dict[str, str]) -> str:
	paths = get_project_paths()
	reports_dir = paths["reports"]
	ensure_dir(reports_dir)

	df = load_dataframe_csv(processed_csv_path)

	rows = []
	for cat in categories:
		bundle = joblib.load(model_paths[cat])
		model = bundle["model"]
		X = df[FEATURE_COLUMNS].values
		y = df[cat].values
		y_pred = model.predict(X)
		mae = mean_absolute_error(y, y_pred)
		r2 = r2_score(y, y_pred)
		rows.append({"category": cat, "mae": mae, "r2": r2})

		residuals = y - y_pred
		resid_path = os.path.join(reports_dir, f"{cat}_residuals.png")
		avp_path = os.path.join(reports_dir, f"{cat}_actual_vs_pred.png")
		_plot_residuals(residuals, f"{cat} Residuals", resid_path)
		_plot_actual_vs_pred(y, y_pred, f"{cat} Actual vs Predicted", avp_path)
		logger.info(f"Saved evaluation plots for {cat}")

	report_df = pd.DataFrame(rows)
	report_path = os.path.join(reports_dir, "evaluation_report.csv")
	save_dataframe_csv(report_df, report_path)
	return report_path


if __name__ == "__main__":
	print("Use main.py to run evaluation.")
