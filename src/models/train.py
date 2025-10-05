from __future__ import annotations
import os
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.utils.io import ensure_dir, load_dataframe_csv, get_project_paths
from src.data.preprocess import FEATURE_COLUMNS
from src.utils.config import load_config
from src.utils.logging import setup_logging


logger = setup_logging("train")


def _plot_importance(coeffs: np.ndarray, labels: List[str], title: str, out_path: str) -> None:
	plt.figure(figsize=(8, 5))
	idx = np.argsort(np.abs(coeffs))[::-1]
	plt.barh([labels[i] for i in idx], np.abs(coeffs[idx]))
	plt.gca().invert_yaxis()
	plt.title(title)
	plt.xlabel("Importance (abs coef)")
	plt.tight_layout()
	plt.savefig(out_path)
	plt.close()


def _plot_rf_importance(importances: np.ndarray, labels: List[str], title: str, out_path: str) -> None:
	plt.figure(figsize=(8, 5))
	idx = np.argsort(importances)[::-1]
	plt.barh([labels[i] for i in idx], importances[idx])
	plt.gca().invert_yaxis()
	plt.title(title)
	plt.xlabel("Feature Importance")
	plt.tight_layout()
	plt.savefig(out_path)
	plt.close()


def _build_candidates(cfg_rf: dict) -> Dict[str, GridSearchCV | Pipeline]:
	lin_pipe = Pipeline([
		("scaler", StandardScaler()),
		("model", LinearRegression()),
	])
	# LinearRegression has no key hyperparameters; still run a no-op GridSearchCV for uniformity
	lin_search = GridSearchCV(lin_pipe, param_grid={"model": [LinearRegression()]}, cv=3, n_jobs=-1)

	rf = RandomForestRegressor(
		random_state=cfg_rf.get("random_state", 42),
		n_jobs=cfg_rf.get("n_jobs", -1),
	)
	rf_pipe = Pipeline([
		("model", rf)
	])
	rf_grid = {
		"model__n_estimators": cfg_rf.get("n_estimators_grid", [200, 300, 400]),
		"model__max_depth": cfg_rf.get("max_depth_grid", [None, 8, 12, 20]),
		"model__min_samples_split": cfg_rf.get("min_samples_split_grid", [2, 5, 10]),
	}
	rf_search = GridSearchCV(rf_pipe, param_grid=rf_grid, cv=3, n_jobs=-1)

	return {"linreg": lin_search, "rf": rf_search}


def train_models(processed_csv_path: str, categories: List[str]) -> Tuple[Dict[str, str], pd.DataFrame]:
	paths = get_project_paths()
	models_dir = paths["models"]
	reports_dir = paths["reports"]
	ensure_dir(models_dir)
	ensure_dir(reports_dir)

	cfg = load_config()
	rf_cfg = cfg.get("models", {}).get("random_forest", {})

	df = load_dataframe_csv(processed_csv_path)

	results = []
	best_model_paths: Dict[str, str] = {}

	for cat in categories:
		logger.info(f"Training models for category: {cat}")
		y = df[cat].values
		X = df[FEATURE_COLUMNS].values
		X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

		searches = _build_candidates(rf_cfg)
		metrics = {}
		best_estimators: Dict[str, Pipeline] = {}
		best_params_map: Dict[str, dict] = {}

		for name, search in searches.items():
			search.fit(X_train, y_train)
			best_estimators[name] = search.best_estimator_
			best_params_map[name] = search.best_params_
			preds = search.best_estimator_.predict(X_test)
			mae = mean_absolute_error(y_test, preds)
			r2 = r2_score(y_test, preds)
			metrics[name] = {"mae": mae, "r2": r2}

		best_name = min(metrics.keys(), key=lambda k: metrics[k]["mae"])
		best_model = best_estimators[best_name]
		best_params = best_params_map[best_name]

		model_path = os.path.join(models_dir, f"{cat}_{best_name}.joblib")
		joblib.dump({
			"model": best_model,
			"feature_columns": FEATURE_COLUMNS,
			"category": cat,
			"best_params": best_params,
		}, model_path)
		best_model_paths[cat] = model_path

		# Plot importances/coefficients if available
		plot_path = os.path.join(reports_dir, f"{cat}_{best_name}_importance.png")
		try:
			if best_name == "rf":
				importances = np.array(best_model.named_steps["model"].feature_importances_)
				_plot_rf_importance(importances, FEATURE_COLUMNS, f"{cat} - RF Importances", plot_path)
			else:
				coefs = np.array(best_model.named_steps["model"].coef_)
				_plot_importance(coefs, FEATURE_COLUMNS, f"{cat} - Linear Coefficients", plot_path)
		except Exception as e:
			logger.warning(f"Could not generate importance plot for {cat}: {e}")

		results.append({
			"category": cat,
			"best_model": best_name,
			"mae": metrics[best_name]["mae"],
			"r2": metrics[best_name]["r2"],
			"model_path": model_path,
			"importance_plot": plot_path,
			"best_params": best_params,
		})

	results_df = pd.DataFrame(results)
	results_csv = os.path.join(reports_dir, "train_results.csv")
	results_df.to_csv(results_csv, index=False)
	logger.info(f"Training summary saved to {results_csv}")
	return best_model_paths, results_df


if __name__ == "__main__":
	print("Use main.py to run training.")
