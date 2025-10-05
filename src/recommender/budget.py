from __future__ import annotations
from typing import Dict, List
import os
import joblib
import numpy as np
import pandas as pd
from src.data.preprocess import FEATURE_COLUMNS
from src.utils.io import get_project_paths


def load_models() -> Dict[str, dict]:
	paths = get_project_paths()
	models_dir = paths["models"]
	bundles: Dict[str, dict] = {}
	if not os.path.isdir(models_dir):
		return bundles
	for fname in os.listdir(models_dir):
		if not fname.endswith(".joblib"):
			continue
		bundle = joblib.load(os.path.join(models_dir, fname))
		bundles[bundle["category"]] = bundle
	return bundles


def predict_expenses(models: Dict[str, dict], features: pd.DataFrame) -> Dict[str, float]:
	predictions: Dict[str, float] = {}
	X = features[FEATURE_COLUMNS].values
	for cat, bundle in models.items():
		model = bundle["model"]
		pred = float(model.predict(X)[0])
		predictions[cat] = max(0.0, pred)
	return predictions


def recommend_budget(
	features: Dict[str, float],
	savings_rate: float = 0.1,
	min_buffer: float = 50.0,
) -> Dict[str, float]:
	"""
	Recommend a monthly budget per category using predicted expenses while ensuring:
	- savings_rate fraction of income reserved
	- at least min_buffer left unallocated
	The remainder is distributed proportionally across categories.
	"""
	features_df = pd.DataFrame([features])
	models = load_models()
	preds = predict_expenses(models, features_df) if models else {}

	income = float(features.get("monthly_income", 0.0))
	target_savings = max(0.0, savings_rate * income)
	available = max(0.0, income - target_savings - min_buffer)

	if not preds:
		# No models yet; allocate simple heuristic defaults
		baseline_cats = [
			"rent", "groceries", "transport", "utilities", "entertainment", "eating_out", "health", "education"
		]
		weights = np.array([0.35, 0.18, 0.06, 0.09, 0.08, 0.09, 0.06, 0.09])
		allocs = (weights / weights.sum()) * available
		return {cat: float(max(0.0, amt)) for cat, amt in zip(baseline_cats, allocs)}

	pred_values = np.array(list(preds.values()))
	pred_sum = float(pred_values.sum())
	if pred_sum <= 0:
		return {k: 0.0 for k in preds.keys()}

	scale = available / pred_sum if pred_sum > 0 else 0.0
	recommendations = {cat: float(max(0.0, amt * scale)) for cat, amt in preds.items()}
	return recommendations
