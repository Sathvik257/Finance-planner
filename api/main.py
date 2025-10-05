from __future__ import annotations
from typing import Dict, Any
import os
import glob
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from src.recommender.budget import recommend_budget
from main import run_generate, run_preprocess, run_train
from src.utils.io import get_project_paths

app = FastAPI(title="Student Budget Planner API", version="1.1.0")

# CORS (adjust origins as needed)
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)


class TrainRequest(BaseModel):
	quick: bool = Field(default=True, description="Run a smaller, faster training")


class RecommendRequest(BaseModel):
	monthly_income: float = 1000.0
	part_time_job: int = 1
	scholarship: int = 0
	age: int = 21
	city_tier: int = 1
	roommates: int = 1
	month_index: int = 1
	savings_rate: float = 0.1
	min_buffer: float = 50.0


@app.get("/status")
async def status() -> Dict[str, Any]:
	paths = get_project_paths()
	models = glob.glob(os.path.join(paths["models"], "*.joblib"))
	return {"status": "ok", "num_models": len(models)}


@app.get("/reports")
async def reports() -> Dict[str, Any]:
	paths = get_project_paths()
	train_csv = os.path.join(paths["reports"], "train_results.csv")
	eval_csv = os.path.join(paths["reports"], "evaluation_report.csv")
	result: Dict[str, Any] = {}
	if os.path.isfile(train_csv):
		result["train"] = pd.read_csv(train_csv).to_dict(orient="records")
	if os.path.isfile(eval_csv):
		result["evaluate"] = pd.read_csv(eval_csv).to_dict(orient="records")
	return result


@app.post("/train")
async def train(req: TrainRequest) -> Dict[str, Any]:
	raw = run_generate(200, 12) if req.quick else run_generate()
	processed_path, categories = run_preprocess(raw)
	model_paths, results_df = run_train(processed_path, categories)
	return {
		"status": "ok",
		"categories": categories,
		"num_models": len(model_paths),
		"summary": results_df.to_dict(orient="records"),
	}


@app.post("/recommend")
async def recommend(req: RecommendRequest) -> Dict[str, Any]:
	features = {
		"monthly_income": float(req.monthly_income),
		"part_time_job": int(req.part_time_job),
		"scholarship": int(req.scholarship),
		"age": int(req.age),
		"city_tier": int(req.city_tier),
		"roommates": int(req.roommates),
		"month_index": int(req.month_index),
	}
	recs = recommend_budget(features, savings_rate=float(req.savings_rate), min_buffer=float(req.min_buffer))
	return {"status": "ok", "recommendations": recs}


@app.get("/")
async def root():
	return {"message": "Student Budget Planner API. Use /status, /train, /recommend, /reports."}
