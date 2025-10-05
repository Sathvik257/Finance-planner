from __future__ import annotations
import os
from dataclasses import dataclass
from typing import List, Dict
import numpy as np
import pandas as pd
from src.utils.io import ensure_dir, save_dataframe_csv, get_project_paths


np.random.seed(42)


@dataclass
class SyntheticConfig:
	num_students: int = 500
	num_months: int = 24
	categories: List[str] = None

	def __post_init__(self):
		if self.categories is None:
			self.categories = [
				"rent",
				"groceries",
				"transport",
				"utilities",
				"entertainment",
				"eating_out",
				"health",
				"education",
			]


def generate_student_profiles(num_students: int) -> pd.DataFrame:
	ages = np.random.randint(17, 30, size=num_students)
	part_time_job = np.random.binomial(1, 0.55, size=num_students)
	scholarship = np.random.binomial(1, 0.35, size=num_students)
	monthly_income = (
		part_time_job * np.random.normal(650, 180, size=num_students)
		+ scholarship * np.random.normal(500, 150, size=num_students)
	)
	monthly_income = np.clip(monthly_income, 100, None)
	city_tier = np.random.choice([1, 2, 3], size=num_students, p=[0.4, 0.4, 0.2])
	roommates = np.random.choice([0, 1, 2, 3], size=num_students, p=[0.25, 0.35, 0.3, 0.1])

	profiles = pd.DataFrame({
		"student_id": np.arange(num_students),
		"age": ages,
		"part_time_job": part_time_job,
		"scholarship": scholarship,
		"monthly_income": monthly_income,
		"city_tier": city_tier,
		"roommates": roommates,
	})
	return profiles


def generate_monthly_expenses(config: SyntheticConfig, profiles: pd.DataFrame) -> pd.DataFrame:
	rows = []
	seasonality = np.sin(np.linspace(0, 2 * np.pi, config.num_months))

	for _, student in profiles.iterrows():
		base_rent = {1: 900, 2: 700, 3: 500}[student.city_tier]
		base_rent *= max(1, 1 - 0.15 * student.roommates)

		for m in range(config.num_months):
			month = m + 1
			season = seasonality[m]

			groceries = np.random.normal(220 + 10 * season, 40)
			transport = np.random.normal(70 + 10 * (3 - student.city_tier), 20)
			utilities = np.random.normal(110 + 20 * season, 25)
			entertainment = np.random.normal(90 + 20 * (student.part_time_job), 50)
			eating_out = np.random.normal(120 + 30 * (student.part_time_job), 60)
			health = np.random.normal(50, 30)
			education = np.random.normal(120 + 10 * (m % 6 == 0), 60)

			r = np.random.normal(base_rent, 60)

			row = {
				"student_id": student.student_id,
				"month_index": month,
				"rent": max(0, r),
				"groceries": max(0, groceries),
				"transport": max(0, transport),
				"utilities": max(0, utilities),
				"entertainment": max(0, entertainment),
				"eating_out": max(0, eating_out),
				"health": max(0, health),
				"education": max(0, education),
				"monthly_income": student.monthly_income,
				"part_time_job": student.part_time_job,
				"scholarship": student.scholarship,
				"age": student.age,
				"city_tier": student.city_tier,
				"roommates": student.roommates,
			}
			rows.append(row)

	df = pd.DataFrame(rows)
	return df


def generate_and_save(config: SyntheticConfig) -> str:
	paths = get_project_paths()
	ensure_dir(paths["data_raw"])

	profiles = generate_student_profiles(config.num_students)
	expenses = generate_monthly_expenses(config, profiles)

	out_path = os.path.join(paths["data_raw"], "student_finances.csv")
	save_dataframe_csv(expenses, out_path)
	return out_path


if __name__ == "__main__":
	cfg = SyntheticConfig()
	path = generate_and_save(cfg)
	print(f"Synthetic data saved to {path}")
