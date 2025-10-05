import argparse
import os
from src.data.generate_data import SyntheticConfig, generate_and_save
from src.data.preprocess import preprocess
from src.models.train import train_models
from src.models.evaluate import evaluate_models
from src.utils.io import get_project_paths
from src.utils.config import load_config
from src.utils.logging import setup_logging


logger = setup_logging("main")


def run_generate(num_students: int | None = None, num_months: int | None = None) -> str:
	cfg_dict = load_config().get("data", {})
	ns = num_students if num_students is not None else cfg_dict.get("num_students", 600)
	nm = num_months if num_months is not None else cfg_dict.get("num_months", 24)
	cfg = SyntheticConfig(num_students=ns, num_months=nm)
	return generate_and_save(cfg)


def run_preprocess(raw_path: str | None = None) -> tuple[str, list[str]]:
	return preprocess(raw_path)


def run_train(processed_path: str, categories: list[str]):
	return train_models(processed_path, categories)


def run_evaluate(processed_path: str, categories: list[str], model_paths: dict[str, str]):
	return evaluate_models(processed_path, categories, model_paths)


def main():
	parser = argparse.ArgumentParser(description="Student Financial Planning Pipeline")
	parser.add_argument("--generate", action="store_true")
	parser.add_argument("--preprocess", action="store_true")
	parser.add_argument("--train", action="store_true")
	parser.add_argument("--evaluate", action="store_true")
	parser.add_argument("--run-all", action="store_true")
	parser.add_argument("--quick", action="store_true", help="Quick demo run with fewer students and months")
	args = parser.parse_args()

	paths = get_project_paths()

	raw_path = os.path.join(paths["data_raw"], "student_finances.csv")
	processed_path = os.path.join(paths["data_processed"], "student_finances_processed.csv")

	if args.run_all:
		logger.info("Generating synthetic data...")
		raw_path = run_generate(150 if args.quick else None, 12 if args.quick else None)
		logger.info(f"Raw data at {raw_path}")

		logger.info("Preprocessing data...")
		processed_path, categories = run_preprocess(raw_path)
		logger.info(f"Processed data at {processed_path}")

		logger.info("Training models...")
		model_paths, results_df = run_train(processed_path, categories)
		print(results_df)

		logger.info("Evaluating models...")
		report_path = run_evaluate(processed_path, categories, model_paths)
		logger.info(f"Evaluation report saved to {report_path}")
		return

	categories = None

	if args.generate:
		raw_path = run_generate(150 if args.quick else None, 12 if args.quick else None)
		logger.info(f"Raw data at {raw_path}")

	if args.preprocess:
		processed_path, categories = run_preprocess(raw_path if os.path.isfile(raw_path) else None)
		logger.info(f"Processed data at {processed_path}")

	if args.train:
		if categories is None:
			from src.data.preprocess import EXPENSE_CATEGORIES as categories
			pass
			model_paths, results_df = run_train(processed_path, categories)
			print(results_df)

	if args.evaluate:
		from glob import glob
		from os.path import join
		model_files = glob(join(paths["models"], "*.joblib"))
		if categories is None:
			from src.data.preprocess import EXPENSE_CATEGORIES as categories
			pass
			model_paths = {os.path.basename(p).split("_")[0]: p for p in model_files}
			report_path = run_evaluate(processed_path, categories, model_paths)
			logger.info(f"Evaluation report saved to {report_path}")


if __name__ == "__main__":
	main()
