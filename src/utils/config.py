from __future__ import annotations
import os
from typing import Any, Dict
import yaml


def load_config(path: str | None = None) -> Dict[str, Any]:
	cfg_path = path or os.path.join(os.getcwd(), "config.yaml")
	if not os.path.isfile(cfg_path):
		return {}
	with open(cfg_path, "r", encoding="utf-8") as f:
		return yaml.safe_load(f) or {}
