import logging
import os
from typing import Optional


def setup_logging(name: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
	logger = logging.getLogger(name if name else __name__)
	if not logger.handlers:
		logger.setLevel(level)
		ch = logging.StreamHandler()
		ch.setLevel(level)
		fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(name)s: %(message)s")
		ch.setFormatter(fmt)
		logger.addHandler(ch)
		logger.propagate = False
	return logger
