"""
Programmatic entry point for Smart Datalyzer.

	from datalyzer.core import run_pipeline, RunOptions
	results = run_pipeline(RunOptions(path="data.csv", targets=["price"], report=False))
"""

from datalyzer.contracts import Results, RunOptions
from datalyzer.pipeline import run_pipeline

__all__ = ["run_pipeline", "RunOptions", "Results"]
