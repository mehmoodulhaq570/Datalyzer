"""
Smart Datalyzer: profile a dataset for ML readiness.

Exposes the CLI entry point and the programmatic pipeline API. Heavy modules
(pandas analyses, plotting, reports) are only imported when a run starts.
"""

from datalyzer.cli import get_version as _get_version, main
from datalyzer.contracts import RunOptions
from datalyzer.pipeline import analyze_dataframe, run_pipeline

__version__ = _get_version()

__all__ = ["main", "run_pipeline", "analyze_dataframe", "RunOptions", "__version__"]
