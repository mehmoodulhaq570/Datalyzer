"""
Shared fixtures for the Smart Datalyzer workcase suite.

* ``workcase``: parametrised over every generator in tests/workcases.py.
* ``run_case(case, tmp_path, fmt=None, **option_overrides) -> Results``:
  writes the case to disk, builds RunOptions (plots off, report on, cache off
  unless overridden) and runs the pipeline. Skips when the pipeline is absent.
* ``case_runner``: session cache so each workcase runs through the pipeline once
  and many assertions can reuse the result.
* marker ``slow``: plots-enabled runs and CLI subprocess tests
  (deselect with ``-m "not slow"``).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import pytest

from tests import workcases

# never open windows from plotting code (also inherited by CLI subprocesses)
os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pytest_configure(config):
	config.addinivalue_line(
		"markers",
		"slow: end-to-end runs with plots or CLI subprocesses (deselect with -m \"not slow\")",
	)


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
	"""Tests (and the CLI processes they start) never touch the user's real cache folder."""
	monkeypatch.setenv("SMART_DATALYZER_CACHE", os.path.join(str(tmp_path), "cache"))


def output_dir_for(tmp_path) -> str:
	return os.path.join(str(tmp_path), "out")


def run_case(case: "workcases.Workcase", tmp_path, fmt=None, **option_overrides):
	"""Write ``case`` under ``tmp_path`` and run the pipeline on it.

	``option_overrides`` are RunOptions fields (e.g. plots=True, targets=[...],
	overrides=SchemaOverrides(...), load=LoadOptions(...)). Output goes to
	``tmp_path/out``.
	"""
	pipeline = pytest.importorskip("datalyzer.pipeline")
	from datalyzer.contracts import LoadOptions, RunOptions

	path = case.write(tmp_path, fmt=fmt)
	kwargs: Dict[str, Any] = dict(
		path=path,
		targets=list(case.targets),
		output_dir=output_dir_for(tmp_path),
		plots=False,
		report=True,
		use_cache=False,
		load=LoadOptions(**case.load_options(fmt)),
	)
	kwargs.update(option_overrides)
	return pipeline.run_pipeline(RunOptions(**kwargs))


@pytest.fixture(name="run_case")
def run_case_fixture():
	return run_case


@pytest.fixture
def workcase(request):
	return workcases.get_case(request.param)


def pytest_generate_tests(metafunc):
	if "workcase" in metafunc.fixturenames:
		metafunc.parametrize("workcase", list(workcases.CASE_NAMES), indirect=True, ids=list(workcases.CASE_NAMES))


@pytest.fixture(scope="session")
def case_runner(tmp_path_factory):
	"""Return ``get(name) -> (case, results, output_dir)``; runs each case once per session."""
	cache: Dict[str, Tuple[Any, Any, str]] = {}

	def get(name: str):
		pytest.importorskip("datalyzer.pipeline")
		if name not in cache:
			case = workcases.get_case(name)
			tmp = tmp_path_factory.mktemp(name)
			results = run_case(case, tmp)
			cache[name] = (case, results, output_dir_for(tmp))
		return cache[name]

	return get
