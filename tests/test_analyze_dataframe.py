"""Tests for datalyzer.analyze_dataframe: the in-memory entry point (real stage modules)."""

import os

import numpy as np
import pandas as pd
import pytest

import datalyzer
from datalyzer.contracts import ColumnRole, Results, SchemaOverrides, TaskType


@pytest.fixture
def df():
	rng = np.random.default_rng(0)
	n = 80
	x = rng.normal(size=n)
	return pd.DataFrame({
		"customer_id": ["C{:03d}".format(i) for i in range(n)],
		"age": rng.integers(18, 70, size=n).astype(float),
		"income": rng.normal(50000, 8000, size=n),
		"city": rng.choice(["A", "B", "C"], size=n),
		"x": x,
		"leak": np.where(x > 0, 1.0, 0.0),
		"target": np.where(x > 0, "yes", "no"),
	})


def test_exported_from_package():
	assert datalyzer.analyze_dataframe is datalyzer.pipeline.analyze_dataframe


def test_profiling_without_target(df):
	res = datalyzer.analyze_dataframe(df)
	assert isinstance(res, Results)
	assert res.schema.targets == []
	assert res.schema.role("customer_id") == ColumnRole.ID
	assert res.ok("overview") is not None
	assert res.readiness_score is not None
	assert res.source["file_format"] == "dataframe"
	assert res.runtime_seconds >= 0


def test_with_target_runs_target_analyses(df):
	res = datalyzer.analyze_dataframe(df, targets=["target"])
	assert res.schema.target("target").task == TaskType.BINARY
	assert res.ok("target_summary", "target") is not None
	leakage = res.ok("leakage", "target")
	assert leakage is not None and "leak" in leakage.data["flagged"]
	assert any(f.category == "leakage" for f in res.findings)


def test_does_not_modify_input(df):
	before = df.copy()
	datalyzer.analyze_dataframe(df, targets=["target"], leakage=False)
	pd.testing.assert_frame_equal(df, before)


def test_flags_turn_analyses_off(df):
	res = datalyzer.analyze_dataframe(df, targets=["target"], stats=False, leakage=False)
	assert res.get("leakage", "target") is None
	assert res.get("normality") is None
	assert res.ok("overview") is not None


def test_overrides_are_applied(df):
	res = datalyzer.analyze_dataframe(df, overrides=SchemaOverrides(categorical_cols=["age"]))
	assert res.schema.role("age") == ColumnRole.CATEGORICAL


def test_output_dir_used_for_files(df, tmp_path):
	out = str(tmp_path / "out")
	datalyzer.analyze_dataframe(df, output_dir=out)
	assert os.path.isdir(os.path.join(out, "plots"))


def test_on_step_reports_progress(df):
	steps = []
	datalyzer.analyze_dataframe(df, stats=False, on_step=steps.append)
	assert steps[0] == "Understanding columns"
	assert steps[-1] == "Building recommendations"
