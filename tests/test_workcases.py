"""
End-to-end "workcase" tests: run every generated dataset through the finished
pipeline (and loader / CLI) and check the conclusions against ``expect``.

Every test is guarded with ``pytest.importorskip`` so the module collects and
skips cleanly until loader / schema / analyses / pipeline / advisor / report
are merged in.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

import pytest

from datalyzer.contracts import STATUS_FAILED, STATUS_OK, STATUS_SKIPPED
from tests import workcases
from tests.conftest import REPO_ROOT, output_dir_for, run_case
from tests.workcases import CASE_NAMES, EXCEL_DATA_SHEET, EXCEL_INFO_SHEET, FORMATS

SEVERITY_RANK = {"info": 0, "warning": 1, "critical": 2}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _value(x):
	"""Enum -> its value; anything else unchanged."""
	return getattr(x, "value", x)


def _per_target_names():
	analyses = pytest.importorskip("datalyzer.analyses")
	return [spec.name for spec in analyses.get_analyses() if spec.per_target]


def _describe(results):
	return [(r.name, r.target, r.status, r.reason) for r in results.analyses]


def _summary_path(results, out_dir):
	return (results.outputs or {}).get("json") or os.path.join(out_dir, "summary.json")


def _html_path(results, out_dir):
	return (results.outputs or {}).get("html") or os.path.join(out_dir, "report.html")


def _all_warnings(results):
	warnings = list(results.schema.warnings)
	warnings += [str(w) for w in (results.source or {}).get("warnings", []) or []]
	return warnings


# ---------------------------------------------------------------------------
# every workcase through the pipeline
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", CASE_NAMES)
def test_no_failed_analyses(name, case_runner):
	_, results, _ = case_runner(name)
	failed = [(r.name, r.target, r.reason) for r in results.analyses if r.status == STATUS_FAILED]
	assert not failed, "failed analyses in %s: %s" % (name, failed)
	assert results.analyses, "no analyses ran for %s" % name


@pytest.mark.parametrize("name", CASE_NAMES)
def test_statuses_valid_and_skips_have_reasons(name, case_runner):
	_, results, _ = case_runner(name)
	for r in results.analyses:
		assert r.status in (STATUS_OK, STATUS_SKIPPED, STATUS_FAILED), (r.name, r.status)
		if r.status == STATUS_SKIPPED:
			assert r.reason and str(r.reason).strip(), "%s/%s skipped without a reason" % (r.name, r.target)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_schema_roles_and_tasks(name, case_runner):
	case, results, _ = case_runner(name)
	schema = results.schema
	assert schema.n_rows == case.expect["rows"]
	for col, role in case.expect.get("roles", {}).items():
		assert col in schema.columns, "column %r missing from schema (have %s)" % (col, list(schema.columns))
		info = schema.columns[col]
		assert _value(info.role) == role, "%s.%s: expected %s, got %s (%s)" % (
			name, col, role, _value(info.role), info.reason)
	for target, task in case.expect.get("tasks", {}).items():
		info = schema.target(target)
		assert _value(info.task) == task, "%s target %s: expected %s, got %s (%s)" % (
			name, target, task, _value(info.task), info.reason)
	for target, n in case.expect.get("n_classes", {}).items():
		assert schema.target(target).n_classes == n
	for target, n in case.expect.get("target_missing", {}).items():
		assert schema.target(target).n_missing == n
	if not case.expect.get("profiling"):
		assert schema.target_names == list(case.targets)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_expected_findings(name, case_runner):
	case, results, _ = case_runner(name)
	findings = results.findings
	for f in findings:
		assert _value(f.severity) in SEVERITY_RANK, f
		assert f.message and f.recommendation, f
	listing = [(f.category, _value(f.severity), f.message) for f in findings]
	for category, min_severity in case.expect.get("findings", []):
		matches = [f for f in findings if category in str(f.category).lower()]
		if min_severity is not None:
			matches = [f for f in matches if SEVERITY_RANK[_value(f.severity)] >= SEVERITY_RANK[min_severity]]
		assert matches, "%s: no finding with category ~%r (>= %s); findings: %s" % (
			name, category, min_severity, listing)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_readiness_score(name, case_runner):
	_, results, _ = case_runner(name)
	score = results.readiness_score
	assert isinstance(score, int) and not isinstance(score, bool), repr(score)
	assert 0 <= score <= 100


@pytest.mark.parametrize("name", CASE_NAMES)
def test_report_outputs(name, case_runner):
	case, results, out_dir = case_runner(name)
	summary = _summary_path(results, out_dir)
	assert os.path.isfile(summary), summary
	with open(summary, encoding="utf-8") as f:
		data = json.load(f)
	for key in ("schema", "analyses", "findings"):
		assert key in data, "summary.json lacks %r" % key
	html = _html_path(results, out_dir)
	assert os.path.isfile(html), html
	with open(html, encoding="utf-8") as f:
		text = f.read()
	for t in results.schema.target_names:
		assert t in text, "report.html does not mention target %r" % t


@pytest.mark.parametrize("name", CASE_NAMES)
def test_analysis_expectations(name, case_runner):
	case, results, _ = case_runner(name)
	exp = case.expect
	for analysis, target in exp.get("ok", []):
		r = results.get(analysis, target)
		assert r is not None, "%s: analysis %s/%s missing; have %s" % (name, analysis, target, _describe(results))
		assert r.status == STATUS_OK, "%s: %s/%s is %s (%s)" % (name, analysis, target, r.status, r.reason)
	for analysis in exp.get("skipped", []):
		r = results.get(analysis)
		assert r is not None, "%s: analysis %s missing (expected skipped)" % (name, analysis)
		assert r.status == STATUS_SKIPPED, "%s: %s should be skipped, is %s (%s)" % (
			name, analysis, r.status, r.reason)
	for target, labels in exp.get("minority", {}).items():
		r = results.ok("target_summary", target)
		assert r is not None, "target_summary not ok for %s" % target
		minority = {str(k) for k in (r.data.get("minority_classes") or {})}
		for label in labels:
			assert label in minority, "%r not in minority classes %s" % (label, minority)
	for target, cols in exp.get("leakage_flagged", {}).items():
		r = results.ok("leakage", target)
		assert r is not None, "leakage not ok for %s: %s" % (target, results.get("leakage", target))
		for col in cols:
			assert col in r.data.get("flagged", []), "%s not flagged; scores %s" % (col, r.data.get("scores"))
	for target, n in exp.get("target_missing", {}).items():
		r = results.ok("target_summary", target)
		assert r is not None and r.data.get("n_missing") == n
	if exp.get("profiling"):
		assert results.schema.targets == []
		per_target = [(r.name, r.target) for r in results.analyses if r.target is not None]
		assert not per_target, "profiling run produced per-target analyses: %s" % per_target


def test_multi_target_has_every_per_target_analysis(case_runner):
	case, results, _ = case_runner("multi_target")
	names = _per_target_names()
	assert names
	missing = [(n, t) for t in case.targets for n in names if results.get(n, t) is None]
	assert not missing, "per-target analyses missing: %s" % missing


def test_single_target_has_every_per_target_analysis(case_runner):
	case, results, _ = case_runner("regression_numeric")
	missing = [n for n in _per_target_names() if results.get(n, "y") is None]
	assert not missing


def test_wrong_target_runs_in_profiling_mode(case_runner):
	case, results, _ = case_runner("wrong_target")
	assert results.schema.targets == []
	assert "outcome" not in results.schema.target_names  # no silent substitution
	warnings = _all_warnings(results)
	assert any("no_such_column" in w for w in warnings), warnings


def test_categorical_only_numeric_analyses_skip_with_reasons(case_runner):
	case, results, _ = case_runner("categorical_only")
	for name in case.expect["skipped"]:
		r = results.get(name)
		assert r is not None and r.status == STATUS_SKIPPED and r.reason, (name, r)


def test_mixed_roles_excluded_columns_not_features(case_runner):
	_, results, _ = case_runner("mixed_roles")
	features = set(results.schema.feature_columns())
	for col in ("customer_id", "comment", "source", "legacy_score", "lifetime_value"):
		assert col not in features, col
	for col in ("signup_date", "is_active", "city", "age", "income"):
		assert col in features, col


# ---------------------------------------------------------------------------
# loader-level checks
# ---------------------------------------------------------------------------

def _normalise(cols):
	return {str(c).strip() for c in cols}


@pytest.mark.parametrize("fmt", FORMATS)
def test_format_variant_loads_like_base(fmt, tmp_path):
	loader = pytest.importorskip("datalyzer.loader")
	from datalyzer.contracts import LoadOptions

	case = workcases.format_base()
	path = case.write(tmp_path, fmt=fmt)
	loaded = loader.load_data(path, LoadOptions(**case.load_options(fmt)))
	df = loaded.df
	assert len(df) == len(case.df), (fmt, len(df))
	assert _normalise(df.columns) == _normalise(case.df.columns), (fmt, list(df.columns))
	for col, value in case.expect["accent_values"].items():
		assert value in set(df[col].astype(str)), "%s: %r lost in %s (encoding=%s)" % (fmt, value, col, loaded.encoding)
	if fmt == "xlsx":
		assert list(loaded.sheets_available) == [EXCEL_INFO_SHEET, EXCEL_DATA_SHEET]
	if fmt in ("semicolon", "tsv", "pipe"):
		assert loaded.sep == {"semicolon": ";", "tsv": "\t", "pipe": "|"}[fmt]


@pytest.mark.parametrize("fmt", ["xlsx", "cp1252", "semicolon", "jsonl"])
def test_format_variant_pipeline(fmt, tmp_path):
	case = workcases.format_base()
	results = run_case(case, tmp_path, fmt=fmt)
	failed = [(r.name, r.target, r.reason) for r in results.analyses if r.status == STATUS_FAILED]
	assert not failed, failed
	assert results.schema.n_rows == len(case.df)
	assert _value(results.schema.target("étiquette").task) == "binary"


def test_list_sheets(tmp_path):
	loader = pytest.importorskip("datalyzer.loader")
	path = workcases.format_base().write(tmp_path, fmt="xlsx")
	assert list(loader.list_sheets(path)) == [EXCEL_INFO_SHEET, EXCEL_DATA_SHEET]


def test_numbers_as_text_loader_converts(tmp_path):
	loader = pytest.importorskip("datalyzer.loader")
	import pandas as pd
	from datalyzer.contracts import LoadOptions

	case = workcases.numbers_as_text()
	loaded = loader.load_data(case.write(tmp_path), LoadOptions())
	for col in case.expect["converted"]:
		assert col in loaded.converted_columns, (col, loaded.converted_columns)
		assert pd.api.types.is_numeric_dtype(loaded.df[col]), (col, loaded.df[col].dtype)
	assert float(loaded.df["revenue"].iloc[0]) == float(case.df["revenue"].iloc[0].replace(",", ""))
	assert float(loaded.df["price"].iloc[0]) == pytest.approx(float(case.df["price"].iloc[0].lstrip("$")))


def test_messy_headers_loader_cleans(tmp_path):
	loader = pytest.importorskip("datalyzer.loader")
	from datalyzer.contracts import LoadOptions

	case = workcases.messy_headers()
	loaded = loader.load_data(case.write(tmp_path), LoadOptions())
	cols = [str(c) for c in loaded.df.columns]
	assert loaded.renamed_columns, "expected renamed_columns to be reported"
	assert len(cols) == len(case.df.columns)
	assert len(set(cols)) == len(cols), cols
	for c in cols:
		assert c and c == c.strip(), repr(c)
	assert "target" in cols
	assert len(loaded.df) == len(case.df)


def test_max_rows_truncates(tmp_path):
	loader = pytest.importorskip("datalyzer.loader")
	from datalyzer.contracts import LoadOptions

	case = workcases.multi_target()
	loaded = loader.load_data(case.write(tmp_path), LoadOptions(max_rows=100))
	assert len(loaded.df) == 100
	assert loaded.truncated is True


def test_missing_file_raises_data_load_error(tmp_path):
	loader = pytest.importorskip("datalyzer.loader")
	with pytest.raises(loader.DataLoadError):
		loader.load_data(os.path.join(str(tmp_path), "nope.csv"))


def test_schema_overrides_applied(tmp_path):
	from datalyzer.contracts import SchemaOverrides, TaskType

	case = workcases.integer_grade_target()
	results = run_case(case, tmp_path, overrides=SchemaOverrides(id_cols=["attendance"], task=TaskType.MULTICLASS))
	info = results.schema.columns["attendance"]
	assert _value(info.role) == "id" and info.overridden
	target = results.schema.target("grade")
	assert _value(target.task) == "multiclass" and target.overridden


# ---------------------------------------------------------------------------
# slow: plots and CLI subprocesses
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_full_run_with_plots(tmp_path):
	case = workcases.mixed_roles()
	results = run_case(case, tmp_path, plots=True)
	out_dir = output_dir_for(tmp_path)
	failed = [(r.name, r.target, r.reason) for r in results.analyses if r.status == STATUS_FAILED]
	assert not failed, failed
	pngs = glob.glob(os.path.join(out_dir, "plots", "**", "*.png"), recursive=True)
	assert pngs, "no PNGs written under %s" % os.path.join(out_dir, "plots")
	listed = [p for r in results.analyses for p in r.plots]
	assert listed, "no analysis reported any plot"
	for p in listed:
		assert not os.path.isabs(p), "plot path should be relative to output_dir: %s" % p
		assert os.path.isfile(os.path.join(out_dir, p)), p


def _cli(*args, timeout=900):
	pytest.importorskip("datalyzer.pipeline")
	pytest.importorskip("datalyzer.loader")
	env = dict(os.environ)
	env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
	env["PYTHONIOENCODING"] = "utf-8"
	env["MPLBACKEND"] = "Agg"
	return subprocess.run(
		[sys.executable, "-m", "datalyzer"] + [str(a) for a in args],
		cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
		errors="replace", timeout=timeout,
	)


def _cli_summary(proc, out_dir):
	assert proc.returncode == 0, "exit %s\nstdout:\n%s\nstderr:\n%s" % (proc.returncode, proc.stdout[-3000:], proc.stderr[-3000:])
	path = os.path.join(out_dir, "summary.json")
	assert os.path.isfile(path), path
	with open(path, encoding="utf-8") as f:
		return json.load(f)


def _json_columns(data):
	cols = data["schema"]["columns"]
	if isinstance(cols, list):
		return {c["name"]: c for c in cols}
	return cols


@pytest.mark.slow
def test_cli_profiling_mode(tmp_path):
	case = workcases.profiling_only()
	out = os.path.join(str(tmp_path), "out")
	proc = _cli(case.write(tmp_path), "--stats", "--report", "--no-cache", "--output_dir", out)
	data = _cli_summary(proc, out)
	assert data["schema"]["targets"] == []
	assert all(a.get("target") is None for a in data["analyses"])


@pytest.mark.slow
def test_cli_multi_target(tmp_path):
	case = workcases.multi_target()
	out = os.path.join(str(tmp_path), "out")
	proc = _cli(case.write(tmp_path), "price", "sold", "--stats", "--leakage", "--imbalance",
		"--report", "--no-cache", "--output_dir", out)
	data = _cli_summary(proc, out)
	tasks = {t["name"]: t["task"] for t in data["schema"]["targets"]}
	assert tasks == {"price": "regression", "sold": "binary"}
	for t in ("price", "sold"):
		assert any(a.get("target") == t for a in data["analyses"]), t


@pytest.mark.slow
def test_cli_list_sheets(tmp_path):
	path = workcases.format_base().write(tmp_path, fmt="xlsx")
	proc = _cli(path, "--list-sheets")
	assert proc.returncode == 0, proc.stderr
	assert EXCEL_INFO_SHEET in proc.stdout and EXCEL_DATA_SHEET in proc.stdout, proc.stdout


@pytest.mark.slow
def test_cli_sheet_selection(tmp_path):
	case = workcases.format_base()
	out = os.path.join(str(tmp_path), "out")
	proc = _cli(case.write(tmp_path, fmt="xlsx"), "étiquette", "--sheet", EXCEL_DATA_SHEET,
		"--report", "--no-cache", "--output_dir", out)
	data = _cli_summary(proc, out)
	assert data["schema"]["n_rows"] == len(case.df)
	assert [t["name"] for t in data["schema"]["targets"]] == ["étiquette"]


@pytest.mark.slow
def test_cli_override_flags(tmp_path):
	case = workcases.integer_grade_target()
	out = os.path.join(str(tmp_path), "out")
	proc = _cli(case.write(tmp_path), "grade", "--id-cols", "attendance", "--cat-cols", "study_hours",
		"--task", "multiclass", "--report", "--no-cache", "--output_dir", out)
	data = _cli_summary(proc, out)
	cols = _json_columns(data)
	assert cols["attendance"]["role"] == "id"
	assert cols["study_hours"]["role"] == "categorical"
	target = data["schema"]["targets"][0]
	assert target["name"] == "grade" and target["task"] == "multiclass"


@pytest.mark.slow
def test_cli_missing_file_exit_code(tmp_path):
	proc = _cli(os.path.join(str(tmp_path), "does_not_exist.csv"), "y", "--no-cache",
		"--output_dir", os.path.join(str(tmp_path), "out"))
	assert proc.returncode == 2, (proc.returncode, proc.stderr[-2000:])
