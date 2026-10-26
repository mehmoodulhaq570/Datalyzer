"""Tests for datalyzer.advisor. Also provides make_results(), reused by test_report.py."""

import sys
import types


def _ensure_importable():
	"""`datalyzer/__init__` imports the CLI, which may be mid-rewrite on this branch
	(it still imports the removed report.generate_interactive_report). Stub the CLI
	module so the package itself can be imported by these tests."""
	try:
		import datalyzer  # noqa: F401
	except ImportError:
		for name in list(sys.modules):
			if name == "datalyzer" or name.startswith("datalyzer."):
				del sys.modules[name]
		stub = types.ModuleType("datalyzer.cli")
		stub.main = lambda *a, **k: None
		sys.modules["datalyzer.cli"] = stub
		import datalyzer  # noqa: F401


_ensure_importable()

import numpy as np  # noqa: E402

from datalyzer.advisor import CATEGORY_CAP, advise, score_findings  # noqa: E402
from datalyzer.contracts import (  # noqa: E402
	AnalysisResult,
	ColumnInfo,
	ColumnRole,
	DatasetSchema,
	Finding,
	Results,
	SEVERITY_CRITICAL,
	SEVERITY_INFO,
	SEVERITY_WARNING,
	STATUS_FAILED,
	STATUS_OK,
	STATUS_SKIPPED,
	TargetInfo,
	TaskType,
)


def _col(name, role, n_unique=10, missing=0.0, reason="inferred", overridden=False, dtype="float64"):
	return ColumnInfo(name=name, role=role, dtype=dtype, n_unique=n_unique, missing_pct=missing,
		reason=reason, overridden=overridden)


def _ok(name, data, target=None, plots=None, notes=None, title=None):
	return AnalysisResult(name=name, title=title or name.replace("_", " ").title(), status=STATUS_OK,
		target=target, data=data, plots=plots or [], notes=notes or [])


def make_schema(targets=True):
	cols = {
		"customer_id": _col("customer_id", ColumnRole.ID, 500, reason="all values unique", dtype="int64"),
		"age": _col("age", ColumnRole.NUMERIC, 60, 2.0),
		"income": _col("income", ColumnRole.NUMERIC, 480, 12.0),
		"spend": _col("spend", ColumnRole.NUMERIC, 470),
		"spend_x2": _col("spend_x2", ColumnRole.NUMERIC, 470),
		"city": _col("city", ColumnRole.CATEGORICAL, 5, dtype="object"),
		"region": _col("region", ColumnRole.CATEGORICAL, 5, dtype="object", overridden=True,
			reason="forced by --categorical-cols"),
		"member": _col("member", ColumnRole.BOOLEAN, 2, dtype="bool"),
		"signup": _col("signup", ColumnRole.DATETIME, 300, dtype="datetime64[ns]"),
		"comment": _col("comment", ColumnRole.TEXT, 450, dtype="object"),
		"const": _col("const", ColumnRole.CONSTANT, 1),
		"notes": _col("notes", ColumnRole.EMPTY, 3, 97.0, dtype="object"),
		"bonus": _col("bonus", ColumnRole.NUMERIC, 50, 65.0),
		"<script>alert(1)</script>": _col("<script>alert(1)</script>", ColumnRole.NUMERIC, 30),
		"price": _col("price", ColumnRole.NUMERIC, 400, 0.0),
		"churn": _col("churn", ColumnRole.BOOLEAN, 2, 0.0, dtype="int64"),
	}
	tlist = []
	if targets:
		tlist = [
			TargetInfo("price", TaskType.REGRESSION, 4, None, "numeric with 400 distinct values"),
			TargetInfo("churn", TaskType.BINARY, 0, 2, "two distinct values"),
		]
	return DatasetSchema(columns=cols, targets=tlist, n_rows=500, n_cols=len(cols),
		ignored=["internal_flag"], warnings=["Target 'revenue' not found"])


def make_results(targets=True):
	schema = make_schema(targets)
	res = Results(
		source={"path": "data/customers.csv", "file_format": "csv", "encoding": "utf-8", "sep": ",",
			"sheet": None, "sheets_available": [], "renamed_columns": {"Customer ID": "customer_id"},
			"converted_columns": ["income"], "truncated": False,
			"warnings": ["3 malformed lines skipped"]},
		schema=schema,
		timestamp="2026-10-26 12:00:00",
		runtime_seconds=3.2,
	)
	a = res.add
	a(_ok("overview", {"rows": 500, "cols": 16, "memory_mb": 0.4, "duplicate_rows": 7,
		"role_counts": {"numeric": 7, "categorical": 2, "boolean": 2, "datetime": 1, "id": 1,
			"text": 1, "constant": 1, "empty": 1}}))
	a(_ok("missing", {"columns": {
		"age": {"count": 10, "pct": 2.0, "suggested_imputation": "median"},
		"income": {"count": 60, "pct": 12.0, "suggested_imputation": "median"},
		"bonus": {"count": 325, "pct": 65.0, "suggested_imputation": "drop column"},
		"notes": {"count": 485, "pct": 97.0, "suggested_imputation": "drop column"},
		"price": {"count": 4, "pct": 0.8, "suggested_imputation": "median"},
	}}))
	a(_ok("mixed_types", {"columns": ["region"]}))
	a(_ok("feature_stats", {"rows": [
		{"column": "age", "role": "numeric", "count": 490, "missing_pct": 2.0, "unique": 60, "mean": 41.2,
			"std": np.float64(11.5), "min": 18, "max": 90, "top": None, "top_freq": None},
		{"column": "city", "role": "categorical", "count": 500, "missing_pct": 0.0, "unique": 5, "mean": None,
			"std": None, "min": None, "max": None, "top": "Paris", "top_freq": 140},
	] + [{"column": "c%d" % i, "role": "numeric", "count": 1, "missing_pct": 0.0, "unique": 1, "mean": 1.0,
		"std": 0.0, "min": 1, "max": 1, "top": None, "top_freq": None} for i in range(60)]}))
	a(_ok("categorical_summary", {"columns": {
		"city": {"n_unique": 5, "top": [{"value": "Paris", "count": 140, "pct": 28.0},
			{"value": "Lyon", "count": 100, "pct": 20.0}]},
		"member": {"n_unique": 2, "top": [{"value": True, "count": 300, "pct": 60.0}]},
	}}))
	a(_ok("datetime_summary", {"columns": {"signup": {"min": "2020-01-01", "max": "2024-06-30",
		"span_days": 1642, "missing_pct": 0.0}}}))
	a(_ok("text_summary", {"columns": {"comment": {"avg_length": 54.2, "max_length": 300,
		"top_words": [["great", 40], ["slow", 22]]}}}))
	a(_ok("scaling", {"columns": {"income": {"min": 0, "max": 25000000, "range": 25000000}}}))
	a(_ok("outliers", {"method": "zscore>3", "columns": {
		"income": {"count": 40, "pct": 8.0, "examples": [9e6, 1.2e7]},
		"age": {"count": 2, "pct": 0.4, "examples": [90]},
	}}, plots=["plots\\outliers_income.png"]))
	a(_ok("normality", {"columns": {
		"income": {"skew": 3.2, "kurtosis": 15.0, "shapiro_p": 1e-12, "dagostino_p": 0.0, "ks_p": 0.0, "is_normal": False},
		"age": {"skew": 0.1, "kurtosis": -0.2, "shapiro_p": 0.3, "dagostino_p": 0.4, "ks_p": 0.5, "is_normal": True},
		"price": {"skew": 2.5, "kurtosis": 9.0, "shapiro_p": 1e-9, "dagostino_p": 0.0, "ks_p": 0.0, "is_normal": False},
	}}, plots=["plots/qqplot_income.png"], notes=["sampled 5000 of 500 rows"]))
	a(_ok("correlation", {"method": "spearman", "threshold": 0.9,
		"high_pairs": [{"a": "spend", "b": "spend_x2", "value": 0.99}]}, plots=["plots/correlation_spearman.png"]))
	a(_ok("categorical_association", {"method": "cramers_v", "threshold": 0.8,
		"high_pairs": [{"a": "city", "b": "region", "value": 0.95}]}))
	a(_ok("vif", {"columns": {"spend": float("inf"), "spend_x2": 250.0, "income": 12.0, "age": 1.3}}))
	a(_ok("covariance", {"path": "covariance_matrix.csv"}))
	a(_ok("dimensionality", {"explained_variance": [0.6, 0.25, 0.1, 0.05], "n_components_90": 3},
		plots=["plots/pca_variance.png"]))
	a(_ok("distribution_plots", {"columns": ["age", "income", "city"]},
		plots=["plots/age_distribution.png", "plots/city_bar.png"]))
	a(AnalysisResult(name="brand_new_analysis", title="Brand New Analysis", status=STATUS_OK,
		data={"alpha": 1.5, "items": {"x": 1, "y": 2}}))

	if targets:
		# Regression target
		a(_ok("target_summary", {"task": "regression", "n_missing": 4, "n_classes": None, "class_counts": {},
			"imbalance_ratio": None, "minority_classes": {}}, target="price", plots=["plots/price_target.png"]))
		a(_ok("association", {"columns": {
			"spend": {"test": "spearman", "stat": 0.8, "p_value": 1e-30, "effect_size": 0.8},
			"age": {"test": "spearman", "stat": 0.02, "p_value": 0.7, "effect_size": 0.02},
			"city": {"test": "kruskal", "stat": 30.1, "p_value": 1e-5, "effect_size": 0.3},
		}}, target="price"))
		a(_ok("leakage", {"metric": "r2", "threshold": 0.95, "cv": 3,
			"scores": {"spend": 0.4, "spend_x2": 0.99}, "flagged": ["spend_x2"]}, target="price"))
		a(_ok("feature_importance", {"importances": {"spend": 0.6, "city": 0.3, "income": 0.095, "age": 0.005}},
			target="price", plots=["plots/feature_importance_price.png"]))
		a(_ok("sensitivity", {"importances": {"spend": 0.5, "city": 0.2, "age": 0.0}}, target="price"))
		a(_ok("mutual_info", {"scores": {"spend": 0.9, "city": 0.4, "age": 0.001}}, target="price"))
		# Binary target
		a(_ok("target_summary", {"task": "binary", "n_missing": 0, "n_classes": 2,
			"class_counts": {"0": 460, "1": 40}, "imbalance_ratio": 11.5,
			"minority_classes": {"1": 8.0}}, target="churn", plots=["plots/churn_classes.png"]))
		a(_ok("association", {"columns": {
			"age": {"test": "kruskal", "stat": 5.0, "p_value": 0.02, "effect_size": 0.1}}}, target="churn"))
		a(_ok("feature_importance", {"importances": {"age": 0.7, "income": 0.3}}, target="churn"))
		a(AnalysisResult(name="leakage", title="Leakage", status=STATUS_SKIPPED, target="churn",
			reason="--no-leakage given"))
		a(AnalysisResult(name="sensitivity", title="Sensitivity Analysis", status=STATUS_FAILED, target="churn",
			reason="ValueError: too few rows"))
		a(AnalysisResult(name="mutual_info", title="Mutual Information", status=STATUS_SKIPPED, target="churn",
			reason="needs at least one numeric feature"))
	return res


def _find(findings, category, severity=None, target=None):
	return [f for f in findings if f.category == category
		and (severity is None or f.severity == severity)
		and (target is None or f.target == target)]


# ---------------------------------------------------------------------------

def test_specific_findings_fire():
	findings, score = advise(make_results())
	assert 0 <= score <= 100

	leak = _find(findings, "leakage", SEVERITY_CRITICAL, "price")
	assert len(leak) == 1 and "spend_x2" in leak[0].message and "0.99" in leak[0].message
	assert "derived from the target" in leak[0].message

	imb = _find(findings, "imbalance", target="churn")
	assert len(imb) == 1 and imb[0].severity == SEVERITY_CRITICAL and "11.5" in imb[0].message
	assert "stratified" in imb[0].recommendation

	ids = _find(findings, "id_column", SEVERITY_INFO)
	assert ids and ids[0].columns == ["customer_id"] and "excluded from modelling" in ids[0].message

	useless = _find(findings, "useless_column", SEVERITY_WARNING)
	assert {tuple(f.columns) for f in useless} == {("const",), ("notes",)}
	assert all("Drop" in f.recommendation for f in useless)

	assert _find(findings, "text_column", SEVERITY_INFO)[0].columns == ["comment"]

	tm = _find(findings, "target_missing", SEVERITY_WARNING, "price")
	assert tm and "4 rows will be dropped" in tm[0].message

	failed = _find(findings, "analysis_failed", SEVERITY_INFO)
	assert len(failed) == 1 and "Sensitivity Analysis" in failed[0].message
	assert "could not run: ValueError: too few rows" in failed[0].message

	# missing: >50% critical, 5-50% warning with imputation, EMPTY/target columns excluded
	crit = _find(findings, "missing", SEVERITY_CRITICAL)
	assert [f.columns for f in crit] == [["bonus"]]
	warn = _find(findings, "missing", SEVERITY_WARNING)
	assert [f.columns for f in warn] == [["income"]] and "median" in warn[0].recommendation
	assert not any("notes" in f.columns or "price" in f.columns for f in _find(findings, "missing"))

	# Dataset level and other rules
	assert "7 duplicate rows" in _find(findings, "duplicates", SEVERITY_WARNING)[0].message
	assert _find(findings, "schema", SEVERITY_WARNING)[0].message == "Target 'revenue' not found"
	assert _find(findings, "source", SEVERITY_INFO)
	assert _find(findings, "mixed_types", SEVERITY_WARNING)[0].columns == ["region"]
	assert _find(findings, "scaling", SEVERITY_INFO)[0].columns == ["income"]
	assert _find(findings, "outliers", SEVERITY_WARNING)[0].columns == ["income"]
	skew = _find(findings, "skew", SEVERITY_INFO)
	assert len(skew) == 1 and skew[0].columns == ["income"]  # target excluded from feature list
	assert _find(findings, "target_skew", SEVERITY_INFO, "price")
	assert "spend_x2" in _find(findings, "correlation", SEVERITY_WARNING)[0].message
	assert "region" in _find(findings, "categorical_association", SEVERITY_WARNING)[0].message
	assert _find(findings, "multicollinearity", SEVERITY_CRITICAL)[0].columns == ["spend", "spend_x2"]
	assert _find(findings, "multicollinearity", SEVERITY_WARNING)[0].columns == ["income"]
	pred = _find(findings, "predictors", SEVERITY_INFO, "price")[0]
	assert pred.columns == ["spend", "city", "income"] and "Strongest predictors" in pred.message
	weak = _find(findings, "weak_features", SEVERITY_INFO, "price")
	assert weak and weak[0].columns == ["age"]
	assert not _find(findings, "profiling")
	assert not _find(findings, "sample_size")


def test_imbalance_thresholds_and_rare_classes():
	def run(ratio, counts):
		res = make_results()
		r = res.get("target_summary", "churn")
		r.data = dict(r.data, imbalance_ratio=ratio, class_counts=counts)
		return _find(advise(res)[0], "imbalance", target="churn"), _find(advise(res)[0], "rare_classes", target="churn")

	imb, rare = run(2.5, {"0": 300, "1": 200})
	assert imb == [] and rare == []
	imb, _ = run(4.0, {"0": 400, "1": 100})
	assert [f.severity for f in imb] == [SEVERITY_WARNING]
	imb, _ = run(10.0, {"0": 400, "1": 40})
	assert [f.severity for f in imb] == [SEVERITY_WARNING]
	imb, rare = run(60.0, {"0": 480, "1": 8})
	assert [f.severity for f in imb] == [SEVERITY_CRITICAL]
	assert len(rare) == 1 and "1 (8 rows)" in rare[0].message


def test_profiling_mode_and_small_wide_data():
	schema = DatasetSchema(
		columns={c: _col(c, ColumnRole.NUMERIC) for c in ["a", "b", "c", "d"]},
		targets=[], n_rows=3, n_cols=4)
	res = Results(source={"path": "x.csv", "truncated": True}, schema=schema)
	findings, score = advise(res)
	prof = _find(findings, "profiling", SEVERITY_INFO)
	assert prof and "run with a target column" in prof[0].recommendation
	assert _find(findings, "sample_size", SEVERITY_WARNING)
	assert _find(findings, "dimensionality", SEVERITY_WARNING)
	assert _find(findings, "source", SEVERITY_WARNING)  # truncated
	assert score == 85


def test_score_math_category_cap_and_clamp():
	def f(sev, cat):
		return Finding(sev, cat, "m", "r")
	assert score_findings([]) == 100
	assert score_findings([f(SEVERITY_INFO, "a")] * 10) == 100
	assert score_findings([f(SEVERITY_WARNING, "a")]) == 95
	assert score_findings([f(SEVERITY_CRITICAL, "a")]) == 85
	# Per-category cap: 10 warnings in one category cost CATEGORY_CAP, not 50
	assert score_findings([f(SEVERITY_WARNING, "missing")] * 10) == 100 - CATEGORY_CAP
	assert score_findings([f(SEVERITY_CRITICAL, "leakage")] * 3) == 80
	# Mixed categories add up
	assert score_findings([f(SEVERITY_WARNING, "a"), f(SEVERITY_CRITICAL, "b")]) == 80
	# Clamped at zero
	many = [f(SEVERITY_CRITICAL, "c%d" % i) for i in range(10)]
	assert score_findings(many) == 0


def test_advise_score_matches_findings_and_is_deterministic():
	res = make_results()
	f1, s1 = advise(res)
	f2, s2 = advise(res)
	assert f1 == f2 and s1 == s2
	assert s1 == score_findings(f1)
	assert res.findings == [] and res.readiness_score is None  # pure: no mutation


def test_ordering_critical_warning_info():
	findings, _ = advise(make_results())
	order = {SEVERITY_CRITICAL: 0, SEVERITY_WARNING: 1, SEVERITY_INFO: 2}
	ranks = [order[f.severity] for f in findings]
	assert ranks == sorted(ranks)
	assert {SEVERITY_CRITICAL, SEVERITY_WARNING, SEVERITY_INFO} <= {f.severity for f in findings}


def test_empty_results():
	schema = DatasetSchema(columns={}, targets=[], n_rows=0, n_cols=0)
	findings, score = advise(Results(source={}, schema=schema))
	assert [f.category for f in findings] == ["profiling"]
	assert score == 100


def test_nan_and_malformed_values_do_not_crash():
	res = make_results()
	res.get("vif").data = {"columns": {"a": float("nan"), "b": None, "c": "n/a"}}
	res.get("missing").data = {"columns": {"income": {"count": None, "pct": float("nan")}}}
	res.get("leakage", "price").data = {"flagged": ["spend_x2"], "scores": {}}
	findings, score = advise(res)
	assert not _find(findings, "multicollinearity")
	assert _find(findings, "leakage", SEVERITY_CRITICAL, "price")
