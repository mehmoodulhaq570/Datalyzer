"""Tests for datalyzer.advisor. Also provides make_results(), reused by test_report.py."""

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
			reason="forced by --cat-cols"),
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
	a(_ok("mixed_types", {"columns": ["city"]}))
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
	a(_ok("outliers", {"method": "iqr", "columns": {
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
		a(AnalysisResult(name="prediction", title="Prediction Test", status=STATUS_FAILED, target="churn",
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
	assert "same weight" in imb[0].recommendation
	assert imb[0].title == "Balance the groups of churn" and imb[0].short == "0 is 12 times as common as 1"

	ids = _find(findings, "id_column", SEVERITY_INFO)
	assert ids and ids[0].columns == ["customer_id"] and "excluded from modelling" in ids[0].message

	useless = _find(findings, "useless_column", SEVERITY_WARNING)
	assert {(f.title, tuple(f.columns)) for f in useless} == {("Remove const", ("const",)), ("Remove notes", ("notes",))}
	assert all("Remove it" in f.recommendation for f in useless)

	assert _find(findings, "text_column", SEVERITY_INFO)[0].columns == ["comment"]

	tm = _find(findings, "target_missing", SEVERITY_WARNING, "price")
	assert tm and "4 rows will be dropped" in tm[0].message

	failed = _find(findings, "analysis_failed", SEVERITY_INFO)
	assert len(failed) == 1 and "Prediction Test" in failed[0].message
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
	assert _find(findings, "mixed_types", SEVERITY_WARNING)[0].columns == ["city"]
	assert _find(findings, "scaling", SEVERITY_INFO)[0].columns == ["income"]
	assert _find(findings, "outliers", SEVERITY_INFO)[0].columns == ["income"]
	skew = _find(findings, "skew", SEVERITY_INFO)
	assert len(skew) == 1 and skew[0].columns == ["income"]  # target excluded from feature list
	assert _find(findings, "target_skew", SEVERITY_INFO, "price")
	assert "spend_x2" in _find(findings, "correlation", SEVERITY_INFO)[0].message
	assert "region" in _find(findings, "categorical_association", SEVERITY_INFO)[0].message
	assert _find(findings, "vif", SEVERITY_INFO)[0].columns == ["spend", "spend_x2", "income"]
	# spend_x2 is already removed as a leak, so it is not mentioned again as a copy of spend
	repeats = _find(findings, "multicollinearity", SEVERITY_WARNING)
	assert [(f.title, f.columns) for f in repeats] == [("Remove region", ["region"])]
	assert repeats[0].short == "Repeats city. Remove it"
	pred = _find(findings, "predictors", SEVERITY_INFO, "price")[0]
	assert pred.columns == ["spend", "city", "income"] and "Strongest predictors" in pred.message
	weak = _find(findings, "weak_features", SEVERITY_INFO, "price")
	assert weak and weak[0].columns == ["age"]
	assert not _find(findings, "profiling")
	assert not _find(findings, "sample_size")


def test_target_skew_advice_depends_on_direction():
	results = make_results()
	right = _find(advise(results)[0], "target_skew", SEVERITY_INFO, "price")[0]
	assert "right-skewed" in right.message and "log1p" in right.recommendation

	results.ok("normality").data["columns"]["price"]["skew"] = -1.4
	left = _find(advise(results)[0], "target_skew", SEVERITY_INFO, "price")[0]
	assert "left-skewed" in left.message
	assert "Yeo-Johnson" in left.recommendation and "log/Box-Cox will not help" in left.recommendation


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
	assert _find(findings, "sample_size", SEVERITY_CRITICAL)
	assert _find(findings, "dimensionality", SEVERITY_WARNING)
	assert _find(findings, "source", SEVERITY_WARNING)  # truncated
	assert score == 75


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
	res.get("categorical_association").data = {"high_pairs": [{"a": "city", "b": None, "value": None}, None]}
	res.get("correlation").data = {"high_pairs": [], "matrix": None}
	res.get("missing").data = {"columns": {"income": {"count": None, "pct": float("nan")}}}
	res.get("leakage", "price").data = {"flagged": ["spend_x2"], "scores": {}}
	findings, score = advise(res)
	assert not _find(findings, "multicollinearity")
	assert _find(findings, "leakage", SEVERITY_CRITICAL, "price")


# ---------------------------------------------------------------------------
# Fixes: findings with a title
# ---------------------------------------------------------------------------

def _simple(roles, analyses, rows=500, target="y", task=TaskType.BINARY):
	"""Results with the given {column: role} and [(name, data, target)] analyses."""
	columns = {c: _col(c, role) for c, role in roles.items()}
	targets = [TargetInfo(target, task, 0, 2, "test")] if target else []
	res = Results(source={"path": "x.csv"}, schema=DatasetSchema(columns, targets, rows, len(columns)))
	for name, data, t in analyses:
		res.add(_ok(name, data, target=t))
	return res


def _prediction(columns, verdict="yes", excluded=()):
	return {"metric": "balanced_accuracy", "score": 0.8, "guess": 0.5, "score_std": 0.02, "gain": 0.6,
		"verdict": verdict, "rows_used": 500, "folds": 5, "excluded": list(excluded), "time_column": None,
		"columns": [{"name": n, "members": m, "drop": d, "drop_std": 0.01, "status": s, "repeats": r}
			for n, m, d, s, r in columns]}


def _fixes(res):
	return [f for f in advise(res)[0] if f.title]


NUM = ColumnRole.NUMERIC


def test_fixes_are_short_plain_and_never_repeat_a_removed_column():
	fixes = _fixes(make_results())
	assert [f.title for f in fixes if f.severity == SEVERITY_CRITICAL] == [
		"Remove spend_x2", "Remove bonus", "Balance the groups of churn"]
	removed = [c for f in fixes if f.title.startswith("Remove") for c in f.columns]
	assert len(removed) == len(set(removed))
	for f in fixes:
		assert not f.short.endswith(".") and len(f.short) <= 60, f.short
		if not f.title.startswith("Remove"):
			assert not set(f.columns) & set(removed), f.title
		for old in ("--numeric-cols", "--categorical-cols", "--id-cols", "--num-cols", "--cat-cols"):
			assert old not in f.recommendation


def test_only_real_options_are_recommended():
	import re
	for f in advise(make_results())[0]:
		assert set(re.findall(r"--[a-z_-]+", f.recommendation)) <= {"--type", "--keep", "--target"}, f.recommendation


def test_gaps_are_merged_and_keep_all_columns():
	gaps = {c: {"count": 50, "pct": p, "suggested_imputation": how} for c, p, how in (
		("a", 10.0, "median"), ("b", 20.0, "mode"), ("c", 6.0, "median"), ("d", 30.0, "mean"), ("e", 1.0, "mode"))}
	fixes = _fixes(_simple({c: NUM for c in "abcdey"}, [("missing", {"columns": gaps}, None)]))
	assert len(fixes) == 1
	assert fixes[0].title == "Fill the gaps in d, b and 2 more"
	assert fixes[0].columns == ["d", "b", "a", "c"]
	assert fixes[0].short == "6.0% to 30.0% missing. Fill with a typical value"
	assert "the median for a and c" in fixes[0].recommendation


def test_mostly_empty_column_the_prediction_needs_is_not_removed():
	missing = {"columns": {"mass": {"count": 260, "pct": 52.0, "suggested_imputation": "drop column"}}}
	res = _simple({"mass": NUM, "y": NUM}, [("missing", missing, None),
		("prediction", _prediction([("mass", ["mass"], 0.2, "matters", None)]), "y")])
	assert [(f.severity, f.title) for f in _fixes(res)] == [(SEVERITY_WARNING, "Check the gaps in mass")]


def test_one_fix_for_many_correlated_columns():
	cols = ["c%d" % i for i in range(30)]
	pairs = [{"a": a, "b": b, "value": 0.95} for g in range(3) for i, a in enumerate(cols[g::3]) for b in cols[g::3][i + 1:]]
	res = _simple(dict({c: NUM for c in cols}, y=NUM), [("correlation", {"method": "spearman", "threshold": 0.9,
		"high_pairs": pairs}, None)])
	fixes = _fixes(res)
	assert len(fixes) == 1 and len(fixes[0].columns) == 27
	assert not {"c0", "c1", "c2"} & set(fixes[0].columns)
	assert "Keep c0, c1 and c2" in fixes[0].recommendation


def test_the_column_the_prediction_uses_is_kept():
	res = _simple({"a": NUM, "b": NUM, "y": NUM}, [
		("correlation", {"high_pairs": [{"a": "a", "b": "b", "value": 0.97}]}, None),
		("prediction", _prediction([("b", ["b", "a"], 0.2, "matters", None)]), "y")])
	assert [(f.title, f.short) for f in _fixes(res)] == [("Remove a", "Repeats b. Remove it")]


def test_product_column_explained_by_others_is_removed():
	matrix = {"columns": ["tenure", "monthly", "total"], "values": [[1, 0, 0.86], [0, 1, 0.44], [0.86, 0.44, 1]]}
	res = _simple({"tenure": NUM, "monthly": NUM, "total": NUM, "y": NUM}, [
		("correlation", {"high_pairs": [], "matrix": matrix}, None),
		("vif", {"columns": {"tenure": 8.4, "monthly": 3.6, "total": 11.0}}, None),
		("prediction", _prediction([("tenure", ["tenure"], 0.05, "matters", None),
			("total", ["total"], 0.0, "repeats", "tenure")]), "y")])
	assert [(f.title, f.short) for f in _fixes(res)] == [("Remove total", "Repeats tenure. Remove it")]


def test_a_coarser_column_never_replaces_a_finer_one():
	pairs = {"high_pairs": [{"a": "country", "b": "city", "value": 1.0}]}
	res = _simple({"country": ColumnRole.CATEGORICAL, "city": ColumnRole.CATEGORICAL, "y": NUM},
		[("categorical_association", pairs, None)])
	res.schema.columns["country"].n_unique, res.schema.columns["city"].n_unique = 5, 40
	assert [f.columns for f in _fixes(res)] == [["country"]]


def test_without_a_target_only_exact_copies_are_removed():
	pairs = {"high_pairs": [{"a": "a", "b": "b", "value": 0.96}, {"a": "c", "b": "d", "value": -1.0}]}
	res = _simple({c: NUM for c in "abcd"}, [("correlation", pairs, None)], target=None)
	assert [f.columns for f in _fixes(res)] == [["d"]]


def test_no_signal_is_critical_and_lowers_the_score():
	columns = [("a", ["a"], 0.001, "no_link", None)]
	res = _simple({"a": NUM, "y": NUM}, [("prediction", _prediction(columns, "no"), "y")])
	findings, score = advise(res)
	assert _find(findings, "no_signal", SEVERITY_CRITICAL, "y")[0].title
	assert score == 85
	assert not _find(findings, "predictors") and not _find(findings, "weak_features")


def test_unsure_verdict_asks_for_rows_once():
	columns = [("a", ["a"], 0.001, "no_link", None)]
	for rows in (60, 150):
		res = _simple({"a": NUM, "y": NUM}, [("prediction", _prediction(columns, "unsure"), "y")], rows=rows)
		assert [f.title for f in _fixes(res)] == ["Collect more rows"], rows


def test_kept_leak_is_not_a_fix():
	leak = {"metric": "r2", "threshold": 0.95, "cv": 3, "scores": {"a": 1.0, "b": 0.1}, "flagged": ["a"]}
	columns = [("a", ["a"], 0.9, "matters", None)]
	roles = {"a": NUM, "b": NUM, "y": NUM}
	kept = _simple(roles, [("leakage", leak, "y"), ("prediction", _prediction(columns), "y")])
	assert not _fixes(kept) and _find(advise(kept)[0], "leakage", SEVERITY_INFO)
	out = _simple(roles, [("leakage", leak, "y"), ("prediction", _prediction([], excluded=["a"]), "y")])
	assert [(f.title, f.severity) for f in _fixes(out)] == [("Remove a", SEVERITY_CRITICAL)]
	assert "--keep a" in _fixes(out)[0].recommendation


def test_when_every_column_leaks_the_advice_is_to_check():
	leak = {"metric": "r2", "threshold": 0.95, "cv": 3, "scores": {"a": 1.0}, "flagged": ["a"]}
	assert _fixes(_simple({"a": NUM, "y": NUM}, [("leakage", leak, "y")]))[0].title == "Check a"


def test_rare_values_and_imbalance_are_one_fix():
	summary = {"task": "multiclass", "n_missing": 0, "n_classes": 4, "imbalance_ratio": 100.0, "minority_classes": {},
		"class_counts": {"a": 400, "b": 90, "c": 6, "d": 4}}
	fixes = _fixes(_simple({"x": NUM, "y": ColumnRole.CATEGORICAL}, [("target_summary", summary, "y")]))
	assert [(f.title, f.short) for f in fixes] == [("Join the rare values of y", "2 values have under 10 rows each")]


def test_few_duplicates_are_not_a_fix():
	def run(n):
		return advise(_simple({"x": NUM, "y": NUM}, [("overview", {"rows": 500, "cols": 2, "duplicate_rows": n}, None)]))[0]
	assert _find(run(1), "duplicates", SEVERITY_INFO)[0].title == ""
	assert _find(run(50), "duplicates", SEVERITY_WARNING)[0].title == "Remove 50 duplicate rows"
