import json
import os

import numpy as np
import pandas as pd
import pytest

import datalyzer.analyses as A
import datalyzer.plots as P
import datalyzer.prediction as M
from datalyzer.contracts import (
	FLAG_ALWAYS, FLAG_LEAKAGE, FLAG_OUTLIERS, FLAG_PLOTS, FLAG_STATS, STATUS_FAILED, STATUS_OK, STATUS_SKIPPED,
	AnalysisContext, ColumnInfo, ColumnRole as R, DatasetSchema, TargetInfo, TaskType,
)

# name -> (flag, per_target, data keys) exactly as in the contracts.py catalogue
CATALOGUE = {
	"overview": (FLAG_ALWAYS, False, {"rows", "cols", "memory_mb", "duplicate_rows", "role_counts"}),
	"missing": (FLAG_ALWAYS, False, {"columns"}),
	"mixed_types": (FLAG_ALWAYS, False, {"columns"}),
	"feature_stats": (FLAG_STATS, False, {"rows"}),
	"categorical_summary": (FLAG_ALWAYS, False, {"columns"}),
	"datetime_summary": (FLAG_ALWAYS, False, {"columns"}),
	"text_summary": (FLAG_ALWAYS, False, {"columns"}),
	"scaling": (FLAG_STATS, False, {"columns"}),
	"outliers": (FLAG_OUTLIERS, False, {"method", "columns"}),
	"normality": (FLAG_STATS, False, {"columns"}),
	"correlation": (FLAG_STATS, False, {"method", "high_pairs", "threshold", "matrix"}),
	"categorical_association": (FLAG_STATS, False, {"method", "high_pairs", "threshold"}),
	"vif": (FLAG_STATS, False, {"columns"}),
	"covariance": (FLAG_STATS, False, {"path"}),
	"dimensionality": (FLAG_STATS, False, {"explained_variance", "n_components_90"}),
	"distribution_plots": (FLAG_PLOTS, False, {"columns"}),
	"column_charts": (FLAG_ALWAYS, False, {"columns"}),
	"target_summary": (FLAG_ALWAYS, True, {"task", "n_missing", "n_classes", "class_counts", "imbalance_ratio",
	                                       "minority_classes"}),
	"association": (FLAG_STATS, True, {"columns"}),
	"leakage": (FLAG_LEAKAGE, True, {"metric", "threshold", "cv", "scores", "flagged"}),
	"feature_importance": (FLAG_STATS, True, {"importances"}),
	"prediction": (FLAG_STATS, True, {"metric", "score", "guess", "score_std", "gain", "verdict", "rows_used", "folds",
	                                  "excluded", "time_column", "columns"}),
	"target_by_column": (FLAG_ALWAYS, True, None),  # depends on the target, see test_chart_data.py
	"mutual_info": (FLAG_STATS, True, {"scores"}),
}

# keys of nested per-column / per-row entries
NESTED = {
	"missing": {"count", "pct", "suggested_imputation"},
	"categorical_summary": {"n_unique", "top"},
	"datetime_summary": {"min", "max", "span_days", "missing_pct"},
	"text_summary": {"avg_length", "max_length", "top_words"},
	"scaling": {"min", "max", "range"},
	"outliers": {"count", "pct", "examples", "low", "high"},
	"normality": {"skew", "kurtosis", "shapiro_p", "dagostino_p", "ks_p", "is_normal"},
	"association": {"test", "stat", "p_value", "effect_size"},
}
FEATURE_STATS_ROW = {"column", "role", "count", "missing_pct", "unique", "mean", "std", "min", "max", "top",
                     "top_freq"}
MODEL_ANALYSES = ("association", "leakage", "feature_importance", "prediction", "mutual_info")


@pytest.fixture(autouse=True, scope="module")
def fast_settings():
	"""Smaller forests and low-dpi plots keep the suite fast."""
	saved = (M.TREES, P.PLOT_DPI)
	M.TREES, P.PLOT_DPI = 30, 40
	yield
	M.TREES, P.PLOT_DPI = saved


def make_schema(df, roles, targets):
	columns = {
		c: ColumnInfo(name=c, role=roles[c], dtype=str(df[c].dtype), n_unique=int(df[c].nunique()),
		              missing_pct=float(df[c].isna().mean() * 100), reason="test")
		for c in df.columns
	}
	tinfo = [TargetInfo(name=t, task=task, n_missing=int(df[t].isna().sum()),
	                    n_classes=None if task == TaskType.REGRESSION else int(df[t].nunique()), reason="test")
	         for t, task in targets.items()]
	return DatasetSchema(columns=columns, targets=tinfo, n_rows=len(df), n_cols=df.shape[1])


def make_ctx(tmp_path, plots):
	out = tmp_path / "out"
	return AnalysisContext(output_dir=str(out), plots_dir=str(out / "plots"), make_plots=plots,
	                       max_model_rows=250, max_test_rows=200, max_plot_rows=150)


def run_all(df, schema, ctx):
	results = {}
	for spec in A.get_analyses():
		targets = schema.target_names if spec.per_target else [None]
		for t in targets:
			res = spec.run(df, schema, t, ctx)
			assert res.name == spec.name and res.target == t
			results[(spec.name, t)] = res
	return results


def mixed_data(n=300, seed=1):
	rng = np.random.RandomState(seed)
	score = rng.normal(50, 10, n)
	city = rng.choice(["north", "south", "east", "west"], n)
	price = 3 * score + pd.Series(city).map({"north": 10, "south": 0, "east": 5, "west": -5}).to_numpy() \
		+ rng.normal(0, 5, n)
	churn = (rng.rand(n) < 0.12).astype(int)
	df = pd.DataFrame({
		"customer_id": ["C%05d" % i for i in range(n)],
		"age": pd.array(rng.randint(18, 80, n), dtype="int32"),
		"visits": pd.array([None if i % 13 == 0 else int(v) for i, v in enumerate(rng.poisson(20, n))], dtype="Int64"),
		"income": np.exp(rng.normal(10, 1, n)),
		"score": score,
		"score_copy": score * 2 + rng.normal(0, 0.01, n),
		"big": rng.uniform(0, 5e7, n),
		"city": city,
		"premium": rng.rand(n) > 0.7,
		"newsletter": rng.choice(["yes", "no"], n),
		"signup": pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.randint(0, 700, n), unit="D"),
		"comment": ["the product was %s and delivery %s" % (rng.choice(["great", "poor", "fine"]),
		                                                     rng.choice(["fast", "slow"])) for _ in range(n)],
		"constant": 1,
		"mixed": [1 if i % 2 else "one" for i in range(n)],
		"price_leak": price + rng.normal(0, 0.001, n),
		"churn_leak": churn + rng.normal(0, 0.001, n),
		"price": price,
		"churn": churn,
		"segment": rng.choice(["gold", "silver", "bronze"], n),
	})
	df.loc[df.index[::10], "income"] = np.nan
	df.loc[df.index[::7], "city"] = None
	df.loc[df.index[::17], "signup"] = pd.NaT
	df.loc[df.index[::15], "price"] = np.nan
	df.loc[df.index[3], "income"] = 1e9  # outlier
	roles = {
		"customer_id": R.ID, "age": R.NUMERIC, "visits": R.NUMERIC, "income": R.NUMERIC, "score": R.NUMERIC,
		"score_copy": R.NUMERIC, "big": R.NUMERIC, "city": R.CATEGORICAL, "premium": R.BOOLEAN,
		"newsletter": R.BOOLEAN, "signup": R.DATETIME, "comment": R.TEXT, "constant": R.CONSTANT,
		"mixed": R.CATEGORICAL, "price_leak": R.NUMERIC, "churn_leak": R.NUMERIC, "price": R.NUMERIC,
		"churn": R.BOOLEAN, "segment": R.CATEGORICAL,
	}
	targets = {"price": TaskType.REGRESSION, "churn": TaskType.BINARY, "segment": TaskType.MULTICLASS}
	return df, make_schema(df, roles, targets)


def categorical_data(n=240, seed=2):
	rng = np.random.RandomState(seed)
	color = rng.choice(["red", "green", "blue"], n)
	df = pd.DataFrame({
		"color": color,
		"shade": pd.Series(color).map({"red": "warm", "green": "cool", "blue": "cool"}),
		"size": pd.Categorical(rng.choice(["S", "M", "L", None], n)),
		"returned": rng.choice([True, False], n),
		"label": np.where(color == "red", "pos", rng.choice(["pos", "neg"], n)),
	})
	roles = {"color": R.CATEGORICAL, "shade": R.CATEGORICAL, "size": R.CATEGORICAL, "returned": R.BOOLEAN,
	         "label": R.BOOLEAN}
	return df, make_schema(df, roles, {"label": TaskType.BINARY})


def check_results(results):
	for (name, target), res in results.items():
		assert res.status != STATUS_FAILED, (name, target, res.reason)
		json.dumps(res.data)
		json.dumps(res.notes)
		if res.status == STATUS_OK:
			assert CATALOGUE[name][2] in (None, set(res.data)), name
			if name in NESTED:
				for entry in res.data["columns"].values():
					assert set(entry) == NESTED[name], name
			if name == "feature_stats":
				for row in res.data["rows"]:
					assert set(row) == FEATURE_STATS_ROW
		else:
			assert res.reason, (name, target)
			assert res.data == {}


# ---------------------------------------------------------------------------

def test_catalogue_matches_contract():
	specs = A.get_analyses()
	names = [s.name for s in specs]
	assert len(names) == len(set(names))
	assert set(names) == set(CATALOGUE)
	for s in specs:
		flag, per_target, _ = CATALOGUE[s.name]
		assert s.flag == flag and s.per_target == per_target, s.name
		assert s.title and callable(s.run) and callable(s.applicable)


@pytest.fixture(scope="module")
def mixed_results(tmp_path_factory):
	tmp = tmp_path_factory.mktemp("mixed")
	df, schema = mixed_data()
	before = df.copy()
	ctx = make_ctx(tmp, plots=True)
	results = run_all(df, schema, ctx)
	pd.testing.assert_frame_equal(df, before)
	return df, schema, ctx, results


def test_mixed_dataset_contract(mixed_results):
	df, schema, ctx, results = mixed_results
	check_results(results)
	for name in CATALOGUE:
		targets = schema.target_names if CATALOGUE[name][1] else [None]
		for t in targets:
			assert results[(name, t)].status == STATUS_OK, (name, t, results[(name, t)].reason)


def test_mixed_dataset_values(mixed_results):
	df, schema, ctx, results = mixed_results
	ok = lambda n, t=None: results[(n, t)].data
	assert ok("overview")["rows"] == len(df)
	assert ok("overview")["role_counts"]["numeric"] == 9
	missing = ok("missing")["columns"]
	assert missing["income"]["suggested_imputation"] == "median"
	assert missing["signup"]["suggested_imputation"] == "forward-fill or interpolate"
	assert missing["city"]["suggested_imputation"] == "mode"
	assert "visits" in missing  # nullable Int64 with pd.NA
	assert ok("mixed_types")["columns"] == ["mixed"]
	assert "big" in ok("scaling")["columns"]
	assert "income" in ok("outliers")["columns"] and ok("outliers")["method"] == "iqr"
	charts = ok("column_charts")["columns"]
	assert charts["income"]["outliers"] == ok("outliers")["columns"]["income"]["count"]  # chart and table agree
	assert set(charts) == set(schema.columns) - {"customer_id", "comment", "constant"}
	assert {"age", "visits", "income"} <= set(ok("normality")["columns"])
	pairs = {(p["a"], p["b"]) for p in ok("correlation")["high_pairs"]}
	assert ("score", "score_copy") in pairs
	assert ok("vif")["columns"]["score"] > 10
	assert os.path.exists(os.path.join(ctx.output_dir, "covariance_matrix.csv"))
	assert "comment" in ok("text_summary")["columns"]
	words = [w for w, _ in ok("text_summary")["columns"]["comment"]["top_words"]]
	assert "the" not in words and "product" in words

	ts = ok("target_summary", "churn")
	assert ts["task"] == "binary" and ts["n_classes"] == 2
	assert ts["imbalance_ratio"] > 3 and "1" in ts["minority_classes"]
	reg = ok("target_summary", "price")
	assert reg["n_classes"] is None and reg["class_counts"] == {} and reg["n_missing"] == 20

	assert "price_leak" in ok("leakage", "price")["flagged"]
	assert ok("leakage", "price")["metric"] == "r2"
	assert "churn_leak" in ok("leakage", "churn")["flagged"]
	assert ok("leakage", "churn")["metric"] == "balanced_accuracy"
	assert "score" not in ok("leakage", "segment")["flagged"]

	assoc = ok("association", "price")["columns"]
	assert assoc["score"]["test"] == "Spearman" and assoc["city"]["test"] == "Kruskal-Wallis"
	assert assoc["premium"]["test"] == "Spearman"
	assoc_c = ok("association", "churn")["columns"]
	assert assoc_c["score"]["test"] == "Kruskal-Wallis" and assoc_c["city"]["test"] == "Chi-square"
	assert assoc_c["newsletter"]["test"] == "Chi-square"

	imp = ok("feature_importance", "price")["importances"]
	assert list(imp.values()) == sorted(imp.values(), reverse=True)
	assert "signup" in imp and "signup__year" not in imp  # datetime parts aggregated
	assert imp["score"] == imp["score_copy"] == max(imp.values())  # near-copies share the value of their group
	assert "price_leak" not in imp
	test = ok("prediction", "price")
	assert test["metric"] == "mae" and test["verdict"] == "yes" and test["excluded"] == ["price_leak"]
	assert test["time_column"] == "signup"
	assert [m for c in test["columns"] for m in c["members"]].count("score_copy") == 1
	assert ok("prediction", "churn")["excluded"] == ["churn_leak"]
	assert ok("prediction", "segment")["verdict"] in ("no", "unsure")  # random labels


def test_id_and_text_never_features(mixed_results):
	df, schema, ctx, results = mixed_results
	excluded = {"customer_id", "comment", "constant"}
	for t in schema.target_names:
		for name in MODEL_ANALYSES:
			data = results[(name, t)].data
			cols = data.get("columns") or data.get("scores") or data.get("importances") or {}
			cols = {m for c in cols for m in c["members"]} if name == "prediction" else set(cols)
			assert cols and not (cols & excluded), (name, t)
			assert not (cols & set(schema.target_names)), (name, t)


def test_plots_created_relative(mixed_results):
	df, schema, ctx, results = mixed_results
	all_plots = [p for r in results.values() for p in r.plots]
	assert all_plots
	for p in all_plots:
		assert not os.path.isabs(p) and "\\" not in p
		assert os.path.exists(os.path.join(ctx.output_dir, p))
		base = os.path.basename(p)
		assert not any(ch in base for ch in '<>:"|?*() ')
	for name in ("normality", "correlation", "distribution_plots", "dimensionality", "feature_importance"):
		key = (name, "price") if CATALOGUE[name][1] else (name, None)
		assert results[key].plots, name
		assert all(os.path.basename(p).startswith(name + "__") for p in results[key].plots)
	assert any("tsne" in p for p in results[("dimensionality", None)].plots)
	assert results[("target_summary", "churn")].plots and results[("target_summary", "price")].plots
	# sampling notes respect ctx limits
	assert any("sampled 200 of" in n for n in results[("normality", None)].notes)


def test_no_plots_when_disabled(tmp_path):
	df, schema = mixed_data(n=200)
	ctx = make_ctx(tmp_path, plots=False)
	results = run_all(df, schema, ctx)
	check_results(results)
	assert all(not r.plots for r in results.values())
	assert results[("distribution_plots", None)].status == STATUS_SKIPPED
	assert not os.path.exists(ctx.plots_dir) or not os.listdir(ctx.plots_dir)


def test_all_categorical(tmp_path):
	df, schema = categorical_data()
	results = run_all(df, schema, make_ctx(tmp_path, plots=False))
	check_results(results)
	expected_skips = {
		"normality": "no numeric columns", "vif": "needs at least 2 numeric columns",
		"outliers": "no numeric columns", "scaling": "no numeric columns",
		"dimensionality": "needs at least 2 numeric columns", "covariance": "needs at least 2 numeric columns",
		"datetime_summary": "no datetime columns", "text_summary": "no text columns",
	}
	for name, reason in expected_skips.items():
		assert results[(name, None)].status == STATUS_SKIPPED
		assert results[(name, None)].reason == reason
	for name in ("categorical_summary", "categorical_association", "feature_stats"):
		assert results[(name, None)].status == STATUS_OK, name
	pairs = {(p["a"], p["b"]) for p in results[("categorical_association", None)].data["high_pairs"]}
	assert ("color", "shade") in pairs
	for name in ("target_summary",) + MODEL_ANALYSES:
		assert results[(name, "label")].status == STATUS_OK, (name, results[(name, "label")].reason)
	assert results[("association", "label")].data["columns"]["color"]["test"] == "Chi-square"


def test_multiclass_string_target_with_missing(tmp_path):
	df, schema = mixed_data(n=200, seed=5)
	df = df.copy()
	df.loc[df.index[::6], "segment"] = None
	schema = make_schema(df, {c: i.role for c, i in schema.columns.items()}, {"segment": TaskType.MULTICLASS})
	results = run_all(df, schema, make_ctx(tmp_path, plots=False))
	check_results(results)
	ts = results[("target_summary", "segment")].data
	assert ts["n_missing"] == int(df["segment"].isna().sum()) and ts["n_classes"] == 3
	assert set(ts["class_counts"]) == {"gold", "silver", "bronze"}
	for name in MODEL_ANALYSES:
		assert results[(name, "segment")].status == STATUS_OK, name


def test_single_value_target_and_no_features(tmp_path):
	df = pd.DataFrame({"only": ["x"] * 50, "id": range(50), "txt": ["some long text %d" % i for i in range(50)]})
	schema = make_schema(df, {"only": R.CONSTANT, "id": R.ID, "txt": R.TEXT}, {"only": TaskType.NONE})
	results = run_all(df, schema, make_ctx(tmp_path, plots=True))
	check_results(results)
	assert results[("target_summary", "only")].status == STATUS_OK
	for name in MODEL_ANALYSES:
		assert results[(name, "only")].reason == "target task is none (single value)"
	df2, schema2 = df.assign(y=np.arange(50.0)), None
	schema2 = make_schema(df2, {"only": R.CONSTANT, "id": R.ID, "txt": R.TEXT, "y": R.NUMERIC},
	                      {"y": TaskType.REGRESSION})
	spec = {s.name: s for s in A.get_analyses()}
	assert spec["leakage"].applicable(schema2, "y") == "no usable feature columns"
	assert spec["leakage"].run(df2, schema2, "y", make_ctx(tmp_path, plots=False)).status == STATUS_SKIPPED


def test_failures_are_reported_not_raised(tmp_path):
	df, schema = categorical_data(n=50)
	schema.columns["color"].role = R.NUMERIC  # wrong role: strings declared numeric
	spec = {s.name: s for s in A.get_analyses()}
	ctx = make_ctx(tmp_path, plots=False)
	for name in ("normality", "outliers", "feature_stats", "leakage"):
		res = spec[name].run(df, schema, "label" if spec[name].per_target else None, ctx)
		assert res.status in (STATUS_OK, STATUS_SKIPPED, STATUS_FAILED)
		json.dumps(res.data)


def test_safe_name():
	assert P.safe_name('temp (°C) / max: "a"?') == "temp_degC_max_a"


def test_small_p_values_are_never_stored_as_zero(tmp_path):
	x = np.arange(3000.0)
	df = pd.DataFrame({"x": x, "y": x ** 3})
	schema = make_schema(df, {"x": R.NUMERIC, "y": R.NUMERIC}, {"y": TaskType.REGRESSION})
	spec = {s.name: s for s in A.get_analyses()}
	ctx = make_ctx(tmp_path, plots=False)
	p = spec["association"].run(df, schema, "y", ctx).data["columns"]["x"]["p_value"]
	assert 0 < p < 1e-100
	normality = spec["normality"].run(df, schema, None, ctx).data["columns"]["y"]
	assert all(0 < normality[k] < 0.0001 for k in ("shapiro_p", "dagostino_p"))


def test_dates_are_never_flagged_as_leakage(tmp_path):
	n = 300
	day = np.arange(n)
	df = pd.DataFrame({"day": pd.Timestamp("2020-01-01") + pd.to_timedelta(day, unit="D"), "y": day * 2.0 + 0.5})
	schema = make_schema(df, {"day": R.DATETIME, "y": R.NUMERIC}, {"y": TaskType.REGRESSION})
	ctx = AnalysisContext(output_dir=str(tmp_path), plots_dir=str(tmp_path), make_plots=False)
	spec = {s.name: s for s in A.get_analyses()}
	leak = spec["leakage"].run(df, schema, "y", ctx).data
	assert leak["scores"]["day"] > 0.95 and leak["flagged"] == []
	test = spec["prediction"].run(df, schema, "y", ctx).data
	assert test["verdict"] == "yes" and test["time_column"] == "day"


def test_leak_is_excluded_unless_kept_and_reason_when_nothing_is_left(tmp_path):
	rng = np.random.RandomState(0)
	y = rng.normal(size=300)
	df = pd.DataFrame({"copy": y + rng.normal(0, 0.01, 300), "y": y})
	schema = make_schema(df, {"copy": R.NUMERIC, "y": R.NUMERIC}, {"y": TaskType.REGRESSION})
	spec = {s.name: s for s in A.get_analyses()}
	for name in ("prediction", "feature_importance"):  # works without running leakage first
		res = spec[name].run(df, schema, "y", make_ctx(tmp_path, plots=False))
		assert res.status == STATUS_SKIPPED and res.reason.startswith("every usable column gives away the answer (copy)")
	ctx = make_ctx(tmp_path, plots=False)
	ctx.keep_columns = ["copy"]
	assert spec["prediction"].run(df, schema, "y", ctx).data["excluded"] == []


def test_importance_reuses_the_prediction_result(tmp_path, monkeypatch):
	df, schema = categorical_data()
	calls = []
	real = M.run_prediction
	monkeypatch.setattr(M, "run_prediction", lambda *a: calls.append(1) or real(*a))
	spec = {s.name: s for s in A.get_analyses()}
	ctx = make_ctx(tmp_path, plots=False)
	test = spec["prediction"].run(df, schema, "label", ctx).data
	importances = spec["feature_importance"].run(df, schema, "label", ctx).data["importances"]
	assert calls == [1]
	assert importances == {m: c["drop"] for c in test["columns"] for m in c["members"]}


def test_correlation_matrix_keeps_the_most_correlated(tmp_path):
	rng = np.random.RandomState(0)
	df = pd.DataFrame({"n%d" % i: rng.normal(size=200) for i in range(20)})
	df["n19"] = -df["n3"] + rng.normal(0, 0.05, 200)
	schema = make_schema(df, {c: R.NUMERIC for c in df}, {})
	res = {s.name: s for s in A.get_analyses()}["correlation"].run(df, schema, None, make_ctx(tmp_path, plots=False))
	matrix = res.data["matrix"]
	assert len(matrix["columns"]) == 12 and {"n3", "n19"} <= set(matrix["columns"])
	i, j = matrix["columns"].index("n3"), matrix["columns"].index("n19")
	assert matrix["values"][i][j] == matrix["values"][j][i] < -0.9 and matrix["values"][i][i] == 1.0


def test_one_image_per_column_and_no_tsne_for_few_rows(tmp_path):
	df, schema = mixed_data(n=80)
	results = run_all(df, schema, make_ctx(tmp_path, plots=True))
	images = [os.path.basename(p) for p in results[("distribution_plots", None)].plots]
	assert sorted(images) == sorted("distribution_plots__%s.png" % c for c in results[("distribution_plots", None)].data["columns"])
	assert not set(schema.target_names) & set(results[("distribution_plots", None)].data["columns"])
	assert not any("tsne" in p for p in results[("dimensionality", None)].plots)
	assert [os.path.basename(p) for p in results[("correlation", None)].plots] == ["correlation__spearman.png"]
