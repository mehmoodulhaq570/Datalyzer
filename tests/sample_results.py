"""Hand-made Results objects for testing story, console and report without running the analyses.

churn_results()    binary target, the example in docs/mockup.html
price_results()    number target
species_results()  three classes, one column gives away the answer
plain_results()    no target
"""

import json
import os

from datalyzer.contracts import (
	AnalysisResult, ColumnInfo, ColumnRole as R, DatasetSchema, Finding, Results, TargetInfo, TaskType,
)

_HERE = os.path.dirname(__file__)


def _schema(cols, targets, rows):
	columns = {n: ColumnInfo(n, role, dtype, uniq, miss, why) for n, role, dtype, uniq, miss, why in cols}
	return DatasetSchema(columns=columns, targets=targets, n_rows=rows, n_cols=len(columns))


def _ok(name, data, target=None, notes=()):
	return AnalysisResult(name=name, title=name.replace("_", " ").title(), status="ok", target=target,
		data=data, notes=list(notes))


def _results(path, schema, analyses, findings, score):
	return Results(source={"path": path, "file_format": "csv", "encoding": "utf-8", "sep": ",", "warnings": []},
		schema=schema, analyses=analyses, findings=findings, readiness_score=score,
		timestamp="2026-12-28 10:00:00", runtime_seconds=4.2)


def churn_results():
	with open(os.path.join(_HERE, "sample_churn.json"), encoding="utf-8") as f:
		d = json.load(f)
	schema = _schema([
		("customer_id", R.ID, "str", 1500, 0.0, "100% unique string values named like an identifier"),
		("signup_date", R.DATETIME, "str", 1500, 0.0, "100% of sampled values parse as dates"),
		("contract", R.CATEGORICAL, "str", 3, 0.0, "3 distinct string values"),
		("region", R.CATEGORICAL, "str", 5, 3.73, "5 distinct string values"),
		("tenure_months", R.NUMERIC, "int64", 71, 0.0, "71 distinct integer values"),
		("monthly_charges", R.NUMERIC, "float64", 1342, 0.0, "1342 distinct numeric values"),
		("total_charges", R.NUMERIC, "float64", 1496, 0.0, "1496 distinct numeric values"),
		("support_calls", R.CATEGORICAL, "int64", 8, 0.0, "8 distinct values"),
		("income", R.NUMERIC, "float64", 1310, 12.2, "1310 distinct integer values"),
		("churn", R.BOOLEAN, "str", 2, 0.0, "exactly 2 distinct values (No, Yes)"),
	], [TargetInfo("churn", TaskType.BINARY, 0, 2, "2 distinct values (No, Yes) -> binary classification")], 1500)
	return _results("data/churn.csv", schema, [
		_ok("overview", {"rows": 1500, "cols": 10, "memory_mb": 0.15, "duplicate_rows": 0,
			"role_counts": {"numeric": 4, "categorical": 3, "boolean": 1, "datetime": 1, "id": 1}}),
		_ok("missing", {"columns": {
			"region": {"count": 56, "pct": 3.73, "suggested_imputation": "mode"},
			"income": {"count": 183, "pct": 12.2, "suggested_imputation": "median"}}}),
		_ok("column_charts", {"columns": d["column_charts"]}),
		_ok("correlation", {"method": "spearman", "high_pairs": [], "threshold": 0.9, "matrix": {
			"columns": ["tenure_months", "monthly_charges", "total_charges", "income"],
			"values": [[1.0, 0.01, 0.86, -0.08], [0.01, 1.0, 0.44, 0.04],
				[0.86, 0.44, 1.0, -0.05], [-0.08, 0.04, -0.05, 1.0]]}}),
		_ok("vif", {"columns": {"tenure_months": 8.36, "monthly_charges": 3.57, "total_charges": 10.99, "income": 1.01}}),
		AnalysisResult("text_summary", "Text Summary", "skipped", reason="no text columns"),
		_ok("target_summary", {"task": "binary", "n_missing": 0, "n_classes": 2, "class_counts": {"No": 971, "Yes": 529},
			"imbalance_ratio": 1.8355, "minority_classes": {}}, "churn"),
		_ok("prediction", {"metric": "balanced_accuracy", "score": 0.685, "guess": 0.5, "score_std": 0.021, "gain": 0.37,
			"verdict": "yes", "rows_used": 1500, "folds": 5, "excluded": [], "time_column": "signup_date",
			"columns": d["prediction"]}, "churn"),
		_ok("target_by_column", {"kind": "classes", "classes": ["No", "Yes"], "focus": "Yes", "overall": [0.647, 0.353],
			"columns": d["target_by_column"]}, "churn"),
	], [
		Finding("warning", "missing", "Column 'income' has 12.2% missing values (183 rows).",
			"183 rows (12.2%) have no value. Use the median, worked out from the training rows only.", ["income"],
			title="Fill the gaps in income", short="12.2% missing. Fill with the median"),
		Finding("warning", "multicollinearity", "'total_charges' repeats 'tenure_months'.",
			"It is mostly explained by other columns, and scrambling it does not lower accuracy.", ["total_charges"],
			title="Remove total_charges", short="Repeats tenure_months. Remove it"),
		Finding("info", "id_column", "Column 'customer_id' looks like an identifier.", "Keep it only for joining.",
			["customer_id"]),
	], 90)


def price_results():
	schema = _schema([
		("area", R.NUMERIC, "float64", 400, 0.0, "400 distinct numeric values"),
		("district", R.CATEGORICAL, "str", 3, 0.0, "3 distinct string values"),
		("price", R.NUMERIC, "float64", 480, 0.0, "480 distinct numeric values"),
	], [TargetInfo("price", TaskType.REGRESSION, 0, None, "non-integer numeric values -> regression")], 500)
	group = lambda l, n, m: {"label": l, "n": n, "mean": m * 1.04, "q1": m * 0.8, "median": m, "q3": m * 1.25}
	return _results("homes.csv", schema, [
		_ok("overview", {"rows": 500, "cols": 3, "memory_mb": 0.01, "duplicate_rows": 0, "role_counts": {"numeric": 2, "categorical": 1}}),
		_ok("missing", {"columns": {}}),
		_ok("column_charts", {"columns": {
			"area": {"kind": "histogram", "scale": "linear", "edges": [40, 80, 120, 160, 200], "counts": [120, 200, 130, 50],
				"median": 104.0, "outliers": 0},
			"district": {"kind": "bars", "labels": ["Centre", "Harbour", "North"], "counts": [210, 170, 120], "other": 0, "n_unique": 3},
			"price": {"kind": "histogram", "scale": "log", "edges": [90000, 180000, 360000, 720000, 1440000],
				"counts": [90, 250, 130, 30], "median": 265000.0, "outliers": 14}}}),
		_ok("target_summary", {"task": "regression", "n_missing": 0, "n_classes": None, "class_counts": {},
			"imbalance_ratio": None, "minority_classes": {}}, "price"),
		_ok("prediction", {"metric": "mae", "score": 31250.0, "guess": 98400.0, "score_std": 1900.0, "gain": 0.682,
			"verdict": "yes", "rows_used": 500, "folds": 5, "excluded": [], "time_column": None, "columns": [
				{"name": "area", "members": ["area"], "drop": 0.71, "drop_std": 0.04, "status": "matters", "repeats": None},
				{"name": "district", "members": ["district"], "drop": 0.22, "drop_std": 0.03, "status": "matters", "repeats": None}]}, "price"),
		_ok("target_by_column", {"kind": "number", "overall": 265000.0, "columns": {
			"area": {"groups": [group("40-80", 120, 160000.0), group("80-120", 200, 240000.0), group("120-160", 130, 340000.0), group("160-200", 50, 510000.0)]},
			"district": {"groups": [group("Centre", 210, 330000.0), group("Harbour", 170, 260000.0), group("North", 120, 190000.0)]}}}, "price"),
	], [], 100)


def species_results():
	names = ["Adelie", "Chinstrap", "Gentoo"]
	schema = _schema([
		("bill_length", R.NUMERIC, "float64", 164, 0.6, "164 distinct numeric values"),
		("flipper_length", R.NUMERIC, "float64", 55, 0.6, "55 distinct numeric values"),
		("body_mass", R.NUMERIC, "float64", 94, 0.6, "94 distinct numeric values"),
		("species_code", R.CATEGORICAL, "int64", 3, 0.0, "3 distinct values"),
		("species", R.CATEGORICAL, "str", 3, 0.0, "3 distinct string values"),
	], [TargetInfo("species", TaskType.MULTICLASS, 0, 3, "3 distinct non-numeric labels")], 344)
	return _results("penguins.csv", schema, [
		_ok("overview", {"rows": 344, "cols": 5, "memory_mb": 0.02, "duplicate_rows": 0, "role_counts": {"numeric": 3, "categorical": 2}}),
		_ok("missing", {"columns": {}}),
		_ok("column_charts", {"columns": {
			"bill_length": {"kind": "histogram", "scale": "linear", "edges": [32, 39, 46, 53, 60], "counts": [102, 120, 112, 8], "median": 44.5, "outliers": 0},
			"flipper_length": {"kind": "histogram", "scale": "linear", "edges": [172, 187, 202, 217, 232], "counts": [84, 128, 88, 42], "median": 197.0, "outliers": 0},
			"body_mass": {"kind": "histogram", "scale": "linear", "edges": [2700, 3600, 4500, 5400, 6300], "counts": [86, 140, 85, 31], "median": 4050.0, "outliers": 0},
			"species_code": {"kind": "bars", "labels": ["1", "2", "3"], "counts": [152, 68, 124], "other": 0, "n_unique": 3},
			"species": {"kind": "bars", "labels": names, "counts": [152, 68, 124], "other": 0, "n_unique": 3}}}),
		_ok("target_summary", {"task": "multiclass", "n_missing": 0, "n_classes": 3,
			"class_counts": {"Adelie": 152, "Gentoo": 124, "Chinstrap": 68}, "imbalance_ratio": 2.2, "minority_classes": {"Chinstrap": 19.8}}, "species"),
		_ok("prediction", {"metric": "balanced_accuracy", "score": 0.968, "guess": 0.333, "score_std": 0.015, "gain": 0.952,
			"verdict": "yes", "rows_used": 344, "folds": 5, "excluded": ["species_code"], "time_column": None, "columns": [
				{"name": "bill_length", "members": ["bill_length"], "drop": 0.28, "drop_std": 0.03, "status": "matters", "repeats": None},
				{"name": "flipper_length", "members": ["flipper_length", "body_mass"], "drop": 0.19, "drop_std": 0.03, "status": "matters", "repeats": None}]}, "species"),
		_ok("target_by_column", {"kind": "classes", "classes": names, "focus": None, "overall": [0.442, 0.198, 0.36], "columns": {
			"bill_length": {"groups": [{"label": "32-39", "n": 102, "counts": [101, 0, 1]}, {"label": "39-46", "n": 120, "counts": [50, 9, 61]}, {"label": "46-60", "n": 122, "counts": [1, 59, 62]}]},
			"flipper_length": {"groups": [{"label": "172-190", "n": 110, "counts": [90, 20, 0]}, {"label": "190-206", "n": 110, "counts": [62, 47, 1]}, {"label": "206-232", "n": 124, "counts": [0, 1, 123]}]}}}, "species"),
	], [
		Finding("critical", "leakage", "'species_code' predicts 'species' alone.",
			"It predicts species almost perfectly alone. Remove it unless you know it before the answer.",
			["species_code"], "species", title="Remove species_code", short="Gives away the answer. Remove it"),
	], 85)


def plain_results():
	r = churn_results()
	r.schema.targets = []
	r.analyses = [a for a in r.analyses if a.target is None]
	return r
