"""
Deterministic dataset generators ("workcases") for the end-to-end test suite.

Every generator returns a :class:`Workcase` holding a pandas DataFrame, the
target column names to analyse, and an ``expect`` dict describing what the
finished pipeline should conclude about the data. All randomness comes from
``numpy.random.default_rng`` with a fixed per-case seed, so every call returns
exactly the same frame.

``expect`` keys (all optional):
	rows               int: number of rows in the generated frame
	roles              {column: ColumnRole value}   expected schema role
	tasks              {target: TaskType value}      expected detected task
	n_classes          {target: int}
	target_missing     {target: int}                 expected TargetInfo.n_missing
	minority           {target: [class label, ...]}  in target_summary.minority_classes
	leakage_flagged    {target: [column, ...]}       in leakage.data["flagged"]
	findings           [(category substring, min severity or None), ...]
	ok                 [(analysis name, target or None), ...] must have status ok
	skipped            [analysis name, ...]          dataset-level, must be skipped
	profiling          True: no targets in the schema, no per-target analyses
	warning_mentions   [text, ...]                   must appear in a schema/load warning
	converted          [column, ...]                 loader must parse these to numbers
	renamed            True: loader must report renamed_columns
	accent_values      {column: value}               value must survive load (encodings)

Only pandas/numpy are imported here, so the generators work before the rest of
the package exists.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# File formats
# ---------------------------------------------------------------------------

# fmt name -> file extension
FORMAT_EXTENSIONS = {
	"csv": "csv",
	"semicolon": "csv",
	"tsv": "tsv",
	"pipe": "txt",
	"cp1252": "csv",
	"utf8_bom": "csv",
	"xlsx": "xlsx",
	"parquet": "parquet",
	"json": "json",
	"jsonl": "jsonl",
}
FORMATS = tuple(FORMAT_EXTENSIONS)

# Excel files get two sheets; the data lives on the SECOND one, selected by name.
EXCEL_INFO_SHEET = "Info"
EXCEL_DATA_SHEET = "Data"

# Delimited text formats: fmt -> (sep, encoding)
_DELIMITED = {
	"csv": (",", "utf-8"),
	"semicolon": (";", "utf-8"),
	"tsv": ("\t", "utf-8"),
	"pipe": ("|", "utf-8"),
	"cp1252": (",", "cp1252"),
	"utf8_bom": (",", "utf-8-sig"),
}


@dataclass
class Workcase:
	name: str
	df: pd.DataFrame
	targets: List[str]
	expect: Dict[str, Any] = field(default_factory=dict)
	default_fmt: str = "csv"
	description: str = ""

	def write(self, tmp_path, fmt: Optional[str] = None, **kw) -> str:
		"""Write the frame to ``tmp_path`` in format ``fmt`` and return the file path.

		Extra keyword arguments are passed to the underlying pandas writer.
		"""
		fmt = fmt or self.default_fmt
		if fmt not in FORMAT_EXTENSIONS:
			raise ValueError("unknown format %r (known: %s)" % (fmt, ", ".join(FORMATS)))
		directory = str(tmp_path)
		os.makedirs(directory, exist_ok=True)
		path = os.path.join(directory, "%s_%s.%s" % (self.name, fmt, FORMAT_EXTENSIONS[fmt]))
		df = self.df
		if fmt in _DELIMITED:
			sep, encoding = _DELIMITED[fmt]
			opts = dict(sep=sep, encoding=encoding, index=False)
			opts.update(kw)
			df.to_csv(path, **opts)
		elif fmt == "xlsx":
			info = pd.DataFrame({
				"key": ["dataset", "rows", "note"],
				"value": [self.name, str(len(df)), "the data is on sheet '%s'" % EXCEL_DATA_SHEET],
			})
			with pd.ExcelWriter(path, engine="openpyxl") as writer:
				info.to_excel(writer, sheet_name=EXCEL_INFO_SHEET, index=False)
				df.to_excel(writer, sheet_name=EXCEL_DATA_SHEET, index=False, **kw)
		elif fmt == "parquet":
			df.to_parquet(path, index=False, **kw)
		elif fmt == "json":
			opts = dict(orient="records", force_ascii=False)
			opts.update(kw)
			df.to_json(path, **opts)
		elif fmt == "jsonl":
			opts = dict(orient="records", lines=True, force_ascii=False)
			opts.update(kw)
			df.to_json(path, **opts)
		return path

	def load_options(self, fmt: Optional[str] = None) -> Dict[str, Any]:
		"""Keyword arguments for ``LoadOptions`` needed to read ``fmt`` back.

		Separator and encoding are deliberately NOT given: the loader must
		auto-detect them. Only the Excel sheet name is required.
		"""
		fmt = fmt or self.default_fmt
		if fmt == "xlsx":
			return {"sheet": EXCEL_DATA_SHEET}
		return {}


def read_with_pandas(path: str, fmt: str) -> pd.DataFrame:
	"""Read a file written by :meth:`Workcase.write` using plain pandas."""
	if fmt in _DELIMITED:
		sep, encoding = _DELIMITED[fmt]
		return pd.read_csv(path, sep=sep, encoding=encoding)
	if fmt == "xlsx":
		return pd.read_excel(path, sheet_name=EXCEL_DATA_SHEET, engine="openpyxl")
	if fmt == "parquet":
		return pd.read_parquet(path)
	if fmt == "json":
		return pd.read_json(path, orient="records", encoding="utf-8")
	if fmt == "jsonl":
		return pd.read_json(path, orient="records", lines=True, encoding="utf-8")
	raise ValueError("unknown format %r" % fmt)


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

def regression_numeric() -> Workcase:
	rng = np.random.default_rng(101)
	n = 400
	x_int32 = rng.integers(0, 1000, n).astype("int32")
	x_float32 = rng.normal(50, 10, n).astype("float32")
	nullable_vals = rng.integers(0, 500, n)
	x_nullable = pd.array(nullable_vals, dtype="Int64")
	x_nullable[rng.choice(n, 20, replace=False)] = pd.NA
	x_float = rng.normal(0, 1, n)
	y = 0.01 * x_int32 + 0.3 * x_float32.astype(float) + 2.0 * x_float + 0.004 * nullable_vals + rng.normal(0, 2, n)
	df = pd.DataFrame({
		"x_int32": x_int32,
		"x_float32": x_float32,
		"x_nullable": x_nullable,
		"x_float": x_float,
		"y": y,
	})
	return Workcase(
		name="regression_numeric",
		df=df,
		targets=["y"],
		default_fmt="parquet",  # keeps int32 / float32 / Int64 dtypes through the file
		description="numeric features with int32, float32 and nullable Int64; continuous target",
		expect={
			"rows": n,
			"roles": {"x_int32": "numeric", "x_float32": "numeric", "x_nullable": "numeric", "x_float": "numeric"},
			"tasks": {"y": "regression"},
			"ok": [("target_summary", "y"), ("association", "y"), ("feature_importance", "y"), ("normality", None)],
		},
	)


def binary_imbalanced() -> Workcase:
	rng = np.random.default_rng(202)
	n_no, n_yes = 400, 20
	n = n_no + n_yes
	label = np.array(["no"] * n_no + ["yes"] * n_yes)
	rng.shuffle(label)
	is_yes = label == "yes"
	df = pd.DataFrame({
		"f1": rng.normal(0, 1, n) + 1.5 * is_yes,
		"f2": rng.normal(10, 3, n),
		"f3": rng.exponential(2.0, n),
		"segment": rng.choice(["retail", "smb", "enterprise"], n),
		"subscribed": label,
	})
	return Workcase(
		name="binary_imbalanced",
		df=df,
		targets=["subscribed"],
		description="1:20 imbalanced yes/no target",
		expect={
			"rows": n,
			"roles": {"f1": "numeric", "segment": "categorical"},
			"tasks": {"subscribed": "binary"},
			"n_classes": {"subscribed": 2},
			"minority": {"subscribed": ["yes"]},
			"findings": [("imbalanc", "warning")],
			"ok": [("target_summary", "subscribed")],
		},
	)


def multiclass_text_labels() -> Workcase:
	rng = np.random.default_rng(303)
	n = 400
	classes = np.array(["cat", "dog", "bird", "fish"])
	idx = rng.choice(4, n, p=[0.3, 0.3, 0.2, 0.2])
	df = pd.DataFrame({
		"weight": rng.normal(5, 1, n) + idx * 2.0,
		"length": rng.normal(30, 5, n) - idx * 3.0,
		"age": rng.integers(1, 15, n) + rng.integers(0, 40, n),
		"habitat": rng.choice(["indoor", "outdoor", "water"], n),
		"species": classes[idx],
	})
	return Workcase(
		name="multiclass_text_labels",
		df=df,
		targets=["species"],
		description="4 string classes",
		expect={
			"rows": n,
			"roles": {"weight": "numeric", "habitat": "categorical"},
			"tasks": {"species": "multiclass"},
			"n_classes": {"species": 4},
			"ok": [("target_summary", "species"), ("association", "species")],
		},
	)


def integer_grade_target() -> Workcase:
	rng = np.random.default_rng(404)
	n = 300
	grade = np.repeat(np.arange(50, 80), 10)  # 30 distinct integers, 10 rows each
	rng.shuffle(grade)
	df = pd.DataFrame({
		"study_hours": np.round((grade - 50) / 3.0 + rng.normal(0, 1.5, n), 2),
		"attendance": np.round(rng.uniform(50, 100, n), 1),
		"rating": rng.integers(1, 4, n),  # ints with exactly 3 values -> categorical
		"grade": grade,
	})
	return Workcase(
		name="integer_grade_target",
		df=df,
		targets=["grade"],
		description="integer target with 30 distinct values (regression), int feature with 3 values (categorical)",
		expect={
			"rows": n,
			"roles": {"study_hours": "numeric", "attendance": "numeric", "rating": "categorical"},
			"tasks": {"grade": "regression"},
		},
	)


def categorical_only() -> Workcase:
	rng = np.random.default_rng(505)
	n = 360
	color = rng.choice(["red", "green", "blue", "yellow"], n)
	label = np.where(color == "red", "high", np.where(color == "blue", "low", "mid"))
	flip = rng.random(n) < 0.3
	label = np.where(flip, rng.choice(["low", "mid", "high"], n), label)
	df = pd.DataFrame({
		"color": color,
		"size": rng.choice(["S", "M", "L"], n),
		"shape": rng.choice(["circle", "square", "triangle", "star", "hexagon"], n),
		"region": rng.choice(["north", "south", "east", "west", "central", "coastal"], n),
		"label": label,
	})
	return Workcase(
		name="categorical_only",
		df=df,
		targets=["label"],
		description="only string features and a categorical target",
		expect={
			"rows": n,
			"roles": {"color": "categorical", "size": "categorical", "shape": "categorical", "region": "categorical"},
			"tasks": {"label": "multiclass"},
			"n_classes": {"label": 3},
			# numeric-only analyses must be skipped with a reason, never failed
			"skipped": ["normality", "vif", "covariance", "dimensionality", "outliers", "scaling", "correlation"],
			"ok": [("target_summary", "label"), ("categorical_summary", None)],
		},
	)


_WORDS = (
	"great service fast delivery product quality price support friendly late broken "
	"refund helpful staff app website easy confusing checkout recommend again never "
	"slow excellent average package arrived damaged happy disappointed order"
).split()


def mixed_roles() -> Workcase:
	rng = np.random.default_rng(606)
	n = 400
	# a pool of 120 long free-text comments, sampled with replacement
	pool = []
	for _ in range(120):
		k = int(rng.integers(8, 16))
		pool.append(" ".join(rng.choice(_WORDS, k)).capitalize() + ".")
	comment = [pool[i] for i in rng.integers(0, len(pool), n)]
	signup = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
	mostly_empty = np.full(n, np.nan)
	filled = rng.choice(n, 20, replace=False)  # 95% empty
	mostly_empty[filled] = np.round(rng.normal(100, 20, 20), 2)
	age = rng.integers(18, 80, n)
	income = np.round(rng.lognormal(10.5, 0.4, n), 2)
	is_active = rng.random(n) < 0.6
	df = pd.DataFrame({
		"customer_id": ["CUST-%05d" % i for i in range(1, n + 1)],
		"signup_date": signup.strftime("%Y-%m-%d"),
		"is_active": is_active,
		"city": rng.choice(["Lahore", "Karachi", "Islamabad", "Multan", "Quetta"], n),
		"comment": comment,
		"source": ["web"] * n,
		"legacy_score": mostly_empty,
		"age": age,
		"income": income,
		"lifetime_value": np.round(0.02 * income + 5 * is_active + rng.normal(0, 30, n), 2),
	})
	return Workcase(
		name="mixed_roles",
		df=df,
		targets=["lifetime_value"],
		description="one column for every schema role",
		expect={
			"rows": n,
			"roles": {
				"customer_id": "id",
				"signup_date": "datetime",
				"is_active": "boolean",
				"city": "categorical",
				"comment": "text",
				"source": "constant",
				"legacy_score": "empty",
				"age": "numeric",
				"income": "numeric",
			},
			"tasks": {"lifetime_value": "regression"},
			"findings": [("id", None)],
			"ok": [("datetime_summary", None), ("text_summary", None), ("categorical_summary", None)],
		},
	)


def missing_target() -> Workcase:
	rng = np.random.default_rng(707)
	n = 400
	area = rng.uniform(40, 250, n)
	rooms = rng.integers(1, 7, n) + rng.integers(0, 3, n)
	district = rng.choice(["A", "B", "C", "D"], n)
	price = 1500 * area + 8000 * rooms + rng.normal(0, 20000, n)
	price[rng.choice(n, 40, replace=False)] = np.nan  # 10% missing
	df = pd.DataFrame({
		"area": np.round(area, 1),
		"rooms": rooms,
		"age_years": rng.integers(0, 60, n),
		"district": district,
		"price": np.round(price, 0),
	})
	return Workcase(
		name="missing_target",
		df=df,
		targets=["price"],
		description="10% of target values missing",
		expect={
			"rows": n,
			"tasks": {"price": "regression"},
			"target_missing": {"price": 40},
			"findings": [("missing", None)],
			"ok": [
				("target_summary", "price"), ("association", "price"),
				("feature_importance", "price"), ("mutual_info", "price"),
			],
		},
	)


def planted_leakage() -> Workcase:
	rng = np.random.default_rng(808)
	n = 400
	revenue = rng.normal(1000, 200, n)
	df = pd.DataFrame({
		"visits": rng.poisson(30, n) + rng.integers(0, 50, n),
		"ad_spend": np.round(rng.uniform(0, 500, n), 2),
		"channel": rng.choice(["email", "search", "social"], n),
		"revenue_copy": revenue + rng.normal(0, 0.5, n),  # target + tiny noise
		"revenue": revenue,
	})
	return Workcase(
		name="planted_leakage",
		df=df,
		targets=["revenue"],
		description="a feature equal to the target plus tiny noise",
		expect={
			"rows": n,
			"tasks": {"revenue": "regression"},
			"leakage_flagged": {"revenue": ["revenue_copy"]},
			"findings": [("leak", "warning")],
		},
	)


def profiling_only() -> Workcase:
	rng = np.random.default_rng(909)
	n = 300
	df = pd.DataFrame({
		"height": np.round(rng.normal(170, 10, n), 1),
		"weight": np.round(rng.normal(70, 12, n), 1),
		"steps": rng.integers(1000, 20000, n),
		"team": rng.choice(["red", "blue", "green"], n),
		"member": rng.random(n) < 0.5,
	})
	return Workcase(
		name="profiling_only",
		df=df,
		targets=[],
		description="no targets: dataset profiling only",
		expect={
			"rows": n,
			"profiling": True,
			"roles": {"height": "numeric", "team": "categorical", "member": "boolean"},
			"ok": [("overview", None), ("missing", None)],
		},
	)


def multi_target() -> Workcase:
	rng = np.random.default_rng(1010)
	n = 400
	size = rng.uniform(10, 100, n)
	quality = rng.integers(1, 11, n) + rng.integers(0, 10, n)
	region = rng.choice(["east", "west", "south"], n)
	price = 20 * size + 50 * quality + rng.normal(0, 150, n)
	sold = (price + rng.normal(0, 300, n) > np.median(price)).astype(int)
	df = pd.DataFrame({
		"size": np.round(size, 2),
		"quality": quality,
		"region": region,
		"price": np.round(price, 2),
		"sold": sold,
	})
	return Workcase(
		name="multi_target",
		df=df,
		targets=["price", "sold"],
		description="two targets: one regression, one binary",
		expect={
			"rows": n,
			"tasks": {"price": "regression", "sold": "binary"},
			"n_classes": {"sold": 2},
		},
	)


def numbers_as_text() -> Workcase:
	rng = np.random.default_rng(1111)
	n = 300
	revenue = rng.integers(1000, 500000, n)
	price = rng.uniform(1, 300, n)
	growth = rng.normal(5, 8, n)
	units = rng.integers(1, 1000, n)
	df = pd.DataFrame({
		"revenue": ["{:,}".format(int(v)) for v in revenue],      # "1,234"
		"price": ["${:.2f}".format(v) for v in price],            # "$5.00"
		"growth": ["{:.1f}%".format(v) for v in growth],          # "12.0%"
		"units": units,
		"profit": np.round(0.1 * revenue - 2 * price * units / 10 + rng.normal(0, 500, n), 2),
	})
	return Workcase(
		name="numbers_as_text",
		df=df,
		targets=["profit"],
		description="numbers stored as text with thousands separators, currency and percent signs",
		expect={
			"rows": n,
			"roles": {"revenue": "numeric", "price": "numeric", "growth": "numeric", "units": "numeric"},
			"tasks": {"profit": "regression"},
			"converted": ["revenue", "price", "growth"],
		},
	)


MESSY_COLUMNS = [" age ", "income ", "income", "", "city", "city", "target"]


def messy_headers() -> Workcase:
	rng = np.random.default_rng(1212)
	n = 250
	data = [
		rng.integers(18, 70, n),
		np.round(rng.normal(50000, 9000, n), 2),
		np.round(rng.normal(52000, 9000, n), 2),
		rng.integers(0, 100, n),
		rng.choice(["Paris", "Lyon", "Nice"], n),
		rng.choice(["Rome", "Milan", "Turin", "Naples"], n),
		np.round(rng.normal(0, 1, n), 4),
	]
	df = pd.DataFrame(dict(enumerate(data)))
	df.columns = list(MESSY_COLUMNS)  # whitespace, near-duplicates, a blank and an exact duplicate
	return Workcase(
		name="messy_headers",
		df=df,
		targets=["target"],
		description="headers with surrounding spaces, duplicates and a blank name",
		expect={
			"rows": n,
			"renamed": True,
			"tasks": {"target": "regression"},
		},
	)


def format_base() -> Workcase:
	rng = np.random.default_rng(1313)
	n = 240
	x1 = np.round(rng.normal(0, 1, n), 4)
	df = pd.DataFrame({
		"id": np.arange(1, n + 1),
		"région": rng.choice(["Île-de-France", "Bretagne", "Provence", "Normandie"], n),
		"ville": rng.choice(["Montréal", "Québec", "Genève", "Orléans", "Besançon"], n),
		"x1": x1,
		"x2": rng.integers(0, 200, n),
		"étiquette": np.where(x1 + rng.normal(0, 0.8, n) > 0, "oui", "non"),
	})
	return Workcase(
		name="format_base",
		df=df,
		targets=["étiquette"],
		description="small dataset with accented headers/values, written in every file format",
		expect={
			"rows": n,
			"tasks": {"étiquette": "binary"},
			"roles": {"x1": "numeric", "ville": "categorical"},
			"accent_values": {"ville": "Montréal", "région": "Île-de-France"},
		},
	)


def tiny() -> Workcase:
	rng = np.random.default_rng(1414)
	n = 15
	t = np.array([0] * 8 + [1] * 7)
	rng.shuffle(t)
	df = pd.DataFrame({
		"a": np.round(rng.normal(0, 1, n), 3),
		"b": np.round(rng.uniform(0, 10, n), 3),
		"c": rng.choice(["x", "y", "z"], n),
		"t": t,
	})
	return Workcase(
		name="tiny",
		df=df,
		targets=["t"],
		description="15 rows: everything must adapt or skip, nothing may crash",
		expect={
			"rows": n,
			"tasks": {"t": "binary"},
		},
	)


def wrong_target() -> Workcase:
	rng = np.random.default_rng(1515)
	n = 200
	df = pd.DataFrame({
		"temperature": np.round(rng.normal(20, 5, n), 1),
		"humidity": np.round(rng.uniform(20, 90, n), 1),
		"station": rng.choice(["s1", "s2", "s3", "s4"], n),
		"outcome": np.round(rng.normal(0, 1, n), 3),
	})
	return Workcase(
		name="wrong_target",
		df=df,
		targets=["no_such_column"],
		description="target name not in the data: profiling mode with a warning, no guessing",
		expect={
			"rows": n,
			"profiling": True,
			"warning_mentions": ["no_such_column"],
		},
	)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

GENERATORS: Dict[str, Callable[[], Workcase]] = {
	"regression_numeric": regression_numeric,
	"binary_imbalanced": binary_imbalanced,
	"multiclass_text_labels": multiclass_text_labels,
	"integer_grade_target": integer_grade_target,
	"categorical_only": categorical_only,
	"mixed_roles": mixed_roles,
	"missing_target": missing_target,
	"planted_leakage": planted_leakage,
	"profiling_only": profiling_only,
	"multi_target": multi_target,
	"numbers_as_text": numbers_as_text,
	"messy_headers": messy_headers,
	"format_base": format_base,
	"tiny": tiny,
	"wrong_target": wrong_target,
}

CASE_NAMES = tuple(GENERATORS)


def get_case(name: str) -> Workcase:
	return GENERATORS[name]()


def all_workcases() -> List[Workcase]:
	return [factory() for factory in GENERATORS.values()]
