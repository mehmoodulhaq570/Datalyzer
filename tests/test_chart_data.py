"""The numbers behind the charts, checked against counts made in another way."""

import numpy as np
import pandas as pd
import pytest

from datalyzer import chart_data as C
from datalyzer import stats as S
from datalyzer.contracts import ColumnRole as R, SchemaOverrides
from datalyzer.schema import infer_schema

RNG = np.random.RandomState(0)


def groups_of(values, role):
	s = pd.Series(values)
	g = C.column_groups(s, role)
	counts = np.bincount(g.codes[g.codes >= 0], minlength=len(g.labels))
	return list(zip(g.labels, counts.tolist()))


# --- outliers ---------------------------------------------------------------

def test_iqr_rule():
	s = pd.Series(list(range(1, 12)) + [100, -50])
	info = S.iqr_outliers(s)
	assert info["count"] == 2 and set(info["examples"]) == {100.0, -50.0}
	assert info["low"] == -6.0 and info["high"] == 18.0 and info["pct"] == pytest.approx(200 / 13, abs=1e-3)


def test_iqr_of_zero_flags_nothing():
	info = S.iqr_outliers(pd.Series([0] * 80 + list(range(1, 21))))
	assert info["count"] == 0 and info["low"] is None


def test_small_numbers_keep_their_digits():
	assert S.clean_value({"a": 1.23456e-9, "b": 1234.56789, "c": 0.0}) == {"a": 1.235e-9, "b": 1234.5679, "c": 0.0}
	assert S.pnum(0.0) > 0


# --- one column -------------------------------------------------------------

@pytest.mark.parametrize("values", [
	RNG.normal(size=500), RNG.exponential(size=2000), np.exp(RNG.normal(10, 1.2, 1500)), RNG.randint(1, 72, 1500),
	RNG.randint(0, 100000, 300), RNG.normal(1e-6, 1e-7, 400), -np.exp(RNG.normal(size=300)), RNG.poisson(40, 25),
	np.round(np.exp(RNG.normal(3, 1.5, 900))) + 1,
])
def test_histogram_counts_every_row_in_10_to_30_bins(values):
	chart = C.number_chart(values)
	edges, counts = np.array(chart["edges"]), chart["counts"]
	assert chart["kind"] == "histogram" and len(edges) == len(counts) + 1
	assert (np.diff(edges) > 0).all() and edges[0] <= values.min() and edges[-1] >= values.max()
	assert sum(counts) == len(values)
	assert len(counts) <= 30 and (chart["scale"] == "log" or len(counts) >= 10)
	assert chart["median"] == np.median(values)
	if chart["scale"] == "linear":
		step = edges[1] - edges[0]
		assert float("{:.3g}".format(step / 10 ** np.floor(np.log10(step) + 1e-9))) in (1, 2, 2.5, 5)
		assert np.allclose(np.diff(edges), step)


def test_log_scale_only_for_positive_and_very_skewed():
	skewed = np.exp(RNG.normal(0, 1.5, 1000))
	assert C.number_chart(skewed)["scale"] == "log"
	assert C.number_chart(np.append(skewed, 0.0))["scale"] == "linear"
	assert C.number_chart(-skewed)["scale"] == "linear"
	assert C.number_chart(RNG.uniform(1, 5, 1000))["scale"] == "linear"


def test_few_values_become_bars_in_number_order():
	chart = C.number_chart(np.array([800, 1000, 900, 1000, np.nan, 850.5]))
	assert chart == {"kind": "bars", "labels": ["800", "850.5", "900", "1000"], "counts": [1, 1, 1, 2], "other": 0, "n_unique": 4}


def test_bars_order_and_other():
	s = pd.Series(["a"] * 3 + ["b"] * 9 + ["c"] * 5)
	assert C.label_chart(s, R.CATEGORICAL)["labels"] == ["b", "c", "a"]
	assert C.label_chart(pd.Series([10, 9, 9, 2, 10, 10]), R.CATEGORICAL)["labels"] == ["2", "9", "10"]
	assert C.label_chart(pd.Series(["Yes", "Yes", "No"]), R.BOOLEAN)["labels"] == ["No", "Yes"]
	assert C.label_chart(pd.Series([True, True, False]), R.BOOLEAN)["labels"] == ["False", "True"]
	assert C.label_chart(pd.Series([1.0, 0.0, np.nan, 1.0]), R.BOOLEAN)["labels"] == ["0", "1"]
	assert C.label_chart(pd.Series(["high", "low", "medium", "low"]), R.CATEGORICAL)["labels"] == ["low", "medium", "high"]
	many = pd.Series(["v%02d" % i for i in range(40) for _ in range(i + 1)])
	chart = C.label_chart(many, R.CATEGORICAL)
	assert len(chart["labels"]) == 12 and chart["n_unique"] == 40 and sum(chart["counts"]) + chart["other"] == len(many)


@pytest.mark.parametrize("start,days,first,n", [
	("2022-01-01", 1500, "2022", 5), ("2023-11-05", 300, "Nov 2023", 10), ("2024-03-04", 10, "4 Mar", 10),
	("1978-10-26", 14000, "1975-1979", None), ("2019-02-28", 32, "25 Feb", 5),
])
def test_dates(start, days, first, n):
	s = pd.Series(pd.date_range(start, periods=days))
	chart = C.date_chart(s)
	assert chart["labels"][0] == first or n is None
	assert sum(chart["counts"]) == days and len(chart["labels"]) == len(chart["counts"]) <= 24
	assert n is None or len(chart["labels"]) == n
	assert len(set(chart["labels"])) == len(chart["labels"])


def test_date_gaps_stay_visible():
	s = pd.Series(pd.to_datetime(["2020-01-05", "2020-04-05", None]))
	assert C.date_chart(s) == {"kind": "dates", "labels": ["Jan 2020", "Feb 2020", "Mar 2020", "Apr 2020"], "counts": [1, 0, 0, 1]}


def test_hours_and_time_zones():
	s = pd.Series(pd.date_range("2024-01-01 08:00", periods=6, freq="h", tz="UTC"))
	assert C.date_chart(s)["labels"] == ["%02d:00" % h for h in range(8, 14)]


# --- groups -----------------------------------------------------------------

@pytest.mark.parametrize("values,role", [
	(RNG.randint(1, 72, 1500), R.NUMERIC), (np.exp(RNG.normal(10, 1.2, 1500)), R.NUMERIC), (RNG.normal(size=60), R.NUMERIC),
	(np.append(np.zeros(900), RNG.uniform(1, 50, 100)), R.NUMERIC), (RNG.normal(61.7, 1.4, 5000), R.NUMERIC),
	(RNG.choice(list("abcdefghijklmnop"), 400), R.CATEGORICAL), (pd.date_range("2020-01-01", periods=700), R.DATETIME),
	(RNG.randint(0, 15, 500), R.CATEGORICAL), ([1e-9, 2e-9, 3e-9] * 40, R.NUMERIC),
])
def test_groups_cover_every_row_without_empty_ones(values, role):
	groups = groups_of(values, role)
	assert 2 <= len(groups) <= 8
	assert sum(n for _, n in groups) == len(values)
	assert all(n > 0 for _, n in groups)
	assert len({label for label, _ in groups}) == len(groups)
	assert max(len(label) for label, _ in groups) <= 22


def test_group_labels_are_readable():
	assert [g for g, _ in groups_of(np.arange(1, 61), R.NUMERIC)] == ["1-9", "10-19", "20-29", "30-39", "40-49", "50-60"]
	big = [g for g, _ in groups_of(np.linspace(10000, 60000, 500), R.NUMERIC)]
	assert big == ["10K-20K", "20K-30K", "30K-40K", "40K-50K", "50K-60K"]
	assert "-0.5 to 0" in [g for g, _ in groups_of(np.linspace(-2, 2, 200), R.NUMERIC)]


def test_integer_groups_match_their_labels():
	x = RNG.randint(18, 90, 800)
	for label, n in groups_of(x, R.NUMERIC):
		low, high = (int(v) for v in label.split("-"))
		assert ((x >= low) & (x <= high)).sum() == n


def test_thin_tail_is_joined():
	calls = np.repeat(np.arange(8), [281, 503, 391, 208, 74, 34, 7, 2])
	assert groups_of(calls, R.CATEGORICAL)[-2:] == [("4", 74), ("5+", 43)]


def test_too_many_categories_become_other():
	s = ["c%02d" % i for i in range(20) for _ in range(i + 1)]
	groups = groups_of(s, R.CATEGORICAL)
	assert len(groups) == 8 and groups[-1] == ("Other", sum(range(1, 14)))
	assert [g for g, _ in groups[:-1]] == ["c%02d" % i for i in range(13, 20)]


# --- target by column -------------------------------------------------------

def _split(df, target, **overrides):
	schema = infer_schema(df, [target], SchemaOverrides(**overrides))
	return C.target_by_column(df, schema, target, schema.feature_columns())


def test_two_classes():
	df = pd.DataFrame({"plan": ["a", "a", "b", "b", "b", None], "left": ["Yes", "No", "Yes", "Yes", None, "No"]})
	d = _split(df, "left", categorical_cols=["plan"])
	assert (d["kind"], d["classes"], d["focus"], d["overall"]) == ("classes", ["No", "Yes"], "Yes", [0.4, 0.6])
	assert d["columns"]["plan"]["groups"] == [
		{"label": "a", "n": 2, "counts": [1, 1]}, {"label": "b", "n": 2, "counts": [0, 2]}]


@pytest.mark.parametrize("values,last", [
	([0, 1], "1"), ([True, False], "True"), (["yes", "no"], "yes"), (["non", "oui"], "oui"),
	(["benign", "benign", "malignant"], "malignant"), (["sick", "well", "well"], "sick"),
])
def test_focus_is_the_yes_class(values, last):
	df = pd.DataFrame({"x": np.arange(len(values) * 10), "y": values * 10})
	d = _split(df, "y")
	assert d["focus"] == last == d["classes"][-1]


def test_at_most_five_classes():
	df = pd.DataFrame({"x": RNG.normal(size=360), "y": ["k%d" % i for i in range(8) for _ in range((i + 1) * 10)]})
	d = _split(df, "y")
	assert d["classes"] == ["k4", "k5", "k6", "k7", "Other"] and d["focus"] is None
	assert sum(d["overall"]) == pytest.approx(1)
	totals = np.sum([g["counts"] for g in d["columns"]["x"]["groups"]], axis=0)
	assert totals.tolist() == [50, 60, 70, 80, 100]


def test_number_target():
	df = pd.DataFrame({"g": ["a"] * 4 + ["b"] * 4 + ["c"], "y": [1.5, 2, 3, 4, 10, 20, 30, 40, np.nan]})
	d = _split(df, "y", categorical_cols=["g"])
	assert d["kind"] == "number" and d["overall"] == 7.0
	assert d["columns"]["g"]["groups"][1] == {"label": "b", "n": 4, "mean": 25.0, "q1": 17.5, "median": 25.0, "q3": 32.5}
	assert len(d["columns"]["g"]["groups"]) == 2  # c has no target value
