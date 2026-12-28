"""Tests for datalyzer.schema (column roles, task detection, schema inference)."""

import numpy as np
import pandas as pd
import pytest

from datalyzer.contracts import ColumnRole, SchemaOverrides, TaskType
from datalyzer.schema import (
	apply_schema,
	detect_task,
	infer_column_role,
	infer_schema,
	schema_table,
)

N = 200
RNG = np.random.RandomState(0)


def role(values, name="col"):
	return infer_column_role(pd.Series(values, name=name))[0]


# ---------------------------------------------------------------------------
# Column roles
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", ["int32", "int16", "float32", "Int64", "Float64", "uint8"])
def test_numeric_dtypes_of_any_width(dtype):
	values = RNG.randint(0, 100, size=N)
	s = pd.Series(values, name="amount").astype(dtype)
	r, reason = infer_column_role(s)
	assert r == ColumnRole.NUMERIC, reason


def test_nullable_int_with_missing_is_numeric():
	s = pd.Series(list(range(50, 150)) + [None] * 10, dtype="Int64", name="score")
	s = s.sample(frac=1, random_state=1).reset_index(drop=True)
	assert infer_column_role(s)[0] == ColumnRole.NUMERIC


def test_continuous_float_is_numeric():
	assert role(RNG.normal(size=N)) == ColumnRole.NUMERIC


@pytest.mark.parametrize("fmt", ["{:,}", "${:,.2f}", "{}%", " Rs {} ", "€{}"])
def test_numeric_strings_detected_and_converted(fmt):
	nums = RNG.randint(1000, 100000, size=N)
	s = pd.Series([fmt.format(v) for v in nums], name="price")
	r, reason = infer_column_role(s)
	assert r == ColumnRole.NUMERIC, reason
	df = pd.DataFrame({"price": s})
	out = apply_schema(df, infer_schema(df))
	assert pd.api.types.is_float_dtype(out["price"])
	np.testing.assert_allclose(out["price"].to_numpy(), nums.astype(float))


def test_numeric_strings_examples():
	s = pd.Series(["1,234", "$5.00", "12%", "7", "(3.50)"] * 10, name="v")
	assert infer_column_role(s)[0] == ColumnRole.NUMERIC
	df = pd.DataFrame({"v": s})
	out = apply_schema(df, infer_schema(df))
	assert out["v"].iloc[:5].tolist() == [1234.0, 5.0, 12.0, 7.0, -3.5]


def test_numeric_strings_with_some_garbage_become_nan():
	vals = [str(i * 7 % 50 + 0.5) for i in range(100)] + ["n/a", ""]
	df = pd.DataFrame({"x": vals})
	schema = infer_schema(df)
	assert schema.role("x") == ColumnRole.NUMERIC
	out = apply_schema(df, schema)
	assert out["x"].isna().sum() == 2


def test_leading_zero_codes_are_not_numeric():
	s = pd.Series(["{:05d}".format(i % 30) for i in range(N)], name="zip")
	assert infer_column_role(s)[0] == ColumnRole.CATEGORICAL


def test_integer_with_few_values_is_categorical():
	r, reason = infer_column_role(pd.Series(RNG.randint(1, 6, size=N), name="rating"))
	assert r == ColumnRole.CATEGORICAL
	assert "few distinct integer values" in reason


def test_spread_out_integer_levels_stay_numeric():
	# Experimental settings (e.g. temperatures 800..1200 in steps of 50) are numeric, not codes
	temps = pd.Series(RNG.choice([800, 850, 900, 950, 1000, 1050, 1100, 1150, 1200], size=N), name="Sintering Temperature (°C)")
	r, reason = infer_column_role(temps)
	assert r == ColumnRole.NUMERIC, reason
	assert "numeric setting" in reason
	hold = pd.Series(RNG.choice([10, 15, 20, 25, 30], size=N), name="Holding Time (min)")
	assert infer_column_role(hold)[0] == ColumnRole.NUMERIC


def test_date_strings_are_datetime():
	dates = pd.date_range("2020-01-01", periods=N, freq="D").strftime("%Y-%m-%d")
	r, reason = infer_column_role(pd.Series(dates, name="signup"))
	assert r == ColumnRole.DATETIME, reason


def test_mixed_format_date_strings_are_datetime():
	vals = ["2023-01-05", "05/02/2023", "March 3, 2023", "2023-04-01 10:30"] * 30
	assert role(vals, "when") == ColumnRole.DATETIME


def test_datetime_dtype():
	s = pd.Series(pd.date_range("2021-01-01", periods=N, freq="h"), name="ts")
	assert infer_column_role(s)[0] == ColumnRole.DATETIME


def test_years_are_not_dates():
	years = RNG.randint(1990, 2024, size=N)
	assert role(years, "year") == ColumnRole.NUMERIC
	assert role([str(y) for y in years], "year") == ColumnRole.NUMERIC
	assert role(RNG.randint(10000, 99999, size=N), "amount") == ColumnRole.NUMERIC


def test_customer_id_is_id():
	r, reason = infer_column_role(pd.Series(RNG.permutation(np.arange(5000, 5000 + N)), name="customer_id"))
	assert r == ColumnRole.ID
	assert "identifier" in reason


def test_camel_case_id_and_string_ids():
	assert role(np.arange(1000, 1000 + N), "CustomerID") == ColumnRole.ID
	assert role(["C-{:06d}".format(i) for i in RNG.permutation(N)], "account") == ColumnRole.ID


def test_row_index_sequence_is_id():
	assert role(np.arange(N), "Unnamed: 0") == ColumnRole.ID


def test_unique_measurement_without_id_name_is_numeric():
	# all-unique integers that are not a sequence and not named like an id
	assert role(RNG.choice(np.arange(10000, 99999), size=N, replace=False), "salary") == ColumnRole.NUMERIC


def test_float_with_decimals_is_never_id():
	assert role(RNG.normal(size=N), "measurement_id") == ColumnRole.NUMERIC


def test_id_hint_is_word_boundary_aware():
	from datalyzer.schema import _has_id_hint
	assert _has_id_hint("customer_id")
	assert _has_id_hint("OrderNo")
	assert _has_id_hint("invoice number")
	assert not _has_id_hint("paid")
	assert not _has_id_hint("video")
	assert not _has_id_hint("notes")


def test_free_text_is_text():
	words = ["data", "model", "great", "service", "slow", "delivery", "quality", "price", "support", "fast"]
	texts = [" ".join(RNG.choice(words, size=8)) + " " + str(i) for i in range(N)]
	r, reason = infer_column_role(pd.Series(texts, name="review"))
	assert r == ColumnRole.TEXT, reason


def test_long_strings_are_text():
	texts = ["This is a fairly long description of item number {}".format(i % 5) for i in range(N)]
	assert role(texts, "desc") == ColumnRole.TEXT


def test_low_cardinality_strings_are_categorical():
	assert role(RNG.choice(["red", "green", "blue", "yellow"], size=N), "color") == ColumnRole.CATEGORICAL


def test_category_dtype_is_categorical():
	s = pd.Series(RNG.choice(["a", "b", "c"], size=N), name="grp").astype("category")
	assert infer_column_role(s)[0] == ColumnRole.CATEGORICAL


@pytest.mark.parametrize("vals", [["yes", "no"], [True, False], [0, 1], ["M", "F"]])
def test_two_values_are_boolean(vals):
	assert role(list(vals) * (N // 2), "flag") == ColumnRole.BOOLEAN


def test_bool_dtype_is_boolean():
	assert role(RNG.rand(N) > 0.5) == ColumnRole.BOOLEAN


def test_constant():
	r, reason = infer_column_role(pd.Series(["x"] * N + [None] * 5, name="c"))
	assert r == ColumnRole.CONSTANT
	assert "one distinct" in reason


def test_mostly_empty():
	vals = [1.0] * 5 + [np.nan] * 95
	r, reason = infer_column_role(pd.Series(vals, name="e"))
	assert r == ColumnRole.EMPTY
	assert role([None] * 10) == ColumnRole.EMPTY
	assert role(pd.Series([], dtype=float)) == ColumnRole.EMPTY


def test_high_cardinality_short_strings_not_categorical():
	vals = ["tok{}".format(i % 150) for i in range(N)]
	assert role(vals, "token") in (ColumnRole.ID, ColumnRole.TEXT)


# ---------------------------------------------------------------------------
# Task detection
# ---------------------------------------------------------------------------

def test_30_class_integer_target_is_regression():
	y = pd.Series(np.arange(N) % 30, name="y")
	task, reason = detect_task(y)
	assert task == TaskType.REGRESSION
	assert "30 distinct integer values in 200 rows" in reason


def test_three_class_int_target_is_multiclass():
	assert detect_task(pd.Series(np.arange(N) % 3))[0] == TaskType.MULTICLASS


def test_15_classes_in_many_rows_is_multiclass():
	assert detect_task(pd.Series(np.arange(1000) % 15))[0] == TaskType.MULTICLASS
	assert detect_task(pd.Series(np.arange(100) % 15))[0] == TaskType.REGRESSION


def test_string_labels_are_multiclass():
	assert detect_task(pd.Series(RNG.choice(["cat", "dog", "bird"], size=N)))[0] == TaskType.MULTICLASS


def test_many_string_labels_mention_class_count():
	task, reason = detect_task(pd.Series(["c{}".format(i % 60) for i in range(N)]))
	assert task == TaskType.MULTICLASS
	assert "more than 50 classes" in reason


@pytest.mark.parametrize("vals", [[0, 1], ["yes", "no"], [True, False], [1.5, 2.5]])
def test_binary(vals):
	assert detect_task(pd.Series(list(vals) * 50))[0] == TaskType.BINARY


def test_continuous_is_regression():
	assert detect_task(pd.Series(RNG.normal(size=N)))[0] == TaskType.REGRESSION


def test_numeric_string_target_is_regression():
	assert detect_task(pd.Series(["{:.2f}".format(v) for v in RNG.normal(size=N)]))[0] == TaskType.REGRESSION


def test_single_value_target_is_none():
	task, reason = detect_task(pd.Series([3] * 50 + [None] * 3))
	assert task == TaskType.NONE
	assert "single value" in reason
	assert detect_task(pd.Series([None, None], dtype=float))[0] == TaskType.NONE


# ---------------------------------------------------------------------------
# infer_schema / overrides / apply_schema
# ---------------------------------------------------------------------------

def make_df():
	return pd.DataFrame({
		"customer_id": np.arange(1, N + 1),
		"age": RNG.randint(18, 80, size=N),
		"income": ["${:,.2f}".format(v) for v in RNG.uniform(1000, 90000, size=N)],
		"city": RNG.choice(["Paris", "Lahore", "Austin"], size=N),
		"joined": pd.date_range("2022-01-01", periods=N, freq="D").strftime("%d %b %Y"),
		"churn": RNG.choice(["yes", "no"], size=N),
		"spend": RNG.normal(100, 10, size=N),
	})


def test_infer_schema_basic():
	df = make_df()
	schema = infer_schema(df, targets=["churn", "spend"])
	assert schema.n_rows == N and schema.n_cols == 7
	assert schema.role("customer_id") == ColumnRole.ID
	assert schema.role("age") == ColumnRole.NUMERIC
	assert schema.role("income") == ColumnRole.NUMERIC
	assert schema.role("city") == ColumnRole.CATEGORICAL
	assert schema.role("joined") == ColumnRole.DATETIME
	assert schema.role("churn") == ColumnRole.BOOLEAN
	churn = schema.target("churn")
	assert churn.task == TaskType.BINARY and churn.n_classes == 2 and churn.n_missing == 0
	spend = schema.target("spend")
	assert spend.task == TaskType.REGRESSION and spend.n_classes is None
	# targets keep a role but are excluded from features
	assert "churn" in schema.columns
	assert "churn" not in schema.feature_columns()
	assert "spend" not in schema.columns_with_role(ColumnRole.NUMERIC)
	assert schema.warnings == []


def test_target_n_missing_and_classes():
	df = pd.DataFrame({"y": ["a", "b", "c", None] * 25, "x": range(100)})
	t = infer_schema(df, targets=["y"]).target("y")
	assert t.task == TaskType.MULTICLASS and t.n_classes == 3 and t.n_missing == 25


def test_profiling_mode():
	df = make_df()
	assert infer_schema(df).targets == []
	assert infer_schema(df, targets=[]).targets == []


def test_missing_target_warns_and_is_not_guessed():
	df = make_df()
	schema = infer_schema(df, targets=["price", "churn"])
	assert schema.target_names == ["churn"]
	assert any("Target 'price' not found" in w and "available" in w for w in schema.warnings)


def test_overrides():
	df = make_df()
	ov = SchemaOverrides(
		categorical_cols=["age"],
		text_cols=["city"],
		ignore_cols=["customer_id", "nope"],
		numeric_cols=["missing_col"],
		task=TaskType.MULTICLASS,
	)
	schema = infer_schema(df, targets=["spend"], overrides=ov)
	assert schema.columns["age"].role == ColumnRole.CATEGORICAL
	assert schema.columns["age"].overridden
	assert schema.columns["age"].reason == "set by --type category"
	assert schema.role("city") == ColumnRole.TEXT
	assert "customer_id" not in schema.columns and schema.ignored == ["customer_id"]
	assert not schema.columns["income"].overridden
	t = schema.target("spend")
	assert t.task == TaskType.MULTICLASS and t.overridden and t.n_classes == schema.columns["spend"].n_unique
	assert any("'nope'" in w for w in schema.warnings)
	assert any("'missing_col'" in w for w in schema.warnings)
	out = apply_schema(df, schema)
	assert "customer_id" not in out.columns


def test_ignored_target_is_dropped_with_warning():
	df = make_df()
	schema = infer_schema(df, targets=["churn"], overrides=SchemaOverrides(ignore_cols=["churn"]))
	assert schema.targets == []
	assert any("churn" in w for w in schema.warnings)


def test_apply_schema_converts_and_does_not_mutate():
	df = make_df()
	before = df.copy(deep=True)
	schema = infer_schema(df, targets=["churn"])
	snapshot = {c: (info.role, info.n_unique) for c, info in schema.columns.items()}
	out = apply_schema(df, schema)
	pd.testing.assert_frame_equal(df, before)
	assert out is not df
	assert pd.api.types.is_float_dtype(out["income"])
	assert pd.api.types.is_datetime64_any_dtype(out["joined"])
	assert out["joined"].iloc[0] == pd.Timestamp("2022-01-01")
	assert out["city"].equals(df["city"])
	assert out["churn"].equals(df["churn"])
	# re-inferring the converted frame gives the same roles
	again = infer_schema(out, targets=["churn"])
	assert {c: (i.role, i.n_unique) for c, i in again.columns.items()} == snapshot


def test_apply_schema_forced_datetime_years():
	df = pd.DataFrame({"yr": [2001, 2002, 2003] * 10})
	schema = infer_schema(df, overrides=SchemaOverrides(datetime_cols=["yr"]))
	out = apply_schema(df, schema)
	assert out["yr"].iloc[0] == pd.Timestamp("2001-01-01")


def test_infer_schema_does_not_mutate():
	df = make_df()
	before = df.copy(deep=True)
	infer_schema(df, targets=["churn"], overrides=SchemaOverrides(numeric_cols=["city"]))
	pd.testing.assert_frame_equal(df, before)


def test_schema_table():
	df = make_df()
	schema = infer_schema(df, targets=["churn"], overrides=SchemaOverrides(id_cols=["age"]))
	rows = schema_table(schema)
	assert len(rows) == 7
	keys = {"column", "role", "dtype", "unique", "missing_pct", "reason", "overridden", "is_target"}
	assert all(set(r) == keys for r in rows)
	by = {r["column"]: r for r in rows}
	assert by["churn"]["is_target"] and by["churn"]["role"] == "boolean"
	assert by["age"]["overridden"] and by["age"]["role"] == "id"
	assert by["city"]["missing_pct"] == 0.0


def test_reasonably_fast_on_wide_sample():
	import time
	n = 200000
	df = pd.DataFrame({
		"a": RNG.normal(size=n),
		"b": RNG.randint(0, 1000, size=n),
		"c": RNG.choice(["x", "y", "z", "w"], size=n),
		"d": ["{:,}".format(v) for v in RNG.randint(1000, 10 ** 6, size=n)],
		"e": ["word{} other text".format(v) for v in RNG.randint(0, 10 ** 6, size=n)],
	})
	start = time.time()
	infer_schema(df)
	assert time.time() - start < 20
