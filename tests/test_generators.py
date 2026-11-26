"""
Validate the workcase generators themselves using only pandas/numpy.

These tests do not touch the datalyzer package, so they run (and must pass)
before the other refactor modules exist.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests import workcases
from tests.helpers import is_text_dtype
from tests.workcases import (
	CASE_NAMES, EXCEL_DATA_SHEET, EXCEL_INFO_SHEET, FORMATS, MESSY_COLUMNS, read_with_pandas,
)

ROLE_VALUES = {"numeric", "categorical", "boolean", "datetime", "id", "text", "constant", "empty"}
TASK_VALUES = {"regression", "binary", "multiclass", "none"}
KNOWN_EXPECT_KEYS = {
	"rows", "roles", "tasks", "n_classes", "target_missing", "minority", "leakage_flagged",
	"findings", "ok", "skipped", "profiling", "warning_mentions", "converted", "renamed",
	"accent_values",
}


def test_registry_covers_required_cases():
	required = {
		"regression_numeric", "binary_imbalanced", "multiclass_text_labels", "integer_grade_target",
		"categorical_only", "mixed_roles", "missing_target", "planted_leakage", "profiling_only",
		"multi_target", "numbers_as_text", "messy_headers", "format_base", "tiny", "wrong_target",
	}
	assert required <= set(CASE_NAMES)


def test_workcase_shape_and_expectations(workcase):
	df = workcase.df
	assert isinstance(df, pd.DataFrame)
	if workcase.name == "tiny":
		assert len(df) == 15
	else:
		assert 200 <= len(df) <= 600, len(df)
	assert workcase.expect["rows"] == len(df)
	assert set(workcase.expect) <= KNOWN_EXPECT_KEYS, set(workcase.expect) - KNOWN_EXPECT_KEYS
	for col, role in workcase.expect.get("roles", {}).items():
		assert role in ROLE_VALUES
		assert col in df.columns, col
	for target, task in workcase.expect.get("tasks", {}).items():
		assert task in TASK_VALUES
		assert target in workcase.targets
	if workcase.name != "wrong_target":
		for t in workcase.targets:
			assert t in df.columns, t
	if workcase.expect.get("profiling"):
		assert workcase.name == "wrong_target" or workcase.targets == []
	assert workcase.default_fmt in FORMATS


def test_generators_are_deterministic(workcase):
	again = workcases.get_case(workcase.name)
	pd.testing.assert_frame_equal(workcase.df, again.df)
	assert workcase.targets == again.targets
	assert workcase.expect == again.expect


def test_default_format_roundtrip(workcase, tmp_path):
	path = workcase.write(tmp_path)
	back = read_with_pandas(path, workcase.default_fmt)
	assert back.shape == workcase.df.shape


# ---------------------------------------------------------------------------
# Per-case content checks
# ---------------------------------------------------------------------------

def test_regression_numeric_dtypes(tmp_path):
	c = workcases.regression_numeric()
	assert str(c.df["x_int32"].dtype) == "int32"
	assert str(c.df["x_float32"].dtype) == "float32"
	assert str(c.df["x_nullable"].dtype) == "Int64"
	assert c.df["x_nullable"].isna().sum() == 20
	assert c.df["y"].nunique() > 300
	back = read_with_pandas(c.write(tmp_path), "parquet")
	assert str(back["x_int32"].dtype) == "int32"
	assert str(back["x_nullable"].dtype) == "Int64"


def test_binary_imbalanced_ratio():
	c = workcases.binary_imbalanced()
	counts = c.df["subscribed"].value_counts()
	assert counts.to_dict() == {"no": 400, "yes": 20}


def test_multiclass_has_four_string_classes():
	c = workcases.multiclass_text_labels()
	assert set(c.df["species"]) == {"cat", "dog", "bird", "fish"}
	assert c.df["species"].value_counts().min() >= 50


def test_integer_grade_target_cardinality():
	c = workcases.integer_grade_target()
	assert pd.api.types.is_integer_dtype(c.df["grade"])
	assert c.df["grade"].nunique() == 30
	assert len(c.df) == 300
	assert pd.api.types.is_integer_dtype(c.df["rating"])
	assert sorted(c.df["rating"].unique()) == [1, 2, 3]


def test_categorical_only_has_no_numbers():
	c = workcases.categorical_only()
	for col in c.df.columns:
		assert is_text_dtype(c.df[col].dtype), col
		assert c.df[col].nunique() >= 3, col  # never boolean-like
	assert c.df["label"].nunique() == 3


def test_mixed_roles_columns(tmp_path):
	c = workcases.mixed_roles()
	df = c.df
	n = len(df)
	assert df["customer_id"].is_unique
	assert pd.to_datetime(df["signup_date"], format="%Y-%m-%d").notna().all()
	assert is_text_dtype(df["signup_date"].dtype)  # strings, not datetime dtype
	assert df["is_active"].dtype == bool
	assert df["city"].nunique() == 5
	assert df["comment"].str.len().mean() > 40
	assert 50 < df["comment"].nunique() < n  # high-cardinality text, not an id
	assert df["source"].nunique() == 1
	assert df["legacy_score"].isna().mean() == pytest.approx(0.95)
	assert df["legacy_score"].dropna().nunique() > 1
	back = read_with_pandas(c.write(tmp_path), "csv")
	assert back["is_active"].dtype == bool
	assert back["legacy_score"].isna().sum() == df["legacy_score"].isna().sum()


def test_missing_target_count():
	c = workcases.missing_target()
	assert c.df["price"].isna().sum() == 40
	assert c.df.drop(columns="price").isna().sum().sum() == 0


def test_planted_leakage_is_near_copy():
	c = workcases.planted_leakage()
	corr = np.corrcoef(c.df["revenue_copy"], c.df["revenue"])[0, 1]
	assert corr > 0.999


def test_profiling_only_has_no_targets():
	assert workcases.profiling_only().targets == []


def test_multi_target_tasks():
	c = workcases.multi_target()
	assert c.targets == ["price", "sold"]
	assert set(c.df["sold"].unique()) == {0, 1}
	assert c.df["price"].nunique() > 300


def test_numbers_as_text_strings(tmp_path):
	c = workcases.numbers_as_text()
	assert c.df["revenue"].str.contains(",").all()
	assert c.df["price"].str.startswith("$").all()
	assert c.df["growth"].str.endswith("%").all()
	back = read_with_pandas(c.write(tmp_path), "csv")
	# pandas alone does not parse these: the loader has to
	for col in ("revenue", "price", "growth"):
		assert is_text_dtype(back[col].dtype), col
	assert back["revenue"].iloc[0] == c.df["revenue"].iloc[0]


def test_messy_headers_raw_names(tmp_path):
	c = workcases.messy_headers()
	assert list(c.df.columns) == MESSY_COLUMNS
	assert c.df.columns.duplicated().any()
	assert "" in c.df.columns
	path = c.write(tmp_path)
	with open(path, encoding="utf-8") as f:
		header = f.readline().rstrip("\n")
	assert header == ",".join(MESSY_COLUMNS)
	back = pd.read_csv(path)
	assert back.shape == c.df.shape


def test_tiny_and_wrong_target():
	t = workcases.tiny()
	assert len(t.df) == 15
	assert set(t.df["t"]) == {0, 1}
	w = workcases.wrong_target()
	assert w.targets == ["no_such_column"]
	assert "no_such_column" not in w.df.columns


# ---------------------------------------------------------------------------
# File-format variants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", FORMATS)
def test_format_variants_roundtrip(fmt, tmp_path):
	c = workcases.format_base()
	path = c.write(tmp_path, fmt=fmt)
	back = read_with_pandas(path, fmt)
	assert back.shape == c.df.shape
	assert list(back.columns) == list(c.df.columns)
	assert "Montréal" in set(back["ville"])
	assert "Île-de-France" in set(back["région"])
	np.testing.assert_allclose(back["x1"].to_numpy(dtype=float), c.df["x1"].to_numpy(dtype=float))


@pytest.mark.parametrize("fmt,sep", [("semicolon", ";"), ("tsv", "\t"), ("pipe", "|")])
def test_delimited_variants_use_their_separator(fmt, sep, tmp_path):
	path = workcases.format_base().write(tmp_path, fmt=fmt)
	with open(path, encoding="utf-8") as f:
		header = f.readline()
	assert header.count(sep) == 5


def test_encoding_variants_bytes(tmp_path):
	c = workcases.format_base()
	cp = open(c.write(tmp_path, fmt="cp1252"), "rb").read()
	assert "é".encode("cp1252") in cp
	with pytest.raises(UnicodeDecodeError):
		cp.decode("utf-8")
	bom = open(c.write(tmp_path, fmt="utf8_bom"), "rb").read()
	assert bom.startswith(b"\xef\xbb\xbf")


def test_excel_has_two_sheets(tmp_path):
	c = workcases.format_base()
	path = c.write(tmp_path, fmt="xlsx")
	sheets = pd.ExcelFile(path, engine="openpyxl").sheet_names
	assert sheets == [EXCEL_INFO_SHEET, EXCEL_DATA_SHEET]
	assert c.load_options("xlsx") == {"sheet": EXCEL_DATA_SHEET}
	first = pd.read_excel(path, sheet_name=0, engine="openpyxl")
	assert first.shape != c.df.shape  # selecting the wrong sheet would be detectable


def test_unknown_format_rejected(tmp_path):
	with pytest.raises(ValueError):
		workcases.tiny().write(tmp_path, fmt="xml")
