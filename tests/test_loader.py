import json

import numpy as np
import pandas as pd
import pytest

from datalyzer.contracts import LoadOptions
from datalyzer.loader import DataLoadError, list_sheets, load_data
from tests.helpers import is_text_dtype


def _write(path, text, encoding="utf-8"):
	path.write_bytes(text.encode(encoding))
	return str(path)


# ---------------------------------------------------------------------------
# Delimiters and encodings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_delimiter_autodetect(tmp_path, sep):
	rows = ["name{0}age{0}city", "Ann{0}30{0}Paris", "Bob{0}41{0}Rome", "Cy{0}22{0}Oslo"]
	path = _write(tmp_path / "data.csv", "\n".join(r.format(sep) for r in rows) + "\n")
	ld = load_data(path)
	assert ld.sep == sep
	assert list(ld.df.columns) == ["name", "age", "city"]
	assert ld.df["age"].tolist() == [30, 41, 22]
	assert ld.file_format == "csv"


def test_tsv(tmp_path):
	path = _write(tmp_path / "data.tsv", "a\tb\n1\tx\n2\ty\n")
	ld = load_data(path)
	assert ld.file_format == "tsv"
	assert ld.sep == "\t"
	assert ld.df.shape == (2, 2)


def test_single_column_txt(tmp_path):
	path = _write(tmp_path / "data.txt", "value\n1\n2\n3\n")
	ld = load_data(path)
	assert list(ld.df.columns) == ["value"]
	assert ld.df["value"].tolist() == [1, 2, 3]


@pytest.mark.parametrize("encoding", ["cp1252", "latin-1"])
def test_legacy_encoding(tmp_path, encoding):
	path = _write(tmp_path / "data.csv", "café,prix\nthé,2\nrésumé,3\n", encoding)
	ld = load_data(path)
	assert ld.encoding in ("cp1252", "latin-1")
	assert list(ld.df.columns) == ["café", "prix"]
	assert ld.df["café"].tolist() == ["thé", "résumé"]


def test_utf8_bom(tmp_path):
	path = tmp_path / "bom.csv"
	path.write_bytes(b"\xef\xbb\xbfid,name\n1,\xc3\xa9t\xc3\xa9\n2,b\n")
	ld = load_data(str(path))
	assert ld.encoding == "utf-8-sig"
	assert list(ld.df.columns) == ["id", "name"]
	assert ld.df["name"].tolist() == ["été", "b"]


def test_plain_utf8(tmp_path):
	path = _write(tmp_path / "u.csv", "a,b\n1,ü\n")
	assert load_data(path).encoding == "utf-8"


def test_explicit_options(tmp_path):
	path = _write(tmp_path / "e.csv", "a;b\n1.234,5;x\n2,25;y\n", "cp1252")
	ld = load_data(path, LoadOptions(sep=";", encoding="cp1252"))
	assert ld.sep == ";" and ld.encoding == "cp1252"
	assert ld.df["a"].tolist() == [1234.5, 2.25]
	assert "a" in ld.converted_columns


# ---------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------

@pytest.fixture
def workbook(tmp_path):
	path = str(tmp_path / "book.xlsx")
	with pd.ExcelWriter(path) as writer:
		pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_excel(writer, sheet_name="First", index=False)
		pd.DataFrame({"c": [10, 20, 30]}).to_excel(writer, sheet_name="Second", index=False)
	return path


def test_excel_default_first_sheet(workbook):
	ld = load_data(workbook)
	assert ld.file_format == "xlsx"
	assert ld.sheet == "First"
	assert ld.sheets_available == ["First", "Second"]
	assert list(ld.df.columns) == ["a", "b"]
	assert any("Second" in w and "--sheet" in w for w in ld.warnings)


def test_excel_select_by_name(workbook):
	ld = load_data(workbook, LoadOptions(sheet="Second"))
	assert ld.sheet == "Second"
	assert ld.df["c"].tolist() == [10, 20, 30]
	assert not any("--sheet" in w for w in ld.warnings)


def test_excel_select_by_index(workbook):
	ld = load_data(workbook, LoadOptions(sheet="1"))
	assert ld.sheet == "Second"


def test_excel_bad_sheet(workbook):
	with pytest.raises(DataLoadError) as exc:
		load_data(workbook, LoadOptions(sheet="Nope"))
	assert "First" in str(exc.value) and "Second" in str(exc.value)


def test_list_sheets(workbook):
	assert list_sheets(workbook) == ["First", "Second"]


def test_list_sheets_non_excel(tmp_path):
	path = _write(tmp_path / "a.csv", "a\n1\n")
	with pytest.raises(DataLoadError):
		list_sheets(path)


def test_excel_text_numbers_and_duplicate_headers(tmp_path):
	path = str(tmp_path / "messy.xlsx")
	df = pd.DataFrame([["1,234", "007", 5], ["2,000", "008", 6]], columns=["amount", "code", "amount "])
	df.to_excel(path, index=False)
	ld = load_data(path)
	assert list(ld.df.columns) == ["amount", "code", "amount_2"]
	assert ld.df["amount"].tolist() == [1234, 2000]
	assert ld.df["code"].tolist() == ["007", "008"]
	assert "amount" in ld.converted_columns


# ---------------------------------------------------------------------------
# Parquet / JSON
# ---------------------------------------------------------------------------

def test_parquet(tmp_path):
	pytest.importorskip("pyarrow")
	path = str(tmp_path / "d.parquet")
	pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]}).to_parquet(path)
	ld = load_data(path)
	assert ld.file_format == "parquet"
	assert ld.df.shape == (3, 2)
	ld2 = load_data(path, LoadOptions(max_rows=2))
	assert ld2.truncated and len(ld2.df) == 2


def test_json_records(tmp_path):
	path = _write(tmp_path / "d.json", json.dumps([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]))
	ld = load_data(path)
	assert ld.file_format == "json"
	assert ld.df["a"].tolist() == [1, 2]


def test_json_columns_orient(tmp_path):
	path = _write(tmp_path / "d.json", json.dumps({"a": [1, 2, 3], "b": ["x", "y", "z"]}))
	ld = load_data(path)
	assert ld.df.shape == (3, 2)


def test_json_nested(tmp_path):
	data = [{"id": 1, "user": {"name": "a", "age": 3}}, {"id": 2, "user": {"name": "b", "age": 4}}]
	path = _write(tmp_path / "d.json", json.dumps(data))
	ld = load_data(path)
	assert set(ld.df.columns) == {"id", "user.name", "user.age"}


def test_jsonl(tmp_path):
	lines = "\n".join(json.dumps({"a": i, "b": "v%d" % i}) for i in range(5))
	for ext in ("jsonl", "ndjson"):
		path = _write(tmp_path / ("d." + ext), lines + "\n")
		ld = load_data(path)
		assert ld.file_format == "jsonl"
		assert ld.df.shape == (5, 2)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def test_messy_headers(tmp_path):
	path = _write(tmp_path / "m.csv", "  first   name ,,age,age, \nA,1,2,3,4\nB,5,6,7,8\n")
	ld = load_data(path)
	assert list(ld.df.columns) == ["first name", "column_2", "age", "age_2", "column_5"]
	assert ld.renamed_columns["  first   name "] == "first name"
	assert ld.renamed_columns["Unnamed: 1"] == "column_2"
	assert "age_2" in ld.renamed_columns.values()
	assert "column_5" in ld.renamed_columns.values()


def test_na_tokens(tmp_path):
	tokens = ["", "NA", "N/A", "n/a", "null", "NULL", "None", "-", "?", "nan", "#N/A", "  NA  "]
	body = "\n".join("%s,keep" % t for t in tokens)
	path = _write(tmp_path / "na.csv", "v,k\n" + body + "\nreal,keep\n")
	ld = load_data(path)
	assert ld.df["v"].isna().sum() == len(tokens)
	assert ld.df["v"].dropna().tolist() == ["real"]


def test_strip_whitespace(tmp_path):
	path = _write(tmp_path / "s.csv", "a,b\n  x  ,1\ny ,2\n")
	assert load_data(path).df["a"].tolist() == ["x", "y"]


def test_numeric_text_conversion(tmp_path):
	text = (
		'thousands;money;pct;eu;plain;ids;date\n'
		'"1,234";$5.00;12%;1.234,5;7;00123;2023-01-05\n'
		'"12,345";$1,000.50;3.5%;2,25;8;00456;2023-02-07\n'
		'"7";€3;100%;10;9;00789;2024-12-31\n'
	)
	path = _write(tmp_path / "n.csv", text)
	ld = load_data(path)
	df = ld.df
	assert ld.sep == ";"
	assert df["thousands"].tolist() == [1234, 12345, 7]
	assert df["money"].tolist() == [5.0, 1000.5, 3.0]
	assert df["pct"].tolist() == [12.0, 3.5, 100.0]
	assert df["eu"].tolist() == [1234.5, 2.25, 10.0]
	assert df["plain"].tolist() == [7, 8, 9]
	assert df["ids"].tolist() == ["00123", "00456", "00789"]
	assert is_text_dtype(df["date"].dtype)
	assert set(ld.converted_columns) == {"thousands", "money", "pct", "eu"}
	assert pd.api.types.is_numeric_dtype(df["money"])


def test_mostly_numeric_with_junk(tmp_path):
	values = ["$%d" % i for i in range(1, 100)] + ["unknown"]
	path = _write(tmp_path / "j.csv", "p,q\n" + "\n".join(v + ",z" for v in values) + "\n")
	ld = load_data(path)
	assert ld.df["p"].isna().sum() == 1
	assert ld.df["p"].dtype == np.float64
	assert "p" in ld.converted_columns
	assert any("could not be read as numbers" in w for w in ld.warnings)


def test_not_numeric_enough(tmp_path):
	values = ["%d" % i for i in range(10)] + ["x%d" % i for i in range(5)]
	path = _write(tmp_path / "t.csv", "p\n" + "\n".join(values) + "\n")
	ld = load_data(path)
	assert is_text_dtype(ld.df["p"].dtype)
	assert ld.converted_columns == []


def test_drop_empty_rows_and_columns(tmp_path):
	path = _write(tmp_path / "e.csv", "a,b,c\n1,,x\n,,\n2,,y\n")
	ld = load_data(path)
	assert list(ld.df.columns) == ["a", "c"]
	assert len(ld.df) == 2
	assert any("empty column" in w for w in ld.warnings)
	assert any("empty row" in w for w in ld.warnings)


def test_does_not_modify_bool(tmp_path):
	path = _write(tmp_path / "b.csv", "flag,x\nTrue,1\nFalse,2\n")
	ld = load_data(path)
	assert ld.df["flag"].dtype == bool


# ---------------------------------------------------------------------------
# Rows and errors
# ---------------------------------------------------------------------------

def test_max_rows_truncation(tmp_path):
	path = _write(tmp_path / "r.csv", "a\n" + "\n".join(str(i) for i in range(10)) + "\n")
	ld = load_data(path, LoadOptions(max_rows=5))
	assert ld.truncated is True
	assert len(ld.df) == 5
	assert any("max_rows" in w for w in ld.warnings)
	ld = load_data(path, LoadOptions(max_rows=10))
	assert ld.truncated is False and len(ld.df) == 10
	ld = load_data(path)
	assert ld.truncated is False and len(ld.df) == 10


def test_file_not_found(tmp_path):
	with pytest.raises(DataLoadError, match="not found"):
		load_data(str(tmp_path / "missing.csv"))


def test_unsupported_extension(tmp_path):
	path = _write(tmp_path / "data.xyz", "a,b\n1,2\n")
	with pytest.raises(DataLoadError, match="Unsupported"):
		load_data(path)


def test_empty_file(tmp_path):
	path = _write(tmp_path / "empty.csv", "")
	with pytest.raises(DataLoadError):
		load_data(path)


def test_header_only_file(tmp_path):
	path = _write(tmp_path / "h.csv", "a,b,c\n")
	with pytest.raises(DataLoadError):
		load_data(path)


def test_case_insensitive_extension(tmp_path):
	path = _write(tmp_path / "DATA.CSV", "a,b\n1,2\n")
	assert load_data(path).df.shape == (1, 2)


# ---------------------------------------------------------------------------
# Backward-compatible wrapper
# ---------------------------------------------------------------------------

def test_utils_load_dataset_wrapper(tmp_path):
	from datalyzer.utils import load_dataset
	path = _write(tmp_path / "w.csv", "a;b\n1;x\n2;y\n")
	df = load_dataset(path)
	assert isinstance(df, pd.DataFrame)
	assert df.shape == (2, 2)
	assert load_dataset(str(tmp_path / "missing.csv")) is None
	assert len(load_dataset(path, 1)) == 1


def test_bracketed_negatives(tmp_path):
	path = str(tmp_path / "neg.csv")
	with open(path, "w", encoding="utf-8") as fh:
		fh.write('name,profit\na,"$1,200.50"\nb,($300)\nc,"$4,500"\nd,($50.25)\n')
	ld = load_data(path)
	assert ld.df["profit"].tolist() == [1200.5, -300, 4500, -50.25]
	assert ld.converted_columns == ["profit"]
