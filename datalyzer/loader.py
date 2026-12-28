"""
Robust data loading for Smart Datalyzer.

Public API:
	load_data(path, options=None) -> LoadedData
	list_sheets(path) -> list[str]
	class DataLoadError(Exception)

The loader never prints. Human-readable notes go to LoadedData.warnings.
"""

from __future__ import annotations

import codecs
import csv
import io
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from datalyzer.contracts import LoadedData, LoadOptions

__all__ = ["DataLoadError", "list_sheets", "load_data", "NA_TOKENS", "SUPPORTED_EXTENSIONS"]


class DataLoadError(Exception):
	"""Raised when a file cannot be loaded. The message is meant for end users."""


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TEXT_EXT = {".csv": "csv", ".txt": "csv", ".dat": "csv", ".tsv": "tsv"}
_EXCEL_EXT = {".xlsx": "xlsx", ".xlsm": "xlsx", ".xls": "xls"}
_PARQUET_EXT = {".parquet": "parquet", ".pq": "parquet"}
_JSON_EXT = {".json": "json"}
_JSONL_EXT = {".jsonl": "jsonl", ".ndjson": "jsonl"}

SUPPORTED_EXTENSIONS = tuple(sorted(
	list(_TEXT_EXT) + list(_EXCEL_EXT) + list(_PARQUET_EXT) + list(_JSON_EXT) + list(_JSONL_EXT)
))

NA_TOKENS = ("", "NA", "N/A", "n/a", "null", "NULL", "None", "-", "?", "nan", "#N/A")
_NA_SET = set(NA_TOKENS)

_DELIMITERS = [",", ";", "\t", "|"]
_SNIFF_BYTES = 64 * 1024
_SAMPLE_VALUES = 10000
_NUMERIC_THRESHOLD = 0.95

# Encodings whose detection we map onto cp1252 (Western European family): charset
# detectors often confuse these on short samples, and cp1252 is the most likely truth.
_WESTERN = {
	"cp1252", "latin_1", "iso8859_15", "iso8859_2", "cp1250", "mac_roman", "mac_latin2",
	"cp850", "cp437", "ascii", "iso8859_9", "cp1254", "iso8859_3", "iso8859_4",
}

_CURRENCY_RE = r"[$€£¥%\s ']|Rs\.?|INR|PKR|USD|EUR|GBP"
_LEADING_ZERO_RE = re.compile(r"^[-+]?0\d")
_DATE_RE = re.compile(
	r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\.\d{1,2}\.\d{2,4})"
	r"([ T]\d{1,2}:\d{2}.*)?\s*$|^\s*\d{1,2}:\d{2}(:\d{2})?\s*$"
)
_US_RE = re.compile(r"^[-+]?(\d{1,3}(,\d{3})+|\d+)?(\.\d+)?([eE][-+]?\d+)?$")
_EU_RE = re.compile(r"^[-+]?(\d{1,3}(\.\d{3})+|\d+)?(,\d+)?$")
_UNNAMED_RE = re.compile(r"^Unnamed: \d+(_level_\d+)?$")
_BOOL_TRUE = {"True", "true", "TRUE"}
_BOOL_FALSE = {"False", "false", "FALSE"}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_sheets(path: str) -> List[str]:
	"""Return the sheet names of an Excel file."""
	path = _check_path(path)
	ext = os.path.splitext(path)[1].lower()
	if ext not in _EXCEL_EXT:
		raise DataLoadError(
			f"'{os.path.basename(path)}' is not an Excel file; sheets only exist in "
			f"{', '.join(sorted(_EXCEL_EXT))} files."
		)
	with _excel_file(path) as xl:
		return [str(n) for n in xl.sheet_names]


def load_data(path: str, options: Optional[LoadOptions] = None) -> LoadedData:
	"""Load a tabular file into a cleaned DataFrame wrapped in LoadedData."""
	opts = options if options is not None else LoadOptions()
	if opts.max_rows is not None and opts.max_rows < 1:
		raise DataLoadError(f"max_rows must be a positive integer, got {opts.max_rows}.")
	path = _check_path(path)
	ext = os.path.splitext(path)[1].lower()
	if os.path.getsize(path) == 0:
		raise DataLoadError(f"File '{os.path.basename(path)}' is empty.")

	if ext in _TEXT_EXT:
		info = LoadedData(df=None, path=path, file_format=_TEXT_EXT[ext])
		df, raw_header, text_mode = _read_delimited(path, ext, opts, info)
	elif ext in _EXCEL_EXT:
		info = LoadedData(df=None, path=path, file_format=_EXCEL_EXT[ext])
		df, raw_header, text_mode = _read_excel(path, opts, info)
	elif ext in _PARQUET_EXT:
		info = LoadedData(df=None, path=path, file_format="parquet")
		df, raw_header, text_mode = _read_parquet(path, opts, info)
	elif ext in _JSON_EXT or ext in _JSONL_EXT:
		info = LoadedData(df=None, path=path, file_format="jsonl" if ext in _JSONL_EXT else "json")
		df, raw_header, text_mode = _read_json(path, ext in _JSONL_EXT, opts, info)
	else:
		raise DataLoadError(
			f"Unsupported file type '{ext or '(no extension)'}' for '{os.path.basename(path)}'. "
			f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}."
		)

	if df is None or df.shape[1] == 0:
		raise DataLoadError(f"No columns could be read from '{os.path.basename(path)}'.")

	# Truncation (readers fetch max_rows + 1 rows to detect it).
	if opts.max_rows is not None and len(df) > opts.max_rows:
		df = df.iloc[:opts.max_rows]
		info.truncated = True
		info.warnings.append(
			f"Only the first {opts.max_rows:,} rows were loaded (max_rows); the file has more rows."
		)

	df = _clean(df, raw_header, text_mode, info)
	if df.shape[0] == 0 or df.shape[1] == 0:
		raise DataLoadError(
			f"'{os.path.basename(path)}' contains no data after removing empty rows/columns "
			f"({df.shape[0]} rows, {df.shape[1]} columns)."
		)
	info.df = df
	return info


# ---------------------------------------------------------------------------
# Path / dependency helpers
# ---------------------------------------------------------------------------

def _check_path(path: str) -> str:
	if path is None or str(path).strip() == "":
		raise DataLoadError("No file path given.")
	path = os.fspath(path)
	if not os.path.exists(path):
		raise DataLoadError(f"File not found: '{path}'.")
	if os.path.isdir(path):
		raise DataLoadError(f"'{path}' is a directory, not a file.")
	return path


def _missing_dep(what: str, extra: str, exc: Exception) -> DataLoadError:
	return DataLoadError(
		f"Reading {what} files needs an optional dependency ({exc}). "
		f"Install it with: pip install smart-datalyzer[{extra}]"
	)


# ---------------------------------------------------------------------------
# Encoding detection
# ---------------------------------------------------------------------------

def _decodes(path: str, encoding: str, chunk: int = 1 << 20) -> bool:
	dec = codecs.getincrementaldecoder(encoding)()
	try:
		with open(path, "rb") as fh:
			while True:
				block = fh.read(chunk)
				if not block:
					dec.decode(b"", final=True)
					return True
				dec.decode(block)
	except (UnicodeDecodeError, LookupError):
		return False


def _detect_encoding(path: str) -> str:
	with open(path, "rb") as fh:
		head = fh.read(_SNIFF_BYTES)
	if head.startswith(codecs.BOM_UTF8):
		if _decodes(path, "utf-8-sig"):
			return "utf-8-sig"
	elif head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
		if _decodes(path, "utf-16"):
			return "utf-16"
	if _decodes(path, "utf-8"):
		return "utf-8"
	guess = _charset_guess(head)
	if guess and _decodes(path, guess):
		return guess
	for enc in ("cp1252", "latin-1"):
		if _decodes(path, enc):
			return enc
	return "latin-1"  # latin-1 decodes any byte sequence


def _charset_guess(head: bytes) -> Optional[str]:
	"""Non-Western encoding guess from charset_normalizer, if installed. None otherwise."""
	try:
		from charset_normalizer import from_bytes  # optional
	except Exception:
		return None
	try:
		import warnings
		with warnings.catch_warnings():
			warnings.simplefilter("ignore")
			best = from_bytes(head).best()
		if best is None or not best.encoding:
			return None
		name = codecs.lookup(best.encoding).name.replace("-", "_")
	except Exception:
		return None
	if name in _WESTERN or name.startswith("utf_8"):
		return None
	return best.encoding


def _read_text(path: str, encoding: str) -> str:
	with open(path, "r", encoding=encoding, newline="") as fh:
		return fh.read()


def _resolve_encoding(path: str, opts: LoadOptions) -> str:
	if opts.encoding:
		try:
			codecs.lookup(opts.encoding)
		except LookupError:
			raise DataLoadError(f"Unknown encoding '{opts.encoding}'.")
		return opts.encoding
	return _detect_encoding(path)


# ---------------------------------------------------------------------------
# Delimited text
# ---------------------------------------------------------------------------

def _sample_text(path: str, encoding: str) -> str:
	with open(path, "rb") as fh:
		raw = fh.read(_SNIFF_BYTES)
		more = fh.read(1) != b""
	text = raw.decode(encoding, errors="replace")
	if text.startswith("﻿"):
		text = text[1:]
	if more and "\n" in text:
		text = text[:text.rfind("\n")]  # drop the partial last line
	return text


def _delimiter_score(sample: str, delim: str) -> Tuple[float, int]:
	"""(consistency 0-1, modal field count) of the sample parsed with `delim`."""
	try:
		rows = [r for r in csv.reader(io.StringIO(sample), delimiter=delim) if r]
	except csv.Error:
		return 0.0, 0
	rows = rows[:200]
	if not rows:
		return 0.0, 0
	widths = [len(r) for r in rows]
	counts: Dict[int, int] = {}
	for w in widths:
		counts[w] = counts.get(w, 0) + 1
	mode = max(counts, key=lambda k: (counts[k], k))
	if mode < 2:
		return 0.0, mode
	return counts[mode] / len(widths), mode


def _detect_sep(sample: str, default: str) -> Tuple[str, bool]:
	"""Return (delimiter, detected). detected=False means the default was used."""
	if not sample.strip():
		return default, False
	sniffed = None
	try:
		sniffed = csv.Sniffer().sniff(sample, delimiters="".join(_DELIMITERS)).delimiter
	except csv.Error:
		sniffed = None
	scores = {d: _delimiter_score(sample, d) for d in _DELIMITERS}
	if sniffed in scores and scores[sniffed][0] >= 0.9:
		return sniffed, True
	ranked = sorted(
		_DELIMITERS,
		key=lambda d: (scores[d][0] >= 0.9, scores[d][0], scores[d][1], d == default),
		reverse=True,
	)
	best = ranked[0]
	if scores[best][0] >= 0.9:
		return best, True
	if sniffed:
		return sniffed, True
	return default, False


def _read_delimited(path: str, ext: str, opts: LoadOptions, info: LoadedData):
	encoding = _resolve_encoding(path, opts)
	info.encoding = encoding
	default = "\t" if ext == ".tsv" else ","
	sample = _sample_text(path, encoding)
	if opts.sep:
		sep = opts.sep
	else:
		sep, detected = _detect_sep(sample, default)
		if not detected and sample.strip():
			info.warnings.append(
				f"Could not detect the delimiter; assumed {_sep_name(sep)}. Use --sep to override."
			)
	info.sep = sep

	nrows = opts.max_rows + 1 if opts.max_rows is not None else None
	kwargs: Dict[str, Any] = dict(
		sep=sep, encoding=encoding, dtype=str, nrows=nrows,
		keep_default_na=True, na_values=list(NA_TOKENS), skip_blank_lines=True,
	)
	if len(sep) > 1 and sep != r"\s+":
		kwargs["engine"] = "python"
	try:
		df = pd.read_csv(path, **kwargs)
	except pd.errors.EmptyDataError:
		raise DataLoadError(f"File '{os.path.basename(path)}' has no data.")
	except UnicodeDecodeError as exc:
		raise DataLoadError(f"Could not decode '{os.path.basename(path)}' as {encoding}: {exc}. Try --encoding.")
	except pd.errors.ParserError as exc:
		try:
			df = pd.read_csv(path, on_bad_lines="skip", **kwargs)
		except Exception:
			raise DataLoadError(f"Could not parse '{os.path.basename(path)}' with delimiter {_sep_name(sep)}: {exc}")
		info.warnings.append(f"Some malformed lines were skipped while parsing ({exc}).")
	except Exception as exc:
		raise DataLoadError(f"Could not read '{os.path.basename(path)}': {exc}")

	raw_header = None
	if len(sep) == 1:
		try:
			first = next(csv.reader(io.StringIO(sample), delimiter=sep), None)
		except csv.Error:
			first = None
		if first is not None and len(first) == df.shape[1]:
			raw_header = first
	return df, raw_header, True


def _sep_name(sep: str) -> str:
	return {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}.get(sep, repr(sep))


# ---------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------

def _excel_file(path: str):
	ext = os.path.splitext(path)[1].lower()
	try:
		return pd.ExcelFile(path)
	except ImportError as exc:
		raise _missing_dep("xls" if ext == ".xls" else "Excel", "excel", exc)
	except Exception as exc:
		raise DataLoadError(f"Could not open Excel file '{os.path.basename(path)}': {exc}")


def _read_excel(path: str, opts: LoadOptions, info: LoadedData):
	with _excel_file(path) as xl:
		names = [str(n) for n in xl.sheet_names]
		info.sheets_available = names
		if not names:
			raise DataLoadError(f"Excel file '{os.path.basename(path)}' has no sheets.")
		sheet = _pick_sheet(names, opts.sheet, path)
		info.sheet = sheet
		if len(names) > 1 and opts.sheet is None:
			others = ", ".join(f"'{n}'" for n in names if n != sheet)
			info.warnings.append(
				f"Workbook has {len(names)} sheets; loaded the first ('{sheet}'). "
				f"Other sheets: {others}. Use --sheet NAME to pick another."
			)
		nrows = opts.max_rows + 1 if opts.max_rows is not None else None
		try:
			# dtype=object keeps text cells such as "00123" as strings (pandas would otherwise
			# re-parse them); infer_objects restores real numeric/datetime/bool columns.
			df = pd.read_excel(xl, sheet_name=sheet, nrows=nrows, dtype=object).infer_objects()
			head = pd.read_excel(xl, sheet_name=sheet, header=None, nrows=1)
		except ImportError as exc:
			raise _missing_dep("Excel", "excel", exc)
		except Exception as exc:
			raise DataLoadError(f"Could not read sheet '{sheet}' of '{os.path.basename(path)}': {exc}")
	raw_header = None
	if head.shape[0] == 1 and head.shape[1] == df.shape[1]:
		raw_header = list(head.iloc[0])
	return df, raw_header, False


def _pick_sheet(names: List[str], wanted: Optional[str], path: str) -> str:
	if wanted is None or str(wanted).strip() == "":
		return names[0]
	wanted = str(wanted)
	if wanted in names:
		return wanted
	lowered = [n for n in names if n.strip().lower() == wanted.strip().lower()]
	if len(lowered) == 1:
		return lowered[0]
	if re.fullmatch(r"-?\d+", wanted.strip()):
		idx = int(wanted)
		if -len(names) <= idx < len(names):
			return names[idx]
	listed = ", ".join(f"'{n}'" for n in names)
	raise DataLoadError(
		f"Sheet '{wanted}' not found in '{os.path.basename(path)}'. Available sheets: {listed} "
		f"(or use an index 0-{len(names) - 1})."
	)


# ---------------------------------------------------------------------------
# Parquet
# ---------------------------------------------------------------------------

def _read_parquet(path: str, opts: LoadOptions, info: LoadedData):
	try:
		import pyarrow.parquet as pq  # noqa: F401
	except ImportError as exc:
		raise _missing_dep("Parquet", "parquet", exc)
	try:
		if opts.max_rows is not None:
			pf = pq.ParquetFile(path)
			wanted = opts.max_rows + 1
			batches = []
			got = 0
			for batch in pf.iter_batches(batch_size=min(65536, wanted)):
				batches.append(batch)
				got += batch.num_rows
				if got >= wanted:
					break
			import pyarrow as pa
			table = pa.Table.from_batches(batches, schema=pf.schema_arrow) if batches else pf.schema_arrow.empty_table()
			df = table.to_pandas()
		else:
			df = pd.read_parquet(path)
	except ImportError as exc:
		raise _missing_dep("Parquet", "parquet", exc)
	except Exception as exc:
		raise DataLoadError(f"Could not read Parquet file '{os.path.basename(path)}': {exc}")
	return df, None, False


# ---------------------------------------------------------------------------
# JSON / JSON Lines
# ---------------------------------------------------------------------------

def _read_json(path: str, lines: bool, opts: LoadOptions, info: LoadedData):
	encoding = _resolve_encoding(path, opts)
	info.encoding = encoding
	limit = opts.max_rows + 1 if opts.max_rows is not None else None
	name = os.path.basename(path)
	try:
		if lines:
			records = []
			with open(path, "r", encoding=encoding) as fh:
				for lineno, line in enumerate(fh, 1):
					line = line.strip()
					if not line:
						continue
					try:
						records.append(json.loads(line))
					except ValueError as exc:
						raise DataLoadError(f"Invalid JSON on line {lineno} of '{name}': {exc}")
					if limit is not None and len(records) >= limit:
						break
			df = _records_to_df(records, name)
		else:
			text = _read_text(path, encoding)
			if text.startswith("﻿"):
				text = text[1:]
			if not text.strip():
				raise DataLoadError(f"File '{name}' is empty.")
			try:
				obj = json.loads(text)
			except ValueError as exc:
				raise DataLoadError(f"Invalid JSON in '{name}': {exc}")
			df = _json_to_df(obj, name)
	except DataLoadError:
		raise
	except UnicodeDecodeError as exc:
		raise DataLoadError(f"Could not decode '{name}' as {encoding}: {exc}. Try --encoding.")
	except Exception as exc:
		raise DataLoadError(f"Could not read JSON file '{name}': {exc}")
	return df, None, False


def _is_nested(records: List[Any]) -> bool:
	for rec in records[:1000]:
		if isinstance(rec, dict) and any(isinstance(v, (dict, list)) for v in rec.values()):
			return True
	return False


def _records_to_df(records: List[Any], name: str) -> pd.DataFrame:
	if not records:
		raise DataLoadError(f"'{name}' contains no records.")
	if all(isinstance(r, dict) for r in records):
		if _is_nested(records):
			return pd.json_normalize(records)
		return pd.DataFrame.from_records(records)
	if all(isinstance(r, list) for r in records):
		return pd.DataFrame(records)
	if all(not isinstance(r, (dict, list)) for r in records):
		return pd.DataFrame({"value": records})
	raise DataLoadError(f"'{name}' mixes objects and non-objects; cannot build a table.")


def _json_to_df(obj: Any, name: str) -> pd.DataFrame:
	if isinstance(obj, list):
		return _records_to_df(obj, name)
	if isinstance(obj, dict):
		if not obj:
			raise DataLoadError(f"'{name}' contains an empty JSON object.")
		values = list(obj.values())
		# {"data": [ {...}, ... ]} style wrapper
		list_of_records = [k for k, v in obj.items() if isinstance(v, list) and v and all(isinstance(r, dict) for r in v)]
		if len(list_of_records) == 1 and len(obj) <= 3:
			return _records_to_df(obj[list_of_records[0]], name)
		# columns orient: {"col": [..]} or {"col": {"row": val}}
		if all(isinstance(v, list) for v in values):
			lengths = {len(v) for v in values}
			if len(lengths) == 1:
				return pd.DataFrame(obj)
		if all(isinstance(v, dict) for v in values):
			return pd.DataFrame(obj)
		return pd.json_normalize(obj)
	raise DataLoadError(f"'{name}' does not contain a JSON array or object.")


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def _is_text(s: pd.Series) -> bool:
	"""True for text columns: object dtype, and pandas' string dtype (the default for text in pandas 3)."""
	return pd.api.types.is_object_dtype(s.dtype) or pd.api.types.is_string_dtype(s.dtype)


def _clean(df: pd.DataFrame, raw_header, text_mode: bool, info: LoadedData) -> pd.DataFrame:
	df = df.copy()
	df = _clean_columns(df, raw_header, info)
	df = df.reset_index(drop=True)
	if df.shape[1] == 0:
		return df

	new_cols = {}
	for col in df.columns:
		s = df[col]
		if not _is_text(s):
			continue
		fast = _fast_numeric(s) if text_mode else None
		if fast is not None:
			new_cols[col] = fast
			continue
		s = _strip_and_na(s)
		s, converted, n_lost = _maybe_numeric(s, text_mode)
		if converted:
			info.converted_columns.append(col)
		if n_lost:
			info.warnings.append(
				f"Column '{col}': {n_lost} value(s) could not be read as numbers and were set to missing."
			)
		if _is_text(s) and text_mode:
			s = _maybe_bool(s)
		if _is_text(s):
			s = s.where(s.notna(), np.nan)  # one missing marker (JSON null -> NaN, not None)
		new_cols[col] = s
	if new_cols:
		for col, s in new_cols.items():
			df[col] = s
	if info.converted_columns:
		info.warnings.append(
			"Converted text to numbers in column(s): "
			+ ", ".join(f"'{c}'" for c in info.converted_columns)
			+ " (removed thousands separators/currency/% signs)."
		)

	# Drop fully empty columns and rows.
	n_rows, n_cols = df.shape
	empty_cols = [c for c in df.columns if df[c].isna().all()]
	if empty_cols:
		df = df.drop(columns=empty_cols)
	if df.shape[1] > 0:
		df = df.dropna(how="all").reset_index(drop=True)
	dropped_rows = n_rows - df.shape[0]
	if empty_cols:
		shown = ", ".join(f"'{c}'" for c in empty_cols[:10]) + (" ..." if len(empty_cols) > 10 else "")
		info.warnings.append(f"Dropped {len(empty_cols)} completely empty column(s): {shown}.")
	if dropped_rows:
		info.warnings.append(f"Dropped {dropped_rows} completely empty row(s).")
	return df


def _clean_columns(df: pd.DataFrame, raw_header, info: LoadedData) -> pd.DataFrame:
	originals = list(raw_header) if raw_header is not None else list(df.columns)
	cleaned: List[str] = []
	keys: List[str] = []
	for i, orig in enumerate(originals):
		if orig is None or (isinstance(orig, float) and np.isnan(orig)):
			orig_text = ""
		else:
			orig_text = str(orig)
		name = re.sub(r"\s+", " ", orig_text).strip()
		if name == "" or _UNNAMED_RE.match(name):
			name = f"column_{i + 1}"
		keys.append(orig_text if orig_text != "" else f"Unnamed: {i}")
		cleaned.append(name)

	# De-duplicate: second "a" -> "a_2", third -> "a_3"; avoid clashing with existing names.
	taken = set()
	counts: Dict[str, int] = {}
	final: List[str] = []
	base_names = set(cleaned)
	for name in cleaned:
		if name not in taken:
			final.append(name)
			taken.add(name)
			counts.setdefault(name, 1)
			continue
		n = counts.get(name, 1)
		while True:
			n += 1
			candidate = f"{name}_{n}"
			if candidate not in taken and candidate not in base_names:
				break
		counts[name] = n
		final.append(candidate)
		taken.add(candidate)

	renamed: Dict[str, str] = {}
	for i, (key, new) in enumerate(zip(keys, final)):
		if key == new:
			continue
		k = key
		if k in renamed:
			k = f"{key} (#{i + 1})"
		renamed[k] = new
	info.renamed_columns.update(renamed)
	df.columns = final
	return df


def _strip_and_na(s: pd.Series) -> pd.Series:
	"""Strip surrounding whitespace of strings and map NA tokens to NaN."""
	if pd.api.types.infer_dtype(s, skipna=True) == "string":
		return _map_unique(s, _strip_na_strings)
	is_str = s.map(lambda v: isinstance(v, str))
	if not is_str.any():
		return s
	out = s.copy()
	strs = s[is_str].str.strip()
	strs = strs.where(~strs.isin(_NA_SET), np.nan)
	out[is_str] = strs
	return out


def _strip_na_strings(strs: pd.Series) -> pd.Series:
	strs = strs.str.strip()
	return strs.where(~strs.isin(_NA_SET), np.nan)


def _map_unique(s: pd.Series, func, float_result: bool = False) -> pd.Series:
	"""Apply a vectorised `func` to the distinct values of a pure-string Series only.

	Columns with repeated values (the common case) are processed much faster this way.
	Non-string columns are passed to `func` directly (factorize would merge 1 and True).
	"""
	if len(s) < 1000 or pd.api.types.infer_dtype(s, skipna=True) != "string":
		res = func(s)
		return res.astype("float64") if float_result else res
	codes, uniq = pd.factorize(s, use_na_sentinel=True)
	mapped = func(pd.Series(uniq, dtype=object))
	arr = mapped.to_numpy(dtype="float64" if float_result else object)
	if len(arr) == 0:
		out = np.full(len(codes), np.nan, dtype="float64" if float_result else object)
	else:
		out = arr.take(codes)
		out[codes < 0] = np.nan
	return pd.Series(out, index=s.index, name=s.name)


def _sample(nonnull: pd.Series) -> pd.Series:
	if len(nonnull) > _SAMPLE_VALUES:
		pos = np.random.RandomState(0).randint(0, len(nonnull), _SAMPLE_VALUES)
		return nonnull.iloc[pos]
	return nonnull


def _fast_numeric(s: pd.Series) -> Optional[pd.Series]:
	"""Fast path for CSV columns that are plain numbers (no stripping/cleaning needed)."""
	nonnull = s.dropna()
	if nonnull.empty:
		return None
	sample = _sample(nonnull)
	if sample.str.match(_LEADING_ZERO_RE).any():
		return None
	if pd.to_numeric(sample, errors="coerce").isna().any():
		return None
	full = pd.to_numeric(nonnull, errors="coerce")
	if full.isna().any():
		return None
	return _finalize_numeric(s, full)


def _maybe_numeric(s: pd.Series, text_mode: bool) -> Tuple[pd.Series, bool, int]:
	"""Try to turn a text column into numbers.

	Returns (series, converted, n_lost). `converted` is True when the column counts as
	"numbers stored as text": cleaning was needed, or (for typed sources such as Excel/JSON)
	the values were strings. Plain numeric columns of a CSV (read as text) are not reported.
	`n_lost` counts non-missing values that could not be parsed and became NaN.
	"""
	nonnull = s.dropna()
	if nonnull.empty:
		return s, False, 0
	raw_sample = _sample(nonnull)
	sample = raw_sample.astype(str)

	# Identifiers with leading zeros ("00123") and date-like values stay as text.
	if sample.str.match(_LEADING_ZERO_RE).any():
		return s, False, 0
	if sample.str.match(_DATE_RE).mean() > 0.5:
		return s, False, 0

	full_text = nonnull if pd.api.types.infer_dtype(nonnull, skipna=True) == "string" else nonnull.astype(str)
	# 1) Plain numbers (what pandas would parse on its own).
	plain = pd.to_numeric(sample, errors="coerce")
	if plain.notna().all():
		full = _map_unique(full_text, lambda u: pd.to_numeric(u, errors="coerce"), float_result=True)
		if full.notna().all():
			has_text = (not text_mode) and bool(raw_sample.map(lambda v: isinstance(v, str)).any())
			return _finalize_numeric(s, full), has_text, 0

	# 2) Cleaned numbers: currency, %, spaces, thousands separators, decimal comma.
	cleaned_sample = _strip_symbols(sample)
	style = _number_style(cleaned_sample)
	if style is None:
		return s, False, 0
	full = _map_unique(full_text, lambda u: _parse_style(_strip_symbols(u), style), float_result=True)
	if float(full.notna().mean()) < _NUMERIC_THRESHOLD:
		return s, False, 0
	n_lost = int(full.isna().sum())
	return _finalize_numeric(s, full.dropna()), True, n_lost


def _strip_symbols(text: pd.Series) -> pd.Series:
	text = text.str.replace(_CURRENCY_RE, "", regex=True)
	return text.str.replace(r"^\((.+)\)$", r"-\1", regex=True)


def _number_style(cleaned: pd.Series) -> Optional[str]:
	"""Return "us" (1,234.5), "eu" (1.234,5) or None if the sample is not numeric enough."""
	if cleaned.empty:
		return None
	has_digit = cleaned.str.contains(r"\d", regex=True)
	us_ok = cleaned.str.match(_US_RE) & has_digit
	eu_ok = cleaned.str.match(_EU_RE) & has_digit
	us_ratio = float(us_ok.mean())
	eu_ratio = float(eu_ok.mean())
	# Unambiguous decimal comma: "12,5", "1.234,56" (comma not followed by exactly 3 digits,
	# or a dot appearing before the comma).
	eu_evidence = int(cleaned.str.contains(r"(?:,\d{1,2}$|,\d{4,}$|\.\d{3},)", regex=True).sum())
	us_evidence = int(cleaned.str.contains(r"(?:\.\d{1,2}$|\.\d{4,}$|,\d{3}\.)", regex=True).sum())
	if eu_ratio >= _NUMERIC_THRESHOLD and eu_evidence > 0 and us_evidence == 0:
		return "eu"
	if us_ratio >= _NUMERIC_THRESHOLD:
		return "us"
	if eu_ratio >= _NUMERIC_THRESHOLD:
		return "eu"
	return None


def _parse_style(cleaned: pd.Series, style: str) -> pd.Series:
	if style == "eu":
		valid = cleaned.str.match(_EU_RE)
		text = cleaned.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
	else:
		valid = cleaned.str.match(_US_RE)
		text = cleaned.str.replace(",", "", regex=False)
	out = pd.to_numeric(text.where(valid), errors="coerce")
	return out


def _finalize_numeric(original: pd.Series, parsed_nonnull: pd.Series) -> pd.Series:
	"""Put parsed values back in place; int64 when integral with no missing, else float64."""
	out = pd.Series(np.nan, index=original.index, dtype="float64")
	out.loc[parsed_nonnull.index] = parsed_nonnull.astype("float64").values
	if out.notna().all():
		vals = out.values
		if np.all(np.isfinite(vals)) and np.all(np.mod(vals, 1) == 0) and np.all(np.abs(vals) < 2 ** 53):
			return out.astype("int64")
	return out


def _maybe_bool(s: pd.Series) -> pd.Series:
	nonnull = s.dropna()
	if nonnull.empty:
		return s
	tokens = _BOOL_TRUE | _BOOL_FALSE
	if not _sample(nonnull).isin(tokens).all() or not nonnull.isin(tokens).all():
		return s
	is_true = s.isin(_BOOL_TRUE)
	if s.notna().all():
		return is_true
	return is_true.astype(object).where(s.notna(), np.nan)
