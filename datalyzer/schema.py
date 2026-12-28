"""
Data-understanding layer for Smart Datalyzer.

This module decides, once, what every column is (its ColumnRole) and what
learning task every target implies (its TaskType). Every other module reads
those decisions from the DatasetSchema instead of re-deriving them with dtype
checks.

Public API
	infer_column_role(s)                    -> (ColumnRole, reason)
	detect_task(y)                          -> (TaskType, reason)
	infer_schema(df, targets, overrides)    -> DatasetSchema
	apply_schema(df, schema)                -> DataFrame (copy; dtypes match roles)
	schema_table(schema)                    -> list[dict] for display

Column role rules (evaluated in this order on the non-null values)
	1. EMPTY        missing fraction > EMPTY_THRESHOLD (0.9), or no rows at all.
	2. CONSTANT     exactly one distinct non-null value.
	3. BOOLEAN      bool dtype, or exactly two distinct values (yes/no, 0/1, M/F...).
	                Exception: a datetime64 column stays DATETIME.
	4. DATETIME     datetime64 dtype; or strings where >= 90% of a sample (<= 1000
	                values) parse as dates and are not plain numbers ("2023", "12345"
	                and numeric dtypes are never dates). A value must contain a digit.
	5. Numeric data (numeric dtype, or strings where >= 95% of a sample parse as
	   numbers after stripping thousands separators, currency symbols, %, spaces;
	   strings with leading zeros such as "00123" are codes, not numbers):
	      ID           integer-valued, >= 20 non-null rows, and either
	                   - an identifier-like name and unique ratio >= 0.9, or
	                   - a consecutive sequence starting at 0 or 1 (a row index), or
	                   - a name with the word id, uuid or guid and more than 20 distinct
	                     values (at least 5% of the rows, or 100), even when they repeat.
	                   Float columns with decimals are never IDs.
	      CATEGORICAL  integer-valued with <= 10 distinct values that are near-consecutive
	                   (max - min <= 2 * distinct, e.g. ratings 1..5); spread-out levels
	                   such as 800/900/1000 are measured settings and stay NUMERIC.
	      NUMERIC      everything else.
	6. Category dtype   -> CATEGORICAL.
	7. Other strings:
	      ID           >= 20 non-null rows, unique ratio >= 0.95 (>= 0.9 with an
	                   identifier-like name) and on average <= 3 words per value; or the
	                   same id/uuid/guid rule for repeated values as for numbers.
	      TEXT         average length > 30 characters, or unique ratio > 0.5 with
	                   on average > 3 words.
	      high cardinality (> 50 distinct and unique ratio > 0.5):
	                   ID when values are single tokens and unique ratio >= 0.8,
	                   otherwise TEXT.
	      CATEGORICAL  everything else.

Identifier-like names: a word (split on non-alphanumerics and camelCase) equal
to id, ids, uuid, guid, key, pk, code or idx, or a last word number, no, nr, num.
"customer_id", "CustomerID", "order-no" and "uuid" match; "paid", "video" do not.

Task rules (detect_task) -- the ONE rule used everywhere:
	< 2 distinct non-null values           -> NONE
	bool dtype or exactly 2 distinct values -> BINARY
	non-numeric                             -> MULTICLASS
	numeric with non-integer values         -> REGRESSION
	integer-valued with <= 10 distinct values, or <= 20 distinct values that
	are at most 5% of the non-null rows     -> MULTICLASS
	otherwise                               -> REGRESSION
Strings that are >= 95% numeric (after cleaning) are treated as numbers.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from .contracts import (
	EMPTY_THRESHOLD,
	ColumnInfo,
	ColumnRole,
	DatasetSchema,
	SchemaOverrides,
	TargetInfo,
	TaskType,
)

__all__ = [
	"infer_column_role",
	"detect_task",
	"infer_schema",
	"apply_schema",
	"schema_table",
]

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

STRING_SAMPLE_SIZE = 10000      # non-null values sampled for string checks
DATE_SAMPLE_SIZE = 1000         # non-null values sampled for date parsing
DATE_PARSE_THRESHOLD = 0.9
NUMERIC_PARSE_THRESHOLD = 0.95
LEADING_ZERO_THRESHOLD = 0.1    # share of numeric strings like "007" that marks codes
ID_MIN_ROWS = 20
ID_UNIQUE_RATIO = 0.95
ID_UNIQUE_RATIO_HINTED = 0.9
ID_HIGH_CARD_RATIO = 0.8
ID_REPEATED_MIN = 20            # a column named "id" with more distinct values than this may repeat them
ID_REPEATED_MANY = 100          # ... and with this many it is an ID however long the file is
ID_REPEATED_RATIO = 0.05
MAX_INT_CATEGORIES = 10         # integer columns with <= this many near-consecutive values are categorical
TEXT_AVG_LENGTH = 30
TEXT_AVG_WORDS = 3
TEXT_UNIQUE_RATIO = 0.5
HIGH_CARDINALITY = 50
TASK_MAX_CLASSES_SMALL = 10
TASK_MAX_CLASSES = 20
TASK_MAX_CLASS_RATIO = 0.05
MANY_CLASSES = 50
_RANDOM_STATE = 0

_OVERRIDE_FLAGS = (
	# (SchemaOverrides attribute, how the user set it, role)
	("id_cols", "--type id", ColumnRole.ID),
	("categorical_cols", "--type category", ColumnRole.CATEGORICAL),
	("numeric_cols", "--type number", ColumnRole.NUMERIC),
	("datetime_cols", "--type date", ColumnRole.DATETIME),
	("text_cols", "--type text", ColumnRole.TEXT),
)
_IGNORE_FLAG = "--type ignore"
_TASK_FLAG = "--task"

_ID_TOKENS = frozenset({"id", "ids", "uuid", "guid", "key", "pk", "code", "idx"})
_STRONG_ID_TOKENS = frozenset({"id", "ids", "uuid", "guid"})  # an identifier even when values repeat
_ID_SUFFIXES = frozenset({"number", "no", "nr", "num"})
_NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none", "-", "--", "?"})
_CLASSIFICATION_TASKS = (TaskType.BINARY, TaskType.MULTICLASS)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _fmt(value: Any, limit: int = 30) -> str:
	text = str(value)
	return text if len(text) <= limit else text[: limit - 3] + "..."


def _pct(frac: float) -> str:
	return "{:.0%}".format(frac)


def _nunique(values: pd.Series) -> int:
	"""Exact number of distinct non-null values (unhashable values compared as strings)."""
	try:
		return int(values.nunique(dropna=True))
	except TypeError:
		return int(values.astype(str).nunique(dropna=True))


def _sample(values: pd.Series, n: int) -> pd.Series:
	"""Deterministic sample of at most n values."""
	if len(values) <= n:
		return values
	return values.sample(n=n, random_state=_RANDOM_STATE)


def _name_words(name: Any) -> List[str]:
	"""Lowercase words of a column name: "CustomerID" -> customer, id."""
	if name is None:
		return []
	text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
	text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", text)
	return [t.lower() for t in re.split(r"[^A-Za-z0-9]+", text) if t]


def _repeated_id(name: Any, n_unique: int, n: int) -> Optional[str]:
	"""Reason when a column named id/uuid/guid identifies something that has several rows, else None."""
	if not _STRONG_ID_TOKENS.intersection(_name_words(name)) or n_unique <= ID_REPEATED_MIN:
		return None
	if n_unique < ID_REPEATED_MANY and n_unique < ID_REPEATED_RATIO * n:
		return None  # a handful of groups, such as 25 shops in 10,000 rows
	return "named like an identifier: {} distinct values, each in about {:.0f} rows".format(n_unique, n / n_unique)


def _has_id_hint(name: Any) -> bool:
	"""True when the column name looks like an identifier (word-boundary aware)."""
	tokens = _name_words(name)
	if not tokens:
		return False
	return any(t in _ID_TOKENS for t in tokens) or tokens[-1] in _ID_SUFFIXES


def _is_string_like(s: pd.Series) -> bool:
	return ptypes.is_object_dtype(s.dtype) or ptypes.is_string_dtype(s.dtype)


def _is_real_numeric(s: pd.Series) -> bool:
	"""Numeric dtype of any width (incl. nullable Int64/Float64), excluding bool."""
	return ptypes.is_numeric_dtype(s.dtype) and not ptypes.is_bool_dtype(s.dtype)


def _clean_numeric_text(s: pd.Series) -> pd.Series:
	"""Strip currency symbols, thousands separators, % and whitespace from strings."""
	t = s.astype(str).str.strip()
	t = t.str.replace(r"^\((.*)\)$", r"-\1", regex=True)            # (5.00) -> -5.00
	t = t.str.replace(r"[$€£¥₹%,\s]", "", regex=True)
	t = t.str.replace(r"^([+-]?)(?:rs\.?|inr|usd|eur|gbp)", r"\1", regex=True, case=False)
	return t


def _to_numeric_clean(s: pd.Series) -> pd.Series:
	"""Convert a string series to float, NaN where conversion fails or value was missing."""
	cleaned = _clean_numeric_text(s)
	out = pd.to_numeric(cleaned, errors="coerce")
	out = pd.Series(np.asarray(out, dtype="float64"), index=s.index, name=s.name)
	out[s.isna().to_numpy()] = np.nan
	return out


def _numeric_string_stats(str_sample: pd.Series) -> Tuple[float, float, int]:
	"""(fraction parsing as numbers, fraction of numbers with leading zeros, n considered).

	Blank strings and common null tokens ("NA", "null", "-") are not counted.
	"""
	stripped = str_sample.str.strip()
	keep = ~stripped.str.lower().isin(_NULL_TOKENS)
	considered = stripped[keep]
	if considered.empty:
		return 0.0, 0.0, 0
	cleaned = _clean_numeric_text(considered)
	nums = pd.to_numeric(cleaned, errors="coerce")
	ok = nums.notna()
	frac = float(ok.mean())
	if ok.sum() == 0:
		return frac, 0.0, len(considered)
	leading = cleaned[ok].str.match(r"^[+-]?0\d").mean()
	return frac, float(leading), len(considered)


def _to_datetime(values: Any) -> Any:
	"""pd.to_datetime(errors="coerce") that tolerates mixed formats and time zones."""
	with warnings.catch_warnings():
		warnings.simplefilter("ignore")
		attempts = (
			{"format": "mixed"},
			{"format": "mixed", "utc": True},
			{},
			{"utc": True},
		)
		for kwargs in attempts:
			try:
				out = pd.to_datetime(values, errors="coerce", **kwargs)
			except (TypeError, ValueError, OverflowError):
				continue
			if ptypes.is_datetime64_any_dtype(getattr(out, "dtype", None)):
				return out
		if isinstance(values, pd.Series):
			return pd.to_datetime(values.astype(str), errors="coerce", utc=True)
		return pd.to_datetime(pd.Series(values).astype(str), errors="coerce", utc=True)


def _date_fraction(nn: pd.Series) -> float:
	"""Share of a non-null sample that parses as dates and is not a plain number."""
	sample = _sample(nn, DATE_SAMPLE_SIZE)
	as_str = sample.astype(str).str.strip()
	candidate = as_str.str.contains(r"\d", regex=True)
	numeric_like = pd.to_numeric(_clean_numeric_text(as_str), errors="coerce").notna()
	candidate = candidate & ~numeric_like
	if candidate.mean() < DATE_PARSE_THRESHOLD:
		return 0.0
	# Cheap pre-check on a few values before parsing the whole sample.
	head = sample[candidate.to_numpy()].head(20)
	try:
		parsed_head = _to_datetime(head)
	except Exception:
		return 0.0
	if pd.Series(parsed_head).notna().mean() < 0.5:
		return 0.0
	try:
		parsed = _to_datetime(sample)
	except Exception:
		return 0.0
	parsed_ok = pd.Series(np.asarray(pd.Series(parsed).notna()), index=sample.index)
	return float((parsed_ok & candidate).mean())


def _integer_valued(vals: np.ndarray) -> bool:
	if vals.size == 0:
		return False
	with np.errstate(invalid="ignore"):
		return bool(np.all(np.mod(vals, 1) == 0))


# ---------------------------------------------------------------------------
# Column roles
# ---------------------------------------------------------------------------

def _numeric_role(vals: np.ndarray, n_unique: int, name: Any, source: str) -> Tuple[ColumnRole, str]:
	"""Role for numeric data. `vals` are the non-null values as float64."""
	n = int(vals.size)
	is_int = _integer_valued(vals)
	hinted = _has_id_hint(name)
	if is_int and n >= ID_MIN_ROWS:
		ratio = n_unique / n
		if hinted and ratio >= ID_UNIQUE_RATIO_HINTED:
			return ColumnRole.ID, "{} unique integer values named like an identifier".format(_pct(ratio))
		lo, hi = float(vals.min()), float(vals.max())
		if n_unique == n and lo in (0.0, 1.0) and hi - lo + 1 == n_unique:
			return ColumnRole.ID, "consecutive integer sequence {}..{} (looks like a row index)".format(int(lo), int(hi))
		repeated = _repeated_id(name, n_unique, n)
		if repeated:
			return ColumnRole.ID, repeated
	if is_int and n_unique <= MAX_INT_CATEGORIES:
		# Codes are (near-)consecutive (1..5, 0..3); spread-out levels such as
		# 800/900/1000 or 10/15/20 are measured settings and stay numeric.
		span = float(vals.max()) - float(vals.min())
		if span <= 2 * n_unique:
			return ColumnRole.CATEGORICAL, "{} distinct values: few distinct integer values, treated as categories{}".format(
				n_unique, source)
		return ColumnRole.NUMERIC, "{} distinct integer levels spread over {:g}..{:g}: treated as a numeric setting{}".format(
			n_unique, float(vals.min()), float(vals.max()), source)
	kind = "integer" if is_int else "numeric"
	return ColumnRole.NUMERIC, "{} distinct {} values{}".format(n_unique, kind, source)


def _string_role(nn: pd.Series, n_unique: int, name: Any) -> Tuple[ColumnRole, str]:
	"""Role for object/string data (non-null values)."""
	n = len(nn)
	ratio = n_unique / n
	hinted = _has_id_hint(name)
	str_sample = _sample(nn, STRING_SAMPLE_SIZE).astype(str)

	frac_num, leading_zero, considered = _numeric_string_stats(str_sample)
	codes_with_zeros = False
	if considered and frac_num >= NUMERIC_PARSE_THRESHOLD:
		if leading_zero >= LEADING_ZERO_THRESHOLD:
			codes_with_zeros = True
		else:
			conv = _to_numeric_clean(nn).dropna()
			vals = conv.to_numpy(dtype="float64")
			if vals.size:
				source = " ({} of values parse as numbers after removing separators/currency/%)".format(
					_pct(frac_num))
				return _numeric_role(vals, int(pd.Series(vals).nunique()), name, source)

	if not codes_with_zeros:
		frac_date = _date_fraction(nn)
		if frac_date >= DATE_PARSE_THRESHOLD:
			return ColumnRole.DATETIME, "{} of sampled values parse as dates".format(_pct(frac_date))

	stripped = str_sample.str.strip()
	lengths = stripped.str.len()
	avg_len = float(lengths.mean()) if len(lengths) else 0.0
	words = stripped.str.count(r"\s+") + (lengths > 0).astype(int)
	avg_words = float(words.mean()) if len(words) else 0.0

	if n >= ID_MIN_ROWS and avg_words <= TEXT_AVG_WORDS:
		threshold = ID_UNIQUE_RATIO_HINTED if hinted else ID_UNIQUE_RATIO
		if ratio >= threshold:
			why = " named like an identifier" if hinted else ""
			return ColumnRole.ID, "{} unique string values{}".format(_pct(ratio), why)
		repeated = _repeated_id(name, n_unique, n)
		if repeated:
			return ColumnRole.ID, repeated

	if avg_len > TEXT_AVG_LENGTH:
		return ColumnRole.TEXT, "free text: average length {:.0f} characters".format(avg_len)
	if ratio > TEXT_UNIQUE_RATIO and avg_words > TEXT_AVG_WORDS:
		return ColumnRole.TEXT, "free text: {} unique values averaging {:.1f} words".format(_pct(ratio), avg_words)

	if n_unique > HIGH_CARDINALITY and ratio > TEXT_UNIQUE_RATIO:
		if avg_words <= 1.5 and ratio >= ID_HIGH_CARD_RATIO:
			return ColumnRole.ID, "{} distinct single-token values ({} unique): identifier-like codes".format(
				n_unique, _pct(ratio))
		return ColumnRole.TEXT, "{} distinct values ({} unique): too many levels to treat as categories".format(
			n_unique, _pct(ratio))

	if codes_with_zeros:
		return ColumnRole.CATEGORICAL, "{} distinct numeric-looking codes with leading zeros".format(n_unique)
	return ColumnRole.CATEGORICAL, "{} distinct string values".format(n_unique)


def _analyze(s: pd.Series) -> Tuple[ColumnRole, str, int, int]:
	"""(role, reason, n_unique, n_missing) for one column."""
	n = len(s)
	if n == 0:
		return ColumnRole.EMPTY, "column has no rows", 0, 0
	n_missing = int(s.isna().sum())
	missing_frac = n_missing / n
	if missing_frac > EMPTY_THRESHOLD:
		nn = s.dropna()
		return (ColumnRole.EMPTY, "{} of values are missing (threshold {})".format(
			_pct(missing_frac), _pct(EMPTY_THRESHOLD)), _nunique(nn), n_missing)

	nn = s.dropna()
	k = _nunique(nn)
	if k == 1:
		return ColumnRole.CONSTANT, "only one distinct value ({})".format(_fmt(nn.iloc[0])), k, n_missing

	is_datetime = ptypes.is_datetime64_any_dtype(s.dtype)
	if ptypes.is_bool_dtype(s.dtype):
		return ColumnRole.BOOLEAN, "boolean dtype", k, n_missing
	if k == 2 and not is_datetime:
		try:
			vals = sorted(nn.unique().tolist(), key=str)
		except TypeError:
			vals = sorted(nn.astype(str).unique().tolist())
		return ColumnRole.BOOLEAN, "exactly 2 distinct values ({}, {})".format(_fmt(vals[0]), _fmt(vals[1])), k, n_missing

	if is_datetime:
		return ColumnRole.DATETIME, "datetime dtype", k, n_missing
	if ptypes.is_timedelta64_dtype(s.dtype):
		return ColumnRole.NUMERIC, "timedelta dtype (durations, converted to seconds)", k, n_missing
	if isinstance(s.dtype, pd.CategoricalDtype):
		return ColumnRole.CATEGORICAL, "category dtype with {} levels in use".format(k), k, n_missing

	if _is_real_numeric(s):
		vals = np.asarray(nn.to_numpy(dtype="float64", na_value=np.nan), dtype="float64")
		role, reason = _numeric_role(vals, k, s.name, " ({} dtype)".format(s.dtype))
		return role, reason, k, n_missing

	role, reason = _string_role(nn, k, s.name)
	return role, reason, k, n_missing


def infer_column_role(s: pd.Series) -> Tuple[ColumnRole, str]:
	"""Decide the role of one column and explain why.

	See the module docstring for the full, ordered rule list. The series name
	is used for identifier-name hints. The input is never modified.
	"""
	role, reason, _, _ = _analyze(s)
	return role, reason


# ---------------------------------------------------------------------------
# Task detection
# ---------------------------------------------------------------------------

def detect_task(y: pd.Series) -> Tuple[TaskType, str]:
	"""The single regression-vs-classification rule used everywhere.

	- fewer than 2 distinct non-null values  -> NONE
	- bool dtype or exactly 2 distinct values -> BINARY
	- non-numeric (after trying to parse numeric strings) -> MULTICLASS
	- numeric with non-integer values         -> REGRESSION
	- integer-valued: <= 10 distinct values, or <= 20 distinct values that are at
	  most 5% of the non-null rows            -> MULTICLASS, else REGRESSION
	"""
	nn = y.dropna()
	k = _nunique(nn)
	if k == 0:
		return TaskType.NONE, "target has no non-missing values"
	if k < 2:
		return TaskType.NONE, "target has a single value ({})".format(_fmt(nn.iloc[0]))
	if ptypes.is_bool_dtype(y.dtype):
		return TaskType.BINARY, "boolean target -> binary classification"
	if k == 2:
		try:
			vals = sorted(nn.unique().tolist(), key=str)
		except TypeError:
			vals = sorted(nn.astype(str).unique().tolist())
		return TaskType.BINARY, "2 distinct values ({}, {}) -> binary classification".format(
			_fmt(vals[0]), _fmt(vals[1]))

	vals = None
	if _is_real_numeric(y):
		vals = np.asarray(nn.to_numpy(dtype="float64", na_value=np.nan), dtype="float64")
	elif _is_string_like(y) and not isinstance(y.dtype, pd.CategoricalDtype):
		frac, leading, considered = _numeric_string_stats(_sample(nn, STRING_SAMPLE_SIZE).astype(str))
		if considered and frac >= NUMERIC_PARSE_THRESHOLD and leading < LEADING_ZERO_THRESHOLD:
			conv = _to_numeric_clean(nn).dropna()
			if len(conv):
				vals = conv.to_numpy(dtype="float64")
				k = int(conv.nunique())

	if vals is None:
		if k > MANY_CLASSES:
			return TaskType.MULTICLASS, "{} distinct non-numeric labels -> multiclass classification (more than {} classes)".format(
				k, MANY_CLASSES)
		return TaskType.MULTICLASS, "{} distinct non-numeric labels -> multiclass classification".format(k)

	n = int(vals.size)
	if not _integer_valued(vals):
		return TaskType.REGRESSION, "non-integer numeric values ({} distinct) -> regression".format(k)
	ratio = k / n if n else 1.0
	if k <= TASK_MAX_CLASSES_SMALL:
		return TaskType.MULTICLASS, "{} distinct integer values in {} rows -> multiclass classification".format(k, n)
	if k <= TASK_MAX_CLASSES and ratio <= TASK_MAX_CLASS_RATIO:
		return TaskType.MULTICLASS, "{} distinct integer values in {} rows ({:.1%} of rows) -> multiclass classification".format(
			k, n, ratio)
	return TaskType.REGRESSION, "{} distinct integer values in {} rows -> regression".format(k, n)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def _first_series(df: pd.DataFrame, position: int) -> pd.Series:
	return df.iloc[:, position]


def infer_schema(
	df: pd.DataFrame,
	targets: Optional[List[str]] = None,
	overrides: Optional[SchemaOverrides] = None,
) -> DatasetSchema:
	"""Infer the role of every column and the task of every requested target.

	- targets None/[] -> profiling mode (schema.targets == []).
	- A target missing from df is skipped with a warning; no replacement is guessed.
	- Override lists force a role (overridden=True, reason "set by --type <type>").
	  ignore_cols are removed from `columns` and listed in `ignored`.
	  overrides.task forces the task of every target.
	- Unknown override columns produce warnings, never exceptions.
	- Targets keep an entry in `columns` (columns_with_role excludes them by default).
	The input DataFrame is never modified.
	"""
	overrides = overrides or SchemaOverrides()
	if targets is None:
		targets = []
	elif isinstance(targets, str):
		targets = [targets]
	warn: List[str] = []

	# Column positions (first occurrence of duplicated names wins).
	positions: Dict[Any, int] = {}
	for i, c in enumerate(df.columns):
		if c in positions:
			msg = "Duplicate column name '{}'; only the first occurrence is analysed".format(c)
			if msg not in warn:
				warn.append(msg)
			continue
		positions[c] = i
	available = list(positions)

	def _known(col: Any, flag: str) -> bool:
		if col in positions:
			return True
		warn.append("{}: column '{}' not found; ignored".format(flag, col))
		return False

	ignored: List[Any] = []
	for c in overrides.ignore_cols or []:
		if _known(c, _IGNORE_FLAG) and c not in ignored:
			ignored.append(c)
	ignored_set = set(ignored)

	forced: Dict[Any, Tuple[ColumnRole, str]] = {}
	for attr, flag, role in _OVERRIDE_FLAGS:
		for c in getattr(overrides, attr, None) or []:
			if not _known(c, flag):
				continue
			if c in ignored_set:
				warn.append("Column '{}' is in both {} and {}; it is ignored".format(c, flag, _IGNORE_FLAG))
				continue
			if c in forced and forced[c][0] != role:
				warn.append("Column '{}' is listed in both {} and {}; using {}".format(
					c, forced[c][1], flag, forced[c][1]))
				continue
			forced[c] = (role, flag)

	columns: Dict[Any, ColumnInfo] = {}
	n_rows = int(len(df))
	for c, pos in positions.items():
		if c in ignored_set:
			continue
		s = _first_series(df, pos)
		role, reason, k, n_missing = _analyze(s)
		overridden = False
		if c in forced:
			role, flag = forced[c]
			reason = "set by {}".format(flag)
			overridden = True
		missing_pct = round(100.0 * n_missing / n_rows, 2) if n_rows else 0.0
		columns[c] = ColumnInfo(
			name=c,
			role=role,
			dtype=str(s.dtype),
			n_unique=int(k),
			missing_pct=float(missing_pct),
			reason=reason,
			overridden=overridden,
		)

	forced_task: Optional[TaskType] = None
	if overrides.task is not None:
		try:
			forced_task = TaskType(overrides.task)
		except ValueError:
			warn.append("{}: unknown task '{}'; detecting the task automatically".format(_TASK_FLAG, overrides.task))

	target_infos: List[TargetInfo] = []
	seen = set()
	for t in targets:
		if t in seen:
			continue
		seen.add(t)
		if t not in positions:
			shown = ", ".join(str(c) for c in available[:20])
			if len(available) > 20:
				shown += ", ... ({} columns)".format(len(available))
			warn.append("Target '{}' not found; available: {}".format(t, shown))
			continue
		if t in ignored_set:
			warn.append("Target '{}' is listed in {}; it is dropped as a target".format(t, _IGNORE_FLAG))
			continue
		y = _first_series(df, positions[t])
		if forced_task is not None:
			task, reason, overridden = forced_task, "set by {}".format(_TASK_FLAG), True
		else:
			task, reason = detect_task(y)
			overridden = False
		n_classes: Optional[int] = None
		if task in _CLASSIFICATION_TASKS:
			n_classes = int(columns[t].n_unique)
		target_infos.append(TargetInfo(
			name=t,
			task=task,
			n_missing=int(y.isna().sum()),
			n_classes=n_classes,
			reason=reason,
			overridden=overridden,
		))

	return DatasetSchema(
		columns=columns,
		targets=target_infos,
		n_rows=n_rows,
		n_cols=len(columns),
		ignored=ignored,
		warnings=warn,
	)


def _convert_numeric(s: pd.Series) -> pd.Series:
	if _is_real_numeric(s):
		return s
	if ptypes.is_bool_dtype(s.dtype):
		return s.astype("float64").where(s.notna())
	if ptypes.is_timedelta64_dtype(s.dtype):
		return s.dt.total_seconds()
	if ptypes.is_datetime64_any_dtype(s.dtype):
		return s
	if isinstance(s.dtype, pd.CategoricalDtype):
		s = s.astype(object)
	return _to_numeric_clean(s)


def _convert_datetime(s: pd.Series) -> pd.Series:
	if ptypes.is_datetime64_any_dtype(s.dtype):
		return s
	if _is_real_numeric(s):
		vals = s.dropna()
		if len(vals) and _integer_valued(vals.to_numpy(dtype="float64")) and vals.between(1000, 9999).all():
			text = s.astype("Float64").astype(str).str.replace(r"\.0$", "", regex=True)
			out = pd.to_datetime(text, format="%Y", errors="coerce")
			return pd.Series(out, index=s.index, name=s.name)
		s = s.astype(object).where(s.notna(), None).map(
			lambda v: None if v is None else re.sub(r"\.0$", "", str(v)))
	if isinstance(s.dtype, pd.CategoricalDtype):
		s = s.astype(object)
	out = _to_datetime(s)
	return pd.Series(out, index=s.index, name=s.name)


def apply_schema(df: pd.DataFrame, schema: DatasetSchema) -> pd.DataFrame:
	"""Return a copy of df whose dtypes match the schema roles.

	- NUMERIC columns become float/int dtype (strings are cleaned of thousands
	  separators, currency symbols, % and whitespace, then pd.to_numeric(errors="coerce");
	  "12%" becomes 12.0, not 0.12; timedeltas become seconds).
	- DATETIME columns become datetime64 (pd.to_datetime(errors="coerce", format="mixed");
	  mixed time zones are converted to UTC; integer years 1000-9999 become Jan 1).
	- Columns in schema.ignored are dropped.
	- Everything else is unchanged. The input DataFrame is never modified.
	"""
	ignored = [c for c in schema.ignored if c in df.columns]
	out = df.drop(columns=ignored) if ignored else df.copy()
	if ignored:
		out = out.copy()

	converted: Dict[int, pd.Series] = {}
	seen = set()
	for i, c in enumerate(out.columns):
		if c in seen:
			continue
		seen.add(c)
		info = schema.columns.get(c)
		if info is None:
			continue
		s = out.iloc[:, i]
		if info.role == ColumnRole.NUMERIC:
			new = _convert_numeric(s)
		elif info.role == ColumnRole.DATETIME:
			new = _convert_datetime(s)
		else:
			continue
		if new is not s:
			converted[i] = new

	if not converted:
		return out
	if out.columns.is_unique:
		for i, new in converted.items():
			out[out.columns[i]] = new
		return out
	parts = [converted.get(i, out.iloc[:, i]) for i in range(out.shape[1])]
	rebuilt = pd.concat(parts, axis=1)
	rebuilt.columns = out.columns
	return rebuilt


def schema_table(schema: DatasetSchema) -> List[Dict[str, Any]]:
	"""Rows for display: one per analysed column (ignored columns are not listed)."""
	targets = set(schema.target_names)
	rows = []
	for c, info in schema.columns.items():
		rows.append({
			"column": c,
			"role": info.role.value,
			"dtype": info.dtype,
			"unique": info.n_unique,
			"missing_pct": info.missing_pct,
			"reason": info.reason,
			"overridden": info.overridden,
			"is_target": c in targets,
		})
	return rows
