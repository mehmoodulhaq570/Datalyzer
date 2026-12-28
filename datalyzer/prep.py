"""
Model data preparation: turn a schema-typed DataFrame into (X, y) for sklearn.

X contains only FEATURE_ROLES columns (ID / TEXT / CONSTANT / EMPTY and the
targets are never features), is all-float and has no missing values:

	NUMERIC              -> median imputation
	BOOLEAN, CATEGORICAL -> most-frequent imputation, levels beyond the top 50
	                        collapsed to "__other__", then ordinal encoding
	DATETIME             -> col__year, col__month, col__dayofweek,
	                        col__days_since_min (each median-imputed)

y has the rows with a missing target dropped; it is label-encoded (0..k-1 ints)
for BINARY / MULTICLASS targets and float for REGRESSION. For classification
the original class labels (as strings, in code order) are in y.attrs["classes"].
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from datalyzer.contracts import ColumnRole, DatasetSchema, TaskType

MAX_CATEGORY_LEVELS = 50
LARGEST = 1e30  # models work in 32-bit floats; larger values are cut off here
OTHER_LEVEL = "__other__"
DATETIME_SUFFIXES = ("year", "month", "dayofweek", "days_since_min")
CLASSIFICATION_TASKS = (TaskType.BINARY, TaskType.MULTICLASS)


# ---------------------------------------------------------------------------
# Small conversion helpers (also used by analyses.py)
# ---------------------------------------------------------------------------

def to_float(s: pd.Series) -> pd.Series:
	"""Numeric (any width, nullable, bool) -> float64 Series with NaN for missing and infinite values."""
	if pd.api.types.is_bool_dtype(s):
		values = s.astype("boolean").to_numpy(dtype="float64", na_value=np.nan)
		return pd.Series(values, index=s.index, name=s.name)
	if pd.api.types.is_datetime64_any_dtype(s):
		return datetime_to_days(s)
	num = pd.to_numeric(s, errors="coerce")
	values = pd.Series(num).to_numpy(dtype="float64", na_value=np.nan)
	if np.isinf(values).any():
		values = np.where(np.isinf(values), np.nan, values)
	return pd.Series(values, index=s.index, name=s.name)


def datetime_to_days(s: pd.Series) -> pd.Series:
	"""Datetime -> float days since the Unix epoch (NaN for missing)."""
	dt = pd.to_datetime(s, errors="coerce")
	if getattr(dt.dt, "tz", None) is not None:
		dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
	epoch = pd.Timestamp("1970-01-01")
	days = (dt - epoch).dt.total_seconds() / 86400.0
	return pd.Series(days.to_numpy(dtype="float64", na_value=np.nan), index=s.index, name=s.name)


def to_labels(s: pd.Series) -> pd.Series:
	"""Any series -> object series of str labels, NaN kept as NaN.

	Whole numbers stored as floats (an integer column with gaps) read "1", not "1.0".
	"""
	obj = s.astype(object)
	if pd.api.types.is_float_dtype(s):
		values = s.to_numpy(dtype="float64", na_value=np.nan)
		finite = values[np.isfinite(values)]
		if finite.size and np.all(np.mod(finite, 1) == 0) and np.abs(finite).max() < 1e15:
			return obj.map(lambda v: v if _is_missing(v) or not np.isfinite(v) else str(int(v)))
	return obj.map(lambda v: v if _is_missing(v) else str(v))


def boolean_to_float(s: pd.Series) -> pd.Series:
	"""BOOLEAN column (bool, 0/1, yes/no, ...) -> 0/1 floats (NaN kept)."""
	if pd.api.types.is_bool_dtype(s):
		return to_float(s)
	labels = to_labels(s)
	mapping = {v: float(i) for i, v in enumerate(two_way_order(labels.dropna().unique()))}
	return labels.map(mapping).astype(float)


_FALSE_WORDS = frozenset(("false", "0", "0.0", "no", "n", "f", "off", "non", "none", "never", "negative", "neg", "nein",
	"nej", "nie", "não", "nao", "нет", "ні", "hayır", "hayir", "nahi", "nahin", "نہیں", "لا", "否", "いいえ"))
_TRUE_WORDS = frozenset(("true", "1", "1.0", "yes", "y", "t", "on", "positive", "pos", "oui", "si", "ja",
	"sí", "sim", "tak", "да", "так", "evet", "haan", "ہاں", "نعم", "是", "はい"))


def two_way_order(labels: Iterable[str], counts: Optional[Dict[str, int]] = None) -> List[str]:
	"""Order the labels of a yes/no column: no-like first, yes-like last.

	When the words do not tell (for example benign / malignant) and `counts` is
	given, the rarer label goes last, since that is usually the one of interest.
	"""
	def key(v: str):
		word = str(v).strip().lower()
		if word in _FALSE_WORDS or word.startswith("not "):
			rank = 0
		elif word in _TRUE_WORDS:
			rank = 2
		else:
			rank = 1
		return (rank, -(counts or {}).get(v, 0), str(v))
	return sorted(labels, key=key)


def _is_missing(v) -> bool:
	try:
		return bool(pd.isna(v))
	except (TypeError, ValueError):
		return False


def encoded_feature_origin(col: str) -> str:
	"""Map an encoded column name (e.g. "date__year") back to its source column."""
	for suffix in DATETIME_SUFFIXES:
		tail = "__" + suffix
		if col.endswith(tail) and len(col) > len(tail):
			return col[: -len(tail)]
	return col


def encoded_columns(col: str, schema: DatasetSchema) -> List[str]:
	"""Names under which the feature `col` appears in the encoded X."""
	if schema.role(col) == ColumnRole.DATETIME:
		return ["{}__{}".format(col, suffix) for suffix in DATETIME_SUFFIXES]
	return [col]


def class_labels(y: pd.Series) -> List[str]:
	"""Sorted distinct class labels (as strings) of a raw target series."""
	labels = to_labels(y).dropna().unique()
	return sorted(labels, key=label_sort_key)


def label_sort_key(v: str):
	"""Numbers in numeric order first, then text in alphabetical order."""
	try:
		number = float(v)
	except (TypeError, ValueError):
		return (1, 0.0, str(v))
	return (0, number, str(v)) if number == number else (1, 0.0, str(v))


# ---------------------------------------------------------------------------
# Feature encoders
# ---------------------------------------------------------------------------

def _encode_numeric(s: pd.Series) -> pd.Series:
	values = to_float(s).clip(-LARGEST, LARGEST)
	median = values.median()
	if pd.isna(median):
		median = 0.0
	return values.fillna(median)


def _encode_categorical(s: pd.Series) -> pd.Series:
	labels = to_labels(s)
	counts = labels.value_counts()
	if counts.empty:
		return pd.Series(0.0, index=s.index, name=s.name)
	labels = labels.fillna(counts.index[0])
	if len(counts) > MAX_CATEGORY_LEVELS:
		keep = set(counts.index[:MAX_CATEGORY_LEVELS])
		labels = labels.where(labels.isin(keep), OTHER_LEVEL)
	levels = sorted(labels.unique(), key=label_sort_key)
	mapping = {v: float(i) for i, v in enumerate(levels)}
	return labels.map(mapping).astype(float)


def _encode_datetime(s: pd.Series, col: str) -> pd.DataFrame:
	dt = pd.to_datetime(s, errors="coerce")
	if getattr(dt.dt, "tz", None) is not None:
		dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
	parts = {
		col + "__year": dt.dt.year,
		col + "__month": dt.dt.month,
		col + "__dayofweek": dt.dt.day_of_week,
		col + "__days_since_min": (dt - dt.min()).dt.total_seconds() / 86400.0,
	}
	out = pd.DataFrame(index=s.index)
	for name, values in parts.items():
		out[name] = _encode_numeric(pd.Series(values, index=s.index))
	return out


def encode_features(df: pd.DataFrame, schema: DatasetSchema, columns: List[str]) -> pd.DataFrame:
	"""Encode the given feature columns of df (see module docstring)."""
	frames = []
	for col in columns:
		if col not in df.columns or col not in schema.columns:
			continue
		role = schema.role(col)
		if role == ColumnRole.NUMERIC:
			frames.append(_encode_numeric(df[col]).rename(col).to_frame())
		elif role in (ColumnRole.CATEGORICAL, ColumnRole.BOOLEAN):
			frames.append(_encode_categorical(df[col]).rename(col).to_frame())
		elif role == ColumnRole.DATETIME:
			frames.append(_encode_datetime(df[col], col))
	if not frames:
		return pd.DataFrame(index=df.index)
	X = pd.concat(frames, axis=1)
	return X.astype("float64")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def _sample_rows(df: pd.DataFrame, y_raw: pd.Series, task: TaskType, max_rows: int,
                 random_state: int) -> pd.DataFrame:
	if task in CLASSIFICATION_TASKS:
		labels = to_labels(y_raw)
		counts = labels.value_counts()
		if len(counts) >= 2 and counts.min() >= 2 and len(counts) <= max_rows:
			from sklearn.model_selection import train_test_split
			try:
				kept, _ = train_test_split(
					df, train_size=max_rows, stratify=labels, random_state=random_state)
				return kept.sort_index()
			except ValueError:
				pass  # fall back to a plain random sample below
	return df.sample(n=max_rows, random_state=random_state).sort_index()


def prepare_model_data(df: pd.DataFrame, schema: DatasetSchema, target: str,
                       max_rows: Optional[int] = None,
                       random_state: int = 42,
                       exclude: Sequence[str] = ()) -> Tuple[pd.DataFrame, pd.Series]:
	"""Return (X, y) ready for sklearn, without the `exclude` columns. Encoding: see the module docstring."""
	if target not in df.columns:
		raise KeyError("target '%s' not in data" % target)
	task = schema.target(target).task
	data = df[df[target].notna()]
	if task == TaskType.REGRESSION:
		y_float = to_float(data[target])
		data = data[y_float.notna()]
	if max_rows is not None and len(data) > max_rows:
		data = _sample_rows(data, data[target], task, max_rows, random_state)

	features = [c for c in schema.feature_columns(exclude=[target] + list(exclude)) if c in data.columns]
	X = encode_features(data, schema, features)

	if task in CLASSIFICATION_TASKS:
		labels = to_labels(data[target])
		classes = class_labels(data[target])
		mapping = {v: i for i, v in enumerate(classes)}
		y = labels.map(mapping).astype("int64")
		y.attrs["classes"] = list(classes)
	else:
		y = to_float(data[target])
	y.name = target
	return X, y
