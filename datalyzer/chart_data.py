"""
Numbers behind the charts: histograms, bars, date counts, and the target split by column.

The report and the PNG images both draw what these functions return, so they
cannot disagree. Everything is counted from all rows, never from a sample. The
shapes are `column_charts` and `target_by_column` in the catalogue of contracts.py.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from datalyzer import stats as S
from datalyzer.contracts import ColumnRole, DatasetSchema
from datalyzer.prep import CLASSIFICATION_TASKS, label_sort_key, to_float, to_labels, two_way_order

R = ColumnRole

MAX_BARS = 12
MAX_DATE_BARS = 24
MIN_BINS, TARGET_BINS, MAX_BINS = 10, 20, 30   # fewer bins for few rows
LOG_SKEW = 2.0
MAX_GROUPS = 8
TARGET_GROUPS = 6
MAX_CLASSES = 5
OTHER = "Other"
MIN_GROUP_SHARE = 0.02     # smaller groups are joined with a neighbour ...
MIN_GROUP_ROWS = 5         # ... and so are groups with fewer rows than this
_NICE = (1, 2, 2.5, 5, 10)

_ORDERS = (
	("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"),
	("mon", "tue", "wed", "thu", "thur", "fri", "sat", "sun"),
	("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
		"november", "december"),
	("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"),
	("first", "second", "third", "fourth", "fifth"),
	("none", "very low", "low", "medium", "mid", "moderate", "high", "very high"),
	("tiny", "small", "medium", "large", "extra large"),
	("xxs", "xs", "s", "m", "l", "xl", "xxl", "xxxl"),
	("very poor", "poor", "fair", "average", "good", "very good", "excellent"),
	("fair", "good", "very good", "premium", "ideal"),
	("i3", "i2", "i1", "si2", "si1", "vs2", "vs1", "vvs2", "vvs1", "if", "fl"),
	("child", "teen", "adult", "senior"),
	("morning", "noon", "afternoon", "evening", "night"),
)
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_NUMBER_START = re.compile(r"^\s*[<>=~≤≥]*\s*(-?\d+(?:\.\d+)?)")


# ---------------------------------------------------------------------------
# Labels and order
# ---------------------------------------------------------------------------

def natural_order(labels: Sequence[str]) -> Optional[List[str]]:
	"""The order a person expects (numbers, "0-9" ranges, weekdays, low-high), or None when there is none."""
	labels = [str(v) for v in labels]
	low = {v.strip().lower(): v for v in labels}
	for known in _ORDERS:
		if len(low) == len(labels) and all(k in known for k in low):
			return sorted(labels, key=lambda v: known.index(v.strip().lower()))
	starts = [_NUMBER_START.match(v) for v in labels]
	if labels and all(starts):
		return [v for _, v in sorted(zip((float(m.group(1)) for m in starts), labels))]
	return None


def is_number(text: str) -> bool:
	return label_sort_key(text)[0] == 0


def short_number(value: float, thousands: bool = False) -> str:
	"""1250000 -> 1.25M; 25000 -> 25K; smaller numbers are written out. `thousands`: also 2500 -> 2.5K."""
	a = abs(value)
	for size, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
		if a >= size and (size > 1e3 or a >= 1e4 or thousands):
			return "{:.3g}{}".format(value / size, suffix)
	return "{:.0f}".format(value) if value == int(value) else "{:.4g}".format(value)


def _tidy(labels: List[str]) -> List[str]:
	"""Shorten long decimal labels (0.05068011873981862 -> 0.05068) as long as they stay different."""
	short = ["{:.4g}".format(float(v)) if len(v) > 8 and is_number(v) and "." in v else v for v in labels]
	return short if len(set(short)) == len(labels) else labels


def _span_label(low: str, high: str) -> str:
	if low == high:
		return low
	return ("{} to {}" if low.startswith("-") or high.startswith("-") else "{}-{}").format(low, high)


# ---------------------------------------------------------------------------
# Bin edges
# ---------------------------------------------------------------------------

def _nice_steps(span: float, n_bins: float) -> List[float]:
	"""Round step sizes (1, 2, 2.5, 5 x 10^k) around span / n_bins, smallest first."""
	power = math.floor(math.log10(span / n_bins))
	return [m * 10.0 ** p for p in (power - 1, power, power + 1) for m in _NICE[:-1]]


def nice_edges(low: float, high: float, target: int, fewest: int, most: int, whole: bool) -> np.ndarray:
	"""Evenly spaced round edges that cover low..high in `fewest` to `most` bins, as close to `target` as possible.

	`whole`: the values are integers, so steps are integers too and the last edge lies above `high`.
	"""
	best = None
	for step in _nice_steps(max(high - low, 1e-300), target):
		if whole:
			if step < 1 or step != int(step):
				continue
		first = math.floor(low / step + 1e-9)
		last = math.ceil(high / step - 1e-9)
		if whole and last * step <= high:
			last += 1
		n = last - first
		fits = fewest <= n <= most
		key = (not fits, abs(math.log(max(n, 1) / target)))
		if best is None or key < best[0]:
			best = (key, step, first, last)
	if best is None:  # integers over a very short range
		return np.arange(math.floor(low), math.floor(high) + 2, dtype=float)
	_, step, first, last = best
	digits = max(0, 2 - int(math.floor(math.log10(step))))
	return np.round(np.arange(first, last + 1) * step, digits)


def _log_edges(low: float, high: float, whole: bool, target: int) -> np.ndarray:
	"""Edges evenly spaced on a log scale; for integers, whole numbers without repeats."""
	if whole:
		return np.unique(np.floor(np.geomspace(low, high + 1, target + 1) + 1e-9))
	edges = np.geomspace(low, high, target + 1)
	edges[0], edges[-1] = low, high
	return edges


def _is_whole(x: np.ndarray) -> bool:
	return bool(np.all(np.mod(x, 1) == 0))


# ---------------------------------------------------------------------------
# One chart per column
# ---------------------------------------------------------------------------

def number_chart(values: np.ndarray) -> Optional[Dict[str, Any]]:
	"""Histogram, or bars when there are only a few different values."""
	x = np.asarray(values, dtype=float)
	x = x[np.isfinite(x)]
	if x.size == 0:
		return None
	distinct, counts = np.unique(x, return_counts=True)
	if distinct.size <= MAX_BARS:
		return {"kind": "bars", "labels": [short_label(v) for v in distinct], "counts": counts.tolist(),
			"other": 0, "n_unique": int(distinct.size)}
	whole = _is_whole(x)
	low, high = float(distinct[0]), float(distinct[-1])
	log = low > 0 and skewness(x) > LOG_SKEW
	target = int(min(TARGET_BINS, max(MIN_BINS, round(2 * x.size ** (1 / 3)))))
	edges = _log_edges(low, high, whole, target) if log else nice_edges(low, high, target, MIN_BINS, MAX_BINS, whole)
	# floating point must never leave the smallest or largest value outside the edges
	hist = np.histogram(np.clip(x, edges[0], edges[-1]), bins=edges)[0]
	return {"kind": "histogram", "scale": "log" if log else "linear", "edges": edges.tolist(),
		"counts": hist.tolist(), "median": float(np.median(x)),
		"min": float(x.min()), "max": float(x.max()),  # the edges are rounded outwards, these are the real ends
		"outliers": S.iqr_outliers(pd.Series(x))["count"]}


def short_label(v: float) -> str:
	return str(int(v)) if v == int(v) else "{:.6g}".format(v)


def skewness(x: np.ndarray) -> float:
	spread = x.std()
	return float(np.mean(((x - x.mean()) / spread) ** 3)) if spread > 0 else 0.0


def label_chart(s: pd.Series, role: ColumnRole) -> Optional[Dict[str, Any]]:
	"""Bars for categories: natural order when there is one, otherwise the most common first."""
	counts = to_labels(s).value_counts()
	if counts.empty:
		return None
	shown = counts.head(MAX_BARS)
	labels = list(shown.index)
	if role == R.BOOLEAN or len(counts) == 2:
		labels = two_way_order(labels, counts.to_dict())
	else:
		labels = natural_order(labels) or labels
	return {"kind": "bars", "labels": _tidy(labels), "counts": [int(shown[v]) for v in labels],
		"other": int(counts.sum() - shown.sum()), "n_unique": int(len(counts))}


def _date_label(day: pd.Timestamp, with_year: bool) -> str:
	text = "{} {}".format(day.day, _MONTHS[day.month - 1])
	return "{} {}".format(text, day.year) if with_year else text


def date_periods(dates: pd.Series, most: int) -> Tuple[np.ndarray, List[str]]:
	"""(period number per row, label per period): hours, days, weeks, months or years, at most `most` of them.

	Period 0 is the first one; periods without rows are included so that gaps stay visible.
	"""
	origin = pd.Timestamp("1970-01-01")
	seconds = ((dates - origin).dt.total_seconds()).to_numpy(dtype=float)
	first, last = dates.min(), dates.max()
	with_year = first.year != last.year
	n_months = (last.year - first.year) * 12 + last.month - first.month + 1
	for size, name in ((3600, "hour"), (86400, "day"), (7 * 86400, "week")):
		# weeks start on Monday (1970-01-01 was a Thursday)
		shift = 3 * 86400 if name == "week" else 0
		number = np.floor((seconds + shift) / size).astype("int64")
		start = number.min()
		count = int(number.max() - start + 1)
		if count > most or (name == "hour" and count < 2) or (name == "week" and n_months > 3):
			continue
		labels = []
		for i in range(count):
			at = origin + pd.Timedelta(seconds=int((start + i) * size - shift))
			labels.append("{:02d}:00".format(at.hour) if name == "hour" and first.date() == last.date()
				else "{} {:02d}:00".format(_date_label(at, False), at.hour) if name == "hour" else _date_label(at, with_year))
		return number - start, labels
	years = dates.dt.year.to_numpy(dtype="int64")
	months = years * 12 + dates.dt.month.to_numpy(dtype="int64") - 1
	if n_months <= most:
		start = int(months.min())
		return months - start, ["{} {}".format(_MONTHS[m % 12], m // 12) for m in range(start, start + n_months)]
	step = next(k for k in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000) if years.max() // k - years.min() // k < most)
	start = int(years.min() // step)
	labels = [str(y * step) if step == 1 else "{}-{}".format(y * step, y * step + step - 1)
		for y in range(start, int(years.max() // step) + 1)]
	return years // step - start, labels


def _plain_dates(s: pd.Series) -> pd.Series:
	dates = pd.to_datetime(s, errors="coerce")
	if getattr(dates.dt, "tz", None) is not None:
		dates = dates.dt.tz_convert("UTC").dt.tz_localize(None)
	return dates


def date_chart(s: pd.Series) -> Optional[Dict[str, Any]]:
	dates = _plain_dates(s).dropna()
	if dates.empty:
		return None
	number, labels = date_periods(dates, MAX_DATE_BARS)
	return {"kind": "dates", "labels": labels, "counts": np.bincount(number, minlength=len(labels)).tolist()}


def column_chart(s: pd.Series, role: ColumnRole) -> Optional[Dict[str, Any]]:
	"""Chart data for one column, or None when it has no values."""
	if role == R.NUMERIC:
		return number_chart(to_float(s).to_numpy())
	if role == R.DATETIME:
		return date_chart(s)
	return label_chart(s, role)


# ---------------------------------------------------------------------------
# Groups of rows by the value of a column
# ---------------------------------------------------------------------------

class Groups(NamedTuple):
	codes: np.ndarray      # group number per row, -1 = missing
	labels: List[str]


def _small(n_rows: int) -> float:
	return max(MIN_GROUP_ROWS, MIN_GROUP_SHARE * n_rows)


def _merge_small_bins(edges: List[float], x: np.ndarray, most: int) -> List[float]:
	"""Remove inner edges until no bin is nearly empty and there are at most `most` bins."""
	edges = list(edges)
	while len(edges) > 2:
		counts = np.histogram(x, bins=edges)[0]
		i = int(np.argmin(counts))
		if counts[i] >= _small(len(x)) and len(counts) <= most:
			break
		left = counts[i - 1] if i > 0 else np.inf
		right = counts[i + 1] if i + 1 < len(counts) else np.inf
		edges.pop(i if left <= right else i + 1)
	return edges


def _group_edges(x: np.ndarray, whole: bool) -> List[float]:
	"""Edges [a, b) for at most MAX_GROUPS groups: even round steps, or round numbers near the
	quantiles when even steps would put most rows in one group."""
	low, high = float(x.min()), float(x.max())
	even = _merge_small_bins(nice_edges(low, high, TARGET_GROUPS, 4, MAX_GROUPS, whole).tolist(), x, MAX_GROUPS)
	counts = np.histogram(x, bins=even)[0]
	if len(counts) >= 4 and counts.max() <= 0.5 * len(x):
		return even
	cuts = np.quantile(x, np.arange(1, TARGET_GROUPS) / TARGET_GROUPS)
	inner = sorted({c for c in _round_cuts(cuts, whole) if low < c < high})
	top = high + 1 if whole else high
	by_rank = _merge_small_bins([low] + inner + [top], x, MAX_GROUPS)
	return by_rank if len(by_rank) >= len(even) else even


def _round_cuts(cuts: np.ndarray, whole: bool) -> List[float]:
	"""Each cut on the roundest number that is still clearly between its neighbours."""
	out = []
	for i, cut in enumerate(cuts):
		around = cuts[max(0, i - 1):i + 2]
		gap = float(around[-1] - around[0]) / max(1, len(around) - 1)
		if gap <= 0:
			out.append(float(math.ceil(cut)) if whole else float(cut))
			continue
		unit = max(u for u in _nice_steps(gap, 1) if u <= gap)
		if whole:
			unit = max(1.0, math.floor(unit))
		out.append(float("{:.10g}".format(round(cut / unit) * unit)))
	return out


def _bin_labels(edges: List[float], low: float, high: float, whole: bool) -> List[str]:
	"""Text for the bins; the outer ends show the real smallest and largest value."""
	big = max(abs(low), abs(high)) >= 1e4
	if whole and not big:
		starts = [int(max(low, e)) for e in edges[:-1]]
		ends = [int(e) - 1 for e in edges[1:-1]] + [int(high)]
		return [_span_label(str(a), str(b)) for a, b in zip(starts, ends)]
	below, above = _coarse(edges[1] - low), _coarse(high - edges[-2])
	ends = [math.floor(low / below + 1e-9) * below] + list(edges[1:-1]) + [math.ceil(high / above - 1e-9) * above]
	texts = [short_number(float("{:.10g}".format(e)), thousands=big) for e in ends]
	return [_span_label(a, b) for a, b in zip(texts, texts[1:])]


def _coarse(width: float) -> float:
	"""Unit for rounding the outer end of a bin of this width."""
	return 10.0 ** (math.floor(math.log10(width)) - 1) if width > 0 else 1.0


def number_groups(values: np.ndarray) -> Optional[Groups]:
	"""Few distinct values: one group each (a thin tail becomes "5+"). Otherwise round ranges."""
	x = np.asarray(values, dtype=float)
	ok = np.isfinite(x)
	if not ok.any():
		return None
	distinct, counts = np.unique(x[ok], return_counts=True)
	codes = np.full(len(x), -1, dtype="int64")
	whole = _is_whole(distinct)
	if distinct.size <= MAX_GROUPS or (whole and distinct[-1] - distinct[0] <= 2 * MAX_GROUPS and _tail_start(counts) < MAX_GROUPS):
		tail = _tail_start(counts)
		codes[ok] = np.minimum(np.searchsorted(distinct, x[ok]), tail)
		labels = [short_label(v) for v in distinct[:tail + 1]]
		if tail + 1 < distinct.size:
			labels[-1] += "+"
		return Groups(codes, labels)
	edges = _group_edges(x[ok], whole)
	codes[ok] = np.clip(np.searchsorted(edges, x[ok], side="right") - 1, 0, len(edges) - 2)
	return Groups(codes, _bin_labels(edges, float(distinct[0]), float(distinct[-1]), whole))


def _tail_start(counts: np.ndarray) -> int:
	"""Index of the group that also takes every larger value, so that the last bar is not made of a few rows."""
	need = _small(int(counts.sum()))
	i, total = len(counts) - 1, counts[-1]
	while i > 1 and total < need:
		i -= 1
		total += counts[i]
	return i


def label_groups(s: pd.Series, role: ColumnRole) -> Optional[Groups]:
	labels = to_labels(s)
	counts = labels.value_counts()
	if counts.empty:
		return None
	names = list(counts.index)
	if role != R.BOOLEAN and len(names) > 2 and all(is_number(v) for v in names):
		return number_groups(pd.to_numeric(labels, errors="coerce").to_numpy(dtype=float))
	if len(names) == 2:
		shown = two_way_order(names, counts.to_dict())
	else:
		shown = names if len(names) <= MAX_GROUPS else names[:MAX_GROUPS - 1]
		shown = natural_order(shown) or sorted(shown, key=str.casefold)
	mapping = {v: i for i, v in enumerate(shown)}
	codes = labels.map(mapping).to_numpy(dtype=float, na_value=np.nan)
	if len(shown) < len(names):
		codes = np.where(np.isnan(codes) & labels.notna().to_numpy(), len(shown), codes)
		shown = shown + [OTHER if OTHER not in shown else "All other"]
	return Groups(np.where(np.isnan(codes), -1, codes).astype("int64"), _tidy(shown))


def date_groups(s: pd.Series) -> Optional[Groups]:
	dates = _plain_dates(s)
	ok = dates.notna().to_numpy()
	if not ok.any():
		return None
	number, labels = _join_thin_ends(*date_periods(dates[ok], MAX_GROUPS))
	codes = np.full(len(s), -1, dtype="int64")
	codes[ok] = number
	return Groups(codes, labels)


def _join_thin_ends(number: np.ndarray, labels: List[str]) -> Tuple[np.ndarray, List[str]]:
	"""Join a first or last period with only a few rows to its neighbour."""
	need = _small(len(number))
	labels = list(labels)
	while len(labels) > 2:
		counts = np.bincount(number, minlength=len(labels))
		if counts[-1] < need:
			number = np.minimum(number, len(labels) - 2)
			labels[-2:] = [_joined(labels[-2], labels[-1])]
		elif counts[0] < need:
			number = np.maximum(number - 1, 0)
			labels[:2] = [_joined(labels[0], labels[1])]
		else:
			break
	return number, labels


def _joined(first: str, last: str) -> str:
	"""Text for two neighbouring periods; a range keeps only its outer ends."""
	return "{} - {}".format(first.split(" - ")[0], last.split(" - ")[-1])


def column_groups(s: pd.Series, role: ColumnRole) -> Optional[Groups]:
	"""At most MAX_GROUPS groups in natural order, or None when the column has no values."""
	if role == R.NUMERIC:
		return number_groups(to_float(s).to_numpy())
	if role == R.DATETIME:
		return date_groups(s)
	return label_groups(s, role)


# ---------------------------------------------------------------------------
# The target split by each column
# ---------------------------------------------------------------------------

def target_classes(y: pd.Series) -> Tuple[np.ndarray, List[str], Optional[str]]:
	"""(class number per row, -1 = missing; class labels; the "yes" class of a two-way target)."""
	labels = to_labels(y)
	counts = labels.value_counts()
	names = list(counts.index)
	focus = None
	if len(names) == 2:
		names = two_way_order(names, counts.to_dict())
		focus = names[-1]
	elif len(names) > MAX_CLASSES:
		names = _in_order(names[:MAX_CLASSES - 1])
	else:
		names = _in_order(names)
	codes = labels.map({v: i for i, v in enumerate(names)}).to_numpy(dtype=float, na_value=np.nan)
	if len(names) < len(counts):
		codes = np.where(np.isnan(codes) & labels.notna().to_numpy(), len(names), codes)
		names = names + [OTHER if OTHER not in names else "All other"]
	return np.where(np.isnan(codes), -1, codes).astype("int64"), names, focus


def _in_order(names: List[str]) -> List[str]:
	return natural_order(names) or sorted(names, key=label_sort_key)


def target_by_column(df: pd.DataFrame, schema: DatasetSchema, target: str, columns: Sequence[str]) -> Dict[str, Any]:
	"""The `target_by_column` data of the catalogue, from every row that has a target value."""
	if schema.target(target).task in CLASSIFICATION_TASKS:
		return _classes_by_column(df, schema, target, columns)
	return _number_by_column(df, schema, target, columns)


def _classes_by_column(df, schema, target, columns) -> Dict[str, Any]:
	y, names, focus = target_classes(df[target])
	known = y >= 0
	k = len(names)
	out = {}
	for c in columns:
		groups = column_groups(df[c][known], schema.role(c))
		if groups is None:
			continue
		used = groups.codes >= 0
		table = np.bincount(groups.codes[used] * k + y[known][used], minlength=k * len(groups.labels))
		rows = [{"label": label, "n": int(row.sum()), "counts": row.tolist()}
			for label, row in zip(groups.labels, table.reshape(-1, k)) if row.sum()]
		out[c] = {"groups": rows}
	overall = np.bincount(y[known], minlength=k) / max(1, known.sum())
	return {"kind": "classes", "classes": names, "focus": focus, "overall": overall.tolist(), "columns": out}


def _number_by_column(df, schema, target, columns) -> Dict[str, Any]:
	y = to_float(df[target]).to_numpy()
	known = np.isfinite(y)
	out = {}
	for c in columns:
		groups = column_groups(df[c][known], schema.role(c))
		if groups is None:
			continue
		rows = []
		for i, label in enumerate(groups.labels):
			part = y[known][groups.codes == i]
			if part.size:
				q1, median, q3 = np.percentile(part, [25, 50, 75])
				rows.append({"label": label, "n": int(part.size), "mean": float(part.mean()),
					"q1": float(q1), "median": float(median), "q3": float(q3)})
		out[c] = {"groups": rows}
	return {"kind": "number", "overall": float(np.median(y[known])) if known.any() else None, "columns": out}
