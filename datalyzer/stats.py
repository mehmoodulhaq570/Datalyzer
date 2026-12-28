"""
Pure statistical helpers used by datalyzer.analyses.

Nothing in here prints, picks columns or knows about the schema: every function
takes plain arrays / Series / DataFrames and returns numbers.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sps

ROUND_DIGITS = 4       # decimals kept for ordinary numbers, significant digits for small ones
MIN_P_VALUE = 1e-300   # a p-value too small for a float is stored as this, never as 0
IQR_FACTOR = 1.5


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def round_number(f: float) -> float:
	"""4 decimals for ordinary numbers, 4 significant digits below 1, so that 1.234e-12 is not stored as 0."""
	if abs(f) >= 1:
		return round(f, ROUND_DIGITS)
	return float("{:.{d}g}".format(f, d=ROUND_DIGITS))


def clean_value(v: Any) -> Any:
	"""Recursively convert to JSON-safe plain Python: floats rounded, NaN/inf -> None."""
	if isinstance(v, dict):
		return {(k if isinstance(k, str) else str(clean_value(k))): clean_value(x) for k, x in v.items()}
	if isinstance(v, (list, tuple, set)):
		return [clean_value(x) for x in v]
	if isinstance(v, np.ndarray):
		return [clean_value(x) for x in v.tolist()]
	if isinstance(v, (pd.Timestamp, np.datetime64)):
		ts = pd.Timestamp(v)
		return None if pd.isna(ts) else ts.isoformat()
	if v is None or v is pd.NA or v is pd.NaT:
		return None
	if isinstance(v, (bool, np.bool_)):
		return bool(v)
	if isinstance(v, (int, np.integer)):
		return int(v)
	if isinstance(v, (float, np.floating)):
		f = float(v)
		if math.isnan(f) or math.isinf(f):
			return None
		return round_number(f)
	if isinstance(v, str):
		return v
	return str(v)


def fnum(v: Any) -> Optional[float]:
	"""Float rounded with round_number, or None for missing/NaN/inf."""
	if v is None:
		return None
	try:
		f = float(v)
	except (TypeError, ValueError):
		return None
	if math.isnan(f) or math.isinf(f):
		return None
	return round_number(f)


def pnum(p: Any) -> Optional[float]:
	"""p-value for storage: rounded, and never exactly 0 (that would claim certainty)."""
	f = fnum(p)
	return None if f is None else max(f, MIN_P_VALUE)


# ---------------------------------------------------------------------------
# Tests and effect sizes
# ---------------------------------------------------------------------------

def normality_tests(values: np.ndarray) -> Dict[str, Any]:
	"""Skew, kurtosis, Shapiro, D'Agostino and KS p-values for a 1-D sample (n >= 8)."""
	x = np.asarray(values, dtype=float)
	_, shapiro_p = sps.shapiro(x)
	_, dagostino_p = sps.normaltest(x)
	# a frozen distribution: kstest(x, "norm", args=...) fails on scipy >= 1.18
	_, ks_p = sps.kstest(x, sps.norm(loc=x.mean(), scale=x.std(ddof=1)).cdf)
	ps = [shapiro_p, dagostino_p, ks_p]
	return {
		"skew": fnum(sps.skew(x)),
		"kurtosis": fnum(sps.kurtosis(x)),
		"shapiro_p": pnum(shapiro_p),
		"dagostino_p": pnum(dagostino_p),
		"ks_p": pnum(ks_p),
		"is_normal": bool(all(np.isfinite(p) and p > 0.05 for p in ps)),
	}


def iqr_fences(values: np.ndarray) -> Optional[Tuple[float, float]]:
	"""(low, high) = q1 - 1.5*IQR, q3 + 1.5*IQR; None when half the values are equal (IQR 0).

	With an IQR of 0 the rule would call every value that differs from the most
	common one an outlier, so it is not applied.
	"""
	x = np.asarray(values, dtype=float)
	x = x[np.isfinite(x)]
	if x.size == 0:
		return None
	q1, q3 = np.percentile(x, [25, 75])
	iqr = q3 - q1
	if not iqr > 0:
		return None
	return float(q1 - IQR_FACTOR * iqr), float(q3 + IQR_FACTOR * iqr)


def iqr_outliers(values: pd.Series, n_examples: int = 5) -> Dict[str, Any]:
	"""The one outlier rule: values outside iqr_fences(); pct relative to the non-null count."""
	x = values.dropna().to_numpy(dtype=float)
	fences = iqr_fences(x)
	if fences is None:
		return {"count": 0, "pct": 0.0, "examples": [], "low": None, "high": None}
	low, high = fences
	out = x[(x < low) | (x > high)]
	distance = np.where(out > high, out - high, low - out)
	examples = pd.unique(out[np.argsort(-distance, kind="stable")])[:n_examples]
	return {"count": int(out.size), "pct": fnum(out.size / x.size * 100.0),
		"examples": [fnum(v) for v in examples], "low": fnum(low), "high": fnum(high)}


def cramers_v(x: pd.Series, y: pd.Series, corrected: bool = False) -> Tuple[float, float, float]:
	"""Chi-square statistic, p-value and Cramer's V of two aligned label series.

	`corrected` removes the upward bias of V when there are many levels and few
	rows (Bergsma 2013).
	"""
	table = pd.crosstab(x, y)
	r, k = table.shape
	if r < 2 or k < 2:
		return float("nan"), float("nan"), float("nan")
	chi2, p, _, _ = sps.chi2_contingency(table.values, correction=False)
	n = table.values.sum()
	if corrected and n > 1:
		phi2 = max(0.0, chi2 / n - (r - 1) * (k - 1) / (n - 1))
		side = min(r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)) - 1
		return float(chi2), float(p), float(min(math.sqrt(phi2 / side), 1.0)) if side > 0 else 0.0
	v = math.sqrt(chi2 / (n * (min(r, k) - 1))) if n > 0 else float("nan")
	return float(chi2), float(p), float(min(v, 1.0))


def kruskal_epsilon(values: pd.Series, groups: pd.Series) -> Tuple[float, float, float]:
	"""Kruskal-Wallis H, p-value and epsilon-squared of `values` grouped by `groups`."""
	samples = [g.to_numpy(dtype=float) for _, g in values.groupby(groups, observed=True) if len(g) > 0]
	if len(samples) < 2:
		return float("nan"), float("nan"), float("nan")
	h, p = sps.kruskal(*samples)
	n = sum(len(s) for s in samples)
	eps = h / (n - 1) if n > 1 else float("nan")
	return float(h), float(p), float(eps)


def spearman(x: pd.Series, y: pd.Series) -> Tuple[float, float]:
	rho, p = sps.spearmanr(x.to_numpy(dtype=float), y.to_numpy(dtype=float))
	return float(rho), float(p)


def high_pairs(matrix: pd.DataFrame, threshold: float) -> List[Dict[str, Any]]:
	"""Upper-triangle pairs with |value| > threshold, sorted by |value| descending."""
	cols = list(matrix.columns)
	pairs = []
	for i in range(len(cols)):
		for j in range(i + 1, len(cols)):
			v = matrix.iat[i, j]
			if v is not None and not pd.isna(v) and abs(v) > threshold:
				pairs.append({"a": cols[i], "b": cols[j], "value": fnum(v)})
	pairs.sort(key=lambda d: -abs(d["value"]))
	return pairs


def compute_vif(frame: pd.DataFrame, cap: float = 1e6) -> Tuple[Dict[str, float], List[str]]:
	"""VIF per column of an all-float, NaN-free frame (constant term added).

	Returns (vif, capped) where `capped` lists columns whose VIF was infinite
	or above `cap` (perfect multicollinearity) and were reported as `cap`.
	"""
	from statsmodels.stats.outliers_influence import variance_inflation_factor
	from statsmodels.tools.tools import add_constant
	exog = add_constant(frame.to_numpy(dtype=float), has_constant="add")
	out: Dict[str, float] = {}
	capped: List[str] = []
	with np.errstate(divide="ignore", invalid="ignore"):
		for i, col in enumerate(frame.columns):
			v = float(variance_inflation_factor(exog, i + 1))
			if not np.isfinite(v) or v > cap:
				v = cap
				capped.append(col)
			out[col] = v
	return out, capped


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had
has have having he her here hers herself him himself his how i if in into is it its itself just
me more most my myself no nor not now of off on once only or other our ours ourselves out over own
same she should so some such than that the their theirs them themselves then there these they this
those through to too under until up very was we were what when where which while who whom why will
with would you your yours yourself yourselves yet via per etc one get got
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def top_words(texts: Iterable[str], n: int = 10) -> List[List[Any]]:
	"""Most common lowercase alphanumeric tokens (length >= 3, no stopwords)."""
	counter: Counter = Counter()
	for t in texts:
		for tok in _TOKEN_RE.findall(str(t).lower()):
			if len(tok) >= 3 and tok not in STOPWORDS:
				counter[tok] += 1
	return [[w, int(c)] for w, c in counter.most_common(n)]
