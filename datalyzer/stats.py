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

ROUND_DIGITS = 4


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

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
		return round(f, ROUND_DIGITS)
	if isinstance(v, str):
		return v
	return str(v)


def fnum(v: Any) -> Optional[float]:
	"""Float rounded to ROUND_DIGITS, or None for missing/NaN/inf."""
	if v is None:
		return None
	try:
		f = float(v)
	except (TypeError, ValueError):
		return None
	if math.isnan(f) or math.isinf(f):
		return None
	return round(f, ROUND_DIGITS)


# ---------------------------------------------------------------------------
# Tests and effect sizes
# ---------------------------------------------------------------------------

def normality_tests(values: np.ndarray) -> Dict[str, Any]:
	"""Skew, kurtosis, Shapiro, D'Agostino and KS p-values for a 1-D sample (n >= 8)."""
	x = np.asarray(values, dtype=float)
	_, shapiro_p = sps.shapiro(x)
	_, dagostino_p = sps.normaltest(x)
	_, ks_p = sps.kstest(x, "norm", args=(x.mean(), x.std(ddof=1)))
	ps = [shapiro_p, dagostino_p, ks_p]
	return {
		"skew": fnum(sps.skew(x)),
		"kurtosis": fnum(sps.kurtosis(x)),
		"shapiro_p": fnum(shapiro_p),
		"dagostino_p": fnum(dagostino_p),
		"ks_p": fnum(ks_p),
		"is_normal": bool(all(np.isfinite(p) and p > 0.05 for p in ps)),
	}


def zscore_outliers(values: pd.Series, threshold: float = 3.0, n_examples: int = 5) -> Dict[str, Any]:
	"""Outliers by |z| > threshold among non-null values; pct relative to the non-null count."""
	x = values.dropna().astype(float)
	n = len(x)
	std = x.std(ddof=0) if n else float("nan")
	if n == 0 or not np.isfinite(std) or std == 0:
		return {"count": 0, "pct": 0.0, "examples": []}
	z = (x - x.mean()) / std
	mask = z.abs() > threshold
	count = int(mask.sum())
	order = z[mask].abs().sort_values(ascending=False).index[:n_examples]
	return {
		"count": count,
		"pct": fnum(count / n * 100.0),
		"examples": [fnum(v) for v in x.loc[order].tolist()],
	}


def cramers_v(x: pd.Series, y: pd.Series) -> Tuple[float, float, float]:
	"""Chi-square statistic, p-value and Cramer's V of two aligned label series."""
	table = pd.crosstab(x, y)
	r, k = table.shape
	if r < 2 or k < 2:
		return float("nan"), float("nan"), float("nan")
	chi2, p, _, _ = sps.chi2_contingency(table.values, correction=False)
	n = table.values.sum()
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


# ---------------------------------------------------------------------------
# Removed legacy API. These names only exist so the old cli.py still imports
# until it is rewritten; calling any of them raises. Delete after the merge.
# ---------------------------------------------------------------------------

def _removed(name: str):
	def stub(*args, **kwargs):
		raise NotImplementedError(
			"datalyzer.stats.%s was removed; use datalyzer.analyses.get_analyses()" % name)
	stub.__name__ = name
	return stub


for _legacy in ("feature_statistics", "detect_outliers", "detect_target_leakage", "detect_imbalance",
                "feature_target_association", "class_imbalance_ratio", "sensitivity_analysis",
                "check_normality", "compute_mutual_info", "compute_covariance_matrix", "suggest_model",
                "is_regression_target", "run_statistical_diagnostics", "get_top_correlations"):
	globals()[_legacy] = _removed(_legacy)
del _legacy
