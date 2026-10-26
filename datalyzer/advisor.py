"""
Advisor: turns schema facts and analysis results into concrete findings and an
ML readiness score.

	advise(results) -> (findings, readiness_score)

`advise` is a pure function: it never prints, never mutates `results` and gives
the same output for the same input. Every Finding names the columns / values it
is about and carries an actionable recommendation.

Readiness score
---------------
	score = 100 - sum over categories of min(CATEGORY_CAP, sum of deductions in that category)
	deductions: critical = 15, warning = 5, info = 0
	CATEGORY_CAP = 20, so one noisy category (e.g. many columns with missing values)
	cannot zero the score on its own. The result is clamped to 0..100.

Findings are sorted critical -> warning -> info; within a severity they keep the
order in which the rules below produce them (schema, source, dataset, dataset
analyses, then per target in schema order, then failed analyses).

Rules and thresholds
--------------------
Schema / source
	ID column                      info      excluded from modelling
	TEXT column                    info      suggest text features / embeddings
	CONSTANT / EMPTY column        warning   drop
	schema.warnings                warning   (e.g. target not found)
	truncated load                 warning
	loader warnings                info
	no target (profiling mode)     info
Dataset
	rows < 100                     warning   small sample
	n_cols > n_rows                warning   high dimensionality
	duplicate_rows > 0             warning   count and %
Dataset analyses
	missing  > 50% of a column     critical  drop or investigate
	missing  5-50%                 warning   with suggested imputation
	missing  < 5% (grouped)        info      simple imputation
	mixed_types                    warning   (grouped)
	scaling                        info      scale / standardise (grouped)
	outliers > 5% of a column      warning   robust scaler / winsorise (grouped)
	normality |skew| > 1           info      log / Box-Cox (grouped, features only)
	correlation high_pairs         warning   drop one of each pair
	categorical_association pairs  warning   drop one of each pair
	vif > 10                       warning   multicollinearity (grouped)
	vif > 100                      critical  (grouped)
Per target
	target_summary n_missing > 0   warning   N rows will be dropped
	imbalance_ratio > 3            warning;  > 10 critical
	classes with < 10 rows         warning
	regression target |skew| > 1   info      log-transform the target
	leakage flagged                critical  (one finding per target)
	feature_importance / mutual_info / association
	                               info      top 3 strongest predictors per method
	                                         (value > 0.01; association only if p < 0.05)
	all importances <= 0.01 AND association p >= 0.05
	                               info      candidates to drop
Any analysis with status failed    info      "<title> could not run: <reason>"
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from datalyzer.contracts import (
	ColumnRole,
	Finding,
	Results,
	SEVERITY_CRITICAL,
	SEVERITY_INFO,
	SEVERITY_WARNING,
	STATUS_FAILED,
	TaskType,
)

# Scoring
DEDUCTION = {SEVERITY_CRITICAL: 15, SEVERITY_WARNING: 5, SEVERITY_INFO: 0}
CATEGORY_CAP = 20
SEVERITY_ORDER = {SEVERITY_CRITICAL: 0, SEVERITY_WARNING: 1, SEVERITY_INFO: 2}

# Thresholds
SMALL_SAMPLE_ROWS = 100
MISSING_CRITICAL_PCT = 50.0
MISSING_WARNING_PCT = 5.0
OUTLIER_WARNING_PCT = 5.0
SKEW_THRESHOLD = 1.0
VIF_WARNING = 10.0
VIF_CRITICAL = 100.0
IMBALANCE_WARNING = 3.0
IMBALANCE_CRITICAL = 10.0
RARE_CLASS_ROWS = 10
TOP_PREDICTORS = 3
NEAR_ZERO_IMPORTANCE = 0.01
SIGNIFICANCE = 0.05
MAX_LISTED = 10  # columns / pairs spelled out in a single message


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _num(v: Any) -> Optional[float]:
	"""Float or None for missing / NaN / non-numeric values (inf is kept)."""
	if v is None or isinstance(v, bool):
		return None
	try:
		f = float(v)
	except (TypeError, ValueError):
		return None
	if math.isnan(f):
		return None
	return f


def _fmt(v: Any, digits: int = 3) -> str:
	f = _num(v)
	if f is None:
		return str(v)
	if math.isinf(f):
		return "inf" if f > 0 else "-inf"
	if f == int(f) and abs(f) < 1e15:
		return str(int(f))
	return "{:.{d}g}".format(f, d=digits)


def _pct(v: Any) -> str:
	f = _num(v)
	return "{:.1f}%".format(f) if f is not None else "?%"


def _quote_list(cols: List[str], limit: int = MAX_LISTED) -> str:
	shown = ["'{}'".format(c) for c in cols[:limit]]
	text = ", ".join(shown)
	if len(cols) > limit:
		text += " and {} more".format(len(cols) - limit)
	return text


def _dict(v: Any) -> Dict[str, Any]:
	return v if isinstance(v, dict) else {}


def _list(v: Any) -> List[Any]:
	return list(v) if isinstance(v, (list, tuple)) else []


class _Collector:
	def __init__(self) -> None:
		self.items: List[Finding] = []

	def add(self, severity: str, category: str, message: str, recommendation: str,
			columns: Optional[List[str]] = None, target: Optional[str] = None) -> None:
		self.items.append(Finding(
			severity=severity,
			category=category,
			message=message,
			recommendation=recommendation,
			columns=[str(c) for c in (columns or [])],
			target=target,
		))


# ---------------------------------------------------------------------------
# Rule groups
# ---------------------------------------------------------------------------

def _schema_rules(results: Results, out: _Collector) -> None:
	schema = results.schema
	targets = set(schema.target_names)
	by_role: Dict[ColumnRole, List[str]] = {}
	for name, info in schema.columns.items():
		if name in targets:
			continue
		by_role.setdefault(info.role, []).append(name)

	for col in by_role.get(ColumnRole.ID, []):
		out.add(SEVERITY_INFO, "id_column",
			"Column '{}' looks like an identifier ({}) and is excluded from modelling.".format(
				col, schema.columns[col].reason),
			"Keep it only for joining/tracking records; if it is actually a feature, "
			"override the role (e.g. --numeric-cols / --categorical-cols).",
			columns=[col])

	for col in by_role.get(ColumnRole.TEXT, []):
		out.add(SEVERITY_INFO, "text_column",
			"Column '{}' is free text and is excluded from the numeric analyses.".format(col),
			"Derive features from it (length, word counts, TF-IDF or sentence embeddings) "
			"before modelling.",
			columns=[col])

	for col in by_role.get(ColumnRole.CONSTANT, []):
		out.add(SEVERITY_WARNING, "useless_column",
			"Column '{}' has a single distinct value and carries no information.".format(col),
			"Drop '{}'.".format(col),
			columns=[col])

	for col in by_role.get(ColumnRole.EMPTY, []):
		out.add(SEVERITY_WARNING, "useless_column",
			"Column '{}' is almost entirely empty ({} missing).".format(
				col, _pct(schema.columns[col].missing_pct)),
			"Drop '{}', or find out why the values are not being recorded.".format(col),
			columns=[col])

	for w in schema.warnings:
		out.add(SEVERITY_WARNING, "schema",
			str(w),
			"Check the column names / flags passed on the command line.")

	if not schema.targets:
		out.add(SEVERITY_INFO, "profiling",
			"No target given: only dataset profiling was performed.",
			"No target given — run with a target column for model-readiness checks "
			"(leakage, imbalance, feature importance).")


def _source_rules(results: Results, out: _Collector) -> None:
	source = results.source or {}
	if source.get("truncated"):
		out.add(SEVERITY_WARNING, "source",
			"Only part of the file was loaded ({} rows); results describe that sample.".format(
				results.schema.n_rows),
			"Re-run without a row limit before drawing final conclusions.")
	for w in _list(source.get("warnings")):
		out.add(SEVERITY_INFO, "source",
			"Loader: {}".format(w),
			"Verify that the file was parsed as intended.")


def _dataset_rules(results: Results, out: _Collector) -> None:
	schema = results.schema
	overview = results.ok("overview")
	data = _dict(overview.data) if overview else {}
	n_rows = int(_num(data.get("rows")) or schema.n_rows or 0)
	n_cols = int(_num(data.get("cols")) or schema.n_cols or 0)

	if 0 < n_rows < SMALL_SAMPLE_ROWS:
		out.add(SEVERITY_WARNING, "sample_size",
			"Only {} rows: estimates and model scores will be unstable.".format(n_rows),
			"Collect more data if possible; use cross-validation rather than a single "
			"split and prefer simple, regularised models.")

	if n_rows > 0 and n_cols > n_rows:
		out.add(SEVERITY_WARNING, "dimensionality",
			"More columns ({}) than rows ({}): high-dimensional data.".format(n_cols, n_rows),
			"Reduce features (selection, PCA) and use strong regularisation.")

	dups = _num(data.get("duplicate_rows"))
	if dups and dups > 0:
		share = 100.0 * dups / n_rows if n_rows else 0.0
		out.add(SEVERITY_WARNING, "duplicates",
			"{} duplicate rows ({:.1f}% of the data).".format(int(dups), share),
			"Remove duplicates (df.drop_duplicates()) before splitting, or they leak "
			"between train and test sets.")


def _missing_rules(results: Results, out: _Collector) -> None:
	r = results.ok("missing")
	if not r:
		return
	schema = results.schema
	targets = set(schema.target_names)
	small: List[str] = []
	for col, info in _dict(r.data.get("columns")).items():
		if col in targets:
			continue  # handled by the target_summary rule
		if col in schema.columns and schema.columns[col].role == ColumnRole.EMPTY:
			continue  # already reported as an empty column
		info = _dict(info)
		pct = _num(info.get("pct"))
		if pct is None:
			continue
		count = info.get("count")
		imputation = info.get("suggested_imputation")
		if pct > MISSING_CRITICAL_PCT:
			out.add(SEVERITY_CRITICAL, "missing",
				"Column '{}' is {} missing ({} rows).".format(col, _pct(pct), _fmt(count)),
				"Drop '{}' or investigate why it is missing; if the gap itself is informative, "
				"add an '{}_missing' indicator instead.".format(col, col),
				columns=[col])
		elif pct >= MISSING_WARNING_PCT:
			how = " using {}".format(imputation) if imputation else ""
			out.add(SEVERITY_WARNING, "missing",
				"Column '{}' has {} missing values ({} rows).".format(col, _pct(pct), _fmt(count)),
				"Impute '{}'{} (fit the imputer on the training split only).".format(col, how),
				columns=[col])
		elif pct > 0:
			small.append(col)
	if small:
		out.add(SEVERITY_INFO, "missing",
			"{} column(s) have a few missing values (< {:g}%): {}.".format(
				len(small), MISSING_WARNING_PCT, _quote_list(small)),
			"Simple median / most-frequent imputation is sufficient, or drop the affected rows.",
			columns=small)


def _column_quality_rules(results: Results, out: _Collector) -> None:
	targets = set(results.schema.target_names)

	r = results.ok("mixed_types")
	if r:
		cols = [str(c) for c in _list(r.data.get("columns"))]
		if cols:
			out.add(SEVERITY_WARNING, "mixed_types",
				"Mixed value types (e.g. numbers and strings) in {}.".format(_quote_list(cols)),
				"Clean these columns: coerce to one type (pd.to_numeric(errors='coerce')) "
				"and treat invalid entries as missing.",
				columns=cols)

	r = results.ok("scaling")
	if r:
		cols = _dict(r.data.get("columns"))
		if cols:
			desc = ["'{}' (range {})".format(c, _fmt(_dict(v).get("range"))) for c, v in cols.items()]
			out.add(SEVERITY_INFO, "scaling",
				"Very large value ranges: {}.".format(", ".join(desc[:MAX_LISTED])),
				"Scale/standardise these features (StandardScaler or MinMaxScaler) for "
				"distance-based, linear and neural models.",
				columns=list(cols))

	r = results.ok("outliers")
	if r:
		heavy = []
		for col, info in _dict(r.data.get("columns")).items():
			pct = _num(_dict(info).get("pct"))
			if pct is not None and pct > OUTLIER_WARNING_PCT:
				heavy.append((col, pct))
		if heavy:
			method = r.data.get("method") or "outlier rule"
			out.add(SEVERITY_WARNING, "outliers",
				"Many outliers ({}) in {}.".format(
					method, ", ".join("'{}' ({})".format(c, _pct(p)) for c, p in heavy[:MAX_LISTED])),
				"Check these values for data-entry errors; use a RobustScaler, winsorise/clip "
				"extreme values, or choose tree-based models that are insensitive to outliers.",
				columns=[c for c, _ in heavy])

	r = results.ok("normality")
	if r:
		skewed = []
		for col, info in _dict(r.data.get("columns")).items():
			if col in targets:
				continue
			skew = _num(_dict(info).get("skew"))
			if skew is not None and abs(skew) > SKEW_THRESHOLD:
				skewed.append((col, skew))
		if skewed:
			out.add(SEVERITY_INFO, "skew",
				"Strongly skewed features (|skew| > {:g}): {}.".format(
					SKEW_THRESHOLD,
					", ".join("'{}' ({})".format(c, _fmt(s, 2)) for c, s in skewed[:MAX_LISTED])),
				"Apply a log, Box-Cox or Yeo-Johnson transform (PowerTransformer) for linear "
				"models; tree-based models do not need it.",
				columns=[c for c, _ in skewed])


def _pair_rule(results: Results, out: _Collector, name: str, label: str) -> None:
	r = results.ok(name)
	if not r:
		return
	pairs = [_dict(p) for p in _list(r.data.get("high_pairs"))]
	if not pairs:
		return
	method = r.data.get("method") or name
	threshold = r.data.get("threshold")
	desc = ["'{}' ~ '{}' ({})".format(p.get("a"), p.get("b"), _fmt(p.get("value"))) for p in pairs]
	cols: List[str] = []
	for p in pairs:
		for c in (p.get("a"), p.get("b")):
			if c is not None and str(c) not in cols:
				cols.append(str(c))
	shown = "; ".join(desc[:MAX_LISTED])
	if len(desc) > MAX_LISTED:
		shown += " and {} more".format(len(desc) - MAX_LISTED)
	out.add(SEVERITY_WARNING, name,
		"{} highly associated {} pair(s) ({}{}): {}.".format(
			len(pairs), label, method,
			" >= {}".format(_fmt(threshold)) if threshold is not None else "", shown),
		"Drop one of each pair (keep the one that is easier to collect or more "
		"strongly related to the target), or combine them.",
		columns=cols)


def _vif_rule(results: Results, out: _Collector) -> None:
	r = results.ok("vif")
	if not r:
		return
	critical, warning = [], []
	for col, v in _dict(r.data.get("columns")).items():
		f = _num(v)
		if f is None:
			continue
		if f > VIF_CRITICAL:
			critical.append((col, f))
		elif f > VIF_WARNING:
			warning.append((col, f))
	if critical:
		out.add(SEVERITY_CRITICAL, "multicollinearity",
			"Severe multicollinearity (VIF > {:g}): {}.".format(
				VIF_CRITICAL, ", ".join("'{}' ({})".format(c, _fmt(v)) for c, v in critical[:MAX_LISTED])),
			"These columns are (nearly) linear combinations of others: drop redundant ones "
			"or merge them before fitting linear models.",
			columns=[c for c, _ in critical])
	if warning:
		out.add(SEVERITY_WARNING, "multicollinearity",
			"Multicollinearity (VIF > {:g}): {}.".format(
				VIF_WARNING, ", ".join("'{}' ({})".format(c, _fmt(v)) for c, v in warning[:MAX_LISTED])),
			"Remove or combine correlated features, or use regularisation (Ridge/Lasso) "
			"if coefficients need to be interpreted.",
			columns=[c for c, _ in warning])


def _target_rules(results: Results, target: str, out: _Collector) -> None:
	schema = results.schema
	try:
		tinfo = schema.target(target)
		task = TaskType(tinfo.task)
	except (KeyError, ValueError):
		tinfo, task = None, None

	summary = results.ok("target_summary", target)
	sdata = _dict(summary.data) if summary else {}
	if summary and sdata.get("task"):
		try:
			task = TaskType(sdata.get("task"))
		except ValueError:
			pass

	# Missing target values
	n_missing = _num(sdata.get("n_missing")) if summary else None
	if n_missing is None and tinfo is not None:
		n_missing = _num(tinfo.n_missing)
	if n_missing and n_missing > 0:
		out.add(SEVERITY_WARNING, "target_missing",
			"Target '{}' is missing in {} rows; {} rows will be dropped for modelling.".format(
				target, int(n_missing), int(n_missing)),
			"Find out why the label is missing; never impute a target.",
			columns=[target], target=target)

	# Imbalance
	if summary and task in (TaskType.BINARY, TaskType.MULTICLASS):
		ratio = _num(sdata.get("imbalance_ratio"))
		counts = _dict(sdata.get("class_counts"))
		advice = ("Use a stratified train/test split, class_weight='balanced' or resampling "
			"(SMOTE / undersampling), and evaluate with PR-AUC, F1 or balanced accuracy "
			"instead of accuracy.")
		if ratio is not None and ratio > IMBALANCE_WARNING:
			sev = SEVERITY_CRITICAL if ratio > IMBALANCE_CRITICAL else SEVERITY_WARNING
			minority = _dict(sdata.get("minority_classes"))
			extra = ""
			if minority:
				extra = " Minority classes: {}.".format(", ".join(
					"{} ({})".format(k, _pct(v)) for k, v in list(minority.items())[:MAX_LISTED]))
			out.add(sev, "imbalance",
				"Target '{}' is imbalanced: largest/smallest class ratio {}.{}".format(
					target, _fmt(ratio, 3), extra),
				advice, columns=[target], target=target)
		rare = [(str(k), _num(v)) for k, v in counts.items()
			if _num(v) is not None and _num(v) < RARE_CLASS_ROWS]
		if rare:
			out.add(SEVERITY_WARNING, "rare_classes",
				"Target '{}' has classes with fewer than {} rows: {}.".format(
					target, RARE_CLASS_ROWS,
					", ".join("{} ({} rows)".format(k, int(v)) for k, v in rare[:MAX_LISTED])),
				"Collect more examples, merge rare classes into an 'other' class, or drop them; "
				"stratified cross-validation needs at least as many rows per class as folds.",
				columns=[target], target=target)

	# Skewed regression target
	if task == TaskType.REGRESSION:
		norm = results.ok("normality")
		skew = _num(_dict(_dict(norm.data.get("columns")).get(target)).get("skew")) if norm else None
		if skew is not None and abs(skew) > SKEW_THRESHOLD:
			if skew > 0:
				advice = ("Model log1p('{}') (or a Box-Cox transform) and invert predictions, or use "
					"TransformedTargetRegressor.".format(target))
			else:
				# log/Box-Cox only shorten a right tail; a left tail needs Yeo-Johnson or reflection
				advice = ("The long tail is on the low side, so log/Box-Cox will not help: use a "
					"Yeo-Johnson transform (PowerTransformer) via TransformedTargetRegressor, or "
					"reflect it first (log1p(max - '{}')) and invert predictions.".format(target))
			out.add(SEVERITY_INFO, "target_skew",
				"Regression target '{}' is heavily {}-skewed (skew {}).".format(
					target, "right" if skew > 0 else "left", _fmt(skew, 2)),
				advice, columns=[target], target=target)

	# Leakage
	leak = results.ok("leakage", target)
	if leak:
		flagged = [str(c) for c in _list(leak.data.get("flagged"))]
		scores = _dict(leak.data.get("scores"))
		metric = leak.data.get("metric") or "score"
		if flagged:
			parts = ["'{}' ({} {})".format(c, metric, _fmt(scores.get(c))) for c in flagged[:MAX_LISTED]]
			if len(flagged) == 1:
				msg = "'{}' predicts target '{}' alone with {} {} — check it is not derived from the target.".format(
					flagged[0], target, metric, _fmt(scores.get(flagged[0])))
			else:
				msg = "{} features each predict target '{}' alone: {} — check they are not derived from the target.".format(
					len(flagged), target, ", ".join(parts))
			out.add(SEVERITY_CRITICAL, "leakage", msg,
				"Confirm each flagged column is available at prediction time and is not computed "
				"from the target (or recorded after the outcome); otherwise drop it.",
				columns=flagged, target=target)

	# Strongest predictors / weak features
	fi = results.ok("feature_importance", target)
	mi = results.ok("mutual_info", target)
	sens = results.ok("sensitivity", target)
	assoc = results.ok("association", target)
	fi_d = _dict(fi.data.get("importances")) if fi else {}
	mi_d = _dict(mi.data.get("scores")) if mi else {}
	sens_d = _dict(sens.data.get("importances")) if sens else {}
	assoc_d = _dict(assoc.data.get("columns")) if assoc else {}

	def _top(d: Dict[str, Any], key=None, keep=None) -> List[Tuple[str, float]]:
		vals = []
		for c, v in d.items():
			if keep is not None and not keep(v):
				continue
			f = _num(key(v) if key else v)
			if f is not None and abs(f) > NEAR_ZERO_IMPORTANCE:
				vals.append((str(c), f))
		vals.sort(key=lambda t: -abs(t[1]))  # stable: ties keep data order
		return vals[:TOP_PREDICTORS]

	parts = []
	top_cols: List[str] = []
	def _significant(v: Any) -> bool:
		p = _num(_dict(v).get("p_value"))
		return p is None or p < SIGNIFICANCE

	for label, d, key, keep in (
		("model importance", fi_d, None, None),
		("mutual information", mi_d, None, None),
		("association effect size", assoc_d, lambda v: _dict(v).get("effect_size"), _significant),
	):
		top = _top(d, key, keep)
		if top:
			parts.append("{}: {}".format(label, ", ".join("'{}' ({})".format(c, _fmt(v)) for c, v in top)))
			top_cols.extend(c for c, _ in top if c not in top_cols)
	if parts:
		out.add(SEVERITY_INFO, "predictors",
			"Strongest predictors of '{}' — {}.".format(target, "; ".join(parts)),
			"Start feature engineering and sanity checks from these columns.",
			columns=top_cols, target=target)

	if assoc_d and (fi_d or mi_d or sens_d):
		weak = []
		for col, info in assoc_d.items():
			measures = [_num(d.get(col)) for d in (fi_d, mi_d, sens_d) if col in d]
			measures = [m for m in measures if m is not None]
			if not measures or any(abs(m) > NEAR_ZERO_IMPORTANCE for m in measures):
				continue
			p = _num(_dict(info).get("p_value"))
			if p is not None and p < SIGNIFICANCE:
				continue
			weak.append(str(col))
		if weak:
			out.add(SEVERITY_INFO, "weak_features",
				"Features with near-zero importance and no significant association with '{}': {}.".format(
					target, _quote_list(weak)),
				"Candidates to drop: removing them simplifies the model (confirm with a "
				"cross-validated comparison).",
				columns=weak, target=target)


def _failed_rules(results: Results, out: _Collector) -> None:
	for r in results.analyses:
		if r.status != STATUS_FAILED:
			continue
		where = " for target '{}'".format(r.target) if r.target else ""
		out.add(SEVERITY_INFO, "analysis_failed",
			"{}{} could not run: {}".format(r.title or r.name, where, r.reason or "unknown error"),
			"Check the input data for this analysis; the rest of the report is unaffected.",
			target=r.target)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def score_findings(findings: List[Finding]) -> int:
	"""Readiness score 0-100 from findings (see module docstring)."""
	per_category: Dict[str, int] = {}
	for f in findings:
		per_category[f.category] = per_category.get(f.category, 0) + DEDUCTION.get(f.severity, 0)
	total = sum(min(CATEGORY_CAP, d) for d in per_category.values())
	return max(0, min(100, 100 - total))


def advise(results: Results) -> Tuple[List[Finding], int]:
	"""Build findings and the readiness score from `results` (pure, deterministic)."""
	out = _Collector()
	_schema_rules(results, out)
	_source_rules(results, out)
	_dataset_rules(results, out)
	_missing_rules(results, out)
	_column_quality_rules(results, out)
	_pair_rule(results, out, "correlation", "numeric")
	_pair_rule(results, out, "categorical_association", "categorical")
	_vif_rule(results, out)
	seen = []
	for t in results.schema.target_names + [r.target for r in results.analyses if r.target]:
		if t not in seen:
			seen.append(t)
	for t in seen:
		_target_rules(results, t, out)
	_failed_rules(results, out)

	findings = sorted(out.items, key=lambda f: SEVERITY_ORDER.get(f.severity, 3))
	return findings, score_findings(findings)
