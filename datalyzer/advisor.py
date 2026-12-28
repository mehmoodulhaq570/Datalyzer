"""
Advisor: turns schema facts and analysis results into concrete findings and an
ML readiness score.

	advise(results) -> (findings, readiness_score)

`advise` is a pure function: it never prints, never mutates `results` and gives
the same output for the same input. Every Finding names the columns it is about.

Fixes
-----
A critical or warning finding that the user should act on has a `title` and a
`short` text. Those are the "Fix first" list of the terminal and the report, so
there should be few of them (about 5 for a normal file): problems of the same
kind are merged into one finding. Advice never contradicts itself: a column that
should be removed is not mentioned in any other fix (see _Advice.removed).
Findings without a title only appear in the details.

Readiness score
---------------
	score = 100 - sum over categories of min(CATEGORY_CAP, sum of deductions in that category)
	deductions: critical = 15, warning = 5, info = 0; a merged finding counts once per column
	CATEGORY_CAP = 20, so one noisy category (e.g. many columns with missing values)
	cannot zero the score on its own. The result is clamped to 0..100.

Findings are sorted critical -> warning -> info, then by FIX_ORDER, then in the
order in which the rules below produce them.

Rules and thresholds (* = listed under "Fix first")
---------------------------------------------------
Schema / source
	ID column, TEXT column         info      not used for modelling
	CONSTANT / EMPTY columns       warning * remove
	schema.warnings, truncated     warning   (e.g. target not found)
	loader warnings, no target     info
Dataset
	rows < 30                      critical* small sample
	rows < 100                     warning * small sample
	n_cols > n_rows                warning   high dimensionality
	duplicate rows 1-50%           warning * (otherwise info)
	missing  > 50% of a column     critical* remove; when the prediction needs it: warning*
	missing  5-50%                 warning * fill, one finding for all columns
	missing  < 5%                  info
	mixed_types                    warning * one type per column
	near-copies of another column  warning * keep one of each group (no target: exact copies only)
	outliers, scaling, skew, high correlations, VIF     info
Per target
	leakage flagged                critical* one finding per target; kept with --keep: info
	prediction verdict "no"        critical* no_signal
	prediction verdict "unsure"    warning * when there are 100 rows or more
	rows without a target value    warning
	imbalance_ratio > 3            warning;  > 10 critical *
	classes with < 10 rows         warning *
	regression target |skew| > 1   info
	columns that matter / have no link    info
Any analysis with status failed    info
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
MERGED_CATEGORIES = ("missing", "useless_column", "multicollinearity")  # one finding covers several columns
SEVERITY_ORDER = {SEVERITY_CRITICAL: 0, SEVERITY_WARNING: 1, SEVERITY_INFO: 2}
FIX_ORDER = ("leakage", "no_signal", "sample_size", "useless_column", "missing", "mixed_types", "duplicates",
	"multicollinearity", "imbalance", "rare_classes")

# Thresholds
TINY_SAMPLE_ROWS = 30
SMALL_SAMPLE_ROWS = 100
DUPLICATE_WARNING_PCT = 1.0
DUPLICATE_NATURAL_PCT = 50.0
MISSING_CRITICAL_PCT = 50.0
MISSING_WARNING_PCT = 5.0
OUTLIER_LISTED_PCT = 5.0
SKEW_THRESHOLD = 1.0
VIF_HIGH = 10.0
COPY_CRAMERS = 0.95          # categorical pairs below this share information but are not copies
EXACT_COPY = 0.999
STAND_IN = 0.7               # correlation from which one column can stand in for another
MAX_GROUP_FIXES = 2          # with more groups of near-copies, one finding covers them all
IMBALANCE_WARNING = 3.0
IMBALANCE_CRITICAL = 10.0
RARE_CLASS_ROWS = 10
MAX_RARE_CLASSES = 20        # more rare values than this: the column is not a set of groups
TOP_PREDICTORS = 3
NEAR_ZERO_IMPORTANCE = 0.01
SIGNIFICANCE = 0.05
MAX_LISTED = 10  # columns / pairs spelled out in a single message
MAX_NAMED = 3    # columns spelled out in a title

_FILL_WITH = {"median": "the median", "mean": "the average", "mode": "the most common value",
	"forward-fill or interpolate": "the dates next to it"}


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


def _names(cols: Sequence[str], limit: int = MAX_NAMED) -> str:
	"""a / a and b / a, b and 3 more."""
	cols = [str(c) for c in cols]
	if len(cols) > limit:
		cols = cols[:limit - 1] + ["{} more".format(len(cols) - limit + 1)]
	return cols[0] if len(cols) == 1 else "{} and {}".format(", ".join(cols[:-1]), cols[-1])


def _them(cols: Sequence[str]) -> str:
	return "it" if len(cols) == 1 else "them"


class _Advice:
	"""Collects findings; `removed` holds the columns that some finding already says to remove."""

	def __init__(self) -> None:
		self.items: List[Finding] = []
		self.removed: Set[str] = set()

	def add(self, severity: str, category: str, message: str, recommendation: str,
			columns: Optional[Sequence[str]] = None, target: Optional[str] = None, title: str = "", short: str = "") -> None:
		self.items.append(Finding(
			severity=severity,
			category=category,
			message=message,
			recommendation=recommendation,
			columns=[str(c) for c in (columns or [])],
			target=target,
			title=title,
			short=short,
		))


def _targets(results: Results) -> List[str]:
	seen: List[str] = []
	for t in results.schema.target_names + [r.target for r in results.analyses if r.target]:
		if t not in seen:
			seen.append(t)
	return seen


def _column_entries(results: Results) -> List[Dict[str, Any]]:
	"""`columns` entries of every prediction result, for all targets."""
	found = [results.ok("prediction", t) for t in _targets(results)]
	return [_dict(c) for r in found if r for c in _list(r.data.get("columns"))]


def _needed_columns(results: Results) -> Set[str]:
	"""Columns that name a group which matters for at least one target."""
	return {str(c.get("name")) for c in _column_entries(results) if c.get("status") == "matters"}


# ---------------------------------------------------------------------------
# Rule groups
# ---------------------------------------------------------------------------

def _leakage_rules(results: Results, target: str, out: _Advice) -> None:
	leak = results.ok("leakage", target)
	if not leak:
		return
	scores, metric = _dict(leak.data.get("scores")), leak.data.get("metric") or "score"
	flagged = [str(c) for c in _list(leak.data.get("flagged"))]
	test = results.ok("prediction", target)
	excluded = {str(c) for c in _list(test.data.get("excluded"))} if test else set(flagged)
	kept = [c for c in flagged if c not in excluded]
	flagged = [c for c in flagged if c in excluded]
	if kept:
		out.add(SEVERITY_INFO, "leakage",
			"{} would give away '{}' but {} kept with --keep.".format(_quote_list(kept), target, "was" if len(kept) == 1 else "were"),
			"The prediction test uses {}. The result is only right if you know {} before {}.".format(
				_them(kept), _them(kept), target),
			columns=kept, target=target)
	if not flagged:
		return
	one = len(flagged) == 1
	listed = ", ".join("'{}' ({} {})".format(c, metric, _fmt(scores.get(c))) for c in flagged[:MAX_LISTED])
	message = "{} predict{} target '{}' alone: {}. Check that {} not derived from the target.".format(
		"'{}'".format(flagged[0]) if one else "{} columns each".format(len(flagged)), "s" if one else "", target, listed,
		"it is" if one else "they are")
	keep_flags = " ".join("--keep {}".format('"{}"'.format(c) if " " in c else c) for c in flagged[:MAX_NAMED])
	everything = set(results.schema.feature_columns()) <= set(flagged)
	if everything:  # removing them all would leave nothing
		out.add(SEVERITY_CRITICAL, "leakage", message,
			"{} enough to know {}, and no other column is left to test. If you know {} before {}, run again with {}.".format(
				"This column alone is" if one else "Each of these columns alone is", target, _them(flagged), target, keep_flags),
			columns=flagged, target=target, title="Check {}".format(_names(flagged)),
			short="Gives away the answer. Check it" if one else "Each one gives away the answer. Check them")
		return
	out.removed.update(flagged)
	out.add(SEVERITY_CRITICAL, "leakage", message,
		"{} enough to know {}, so {} probably the same thing recorded in another way. Remove {}, unless you know {} "
		"before {}. In that case run again with {}.".format(
			"This column alone is" if one else "Each of these columns alone is", target, "it is" if one else "they are",
			_them(flagged), _them(flagged), target, keep_flags),
		columns=flagged, target=target, title="Remove {}".format(_names(flagged)),
		short="Gives away the answer. Remove it" if one else "They give away the answer. Remove them")


def _schema_rules(results: Results, out: _Advice) -> None:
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
			"Keep it only to look rows up or to join tables. If it is really a measurement, run again with "
			"--type {}=number.".format(col),
			columns=[col])

	for col in by_role.get(ColumnRole.TEXT, []):
		out.add(SEVERITY_INFO, "text_column",
			"Column '{}' is free text and is excluded from the numeric analyses.".format(col),
			"To use it in a model, turn it into numbers first, for example its length or which words it contains.",
			columns=[col])

	constant = by_role.get(ColumnRole.CONSTANT, [])
	if constant:
		out.removed.update(constant)
		out.add(SEVERITY_WARNING, "useless_column",
			"Only one distinct value, so no information, in {}.".format(_quote_list(constant)),
			"Every row has the same value, so {} cannot explain anything. Remove {}.".format(
				_names(constant), _them(constant)),
			columns=constant, title="Remove {}".format(_names(constant)),
			short="Always the same value. Remove {}".format(_them(constant)))

	empty = by_role.get(ColumnRole.EMPTY, [])
	if empty:
		out.removed.update(empty)
		out.add(SEVERITY_WARNING, "useless_column",
			"Almost entirely empty: {}.".format(", ".join(
				"'{}' ({} missing)".format(c, _pct(schema.columns[c].missing_pct)) for c in empty[:MAX_LISTED])),
			"Almost no row has a value. Remove {}, or find out why the values are not recorded.".format(_them(empty)),
			columns=empty, title="Remove {}".format(_names(empty)),
			short="Almost empty. Remove {}".format(_them(empty)))

	for w in schema.warnings:
		out.add(SEVERITY_WARNING, "schema",
			str(w),
			"Check the column names passed on the command line.")

	if not schema.targets:
		out.add(SEVERITY_INFO, "profiling",
			"No target given: only dataset profiling was performed.",
			"To see whether a column can be predicted, run with a target column: --target column.")


def _source_rules(results: Results, out: _Advice) -> None:
	source = results.source or {}
	if source.get("truncated"):
		out.add(SEVERITY_WARNING, "source",
			"Only part of the file was loaded ({} rows); results describe that sample.".format(
				results.schema.n_rows),
			"Run again without a row limit before drawing final conclusions.")
	for w in _list(source.get("warnings")):
		out.add(SEVERITY_INFO, "source",
			"Loader: {}".format(w),
			"Check that the file was read as intended.")


def _dataset_rules(results: Results, out: _Advice) -> None:
	schema = results.schema
	overview = results.ok("overview")
	data = _dict(overview.data) if overview else {}
	n_rows = int(_num(data.get("rows")) or schema.n_rows or 0)
	n_cols = int(_num(data.get("cols")) or schema.n_cols or 0)

	if 0 < n_rows < SMALL_SAMPLE_ROWS:
		tiny = n_rows < TINY_SAMPLE_ROWS
		out.add(SEVERITY_CRITICAL if tiny else SEVERITY_WARNING, "sample_size",
			"Only {} rows: estimates and model scores will be unstable.".format(n_rows),
			"With so few rows, one unusual row can change every result here. Collect more before you rely on them."
			if tiny else "Results can change with every few rows. Collect more if you can, and prefer a simple model.",
			title="Collect more rows", short="Only {} rows. Aim for {} or more".format(n_rows, SMALL_SAMPLE_ROWS))

	if n_rows > 0 and n_cols > n_rows:
		out.add(SEVERITY_WARNING, "dimensionality",
			"More columns ({}) than rows ({}): high-dimensional data.".format(n_cols, n_rows),
			"With more columns than rows a model can match anything by accident. Keep only the columns you have a reason for.")

	dups = int(_num(data.get("duplicate_rows")) or 0)
	if dups > 0:
		share = 100.0 * dups / n_rows if n_rows else 0.0
		# when most rows are repeated, the columns simply have few different values
		many = DUPLICATE_WARNING_PCT <= share <= DUPLICATE_NATURAL_PCT
		what = "duplicate row" if dups == 1 else "duplicate rows"
		out.add(SEVERITY_WARNING if many else SEVERITY_INFO, "duplicates",
			"{} {} ({:.1f}% of the data).".format(dups, what, share),
			"A row that is in the data twice makes a model look better than it is. Keep one of each, unless two rows "
			"can really be the same.",
			title="Remove {:,} {}".format(dups, what) if many else "",
			short="{:.1f}% of the rows are exact copies".format(share) if many else "")


def _missing_rules(results: Results, out: _Advice) -> None:
	r = results.ok("missing")
	if not r:
		return
	needed = _needed_columns(results)
	skip = set(results.schema.target_names) | out.removed  # targets: see _target_rules
	empty, gaps, small = [], [], []
	for col, info in _dict(r.data.get("columns")).items():
		pct = _num(_dict(info).get("pct"))
		if col in skip or pct is None or pct <= 0:
			continue
		entry = (col, pct, _dict(info))
		if pct > MISSING_CRITICAL_PCT:
			empty.append(entry)
		elif pct >= MISSING_WARNING_PCT:
			gaps.append(entry)
		else:
			small.append(col)
	_mostly_empty([e for e in empty if e[0] not in needed], out)
	_empty_but_needed([e for e in empty if e[0] in needed], out)
	_gaps(gaps, out)
	if small:
		out.add(SEVERITY_INFO, "missing",
			"{} column(s) have a few missing values (< {:g}%): {}.".format(
				len(small), MISSING_WARNING_PCT, _quote_list(small)),
			"Fill them with the median or the most common value, or leave those rows out.",
			columns=small)


Gap = Tuple[str, float, Dict[str, Any]]


def _gap_list(entries: List[Gap]) -> str:
	return ", ".join("'{}' ({}, {} rows)".format(c, _pct(p), _fmt(i.get("count"))) for c, p, i in entries[:MAX_LISTED])


def _pct_range(entries: List[Gap]) -> str:
	low, high = _pct(min(p for _, p, _ in entries)), _pct(max(p for _, p, _ in entries))
	return low if low == high else "{} to {}".format(low, high)


def _mostly_empty(entries: List[Gap], out: _Advice) -> None:
	if not entries:
		return
	cols = [c for c, _, _ in entries]
	out.removed.update(cols)
	out.add(SEVERITY_CRITICAL, "missing",
		"More than half of the values are missing: {}.".format(_gap_list(entries)),
		"Any fill value would be a guess for most rows. Remove {}, unless you can find the missing values.".format(_them(cols)),
		columns=cols, title="Remove {}".format(_names(cols)),
		short="{} missing. Remove {}".format(_pct_range(entries), _them(cols)))


def _empty_but_needed(entries: List[Gap], out: _Advice) -> None:
	if not entries:
		return
	cols = [c for c, _, _ in entries]
	out.add(SEVERITY_WARNING, "missing",
		"More than half of the values are missing, yet the prediction uses them: {}.".format(_gap_list(entries)),
		"Find out why the values are missing. If you fill the gaps, add a yes/no column that marks the filled rows.",
		columns=cols, title="Check the gaps in {}".format(_names(cols)),
		short="{} missing, but useful. Find out why".format(_pct_range(entries)))


def _gaps(entries: List[Gap], out: _Advice) -> None:
	if not entries:
		return
	entries = sorted(entries, key=lambda e: -e[1])
	cols = [c for c, _, _ in entries]
	fills = [_FILL_WITH.get(str(i.get("suggested_imputation")), "a typical value") for _, _, i in entries]
	if len(cols) == 1:
		text = "{} rows ({}) have no value. Use {}, worked out from the training rows only.".format(
			_fmt(entries[0][2].get("count")), _pct(entries[0][1]), fills[0])
		short = "{} missing. Fill with {}".format(_pct(entries[0][1]), fills[0])
	else:
		by_fill: Dict[str, List[str]] = {}
		for col, fill in zip(cols, fills):
			by_fill.setdefault(fill, []).append(col)
		text = "Use {}. Work the values out from the training rows only.".format(
			"; ".join("{} for {}".format(fill, _names(group, MAX_LISTED)) for fill, group in by_fill.items()))
		short = "{} missing. Fill with {}".format(_pct_range(entries), fills[0] if len(by_fill) == 1 else "a typical value")
	out.add(SEVERITY_WARNING, "missing", "Missing values in {}.".format(_gap_list(entries)), text, columns=cols,
		title="Fill the gaps in {}".format(_names(cols)), short=short)


def _repeat_rules(results: Results, out: _Advice) -> None:
	"""Near-copies of a column: say which one to keep and remove the others."""
	groups = _copy_groups(results, out.removed)
	explained = not groups
	groups = groups or _explained_by_others(results, out.removed)
	if not groups:
		return
	for _, copies in groups:
		out.removed.update(copies)
	pairs = ["{} repeat{} {}".format(_names(copies, MAX_LISTED), "s" if len(copies) == 1 else "", keep) for keep, copies in groups]
	if len(groups) > MAX_GROUP_FIXES:
		cols = [c for _, copies in groups for c in copies]
		out.add(SEVERITY_WARNING, "multicollinearity",
			"{} columns repeat what another column says: {}.".format(len(cols), "; ".join(pairs[:MAX_LISTED])),
			"Keep {} and remove the other {}. They say nearly the same, so removing them loses almost nothing.".format(
				_names([keep for keep, _ in groups], MAX_LISTED), len(cols)),
			columns=cols, title="Remove {}".format(_names(cols)), short="They repeat other columns. Remove them")
		return
	for (keep, copies), pair in zip(groups, pairs):
		one = len(copies) == 1
		out.add(SEVERITY_WARNING, "multicollinearity", "{}.".format(pair),
			"Other columns already explain {}, above all {}. The test model did not need {}.".format(
				_them(copies), keep, _them(copies)) if explained else
			"{} nearly the same as {}, so a model gains nothing from having both. Keep {}.".format(
				"It says" if one else "They say", keep, keep),
			columns=copies, title="Remove {}".format(_names(copies)),
			short="{} {}. Remove {}".format("Repeats" if one else "They repeat", keep, _them(copies)))


CopyGroup = Tuple[str, List[str]]  # (column to keep, columns to remove)


def _copy_groups(results: Results, removed: Set[str]) -> List[CopyGroup]:
	"""Columns that are near-copies of one other column. The one to keep is the one the prediction uses."""
	links: Dict[str, Set[str]] = {}
	coarser: Set[Tuple[str, str]] = set()  # (a, b): a says less than b, so it cannot replace b

	def link(a: Any, b: Any) -> None:
		a, b = str(a), str(b)
		if a != b and not {a, b} & removed:
			links.setdefault(a, set()).add(b)
			links.setdefault(b, set()).add(a)

	# without a target, any column may be the one the user cares about: only exact copies can go
	exact = 0.0 if results.schema.targets else EXACT_COPY
	for name, least in (("correlation", exact), ("categorical_association", max(exact, COPY_CRAMERS))):
		r = results.ok(name)
		for p in _list(r.data.get("high_pairs")) if r else []:
			value = _num(_dict(p).get("value"))
			if value is None or abs(value) < least:
				continue
			link(p.get("a"), p.get("b"))
			if name == "categorical_association":
				coarser.update(_coarser(results, str(p.get("a")), str(p.get("b"))))
	entries = _column_entries(results)
	for entry in entries:
		for member in _list(entry.get("members")):
			link(entry.get("name"), member)

	needed = _needed_columns(results)
	leaders = {str(e.get("name")) for e in entries}
	order = {c: i for i, c in enumerate(results.schema.columns)}
	ranked = sorted(links, key=lambda c: (c not in needed, c not in leaders, order.get(c, len(order))))
	groups, used = [], set()
	for keep in ranked:
		if keep in used:
			continue
		copies = [c for c in ranked if c in links[keep] and c not in used and c not in needed and (keep, c) not in coarser]
		if copies:
			used.update([keep] + copies)
			groups.append((keep, copies))
	return groups


def _coarser(results: Results, a: str, b: str) -> List[Tuple[str, str]]:
	"""[(a, b)] when a has fewer distinct values than b, such as country and city."""
	columns = results.schema.columns
	if a not in columns or b not in columns or columns[a].n_unique == columns[b].n_unique:
		return []
	return [(a, b) if columns[a].n_unique < columns[b].n_unique else (b, a)]


def _correlated(results: Results, a: str, b: str) -> bool:
	"""The two columns are strongly correlated according to the matrix of the correlation analysis."""
	r = results.ok("correlation")
	matrix = _dict(r.data.get("matrix")) if r else {}
	names = _list(matrix.get("columns"))
	if a not in names or b not in names:
		return False
	return abs(_num(matrix["values"][names.index(a)][names.index(b)]) or 0.0) >= STAND_IN


def _explained_by_others(results: Results, removed: Set[str]) -> List[CopyGroup]:
	"""Columns that follow from others together (high VIF, and strongly tied to one), and that no prediction needs."""
	r = results.ok("vif")
	high = {str(c) for c, v in _dict(r.data.get("columns")).items() if (_num(v) or 0) > VIF_HIGH} if r else set()
	needed = _needed_columns(results)
	groups: Dict[str, List[str]] = {}
	for entry in _column_entries(results):
		name, keep = str(entry.get("name")), str(entry.get("repeats"))
		if entry.get("status") == "repeats" and name in high and not {name, keep} & removed and name not in needed:
			if _correlated(results, name, keep) and not any(name in copies for copies in groups.values()):
				groups.setdefault(keep, []).append(name)
	return list(groups.items())


def _column_quality_rules(results: Results, out: _Advice) -> None:
	targets = set(results.schema.target_names)

	r = results.ok("mixed_types")
	cols = [str(c) for c in _list(r.data.get("columns")) if str(c) not in out.removed] if r else []
	if cols:
		out.add(SEVERITY_WARNING, "mixed_types",
			"Mixed value types (e.g. numbers and strings) in {}.".format(_quote_list(cols)),
			"Some cells hold numbers and others text. Decide which is right and correct or empty the others.",
			columns=cols, title="Clean up {}".format(_names(cols)), short="Mixes numbers and text. Use one type")

	r = results.ok("scaling")
	if r:
		cols = _dict(r.data.get("columns"))
		if cols:
			desc = ["'{}' (range {})".format(c, _fmt(_dict(v).get("range"))) for c, v in cols.items()]
			out.add(SEVERITY_INFO, "scaling",
				"Very large value ranges: {}.".format(", ".join(desc[:MAX_LISTED])),
				"Scale these columns before using linear, distance-based or neural models. Tree models do not need it.",
				columns=list(cols))

	r = results.ok("outliers")
	if r:
		heavy = [(col, _num(_dict(info).get("pct"))) for col, info in _dict(r.data.get("columns")).items()]
		heavy = [(col, pct) for col, pct in heavy if pct is not None and pct > OUTLIER_LISTED_PCT]
		if heavy:
			out.add(SEVERITY_INFO, "outliers",
				"Many values far from the rest: {}.".format(
					", ".join("'{}' ({})".format(c, _pct(p)) for c, p in heavy[:MAX_LISTED])),
				"Often these are real, just rare. Check a few for typing errors before you change anything.",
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
				"For linear models, use the logarithm or a Yeo-Johnson transform. Tree models do not need it.",
				columns=[c for c, _ in skewed])


def _pair_rule(results: Results, out: _Advice, name: str, label: str) -> None:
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
	out.add(SEVERITY_INFO, name,
		"{} highly associated {} pair(s) ({}{}): {}.".format(
			len(pairs), label, method,
			" >= {}".format(_fmt(threshold)) if threshold is not None else "", shown),
		"These columns move together. Near-copies are listed under the fixes; the others can stay.",
		columns=cols)


def _vif_rule(results: Results, out: _Advice) -> None:
	r = results.ok("vif")
	if not r:
		return
	high = [(col, _num(v)) for col, v in _dict(r.data.get("columns")).items()]
	high = sorted([(c, f) for c, f in high if f is not None and f > VIF_HIGH], key=lambda t: -t[1])
	if high:
		out.add(SEVERITY_INFO, "vif",
			"Multicollinearity (VIF > {:g}): {}.".format(
				VIF_HIGH, ", ".join("'{}' ({})".format(c, _fmt(v)) for c, v in high[:MAX_LISTED])),
			"Other columns explain most of these. That blurs the coefficients of a linear model; tree models are not affected.",
			columns=[c for c, _ in high])


def _target_rules(results: Results, target: str, out: _Advice) -> None:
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
			"Find out why the value is missing. Never fill in a target: leave those rows out.",
			columns=[target], target=target)

	counts = {str(k): _num(v) for k, v in _dict(sdata.get("class_counts")).items()}
	counts = {k: v for k, v in counts.items() if v is not None}
	_prediction_rules(results, target, any(v < RARE_CLASS_ROWS for v in counts.values()), out)
	if summary and task in (TaskType.BINARY, TaskType.MULTICLASS):
		_class_rules(sdata, counts, results.schema.n_rows, target, out)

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

	_link_rules(results, target, out)


def _prediction_rules(results: Results, target: str, has_rare: bool, out: _Advice) -> None:
	"""Whether the file can predict the target at all. `has_rare`: _class_rules already asks for more rows."""
	r = results.ok("prediction", target)
	verdict = r.data.get("verdict") if r else None
	if verdict == "no":
		out.add(SEVERITY_CRITICAL, "no_signal",
			"A test model does not predict '{}' better than guessing.".format(target),
			"More rows of the same columns are unlikely to help. Add columns that could influence {}.".format(target),
			target=target, title="Add columns that say more about {}".format(target),
			short="These columns do not explain {}. Add ones that could".format(target))
	elif verdict == "unsure" and results.schema.n_rows >= SMALL_SAMPLE_ROWS:
		# smaller files already have the sample_size finding
		out.add(SEVERITY_WARNING, "no_signal",
			"Too few examples to tell whether '{}' can be predicted better than by guessing.".format(target),
			"The test result could be luck. Collect more rows, above all of the rarest values of {}.".format(target),
			target=target, title="" if has_rare else "Collect more rows",
			short="" if has_rare else "Collect more rows, above all of its rarest values")


def _class_rules(sdata: Dict[str, Any], counts: Dict[str, float], n_rows: int, target: str, out: _Advice) -> None:
	"""Imbalance and rare classes: at most one fix, because it is one problem."""
	rare = [(k, int(v)) for k, v in counts.items() if v < RARE_CLASS_ROWS]
	two = len(counts) == 2
	ratio = _num(sdata.get("imbalance_ratio"))
	if ratio is not None and ratio > IMBALANCE_WARNING:
		strong = ratio > IMBALANCE_CRITICAL
		minority = _dict(sdata.get("minority_classes"))
		extra = " Minority classes: {}.".format(", ".join(
			"{} ({})".format(k, _pct(v)) for k, v in list(minority.items())[:MAX_LISTED])) if minority else ""
		fix = strong and not rare and len(counts) > 1
		most, least = (max(counts, key=counts.get), min(counts, key=counts.get)) if fix else ("", "")
		out.add(SEVERITY_CRITICAL if strong else SEVERITY_WARNING, "imbalance",
			"Target '{}' is imbalanced: largest/smallest class ratio {}.{}".format(target, _fmt(ratio, 3), extra),
			"A model can ignore the small group and still look accurate. Give each group the same weight in training "
			"and check the results per group.",
			columns=[target], target=target, title="Balance the groups of {}".format(target) if fix else "",
			short="{} is {} times as common as {}".format(most, _fmt(round(ratio), 6), least) if fix else "")
	if len(rare) > MAX_RARE_CLASSES:
		out.add(SEVERITY_WARNING, "rare_classes",
			"Target '{}' has {} different values, and {} of them have fewer than {} rows.".format(
				target, len(counts), len(rare), RARE_CLASS_ROWS),
			"This looks more like a name or a number than a group. Choose another target, or join the values into a few groups.",
			columns=[target], target=target, title="Check {}".format(target),
			short="{} different values, most of them rare".format(len(counts)))
	elif rare:
		one = len(rare) == 1
		listed = n_rows >= TINY_SAMPLE_ROWS  # a tiny file already asks for more rows
		out.add(SEVERITY_WARNING, "rare_classes",
			"Target '{}' has classes with fewer than {} rows: {}.".format(
				target, RARE_CLASS_ROWS, ", ".join("{} ({} rows)".format(k, v) for k, v in rare[:MAX_LISTED])),
			"A model cannot learn a value from a handful of rows. {}".format(
				"Collect more of them." if two else "Collect more of them, or join them into one group such as \"Other\"."),
			columns=[target], target=target,
			title="" if not listed else "Collect more rows with {} {}".format(target, rare[0][0]) if two
				else "Join the rare values of {}".format(target),
			short="" if not listed else "Only {} {} {}".format(rare[0][1], "row has" if rare[0][1] == 1 else "rows have", rare[0][0])
				if one else "{} values have under {} rows each".format(len(rare), RARE_CLASS_ROWS))


def _link_rules(results: Results, target: str, out: _Advice) -> None:
	"""Which columns the target depends on, and which have no link (details only)."""
	test = results.ok("prediction", target)
	fi = results.ok("feature_importance", target)
	importances = {str(c): _num(v) for c, v in _dict(fi.data.get("importances")).items()} if fi else {}
	if test:
		entries = [_dict(c) for c in _list(test.data.get("columns"))]
		top = [(str(c.get("name")), _num(c.get("drop"))) for c in entries if c.get("status") == "matters"]
		weak = [str(m) for c in entries if c.get("status") == "no_link" for m in _list(c.get("members"))]
	else:
		top = [(c, v) for c, v in importances.items() if v is not None and v > NEAR_ZERO_IMPORTANCE]
		weak = _weak_without_test(results, target, importances)
	top = sorted([t for t in top if t[1] is not None], key=lambda t: -t[1])[:TOP_PREDICTORS]
	if top:
		out.add(SEVERITY_INFO, "predictors",
			"Strongest predictors of '{}': {}.".format(target, ", ".join("'{}' ({})".format(c, _fmt(v)) for c, v in top)),
			"The number is the loss when the column is scrambled. Check these columns first: errors in them cost the most.",
			columns=[c for c, _ in top], target=target)
	if weak and (top or not test):
		out.add(SEVERITY_INFO, "weak_features",
			"No clear link with '{}': {}.".format(target, _quote_list(weak)),
			"You can try a model without them. It will be simpler and probably just as good.",
			columns=weak, target=target)


def _weak_without_test(results: Results, target: str, importances: Dict[str, Optional[float]]) -> List[str]:
	assoc = results.ok("association", target)
	mi = results.ok("mutual_info", target)
	scores = _dict(mi.data.get("scores")) if mi else {}
	weak = []
	for col, info in _dict(assoc.data.get("columns")).items() if assoc else []:
		measures = [_num(d.get(col)) for d in (importances, scores) if col in d]
		measures = [m for m in measures if m is not None]
		p = _num(_dict(info).get("p_value"))
		if measures and all(abs(m) <= NEAR_ZERO_IMPORTANCE for m in measures) and (p is None or p >= SIGNIFICANCE):
			weak.append(str(col))
	return weak


def _failed_rules(results: Results, out: _Advice) -> None:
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
		times = max(1, len(f.columns)) if f.category in MERGED_CATEGORIES else 1
		per_category[f.category] = per_category.get(f.category, 0) + times * DEDUCTION.get(f.severity, 0)
	total = sum(min(CATEGORY_CAP, d) for d in per_category.values())
	return max(0, min(100, 100 - total))


def _sort_key(f: Finding) -> Tuple[int, int]:
	return (SEVERITY_ORDER.get(f.severity, 3), FIX_ORDER.index(f.category) if f.category in FIX_ORDER else len(FIX_ORDER))


def advise(results: Results) -> Tuple[List[Finding], int]:
	"""Build findings and the readiness score from `results` (pure, deterministic)."""
	out = _Advice()
	targets = _targets(results)
	# rules that remove columns come first: later rules leave those columns alone
	for t in targets:
		_leakage_rules(results, t, out)
	_schema_rules(results, out)
	_missing_rules(results, out)
	_repeat_rules(results, out)
	_source_rules(results, out)
	_dataset_rules(results, out)
	_column_quality_rules(results, out)
	_pair_rule(results, out, "correlation", "numeric")
	_pair_rule(results, out, "categorical_association", "categorical")
	_vif_rule(results, out)
	for t in targets:
		_target_rules(results, t, out)
	_failed_rules(results, out)

	findings = sorted(out.items, key=_sort_key)
	return findings, score_findings(findings)
