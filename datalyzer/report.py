"""
HTML / JSON / PDF reports for Smart Datalyzer.

Everything is rendered from a `Results` object so the console, HTML and JSON
outputs always agree:

	write_html(results, output_dir) -> path to report.html
	write_json(results, output_dir) -> path to summary.json
	write_pdf(html_path)           -> path to the PDF, or None without Chrome, Edge or Chromium

The functions never print; the console module reports where outputs went.
`build_view(results)` turns Results into plain, pre-formatted view models so the
Jinja template stays simple. The sentences come from story.py, the parts above
the details from sections.py and the charts from charts.py. This module renders
the full test results and writes the files.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote

from datalyzer import sections
from datalyzer.contracts import (
	Results,
	SEVERITY_CRITICAL,
	SEVERITY_INFO,
	SEVERITY_WARNING,
	STATUS_OK,
)
from datalyzer.story import build_story

MAX_TABLE_ROWS = 50
MAX_GROUP_ROWS = 400  # target_by_column has several lines per column
BROWSER_ENV = "SMART_DATALYZER_BROWSER"
PDF_TIMEOUT = 90      # seconds

# Catalogue order used to lay out the dataset section; unknown names follow.
DATASET_ORDER = [
	"overview", "missing", "mixed_types", "feature_stats", "categorical_summary",
	"datetime_summary", "text_summary", "scaling", "outliers", "normality",
	"correlation", "categorical_association", "vif", "covariance", "dimensionality",
	"distribution_plots",
]
TARGET_ORDER = [
	"target_summary", "prediction", "target_by_column", "association", "leakage",
	"feature_importance", "sensitivity", "mutual_info",
]
DRAWN_ABOVE = ("column_charts",)  # already shown in full, not repeated as a table

SEVERITY_LABELS = [
	(SEVERITY_CRITICAL, "Critical"),
	(SEVERITY_WARNING, "Warnings"),
	(SEVERITY_INFO, "Good to know"),
]


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _scalar(v: Any) -> Any:
	if isinstance(v, Enum):
		return v.value
	if hasattr(v, "item") and callable(v.item) and not isinstance(v, (list, dict, str)):
		try:
			return v.item()
		except Exception:
			return v
	return v


def fmt(v: Any) -> str:
	"""Human readable cell text."""
	v = _scalar(v)
	if v is None:
		return "-"
	if isinstance(v, bool):
		return "yes" if v else "no"
	if isinstance(v, int):
		return str(v)
	if isinstance(v, float):
		if math.isnan(v):
			return "-"
		if math.isinf(v):
			return "∞" if v > 0 else "-∞"
		if v == int(v) and abs(v) < 1e12:
			return str(int(v))
		if abs(v) >= 1e6 or abs(v) < 1e-4:
			return "{:.3e}".format(v)
		return "{:.4g}".format(v) if abs(v) >= 1 else "{:.4f}".format(v).rstrip("0")
	if isinstance(v, (list, tuple)):
		return ", ".join(fmt(x) for x in v)
	if isinstance(v, dict):
		return ", ".join("{}: {}".format(k, fmt(x)) for k, x in v.items())
	return str(v)


def fmt_p(v: Any) -> str:
	"""A p-value. Very small ones are never shown as 0."""
	f = _num(v)
	return fmt(v) if f is None or f >= 0.0001 else "<0.0001"


def _cell(key: Any, v: Any) -> str:
	return fmt_p(v) if str(key) in ("p", "p_value", "pvalue") or str(key).endswith("_p") else fmt(v)


def _pct(v: Any) -> str:
	f = _num(v)
	return "{:.1f}%".format(f) if f is not None and not math.isinf(f) else fmt(v)


def _num(v: Any) -> Optional[float]:
	v = _scalar(v)
	if isinstance(v, bool) or v is None:
		return None
	try:
		f = float(v)
	except (TypeError, ValueError):
		return None
	return None if math.isnan(f) else f


def _dict(v: Any) -> Dict[str, Any]:
	return v if isinstance(v, dict) else {}


def _list(v: Any) -> List[Any]:
	return list(v) if isinstance(v, (list, tuple)) else []


def _table(headers: List[str], rows: List[List[Any]], row_classes: Optional[List[str]] = None,
		caption: Optional[str] = None, formatted: bool = False, limit: Optional[int] = None) -> Dict[str, Any]:
	"""Table view model, capped at `limit` rows (MAX_TABLE_ROWS unless given)."""
	limit = limit or MAX_TABLE_ROWS
	classes = list(row_classes) if row_classes is not None else [""] * len(rows)
	shown = rows[:limit]
	cells = shown if formatted else [[fmt(c) for c in r] for r in shown]
	return {
		"caption": caption,
		"headers": headers,
		"rows": [{"cells": c, "cls": cls} for c, cls in zip(cells, classes[:limit])],
		"more": max(0, len(rows) - limit),
	}


def _file_link(p: Any) -> Dict[str, str]:
	"""Link to a file beside the report. Quoting also stops a name from acting as a URL scheme."""
	path = str(p).replace("\\", "/")
	return {"href": quote(path, safe="/"), "text": path.rsplit("/", 1)[-1], "folder": quote(path.rpartition("/")[0], safe="/")}


def _card(result) -> Dict[str, Any]:
	return {
		"name": result.name,
		"title": result.title or result.name,
		"target": result.target,
		"notes": [str(n) for n in result.notes],
		"plots": [_file_link(p) for p in result.plots],
		"kv": [],        # list of (label, value) pairs
		"tables": [],
		"texts": [],
		"links": [],
	}


# ---------------------------------------------------------------------------
# Per-analysis renderers: fill a card from AnalysisResult.data
# ---------------------------------------------------------------------------

def _r_overview(d, card):
	card["kv"] += [
		("Rows", fmt(d.get("rows"))), ("Columns", fmt(d.get("cols"))),
		("Memory (MB)", fmt(d.get("memory_mb"))), ("Duplicate rows", fmt(d.get("duplicate_rows"))),
	]
	roles = _dict(d.get("role_counts"))
	if roles:
		card["tables"].append(_table(["Role", "Columns"], [[k, v] for k, v in roles.items()]))


def _r_missing(d, card):
	cols = _dict(d.get("columns"))
	if not cols:
		card["texts"].append("No missing values.")
		return
	items = sorted(cols.items(), key=lambda kv: -(_num(_dict(kv[1]).get("pct")) or 0))
	rows, classes = [], []
	for c, i in items:
		i = _dict(i)
		pct = _num(i.get("pct")) or 0
		rows.append([fmt(c), fmt(i.get("count")), _pct(i.get("pct")), fmt(i.get("suggested_imputation"))])
		classes.append("bad" if pct > 50 else ("warn" if pct >= 5 else ""))
	card["tables"].append(_table(["Column", "Missing", "Missing %", "Suggested imputation"], rows, classes, formatted=True))


def _r_mixed_types(d, card):
	cols = _list(d.get("columns"))
	if cols:
		card["tables"].append(_table(["Column with mixed value types"], [[c] for c in cols]))
	else:
		card["texts"].append("No columns with mixed value types.")


def _r_feature_stats(d, card):
	rows = [_dict(r) for r in _list(d.get("rows"))]
	keys = ["column", "role", "count", "missing_pct", "unique", "mean", "std", "min", "max", "top", "top_freq"]
	headers = ["Column", "Role", "Count", "Missing %", "Unique", "Mean", "Std", "Min", "Max", "Top", "Top freq"]
	for r in rows:
		for k in r:
			if k not in keys:
				keys.append(k)
				headers.append(str(k))
	card["tables"].append(_table(headers, [[r.get(k) for k in keys] for r in rows]))


def _r_categorical_summary(d, card):
	rows = []
	for c, i in _dict(d.get("columns")).items():
		i = _dict(i)
		top = ", ".join("{} ({}, {})".format(
			fmt(_dict(t).get("value")), fmt(_dict(t).get("count")), _pct(_dict(t).get("pct")))
			for t in _list(i.get("top")))
		rows.append([fmt(c), fmt(i.get("n_unique")), top or "-"])
	card["tables"].append(_table(["Column", "Unique values", "Most frequent (count, %)"], rows, formatted=True))


def _r_datetime_summary(d, card):
	rows = []
	for c, i in _dict(d.get("columns")).items():
		i = _dict(i)
		rows.append([fmt(c), fmt(i.get("min")), fmt(i.get("max")), fmt(i.get("span_days")), _pct(i.get("missing_pct"))])
	card["tables"].append(_table(["Column", "First", "Last", "Span (days)", "Missing %"], rows, formatted=True))


def _r_text_summary(d, card):
	rows = []
	for c, i in _dict(d.get("columns")).items():
		i = _dict(i)
		words = ", ".join(
			"{} ({})".format(fmt(w[0]), fmt(w[1])) if isinstance(w, (list, tuple)) and len(w) >= 2 else fmt(w)
			for w in _list(i.get("top_words")))
		rows.append([fmt(c), fmt(i.get("avg_length")), fmt(i.get("max_length")), words or "-"])
	card["tables"].append(_table(["Column", "Avg length", "Max length", "Top words"], rows, formatted=True))


def _r_scaling(d, card):
	cols = _dict(d.get("columns"))
	if not cols:
		card["texts"].append("No features with extreme value ranges.")
		return
	rows = [[c, _dict(i).get("min"), _dict(i).get("max"), _dict(i).get("range")] for c, i in cols.items()]
	card["tables"].append(_table(["Column", "Min", "Max", "Range"], rows))


def _r_outliers(d, card):
	if d.get("method"):
		card["kv"].append(("Method", fmt(d.get("method"))))
	cols = _dict(d.get("columns"))
	if not cols:
		card["texts"].append("No outliers detected.")
		return
	items = sorted(cols.items(), key=lambda kv: -(_num(_dict(kv[1]).get("pct")) or 0))
	rows, classes = [], []
	for c, i in items:
		i = _dict(i)
		rows.append([fmt(c), fmt(i.get("count")), _pct(i.get("pct")), fmt(_list(i.get("examples"))[:5])])
		classes.append("warn" if (_num(i.get("pct")) or 0) > 5 else "")
	card["tables"].append(_table(["Column", "Outliers", "Outlier %", "Examples"], rows, classes, formatted=True))


def _r_normality(d, card):
	rows, classes = [], []
	for c, i in _dict(d.get("columns")).items():
		i = _dict(i)
		normal = i.get("is_normal")
		verdict = None if normal is None else ("normal" if normal else "non-normal")
		rows.append([c, i.get("skew"), i.get("kurtosis"), fmt_p(i.get("shapiro_p")), fmt_p(i.get("dagostino_p")), fmt_p(i.get("ks_p")), verdict])
		classes.append("" if normal is None else ("good" if normal else "warn"))
	card["tables"].append(_table(["Column", "Skew", "Kurtosis", "Shapiro p", "D'Agostino p", "KS p", "Verdict"], rows, classes))


def _r_pairs(d, card):
	card["kv"] += [("Method", fmt(d.get("method"))), ("Threshold", fmt(d.get("threshold")))]
	pairs = [_dict(p) for p in _list(d.get("high_pairs"))]
	if pairs:
		card["tables"].append(_table(["Column A", "Column B", "Value"],
			[[p.get("a"), p.get("b"), p.get("value")] for p in pairs], ["warn"] * len(pairs)))
	else:
		card["texts"].append("No pairs above the threshold.")


def _r_vif(d, card):
	items = sorted(_dict(d.get("columns")).items(), key=lambda kv: -(_num(kv[1]) or 0))
	classes = []
	for _, v in items:
		f = _num(v) or 0
		classes.append("bad" if f > 100 else ("warn" if f > 10 else ""))
	card["tables"].append(_table(["Column", "VIF"], [[c, v] for c, v in items], classes))


def _r_covariance(d, card):
	path = d.get("path")
	if path:
		card["links"].append(dict(_file_link(path), text="Open the covariance matrix (CSV)"))


def _r_dimensionality(d, card):
	card["kv"].append(("Components for 90% variance", fmt(d.get("n_components_90"))))
	rows, cum = [], 0.0
	for i, v in enumerate(_list(d.get("explained_variance")), 1):
		f = _num(v) or 0.0
		cum += f
		rows.append([fmt(i), _pct(f * 100), _pct(cum * 100)])
	if rows:
		card["tables"].append(_table(["Component", "Explained variance", "Cumulative"], rows, formatted=True))


def _r_distribution_plots(d, card):
	cols = _list(d.get("columns"))
	if cols:
		card["texts"].append("Columns plotted: " + ", ".join(fmt(c) for c in cols))


def _r_target_summary(d, card):
	card["kv"] += [("Task", fmt(d.get("task"))), ("Missing target values", fmt(d.get("n_missing")))]
	if d.get("n_classes") is not None:
		card["kv"].append(("Classes", fmt(d.get("n_classes"))))
	if d.get("imbalance_ratio") is not None:
		card["kv"].append(("Imbalance ratio (largest / smallest)", fmt(d.get("imbalance_ratio"))))
	counts = _dict(d.get("class_counts"))
	minority = {str(k): v for k, v in _dict(d.get("minority_classes")).items()}
	if counts:
		total = sum(_num(v) or 0 for v in counts.values()) or 1
		rows, classes = [], []
		for k, v in counts.items():
			is_min = str(k) in minority
			rows.append([fmt(k), fmt(v), _pct(100.0 * (_num(v) or 0) / total), "yes" if is_min else ""])
			classes.append("warn" if is_min else "")
		card["tables"].append(_table(["Class", "Rows", "Share", "Minority (< 30%)"], rows, classes, formatted=True))
	elif minority:
		card["tables"].append(_table(["Minority class", "Share"], [[k, _pct(v)] for k, v in minority.items()], formatted=True))


def _r_prediction(d, card):
	mae = d.get("metric") == "mae"
	card["kv"] += [
		("Measure", "mean absolute error" if mae else fmt(d.get("metric"))), ("Result", fmt(d.get("score"))),
		("Varied by (standard deviation)", fmt(d.get("score_std"))), ("Guessing", fmt(d.get("guess"))),
		("Gain over guessing (0 none, 1 perfect)", fmt(d.get("gain"))), ("Verdict", fmt(d.get("verdict"))),
		("Rows used", fmt(d.get("rows_used"))), ("Test rounds", fmt(d.get("folds"))),
	]
	if _list(d.get("excluded")):
		card["kv"].append(("Left out", fmt(d.get("excluded"))))
	if d.get("time_column"):
		card["kv"].append(("Date column", fmt(d.get("time_column"))))
	status = {"matters": "matters", "no_link": "no clear link"}
	rows = []
	for c in _list(d.get("columns")):
		c = _dict(c)
		text = "repeats {}".format(fmt(c.get("repeats"))) if c.get("status") == "repeats" else status.get(c.get("status"), fmt(c.get("status")))
		rows.append([c.get("name"), c.get("members"), c.get("drop"), c.get("drop_std"), text])
	card["tables"].append(_table(["Column", "Scrambled together", "Drop", "Drop varied by", "Conclusion"], rows))


def _r_target_by_column(d, card):
	rows = []
	columns = _dict(d.get("columns"))
	if d.get("kind") == "classes":
		classes = [fmt(c) for c in _list(d.get("classes"))]
		headers = ["Column", "Group", "Rows"] + classes
		for c, i in columns.items():
			for g in _list(_dict(i).get("groups")):
				n = _num(g.get("n")) or 1
				rows.append([fmt(c), fmt(g.get("label")), fmt(g.get("n"))] + [_pct(100.0 * (_num(v) or 0) / n) for v in _list(g.get("counts"))])
		if _list(d.get("overall")):
			card["kv"] += [("{} in the whole file".format(c), _pct(100.0 * (_num(v) or 0))) for c, v in zip(classes, d["overall"])]
	else:
		keys = ["n", "mean", "q1", "median", "q3"]
		headers = ["Column", "Group", "Rows", "Mean", "Lower quarter", "Median", "Upper quarter"]
		for c, i in columns.items():
			for g in _list(_dict(i).get("groups")):
				rows.append([fmt(c), fmt(g.get("label"))] + [fmt(g.get(k)) for k in keys])
		card["kv"].append(("Median of the whole file", fmt(d.get("overall"))))
	card["tables"].append(_table(headers, rows, formatted=True, limit=MAX_GROUP_ROWS))


def _r_association(d, card):
	rows, classes = [], []
	for c, i in _dict(d.get("columns")).items():
		i = _dict(i)
		p = _num(i.get("p_value"))
		rows.append([c, i.get("test"), i.get("stat"), fmt_p(p), i.get("effect_size"),
			None if p is None else (p < 0.05)])
		classes.append("good" if p is not None and p < 0.05 else "")
	card["tables"].append(_table(["Feature", "Test", "Statistic", "p-value", "Effect size", "Significant (p < 0.05)"], rows, classes))


def _r_leakage(d, card):
	card["kv"] += [("Metric", fmt(d.get("metric"))), ("Threshold", fmt(d.get("threshold"))), ("CV folds", fmt(d.get("cv")))]
	flagged = [str(c) for c in _list(d.get("flagged"))]
	items = sorted(_dict(d.get("scores")).items(), key=lambda kv: -(_num(kv[1]) or 0))
	rows = [[c, v, str(c) in flagged] for c, v in items]
	classes = ["bad" if str(c) in flagged else "" for c, _ in items]
	if flagged:
		card["texts"].append("Flagged as possible leakage: " + ", ".join(flagged))
	else:
		card["texts"].append("No single feature predicts the target suspiciously well.")
	card["tables"].append(_table(["Feature", "Single-feature score", "Flagged"], rows, classes))


def _r_ranking(key: str, label: str) -> Callable:
	def render(d, card):
		items = sorted(_dict(d.get(key)).items(), key=lambda kv: -(_num(kv[1]) or 0))
		card["tables"].append(_table(["Feature", label], [[c, v] for c, v in items]))
	return render


def _union_keys(dicts) -> List[str]:
	keys: List[str] = []
	for x in dicts:
		for k in x:
			if k not in keys:
				keys.append(k)
	return keys


def _r_generic(d, card):
	"""Fallback for unknown analyses: scalars as key/values, nested structures as tables."""
	for k, v in d.items():
		v = _scalar(v)
		if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
			keys = _union_keys(v.values())
			card["tables"].append(_table([str(k)] + [str(x) for x in keys],
				[[c] + [_cell(kk, x.get(kk)) for kk in keys] for c, x in v.items()], caption=str(k)))
		elif isinstance(v, dict) and v:
			card["tables"].append(_table([str(k), "value"], [[c, _cell(k if str(k).endswith("_p") else c, x)] for c, x in v.items()], caption=str(k)))
		elif isinstance(v, (list, tuple)) and v and all(isinstance(x, dict) for x in v):
			keys = _union_keys(v)
			card["tables"].append(_table([str(x) for x in keys], [[_cell(kk, x.get(kk)) for kk in keys] for x in v], caption=str(k)))
		else:
			card["kv"].append((str(k), _cell(k, v)))


RENDERERS: Dict[str, Callable] = {
	"overview": _r_overview,
	"missing": _r_missing,
	"mixed_types": _r_mixed_types,
	"feature_stats": _r_feature_stats,
	"categorical_summary": _r_categorical_summary,
	"datetime_summary": _r_datetime_summary,
	"text_summary": _r_text_summary,
	"scaling": _r_scaling,
	"outliers": _r_outliers,
	"normality": _r_normality,
	"correlation": _r_pairs,
	"categorical_association": _r_pairs,
	"vif": _r_vif,
	"covariance": _r_covariance,
	"dimensionality": _r_dimensionality,
	"distribution_plots": _r_distribution_plots,
	"target_summary": _r_target_summary,
	"prediction": _r_prediction,
	"target_by_column": _r_target_by_column,
	"association": _r_association,
	"leakage": _r_leakage,
	"feature_importance": _r_ranking("importances", "Importance"),
	"sensitivity": _r_ranking("importances", "Permutation importance"),
	"mutual_info": _r_ranking("scores", "Mutual information"),
}


def _render_card(result) -> Dict[str, Any]:
	card = _card(result)
	data = _dict(result.data)
	try:
		RENDERERS.get(result.name, _r_generic)(data, card)
	except Exception as exc:  # malformed data must not break the whole report; say so on the card
		card = _card(result)
		card["notes"].append("Could not format this result ({}: {}); showing raw values.".format(type(exc).__name__, exc))
		try:
			_r_generic(data, card)
		except Exception:
			card["texts"].append(fmt(data))
	return card


def _ordered(items, order: List[str]):
	known = [r for name in order for r in items if r.name == name]
	return known + [r for r in items if r.name not in order]


def _finding_view(f) -> Dict[str, Any]:
	message = f.message if re.search(r"[.!?:]$", f.message.strip()) else f.message.strip() + "."
	return {"message": message, "recommendation": f.recommendation, "category": f.category,
		"target": f.target, "columns": list(f.columns)}


# ---------------------------------------------------------------------------
# View model
# ---------------------------------------------------------------------------

def build_view(results: Results) -> Dict[str, Any]:
	"""Template-ready dict built only from `results`."""
	schema = results.schema
	source = dict(results.source or {})
	path = str(source.get("path") or "")
	targets = list(schema.target_names)
	target_set = set(targets)
	story = build_story(results)

	# Findings grouped by severity
	groups = []
	for sev, label in SEVERITY_LABELS:
		items = [_finding_view(f) for f in results.findings if f.severity == sev]
		if items:
			groups.append({"severity": sev, "label": label, "findings": items})
	known_sev = {s for s, _ in SEVERITY_LABELS}
	other = [_finding_view(f) for f in results.findings if f.severity not in known_sev]
	if other:
		groups.append({"severity": SEVERITY_INFO, "label": "Other", "findings": other})

	# Data understanding
	role_counts: Dict[str, int] = {}
	columns = []
	for name, info in schema.columns.items():
		role = fmt(info.role)
		role_counts[role] = role_counts.get(role, 0) + 1
		columns.append({
			"name": name, "role": role, "dtype": info.dtype, "unique": fmt(info.n_unique),
			"missing": _pct(info.missing_pct), "reason": info.reason,
			"overridden": bool(info.overridden), "is_target": name in target_set,
		})
	target_infos = [{
		"name": t.name, "task": fmt(t.task), "reason": t.reason, "n_missing": fmt(t.n_missing),
		"n_classes": fmt(t.n_classes), "overridden": bool(t.overridden),
	} for t in schema.targets]

	# How the file was read
	labels = [("path", "Path"), ("file_format", "Format"), ("encoding", "Encoding"), ("sep", "Separator"),
		("sheet", "Sheet"), ("sheets_available", "Sheets in the file"), ("truncated", "Only the first rows were read")]
	label_keys = {k for k, _ in labels}
	source_rows = []
	for key, label in labels:
		val = source.get(key)
		if val not in (None, "", [], {}, False):
			source_rows.append((label, _separator(val) if key == "sep" else fmt(val)))
	for key, val in source.items():
		if key in label_keys or key in ("warnings", "renamed_columns", "converted_columns"):
			continue
		if val not in (None, "", [], {}):
			source_rows.append((str(key).replace("_", " ").capitalize(), fmt(val)))

	# Test results
	ok = [r for r in results.analyses if r.status == STATUS_OK and r.name not in DRAWN_ABOVE]
	all_targets = list(targets)
	for r in results.analyses:
		if r.target is not None and r.target not in all_targets:
			all_targets.append(r.target)
	target_sections = [{
		"name": t,
		"info": next((ti for ti in target_infos if ti["name"] == t), None),
		"cards": [_render_card(r) for r in _ordered([r for r in ok if r.target == t], TARGET_ORDER)],
	} for t in all_targets]
	not_ok = [{
		"title": r.title or r.name, "name": r.name, "target": r.target or "-",
		"status": r.status, "reason": r.reason or "-",
	} for r in results.analyses if r.status != STATUS_OK]
	folders = sorted({_file_link(p)["folder"] for r in results.analyses for p in r.plots} - {""})

	when = sections.nice_date(results.timestamp)
	clock = re.search(r"\d{2}:\d{2}", results.timestamp or "")
	return {
		"file_name": story["file"],
		"path": path,
		"size": "{}{}, {}".format("first " if source.get("truncated") else "", sections.count(schema.n_rows),
			sections.count(story["cols"], "column")),
		"timestamp": results.timestamp,
		"made": "{}, {}".format(when, clock.group(0)) if when and clock and when != results.timestamp else when,
		"runtime": "{:.1f} seconds".format(results.runtime_seconds) if results.runtime_seconds else None,
		"n_rows": fmt(schema.n_rows),
		"n_cols": fmt(schema.n_cols),
		"score": results.readiness_score,
		"story": story,
		"heroes": [sections.target_section(results, t) for t in story["targets"]],
		"plain": None if story["targets"] else sections.plain_section(results, story),
		"fixes": sections.fixes_section(results, story),
		"grid": sections.columns_section(results, story),
		"heat": sections.correlation_section(results, story),
		"method": [{"name": t["name"], "lines": sections.method_text(results, t)} for t in story["targets"]],
		"n_findings": len(results.findings),
		"finding_groups": groups,
		"columns": columns,
		"role_counts": sorted(role_counts.items()),
		"targets": target_infos,
		"ignored": [str(c) for c in schema.ignored],
		"schema_warnings": [str(w) for w in schema.warnings],
		"source_rows": source_rows,
		"source_warnings": [str(w) for w in _list(source.get("warnings"))],
		"renamed": [(str(k), str(v)) for k, v in _dict(source.get("renamed_columns")).items()],
		"converted": [str(c) for c in _list(source.get("converted_columns"))],
		"dataset_cards": [_render_card(r) for r in _ordered([r for r in ok if r.target is None], DATASET_ORDER)],
		"target_sections": target_sections,
		"plot_folders": folders,
		"not_ok": not_ok,
	}


def _separator(sep: Any) -> str:
	names = {",": "comma", ";": "semicolon", "\t": "tab", "|": "vertical bar", " ": "space", r"\s+": "spaces"}
	return names.get(sep, repr(sep))


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def _environment():
	import jinja2
	return jinja2.Environment(
		loader=jinja2.PackageLoader("datalyzer", "templates"),
		autoescape=jinja2.select_autoescape(["html"]),
		trim_blocks=True, lstrip_blocks=True,
	)


def _font() -> str:
	"""The report font as base64, or "" (system fonts are used) when the file was not installed."""
	try:
		return base64.b64encode((Path(__file__).parent / "templates" / "fonts" / "archivo.woff2").read_bytes()).decode("ascii")
	except OSError:
		return ""


def write_html(results: Results, output_dir: str) -> str:
	"""Render templates/report.html into output_dir/report.html and return its path."""
	os.makedirs(output_dir, exist_ok=True)
	html = _environment().get_template("report.html").render(font=_font(), **build_view(results))
	path = os.path.join(output_dir, "report.html")
	with open(path, "w", encoding="utf-8", errors="replace") as f:
		f.write(html)
	return path


def _json_clean(obj: Any) -> Any:
	"""Second line of defence after Results.to_dict(): NaN/inf -> None, numpy -> python."""
	obj = _scalar(obj)
	if isinstance(obj, dict):
		return {str(_json_clean(k)): _json_clean(v) for k, v in obj.items()}
	if isinstance(obj, (list, tuple, set)):
		return [_json_clean(v) for v in obj]
	if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
		return None
	if isinstance(obj, (str, int, float, bool)) or obj is None:
		return obj
	if hasattr(obj, "tolist"):
		return _json_clean(obj.tolist())
	return str(obj)


def write_json(results: Results, output_dir: str) -> str:
	"""Write the full Results as output_dir/summary.json and return its path."""
	os.makedirs(output_dir, exist_ok=True)
	path = os.path.join(output_dir, "summary.json")
	data = _json_clean(results.to_dict())
	with open(path, "w", encoding="utf-8", errors="replace") as f:
		json.dump(data, f, indent=2, ensure_ascii=False, default=str, allow_nan=False)
	return path


def find_browser() -> Optional[str]:
	"""Path of an installed Chrome, Edge or Chromium, or None.

	SMART_DATALYZER_BROWSER (a path or a command name) is the only one tried when it is set.
	"""
	chosen = os.environ.get(BROWSER_ENV, "").strip().strip('"')
	if chosen:
		return chosen if os.path.isfile(chosen) else shutil.which(chosen)
	for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome",
			"microsoft-edge", "microsoft-edge-stable", "msedge"):
		found = shutil.which(name)
		if found:
			return found
	paths: List[str] = []
	if sys.platform == "win32":
		for var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
			base = os.environ.get(var)
			if base:
				paths += [os.path.join(base, *p) for p in (
					("Google", "Chrome", "Application", "chrome.exe"),
					("Microsoft", "Edge", "Application", "msedge.exe"),
					("Chromium", "Application", "chrome.exe"))]
	elif sys.platform == "darwin":
		for base in ("/Applications", os.path.expanduser("~/Applications")):
			paths += ["{0}/{1}.app/Contents/MacOS/{1}".format(base, app)
				for app in ("Google Chrome", "Microsoft Edge", "Chromium")]
	return next((p for p in paths if os.path.isfile(p)), None)


def write_pdf(html_path: str) -> Optional[str]:
	"""Print the report to a PDF next to it. None without a browser, or when it fails.

	The details are opened in a temporary copy first, so that the PDF holds everything.
	An earlier PDF is only replaced by a complete new one.
	"""
	browser = find_browser()
	if browser is None or not os.path.isfile(html_path):
		return None
	html_path = os.path.abspath(html_path)
	pdf_path = os.path.splitext(html_path)[0] + ".pdf"
	leftovers: List[str] = []
	profile = None
	try:
		profile = tempfile.mkdtemp(prefix="datalyzer-")
		# The copy goes to the report folder: a browser installed as a snap cannot read the temporary folder.
		handle, copy = tempfile.mkstemp(prefix=".report-", suffix=".html", dir=os.path.dirname(html_path))
		printed = os.path.splitext(copy)[0] + ".pdf"
		leftovers += [copy, printed]
		with os.fdopen(handle, "w", encoding="utf-8") as out, open(html_path, encoding="utf-8") as f:
			html = re.sub(r"<details(?! open)", "<details open", f.read())
			# Links to files beside the report would put this computer's folder names in the PDF.
			out.write(re.sub(r'<a href="[^"]*">(.*?)</a>', r"\1", html))
		command = [browser, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
			"--disable-extensions", "--disable-background-networking", "--disable-component-update", "--disable-sync",
			"--user-data-dir=" + profile, "--no-pdf-header-footer",
			"--print-to-pdf-no-header", "--print-to-pdf=" + printed]
		if sys.platform.startswith("linux") and os.geteuid() == 0:
			command.append("--no-sandbox")  # as root, Chrome refuses to start with its sandbox
		subprocess.run(command + [Path(copy).as_uri()], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
			stderr=subprocess.DEVNULL, timeout=PDF_TIMEOUT, check=False)
		if not os.path.isfile(printed) or not os.path.getsize(printed):
			return None
		os.replace(printed, pdf_path)
		return pdf_path
	except (OSError, subprocess.SubprocessError):
		return None
	finally:
		for path in leftovers:
			try:
				os.remove(path)
			except OSError:
				pass  # already moved, or still held by the browser on Windows
		if profile:
			shutil.rmtree(profile, ignore_errors=True)
