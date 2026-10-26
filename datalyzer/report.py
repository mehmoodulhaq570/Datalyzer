"""
HTML / JSON / PDF reports for Smart Datalyzer.

Everything is rendered from a `Results` object so the console, HTML and JSON
outputs always agree:

	write_html(results, output_dir) -> path to report.html
	write_json(results, output_dir) -> path to summary.json
	write_pdf(html_path)           -> path to the PDF, or None when pdfkit / wkhtmltopdf is missing

The functions never print; the console module reports where outputs went.
`build_view(results)` turns Results into plain, pre-formatted view models so the
Jinja template stays simple. Findings and the readiness score are taken from
`results` as-is (the pipeline fills them via advisor.advise).
"""

from __future__ import annotations

import json
import math
import os
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from datalyzer.contracts import (
	Results,
	SEVERITY_CRITICAL,
	SEVERITY_INFO,
	SEVERITY_WARNING,
	STATUS_OK,
)

MAX_TABLE_ROWS = 50

# Catalogue order used to lay out the dataset section; unknown names follow.
DATASET_ORDER = [
	"overview", "missing", "mixed_types", "feature_stats", "categorical_summary",
	"datetime_summary", "text_summary", "scaling", "outliers", "normality",
	"correlation", "categorical_association", "vif", "covariance", "dimensionality",
	"distribution_plots",
]
TARGET_ORDER = [
	"target_summary", "association", "leakage", "feature_importance", "sensitivity",
	"mutual_info",
]

SEVERITY_LABELS = [
	(SEVERITY_CRITICAL, "Critical"),
	(SEVERITY_WARNING, "Warnings"),
	(SEVERITY_INFO, "Information"),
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
		return "—"
	if isinstance(v, bool):
		return "yes" if v else "no"
	if isinstance(v, int):
		return str(v)
	if isinstance(v, float):
		if math.isnan(v):
			return "—"
		if math.isinf(v):
			return "∞" if v > 0 else "-∞"
		if v == int(v) and abs(v) < 1e12:
			return str(int(v))
		if abs(v) >= 1e6 or abs(v) < 1e-3:
			return "{:.3e}".format(v)
		return "{:.4g}".format(v) if abs(v) >= 1 else "{:.4f}".format(v)
	if isinstance(v, (list, tuple)):
		return ", ".join(fmt(x) for x in v)
	if isinstance(v, dict):
		return ", ".join("{}: {}".format(k, fmt(x)) for k, x in v.items())
	return str(v)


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
		caption: Optional[str] = None, formatted: bool = False) -> Dict[str, Any]:
	"""Table view model, capped at MAX_TABLE_ROWS rows."""
	classes = list(row_classes) if row_classes is not None else [""] * len(rows)
	shown = rows[:MAX_TABLE_ROWS]
	cells = shown if formatted else [[fmt(c) for c in r] for r in shown]
	return {
		"caption": caption,
		"headers": headers,
		"rows": [{"cells": c, "cls": cls} for c, cls in zip(cells, classes[:MAX_TABLE_ROWS])],
		"more": max(0, len(rows) - MAX_TABLE_ROWS),
	}


def _plot(p: Any) -> Dict[str, str]:
	src = str(p).replace("\\", "/")
	return {"src": src, "alt": os.path.basename(src)}


def _card(result) -> Dict[str, Any]:
	return {
		"name": result.name,
		"title": result.title or result.name,
		"target": result.target,
		"notes": [str(n) for n in result.notes],
		"plots": [_plot(p) for p in result.plots],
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
		rows.append([fmt(c), fmt(i.get("n_unique")), top or "—"])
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
		rows.append([fmt(c), fmt(i.get("avg_length")), fmt(i.get("max_length")), words or "—"])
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
		rows.append([c, i.get("skew"), i.get("kurtosis"), i.get("shapiro_p"), i.get("dagostino_p"), i.get("ks_p"), verdict])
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
		card["links"].append({"href": str(path).replace("\\", "/"), "text": "Download covariance matrix (CSV)"})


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


def _r_association(d, card):
	rows, classes = [], []
	for c, i in _dict(d.get("columns")).items():
		i = _dict(i)
		p = _num(i.get("p_value"))
		rows.append([c, i.get("test"), i.get("stat"), i.get("p_value"), i.get("effect_size"),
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
				[[c] + [x.get(kk) for kk in keys] for c, x in v.items()], caption=str(k)))
		elif isinstance(v, dict) and v:
			card["tables"].append(_table([str(k), "value"], [[c, x] for c, x in v.items()], caption=str(k)))
		elif isinstance(v, (list, tuple)) and v and all(isinstance(x, dict) for x in v):
			keys = _union_keys(v)
			card["tables"].append(_table([str(x) for x in keys], [[x.get(kk) for kk in keys] for x in v], caption=str(k)))
		else:
			card["kv"].append((str(k), fmt(v)))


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
	return {"message": f.message, "recommendation": f.recommendation, "category": f.category,
		"target": f.target, "columns": list(f.columns)}


# ---------------------------------------------------------------------------
# View model
# ---------------------------------------------------------------------------

def _score_class(score: Optional[int]) -> str:
	if score is None:
		return "none"
	if score >= 80:
		return "good"
	if score >= 50:
		return "fair"
	return "poor"


def build_view(results: Results) -> Dict[str, Any]:
	"""Template-ready dict built only from `results`."""
	schema = results.schema
	source = dict(results.source or {})
	path = str(source.get("path") or "")
	targets = list(schema.target_names)
	target_set = set(targets)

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

	# Source details
	labels = [("path", "Path"), ("file_format", "Format"), ("encoding", "Encoding"), ("sep", "Separator"),
		("sheet", "Sheet"), ("sheets_available", "Sheets available"), ("truncated", "Truncated")]
	label_keys = {k for k, _ in labels}
	source_rows = []
	for key, label in labels:
		val = source.get(key)
		if val not in (None, "", [], {}):
			source_rows.append((label, repr(val) if key == "sep" else fmt(val)))
	for key, val in source.items():
		if key in label_keys or key in ("warnings", "renamed_columns", "converted_columns"):
			continue
		if val not in (None, "", [], {}):
			source_rows.append((str(key), fmt(val)))

	# Analyses
	ok = [r for r in results.analyses if r.status == STATUS_OK]
	dataset_cards = [_render_card(r) for r in _ordered([r for r in ok if r.target is None], DATASET_ORDER)]
	all_targets = list(targets)
	for r in results.analyses:
		if r.target is not None and r.target not in all_targets:
			all_targets.append(r.target)
	target_sections = []
	for t in all_targets:
		target_sections.append({
			"name": t,
			"info": next((ti for ti in target_infos if ti["name"] == t), None),
			"cards": [_render_card(r) for r in _ordered([r for r in ok if r.target == t], TARGET_ORDER)],
		})
	not_ok = [{
		"title": r.title or r.name, "name": r.name, "target": r.target or "—",
		"status": r.status, "reason": r.reason or "—",
	} for r in results.analyses if r.status != STATUS_OK]

	score = results.readiness_score
	return {
		"file_name": os.path.basename(path.replace("\\", "/")) or "dataset",
		"path": path,
		"timestamp": results.timestamp,
		"runtime": "{:.1f}s".format(results.runtime_seconds) if results.runtime_seconds else None,
		"n_rows": fmt(schema.n_rows),
		"n_cols": fmt(schema.n_cols),
		"score": score,
		"score_class": _score_class(score),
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
		"dataset_cards": dataset_cards,
		"target_sections": target_sections,
		"not_ok": not_ok,
	}


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def _environment():
	import jinja2
	return jinja2.Environment(
		loader=jinja2.PackageLoader("datalyzer", "templates"),
		autoescape=jinja2.select_autoescape(["html"]),
	)


def write_html(results: Results, output_dir: str) -> str:
	"""Render templates/report.html into output_dir/report.html and return its path."""
	os.makedirs(output_dir, exist_ok=True)
	html = _environment().get_template("report.html").render(**build_view(results))
	path = os.path.join(output_dir, "report.html")
	with open(path, "w", encoding="utf-8") as f:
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
	with open(path, "w", encoding="utf-8") as f:
		json.dump(data, f, indent=2, ensure_ascii=False, default=str, allow_nan=False)
	return path


def write_pdf(html_path: str) -> Optional[str]:
	"""Convert the HTML report to a PDF next to it; None when pdfkit or wkhtmltopdf is unavailable."""
	try:
		import pdfkit
	except ImportError:
		return None
	pdf_path = os.path.splitext(html_path)[0] + ".pdf"
	try:
		pdfkit.from_file(html_path, pdf_path, options={"enable-local-file-access": "", "quiet": ""})
	except (OSError, RuntimeError, ValueError):
		# pdfkit raises OSError when wkhtmltopdf is missing, IOError/RuntimeError when conversion fails.
		return None
	return pdf_path if os.path.exists(pdf_path) else None
