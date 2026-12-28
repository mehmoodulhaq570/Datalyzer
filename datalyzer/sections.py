"""
The parts of report.html above the details: one section per target, what to
fix, a chart for every column, and the correlation picture.

Everything is read from Results and from story.build_story. The headlines and
the scores are printed as story.py words them. This module only picks which
chart to show and writes the captions that belong to a chart.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from datalyzer import charts
from datalyzer.charts import count, numbers, percent
from datalyzer.contracts import SEVERITY_CRITICAL, SEVERITY_WARNING, ColumnRole, Results
from datalyzer.story import fmt_number

MAX_CLASSES = 5
MAX_RANKS = 8
MAX_FIXES = 6
MAX_COLUMNS = 60
MAX_NAMES = 8

NUMBER_WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
	"October", "November", "December"]
ROLE_NAMES = {
	ColumnRole.NUMERIC: ("number", "numbers"), ColumnRole.CATEGORICAL: ("category", "categories"),
	ColumnRole.BOOLEAN: ("yes or no", "yes or no"), ColumnRole.DATETIME: ("date", "dates"),
	ColumnRole.ID: ("ID", "IDs"), ColumnRole.TEXT: ("text", "texts"),
	ColumnRole.CONSTANT: ("single value", "single value"), ColumnRole.EMPTY: ("empty", "empty"),
}
YES_NO = {"yes", "no", "true", "false", "0", "1", "y", "n", "t", "f", "0.0", "1.0"}


def words(n: int) -> str:
	return NUMBER_WORDS[n] if 0 <= n < len(NUMBER_WORDS) else "{:,}".format(n)


def listing(names: Sequence[Any], limit: int = MAX_NAMES) -> str:
	"""a, b and c. Long lists end with a count."""
	names = [str(n) for n in names]
	shown = names if len(names) <= limit + 1 else names[:limit] + ["{} more".format(len(names) - limit)]
	return shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1] if shown else ""


def nice_date(text: Any) -> str:
	"""2026-12-28 -> 28 December 2026. Anything else is returned as it is."""
	m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", str(text or ""))
	if not m or not 1 <= int(m.group(2)) <= 12:
		return str(text or "")
	return "{} {} {}".format(int(m.group(3)), MONTHS[int(m.group(2)) - 1], int(m.group(1)))


# ---------------------------------------------------------------------------
# One target
# ---------------------------------------------------------------------------

def target_section(results: Results, story: Dict[str, Any]) -> Dict[str, Any]:
	name = story["name"]
	r = results.ok("target_by_column", name)
	by = r.data if r is not None else {}
	predictable = story["verdict"] in ("yes", "weak")
	matters = story["matters"] if predictable else []
	drawn = [(m, _groups(by, m)) for m in matters]
	drawn = [(m, g) for m, g in drawn if g]
	lead, small = (drawn[0], drawn[1:3]) if drawn else (None, [])

	picture = None
	if lead:
		picture = _dots_by_column(name, by, lead) if by.get("kind") == "classes" else _spread_by_column(name, by, lead)
	if picture is None:
		picture = _target_alone(results, story, by)
	detail, short = story["detail"], story["short"]
	bold = short if short and detail.lower().startswith(short.lower()) else ""
	return {
		"name": name,
		"headline": charts.soft(story["headline"]),
		"long": _is_long(story["headline"]),
		"detail_bold": detail[:len(bold)], "detail": detail[len(bold):],
		"meter": story["meter"],
		"meter_label": "{:.0f}% of the way from {} to {}".format(
			story["meter"]["value"] * 100, story["meter"]["left"], story["meter"]["right"]) if story["meter"] else "",
		"picture": picture,
		"ranks": _ranks(matters),
		"more_ranks": max(0, len(matters) - MAX_RANKS),
		"unit": story["unit"],
		"charts": _small_charts(name, by, small),
		"others": _others(story),
	}


def _is_long(headline: str) -> bool:
	return len(headline) > 80 or max((len(w) for w in re.split(r"[\s_\-./:]+", headline)), default=0) > 17


def _groups(by: Dict[str, Any], matter: Dict[str, Any]) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
	"""The column of a group of near-copies that has data, with its groups."""
	cols = by.get("columns") or {}
	for col in [matter["name"]] + list(matter["members"]):
		groups = [g for g in (cols.get(col) or {}).get("groups") or [] if g.get("n")]
		if by.get("kind") == "number":
			groups = [g for g in groups if all(_finite(g.get(k)) for k in ("q1", "median", "q3"))]
		if groups:
			return col, groups
	return None


def _finite(v: Any) -> bool:
	try:
		return math.isfinite(float(v))
	except (TypeError, ValueError):
		return False


def _legend(name: str, classes: Sequence[str], focus: Optional[str]) -> List[Dict[str, Any]]:
	"""Colour and text per class. Binary: the focus class is yellow."""
	if focus is not None and focus in classes and len(classes) == 2:
		k = list(classes).index(focus)
		return [{"k": 0, "text": "{} is {}".format(name, focus)}, {"k": 1, "text": "{} is {}".format(name, classes[1 - k])}]
	return [{"k": i, "text": c} for i, c in enumerate(classes)]


def _ordered_counts(counts: Sequence[int], classes: Sequence[str], focus: Optional[str]) -> List[int]:
	"""Class counts with the focus class first, so that class 0 is always the yellow one."""
	counts = [int(c) for c in counts]
	return counts[::-1] if focus is not None and len(classes) == 2 and list(classes).index(focus) == 1 else counts


def _dot_words(per_dot: int) -> str:
	return "Each dot is one row" if per_dot == 1 else "Each dot is about {:,} rows".format(per_dot)


def _binary_focus(by: Dict[str, Any]) -> Tuple[List[str], Optional[str]]:
	classes = [str(c) for c in by.get("classes") or []]
	focus = by.get("focus")
	focus = str(focus) if focus is not None and str(focus) in classes and len(classes) == 2 else None
	return classes, focus


def _dots_by_column(name: str, by: Dict[str, Any], lead) -> Dict[str, Any]:
	_, (col, groups) = lead
	classes, focus = _binary_focus(by)
	items, said = [], []
	for g in groups:
		counts, n = _ordered_counts(g["counts"], classes, focus), int(g["n"])
		if focus is not None:
			share = percent(counts[0] / n)
			item = {"big": share, "of": "of {:,}".format(n),
				"tip": "{}: {} is {} in {:,} of {}".format(g["label"], name, focus, counts[0], count(n))}
			said.append("{} of {} rows".format(share, g["label"]))
		else:
			k = max(range(len(counts)), key=lambda i: counts[i])
			share = percent(counts[k] / n)
			item = {"big": share, "of": "{}, of {:,}".format(classes[k], n),
				"tip": "{}: {}".format(g["label"], ", ".join("{:,} {}".format(c, x) for c, x in zip(counts, classes) if c))}
			said.append("{} {} for {}".format(share, classes[k], g["label"]))
		items.append(dict(item, label=g["label"], n=n, counts=counts))
	label = "{} is {} for {}".format(name, focus, ", ".join(said)) if focus is not None else \
		"Most common {}: {}".format(name, ", ".join(said))
	return {
		"kind": "dots", "html": charts.dots(items, range(len(classes)), label),
		"lead": _dot_words(charts.rows_per_dot(sum(i["n"] for i in items))) + ", grouped by", "column": charts.soft(col),
		"legend": _legend(name, classes, focus),
	}


def _spread_by_column(name: str, by: Dict[str, Any], lead) -> Dict[str, Any]:
	_, (col, groups) = lead
	overall = by.get("overall") if _finite(by.get("overall")) else None
	label = "Middle value of {} per group of {}: {}".format(name, col, ", ".join(
		"{} for {}".format(t, g["label"]) for t, g in zip(numbers([g["median"] for g in groups]), groups)))
	legend = [{"cls": "mid", "text": "Middle half of the rows"}, {"cls": "med", "text": "Middle value, with half of the rows on each side"}]
	if overall is not None:
		legend.append({"cls": "all", "text": "Middle value of the whole file, {}".format(fmt_number(overall))})
	return {"kind": "spread", "html": charts.spread(groups, overall, label), "lead": "{}, grouped by".format(name), "column": charts.soft(col),
		"legend": legend}


def _target_alone(results: Results, story: Dict[str, Any], by: Dict[str, Any]) -> Optional[Dict[str, Any]]:
	"""The target on its own: no column explains it, so none is used to group the rows."""
	name = story["name"]
	summary = results.ok("target_summary", name)
	counts = (summary.data.get("class_counts") if summary is not None else None) or {}
	counts = {str(k): int(v) for k, v in counts.items() if v}
	if counts:
		classes, focus = _binary_focus(by)
		if set(classes) != set(counts):
			classes = sorted(counts, key=lambda c: -counts[c])
			if len(classes) == 2:
				classes.reverse()  # the smaller class is yellow
			if len(classes) > MAX_CLASSES:
				counts["Other"] = sum(counts[c] for c in classes[MAX_CLASSES - 1:])
				classes = classes[:MAX_CLASSES - 1] + ["Other"]
		if focus is not None:
			classes = [focus] + [c for c in classes if c != focus]
		total = sum(counts[c] for c in classes)
		items = [{"label": c, "n": counts[c], "counts": [counts[c] if i == k else 0 for i in range(len(classes))],
			"big": percent(counts[c] / total), "of": count(counts[c]),
			"tip": "{} is {} in {:,} of {}".format(name, c, counts[c], count(total))} for k, c in enumerate(classes)]
		label = "{}: {}".format(name, ", ".join("{} {}".format(i["label"], i["big"]) for i in items))
		return {"kind": "dots", "html": charts.dots(items, range(len(classes)), label),
			"lead": _dot_words(charts.rows_per_dot(total)) + ", grouped by its value of", "column": charts.soft(name), "legend": []}
	drawn = results.ok("column_charts")
	chart = ((drawn.data.get("columns") if drawn is not None else None) or {}).get(name)
	html = charts.column_chart(name, chart) if chart else ""
	if html:
		return {"kind": "alone", "html": html, "lead": "Bars count rows for each value of", "column": charts.soft(name), "legend": []}
	return None


def _small_charts(name: str, by: Dict[str, Any], drawn) -> List[Dict[str, Any]]:
	out = []
	if by.get("kind") == "classes":
		classes, focus = _binary_focus(by)
		shares = [_ordered_counts(g["counts"], classes, focus)[0] / g["n"] for _, (_, groups) in drawn for g in groups]
		top = max(shares, default=0)
		for _, (col, groups) in drawn:
			if focus is None:
				label = "{} per group of {}: {}".format(name, col, "; ".join(
					"{}: {}".format(g["label"], _biggest(classes, g)) for g in groups))
				out.append({"name": charts.soft(col), "text": "Share of each {}".format(name), "html": charts.stacked_bars(groups, classes, label)})
				continue
			items = []
			for g in groups:
				k = _ordered_counts(g["counts"], classes, focus)[0]
				items.append({"label": g["label"], "value": k / g["n"], "text": percent(k / g["n"]),
					"tip": "{}: {} is {} in {:,} of {}".format(g["label"], name, focus, k, count(g["n"]))})
			label = "{} is {} for {}".format(name, focus, ", ".join("{} of {}".format(i["text"], i["label"]) for i in items))
			out.append({"name": charts.soft(col), "text": "Share of rows where {} is {}".format(name, focus), "html": charts.value_bars(items, top, label)})
		return out
	for _, (col, groups) in drawn:
		medians = [float(g["median"]) for g in groups]
		label = "Middle value of {} per group of {}: {}".format(name, col, ", ".join(
			"{} for {}".format(t, g["label"]) for t, g in zip(numbers(medians), groups)))
		if min(medians) >= 0 and max(medians) - min(medians) >= 0.15 * max(medians) > 0:
			items = [{"label": g["label"], "value": m, "text": t, "tip": "{}: middle value {}, {}".format(g["label"], full, count(g["n"]))}
				for g, m, t, full in zip(groups, medians, numbers(medians, compact=True), numbers(medians))]
			out.append({"name": charts.soft(col), "text": "Middle value of {}".format(name), "html": charts.value_bars(items, max(medians), label)})
		else:  # bars from zero would all look the same, or point the wrong way
			out.append({"name": charts.soft(col), "text": "Middle value and middle half of {}".format(name),
				"html": charts.spread(groups, None, label, small=True)})
	return out


def _biggest(classes: Sequence[str], g: Dict[str, Any]) -> str:
	k = max(range(len(classes)), key=lambda i: g["counts"][i])
	return "{} {}".format(percent(g["counts"][k] / g["n"]), classes[k])


def _ranks(matters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	top = max((m["points"] for m in matters), default=0) or 1
	long = any(len(m["name"]) > 20 for m in matters[:MAX_RANKS])  # for all or none: the bars must share one scale
	out = []
	for m in matters[:MAX_RANKS]:
		copies = [c for c in m["members"] if c != m["name"]]
		out.append({
			"name": charts.soft(m["name"]), "width": "{:.2f}".format(max(0.0, m["points"]) / top * 100), "points": "{:.1f}".format(m["points"]),
			"also": "and {} that {} the same".format(count(len(copies), "column"), "measures" if len(copies) == 1 else "measure") if copies else "",
			"copies": ", ".join(copies), "long": long,
		})
	return out


def _others(story: Dict[str, Any]) -> List[Dict[str, Any]]:
	"""Lines on the columns that are not in the ranking."""
	out = []
	if story["excluded"]:
		out.append({"label": "Left out of the test, gives away the answer", "text": charts.soft(listing(story["excluded"]))})
	if story["repeats"]:
		same: Dict[Any, List[str]] = {}
		for r in story["repeats"]:
			same.setdefault(r["of"], []).append(r["name"])
		lines = ["{} {} nothing beyond {}".format(listing(names, 4), "adds" if len(names) == 1 else "add", of or "other columns")
			for of, names in same.items()]
		extra = ["{} more".format(len(lines) - 4)] if len(lines) > 4 else []
		out.append({"label": "Already covered by another column", "text": charts.soft(", ".join(lines[:4] + extra))})
	if story["no_link"]:
		out.append({"label": "Columns in the test" if story["verdict"] == "unsure" else "No clear link", "text": charts.soft(listing(story["no_link"]))})
	return out


# ---------------------------------------------------------------------------
# No target
# ---------------------------------------------------------------------------

def plain_section(results: Results, story: Dict[str, Any]) -> Dict[str, Any]:
	schema = results.schema
	roles: Dict[ColumnRole, int] = {}
	for info in schema.columns.values():
		roles[ColumnRole(info.role)] = roles.get(ColumnRole(info.role), 0) + 1
	facts = []
	if roles:
		facts.append(("Types of column", ", ".join("{} {}".format(roles[r], ROLE_NAMES[r][roles[r] != 1]) for r in ColumnRole if r in roles)))
		gaps = sorted((i for i in schema.columns.values() if (i.missing_pct or 0) > 0), key=lambda i: -i.missing_pct)
		share = sum(i.missing_pct for i in gaps) / 100 / len(schema.columns)
		facts.append(("Missing values", "{} of all values, most of them in {} ({})".format(
			percent(share), gaps[0].name, percent(gaps[0].missing_pct / 100)) if gaps else "None"))
	overview = results.ok("overview")
	if overview is not None and overview.data.get("duplicate_rows") is not None:
		n = int(overview.data["duplicate_rows"])
		facts.append(("Rows that appear twice", "{:,}".format(n) if n else "None"))
	name = story["file"]
	return {"headline": charts.soft(story["headline"]), "long": _is_long(story["headline"]), "facts": facts,
		"command": "smart-datalyzer {}".format('"{}"'.format(name) if re.search(r"\s", name) else name)}


# ---------------------------------------------------------------------------
# What to fix
# ---------------------------------------------------------------------------

def fixes_section(results: Results, story: Dict[str, Any]) -> Dict[str, Any]:
	items: List[Dict[str, Any]] = []
	for f in story["fixes"]:
		same = next((i for i in items if (i["title"], i["text"]) == (f["title"], f["text"])), None)
		if same is None:
			items.append(dict(f, targets=[f["target"]] if f["target"] else []))
		elif f["target"] and f["target"] not in same["targets"]:
			same["targets"].append(f["target"])
	for i in items:
		i["for"] = "For {}".format(listing(i["targets"])) if i["targets"] and len(story["targets"]) > 1 else ""
		i["html"] = charts.soft(i["title"])
	cols = [i["columns"][0] for i in items if len(i["columns"]) == 1]
	noun = "column" if len(cols) == len(items) == len(set(cols)) else "thing"
	untitled = sum(1 for f in results.findings if not f.title and f.severity in (SEVERITY_WARNING, SEVERITY_CRITICAL))
	return {
		"title": "What to fix first" if not story["targets"] else "Fix {} {}{} before you train a model".format(words(len(items)), noun, "" if len(items) == 1 else "s"),
		"first": items[:MAX_FIXES], "rest": items[MAX_FIXES:],
		"calm": "Nothing needs fixing before you train a model." if not untitled else
			"{} listed under All findings.".format("1 warning is" if untitled == 1 else "{} warnings are".format(untitled)),
	}


def column_tags(results: Results) -> Dict[str, Tuple[str, str]]:
	"""Column -> (short tag, full title) for the columns that have something to fix."""
	tags: Dict[str, Tuple[str, str]] = {}
	for f in results.findings:
		if not f.title or f.severity not in (SEVERITY_WARNING, SEVERITY_CRITICAL):
			continue
		named = [c for c in f.columns if re.search(r"(?<!\w)" + re.escape(str(c)) + r"(?!\w)", f.title)]
		for c in named or f.columns:
			info = results.schema.columns.get(c)
			missing = info.missing_pct if info is not None else 0
			if re.match(r"(remove|drop)\b", f.title, re.I):
				text = "Remove"
			elif f.category == "leakage":
				text = "Check"
			elif f.category in ("missing", "target_missing") and missing:
				text = "{} missing".format(_missing(missing))
			else:
				text = {"outliers": "Outliers", "mixed_types": "Mixed values", "rare_classes": "Rare values",
					"imbalance": "Uneven", "skew": "Skewed", "scaling": "Wide range"}.get(f.category, "To fix")
			tags.setdefault(str(c), (text, f.title))
	return tags


def _missing(pct: float) -> str:
	if pct < 0.05:
		return "under 0.1%"
	return "over 99.9%" if 99.95 <= pct < 100 else "{:.1f}%".format(pct).replace(".0%", "%")


# ---------------------------------------------------------------------------
# Every column
# ---------------------------------------------------------------------------

def columns_section(results: Results, story: Dict[str, Any]) -> Optional[Dict[str, Any]]:
	r = results.ok("column_charts")
	data = (r.data.get("columns") if r is not None else None) or {}
	schema = results.schema
	drawn = {c: charts.column_chart(c, data[c]) for c in schema.columns if c in data}
	names = [c for c in drawn if drawn[c]]
	if not names:
		return None
	tags, targets = column_tags(results), list(schema.target_names)
	matters = [m["name"] for t in story["targets"] for m in t["matters"]]
	first = list(dict.fromkeys(targets + matters + [c for c in names if c in tags]))
	rank = {c: i for i, c in enumerate(first)}
	names.sort(key=lambda c: rank.get(c, len(rank)))  # stable: the others stay in file order
	dates = results.ok("datetime_summary")
	spans = (dates.data.get("columns") if dates is not None else None) or {}
	cards = []
	for c in names[:MAX_COLUMNS]:
		tag, title = tags.get(c, ("", ""))
		cards.append({"name": charts.soft(c), "type": _type_name(schema.role(c), data[c]) + (", to predict" if c in targets else ""),
			"tag": tag, "tag_title": title, "chart": drawn[c],
			"facts": _facts(data[c], schema.columns[c].missing_pct, spans.get(c) or {})})
	total = len(schema.columns) + len(schema.ignored)
	return {"title": {1: "The only column", 2: "Both columns"}.get(total, "All {} columns".format(words(total))),
		"cards": cards, "text": _not_drawn(results, names), "notes": [str(n) for n in r.notes] if r is not None else []}


def _type_name(role: Any, chart: Dict[str, Any]) -> str:
	role = ColumnRole(role)
	if role == ColumnRole.BOOLEAN:
		labels = {str(x).strip().lower() for x in chart.get("labels") or []}
		return "Yes or no" if labels <= YES_NO else "Two values"
	return ROLE_NAMES[role][0].capitalize()


def _facts(c: Dict[str, Any], missing: float, span: Dict[str, Any]) -> str:
	gap = ", {} missing".format(_missing(missing)) if missing else ""
	if c["kind"] == "histogram":
		lo, hi = c.get("min"), c.get("max")
		if not (_finite(lo) and _finite(hi)):
			lo, hi = c["edges"][0], c["edges"][-1]
		has_median = _finite(c.get("median"))
		texts = numbers([lo, hi] + ([c["median"]] if has_median else []))
		out = "{} to {}".format(*texts[:2]) + (", median {}".format(texts[2]) if has_median else "") + gap
		if c.get("outliers"):
			out += ". " + count(c["outliers"], "outlier")
		return out + (". Stretched scale" if c.get("scale") == "log" else "")
	if c["kind"] == "dates":
		return "{} to {}".format(nice_date(span.get("min") or c["labels"][0]), nice_date(span.get("max") or c["labels"][-1])) + gap
	total = sum(c["counts"]) + int(c.get("other") or 0)
	if len(c["labels"]) == 2 and not c.get("other") and total:
		return ", ".join("{} {}".format(percent(n / total), t) for t, n in zip(c["labels"], c["counts"])) + gap
	return count(c.get("n_unique") or len(c["labels"]), "different value") + gap


def _not_drawn(results: Results, drawn: List[str]) -> List[str]:
	"""Sentences that account for every column without a chart."""
	schema, out = results.schema, []
	why = [
		(ColumnRole.ID, "because {} different in nearly every row", "it is", "they are"),
		(ColumnRole.TEXT, "because {} free text", "it is", "they are"),
		(ColumnRole.CONSTANT, "because {} the same value in every row", "it has", "they have"),
		(ColumnRole.EMPTY, "because {} almost empty", "it is", "they are"),
	]
	left = [c for c in schema.columns if c not in drawn]
	for role, reason, one, many in why:
		names = [c for c in left if schema.role(c) == role]
		if names:
			single = len(names) == 1
			out.append("{} {} not drawn or used, {}.".format(listing(names, 4), "is" if single else "are", reason.format(one if single else many)))
	other = [c for c in left if schema.role(c) not in [w[0] for w in why]]
	if other:
		out.append("{} {} no chart.".format(listing(other, 4), "has" if len(other) == 1 else "have"))
	if schema.ignored:
		out.append("{} {} ignored, as you asked.".format(listing(schema.ignored, 4), "was" if len(schema.ignored) == 1 else "were"))
	if len(drawn) > MAX_COLUMNS:
		out.append("Only {} of the {} charts are shown, starting with the columns that matter or need a fix. "
			"The rest are in summary.json, under column_charts.".format(MAX_COLUMNS, len(drawn)))
	return out


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

def correlation_section(results: Results, story: Dict[str, Any]) -> Optional[Dict[str, Any]]:
	r = results.ok("correlation")
	matrix = (r.data.get("matrix") if r is not None else None) or {}
	cols, values = [str(c) for c in matrix.get("columns") or []], matrix.get("values") or []
	pairs = [(values[i][j], j, i) for i in range(len(cols)) for j in range(i) if _finite(values[i][j])]
	if len(cols) < 2 or not pairs:
		return None
	v, a, b = max(pairs, key=lambda p: abs(p[0]))
	first, second = cols[a], cols[b]
	repeats = {(x["name"], x["of"]) for t in story["targets"] for x in t["repeats"]}
	tagged = column_tags(results)
	# "b repeats a", unless the advice says that a is the one to remove
	if (first, second) in repeats or ((second, first) not in repeats and first in tagged and second not in tagged):
		first, second = second, first
	if v >= 0.95:
		title = "{} repeats {}".format(second, first)
	elif v >= 0.85:
		title = "{} mostly repeats {}".format(second, first)
	elif v >= 0.5:
		title = "{} and {} tend to rise together".format(second, first)
	elif v <= -0.5:
		title = "{} {} as {} rises".format(second, "falls" if v <= -0.8 else "tends to fall", first)
	else:
		title = "No two number columns are strongly related"
	numeric = len(results.schema.columns_with_role(ColumnRole.NUMERIC, ColumnRole.BOOLEAN, include_targets=True))
	return {"title": charts.soft(title), "long": _is_long(title), "html": charts.heatmap(cols, values), "wide": len(cols) > 8,
		"more": "The {} most related columns are shown.".format(len(cols)) if numeric > len(cols) >= 12 else ""}


# ---------------------------------------------------------------------------
# How the test was done
# ---------------------------------------------------------------------------

def method_text(results: Results, story: Dict[str, Any]) -> List[str]:
	"""Paragraphs: the test, how to read what matters, and what to keep in mind."""
	r = results.ok("prediction", story["name"])
	if r is None:
		return [story["detail"]]
	d = r.data
	model = str(d.get("model") or "random forest")
	folds, rows = d.get("folds"), d.get("rows_used")
	test = "{} {} was trained and tested".format("An" if model[0].lower() in "aeiou" else "A", model)
	if folds:
		test += " {} times on different rows".format(words(int(folds)))
	test += ", using {}.".format(count(rows)) if rows else "."
	if _finite(d.get("score_std")):
		std = float(d["score_std"])
		if d.get("metric") == "mae":
			test += " The error varied by about {} between the tests.".format(fmt_number(std))
		elif std * 100 >= 0.5:
			test += " The result varied by about {} between the tests.".format(count(int(std * 100 + 0.5), "point"))
		else:
			test += " The result varied by less than 1 point between the tests."
	drop = []
	if story["matters"]:
		drop.append("To see what matters, the values of a column are scrambled on the test rows. "
			"The more the result drops, the more the model needs that column.")
	for m in story["matters"]:
		copies = [c for c in m["members"] if c != m["name"]]
		if copies:
			drop.append("{} was tested together with {}, because they measure the same.".format(m["name"], listing(copies)))
	return [p for p in (test, " ".join(drop), " ".join(list(story["caveats"]) + [str(n) for n in r.notes])) if p]
