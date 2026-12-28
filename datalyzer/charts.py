"""
Charts for report.html, drawn as plain HTML, CSS and SVG.

Nothing here needs a script or an image file. Each function takes the chart
data that the analyses worked out (see the catalogue in contracts.py) and
returns a markupsafe.Markup string. Text from the data only enters through
Markup.format, which escapes it, also inside attributes.

Bars are HTML elements sized in percent, so labels keep their size on a phone.
Only the dots are SVG. Class names are defined in templates/report.css.
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from markupsafe import Markup, escape

from datalyzer.story import fmt_number

MAX_DOTS = 1600
WIDTH = 1152         # width the dot picture is laid out for, in px
MAX_DOT = 26.0      # largest distance between two dots, in px
PANEL_WIDTH = 300    # narrowest width of a small chart, in px
MAX_BAR_ROWS = 5     # rows of a horizontal bar chart in the column grid

LIGHT = {"pos": "#2138c9", "neg": "#d8402f", "zero": "#dfe1e8"}
DARK = {"pos": "#7f92ff", "neg": "#ff7a68", "zero": "#33384a"}
INKS = ("#000000", "#ffffff")  # one of the two always reaches 4.5:1


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def soft(text: Any) -> Markup:
	"""Escaped text that may wrap after _ - / and :, for long column names."""
	return Markup("<wbr>").join(escape(p) for p in re.split(r"(?<=[_\-/:])(?=\w)", str(text)))


def percent(share: float) -> str:
	"""Short percentage. Never shows a real share as exactly 0% or 100%."""
	p = float(share) * 100
	if 0 < p < 0.5:
		return "<1%"
	if 99.5 <= p < 100:
		return ">99%"
	return "{:.0f}%".format(math.floor(p + 0.5))


def count(n: Any, noun: str = "row") -> str:
	return "{:,} {}{}".format(int(n), noun, "" if int(n) == 1 else "s")


def text_width(text: str) -> float:
	"""Rough width in px at 13px type; used to decide which layout fits."""
	total = 0.0
	for ch in text:
		if unicodedata.east_asian_width(ch) in "WF":
			total += 13
		elif ch.isupper() or ch.isdigit():
			total += 7.9
		elif ch in " .,:;'|ilj-":
			total += 4.2
		else:
			total += 7
	return total


def numbers(values: Sequence[float], compact: bool = False) -> List[str]:
	"""Format numbers that are read together: different values never look the same."""
	vals = [float(v) for v in values]
	if vals and all(v == int(v) and 1500 <= v <= 2200 for v in vals if math.isfinite(v)):
		return [str(int(v)) if math.isfinite(v) else "-" for v in vals]  # years carry no comma
	texts = [_compact(v) if compact else fmt_number(v) for v in vals]
	distinct = len(set(vals))
	if len(set(texts)) == distinct:
		return texts
	for decimals in range(0, 7):
		texts = ["{:,.{}f}".format(v, decimals) for v in vals]
		if len(set(texts)) == distinct:
			break
	return texts


def _compact(v: float) -> str:
	a = abs(v)
	for size, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e4, "K")):
		if a >= size:
			f = v / (1e3 if unit == "K" else size)
			return "{:.1f}".format(f).replace(".0", "") + unit if abs(f) < 10 else "{:,.0f}{}".format(f, unit)
	return fmt_number(v)


def _fits(labels: Sequence[str], width: float) -> bool:
	"""True when nearly every label fits under its bar and shortened ones can still be told apart."""
	if not labels:
		return True
	room = width / len(labels) - 4
	long = [t for t in labels if text_width(t) > room]
	if not long:
		return True
	return room >= 50 and len(long) * 4 <= len(labels) and len({t[:5] for t in labels}) == len(labels)


def _tell_apart(labels: Sequence[str]) -> List[str]:
	"""Long labels that start alike lose the shared start, because the end is cut off on screen."""
	same = os.path.commonprefix(list(labels))
	cut = same.rfind(" ") + 1 or len(same)
	return ["\u2026" + t[cut:] for t in labels] if len(labels) > 1 and cut >= 8 else list(labels)


def _div(cls: str, body: Any, label: str = "") -> Markup:
	if label:
		return Markup('<div class="{}" role="img" aria-label="{}">{}</div>').format(cls, label, body)
	return Markup('<div class="{}">{}</div>').format(cls, body)


def _join(parts) -> Markup:
	return Markup("").join(parts)


# ---------------------------------------------------------------------------
# The big picture: dots
# ---------------------------------------------------------------------------

def rows_per_dot(total: int) -> int:
	"""1 up to MAX_DOTS rows, then a round number that keeps the picture under MAX_DOTS dots."""
	if total <= MAX_DOTS:
		return 1
	need = total / MAX_DOTS
	size = 1
	while True:
		for step in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8):
			n = step * size
			if n >= need and n == int(n):
				return int(n)
		size *= 10


def dot_counts(counts: Sequence[int], per_dot: int) -> List[int]:
	"""Dots per class, adding up to the dots of the group (largest remainders get the spare ones)."""
	total = sum(counts)
	if per_dot == 1 or not total:
		return [int(c) for c in counts]
	dots = max(1, int(total / per_dot + 0.5))
	exact = [c * dots / total for c in counts]
	out = [int(e) for e in exact]
	for i in sorted(range(len(counts)), key=lambda i: out[i] - exact[i])[:dots - sum(out)]:
		out[i] += 1
	return out


def dot_layout(dots: Sequence[int]) -> Dict[str, Any]:
	"""Rows of dots, size of a dot and width of each group, for a picture WIDTH px wide."""
	gap = 44 if len(dots) <= 4 else 24
	least = 104 if len(dots) <= 6 else 96  # room for the text above a small group
	room = WIDTH - gap * (len(dots) - 1)
	best: Optional[Tuple[float, int, float, List[int]]] = None
	for rows in range(3, 27):
		cols = [max(1, math.ceil(n / rows)) for n in dots]
		narrow: set = set()
		while True:  # groups narrower than their text get a fixed width, the rest share what is left
			wide = [i for i in range(len(cols)) if i not in narrow]
			size = (room - least * len(narrow)) / sum(cols[i] for i in wide) if wide else MAX_DOT
			more = {i for i in wide if cols[i] * size < least}
			if not more:
				break
			narrow |= more
		size = min(MAX_DOT, size)
		if narrow:
			size = min(size, least / max(cols[i] for i in narrow))
		used = sum(max(least, c * size) for c in cols)
		cost = abs(rows * size - 225) / 225 + 1.5 * (1 - used / room)
		if best is None or cost < best[0]:
			best = (cost, rows, size, cols)
	_, rows, size, cols = best  # type: ignore[misc]
	widths = [max(least, c * size) for c in cols]
	return {"rows": rows, "size": size, "cols": cols, "gap": gap / WIDTH * 100,
		"groups": [w / WIDTH * 100 for w in widths],
		"svgs": [c * size / w * 100 for c, w in zip(cols, widths)]}


def _dot_svg(counts: Sequence[int], order: Sequence[int], n_line: int, down: bool, cls: str, width: float) -> Markup:
	"""One dot per unit square, filled class by class: down the columns or along the rows."""
	total = sum(counts)
	lines = max(1, math.ceil(total / n_line))
	paths, start = [], 0
	for k in order:
		end, d, i = start + counts[k], [], start
		while i < end:
			line, pos = divmod(i, n_line)
			run = min(end - i, n_line - pos)
			x, y = (line, pos) if down else (pos, line)
			d.append("M{}.5 {}.5h0".format(x, y) + ("m0 1h0" if down else "m1 0h0") * (run - 1))
			i += run
		start = end
		if d:
			paths.append(Markup('<path class="k{}" d="{}"/>').format(k, "".join(d)))
	w, h = (lines, n_line) if down else (n_line, lines)
	return Markup('<svg class="{}" viewBox="0 0 {} {}" style="width:{:.3f}%" aria-hidden="true">{}</svg>').format(
		cls, w, h, width, _join(paths))


def dots(groups: Sequence[Dict[str, Any]], order: Sequence[int], label: str) -> Markup:
	"""Groups of dots, side by side on a wide screen and stacked on a phone.

	groups: [{"label", "n", "counts", "big", "of", "tip"}]; order: which class is drawn first.
	"""
	per_dot = rows_per_dot(sum(g["n"] for g in groups))
	counts = [dot_counts(g["counts"], per_dot) for g in groups]
	lay = dot_layout([sum(c) for c in counts])
	total = sum(sum(c) for c in counts)
	across = 46 if total > 700 else 32 if total > 250 else 22
	out = []
	for i, g in enumerate(groups):
		out.append(Markup('<div class="g" style="width:{:.3f}%" title="{}"><p class="gl"><span class="nm">{}</span> '
			'<span class="big">{}</span> <span class="of">{}</span></p>{}{}</div>').format(
			lay["groups"][i], g["tip"], soft(g["label"]), g["big"], g["of"],
			_dot_svg(counts[i], order, lay["rows"], True, "dw", lay["svgs"][i]),
			_dot_svg(counts[i], order, across, False, "dn", 100)))
	return Markup('<div class="dots{}" style="column-gap:{:.3f}%" role="img" aria-label="{}">{}</div>').format(
		" many" if len(groups) > 6 else "", lay["gap"], label, _join(out))


# ---------------------------------------------------------------------------
# The big picture for a number: the middle half of each group
# ---------------------------------------------------------------------------

def nice_ticks(lo: float, hi: float, n: int = 5) -> List[float]:
	"""Round axis values that cover lo..hi."""
	if not (math.isfinite(lo) and math.isfinite(hi)):
		return [0.0, 1.0]
	if hi <= lo:
		pad = abs(lo) * 0.1 or 1.0
		lo, hi = lo - pad, hi + pad
	raw = (hi - lo) / n
	base = 10 ** math.floor(math.log10(raw))
	step = next(m * base for m in (1, 2, 2.5, 5, 10) if m * base >= raw * 0.999)
	first, last = math.floor(lo / step + 1e-9), math.ceil(hi / step - 1e-9)
	return [round(i * step, 12) for i in range(int(first), int(last) + 1)]


def spread(groups: Sequence[Dict[str, Any]], overall: Optional[float], label: str, small: bool = False) -> Markup:
	"""q1 to q3 as a bar and the median as a mark, one line per group on a shared scale."""
	ends = [g[k] for g in groups for k in ("q1", "median", "q3")] + ([overall] if overall is not None else [])
	ticks = nice_ticks(min(ends), max(ends), 3 if small else 5)
	lo, hi = ticks[0], ticks[-1]
	at = lambda v: (v - lo) / (hi - lo) * 100
	texts = numbers([g["median"] for g in groups], compact=small)
	rows = []
	for g, text in zip(groups, texts):
		q1, med, q3 = numbers([g["q1"], g["median"], g["q3"]])
		rows.append(Markup('<div class="sr" title="{}: half of its {} are between {} and {}, middle value {}">'
			'<span class="sl">{}</span><span class="st"><i style="left:{:.2f}%;width:{:.2f}%"></i>'
			'<b style="left:{:.2f}%"></b></span><span class="sv">{}</span></div>').format(
			g["label"], count(g["n"]), q1, q3, med, soft(g["label"]),
			at(g["q1"]), max(0.4, at(g["q3"]) - at(g["q1"])), at(g["median"]), text))
	line = Markup('<u style="left:{:.2f}%"></u>').format(at(overall)) if overall is not None else ""
	axis = _axis([(at(t), s) for t, s in zip(ticks, numbers(ticks, compact=True))])
	grid = _join(Markup('<s style="left:{:.2f}%"></s>').format(at(t)) for t in ticks)
	return _div("spread small" if small else "spread", Markup('<div class="sg"><div>{}{}</div></div>{}<div class="sa">{}</div>').format(
		grid, line, _join(rows), axis), label)


def _axis(ticks: Sequence[Tuple[float, str]]) -> Markup:
	"""Labels under a chart. Those at the ends stay inside it."""
	out = []
	for pos, text in ticks:
		cls = "a0" if pos < 4 else "a1" if pos > 96 else "am"
		out.append(Markup('<span class="{}" style="left:{:.2f}%">{}</span>').format(cls, pos, text))
	return _div("axis", _join(out))


# ---------------------------------------------------------------------------
# Small charts beside "What the prediction depends on"
# ---------------------------------------------------------------------------

def value_bars(items: Sequence[Dict[str, Any]], top: float, label: str) -> Markup:
	"""One yellow bar per group with its value. items: [{"label", "value", "text", "tip"}]"""
	size = lambda i: max(0.0, min(100.0, i["value"] / top * 100)) if top else 0.0
	if _fits([i["label"] for i in items], PANEL_WIDTH):
		return _div("vb", _join(Markup('<div title="{}"><span class="va"><span class="vv">{}</span>'
			'<i style="height:{:.2f}%"></i></span><span class="vl">{}</span></div>').format(
			i["tip"], i["text"], size(i), i["label"]) for i in items), label)
	return _div("hb", _join(Markup('<div title="{}"><span class="hl">{}</span><span class="ht">'
		'<i style="width:{:.2f}%"></i></span><span class="hv">{}</span></div>').format(
		i["tip"], i["label"], size(i), i["text"]) for i in items), label)


def stacked_bars(groups: Sequence[Dict[str, Any]], classes: Sequence[str], label: str) -> Markup:
	"""The share of every class per group. Colours follow the legend of the big picture."""
	upright = _fits([g["label"] for g in groups], PANEL_WIDTH)
	out = []
	for g in groups:
		n = sum(g["counts"]) or 1
		tip = "{}: {}".format(g["label"], ", ".join(
			"{} {}".format(c, percent(v / n)) for c, v in zip(classes, g["counts"]) if v))
		parts = _join(Markup('<i class="k{}" style="flex-grow:{}"></i>').format(k, int(v))
			for k, v in enumerate(g["counts"]) if v)
		if upright:
			out.append(Markup('<div title="{}"><span class="sk">{}</span><span class="vl">{}</span></div>').format(
				tip, parts, g["label"]))
		else:
			out.append(Markup('<div title="{}"><span class="hl">{}</span><span class="sk">{}</span></div>').format(
				tip, g["label"], parts))
	return _div("vb full" if upright else "hb full", _join(out), label)


# ---------------------------------------------------------------------------
# One small chart per column
# ---------------------------------------------------------------------------

def column_chart(name: str, c: Dict[str, Any]) -> Markup:
	kind = c.get("kind")
	if kind == "histogram":
		return _histogram(name, c)
	if kind in ("bars", "dates"):
		return _count_bars(name, c)
	return Markup("")


def _bar(n: float, top: float) -> Markup:
	return Markup('<i style="height:{:.2f}%"></i>').format(n / top * 100) if n and top else Markup("")


def _histogram(name: str, c: Dict[str, Any]) -> Markup:
	edges, counts = [float(e) for e in c["edges"]], [int(n) for n in c["counts"]]
	top = max(counts, default=0)
	if not top:
		return Markup("")
	texts = numbers(edges)
	bars = _join(Markup('<span title="{} to {}: {}">{}</span>').format(texts[i], texts[i + 1], count(n), _bar(n, top))
		for i, n in enumerate(counts))
	peak = counts.index(top)
	label = "{}: rows from {} to {}, most of them from {} to {}".format(name, texts[0], texts[-1], texts[peak], texts[peak + 1])
	return _div("hist", _div("plot", bars) + _axis(_ticks(edges, c.get("scale") == "log")), label)


def _ticks(edges: List[float], log: bool) -> List[Tuple[float, str]]:
	if log:
		powers = []
		for i, (a, b) in enumerate(zip(edges, edges[1:])):
			if a <= 0 or b <= a:
				continue
			for p in range(math.ceil(math.log10(a) - 1e-9), math.floor(math.log10(b) + 1e-9) + 1):
				pos = (i + (p - math.log10(a)) / (math.log10(b) - math.log10(a))) / (len(edges) - 1) * 100
				if 5 < pos < 95 and all(abs(pos - q) > 1 for q, _ in powers):
					powers.append((pos, 10.0 ** p))
		keep = powers[::max(1, math.ceil(len(powers) / 4))]
		if len(keep) >= 2:
			return list(zip([p for p, _ in keep], numbers([v for _, v in keep], compact=True)))
		return list(zip((0, 100), numbers([edges[0], edges[-1]], compact=True)))
	mid = (edges[0] + edges[-1]) / 2
	return list(zip((0, 50, 100), numbers([edges[0], mid, edges[-1]], compact=True)))


def _count_bars(name: str, c: Dict[str, Any]) -> Markup:
	labels, counts = [str(x) for x in c["labels"]], [int(n) for n in c["counts"]]
	other, dates = int(c.get("other") or 0), c["kind"] == "dates"
	top = max(counts + [other], default=0)
	if not top:
		return Markup("")
	rest = max(1, int(c.get("n_unique") or 0) - len(labels)) if other else 0
	peak = counts.index(max(counts))
	label = "{}: rows per value, most in {} ({:,})".format(name, labels[peak], counts[peak])
	shown = labels + (["Other"] if other else [])
	if dates and not _fits(labels, PANEL_WIDTH):
		bars = _join(Markup('<span title="{}: {}">{}</span>').format(t, count(n), _bar(n, top)) for t, n in zip(labels, counts))
		n = len(labels)
		mid = [((n // 2 + 0.5) / n * 100, labels[n // 2])] if text_width(labels[0]) * 3 < PANEL_WIDTH and n > 2 else []
		return _div("hist", _div("plot", bars) + _axis([(0, labels[0])] + mid + [(100, labels[-1])]), label)
	if _fits(shown, PANEL_WIDTH):
		cols = [Markup('<div title="{}: {}"><span class="ca">{}</span><span class="vl">{}</span></div>').format(
			t, count(n), _bar(n, top), t) for t, n in zip(labels, counts)]
		if other:
			cols.append(Markup('<div class="rest" title="{}: {}"><span class="ca">{}</span><span class="vl">Other</span></div>').format(
				count(rest, "more value"), count(other), _bar(other, top)))
		return _div("cols", _join(cols), label)
	# Long labels: lying bars, the longest first. The values that do not fit are counted in the last line.
	order = sorted(range(len(labels)), key=lambda i: -counts[i]) if len(labels) > MAX_BAR_ROWS else range(len(labels))
	keep = list(order)[:MAX_BAR_ROWS if not other and len(labels) <= MAX_BAR_ROWS else MAX_BAR_ROWS - 1]
	hidden = sum(counts) - sum(counts[i] for i in keep) + other
	rest += len(labels) - len(keep)
	names = _tell_apart(labels)
	line = '<div{} title="{}: {}"><span class="hl">{}</span><span class="ht">{}</span><span class="hv">{:,}</span></div>'
	bar = Markup('<i style="width:{:.2f}%"></i>')
	top = max((counts[i] for i in keep), default=0) or 1
	rows = [Markup(line).format("", labels[i], count(counts[i]), names[i], bar.format(counts[i] / top * 100), counts[i]) for i in keep]
	if hidden:
		text = count(rest, "more value")
		rows.append(Markup(line).format(Markup(' class="rest"'), text, count(hidden), text, "", hidden))
	return _div("hb tight", _join(rows), label)


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

def _linear(h: str) -> List[float]:
	out = []
	for i in (1, 3, 5):
		c = int(h[i:i + 2], 16) / 255
		out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
	return out


def _oklab(h: str) -> List[float]:
	r, g, b = _linear(h)
	l, m, s = (x ** (1 / 3) for x in (
		0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
		0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
		0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))
	return [0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
		1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
		0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s]


def mix(a: str, b: str, share: float) -> str:
	"""The colour `share` of the way from a to b, mixed in oklab."""
	L, A, B = (x + (y - x) * share for x, y in zip(_oklab(a), _oklab(b)))
	l, m, s = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3, (L - 0.1055613458 * A - 0.0638541728 * B) ** 3, \
		(L - 0.0894841775 * A - 1.2914855480 * B) ** 3
	rgb = (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
		-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s)
	out = "#"
	for c in rgb:
		c = min(1.0, max(0.0, c))
		c = c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
		out += "{:02x}".format(int(c * 255 + 0.5))
	return out


def contrast(a: str, b: str) -> float:
	"""WCAG contrast ratio of two colours."""
	x, y = sorted((sum(w * c for w, c in zip((0.2126, 0.7152, 0.0722), _linear(h))) for h in (a, b)), reverse=True)
	return (x + 0.05) / (y + 0.05)


def cell_colours(v: float) -> List[str]:
	"""Background and text for light, then for dark. Zero is grey, never a colour."""
	out = []
	for theme in (LIGHT, DARK):
		back = mix(theme["zero"], theme["neg" if v < 0 else "pos"], min(1.0, abs(v)))
		out += [back, max(INKS, key=lambda ink: contrast(ink, back))]
	return out


def heatmap(columns: Sequence[str], values: Sequence[Sequence[Optional[float]]]) -> Markup:
	"""Lower half of a correlation matrix as a table."""
	n = len(columns)
	rows = []
	for i in range(1, n):
		cells = []
		for j in range(n - 1):
			if j >= i:
				cells.append(Markup("<td></td>"))
				continue
			v = values[i][j]
			if v is None or not math.isfinite(v):
				cells.append(Markup('<td class="na" title="{} and {}: could not be worked out">-</td>').format(columns[i], columns[j]))
				continue
			text = "{:.2f}".format(v).replace("-0.00", "0.00").replace("-", "\u2212")
			cells.append(Markup('<td class="h" title="{} and {}: {}" style="--l:{};--li:{};--d:{};--di:{}">{}</td>').format(
				columns[i], columns[j], text, *cell_colours(v), text))
		rows.append(Markup('<tr><th scope="row"><span title="{}">{}</span></th>{}</tr>').format(columns[i], soft(columns[i]), _join(cells)))
	heads = _join(Markup('<th scope="col"><span title="{}">{}</span></th>').format(c, soft(c)) for c in columns[:-1])
	size = "" if n <= 5 else " mid" if n <= 8 else " big"
	return Markup('<div class="scroll" tabindex="0" role="group" aria-label="How the number columns move together">'
		'<table class="heat{}"><tbody>{}</tbody><tfoot><tr><td></td>{}</tr></tfoot></table></div>').format(size, _join(rows), heads)
