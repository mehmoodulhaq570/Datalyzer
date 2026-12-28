"""
PNG images used by datalyzer.analyses.

Every function builds and returns a matplotlib Figure (never shows it); the
PlotWriter saves figures under ctx.plots_dir with sanitised, predictable names
(`{analysis}__{kind}.png`) and returns paths relative to ctx.output_dir.
The numbers come from chart_data.py, so an image always agrees with the report.
House style: one blue for data, yellow to highlight, a neutral sans font, 300 dpi.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from datalyzer import stats as S  # noqa: E402
from datalyzer.chart_data import short_number, target_classes  # noqa: E402

PLOT_DPI = 300
MAX_PLOT_COLUMNS = 30
MAX_LABEL = 40
ANNOTATE_MAX_COLUMNS = 15

DATA = "#2138c9"
HIGHLIGHT = "#ffd21f"
INK = "#1b1d22"
MUTED = "#5f6470"
GRID = "#e3e5ea"
ZERO = "#eeeff2"             # "no correlation" and "no difference"
NEGATIVE = "#c2272d"
# Classes in scatter plots. Checked for colour-blind readers; the markers differ as well.
CLASS_COLORS = (DATA, "#e69500", "#1baf7a", "#d6336c")
CLASS_MARKERS = ("o", "^", "s", "D")
OTHER_COLOR = "#9aa0ab"

# A font missing on this computer must not spam warnings: the next one in the list is used.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

_STYLE = {
	"font.family": "sans-serif",
	"font.sans-serif": ["Helvetica Neue", "Arial", "Segoe UI", "Liberation Sans", "DejaVu Sans"],
	"font.size": 10,
	"axes.titlesize": 13,
	"axes.titleweight": "bold",
	"axes.titlelocation": "left",
	"axes.titlepad": 12,
	"axes.labelsize": 11,
	"axes.labelcolor": MUTED,
	"axes.edgecolor": MUTED,
	"axes.linewidth": 0.8,
	"axes.spines.top": False,
	"axes.spines.right": False,
	"axes.axisbelow": True,
	"axes.unicode_minus": True,
	"text.color": INK,
	"xtick.color": MUTED,
	"ytick.color": MUTED,
	"xtick.labelcolor": INK,
	"ytick.labelcolor": INK,
	"grid.color": GRID,
	"grid.linewidth": 0.8,
}

_UNSAFE = re.compile(r'[\\/:*?"<>|()\[\]{}\'`!@#$%^&=+;,~\s]+')


def style():
	"""Context manager applying the house style without touching global rcParams."""
	return plt.rc_context(_STYLE)


def safe_name(text: str, max_len: int = 80) -> str:
	text = str(text).replace("°", "deg")
	text = _UNSAFE.sub("_", text)
	text = re.sub(r"[^\w.\-]", "_", text)  # any remaining non-word chars
	text = re.sub(r"_+", "_", text).strip("._")
	return (text or "column")[:max_len]


class PlotWriter:
	"""Saves figures for one analysis run and collects relative paths."""

	def __init__(self, ctx, analysis: str):
		self.ctx = ctx
		self.analysis = analysis
		self.paths: List[str] = []
		self._used = set()

	def save(self, fig, kind: str) -> Optional[str]:
		try:
			os.makedirs(self.ctx.plots_dir, exist_ok=True)
			base = "%s__%s" % (self.analysis, safe_name(kind))
			name, i = base, 2
			while name.lower() in self._used:
				name = "%s_%d" % (base, i)
				i += 1
			self._used.add(name.lower())
			path = os.path.join(self.ctx.plots_dir, name + ".png")
			fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
		finally:
			plt.close(fig)
		try:
			rel = os.path.relpath(path, self.ctx.output_dir)
		except ValueError:  # different drive on Windows
			rel = os.path.abspath(path)
		rel = rel.replace(os.sep, "/")
		self.paths.append(rel)
		return rel


def _clip(text: Any, limit: int = MAX_LABEL) -> str:
	text = str(text)
	return text if len(text) <= limit else text[:limit - 3] + "..."


def _signed(text: str) -> str:
	"""A real minus sign, and no "-0.00"."""
	if not text.strip("-0."):
		text = text.lstrip("-")
	return text.replace("-", "\u2212")


def _number_ticks(axis) -> None:
	from matplotlib.ticker import FuncFormatter
	axis.set_major_formatter(FuncFormatter(lambda v, _: _signed(short_number(v))))


def _finish(ax, title: str, xlabel: str = "", ylabel: str = ""):
	ax.set_title(_clip(title, 70))
	ax.set_xlabel(xlabel)
	ax.set_ylabel(ylabel)
	ax.figure.tight_layout()
	return ax.figure


# ---------------------------------------------------------------------------
# One column
# ---------------------------------------------------------------------------

def histogram(chart: Dict[str, Any], values: np.ndarray, name: str):
	"""Histogram from chart_data with a box plot on the same axis below it."""
	log = chart["scale"] == "log"
	with style():
		fig, (ax, strip) = plt.subplots(2, 1, sharex=True, figsize=(7, 4.8), height_ratios=(6, 1))
		edges = np.asarray(chart["edges"], dtype=float)
		ax.bar(edges[:-1], chart["counts"], width=np.diff(edges), align="edge", color=DATA, edgecolor="white",
			linewidth=0.8)
		ax.grid(True, axis="y")
		ax.spines["left"].set_visible(False)
		ax.tick_params(axis="both", length=0)
		_number_ticks(ax.yaxis)
		if log:
			from matplotlib.ticker import LogLocator, NullFormatter
			ax.set_xscale("log")
			decades = np.log10(edges[-1] / edges[0])
			strip.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,) if decades > 4 else (1.0, 2.0, 5.0)))
			strip.xaxis.set_minor_formatter(NullFormatter())
		_number_ticks(strip.xaxis)
		_box(strip, values)
		_finish(ax, name, ylabel="Rows")
		strip.set_xlabel("{}{}".format(_clip(name, 60), " (log scale)" if log else ""))
		ax.text(1, 1.02, _box_note(chart), transform=ax.transAxes, ha="right", va="bottom", color=MUTED, fontsize=9)
		fig.tight_layout(h_pad=0.4)
		return fig


def _box_note(chart: Dict[str, Any]) -> str:
	n = chart["outliers"]
	return "median {}, {} outlier{}".format(short_number(chart["median"]), "{:,}".format(n) if n else "no",
		"" if n == 1 else "s")


def _box(ax, values: np.ndarray) -> None:
	"""Box plot that uses the same outlier rule as the tables (stats.iqr_fences)."""
	q1, median, q3 = np.percentile(values, [25, 50, 75])
	low, high = S.iqr_fences(values) or (-np.inf, np.inf)
	inside = values[(values >= low) & (values <= high)]
	outside = np.unique(values[(values < low) | (values > high)])
	ax.plot([inside.min(), inside.max()], [0, 0], color=DATA, linewidth=1.2)
	ax.barh(0, q3 - q1, left=q1, height=0.55, color=DATA)
	ax.plot([median, median], [-0.275, 0.275], color=HIGHLIGHT, linewidth=2.2, solid_capstyle="butt")
	ax.plot(outside, np.zeros(len(outside)), "o", markersize=3.2, markerfacecolor="none", markeredgecolor=DATA,
		markeredgewidth=0.6, alpha=0.6)
	ax.set_yticks([])
	ax.set_ylim(-0.6, 0.6)
	ax.spines["left"].set_visible(False)


def value_bars(chart: Dict[str, Any], name: str):
	"""Rows per value, in the order chart_data gives them."""
	labels, counts = list(chart["labels"]), list(chart["counts"])
	if chart.get("other"):
		labels.append("{} others".format(chart["n_unique"] - len(labels)))
		counts.append(chart["other"])
	total = sum(counts)
	texts = ["{:,} ({:.0%})".format(n, n / total) if n / total >= 0.01 else "{:,}".format(n) for n in counts]
	colors = [DATA] * len(chart["labels"]) + [OTHER_COLOR] * (len(labels) - len(chart["labels"]))
	return _bars(labels, counts, texts, colors, name, "Rows")


def _bars(labels: Sequence[str], values: Sequence[float], texts: Sequence[str], colors, title: str, xlabel: str,
		errors: Optional[Sequence[float]] = None):
	"""Horizontal bars with the value written at the end of each one."""
	n = len(labels)
	with style():
		fig, ax = plt.subplots(figsize=(7, max(2.2, 0.34 * n + 1.3)))
		ax.barh(range(n), values, height=0.68, color=colors, xerr=errors or None,
			error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 2})
		errors = errors or [0.0] * n
		reach = [v + e for v, e in zip(values, errors)]
		left = min([v - e for v, e in zip(values, errors)] + [0])
		span = max(reach + [0]) - left or 1.0
		for i, text in enumerate(texts):
			ax.text(max(reach[i], 0) + 0.015 * span, i, text, va="center", color=MUTED, fontsize=9)
		ax.set_xlim(left * 1.05, max(reach + [0]) + 0.17 * span)
		ax.set_yticks(range(n), [_clip(v) for v in labels])
		ax.invert_yaxis()
		ax.tick_params(axis="both", length=0)
		for side in ("left", "bottom"):
			ax.spines[side].set_visible(False)
		ax.axvline(0, color=MUTED, linewidth=0.8)
		ax.grid(True, axis="x")
		_number_ticks(ax.xaxis)
		return _finish(ax, title, xlabel)


def qq_plot(values: np.ndarray, col: str):
	from scipy.stats import probplot
	with style():
		fig, ax = plt.subplots(figsize=(5.6, 5))
		(theory, ordered), (slope, intercept, _) = probplot(np.asarray(values, dtype=float), dist="norm")
		ends = np.array([theory[0], theory[-1]])
		ax.plot(ends, slope * ends + intercept, color=INK, linewidth=1.2, label="normal distribution")
		ax.plot(theory, ordered, "o", markersize=3.5, color=DATA, alpha=0.55, markeredgewidth=0, label=_clip(col, 30))
		ax.grid(True)
		_number_ticks(ax.yaxis)
		ax.legend(frameon=False, loc="upper left")
		return _finish(ax, "{}: is it normal?".format(_clip(col)), "Expected if normal (standard deviations)", "Actual value")


# ---------------------------------------------------------------------------
# Several columns
# ---------------------------------------------------------------------------

def correlation_heatmap(corr: pd.DataFrame):
	"""Lower triangle only, grey at 0, red negative and blue positive."""
	from matplotlib.colors import LinearSegmentedColormap
	names = [_clip(c, 28) for c in corr.columns]
	n = len(names)
	shown = np.ma.masked_invalid(np.where(np.tri(n, k=-1, dtype=bool), corr.to_numpy(dtype=float), np.nan))[1:, :-1]
	size = min(3.2 + 0.52 * n, 16.0)
	with style():
		fig, ax = plt.subplots(figsize=(size + 1.0, size))
		cmap = LinearSegmentedColormap.from_list("zero_is_grey", [NEGATIVE, "#e69a94", ZERO, "#8f9ae6", DATA])
		image = ax.pcolormesh(shown, cmap=cmap, vmin=-1, vmax=1, edgecolors="white", linewidth=1.5 if n <= 25 else 0.4)
		if n <= ANNOTATE_MAX_COLUMNS:
			for (row, col), value in np.ndenumerate(shown.filled(np.nan)):
				if np.isfinite(value):
					ax.text(col + 0.5, row + 0.5, _signed("{:.2f}".format(value)), ha="center", va="center", fontsize=9, color="white" if abs(value) > 0.6 else INK)
		ax.set_aspect("equal")
		ax.invert_yaxis()
		ax.set_yticks(np.arange(n - 1) + 0.5, names[1:])
		ax.set_xticks(np.arange(n - 1) + 0.5, names[:-1], rotation=40, ha="right", rotation_mode="anchor")
		ax.tick_params(length=0)
		for side in ("left", "bottom"):
			ax.spines[side].set_visible(False)
		bar = fig.colorbar(image, ax=ax, shrink=0.6, aspect=22, ticks=(-1, -0.5, 0, 0.5, 1))
		bar.outline.set_visible(False)
		bar.ax.tick_params(length=0)
		return _finish(ax, "Spearman correlation")


def importance_bars(columns: List[Dict[str, Any]], target: str, metric: str):
	"""Loss per column when it is scrambled, from the prediction analysis. Columns that do not matter are grey."""
	labels = [c["name"] if len(c["members"]) == 1 else "{} (+{} alike)".format(_clip(c["name"], 28), len(c["members"]) - 1)
		for c in columns]
	xlabel = ("Accuracy lost when the column is scrambled (points)" if metric != "mae"
		else "Extra error when the column is scrambled (% of the error from guessing)")
	drops = [c["drop"] * 100 for c in columns]
	fig = _bars(labels, drops, [_signed("{:.1f}".format(d)) for d in drops],
		[DATA if c["status"] == "matters" else OTHER_COLOR for c in columns],
		"What {} depends on".format(_clip(target)), xlabel, [c["drop_std"] * 100 for c in columns])
	if any(c["status"] != "matters" for c in columns):
		fig.axes[0].text(0.99, 0.02, "Grey: repeats another column,\nor no clear link", transform=fig.axes[0].transAxes,
			ha="right", va="bottom", color=MUTED, fontsize=9, fontfamily=_STYLE["font.sans-serif"])
	return fig


def vertical_bar(labels: Sequence[str], values: Sequence[float], title: str, xlabel: str, ylabel: str):
	n = len(labels)
	with style():
		fig, ax = plt.subplots(figsize=(max(5.0, 0.4 * n + 2), 4.2))
		ax.bar(range(n), values, width=0.68, color=DATA)
		ax.set_xticks(range(n), [str(v) for v in labels])
		ax.tick_params(axis="both", length=0)
		ax.spines["left"].set_visible(False)
		ax.grid(True, axis="y")
		return _finish(ax, title, xlabel, ylabel)


def tsne_scatter(points: np.ndarray, target: Optional[pd.Series], name: Optional[str], classes: bool):
	"""Rows placed by similarity. Colours: one per class, or light to dark for a number."""
	with style():
		fig, ax = plt.subplots(figsize=(7, 5.4))
		size = 16 if len(points) <= 1500 else 7
		dots = dict(s=size, alpha=0.75, linewidths=0.3, edgecolors="white")
		if target is None:
			ax.scatter(points[:, 0], points[:, 1], color=DATA, **dots)
		elif classes:
			_class_dots(ax, points, target, name, dots)
		else:
			_number_dots(fig, ax, points, target, name, dots)
		ax.set_xticks([])
		ax.set_yticks([])
		title = "Similar rows close together (t-SNE)" + (", by {}".format(_clip(name, 25)) if name else "")
		return _finish(ax, title, "t-SNE 1", "t-SNE 2")


def _class_dots(ax, points: np.ndarray, target: pd.Series, name: str, dots: Dict[str, Any]) -> None:
	codes, labels, _ = target_classes(target)
	for i, label in enumerate(labels):
		known = i < len(CLASS_COLORS)
		part = points[codes == i]
		ax.scatter(part[:, 0], part[:, 1], color=CLASS_COLORS[i] if known else OTHER_COLOR,
			marker=CLASS_MARKERS[i] if known else "o", label=_clip(label, 24), **dots)
	ax.legend(title=_clip(name, 24), frameon=False, loc="center left", bbox_to_anchor=(1, 0.5), markerscale=1.8)


def _number_dots(fig, ax, points: np.ndarray, target: pd.Series, name: str, dots: Dict[str, Any]) -> None:
	from matplotlib.colors import LinearSegmentedColormap
	from datalyzer.prep import to_float
	values = to_float(target).to_numpy()
	known = np.isfinite(values)
	low, high = np.percentile(values[known], [2, 98])
	cmap = LinearSegmentedColormap.from_list("light_to_dark", ["#b9c1f2", DATA, "#0a1250"])
	image = ax.scatter(points[known, 0], points[known, 1], c=values[known], cmap=cmap, vmin=low, vmax=high, **dots)
	bar = fig.colorbar(image, ax=ax, shrink=0.7, extend="both", label=_clip(name, 30))
	bar.outline.set_visible(False)
	_number_ticks(bar.ax.yaxis)
