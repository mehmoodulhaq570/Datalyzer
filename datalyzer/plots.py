"""
Plot helpers used by datalyzer.analyses.

Every function builds and returns a matplotlib Figure (never shows it); the
PlotWriter saves figures under ctx.plots_dir with sanitised, predictable names
(`{analysis}__{kind}.png`) and returns paths relative to ctx.output_dir.
House style: Times New Roman (serif fallback), bold labels, viridis/plasma, 300 dpi.
"""

from __future__ import annotations

import logging
import os
import re
from typing import List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PLOT_DPI = 300
FONT = "Times New Roman"
MAX_PLOT_COLUMNS = 30

# Missing Times New Roman (e.g. on Linux) should not spam warnings.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

_STYLE = {
	"font.family": "serif",
	"font.serif": [FONT, "Times", "Liberation Serif", "DejaVu Serif"],
	"font.weight": "bold",
	"axes.titleweight": "bold",
	"axes.labelweight": "bold",
	"axes.titlesize": 16,
	"axes.labelsize": 13,
	"xtick.labelsize": 11,
	"ytick.labelsize": 11,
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


def _finish(ax, title: str, xlabel: Optional[str] = None, ylabel: Optional[str] = None, grid: bool = True):
	ax.set_title(title, fontsize=16, fontweight="bold")
	if xlabel is not None:
		ax.set_xlabel(xlabel, fontsize=13, fontweight="bold")
	if ylabel is not None:
		ax.set_ylabel(ylabel, fontsize=13, fontweight="bold")
	if grid:
		ax.grid(True, alpha=0.3, linestyle="--")
	ax.figure.tight_layout()
	return ax.figure


def qq_plot(values: np.ndarray, col: str):
	from scipy.stats import probplot
	with style():
		fig, ax = plt.subplots(figsize=(7, 5))
		probplot(np.asarray(values, dtype=float), dist="norm", plot=ax)
		ax.get_lines()[0].set_markerfacecolor(plt.cm.viridis(0.35))
		ax.get_lines()[0].set_markeredgecolor("black")
		return _finish(ax, "QQ Plot of %s" % col, "Theoretical quantiles", "Ordered values")


def heatmap(matrix: pd.DataFrame, title: str, annotate: bool):
	import seaborn as sns
	n = len(matrix.columns)
	size = max(6.0, min(0.45 * n + 3, 22.0))
	with style():
		fig, ax = plt.subplots(figsize=(size, size * 0.85))
		sns.heatmap(
			matrix, annot=annotate, fmt=".2f", cmap="plasma", vmin=-1, vmax=1,
			square=True, linewidths=0.5 if n <= 30 else 0, cbar=True, ax=ax,
			annot_kws={"fontweight": "bold", "fontsize": 10},
		)
		ax.tick_params(axis="x", rotation=45)
		for label in ax.get_xticklabels():
			label.set_horizontalalignment("right")
		return _finish(ax, title, grid=False)


def histogram(values: pd.Series, col: str, kde: bool = True):
	import seaborn as sns
	with style():
		fig, ax = plt.subplots(figsize=(8, 5))
		v = values.dropna()
		sns.histplot(v, kde=kde and v.nunique() > 1, bins=30, color=plt.cm.viridis(0.45),
		             edgecolor="black", linewidth=0.6, ax=ax)
		return _finish(ax, "Distribution of %s" % col, col, "Frequency")


def box_plot(values: pd.Series, col: str):
	import seaborn as sns
	with style():
		fig, ax = plt.subplots(figsize=(6, 4))
		sns.boxplot(y=values.dropna(), color=plt.cm.viridis(0.6), linewidth=1.2, ax=ax)
		return _finish(ax, "Boxplot of %s" % col, None, col)


def violin_plot(values: pd.Series, col: str):
	import seaborn as sns
	with style():
		fig, ax = plt.subplots(figsize=(6, 4))
		sns.violinplot(y=values.dropna(), color=plt.cm.plasma(0.6), linewidth=1.2, ax=ax)
		return _finish(ax, "Violin Plot of %s" % col, None, col)


def horizontal_bar(labels: Sequence[str], values: Sequence[float], title: str, xlabel: str,
                   ylabel: str = "", cmap: str = "viridis"):
	labels = [str(l) for l in labels]
	n = len(labels)
	with style():
		fig, ax = plt.subplots(figsize=(9, max(3.0, 0.38 * n + 1.5)))
		colors = getattr(plt.cm, cmap)(np.linspace(0.15, 0.85, max(n, 1)))
		ax.barh(range(n), list(values), color=colors, edgecolor="black", linewidth=0.5)
		ax.set_yticks(range(n))
		ax.set_yticklabels([l if len(l) <= 40 else l[:37] + "..." for l in labels])
		ax.invert_yaxis()
		return _finish(ax, title, xlabel, ylabel)


def vertical_bar(labels: Sequence[str], values: Sequence[float], title: str, xlabel: str, ylabel: str):
	labels = [str(l) for l in labels]
	n = len(labels)
	with style():
		fig, ax = plt.subplots(figsize=(max(6.0, 0.5 * n + 3), 5))
		colors = plt.cm.viridis(np.linspace(0.2, 0.8, max(n, 1)))
		ax.bar(range(n), list(values), color=colors, edgecolor="black", linewidth=0.5)
		ax.set_xticks(range(n))
		ax.set_xticklabels(labels, rotation=45 if n > 6 else 0, ha="right" if n > 6 else "center")
		return _finish(ax, title, xlabel, ylabel)


def tsne_scatter(embedding: np.ndarray, color_values: Optional[np.ndarray], title: str):
	with style():
		fig, ax = plt.subplots(figsize=(9, 6))
		c = color_values if color_values is not None else embedding[:, 0]
		sc = ax.scatter(embedding[:, 0], embedding[:, 1], c=c, cmap="viridis",
		                alpha=0.7, edgecolor="k", linewidths=0.3, s=25)
		fig.colorbar(sc, ax=ax)
		return _finish(ax, title, "t-SNE 1", "t-SNE 2")


# ---------------------------------------------------------------------------
# Removed legacy API. These names only exist so the old cli.py still imports
# until it is rewritten; calling any of them raises. Delete after the merge.
# ---------------------------------------------------------------------------

def _removed(name: str):
	def stub(*args, **kwargs):
		raise NotImplementedError(
			"datalyzer.plots.%s was removed; use datalyzer.analyses.get_analyses()" % name)
	stub.__name__ = name
	return stub


for _legacy in ("save_unique_plot", "plot_distributions", "plot_correlation",
                "compute_feature_importance", "dimensionality_estimation"):
	globals()[_legacy] = _removed(_legacy)
del _legacy
