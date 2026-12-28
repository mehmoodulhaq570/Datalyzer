"""
The analysis catalogue.

get_analyses() returns one AnalysisSpec per analysis named in the catalogue in
datalyzer/contracts.py. Every run(df, schema, target, ctx) is pure: it never
prints, never mutates df, selects columns only through the DatasetSchema, takes
the target task from the schema, and returns an AnalysisResult whose `data`
holds exactly the catalogue keys (JSON-safe, floats rounded by stats.round_number).

The heavier parts live in their own modules: prediction.py (can the target be
predicted, and from what) and chart_data.py (numbers behind every chart).

Column scope conventions:
	* Descriptive, per-column analyses (missing, feature_stats, *_summary,
	  outliers, normality, column_charts) include target columns.
	* Feature-space analyses (scaling, correlation, categorical_association,
	  vif, covariance, dimensionality) exclude targets.
	* Per-target model analyses use prep.prepare_model_data (feature columns
	  only; ID / TEXT / CONSTANT / EMPTY are never features). Scores of encoded
	  datetime parts are aggregated back to the original column (mutual
	  information: max; leakage and prediction: all parts together).
	* association, leakage and prediction are worked out once per target and
	  left in ctx.shared for the analyses that build on them.
"""

from __future__ import annotations

import math
import os
import warnings
from collections import Counter, OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from datalyzer import chart_data as C
from datalyzer import plots as P
from datalyzer import prediction as M
from datalyzer import stats as S
from datalyzer.contracts import (
	FLAG_ALWAYS, FLAG_LEAKAGE, FLAG_OUTLIERS, FLAG_PLOTS, FLAG_STATS,
	STATUS_FAILED, STATUS_OK, STATUS_SKIPPED,
	AnalysisContext, AnalysisResult, AnalysisSpec, ColumnRole, DatasetSchema, TaskType,
)
from datalyzer.prep import (
	CLASSIFICATION_TASKS, boolean_to_float, encoded_columns, encoded_feature_origin, prepare_model_data, to_float,
	to_labels,
)

R = ColumnRole

# Tunables (module-level so tests or callers can shrink them).
LEAKAGE_LEAF = 3            # smallest leaf of the one-column trees
LEAKAGE_THRESHOLD = 0.95
CV_FOLDS = 3
MAX_LEVELS = 50             # categorical levels for association tests
MAX_CAT_ASSOC_COLUMNS = 30
MAX_VIF_COLUMNS = 50
MAX_MATRIX_COLUMNS = 12
MAX_HEATMAP_COLUMNS = 40
MIN_TSNE_ROWS = 100
MAX_TSNE_ROWS = 2000        # more rows only make the picture slower and fuller
CORRELATION_THRESHOLD = 0.9
CRAMERS_THRESHOLD = 0.8
SCALING_RANGE = 1e6
MIN_TEST_ROWS = 10
MIN_MODEL_ROWS = 10


class _Skip(Exception):
	"""Raised inside an analysis body to return STATUS_SKIPPED with a reason."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _cols(schema: DatasetSchema, df: Optional[pd.DataFrame], *roles: ColumnRole,
          include_targets: bool = False) -> List[str]:
	cols = schema.columns_with_role(*roles, include_targets=include_targets)
	if df is not None:
		cols = [c for c in cols if c in df.columns]
	return cols


def _sample(obj, n_max: int, ctx: AnalysisContext, notes: List[str], what: str = ""):
	"""Random sample of at most n_max rows; records a note when sampling happens."""
	n = len(obj)
	if n_max is None or n <= n_max:
		return obj
	note = "sampled %s of %s rows" % (format(n_max, ","), format(n, ","))
	if what:
		note += " for " + what
	if note not in notes:
		notes.append(note)
	return obj.sample(n=n_max, random_state=ctx.random_state)


def _cap(cols: List[str], limit: int, notes: List[str], what: str) -> List[str]:
	if len(cols) > limit:
		notes.append("%s capped at %d of %d columns" % (what, limit, len(cols)))
		return cols[:limit]
	return cols


def _iso(ts) -> Optional[str]:
	if ts is None or pd.isna(ts):
		return None
	ts = pd.Timestamp(ts)
	if ts == ts.normalize():
		return ts.date().isoformat()
	return ts.isoformat()


def _numeric_frame(df: pd.DataFrame, schema: DatasetSchema, cols: List[str]) -> pd.DataFrame:
	"""Float frame: NUMERIC as float, BOOLEAN as 0/1 (missing stays NaN)."""
	out = {}
	for c in cols:
		out[c] = boolean_to_float(df[c]) if schema.role(c) == R.BOOLEAN else to_float(df[c])
	return pd.DataFrame(out, index=df.index)


def _drop_constant(frame: pd.DataFrame, notes: List[str]) -> pd.DataFrame:
	const = [c for c in frame.columns if frame[c].nunique(dropna=True) <= 1]
	if const:
		notes.append("constant columns excluded: " + ", ".join(const))
		frame = frame.drop(columns=const)
	return frame


def _median_impute(frame: pd.DataFrame) -> pd.DataFrame:
	med = frame.median()
	return frame.fillna(med).fillna(0.0)


def _origins(X: pd.DataFrame, schema: DatasetSchema) -> "OrderedDict[str, List[str]]":
	"""{feature: its columns in the encoded X}."""
	features = OrderedDict.fromkeys(c if c in schema.columns else encoded_feature_origin(c) for c in X.columns)
	return OrderedDict((c, encoded_columns(c, schema)) for c in features)


def _shared(ctx: AnalysisContext, name: str, target: str, compute: Callable[[], Any]) -> Any:
	"""Result that several analyses of one target need; worked out by whichever runs first."""
	key = "{}:{}".format(name, target)
	if key not in ctx.shared:
		ctx.shared[key] = compute()
	return ctx.shared[key]


def _sorted_desc(d: Dict[str, float]) -> Dict[str, Optional[float]]:
	items = sorted(d.items(), key=lambda kv: (-(kv[1] if kv[1] is not None and np.isfinite(kv[1]) else -math.inf), kv[0]))
	return OrderedDict((k, S.fnum(v)) for k, v in items)


# ---------------------------------------------------------------------------
# Applicability helpers
# ---------------------------------------------------------------------------

def _need(roles: Tuple[ColumnRole, ...], reason: str, minimum: int = 1,
          include_targets: bool = False) -> Callable[[DatasetSchema, Optional[str]], Optional[str]]:
	def check(schema: DatasetSchema, target: Optional[str]) -> Optional[str]:
		if len(schema.columns_with_role(*roles, include_targets=include_targets)) < minimum:
			return reason
		return None
	return check


def _always(schema: DatasetSchema, target: Optional[str]) -> Optional[str]:
	return None


def _target_reason(schema: DatasetSchema, target: Optional[str], need_features: bool = True) -> Optional[str]:
	if not target:
		return "requires a target column"
	if target not in schema.target_names:
		return "target '%s' is not in the schema" % target
	if schema.target(target).task == TaskType.NONE:
		return "target task is none (single value)"
	if need_features and not schema.feature_columns(exclude=[target]):
		return "no usable feature columns"
	return None


def _target_summary_applicable(schema: DatasetSchema, target: Optional[str]) -> Optional[str]:
	if not target:
		return "requires a target column"
	if target not in schema.target_names:
		return "target '%s' is not in the schema" % target
	return None


def _per_target_applicable(schema: DatasetSchema, target: Optional[str]) -> Optional[str]:
	return _target_reason(schema, target, need_features=True)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

Body = Callable[[pd.DataFrame, DatasetSchema, Optional[str], AnalysisContext, AnalysisResult, P.PlotWriter], None]


def _make_spec(name: str, title: str, flag: str, per_target: bool,
               applicable: Callable[[DatasetSchema, Optional[str]], Optional[str]], body: Body) -> AnalysisSpec:
	def run(df, schema, target, ctx):
		res = AnalysisResult(name=name, title=title, status=STATUS_OK,
		                     target=target if per_target else None)
		writer = P.PlotWriter(ctx, name if not per_target else "%s__%s" % (name, P.safe_name(target)))
		try:
			reason = applicable(schema, target)
			if reason is None and per_target and target not in df.columns:
				reason = "target '%s' not found in the data" % target
			if reason is not None:
				res.status, res.reason = STATUS_SKIPPED, reason
				return res
			with warnings.catch_warnings(), np.errstate(all="ignore"):
				warnings.simplefilter("ignore")
				body(df, schema, target, ctx, res, writer)
			res.data = S.clean_value(res.data)
		except _Skip as skip:
			res.status, res.reason, res.data = STATUS_SKIPPED, str(skip), {}
		except Exception as exc:  # unexpected: report, never raise
			res.status, res.data = STATUS_FAILED, {}
			res.reason = "%s: %s" % (type(exc).__name__, exc)
		finally:
			res.plots = list(writer.paths)
		return res
	return AnalysisSpec(name=name, title=title, flag=flag, per_target=per_target,
	                    applicable=applicable, run=run)


# ---------------------------------------------------------------------------
# Dataset-level analyses
# ---------------------------------------------------------------------------

def _overview(df, schema, target, ctx, res, writer):
	try:
		dups = int(df.duplicated().sum())
	except TypeError:  # unhashable cells (lists, dicts)
		dups = int(df.astype(str).duplicated().sum())
	role_counts = Counter(info.role.value for c, info in schema.columns.items())
	res.data = {
		"rows": int(len(df)),
		"cols": int(df.shape[1]),
		"memory_mb": float(df.memory_usage(deep=True).sum()) / (1024 ** 2),
		"duplicate_rows": dups,
		"role_counts": {r.value: int(role_counts.get(r.value, 0)) for r in ColumnRole if role_counts.get(r.value)},
	}


def _suggest_imputation(s: pd.Series, role: Optional[ColumnRole], pct: float) -> str:
	if pct > 50:
		return "drop column"
	if role == R.NUMERIC:
		sk = to_float(s).skew()
		return "median" if (sk is not None and np.isfinite(sk) and abs(sk) > 1) else "mean"
	if role == R.DATETIME:
		return "forward-fill or interpolate"
	return "mode"


def _missing(df, schema, target, ctx, res, writer):
	n = len(df)
	cols = {}
	for c in df.columns:
		count = int(df[c].isna().sum())
		if count == 0:
			continue
		pct = count / n * 100.0 if n else 0.0
		role = schema.columns[c].role if c in schema.columns else None
		cols[c] = {"count": count, "pct": pct, "suggested_imputation": _suggest_imputation(df[c], role, pct)}
	res.data = {"columns": cols}


def _value_kind(v) -> str:
	if isinstance(v, (bool, np.bool_)):
		return "bool"
	if isinstance(v, (int, float, np.integer, np.floating)):
		return "number"
	if isinstance(v, str):
		return "str"
	if isinstance(v, (pd.Timestamp,)):
		return "datetime"
	return type(v).__name__


def _mixed_types(df, schema, target, ctx, res, writer):
	mixed = []
	for c in df.columns:
		s = df[c]
		if s.dtype != object:
			continue
		kinds = s.dropna().map(_value_kind).unique()
		if len(kinds) > 1:
			mixed.append(c)
	res.data = {"columns": mixed}


def _feature_stats(df, schema, target, ctx, res, writer):
	rows = []
	n = len(df)
	for c in df.columns:
		if c not in schema.columns:
			continue
		role = schema.role(c)
		s = df[c]
		count = int(s.notna().sum())
		try:
			unique = int(s.nunique(dropna=True))
		except TypeError:
			unique = int(s.astype(str).nunique(dropna=True))
		row = {"column": c, "role": role.value, "count": count,
		       "missing_pct": (n - count) / n * 100.0 if n else 0.0, "unique": unique,
		       "mean": None, "std": None, "min": None, "max": None, "top": None, "top_freq": None}
		if role == R.NUMERIC:
			x = to_float(s)
			row.update(mean=x.mean(), std=x.std(), min=x.min(), max=x.max())
		elif role == R.DATETIME:
			dt = pd.to_datetime(s, errors="coerce")
			row.update(min=_iso(dt.min()), max=_iso(dt.max()))
		elif count:
			vc = to_labels(s).value_counts()
			if len(vc):
				row.update(top=str(vc.index[0]), top_freq=int(vc.iloc[0]))
		rows.append(row)
	res.data = {"rows": rows}


def _categorical_summary(df, schema, target, ctx, res, writer):
	out = {}
	for c in _cols(schema, df, R.CATEGORICAL, R.BOOLEAN, include_targets=True):
		labels = to_labels(df[c])
		vc = labels.value_counts()
		total = int(labels.notna().sum())
		out[c] = {
			"n_unique": int(len(vc)),
			"top": [{"value": str(v), "count": int(k), "pct": (k / total * 100.0) if total else 0.0}
			        for v, k in vc.head(10).items()],
		}
	res.data = {"columns": out}


def _datetime_summary(df, schema, target, ctx, res, writer):
	out = {}
	n = len(df)
	for c in _cols(schema, df, R.DATETIME, include_targets=True):
		dt = pd.to_datetime(df[c], errors="coerce")
		lo, hi = dt.min(), dt.max()
		span = (hi - lo).total_seconds() / 86400.0 if not (pd.isna(lo) or pd.isna(hi)) else None
		out[c] = {"min": _iso(lo), "max": _iso(hi), "span_days": span,
		          "missing_pct": float(dt.isna().sum()) / n * 100.0 if n else 0.0}
	res.data = {"columns": out}


def _text_summary(df, schema, target, ctx, res, writer):
	out = {}
	for c in _cols(schema, df, R.TEXT, include_targets=True):
		texts = df[c].dropna().astype(str)
		texts = _sample(texts, ctx.max_model_rows, ctx, res.notes, "text statistics")
		lengths = texts.str.len()
		out[c] = {
			"avg_length": float(lengths.mean()) if len(lengths) else None,
			"max_length": int(lengths.max()) if len(lengths) else None,
			"top_words": S.top_words(texts.tolist(), 10),
		}
	res.data = {"columns": out}


def _scaling(df, schema, target, ctx, res, writer):
	out = {}
	for c in _cols(schema, df, R.NUMERIC):
		x = to_float(df[c])
		lo, hi = x.min(), x.max()
		if pd.isna(lo) or pd.isna(hi):
			continue
		rng = hi - lo
		if rng > SCALING_RANGE:
			out[c] = {"min": lo, "max": hi, "range": rng}
	res.data = {"columns": out}


def _outliers(df, schema, target, ctx, res, writer):
	out = {}
	for c in _cols(schema, df, R.NUMERIC, include_targets=True):
		info = S.iqr_outliers(to_float(df[c]))
		if info["count"] > 0:
			out[c] = info
	res.data = {"method": "iqr", "columns": out}


def _column_charts(df, schema, target, ctx, res, writer):
	out = {}
	for c in _cols(schema, df, R.NUMERIC, R.CATEGORICAL, R.BOOLEAN, R.DATETIME, include_targets=True):
		chart = C.column_chart(df[c], schema.role(c))
		if chart is not None:
			out[c] = chart
	res.data = {"columns": out}


def _normality(df, schema, target, ctx, res, writer):
	out = {}
	plotted = 0
	cols = _cols(schema, df, R.NUMERIC, include_targets=True)
	too_few, constant, sampled = [], [], []
	for c in cols:
		x = to_float(df[c]).dropna()
		if len(x) < MIN_TEST_ROWS:
			too_few.append(c)
			continue
		if x.nunique() <= 1:
			constant.append(c)
			continue
		if len(x) > ctx.max_test_rows:
			sampled.append(c)
			x = x.sample(n=ctx.max_test_rows, random_state=ctx.random_state)
		out[c] = S.normality_tests(x.to_numpy())
		if ctx.make_plots:
			if plotted < P.MAX_PLOT_COLUMNS:
				writer.save(P.qq_plot(x.to_numpy(), c), c)
				plotted += 1
	if sampled:
		res.notes.append("sampled %s of %s rows for normality tests (%d columns)"
		                 % (format(ctx.max_test_rows, ","), format(len(df), ","), len(sampled)))
	if too_few:
		res.notes.append("fewer than %d values, not tested: %s" % (MIN_TEST_ROWS, ", ".join(too_few)))
	if constant:
		res.notes.append("constant, not tested: " + ", ".join(constant))
	if ctx.make_plots and len(out) > P.MAX_PLOT_COLUMNS:
		res.notes.append("QQ plots capped at %d of %d columns" % (P.MAX_PLOT_COLUMNS, len(out)))
	if not out:
		raise _Skip("no numeric column has enough non-constant values to test")
	res.data = {"columns": out}


def _correlation(df, schema, target, ctx, res, writer):
	cols = _cols(schema, df, R.NUMERIC, R.BOOLEAN)
	frame = _numeric_frame(_sample(df[cols], ctx.max_model_rows, ctx, res.notes, "correlation"), schema, cols)
	frame = _drop_constant(frame, res.notes)
	if frame.shape[1] < 2:
		raise _Skip("needs at least 2 non-constant numeric or boolean columns")
	spear = frame.corr(method="spearman")
	matrix = _strongest(spear, MAX_MATRIX_COLUMNS)
	res.data = {"method": "spearman", "high_pairs": S.high_pairs(spear, CORRELATION_THRESHOLD),
	            "threshold": CORRELATION_THRESHOLD,
	            "matrix": {"columns": list(matrix.columns), "values": _matrix_values(matrix)}}
	if ctx.make_plots:
		shown = _strongest(spear, MAX_HEATMAP_COLUMNS)
		if len(shown) < len(spear):
			res.notes.append("heatmap shows the %d most correlated of %d columns" % (len(shown), len(spear)))
		writer.save(P.correlation_heatmap(shown), "spearman")


def _strongest(corr: pd.DataFrame, limit: int) -> pd.DataFrame:
	"""The `limit` columns with the strongest correlation to any other column, in file order."""
	if len(corr) <= limit:
		return corr
	off = corr.abs().to_numpy(copy=True)
	np.fill_diagonal(off, 0.0)
	keep = np.sort(np.argsort(-np.nan_to_num(off).max(axis=1), kind="stable")[:limit])
	return corr.iloc[keep, keep]


def _matrix_values(corr: pd.DataFrame) -> List[List[Optional[float]]]:
	return [[None if pd.isna(v) else round(float(v), 4) for v in row] for row in corr.to_numpy()]


def _categorical_association(df, schema, target, ctx, res, writer):
	cols = _cols(schema, df, R.CATEGORICAL, R.BOOLEAN)
	many = [c for c in cols if df[c].nunique(dropna=True) > MAX_LEVELS]
	if many:
		res.notes.append("more than %d levels, excluded: %s" % (MAX_LEVELS, ", ".join(many)))
	cols = [c for c in cols if c not in many and df[c].nunique(dropna=True) > 1]
	cols = _cap(cols, MAX_CAT_ASSOC_COLUMNS, res.notes, "Cramer's V")
	if len(cols) < 2:
		raise _Skip("needs at least 2 categorical or boolean columns with 2-%d levels" % MAX_LEVELS)
	sample = _sample(df[cols], ctx.max_model_rows, ctx, res.notes, "Cramer's V")
	labels = {c: to_labels(sample[c]) for c in cols}
	matrix = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
	for i, a in enumerate(cols):
		for b in cols[i + 1:]:
			mask = labels[a].notna() & labels[b].notna()
			_, _, v = S.cramers_v(labels[a][mask], labels[b][mask]) if mask.sum() > 1 else (0, 0, float("nan"))
			matrix.loc[a, b] = matrix.loc[b, a] = v
	res.data = {"method": "cramers_v", "high_pairs": S.high_pairs(matrix, CRAMERS_THRESHOLD),
	            "threshold": CRAMERS_THRESHOLD}


def _vif(df, schema, target, ctx, res, writer):
	cols = _cols(schema, df, R.NUMERIC)
	frame = _numeric_frame(_sample(df[cols], ctx.max_model_rows, ctx, res.notes, "VIF"), schema, cols)
	frame = _drop_constant(frame, res.notes)
	keep = _cap(list(frame.columns), MAX_VIF_COLUMNS, res.notes, "VIF")
	if len(keep) < 2:
		raise _Skip("needs at least 2 non-constant numeric columns")
	vif, capped = S.compute_vif(_median_impute(frame[keep]))
	if capped:
		res.notes.append("perfect multicollinearity, VIF capped at 1,000,000: " + ", ".join(capped))
	res.data = {"columns": vif}


def _covariance(df, schema, target, ctx, res, writer):
	cols = _cols(schema, df, R.NUMERIC)
	frame = _numeric_frame(df[cols], schema, cols)
	cov = frame.cov()
	os.makedirs(ctx.output_dir, exist_ok=True)
	cov.to_csv(os.path.join(ctx.output_dir, "covariance_matrix.csv"))
	res.data = {"path": "covariance_matrix.csv"}


def _dimensionality(df, schema, target, ctx, res, writer):
	from sklearn.decomposition import PCA
	from sklearn.preprocessing import StandardScaler
	cols = _cols(schema, df, R.NUMERIC)
	frame = _numeric_frame(_sample(df[cols], ctx.max_model_rows, ctx, res.notes, "PCA"), schema, cols)
	frame = _drop_constant(frame, res.notes)
	frame = frame.dropna(how="all")
	if frame.shape[1] < 2:
		raise _Skip("needs at least 2 non-constant numeric columns")
	if len(frame) < MIN_TEST_ROWS:
		raise _Skip("needs at least %d rows" % MIN_TEST_ROWS)
	scaled = StandardScaler().fit_transform(_median_impute(frame).to_numpy(dtype=float))
	pca = PCA(n_components=min(scaled.shape), random_state=ctx.random_state).fit(scaled)
	ratios = pca.explained_variance_ratio_
	cum = np.cumsum(ratios)
	n90 = int(np.searchsorted(cum, 0.9 - 1e-12) + 1)
	res.notes.append("PCA on standardised, median-imputed numeric columns")
	res.data = {"explained_variance": [float(r) for r in ratios[:50]],
	            "n_components_90": min(n90, len(ratios))}
	if ctx.make_plots:
		shown = ratios[:20]
		writer.save(P.vertical_bar([str(i + 1) for i in range(len(shown))], shown * 100,
			"Variance explained by each principal component", "Principal component", "Variance explained (%)"),
			"pca_variance")
		if len(scaled) >= MIN_TSNE_ROWS:
			_tsne_plot(df, schema, frame.index, scaled, ctx, res, writer)
		else:
			res.notes.append("t-SNE needs at least %d rows, not drawn" % MIN_TSNE_ROWS)


def _tsne_plot(df, schema, index, scaled, ctx, res, writer):
	"""Rows placed by similarity, coloured by the first target if there is one."""
	from sklearn.manifold import TSNE
	rows = np.arange(len(scaled))
	limit = min(MAX_TSNE_ROWS, ctx.max_plot_rows)
	if len(rows) > limit:
		rows = np.sort(np.random.RandomState(ctx.random_state).choice(rows, limit, replace=False))
		res.notes.append("t-SNE: sampled %s of %s rows" % (format(len(rows), ","), format(len(scaled), ",")))
	points = TSNE(n_components=2, perplexity=30.0, random_state=ctx.random_state, init="pca",
		learning_rate="auto").fit_transform(scaled[rows])
	name = next((t for t in schema.target_names if t in df.columns), None)
	color = None if name is None else df.loc[index[rows], name]
	classes = name is not None and schema.target(name).task in CLASSIFICATION_TASKS
	writer.save(P.tsne_scatter(points, color, name, classes), "tsne")


def _distribution_plots(df, schema, target, ctx, res, writer):
	if not ctx.make_plots:
		raise _Skip("plots disabled")
	# the target has its own image in target_summary
	cols = [c for c in _cols(schema, df, R.NUMERIC, R.CATEGORICAL, R.BOOLEAN, include_targets=True)
	        if c not in schema.target_names or schema.target(c).task == TaskType.NONE]
	cols = _cap(cols, P.MAX_PLOT_COLUMNS, res.notes, "distribution plots")
	res.data = {"columns": [c for c in cols if _save_column_plot(df[c], c, schema.role(c), writer, c)]}


def _save_column_plot(s: pd.Series, name: str, role: ColumnRole, writer, kind: str) -> bool:
	"""One image per column, drawn from the same numbers as the report. False when it has no values."""
	chart = C.column_chart(s, role)
	if chart is None:
		return False
	if chart["kind"] == "histogram":
		writer.save(P.histogram(chart, to_float(s).dropna().to_numpy(), name), kind)
	else:
		writer.save(P.value_bars(chart, name), kind)
	return True


# ---------------------------------------------------------------------------
# Per-target analyses
# ---------------------------------------------------------------------------

def _target_summary(df, schema, target, ctx, res, writer):
	info = schema.target(target)
	y = df[target]
	data = {"task": info.task.value, "n_missing": int(y.isna().sum()), "n_classes": None,
	        "class_counts": {}, "imbalance_ratio": None, "minority_classes": {}}
	if info.task in CLASSIFICATION_TASKS:
		counts = to_labels(y).value_counts()
		total = int(counts.sum())
		data["n_classes"] = int(len(counts))
		data["class_counts"] = OrderedDict((str(k), int(v)) for k, v in counts.items())
		if len(counts) >= 1 and counts.min() > 0:
			data["imbalance_ratio"] = float(counts.max()) / float(counts.min())
		data["minority_classes"] = OrderedDict(
			(str(k), v / total * 100.0) for k, v in counts.items() if total and v / total < 0.3)
		if ctx.make_plots and len(counts):
			_save_column_plot(y, target, R.BOOLEAN if len(counts) == 2 else R.CATEGORICAL, writer, "class_counts")
	elif info.task == TaskType.REGRESSION and ctx.make_plots:
		_save_column_plot(y, target, R.NUMERIC, writer, "histogram")
	res.data = data


def _association_table(df, schema, target, ctx) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
	"""({column: test result}, notes): each feature tested against the target on its own."""
	notes: List[str] = []
	task = schema.target(target).task
	features = [c for c in schema.feature_columns(exclude=[target]) if c in df.columns]
	data = df[df[target].notna()]
	data = _sample(data, ctx.max_model_rows, ctx, notes, "association tests")
	classification = task in CLASSIFICATION_TASKS
	y_all = to_labels(data[target]) if classification else to_float(data[target])
	out, many, too_few = {}, [], []
	for c in features:
		role = schema.role(c)
		if role in (R.CATEGORICAL, R.BOOLEAN):
			x_all = to_labels(data[c])
			if role == R.CATEGORICAL and x_all.nunique(dropna=True) > MAX_LEVELS:
				many.append(c)
				continue
		else:  # NUMERIC, or DATETIME as days since the epoch
			x_all = to_float(data[c])
		mask = x_all.notna() & y_all.notna()
		x, y = x_all[mask], y_all[mask]
		if len(x) < MIN_TEST_ROWS or x.nunique() < 2 or y.nunique() < 2:
			too_few.append(c)
			continue
		if not classification:
			if role == R.CATEGORICAL:
				h, p, eps = S.kruskal_epsilon(y, x)
				out[c] = {"test": "Kruskal-Wallis", "stat": h, "p_value": p, "effect_size": eps}
			else:
				xf = boolean_to_float(data[c])[mask] if role == R.BOOLEAN else x
				rho, p = S.spearman(xf, y)
				out[c] = {"test": "Spearman", "stat": rho, "p_value": p,
				          "effect_size": abs(rho) if np.isfinite(rho) else None}
		else:
			if role in (R.CATEGORICAL, R.BOOLEAN):
				chi2, p, v = S.cramers_v(x, y)
				out[c] = {"test": "Chi-square", "stat": chi2, "p_value": p, "effect_size": v}
			else:
				h, p, eps = S.kruskal_epsilon(x, y)
				out[c] = {"test": "Kruskal-Wallis", "stat": h, "p_value": p, "effect_size": eps}
	if many:
		notes.append("more than %d levels, not tested: %s" % (MAX_LEVELS, ", ".join(many)))
	if too_few:
		notes.append("too few usable values or a single level, not tested: " + ", ".join(too_few))
	return out, notes


def _links(df, schema, target, ctx) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
	return _shared(ctx, "association", target, lambda: _association_table(df, schema, target, ctx))


def _association(df, schema, target, ctx, res, writer):
	columns, notes = _links(df, schema, target, ctx)
	res.notes.extend(notes)
	if not columns:
		raise _Skip("no feature could be tested against the target")
	res.data = {"columns": {c: dict(v, p_value=S.pnum(v["p_value"])) for c, v in columns.items()}}


def _model_data(df, schema, target, ctx, notes: List[str]) -> Tuple[pd.DataFrame, pd.Series, TaskType]:
	task = schema.target(target).task
	n_avail = int(df[target].notna().sum())
	X, y = prepare_model_data(df, schema, target, max_rows=ctx.max_model_rows, random_state=ctx.random_state)
	if ctx.max_model_rows is not None and n_avail > ctx.max_model_rows:
		notes.append("sampled %s of %s rows for modelling" % (format(len(y), ","), format(n_avail, ",")))
	if X.shape[1] == 0:
		raise _Skip("no usable feature columns")
	if len(y) < MIN_MODEL_ROWS:
		raise _Skip("too few rows with a target value (%d)" % len(y))
	if task in CLASSIFICATION_TASKS and y.nunique() < 2:
		raise _Skip("target has fewer than 2 classes after dropping missing values")
	if task == TaskType.REGRESSION and y.nunique() < 2:
		raise _Skip("target is constant after dropping missing values")
	return X, y, task


def _cv(task: TaskType, y: pd.Series, random_state: int):
	from sklearn.model_selection import KFold, StratifiedKFold
	if task in CLASSIFICATION_TASKS and y.value_counts().min() >= CV_FOLDS:
		return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)
	return KFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)


def _leakage_scores(df, schema, target, ctx) -> Dict[str, Any]:
	"""How well one decision tree predicts the target from each column alone. The result of the leakage analysis plus its notes."""
	from sklearn.model_selection import cross_val_score
	from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
	notes: List[str] = []
	X, y, task = _model_data(df, schema, target, ctx, notes)
	classification = task in CLASSIFICATION_TASKS
	kind = DecisionTreeClassifier if classification else DecisionTreeRegressor
	metric = "balanced_accuracy" if classification else "r2"
	cv = _cv(task, y, ctx.random_state)
	scores, sure, failed = {}, {}, []
	for origin, cols in _origins(X, schema).items():
		model = kind(min_samples_leaf=LEAKAGE_LEAF, random_state=ctx.random_state)
		try:
			vals = cross_val_score(model, X[cols], y, cv=cv, scoring=metric, error_score="raise")
		except ValueError as exc:
			failed.append("%s (%s)" % (origin, exc))
			continue
		scores[origin] = float(np.nanmean(vals))
		# above the threshold by more than the spread between folds
		sure[origin] = scores[origin] - float(np.nanstd(vals, ddof=1)) / math.sqrt(len(vals)) > LEAKAGE_THRESHOLD
	if failed:
		notes.append("could not score: " + "; ".join(failed))
	ordered = _sorted_desc(scores)
	# a date never gives away the answer: it is known in advance
	flagged = [c for c in ordered if sure[c] and schema.role(c) != R.DATETIME]
	return {"data": {"metric": metric, "threshold": LEAKAGE_THRESHOLD, "cv": CV_FOLDS,
	                 "scores": ordered, "flagged": flagged}, "notes": notes}


def _leakage(df, schema, target, ctx, res, writer):
	found = _shared(ctx, "leakage", target, lambda: _leakage_scores(df, schema, target, ctx))
	res.data = found["data"]
	res.notes.extend(found["notes"])


def _predict(df, schema, target, ctx) -> Tuple[Dict[str, Any], List[str]]:
	def compute():
		found = _shared(ctx, "leakage", target, lambda: _leakage_scores(df, schema, target, ctx))
		excluded = [c for c in found["data"]["flagged"] if c not in set(ctx.keep_columns)]
		links = _links(df, schema, target, ctx)[0]
		try:
			return M.run_prediction(df, schema, target, excluded, links, ctx.max_model_rows, ctx.random_state)
		except M.NotTestable as exc:
			return str(exc)
	found = _shared(ctx, "prediction", target, compute)
	if isinstance(found, str):
		raise _Skip(found)
	return found


def _prediction(df, schema, target, ctx, res, writer):
	data, notes = _predict(df, schema, target, ctx)
	res.data = data
	res.notes.extend(notes)


def _feature_importance(df, schema, target, ctx, res, writer):
	data, _ = _predict(df, schema, target, ctx)
	res.data = {"importances": _sorted_desc({m: c["drop"] for c in data["columns"] for m in c["members"]})}
	res.notes.append("loss on held-out rows when the column, together with its near-copies, is scrambled")
	if ctx.make_plots:
		shown = data["columns"][:P.MAX_PLOT_COLUMNS]
		if len(data["columns"]) > len(shown):
			res.notes.append("plot shows the top %d of %d columns" % (len(shown), len(data["columns"])))
		writer.save(P.importance_bars(shown, target, data["metric"]), "importances")


def _target_by_column(df, schema, target, ctx, res, writer):
	columns = [c for c in schema.feature_columns(exclude=[target]) if c in df.columns]
	res.data = C.target_by_column(df, schema, target, columns)


def _mutual_info(df, schema, target, ctx, res, writer):
	from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
	X, y, task = _model_data(df, schema, target, ctx, res.notes)
	if task in CLASSIFICATION_TASKS and y.value_counts().max() < 2:
		raise _Skip("every row has a different target value")
	mask = np.array([c in schema.columns and schema.role(c) in (R.CATEGORICAL, R.BOOLEAN) for c in X.columns])
	fn = mutual_info_regression if task == TaskType.REGRESSION else mutual_info_classif
	mi = fn(X.to_numpy(dtype=float), y.to_numpy(), discrete_features=mask, random_state=ctx.random_state)
	by_column = dict(zip(X.columns, mi))
	res.data = {"scores": _sorted_desc({c: max(float(by_column[e]) for e in encoded)
	                                    for c, encoded in _origins(X, schema).items()})}


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------

_NUM = (R.NUMERIC,)
_CATBOOL = (R.CATEGORICAL, R.BOOLEAN)


def get_analyses() -> List[AnalysisSpec]:
	"""Every analysis of the catalogue (contracts.py), in display order."""
	return [
		_make_spec("overview", "Dataset Overview", FLAG_ALWAYS, False, _always, _overview),
		_make_spec("missing", "Missing Values", FLAG_ALWAYS, False, _always, _missing),
		_make_spec("mixed_types", "Mixed-Type Columns", FLAG_ALWAYS, False, _always, _mixed_types),
		_make_spec("feature_stats", "Feature Statistics", FLAG_STATS, False, _always, _feature_stats),
		_make_spec("categorical_summary", "Categorical Summary", FLAG_ALWAYS, False,
		           _need(_CATBOOL, "no categorical or boolean columns", include_targets=True), _categorical_summary),
		_make_spec("datetime_summary", "Datetime Summary", FLAG_ALWAYS, False,
		           _need((R.DATETIME,), "no datetime columns", include_targets=True), _datetime_summary),
		_make_spec("text_summary", "Text Summary", FLAG_ALWAYS, False,
		           _need((R.TEXT,), "no text columns", include_targets=True), _text_summary),
		_make_spec("scaling", "Feature Scaling", FLAG_STATS, False,
		           _need(_NUM, "no numeric columns"), _scaling),
		_make_spec("outliers", "Outliers", FLAG_OUTLIERS, False,
		           _need(_NUM, "no numeric columns", include_targets=True), _outliers),
		_make_spec("normality", "Normality Tests", FLAG_STATS, False,
		           _need(_NUM, "no numeric columns", include_targets=True), _normality),
		_make_spec("correlation", "Correlation", FLAG_STATS, False,
		           _need((R.NUMERIC, R.BOOLEAN), "needs at least 2 numeric or boolean columns", 2), _correlation),
		_make_spec("categorical_association", "Categorical Association", FLAG_STATS, False,
		           _need(_CATBOOL, "needs at least 2 categorical or boolean columns", 2), _categorical_association),
		_make_spec("vif", "Multicollinearity (VIF)", FLAG_STATS, False,
		           _need(_NUM, "needs at least 2 numeric columns", 2), _vif),
		_make_spec("covariance", "Covariance Matrix", FLAG_STATS, False,
		           _need(_NUM, "needs at least 2 numeric columns", 2), _covariance),
		_make_spec("dimensionality", "Dimensionality (PCA / t-SNE)", FLAG_STATS, False,
		           _need(_NUM, "needs at least 2 numeric columns", 2), _dimensionality),
		_make_spec("distribution_plots", "Distribution Plots", FLAG_PLOTS, False,
		           _need((R.NUMERIC, R.CATEGORICAL, R.BOOLEAN), "no numeric, categorical or boolean columns",
		                 include_targets=True), _distribution_plots),
		_make_spec("column_charts", "Column Charts", FLAG_ALWAYS, False,
		           _need((R.NUMERIC, R.CATEGORICAL, R.BOOLEAN, R.DATETIME), "no column with values to draw",
		                 include_targets=True), _column_charts),
		_make_spec("target_summary", "Target Summary", FLAG_ALWAYS, True,
		           _target_summary_applicable, _target_summary),
		_make_spec("association", "Feature-Target Association", FLAG_STATS, True,
		           _per_target_applicable, _association),
		_make_spec("leakage", "Target Leakage", FLAG_LEAKAGE, True, _per_target_applicable, _leakage),
		_make_spec("prediction", "Prediction Test", FLAG_STATS, True, _per_target_applicable, _prediction),
		_make_spec("target_by_column", "Target by Column", FLAG_ALWAYS, True,
		           _per_target_applicable, _target_by_column),
		_make_spec("feature_importance", "Feature Importance", FLAG_STATS, True,
		           _per_target_applicable, _feature_importance),
		_make_spec("mutual_info", "Mutual Information", FLAG_STATS, True, _per_target_applicable, _mutual_info),
	]
