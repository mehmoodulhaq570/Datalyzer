"""
Shared contracts for Smart Datalyzer.

Every module builds against the types and function signatures defined here so
that loader, schema, analyses, pipeline, advisor and report can be developed
independently and plugged together.

Pipeline:
	LOAD (loader.load_data) -> UNDERSTAND (schema.infer_schema)
	-> PREPARE (prep.prepare_model_data) -> PLAN + ANALYZE (pipeline + analyses.get_analyses)
	-> ADVISE (advisor.advise) -> RENDER (console_report / report)

Module ownership and the public functions each must expose:

	datalyzer/loader.py
		load_data(path: str, options: LoadOptions | None = None) -> LoadedData
		list_sheets(path: str) -> list[str]
		class DataLoadError(Exception)

	datalyzer/schema.py
		infer_schema(df, targets: list[str] | None = None,
		             overrides: SchemaOverrides | None = None) -> DatasetSchema
		detect_task(y: pd.Series) -> tuple[TaskType, str]        # (task, reason)
		infer_column_role(s: pd.Series) -> tuple[ColumnRole, str]  # (role, reason)

	datalyzer/prep.py
		prepare_model_data(df, schema: DatasetSchema, target: str,
		                   max_rows: int | None = None, random_state: int = 42, exclude: Sequence[str] = ())
		    -> tuple[pd.DataFrame, pd.Series]
		    # X: all-numeric, no NaN, only FEATURE_ROLES columns (encoded);
		    # y: target with missing rows dropped; label-encoded for classification.

	datalyzer/analyses.py
		get_analyses() -> list[AnalysisSpec]   # the full catalogue below

	datalyzer/prediction.py                    # the `prediction` analysis: test model, groups of near-copies
	datalyzer/chart_data.py                    # `column_charts` and `target_by_column`, also drawn by plots.py

	datalyzer/pipeline.py
		run_pipeline(options: RunOptions) -> Results

	datalyzer/advisor.py
		advise(results: Results) -> tuple[list[Finding], int]  # (findings, readiness 0-100)

	datalyzer/story.py
		build_story(results: Results) -> dict                  # headline, fixes, what matters

	datalyzer/report.py
		write_html(results: Results, output_dir: str) -> str   # path to report.html
		write_json(results: Results, output_dir: str) -> str   # path to summary.json
		write_pdf(html_path: str) -> str | None                # None without Chrome, Edge or Chromium

	datalyzer/console_report.py
		render_console(results: Results) -> None               # the ONLY place that prints tables

Rules every module follows:
	* Analyses never print. They return AnalysisResult. Only console_report prints results.
	* Never use dtype checks like `dtype in ['int64', 'float64']` to pick columns.
	  Use DatasetSchema.columns_with_role(...) / DatasetSchema.feature_columns(...).
	* Never silently swallow errors. Return status="failed" with the reason instead.
	* Never modify the caller's DataFrame in place.
	* Python >= 3.9 compatible.
	* User-facing sentences live in story.py and advisor.py, not in the renderers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Column roles and task types
# ---------------------------------------------------------------------------

class ColumnRole(str, Enum):
	NUMERIC = "numeric"          # continuous or many-valued numbers (any int/float/nullable dtype)
	CATEGORICAL = "categorical"  # low-cardinality strings, or numbers with few distinct values
	BOOLEAN = "boolean"          # exactly two distinct non-null values (True/False, yes/no, 0/1)
	DATETIME = "datetime"        # datetime dtype, or strings that parse as dates in most rows
	ID = "id"                    # (almost) every value unique; an identifier, not a feature
	TEXT = "text"                # free text: long and/or high-cardinality strings
	CONSTANT = "constant"        # one distinct non-null value
	EMPTY = "empty"              # missing in more than EMPTY_THRESHOLD of rows


# Roles that may be used as model features / in statistical tests.
FEATURE_ROLES = (ColumnRole.NUMERIC, ColumnRole.CATEGORICAL, ColumnRole.BOOLEAN, ColumnRole.DATETIME)
# Roles that are always excluded from modelling.
EXCLUDED_ROLES = (ColumnRole.ID, ColumnRole.TEXT, ColumnRole.CONSTANT, ColumnRole.EMPTY)

EMPTY_THRESHOLD = 0.9


class TaskType(str, Enum):
	REGRESSION = "regression"
	BINARY = "binary"
	MULTICLASS = "multiclass"
	NONE = "none"  # profiling only, no target


@dataclass
class ColumnInfo:
	name: str
	role: ColumnRole
	dtype: str               # str(series.dtype) as loaded
	n_unique: int
	missing_pct: float       # 0-100
	reason: str              # human readable: why this role was chosen
	overridden: bool = False  # True when set by a SchemaOverrides flag


@dataclass
class TargetInfo:
	name: str
	task: TaskType
	n_missing: int
	n_classes: Optional[int]  # None for regression
	reason: str
	overridden: bool = False


@dataclass
class SchemaOverrides:
	"""User corrections from CLI flags. Column lists force a role; task forces the task."""
	id_cols: List[str] = field(default_factory=list)
	categorical_cols: List[str] = field(default_factory=list)
	numeric_cols: List[str] = field(default_factory=list)
	datetime_cols: List[str] = field(default_factory=list)
	text_cols: List[str] = field(default_factory=list)
	ignore_cols: List[str] = field(default_factory=list)  # removed from the analysis entirely
	task: Optional[TaskType] = None                        # applies to every target
	keep_cols: List[str] = field(default_factory=list)    # never left out as "gives away the answer"


@dataclass
class DatasetSchema:
	columns: Dict[str, ColumnInfo]
	targets: List[TargetInfo]
	n_rows: int
	n_cols: int
	ignored: List[str] = field(default_factory=list)
	warnings: List[str] = field(default_factory=list)  # e.g. "Target 'x' not found"

	@property
	def target_names(self) -> List[str]:
		return [t.name for t in self.targets]

	def target(self, name: str) -> TargetInfo:
		for t in self.targets:
			if t.name == name:
				return t
		raise KeyError(name)

	def role(self, col: str) -> ColumnRole:
		return self.columns[col].role

	def columns_with_role(self, *roles: ColumnRole, include_targets: bool = False) -> List[str]:
		targets = set(self.target_names)
		return [
			c for c, info in self.columns.items()
			if info.role in roles and (include_targets or c not in targets)
		]

	def feature_columns(self, exclude: Optional[List[str]] = None) -> List[str]:
		"""Columns usable as features: FEATURE_ROLES, minus targets, minus `exclude`."""
		skip = set(exclude or [])
		return [c for c in self.columns_with_role(*FEATURE_ROLES) if c not in skip]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@dataclass
class LoadOptions:
	sheet: Optional[str] = None     # Excel sheet name or index as string; None = first sheet
	encoding: Optional[str] = None  # None = auto-detect
	sep: Optional[str] = None       # None = auto-detect for delimited text
	max_rows: Optional[int] = None  # None = read everything


@dataclass
class LoadedData:
	df: Any                   # pandas.DataFrame
	path: str
	file_format: str          # "csv" | "tsv" | "xlsx" | "xls" | "parquet" | "json" | "jsonl"
	encoding: Optional[str] = None
	sep: Optional[str] = None
	sheet: Optional[str] = None
	sheets_available: List[str] = field(default_factory=list)
	renamed_columns: Dict[str, str] = field(default_factory=dict)  # original -> cleaned
	converted_columns: List[str] = field(default_factory=list)      # text columns parsed to numbers
	truncated: bool = False   # True when max_rows cut the file
	warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------

STATUS_OK = "ok"
STATUS_SKIPPED = "skipped"
STATUS_FAILED = "failed"

# Which CLI flag enables an analysis. "always" runs whenever the pipeline runs.
FLAG_ALWAYS = "always"
FLAG_STATS = "stats"
FLAG_OUTLIERS = "outliers"
FLAG_LEAKAGE = "leakage"
FLAG_IMBALANCE = "imbalance"
FLAG_PLOTS = "plots"


@dataclass
class AnalysisContext:
	output_dir: str
	plots_dir: str
	make_plots: bool = True
	random_state: int = 42
	max_model_rows: int = 10000  # sample size for model-based analyses (RF, permutation, CV)
	max_test_rows: int = 5000    # sample size for statistical tests (Shapiro etc.)
	max_plot_rows: int = 5000    # sample size for scatter/swarm/t-SNE style plots
	keep_columns: List[str] = field(default_factory=list)  # SchemaOverrides.keep_cols
	shared: Dict[str, Any] = field(default_factory=dict)   # results one analysis leaves for a later one


@dataclass
class AnalysisResult:
	name: str                    # catalogue name, e.g. "normality"
	title: str                   # display title, e.g. "Normality Tests"
	status: str                  # STATUS_OK | STATUS_SKIPPED | STATUS_FAILED
	target: Optional[str] = None  # set for per-target analyses
	data: Dict[str, Any] = field(default_factory=dict)  # JSON-serialisable (see catalogue)
	reason: Optional[str] = None  # why skipped/failed
	plots: List[str] = field(default_factory=list)      # paths relative to output_dir
	notes: List[str] = field(default_factory=list)      # e.g. "sampled 50000 of 1.2M rows"


@dataclass
class AnalysisSpec:
	name: str
	title: str
	flag: str                    # FLAG_* constant
	per_target: bool             # True: run once for every target; False: run once per dataset
	# applicable(schema, target) -> None when it can run, else the skip reason
	applicable: Callable[[DatasetSchema, Optional[str]], Optional[str]]
	# run(df, schema, target, ctx) -> AnalysisResult (never prints, never raises on bad data)
	run: Callable[[Any, DatasetSchema, Optional[str], AnalysisContext], AnalysisResult]


"""
Analysis catalogue: names and the shape of AnalysisResult.data.
analyses.get_analyses() must return exactly these (more may be added later).
Advisor, console_report and report read these keys, so keep them stable.

Dataset-level (per_target=False):
  overview            FLAG_ALWAYS
      {"rows", "cols", "memory_mb", "duplicate_rows", "role_counts": {role: n}}
  missing             FLAG_ALWAYS
      {"columns": {col: {"count", "pct", "suggested_imputation"}}}   # only columns with missing
  mixed_types         FLAG_ALWAYS
      {"columns": [col, ...]}
  feature_stats       FLAG_STATS
      {"rows": [{"column", "role", "count", "missing_pct", "unique", "mean", "std",
                 "min", "max", "top", "top_freq"}, ...]}            # None where not applicable
  categorical_summary FLAG_ALWAYS   (CATEGORICAL + BOOLEAN)
      {"columns": {col: {"n_unique", "top": [{"value", "count", "pct"}]}}}
  datetime_summary    FLAG_ALWAYS   (DATETIME)
      {"columns": {col: {"min", "max", "span_days", "missing_pct"}}}   # ISO date strings
  text_summary        FLAG_ALWAYS   (TEXT)
      {"columns": {col: {"avg_length", "max_length", "top_words": [[word, count], ...]}}}
  scaling             FLAG_STATS    (NUMERIC)
      {"columns": {col: {"min", "max", "range"}}}                    # range > 1e6 only
  outliers            FLAG_OUTLIERS (NUMERIC)
      {"method": "iqr", "columns": {col: {"count", "pct", "examples": [...], "low", "high"}}}
      # outside q1 - 1.5*IQR .. q3 + 1.5*IQR; the one outlier rule used everywhere
  normality           FLAG_STATS    (NUMERIC)
      {"columns": {col: {"skew", "kurtosis", "shapiro_p", "dagostino_p", "ks_p", "is_normal"}}}
  correlation         FLAG_STATS    (NUMERIC + BOOLEAN)
      {"method": "spearman", "high_pairs": [{"a", "b", "value"}], "threshold": 0.9,
       "matrix": {"columns": [col, ...], "values": [[float or None]]}}   # at most 12 columns: the most correlated
  categorical_association FLAG_STATS (CATEGORICAL + BOOLEAN, pairs)
      {"method": "cramers_v", "high_pairs": [{"a", "b", "value"}], "threshold": 0.8}
  vif                 FLAG_STATS    (NUMERIC)
      {"columns": {col: vif}}
  covariance          FLAG_STATS    (NUMERIC)
      {"path": "covariance_matrix.csv"}
  dimensionality      FLAG_STATS    (NUMERIC)
      {"explained_variance": [float, ...], "n_components_90": int}
  distribution_plots  FLAG_PLOTS    (PNG files: NUMERIC histogram + box, CATEGORICAL bars)
      {"columns": [col, ...]}
  column_charts       FLAG_ALWAYS   (NUMERIC, CATEGORICAL, BOOLEAN, DATETIME; targets included)
      {"columns": {col: {
          "kind": "histogram",  "scale": "linear" | "log", "edges": [n+1 floats], "counts": [n ints],
                                "median": float, "min": float, "max": float, "outliers": int
                                # edges are rounded for the axis: show min and max as the range
          "kind": "bars",       "labels": [str], "counts": [int], "other": int, "n_unique": int
                                # numeric-looking labels in numeric order, others by count; at most 12,
                                # the rest summed in "other"
          "kind": "dates",      "labels": [str], "counts": [int]   # per year / month / day, at most 24
      }}}

Per-target (per_target=True, target set):
  target_summary      FLAG_ALWAYS
      {"task", "n_missing", "n_classes", "class_counts": {cls: n}, "imbalance_ratio",
       "minority_classes": {cls: pct}}        # class fields None/{} for regression
                                              # minority = classes below 30% share; pct 0-100
  association         FLAG_STATS
      {"columns": {col: {"test", "stat", "p_value", "effect_size"}}}
      # numeric target: Spearman (numeric/bool feature), Kruskal-Wallis (categorical feature)
      # categorical target: Kruskal-Wallis (numeric feature), Chi-square + Cramer's V (categorical)
  leakage             FLAG_LEAKAGE
      {"metric": "r2" | "balanced_accuracy", "threshold": 0.95, "cv": 3,
       "scores": {col: score}, "flagged": [col, ...]}   # DATETIME columns are never flagged
  prediction          FLAG_STATS    # can the target be predicted, and from what
      {"metric": "balanced_accuracy" | "mae",
       "score", "guess", "score_std",       # held-out mean over folds; guess = same metric for a dummy
       "gain",                              # 0 = no better than guessing, 1 = perfect:
                                            # (score-guess)/(1-guess), or 1 - score/guess for mae
       "verdict": "yes" | "weak" | "no" | "unsure",
       "rows_used", "folds",
       "excluded": [col, ...],              # left out because they give away the target
       "time_column": col | None,           # a date or year feature is present: random test rows flatter the score
       "columns": [{"name", "members": [col, ...], "drop", "drop_std",
                    "status": "matters" | "repeats" | "no_link", "repeats": col | None}, ...]}
      # One entry per group of near-copies, named after its strongest member, sorted by drop.
      # drop = loss when the group is scrambled in held-out rows: accuracy (0-1), or extra error / guess for mae.
  target_by_column    FLAG_ALWAYS   # how the target differs between the values of each feature
      {"kind": "classes", "classes": [str, ...], "focus": str | None,   # focus: the "yes" class when binary
       "overall": [share per class],
       "columns": {col: {"groups": [{"label", "n", "counts": [n per class]}, ...]}}}
      {"kind": "number", "overall": median,
       "columns": {col: {"groups": [{"label", "n", "mean", "q1", "median", "q3"}, ...]}}}
      # classes: at most 5 (the rest is "Other"). groups: at most 8, natural order, numbers and dates binned
  feature_importance  FLAG_STATS
      {"importances": {col: value}}   # "drop" of the prediction analysis per column, sorted descending
  mutual_info         FLAG_STATS
      {"scores": {col: value}}        # sorted descending
"""


# ---------------------------------------------------------------------------
# Advice and results
# ---------------------------------------------------------------------------

SEVERITY_INFO = "info"
SEVERITY_WARNING = "warning"
SEVERITY_CRITICAL = "critical"


@dataclass
class Finding:
	severity: str                    # SEVERITY_*
	category: str                    # e.g. "missing", "leakage", "imbalance", "id_column"
	message: str                     # what was found
	recommendation: str              # what to do about it
	columns: List[str] = field(default_factory=list)
	target: Optional[str] = None
	# Plain-language form for the terminal and the report. A critical/warning finding with
	# a title is listed under "Fix first"; without one it only appears in the details.
	title: str = ""                  # short instruction: "Fill the gaps in income"
	short: str = ""                  # one terminal line: "12.2% missing. Fill with the median"


@dataclass
class RunOptions:
	path: str
	targets: List[str] = field(default_factory=list)  # empty = profiling only
	output_dir: str = "reports"
	stats: bool = True
	outliers: bool = True
	leakage: bool = True
	imbalance: bool = True
	plots: bool = True
	report: bool = True
	load: LoadOptions = field(default_factory=LoadOptions)
	overrides: SchemaOverrides = field(default_factory=SchemaOverrides)
	use_cache: bool = True
	strict: bool = False  # raise UnknownColumnError for a target / override column that does not exist
	pdf: bool = False     # also write report.pdf (needs Chrome, Edge or Chromium)

	def enabled_flags(self) -> List[str]:
		flags = [FLAG_ALWAYS]
		for name in (FLAG_STATS, FLAG_OUTLIERS, FLAG_LEAKAGE, FLAG_IMBALANCE, FLAG_PLOTS):
			if getattr(self, name):
				flags.append(name)
		return flags


class UnknownColumnError(ValueError):
	"""A column named by the user is not in the data. `suggestion` is the closest name or None."""

	def __init__(self, name: str, suggestion: Optional[str] = None, available: Optional[List[str]] = None):
		self.name, self.suggestion, self.available = name, suggestion, list(available or [])
		text = 'There is no column named "{}".'.format(name)
		if suggestion:
			text += ' Did you mean "{}"?'.format(suggestion)
		super().__init__(text)


@dataclass
class Results:
	source: Dict[str, Any]           # LoadedData metadata without df: path, format, sheet, warnings...
	schema: DatasetSchema
	analyses: List[AnalysisResult] = field(default_factory=list)
	findings: List[Finding] = field(default_factory=list)
	readiness_score: Optional[int] = None
	timestamp: str = ""
	runtime_seconds: float = 0.0
	outputs: Dict[str, str] = field(default_factory=dict)  # "html" / "json" / "pdf" -> path

	def add(self, result: AnalysisResult) -> None:
		self.analyses.append(result)

	def get(self, name: str, target: Optional[str] = None) -> Optional[AnalysisResult]:
		for r in self.analyses:
			if r.name == name and r.target == target:
				return r
		return None

	def ok(self, name: str, target: Optional[str] = None) -> Optional[AnalysisResult]:
		"""Like get(), but only returns results with status ok."""
		r = self.get(name, target)
		return r if r is not None and r.status == STATUS_OK else None

	def to_dict(self) -> Dict[str, Any]:
		"""JSON-safe dict (enums become their values)."""
		return _json_safe(asdict(self))


def _json_safe(obj: Any) -> Any:
	import math
	if isinstance(obj, Enum):
		return obj.value
	if isinstance(obj, dict):
		return {str(_json_safe(k)): _json_safe(v) for k, v in obj.items()}
	if isinstance(obj, (list, tuple)):
		return [_json_safe(v) for v in obj]
	if hasattr(obj, "item") and callable(obj.item):  # numpy scalars
		try:
			obj = obj.item()
		except Exception:
			return str(obj)
	if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
		return None
	if isinstance(obj, (str, int, float, bool)) or obj is None:
		return obj
	return str(obj)
