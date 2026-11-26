"""
Pipeline orchestration for Smart Datalyzer.

LOAD -> UNDERSTAND -> PLAN + ANALYZE -> ADVISE -> (REPORT)

`run_pipeline` collects every analysis outcome into a single `Results` object.
Nothing here prints; the console output lives in `console_report`.

The stage modules (loader, schema, analyses, advisor, report) are imported
lazily inside functions and used as module attributes, so they can be swapped
out (e.g. by tests) through `sys.modules`.
"""

from __future__ import annotations

import dataclasses
import glob
import hashlib
import os
import pickle
import tempfile
import time
import warnings
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from datalyzer.contracts import (
	STATUS_FAILED,
	STATUS_SKIPPED,
	AnalysisContext,
	AnalysisResult,
	AnalysisSpec,
	Results,
	RunOptions,
	SchemaOverrides,
)

__all__ = ["run_pipeline", "analyze_dataframe", "plan_analyses", "cache_key", "RunOptions", "Results"]

# Bump when the shape of cached Results changes so stale caches are ignored.
CACHE_VERSION = 1

StepCallback = Optional[Callable[[str], None]]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_pipeline(options: RunOptions, on_step: StepCallback = None) -> Results:
	"""Run the full analysis pipeline and return the collected Results.

	`on_step(title)` is called before each stage / analysis (for progress UIs).
	`DataLoadError` from the loader propagates; failing analyses never stop the run.
	"""
	start = time.time()
	step = _step_fn(on_step)
	os.environ.setdefault("MPLBACKEND", "Agg")  # analyses may plot; never open windows

	output_dir = options.output_dir or "."
	plots_dir = os.path.join(output_dir, "plots")
	os.makedirs(plots_dir, exist_ok=True)

	key = None
	if options.use_cache:
		key = cache_key(options)
		if key is not None:
			cached = _load_cache(output_dir, key)
			if cached is not None:
				step("Loading cached results")
				return _finish_cached(cached, options, key, start, step)

	_clear_stale_plots(plots_dir)

	from datalyzer import loader
	step("Loading data")
	loaded = loader.load_data(options.path, options.load)

	results = _analyze(loaded.df, options, _source_dict(loaded), output_dir, plots_dir, step)
	if options.report:
		step("Writing reports")
		_write_reports(results, output_dir)
	results.runtime_seconds = round(time.time() - start, 3)

	if key is not None:
		_save_cache(output_dir, key, results)
	results.source["from_cache"] = False
	return results


PlanStep = Tuple[AnalysisSpec, Optional[str], Optional[AnalysisResult]]


def analyze_dataframe(
	df: Any,
	targets: Optional[List[str]] = None,
	overrides: Optional[SchemaOverrides] = None,
	*,
	stats: bool = True,
	outliers: bool = True,
	leakage: bool = True,
	imbalance: bool = True,
	plots: bool = False,
	output_dir: Optional[str] = None,
	on_step: StepCallback = None,
) -> Results:
	"""Analyse a DataFrame that is already in memory and return the collected Results.

	Same stages as `run_pipeline` (understand, analyse, advise) without loading a
	file, writing reports or caching. Plots are off by default. Analyses that write
	files (plots, the covariance CSV) use `output_dir`; a temporary folder is used
	when it is None. The caller's DataFrame is never modified.
	"""
	start = time.time()
	step = _step_fn(on_step)
	os.environ.setdefault("MPLBACKEND", "Agg")
	output_dir = output_dir or tempfile.mkdtemp(prefix="datalyzer_")
	plots_dir = os.path.join(output_dir, "plots")
	os.makedirs(plots_dir, exist_ok=True)

	options = RunOptions(
		path="", targets=list(targets or []), output_dir=output_dir,
		stats=stats, outliers=outliers, leakage=leakage, imbalance=imbalance, plots=plots,
		report=False, overrides=overrides or SchemaOverrides(), use_cache=False,
	)
	source = {"path": None, "file_format": "dataframe", "warnings": []}
	results = _analyze(df, options, source, output_dir, plots_dir, step)
	results.runtime_seconds = round(time.time() - start, 3)
	results.source["from_cache"] = False
	return results


def plan_analyses(specs: List[AnalysisSpec], schema: Any, options: RunOptions) -> List[PlanStep]:
	"""Plan the enabled specs in catalogue order as (spec, target, skipped_result).

	Dataset-level specs appear once with target None; per-target specs once per
	target in `schema.targets` (none in profiling mode). `skipped_result` is an
	AnalysisResult when the spec is not applicable (or its check raised), else None.
	"""
	enabled = set(options.enabled_flags())
	targets = [t.name for t in (schema.targets or [])]
	plan: List[PlanStep] = []
	for spec in specs:
		if spec.flag not in enabled:
			continue
		for target in (targets if spec.per_target else [None]):
			try:
				reason = spec.applicable(schema, target)
			except Exception as e:
				plan.append((spec, target, AnalysisResult(
					name=spec.name, title=spec.title, status=STATUS_FAILED, target=target,
					reason="applicability check failed: {}: {}".format(type(e).__name__, e))))
				continue
			if reason:
				plan.append((spec, target, AnalysisResult(
					name=spec.name, title=spec.title, status=STATUS_SKIPPED,
					target=target, reason=str(reason))))
			else:
				plan.append((spec, target, None))
	return plan


def cache_key(options: RunOptions) -> Optional[str]:
	"""sha256 of the file identity (abs path, size, mtime_ns) and the options that
	affect results. File contents are never read. None when the file can't be stat'ed."""
	try:
		st = os.stat(options.path)
	except OSError:
		return None
	relevant = (
		CACHE_VERSION,
		list(options.targets),
		options.stats, options.outliers, options.leakage, options.imbalance, options.plots,
		options.load,
		options.overrides,
		os.path.abspath(options.output_dir or "."),
	)
	h = hashlib.sha256()
	h.update("{}|{}|{}".format(os.path.abspath(options.path), st.st_size, st.st_mtime_ns).encode("utf-8"))
	h.update(repr(relevant).encode("utf-8"))
	return h.hexdigest()


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _step_fn(on_step: StepCallback) -> Callable[[str], None]:
	def step(title: str) -> None:
		if on_step is not None:
			try:
				on_step(title)
			except Exception:
				pass  # a broken progress UI must not stop the analysis
	return step


def _analyze(raw_df: Any, options: RunOptions, source: Dict[str, Any], output_dir: str,
             plots_dir: str, step: Callable[[str], None]) -> Results:
	"""UNDERSTAND -> ANALYZE -> ADVISE on a loaded DataFrame. Shared by both public entry points."""
	from datalyzer import schema as schema_mod
	step("Understanding columns")
	sch = schema_mod.infer_schema(raw_df, options.targets, options.overrides)
	df = schema_mod.apply_schema(raw_df, sch)

	results = Results(source=source, schema=sch)
	results.source.setdefault("pipeline_warnings", [])

	ctx = AnalysisContext(output_dir=output_dir, plots_dir=plots_dir, make_plots=bool(options.plots))
	from datalyzer import analyses
	for spec, target, skipped in plan_analyses(analyses.get_analyses(), sch, options):
		if skipped is not None:
			results.add(skipped)
			continue
		step(spec.title if target is None else "{} [{}]".format(spec.title, target))
		results.add(_run_one(spec, df, sch, target, ctx))

	from datalyzer import advisor
	step("Building recommendations")
	try:
		findings, score = advisor.advise(results)
		results.findings = list(findings or [])
		results.readiness_score = score
	except Exception as e:  # advice is optional; keep the analyses
		results.source["pipeline_warnings"].append(
			"Advisor failed: {}: {}".format(type(e).__name__, e))

	results.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
	return results


def _run_one(spec: AnalysisSpec, df: Any, schema: Any, target: Optional[str], ctx: AnalysisContext) -> AnalysisResult:
	try:
		with warnings.catch_warnings():
			warnings.simplefilter("ignore")
			result = spec.run(df, schema, target, ctx)
	except Exception as e:
		return AnalysisResult(
			name=spec.name, title=spec.title, status=STATUS_FAILED, target=target,
			reason="{}: {}".format(type(e).__name__, e))
	if not isinstance(result, AnalysisResult):
		return AnalysisResult(
			name=spec.name, title=spec.title, status=STATUS_FAILED, target=target,
			reason="analysis returned {} instead of AnalysisResult".format(type(result).__name__))
	if not result.name:
		result.name = spec.name
	if not result.title:
		result.title = spec.title
	if result.target is None and target is not None:
		result.target = target
	return result


def _source_dict(loaded: Any) -> Dict[str, Any]:
	if dataclasses.is_dataclass(loaded):
		items = {f.name: getattr(loaded, f.name, None) for f in dataclasses.fields(loaded)}
	else:
		items = dict(getattr(loaded, "__dict__", {}))
	items.pop("df", None)
	out: Dict[str, Any] = {}
	for k, v in items.items():
		out[k] = list(v) if isinstance(v, (list, tuple)) else (dict(v) if isinstance(v, dict) else v)
	return out


def _clear_stale_plots(plots_dir: str) -> None:
	for path in glob.glob(os.path.join(plots_dir, "*.png")):
		try:
			os.remove(path)
		except OSError:
			pass


def _write_reports(results: Results, output_dir: str) -> None:
	from datalyzer import report
	warn = results.source.setdefault("pipeline_warnings", [])
	results.outputs = {}
	html_path = None
	try:
		html_path = report.write_html(results, output_dir)
		if html_path:
			results.outputs["html"] = html_path
	except Exception as e:
		warn.append("HTML report failed: {}: {}".format(type(e).__name__, e))
	try:
		json_path = report.write_json(results, output_dir)
		if json_path:
			results.outputs["json"] = json_path
	except Exception as e:
		warn.append("JSON summary failed: {}: {}".format(type(e).__name__, e))
	if html_path:
		try:
			pdf_path = report.write_pdf(html_path)
			if pdf_path is not None:
				results.outputs["pdf"] = pdf_path
		except Exception as e:
			warn.append("PDF report failed: {}: {}".format(type(e).__name__, e))


def _cache_path(output_dir: str, key: str) -> str:
	return os.path.join(output_dir, ".cache", key + ".pkl")


def _load_cache(output_dir: str, key: str) -> Optional[Results]:
	path = _cache_path(output_dir, key)
	if not os.path.isfile(path):
		return None
	try:
		with open(path, "rb") as f:
			data = pickle.load(f)
	except Exception:
		return None  # corrupt / incompatible cache: just recompute
	if not isinstance(data, Results):
		return None
	# Plots referenced by the cached results must still exist (a later run may have cleared them).
	for r in data.analyses:
		for p in (r.plots or []):
			full = p if os.path.isabs(p) else os.path.join(output_dir, p)
			if not os.path.exists(full):
				return None
	return data


def _save_cache(output_dir: str, key: str, results: Results) -> None:
	path = _cache_path(output_dir, key)
	tmp = path + ".tmp"
	try:
		os.makedirs(os.path.dirname(path), exist_ok=True)
		with open(tmp, "wb") as f:
			pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
		os.replace(tmp, path)
	except Exception:
		try:
			if os.path.exists(tmp):
				os.remove(tmp)
		except OSError:
			pass


def _finish_cached(results: Results, options: RunOptions, key: str, start: float, step) -> Results:
	output_dir = options.output_dir or "."
	results.source = dict(results.source or {})
	results.source["pipeline_warnings"] = list(results.source.get("pipeline_warnings") or [])
	if options.report:
		outputs = results.outputs or {}
		missing = not outputs.get("html") or any(not os.path.exists(p) for p in outputs.values() if p)
		if missing:
			step("Writing reports")
			_write_reports(results, output_dir)
			results.source["from_cache"] = False
			_save_cache(output_dir, key, results)
	else:
		results.outputs = {}
	results.source["from_cache"] = True
	results.runtime_seconds = round(time.time() - start, 3)
	return results
