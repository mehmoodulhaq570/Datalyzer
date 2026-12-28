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
import difflib
import glob
import hashlib
import json
import os
import pickle
import sys
import time
import warnings
from datetime import datetime
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Tuple

from datalyzer.contracts import (
	STATUS_FAILED,
	STATUS_SKIPPED,
	AnalysisContext,
	AnalysisResult,
	AnalysisSpec,
	Results,
	RunOptions,
	UnknownColumnError,
)

__all__ = ["run_pipeline", "plan_analyses", "cache_key", "RunOptions", "Results"]

MAX_CACHE_FILES = 50
CACHE_ENV = "SMART_DATALYZER_CACHE"
MANIFEST = ".smart-datalyzer.json"  # in the output folder: which files the last run wrote there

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
	os.makedirs(output_dir, exist_ok=True)

	key = None
	if options.use_cache:
		key = cache_key(options)
		if key is not None:
			cached = _load_cache(output_dir, key)
			if cached is not None:
				step("Loading the saved result")
				return _finish_cached(cached, options, start, step)

	from datalyzer import loader
	step("Reading the file")
	loaded = loader.load_data(options.path, options.load)
	targets, overrides = _resolve_columns(loaded, options)

	from datalyzer import schema as schema_mod
	step("Understanding columns")
	sch = schema_mod.infer_schema(loaded.df, targets, overrides)
	df = schema_mod.apply_schema(loaded.df, sch)

	# Only now: a file that cannot be read must not cost the user the previous images.
	_remove_old_plots(output_dir, plots_dir)

	results = Results(source=_source_dict(loaded), schema=sch)
	results.source.setdefault("pipeline_warnings", [])

	ctx = AnalysisContext(output_dir=output_dir, plots_dir=plots_dir, make_plots=bool(options.plots),
	                      keep_columns=list(overrides.keep_cols or []))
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
	if options.report:
		step("Writing the report")
		_write_reports(results, output_dir, options.pdf)
	results.runtime_seconds = round(time.time() - start, 3)

	_write_manifest(output_dir, key, results)
	if key is not None:
		_save_cache(key, results)
	results.source["from_cache"] = False
	return results


PlanStep = Tuple[AnalysisSpec, Optional[str], Optional[AnalysisResult]]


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


@lru_cache(maxsize=1)
def _code_fingerprint() -> str:
	"""Changes whenever this package's code does, so a fix can never be hidden by a saved result."""
	h = hashlib.sha256()
	folder = os.path.dirname(os.path.abspath(__file__))
	for name in sorted(n for n in os.listdir(folder) if n.endswith(".py")):
		with open(os.path.join(folder, name), "rb") as f:
			h.update(name.encode("utf-8") + b"\0" + f.read())
	return h.hexdigest()


def cache_key(options: RunOptions) -> Optional[str]:
	"""sha256 of the file identity (abs path, size, mtime_ns) and the options that
	affect results. File contents are never read. None when the file can't be stat'ed."""
	try:
		st = os.stat(options.path)
	except OSError:
		return None
	relevant = (
		_code_fingerprint(),
		list(options.targets),
		options.stats, options.outliers, options.leakage, options.imbalance, options.plots,
		options.load,
		options.overrides,
		os.path.abspath(options.output_dir or "."),
		options.strict,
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


def _closest(name: str, available: List[str]) -> Optional[str]:
	folded = {}
	for c in available:
		folded.setdefault(str(c).strip().casefold(), str(c))
	wanted = str(name).strip().casefold()
	if wanted in folded:
		return folded[wanted]
	match = difflib.get_close_matches(wanted, list(folded), n=1, cutoff=0.6)
	return folded[match[0]] if match else None


def _resolve_columns(loaded: Any, options: RunOptions) -> Tuple[List[str], Any]:
	"""Targets and overrides with names as they are in the loaded data.

	A name as written in the file ("Price ") is accepted for its cleaned column ("Price").
	With options.strict a name that does not exist raises UnknownColumnError; otherwise it is
	left as it is and infer_schema reports it as a warning.
	"""
	available = [str(c) for c in loaded.df.columns]
	known = set(loaded.df.columns)
	renamed = getattr(loaded, "renamed_columns", None) or {}

	def resolve(names):
		out = []
		for name in names or []:
			if name not in known:
				if renamed.get(name) in known:
					name = renamed[name]
				elif options.strict:
					raise UnknownColumnError(str(name), _closest(str(name), available), available)
			if name not in out:
				out.append(name)
		return out

	lists = {f.name: resolve(getattr(options.overrides, f.name))
	         for f in dataclasses.fields(options.overrides) if f.name.endswith("_cols")}
	return resolve(options.targets), dataclasses.replace(options.overrides, **lists)


def _own_plot_names(output_dir: str) -> List[str]:
	"""PNG names the last run wrote. Only plain file names count, so an edited manifest
	can never point outside the plots folder."""
	names = _read_manifest(output_dir).get("plots")
	if not isinstance(names, list):
		return []
	return [n for n in names if isinstance(n, str) and n.lower().endswith(".png")
	        and n == os.path.basename(n) and "\\" not in n]


def _remove_old_plots(output_dir: str, plots_dir: str) -> None:
	"""Remove images written by an earlier run. Files the tool did not write are never touched."""
	for name in _own_plot_names(output_dir):
		try:
			os.remove(os.path.join(plots_dir, name))
		except OSError:
			pass


def _read_manifest(output_dir: str) -> Dict[str, Any]:
	try:
		with open(os.path.join(output_dir, MANIFEST), encoding="utf-8") as f:
			data = json.load(f)
	except (OSError, ValueError):
		return {}
	return data if isinstance(data, dict) else {}


def _write_manifest(output_dir: str, key: Optional[str], results: Results) -> None:
	plots = sorted({os.path.basename(p) for r in results.analyses for p in (r.plots or [])})
	try:
		with open(os.path.join(output_dir, MANIFEST), "w", encoding="utf-8") as f:
			json.dump({"key": key, "plots": plots}, f, indent=1)
	except OSError:
		pass  # the folder became read-only: the run itself is still fine


def _write_reports(results: Results, output_dir: str, pdf: bool = False) -> None:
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
	if html_path and pdf:
		try:
			pdf_path = report.write_pdf(html_path)
			if pdf_path is not None:
				results.outputs["pdf"] = pdf_path
			else:
				warn.append("The PDF was not written: it needs Chrome, Edge or Chromium. "
				            "You can also open report.html and print it to PDF.")
		except Exception as e:
			warn.append("PDF report failed: {}: {}".format(type(e).__name__, e))


def cache_dir() -> str:
	"""The user's own cache folder. Never the report folder: cache files are pickles, and a
	report folder received from someone else must not be able to run code."""
	custom = os.environ.get(CACHE_ENV)
	if custom:
		return custom
	home = os.path.expanduser("~")
	if sys.platform == "win32":
		base = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
	elif sys.platform == "darwin":
		base = os.path.join(home, "Library", "Caches")
	else:
		base = os.environ.get("XDG_CACHE_HOME") or os.path.join(home, ".cache")
	return os.path.join(base, "smart-datalyzer")


def _cache_path(key: str) -> str:
	return os.path.join(cache_dir(), key + ".pkl")


def _load_cache(output_dir: str, key: str) -> Optional[Results]:
	path = _cache_path(key)
	if not os.path.isfile(path):
		return None
	try:
		with open(path, "rb") as f:
			data = pickle.load(f)
	except Exception:
		return None  # corrupt / incompatible cache: just recompute
	if not isinstance(data, Results):
		return None
	files = _result_files(data, output_dir)
	if files:
		# Another file may have been analysed into this folder since: its images and tables
		# have the same names, so the ones on disk only count if this run wrote them.
		if _read_manifest(output_dir).get("key") != key or not all(os.path.exists(p) for p in files):
			return None
	return data


def _result_files(results: Results, output_dir: str) -> List[str]:
	paths = []
	for r in results.analyses:
		paths.extend(r.plots or [])
		if r.name == "covariance" and isinstance(r.data, dict) and r.data.get("path"):
			paths.append(r.data["path"])
	return [p if os.path.isabs(p) else os.path.join(output_dir, p) for p in paths]


def _save_cache(key: str, results: Results) -> None:
	path = _cache_path(key)
	tmp = "{}.{}.tmp".format(path, os.getpid())
	try:
		os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
		with open(tmp, "wb") as f:
			pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
		os.replace(tmp, path)
		_trim_cache()
	except Exception:
		try:
			if os.path.exists(tmp):
				os.remove(tmp)
		except OSError:
			pass


def _trim_cache() -> None:
	files = glob.glob(os.path.join(glob.escape(cache_dir()), "*.pkl"))
	for old in sorted(files, key=os.path.getmtime, reverse=True)[MAX_CACHE_FILES:]:
		os.remove(old)


def _finish_cached(results: Results, options: RunOptions, start: float, step) -> Results:
	output_dir = options.output_dir or "."
	results.source = dict(results.source or {})
	results.source["pipeline_warnings"] = []
	results.outputs = {}
	if options.report:
		# Always written again: the report in this folder may belong to another file.
		step("Writing the report")
		_write_reports(results, output_dir, options.pdf)
	results.source["from_cache"] = True
	results.runtime_seconds = round(time.time() - start, 3)
	return results
