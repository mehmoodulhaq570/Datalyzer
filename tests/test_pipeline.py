"""Tests for datalyzer.pipeline and datalyzer.console_report using fake stage modules."""

import io
import json
import os
import pickle
import sys
import types

import pandas as pd
import pytest
from rich.console import Console

import datalyzer
from datalyzer import pipeline
from datalyzer.console_report import render_console
from datalyzer.contracts import (
	FLAG_ALWAYS,
	FLAG_LEAKAGE,
	FLAG_OUTLIERS,
	FLAG_STATS,
	SEVERITY_CRITICAL,
	SEVERITY_INFO,
	SEVERITY_WARNING,
	STATUS_FAILED,
	STATUS_OK,
	STATUS_SKIPPED,
	AnalysisResult,
	AnalysisSpec,
	ColumnInfo,
	ColumnRole,
	DatasetSchema,
	Finding,
	LoadedData,
	Results,
	RunOptions,
	TargetInfo,
	TaskType,
	SchemaOverrides,
	UnknownColumnError,
)


# ---------------------------------------------------------------------------
# Fake stage modules
# ---------------------------------------------------------------------------

class DataLoadError(Exception):
	pass


def _ok_spec(name, flag=FLAG_ALWAYS, per_target=False, calls=None, applicable=None, raises=None):
	def run(df, schema, target, ctx):
		if calls is not None:
			calls.append((name, target))
		if raises is not None:
			raise raises
		return AnalysisResult(name=name, title=name.title(), status=STATUS_OK, target=target,
		                      data={"n": len(df)})
	return AnalysisSpec(name=name, title=name.title(), flag=flag, per_target=per_target,
	                    applicable=applicable or (lambda schema, target: None), run=run)


class Fakes:
	def __init__(self, monkeypatch):
		self.load_calls = 0
		self.specs = []
		self.report_calls = []
		df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "x"], "y": [0, 1, 0], "z": [1.0, 2.0, 3.5]})

		loader = types.ModuleType("datalyzer.loader")
		loader.DataLoadError = DataLoadError

		def load_data(path, options=None):
			self.load_calls += 1
			if not os.path.exists(path):
				raise DataLoadError("no such file: " + path)
			return LoadedData(df=df.copy(), path=path, file_format="csv", encoding="utf-8", sep=",",
			                  warnings=["loader warning"])
		loader.load_data = load_data
		loader.list_sheets = lambda path: ["Sheet1", "Data"]

		schema = types.ModuleType("datalyzer.schema")

		def infer_schema(frame, targets=None, overrides=None):
			cols = {c: ColumnInfo(name=c, role=ColumnRole.NUMERIC, dtype=str(frame[c].dtype),
			                      n_unique=int(frame[c].nunique()), missing_pct=0.0, reason="numbers")
			        for c in frame.columns}
			tinfo = [TargetInfo(name=t, task=TaskType.BINARY, n_missing=0, n_classes=2, reason="two values")
			         for t in (targets or []) if t in frame.columns]
			return DatasetSchema(columns=cols, targets=tinfo, n_rows=len(frame), n_cols=frame.shape[1],
			                     warnings=["schema warning"])
		schema.infer_schema = infer_schema
		schema.apply_schema = lambda frame, sch: frame.copy()
		schema.schema_table = lambda sch: [
			{"column": c, "role": i.role.value, "dtype": i.dtype, "unique": i.n_unique,
			 "missing_pct": i.missing_pct, "reason": i.reason, "overridden": False,
			 "is_target": c in sch.target_names} for c, i in sch.columns.items()]

		analyses = types.ModuleType("datalyzer.analyses")
		analyses.get_analyses = lambda: list(self.specs)

		advisor = types.ModuleType("datalyzer.advisor")
		advisor.advise = lambda results: ([Finding(SEVERITY_WARNING, "x", "msg", "rec")], 77)

		report = types.ModuleType("datalyzer.report")

		def write_html(results, output_dir):
			self.report_calls.append("html")
			p = os.path.join(output_dir, "report.html")
			open(p, "w").close()
			return p

		def write_json(results, output_dir):
			self.report_calls.append("json")
			p = os.path.join(output_dir, "summary.json")
			open(p, "w").close()
			return p
		report.write_html = write_html
		report.write_json = write_json
		report.write_pdf = lambda html_path: None

		for name, mod in (("loader", loader), ("schema", schema), ("analyses", analyses),
		                  ("advisor", advisor), ("report", report)):
			monkeypatch.setitem(sys.modules, "datalyzer." + name, mod)
			monkeypatch.setattr(datalyzer, name, mod, raising=False)
		self.loader, self.report = loader, report


@pytest.fixture
def fakes(monkeypatch):
	return Fakes(monkeypatch)


@pytest.fixture
def data_file(tmp_path):
	p = tmp_path / "data.csv"
	p.write_text("a,b,y,z\n1,x,0,1\n")
	return str(p)


def _opts(path, tmp_path, **kw):
	kw.setdefault("output_dir", str(tmp_path / "out"))
	kw.setdefault("use_cache", False)
	kw.setdefault("report", False)
	return RunOptions(path=path, **kw)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def test_dataset_level_once_per_target_for_each_target(fakes, data_file, tmp_path):
	calls = []
	fakes.specs = [_ok_spec("overview", calls=calls),
	               _ok_spec("target_summary", per_target=True, calls=calls)]
	steps = []
	res = pipeline.run_pipeline(_opts(data_file, tmp_path, targets=["y", "a"]), on_step=steps.append)
	assert calls == [("overview", None), ("target_summary", "y"), ("target_summary", "a")]
	assert [(r.name, r.target, r.status) for r in res.analyses] == [
		("overview", None, STATUS_OK), ("target_summary", "y", STATUS_OK), ("target_summary", "a", STATUS_OK)]
	assert "Overview" in steps and "Target_Summary [y]" in steps
	assert res.findings[0].message == "msg" and res.readiness_score == 77
	assert res.source["path"] == data_file and "df" not in res.source
	assert res.source["warnings"] == ["loader warning"]
	assert res.timestamp and res.runtime_seconds >= 0


def test_flags_filter_specs(fakes, data_file, tmp_path):
	calls = []
	fakes.specs = [_ok_spec("overview", calls=calls), _ok_spec("normality", FLAG_STATS, calls=calls),
	               _ok_spec("outliers", FLAG_OUTLIERS, calls=calls),
	               _ok_spec("leakage", FLAG_LEAKAGE, per_target=True, calls=calls)]
	res = pipeline.run_pipeline(_opts(data_file, tmp_path, targets=["y"], stats=False, leakage=False))
	assert calls == [("overview", None), ("outliers", None)]
	assert {r.name for r in res.analyses} == {"overview", "outliers"}


def test_not_applicable_is_skipped_with_reason(fakes, data_file, tmp_path):
	calls = []
	fakes.specs = [_ok_spec("vif", FLAG_STATS, calls=calls, applicable=lambda s, t: "needs 2 numeric columns"),
	               _ok_spec("overview", calls=calls)]
	res = pipeline.run_pipeline(_opts(data_file, tmp_path))
	assert calls == [("overview", None)]
	skipped = res.get("vif")
	assert skipped.status == STATUS_SKIPPED and skipped.reason == "needs 2 numeric columns"
	assert [r.name for r in res.analyses] == ["vif", "overview"]  # catalogue order kept


def test_failing_analysis_does_not_stop_run(fakes, data_file, tmp_path):
	calls = []
	fakes.specs = [_ok_spec("boom", calls=calls, raises=ValueError("bad data")),
	               _ok_spec("overview", calls=calls),
	               _ok_spec("leakage", FLAG_LEAKAGE, per_target=True, calls=calls, raises=RuntimeError("x"))]
	res = pipeline.run_pipeline(_opts(data_file, tmp_path, targets=["y"]))
	assert res.get("boom").status == STATUS_FAILED
	assert res.get("boom").reason == "ValueError: bad data"
	assert res.ok("overview") is not None
	assert res.get("leakage", "y").status == STATUS_FAILED and res.get("leakage", "y").target == "y"


def test_outputs_only_with_report(fakes, data_file, tmp_path):
	fakes.specs = [_ok_spec("overview")]
	res = pipeline.run_pipeline(_opts(data_file, tmp_path, report=False))
	assert res.outputs == {} and fakes.report_calls == []
	res = pipeline.run_pipeline(_opts(data_file, tmp_path, report=True))
	assert set(res.outputs) == {"html", "json"}  # pdf None -> omitted
	assert fakes.report_calls == ["html", "json"]


def test_profiling_mode_skips_per_target_specs(fakes, data_file, tmp_path):
	calls = []
	fakes.specs = [_ok_spec("overview", calls=calls), _ok_spec("target_summary", per_target=True, calls=calls)]
	res = pipeline.run_pipeline(_opts(data_file, tmp_path, targets=[]))
	assert calls == [("overview", None)]
	assert [r.name for r in res.analyses] == ["overview"]


def test_data_load_error_propagates(fakes, tmp_path):
	with pytest.raises(DataLoadError):
		pipeline.run_pipeline(_opts(str(tmp_path / "missing.csv"), tmp_path))


def _plot_spec(name, file_name):
	def run(df, schema, target, ctx):
		os.makedirs(ctx.plots_dir, exist_ok=True)
		with open(os.path.join(ctx.plots_dir, file_name), "wb") as f:
			f.write(b"png")
		return AnalysisResult(name=name, title=name, status=STATUS_OK, plots=["plots/" + file_name])
	return AnalysisSpec(name=name, title=name, flag=FLAG_ALWAYS, per_target=False,
	                    applicable=lambda schema, target: None, run=run)


def test_only_images_the_tool_wrote_are_removed(fakes, data_file, tmp_path):
	plots = tmp_path / "out" / "plots"
	plots.mkdir(parents=True)
	(plots / "holiday.png").write_bytes(b"mine")
	fakes.specs = [_plot_spec("a", "a__x.png")]
	pipeline.run_pipeline(_opts(data_file, tmp_path))
	fakes.specs = [_plot_spec("b", "b__x.png")]
	pipeline.run_pipeline(_opts(data_file, tmp_path))
	assert sorted(p.name for p in plots.iterdir()) == ["b__x.png", "holiday.png"]
	assert (plots / "holiday.png").read_bytes() == b"mine"


def test_edited_manifest_cannot_delete_files_elsewhere(fakes, data_file, tmp_path):
	out = tmp_path / "out"
	(out / "plots").mkdir(parents=True)
	victim = tmp_path / "victim.png"
	victim.write_bytes(b"x")
	names = ["../../victim.png", str(victim), "..\\..\\victim.png", 3, None]
	(out / pipeline.MANIFEST).write_text(json.dumps({"plots": names}))
	fakes.specs = [_ok_spec("overview")]
	pipeline.run_pipeline(_opts(data_file, tmp_path))
	assert victim.exists()


def test_unreadable_file_keeps_previous_images(fakes, data_file, tmp_path):
	fakes.specs = [_plot_spec("a", "a__x.png")]
	pipeline.run_pipeline(_opts(data_file, tmp_path))
	with pytest.raises(DataLoadError):
		pipeline.run_pipeline(_opts(str(tmp_path / "missing.csv"), tmp_path))
	assert (tmp_path / "out" / "plots" / "a__x.png").exists()


def test_cache_hit_returns_cached_results(fakes, data_file, tmp_path):
	calls = []
	fakes.specs = [_ok_spec("overview", calls=calls)]
	opts = _opts(data_file, tmp_path, use_cache=True, report=True)
	first = pipeline.run_pipeline(opts)
	assert first.source["from_cache"] is False
	key = pipeline.cache_key(opts)
	assert os.path.isfile(os.path.join(pipeline.cache_dir(), key + ".pkl"))
	assert not os.path.exists(os.path.join(opts.output_dir, ".cache"))  # never in a folder people share

	second = pipeline.run_pipeline(opts)
	assert calls == [("overview", None)] and fakes.load_calls == 1
	assert second.source["from_cache"] is True
	assert [r.name for r in second.analyses] == ["overview"]

	# Missing report outputs are regenerated from the cached results.
	os.remove(second.outputs["html"])
	third = pipeline.run_pipeline(opts)
	assert os.path.exists(third.outputs["html"]) and fakes.load_calls == 1

	# Different relevant options -> different key -> recompute.
	pipeline.run_pipeline(_opts(data_file, tmp_path, use_cache=True, targets=["y"]))
	assert fakes.load_calls == 2


def test_cache_key_depends_on_file_identity_and_options(data_file, tmp_path):
	base = _opts(data_file, tmp_path)
	assert pipeline.cache_key(base) == pipeline.cache_key(_opts(data_file, tmp_path, report=True))
	assert pipeline.cache_key(base) != pipeline.cache_key(_opts(data_file, tmp_path, stats=False))
	key_before = pipeline.cache_key(base)
	with open(data_file, "a") as f:
		f.write("3,x,0,4\n")
	assert pipeline.cache_key(base) != key_before
	assert pipeline.cache_key(_opts(str(tmp_path / "nope.csv"), tmp_path)) is None


def test_cache_from_older_version_is_not_reused(fakes, data_file, tmp_path, monkeypatch):
	fakes.specs = [_ok_spec("overview")]
	opts = _opts(data_file, tmp_path, use_cache=True)
	current = pipeline.CACHE_VERSION
	assert current >= 2  # version 1 caches hold results from before the loader fixes
	monkeypatch.setattr(pipeline, "CACHE_VERSION", current - 1)
	pipeline.run_pipeline(opts)
	monkeypatch.setattr(pipeline, "CACHE_VERSION", current)
	res = pipeline.run_pipeline(opts)
	assert res.source["from_cache"] is False and fakes.load_calls == 2


def test_corrupt_cache_is_ignored(fakes, data_file, tmp_path):
	calls = []
	fakes.specs = [_ok_spec("overview", calls=calls)]
	opts = _opts(data_file, tmp_path, use_cache=True)
	key = pipeline.cache_key(opts)
	cache_dir = pipeline.cache_dir()
	os.makedirs(cache_dir, exist_ok=True)
	with open(os.path.join(cache_dir, key + ".pkl"), "wb") as f:
		f.write(b"not a pickle")
	res = pipeline.run_pipeline(opts)
	assert calls == [("overview", None)] and res.source["from_cache"] is False
	with open(os.path.join(cache_dir, key + ".pkl"), "rb") as f:
		assert isinstance(pickle.load(f), Results)  # rewritten with a valid cache


def test_cached_run_rewrites_the_report_of_another_file(fakes, data_file, tmp_path):
	"""A, then B, then A again into one folder: the report must be A's."""
	other = tmp_path / "other.csv"
	other.write_text("a,b,y,z\n1,x,0,1\n2,x,0,1\n")
	fakes.specs = [_ok_spec("overview")]
	for path in (data_file, str(other), data_file):
		res = pipeline.run_pipeline(_opts(path, tmp_path, use_cache=True, report=True))
	assert res.source["from_cache"] is True
	assert fakes.report_calls.count("html") == 3


def test_cache_is_not_used_when_another_run_replaced_its_images(fakes, data_file, tmp_path):
	other = tmp_path / "other.csv"
	other.write_text("a,b,y,z\n1,x,0,1\n2,x,0,1\n")
	fakes.specs = [_plot_spec("a", "a__x.png")]
	first = _opts(data_file, tmp_path, use_cache=True)
	pipeline.run_pipeline(first)
	assert pipeline.run_pipeline(first).source["from_cache"] is True
	pipeline.run_pipeline(_opts(str(other), tmp_path, use_cache=True))
	assert pipeline.run_pipeline(first).source["from_cache"] is False


def test_cache_folder_is_trimmed(fakes, data_file, tmp_path, monkeypatch):
	monkeypatch.setattr(pipeline, "MAX_CACHE_FILES", 2)
	fakes.specs = [_ok_spec("overview")]
	for flag in ("stats", "outliers", "leakage"):
		pipeline.run_pipeline(_opts(data_file, tmp_path, use_cache=True, **{flag: False}))
	assert len([f for f in os.listdir(pipeline.cache_dir()) if f.endswith(".pkl")]) == 2


def test_strict_names_stop_the_run_with_a_suggestion(fakes, data_file, tmp_path):
	calls = []
	fakes.specs = [_ok_spec("overview", calls=calls)]
	with pytest.raises(UnknownColumnError) as e:
		pipeline.run_pipeline(_opts(data_file, tmp_path, targets=["Y"], strict=True))
	assert e.value.suggestion == "y" and calls == []
	with pytest.raises(UnknownColumnError):
		pipeline.run_pipeline(_opts(data_file, tmp_path, strict=True, overrides=SchemaOverrides(id_cols=["nope"])))
	pipeline.run_pipeline(_opts(data_file, tmp_path, targets=["Y"]))  # the Python API still only warns
	assert calls == [("overview", None)]


def test_pdf_only_on_request(fakes, data_file, tmp_path):
	fakes.specs = [_ok_spec("overview")]
	res = pipeline.run_pipeline(_opts(data_file, tmp_path, report=True))
	assert res.source["pipeline_warnings"] == []
	res = pipeline.run_pipeline(_opts(data_file, tmp_path, report=True, pdf=True))
	assert "Chrome" in res.source["pipeline_warnings"][0] and "html" in res.outputs


def test_no_cache_option_never_reads_cache(fakes, data_file, tmp_path):
	fakes.specs = [_ok_spec("overview")]
	pipeline.run_pipeline(_opts(data_file, tmp_path, use_cache=True))
	pipeline.run_pipeline(_opts(data_file, tmp_path, use_cache=False))
	assert fakes.load_calls == 2


# ---------------------------------------------------------------------------
# Console rendering
# ---------------------------------------------------------------------------

def _schema():
	cols = {c: ColumnInfo(name=c, role=r, dtype="float64", n_unique=5, missing_pct=1.5, reason="because")
	        for c, r in [("a", ColumnRole.NUMERIC), ("b", ColumnRole.CATEGORICAL), ("y", ColumnRole.BOOLEAN),
	                     ("when", ColumnRole.DATETIME), ("note", ColumnRole.TEXT)]}
	cols["a"].overridden = True
	return DatasetSchema(columns=cols, targets=[TargetInfo("y", TaskType.BINARY, 0, 2, "two classes"),
	                                             TargetInfo("a", TaskType.REGRESSION, 1, None, "numeric")],
	                     n_rows=100, n_cols=5, ignored=["junk"], warnings=["Target 'q' not found"])


CATALOGUE = {
	"overview": {"rows": 100, "cols": 5, "memory_mb": 0.12345, "duplicate_rows": 3,
	             "role_counts": {"numeric": 1, "categorical": 1}},
	"missing": {"columns": {"a": {"count": 2, "pct": 2.0, "suggested_imputation": "median"}}},
	"mixed_types": {"columns": ["b"]},
	"feature_stats": {"rows": [{"column": "c%d" % i, "role": "numeric", "count": 100, "missing_pct": 0.0,
	                            "unique": 50, "mean": 1.23456, "std": float("nan"), "min": 0, "max": 9,
	                            "top": None, "top_freq": None} for i in range(30)]},
	"categorical_summary": {"columns": {"b": {"n_unique": 3, "top": [{"value": "x", "count": 50, "pct": 50.0}]}}},
	"datetime_summary": {"columns": {"when": {"min": "2020-01-01", "max": "2021-01-01", "span_days": 366,
	                                          "missing_pct": 0.0}}},
	"text_summary": {"columns": {"note": {"avg_length": 12.5, "max_length": 80, "top_words": [["hello", 4], "odd"]}}},
	"scaling": {"columns": {"a": {"min": 0, "max": 5e7, "range": 5e7}}},
	"outliers": {"method": "zscore>3", "columns": {"a": {"count": 4, "pct": 4.0, "examples": [100, 200]}}},
	"normality": {"columns": {"a": {"skew": 0.1, "kurtosis": 3.2, "shapiro_p": 0.5, "dagostino_p": 0.4,
	                                "ks_p": None, "is_normal": True}}},
	"correlation": {"method": "spearman", "high_pairs": [{"a": "a", "b": "z", "value": 0.95}], "threshold": 0.9},
	"categorical_association": {"method": "cramers_v", "high_pairs": [], "threshold": 0.8},
	"vif": {"columns": {"a": 12.0, "z": 1.1}},
	"covariance": {"path": "covariance_matrix.csv"},
	"dimensionality": {"explained_variance": [0.6, 0.3, 0.1], "n_components_90": 2},
	"distribution_plots": {"columns": ["a", "b"]},
}
TARGET_CATALOGUE = {
	"target_summary": {"task": "binary", "n_missing": 0, "n_classes": 2, "class_counts": {0: 80, 1: 20},
	                   "imbalance_ratio": 4.0, "minority_classes": {1: 20.0}},
	"association": {"columns": {"a": {"test": "kruskal", "stat": 3.2, "p_value": 0.01, "effect_size": None},
	                            "b": {"test": "chi2", "stat": "weird", "p_value": None, "effect_size": 0.3}}},
	"leakage": {"metric": "balanced_accuracy", "threshold": 0.95, "cv": 3, "scores": {"a": 0.99, "b": 0.5},
	            "flagged": ["a"]},
	"feature_importance": {"importances": {"a": 0.7, "b": 0.3}},
	"sensitivity": {"importances": {"a": 0.2}},
	"mutual_info": {"scores": {"a": 0.1, "b": None}},
}


def _capture(results):
	buf = io.StringIO()
	render_console(results, console=Console(file=buf, width=120, force_terminal=False, color_system=None))
	return buf.getvalue()


def test_render_every_catalogue_analysis():
	res = Results(source={"path": "d.csv", "file_format": "csv", "encoding": "utf-8", "sep": ",",
	                      "warnings": ["w1"], "truncated": True, "renamed_columns": {"A ": "A"}},
	              schema=_schema(), readiness_score=64, runtime_seconds=1.5,
	              outputs={"html": "reports/report.html"})
	for name, data in CATALOGUE.items():
		res.add(AnalysisResult(name=name, title=name.replace("_", " ").title(), status=STATUS_OK, data=data,
		                       plots=["plots/x.png"], notes=["sampled"]))
	for target in ("y", "a"):
		for name, data in TARGET_CATALOGUE.items():
			res.add(AnalysisResult(name=name, title=name.title(), status=STATUS_OK, target=target, data=data))
	res.add(AnalysisResult(name="brand_new", title="Brand New", status=STATUS_OK, data={"k": [1, 2], "m": {"x": 1}}))
	res.add(AnalysisResult(name="vif", title="VIF bad", status=STATUS_OK, data={"columns": "garbage"}))
	res.findings = [Finding(SEVERITY_CRITICAL, "leakage", "Leaky [a]", "Drop it", ["a"], "y"),
	                Finding(SEVERITY_WARNING, "missing", "Missing", "Impute"),
	                Finding(SEVERITY_INFO, "id", "Id col", "Ignore"),
	                Finding("strange", "x", "Other", "")]
	out = _capture(res)
	for text in ("Dataset", "Data Understanding", "Target: y", "Target: a", "Leaky [a]", "Drop it",
	             "SUMMARY", "64/100", "… 10 more", "Brand New", "spearman", "report.html"):
		assert text.lower() in out.lower(), text


def test_render_skipped_and_failed():
	res = Results(source={}, schema=_schema())
	res.add(AnalysisResult(name="vif", title="VIF", status=STATUS_SKIPPED, reason="too few columns"))
	res.add(AnalysisResult(name="leakage", title="Leakage", status=STATUS_FAILED, target="y",
	                       reason="ValueError: boom"))
	out = _capture(res)
	assert "Skipped / Failed" in out and "too few columns" in out and "ValueError: boom" in out


def test_render_empty_results():
	out = _capture(Results(source={}, schema=DatasetSchema(columns={}, targets=[], n_rows=0, n_cols=0)))
	assert "SUMMARY" in out and "profiling" in out


def test_render_survives_odd_objects():
	res = Results(source=None, schema=None)
	res.analyses = [None, AnalysisResult(name="overview", title="Overview", status=STATUS_OK, data=None)]
	res.findings = None
	out = _capture(res)
	assert "SUMMARY" in out


def test_render_uses_shared_console_by_default(monkeypatch):
	import datalyzer.config as config
	buf = io.StringIO()
	monkeypatch.setattr(config, "console", Console(file=buf, width=100))
	render_console(Results(source={"path": "p.csv"}, schema=_schema()))
	assert "p.csv" in buf.getvalue()
