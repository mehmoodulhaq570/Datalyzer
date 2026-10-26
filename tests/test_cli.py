"""Tests for the argparse -> RunOptions mapping and datalyzer.cli.main exit codes."""

import io
import sys
import types

import pytest
from rich.console import Console

import datalyzer
import datalyzer.config as config
from datalyzer import cli, pipeline
from datalyzer.contracts import (
	STATUS_OK,
	AnalysisResult,
	DatasetSchema,
	LoadOptions,
	Results,
	SchemaOverrides,
	TaskType,
)


class DataLoadError(Exception):
	pass


@pytest.fixture
def out(monkeypatch):
	"""Route all console output to a buffer and return it."""
	buf = io.StringIO()
	con = Console(file=buf, width=120, force_terminal=False, color_system=None)
	monkeypatch.setattr(cli, "console", con)
	monkeypatch.setattr(config, "console", con)
	return buf


@pytest.fixture
def fake_loader(monkeypatch):
	loader = types.ModuleType("datalyzer.loader")
	loader.DataLoadError = DataLoadError

	def list_sheets(path):
		if path.endswith(".csv"):
			raise DataLoadError("not an Excel file")
		return ["Sales", "Costs"]
	loader.list_sheets = list_sheets
	loader.load_data = lambda path, options=None: (_ for _ in ()).throw(DataLoadError("cannot read " + path))
	monkeypatch.setitem(sys.modules, "datalyzer.loader", loader)
	monkeypatch.setattr(datalyzer, "loader", loader, raising=False)
	return loader


@pytest.fixture
def captured(monkeypatch, fake_loader):
	"""Replace run_pipeline with a recorder that returns a tiny Results."""
	seen = {}

	def fake_run(options, on_step=None):
		seen["options"] = options
		if on_step:
			on_step("Overview")
		res = Results(source={"path": options.path}, schema=DatasetSchema(columns={}, targets=[], n_rows=3, n_cols=2))
		res.add(AnalysisResult(name="overview", title="Overview", status=STATUS_OK, data={"rows": 3, "cols": 2}))
		return res
	monkeypatch.setattr(pipeline, "run_pipeline", fake_run)
	return seen


def _opts(argv):
	args = cli.build_parser().parse_args(argv)
	return cli.options_from_args(args)


# ---------------------------------------------------------------------------
# Argument mapping
# ---------------------------------------------------------------------------

def test_no_flags_enables_everything():
	opts, defaulted = _opts(["data.csv"])
	assert defaulted is True
	assert opts.targets == []
	assert all([opts.stats, opts.outliers, opts.leakage, opts.imbalance, opts.plots, opts.report])
	assert opts.output_dir == "reports" and opts.use_cache is True
	assert opts.load == LoadOptions() and opts.overrides == SchemaOverrides()


def test_auto_enables_everything_without_default_message():
	opts, defaulted = _opts(["data.csv", "y", "--stats", "--auto"])
	assert defaulted is False
	assert all([opts.stats, opts.outliers, opts.leakage, opts.imbalance, opts.plots, opts.report])


def test_explicit_flags_select_only_those():
	opts, defaulted = _opts(["data.csv", "y1", "y2", "--stats", "--leakage"])
	assert defaulted is False
	assert opts.targets == ["y1", "y2"]
	assert (opts.stats, opts.leakage) == (True, True)
	assert (opts.outliers, opts.imbalance, opts.plots, opts.report) == (False, False, False, False)
	opts, _ = _opts(["data.csv", "--outliers", "--report"])
	assert opts.outliers and opts.report and not opts.stats


def test_report_alone_runs_all_analyses():
	opts, _ = _opts(["data.csv", "--report"])
	assert opts.report and opts.stats and opts.plots


def test_overrides_task_and_loading_options():
	opts, _ = _opts([
		"data.xlsx", "price", "--task", "regression", "--id-cols", "id", "uuid", "--cat-cols", "zip",
		"--num-cols", "n", "--date-cols", "d1", "d2", "--text-cols", "notes", "--ignore", "junk",
		"--sheet", "Sales", "--encoding", "latin-1", "--sep", ";", "--max-rows", "500",
		"--output-dir", "out", "--no-cache",
	])
	assert opts.path == "data.xlsx" and opts.targets == ["price"]
	assert opts.overrides == SchemaOverrides(
		id_cols=["id", "uuid"], categorical_cols=["zip"], numeric_cols=["n"], datetime_cols=["d1", "d2"],
		text_cols=["notes"], ignore_cols=["junk"], task=TaskType.REGRESSION)
	assert opts.load == LoadOptions(sheet="Sales", encoding="latin-1", sep=";", max_rows=500)
	assert opts.output_dir == "out" and opts.use_cache is False


def test_legacy_underscore_flags():
	opts, _ = _opts(["data.csv", "y", "--max_rows", "10", "--output_dir", "res"])
	assert opts.load.max_rows == 10 and opts.output_dir == "res"


def test_invalid_task_is_rejected():
	with pytest.raises(SystemExit):
		_opts(["data.csv", "y", "--task", "clustering"])


def test_version_flag(capsys):
	with pytest.raises(SystemExit) as e:
		cli.main(["--version"])
	assert e.value.code == 0
	assert "smart-datalyzer" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------

def test_main_runs_pipeline_and_renders(out, captured):
	code = cli.main(["data.csv", "target", "--id-cols", "id"])
	assert code == 0
	opts = captured["options"]
	assert opts.targets == ["target"] and opts.overrides.id_cols == ["id"]
	text = out.getvalue()
	assert "Running all analyses by default" in text
	assert "SUMMARY" in text


def test_main_profiling_mode_message(out, captured):
	assert cli.main(["data.csv", "--stats"]) == 0
	assert captured["options"].targets == []
	assert "profiling" in out.getvalue()


def test_data_load_error_exit_code_2(out, fake_loader, tmp_path):
	code = cli.main([str(tmp_path / "missing.csv"), "--no-cache", "--output_dir", str(tmp_path / "o")])
	assert code == 2
	assert "could not be loaded" in out.getvalue()


def test_unexpected_error_exit_code_1(out, fake_loader, monkeypatch):
	def boom(options, on_step=None):
		raise RuntimeError("kaput")
	monkeypatch.setattr(pipeline, "run_pipeline", boom)
	assert cli.main(["data.csv"]) == 1
	assert "RuntimeError: kaput" in out.getvalue()


def test_list_sheets(out, fake_loader, captured):
	assert cli.main(["book.xlsx", "--list-sheets"]) == 0
	text = out.getvalue()
	assert "Sales" in text and "Costs" in text
	assert "options" not in captured  # pipeline never ran


def test_list_sheets_load_error(out, fake_loader):
	assert cli.main(["data.csv", "--list-sheets"]) == 2
	assert "not an Excel file" in out.getvalue()


def test_package_exports():
	assert datalyzer.main is cli.main
	assert datalyzer.run_pipeline is pipeline.run_pipeline
	assert isinstance(datalyzer.__version__, str)
	from datalyzer import core
	assert core.run_pipeline is pipeline.run_pipeline and core.Results is Results
