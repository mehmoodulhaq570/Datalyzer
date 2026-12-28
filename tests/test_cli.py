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
	UnknownColumnError,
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
	args = cli.build_parser().parse_intermixed_args(argv)
	return cli.options_from_args(args)


# ---------------------------------------------------------------------------
# Argument mapping
# ---------------------------------------------------------------------------

def test_no_flags_runs_every_check_and_the_report():
	opts = _opts(["data.csv"])
	assert opts.targets == []
	assert all([opts.stats, opts.outliers, opts.leakage, opts.imbalance, opts.report, opts.strict])
	assert not opts.plots and not opts.pdf  # extra files only on request
	assert opts.output_dir == "reports" and opts.use_cache is True
	assert opts.load == LoadOptions() and opts.overrides == SchemaOverrides()


def test_auto_enables_everything():
	opts = _opts(["data.csv", "y", "--stats", "--auto"])
	assert all([opts.stats, opts.outliers, opts.leakage, opts.imbalance, opts.plots, opts.report])


def test_explicit_flags_select_only_those():
	opts = _opts(["data.csv", "y1", "y2", "--stats", "--leakage"])
	assert opts.targets == ["y1", "y2"]
	assert (opts.stats, opts.leakage) == (True, True)
	assert (opts.outliers, opts.imbalance, opts.plots, opts.report) == (False, False, False, False)
	opts = _opts(["data.csv", "--outliers", "--report"])
	assert opts.outliers and opts.report and not opts.stats


def test_plots_and_pdf_add_files_without_switching_checks_off():
	opts = _opts(["data.csv", "--plots", "--pdf"])
	assert opts.plots and opts.pdf and opts.report and opts.stats and opts.leakage


def test_target_option_and_older_form_combine():
	assert _opts(["data.csv", "--target", "y"]).targets == ["y"]
	assert _opts(["--target", "y", "data.csv"]).targets == ["y"]
	assert _opts(["data.csv", "y", "-t", "y", "-t", "z z"]).targets == ["y", "z z"]


def test_type_option_maps_every_type():
	opts = _opts(["data.csv", "--type", "a=number", "--type", "b=Category", "--type", "c=date", "--type", "d=text",
		"--type", "e=id", "--type", "f=ignore", "--type", "x=y=number", "--keep", "k"])
	assert opts.overrides == SchemaOverrides(numeric_cols=["a", "x=y"], categorical_cols=["b"], datetime_cols=["c"],
		text_cols=["d"], id_cols=["e"], ignore_cols=["f"], keep_cols=["k"])


@pytest.mark.parametrize("bad", ["a", "a=", "=number", "a=integer"])
def test_wrong_type_option_is_explained(bad, capsys):
	with pytest.raises(SystemExit) as e:
		_opts(["data.csv", "--type", bad])
	assert e.value.code == 2 and "column=type" in capsys.readouterr().err


def test_overrides_task_and_loading_options():
	opts = _opts([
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
	opts = _opts(["data.csv", "y", "--max_rows", "10", "--output_dir", "res"])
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
	assert "3 rows, 2 columns" in text and "SUMMARY" not in text
	assert len(text.splitlines()) < 12


def test_details_prints_everything(out, captured):
	assert cli.main(["data.csv", "--details"]) == 0
	assert "SUMMARY" in out.getvalue() and "3 rows, 2 columns" in out.getvalue()


def test_target_taken_by_a_list_option_is_pointed_out(out, captured):
	assert cli.main(["data.csv", "--id-cols", "id", "churn"]) == 0
	assert "--target churn" in out.getvalue()


def test_unknown_column_stops_with_suggestion(out, fake_loader, monkeypatch):
	def missing(options, on_step=None):
		raise UnknownColumnError("chrun", "churn", ["id", "churn"])
	monkeypatch.setattr(pipeline, "run_pipeline", missing)
	assert cli.main(["data.csv", "--target", "chrun"]) == 2
	assert 'There is no column named "chrun". Did you mean "churn"?' in out.getvalue()


def test_data_load_error_exit_code_2(out, fake_loader, tmp_path):
	code = cli.main([str(tmp_path / "missing.csv"), "--no-cache", "--output_dir", str(tmp_path / "o")])
	assert code == 2
	assert "could not be read" in out.getvalue()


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
