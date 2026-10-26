"""
Command line interface for Smart Datalyzer.

	smart-datalyzer data.csv                    # profile the dataset (no target)
	smart-datalyzer data.csv price              # one target
	smart-datalyzer data.xlsx y1 y2 --sheet 2   # several targets, Excel sheet

Parses arguments into RunOptions, runs the pipeline with a progress spinner and
renders the collected Results to the terminal.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence, Tuple

from datalyzer.config import console
from datalyzer.contracts import LoadOptions, RunOptions, SchemaOverrides, TaskType

ANALYSIS_FLAGS = ("stats", "outliers", "leakage", "imbalance", "plots")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_LOAD_ERROR = 2


def get_version() -> str:
	try:
		from importlib.metadata import version
		return version("smart-datalyzer")
	except Exception:
		return "dev"


def build_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(
		prog="smart-datalyzer",
		description="Smart Datalyzer - profile a dataset and check its ML readiness.",
		epilog="With no analysis flags (or with --auto) every analysis runs and a report is written. "
		       "Put list options such as --id-cols after the target columns.",
	)
	p.add_argument("file", help="Path to the dataset (CSV, TSV, TXT, XLSX/XLS, Parquet, JSON, JSONL)")
	p.add_argument("target", nargs="*",
	               help="Target column name(s), space separated. Omit to only profile the dataset")

	g = p.add_argument_group("analyses (default: all)")
	g.add_argument("--stats", action="store_true", help="Feature statistics, normality, correlation, VIF, importance")
	g.add_argument("--outliers", action="store_true", help="Detect outliers")
	g.add_argument("--leakage", action="store_true", help="Detect target leakage")
	g.add_argument("--imbalance", action="store_true", help="Check class imbalance")
	g.add_argument("--plots", action="store_true", help="Generate plots")
	g.add_argument("--report", action="store_true", help="Write HTML/JSON (and PDF if available) reports")
	g.add_argument("--auto", action="store_true", help="Run every analysis and write reports")

	s = p.add_argument_group("schema overrides")
	s.add_argument("--task", choices=[t.value for t in (TaskType.REGRESSION, TaskType.BINARY, TaskType.MULTICLASS)],
	               help="Force the task type for every target")
	s.add_argument("--id-cols", nargs="+", default=[], metavar="COL", help="Treat these columns as identifiers")
	s.add_argument("--cat-cols", nargs="+", default=[], metavar="COL", help="Treat these columns as categorical")
	s.add_argument("--num-cols", nargs="+", default=[], metavar="COL", help="Treat these columns as numeric")
	s.add_argument("--date-cols", nargs="+", default=[], metavar="COL", help="Treat these columns as dates")
	s.add_argument("--text-cols", nargs="+", default=[], metavar="COL", help="Treat these columns as free text")
	s.add_argument("--ignore", nargs="+", default=[], metavar="COL", help="Drop these columns from the analysis")

	l = p.add_argument_group("loading")
	l.add_argument("--sheet", help="Excel sheet name or 0-based index (default: first sheet)")
	l.add_argument("--list-sheets", action="store_true", help="List the sheets of an Excel file and exit")
	l.add_argument("--encoding", help="Text encoding (default: auto-detect)")
	l.add_argument("--sep", help="Column separator for delimited text (default: auto-detect)")
	l.add_argument("--max_rows", "--max-rows", dest="max_rows", type=int, default=None, metavar="N",
	               help="Read at most N rows (default: all)")

	o = p.add_argument_group("output")
	o.add_argument("--output_dir", "--output-dir", dest="output_dir", default="reports",
	               help="Directory for reports, plots and cache (default: reports)")
	o.add_argument("--no-cache", action="store_true", help="Ignore and do not write cached results")
	p.add_argument("--version", action="version", version="%(prog)s " + get_version())
	return p


def options_from_args(args: argparse.Namespace) -> Tuple[RunOptions, bool]:
	"""Map parsed arguments to RunOptions.

	No analysis flags, or --auto: every analysis runs and reports are written.
	Explicit analysis flags: only those run, reports only with --report.
	Returns (options, defaulted) where defaulted is True when no flag at all chose the analyses.
	"""
	explicit = any(getattr(args, f) for f in ANALYSIS_FLAGS)
	run_all = bool(args.auto) or not explicit
	flags = {f: run_all or bool(getattr(args, f)) for f in ANALYSIS_FLAGS}
	overrides = SchemaOverrides(
		id_cols=list(args.id_cols or []),
		categorical_cols=list(args.cat_cols or []),
		numeric_cols=list(args.num_cols or []),
		datetime_cols=list(args.date_cols or []),
		text_cols=list(args.text_cols or []),
		ignore_cols=list(args.ignore or []),
		task=TaskType(args.task) if args.task else None,
	)
	load = LoadOptions(sheet=args.sheet, encoding=args.encoding, sep=args.sep, max_rows=args.max_rows)
	options = RunOptions(
		path=args.file,
		targets=list(args.target or []),
		output_dir=args.output_dir,
		report=run_all or bool(args.report),
		load=load,
		overrides=overrides,
		use_cache=not args.no_cache,
		**flags,
	)
	return options, run_all and not args.auto


def _esc(v: object) -> str:
	return str(v).replace("[", "\\[")


def _list_sheets(loader, path: str) -> int:
	try:
		sheets = loader.list_sheets(path)
	except loader.DataLoadError as e:
		console.print("[red]❌ {}[/red]".format(_esc(e)))
		return EXIT_LOAD_ERROR
	if not sheets:
		console.print("[yellow]No sheets found (not an Excel workbook?).[/yellow]")
		return EXIT_OK
	console.print("[bold cyan]📑 Sheets in {}:[/bold cyan]".format(_esc(path)))
	for i, name in enumerate(sheets):
		console.print("  [magenta]{}[/magenta]  {}".format(i, _esc(name)))
	return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
	args = build_parser().parse_args(list(argv) if argv is not None else None)

	try:
		from datalyzer import loader
	except Exception as e:
		console.print("[red]❌ Could not import the data loader: {}: {}[/red]".format(type(e).__name__, _esc(e)))
		return EXIT_ERROR

	if args.list_sheets:
		try:
			return _list_sheets(loader, args.file)
		except Exception as e:
			console.print("[red]❌ {}: {}[/red]".format(type(e).__name__, _esc(e)))
			return EXIT_ERROR

	options, defaulted = options_from_args(args)
	if defaulted:
		console.print("[bold yellow]⚠ No analysis flags provided. Running all analyses by default...[/bold yellow]")
	if not options.targets:
		console.print("[cyan]ℹ No target column given: profiling the dataset only.[/cyan]")

	from datalyzer.console_report import render_console
	from datalyzer.pipeline import run_pipeline

	try:
		with console.status("[bold cyan]Starting...[/bold cyan]", spinner="dots") as status:
			def on_step(title: str) -> None:
				status.update("[bold cyan]⏳ {}...[/bold cyan]".format(_esc(title)))
			results = run_pipeline(options, on_step=on_step)
	except loader.DataLoadError as e:
		console.print("[red]❌ Dataset could not be loaded: {}[/red]".format(_esc(e)))
		return EXIT_LOAD_ERROR
	except KeyboardInterrupt:
		console.print("[red]Interrupted.[/red]")
		return 130
	except Exception as e:
		console.print("[red]❌ Unexpected error: {}: {}[/red]".format(type(e).__name__, _esc(e)))
		return EXIT_ERROR

	try:
		render_console(results)
	except Exception as e:
		console.print("[red]❌ Could not render results: {}: {}[/red]".format(type(e).__name__, _esc(e)))
		return EXIT_ERROR
	return EXIT_OK


if __name__ == "__main__":
	sys.exit(main())
