"""
Command line interface for Smart Datalyzer.

	smart-datalyzer data.csv                          # describe the file
	smart-datalyzer data.csv --target price           # check what predicts price
	smart-datalyzer data.xlsx --target y --sheet 2    # Excel sheet

Parses arguments into RunOptions, runs the pipeline with a progress line and
prints a short answer (or everything with --details).
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence, Tuple

from datalyzer.config import console, make_output_safe
from datalyzer.contracts import LoadOptions, RunOptions, SchemaOverrides, TaskType, UnknownColumnError

ANALYSIS_FLAGS = ("stats", "outliers", "leakage", "imbalance")

# --type column=TYPE -> SchemaOverrides field
COLUMN_TYPES = {
	"number": "numeric_cols", "category": "categorical_cols", "date": "datetime_cols",
	"text": "text_cols", "id": "id_cols", "ignore": "ignore_cols",
}

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_LOAD_ERROR = 2   # the file cannot be read, or a column name is wrong


def get_version() -> str:
	try:
		from importlib.metadata import version
		return version("smart-datalyzer")
	except Exception:
		return "dev"


def _column_type(text: str) -> Tuple[str, str]:
	column, eq, kind = text.rpartition("=")
	kind = kind.strip().lower()
	if not eq or not column or kind not in COLUMN_TYPES:
		raise argparse.ArgumentTypeError('"{}" should look like column=type, where type is one of {}'.format(
			text, ", ".join(COLUMN_TYPES)))
	return column, kind


def build_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(
		prog="smart-datalyzer",
		usage="%(prog)s FILE [--target COLUMN] [options]",
		description="Check whether a data file is ready for a model: what to fix, and which columns matter.",
		epilog="Example: smart-datalyzer churn.csv --target churn --type zip_code=category",
	)
	p.add_argument("file", metavar="FILE", help="CSV, TSV, TXT, Excel, Parquet, JSON or JSON Lines file")
	p.add_argument("target", nargs="*", metavar="COLUMN", help="same as --target (older form)")
	p.add_argument("-t", "--target", dest="target_opts", action="append", default=[], metavar="COLUMN",
	               help="column you want to predict; repeat for several")
	p.add_argument("--type", dest="types", action="append", default=[], type=_column_type, metavar="COLUMN=TYPE",
	               help="correct how a column was read: {}; repeat for several".format(", ".join(COLUMN_TYPES)))
	p.add_argument("--keep", action="append", default=[], metavar="COLUMN",
	               help="keep a column in the test even if it seems to give away the answer")
	p.add_argument("--details", action="store_true", help="print every result in the terminal")
	p.add_argument("--version", action="version", version="%(prog)s " + get_version())

	o = p.add_argument_group("output")
	o.add_argument("--output-dir", "--output_dir", dest="output_dir", default="reports", metavar="DIR",
	               help="folder for the report (default: reports)")
	o.add_argument("--plots", action="store_true", help="also save the charts as PNG images")
	o.add_argument("--pdf", action="store_true", help="also save report.pdf (needs Chrome, Edge or Chromium)")
	o.add_argument("--no-cache", action="store_true", help="run again instead of reusing the saved result")

	l = p.add_argument_group("reading the file")
	l.add_argument("--sheet", help="Excel sheet name or 0-based index (default: first sheet)")
	l.add_argument("--list-sheets", action="store_true", help="List the sheets of an Excel file and exit")
	l.add_argument("--encoding", help="Text encoding (default: auto-detect)")
	l.add_argument("--sep", help="Column separator for delimited text (default: auto-detect)")
	l.add_argument("--max_rows", "--max-rows", dest="max_rows", type=int, default=None, metavar="N",
	               help="Read at most N rows (default: all)")

	g = p.add_argument_group("run only some checks (default: all)")
	g.add_argument("--stats", action="store_true", help="statistics, correlation and the prediction test")
	g.add_argument("--outliers", action="store_true", help="outliers")
	g.add_argument("--leakage", action="store_true", help="columns that give away the answer")
	g.add_argument("--imbalance", action="store_true", help="class balance (always included)")
	g.add_argument("--report", action="store_true", help="write the report as well")
	g.add_argument("--auto", action="store_true", help="every check, the report and the PNG images")

	s = p.add_argument_group("older options, still supported")
	s.add_argument("--task", choices=[t.value for t in (TaskType.REGRESSION, TaskType.BINARY, TaskType.MULTICLASS)],
	               help="force the kind of target")
	for flag, dest, kind in (("--id-cols", "id_cols", "id"), ("--cat-cols", "cat_cols", "category"),
			("--num-cols", "num_cols", "number"), ("--date-cols", "date_cols", "date"),
			("--text-cols", "text_cols", "text"), ("--ignore", "ignore", "ignore")):
		s.add_argument(flag, dest=dest, nargs="+", default=[], metavar="COL", help="same as --type COL={}".format(kind))
	return p


def options_from_args(args: argparse.Namespace) -> RunOptions:
	"""Map parsed arguments to RunOptions.

	Without a check flag, or with --auto: every check runs and the report is written.
	With check flags: only those run, and the report is written only with --report.
	--plots and --pdf add files; they never switch checks off.
	"""
	run_all = bool(args.auto) or not any(getattr(args, f) for f in ANALYSIS_FLAGS)
	flags = {f: run_all or bool(getattr(args, f)) for f in ANALYSIS_FLAGS}
	columns = {
		"id_cols": list(args.id_cols), "categorical_cols": list(args.cat_cols), "numeric_cols": list(args.num_cols),
		"datetime_cols": list(args.date_cols), "text_cols": list(args.text_cols), "ignore_cols": list(args.ignore),
	}
	for column, kind in args.types:
		columns[COLUMN_TYPES[kind]].append(column)
	targets = []
	for t in list(args.target or []) + list(args.target_opts):
		if t not in targets:
			targets.append(t)
	return RunOptions(
		path=args.file,
		targets=targets,
		output_dir=args.output_dir,
		plots=bool(args.plots or args.auto),
		report=run_all or bool(args.report or args.pdf),
		pdf=bool(args.pdf),
		load=LoadOptions(sheet=args.sheet, encoding=args.encoding, sep=args.sep, max_rows=args.max_rows),
		overrides=SchemaOverrides(keep_cols=list(args.keep), task=TaskType(args.task) if args.task else None, **columns),
		use_cache=not args.no_cache,
		strict=True,
		**flags,
	)


def _swallowed_target(args: argparse.Namespace) -> Optional[str]:
	"""`--id-cols a b target`: a list option takes every name after it. Without any target,
	its last name may have been meant as the target."""
	if args.target or args.target_opts:
		return None
	for names in (args.id_cols, args.cat_cols, args.num_cols, args.date_cols, args.text_cols, args.ignore):
		if len(names) > 1:
			return names[-1]
	return None


def _esc(v: object) -> str:
	from rich.markup import escape
	return escape(str(v))


def _list_sheets(loader, path: str) -> int:
	try:
		sheets = loader.list_sheets(path)
	except loader.DataLoadError as e:
		console.print("[red]{}[/red]".format(_esc(e)))
		return EXIT_LOAD_ERROR
	if not sheets:
		console.print("[yellow]No sheets found (not an Excel workbook?).[/yellow]")
		return EXIT_OK
	console.print("[bold]Sheets in {}[/bold]".format(_esc(path)))
	for i, name in enumerate(sheets):
		console.print("  [magenta]{}[/magenta]  {}".format(i, _esc(name)))
	return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
	make_output_safe()
	parser = build_parser()
	args = parser.parse_intermixed_args(list(argv) if argv is not None else None)

	try:
		from datalyzer import loader
	except Exception as e:
		return _error("Could not import the data loader: {}: {}".format(type(e).__name__, e), EXIT_ERROR)

	if args.list_sheets:
		try:
			return _list_sheets(loader, args.file)
		except Exception as e:
			return _error("{}: {}".format(type(e).__name__, e), EXIT_ERROR)

	options = options_from_args(args)
	from datalyzer.console_report import render_console, render_summary
	from datalyzer.pipeline import run_pipeline

	try:
		with console.status("Starting", spinner="line") as status:
			results = run_pipeline(options, on_step=lambda title: status.update(_esc(title)))
	except loader.DataLoadError as e:
		return _error("The file could not be read. {}".format(e), EXIT_LOAD_ERROR)
	except UnknownColumnError as e:
		_error(str(e), EXIT_LOAD_ERROR)
		if not e.suggestion and e.available:
			shown = ", ".join(e.available[:20]) + (", ..." if len(e.available) > 20 else "")
			console.print("Columns in the file: {}".format(_esc(shown)), soft_wrap=True)
		return EXIT_LOAD_ERROR
	except KeyboardInterrupt:
		console.print("Stopped.")
		return 130
	except Exception as e:
		return _error("Unexpected error: {}: {}".format(type(e).__name__, e), EXIT_ERROR)

	try:
		if args.details:
			render_console(results)
		render_summary(results)
	except Exception as e:
		return _error("Could not show the results: {}: {}".format(type(e).__name__, e), EXIT_ERROR)
	meant = _swallowed_target(args)
	if meant:
		console.print("[yellow]No target was given.[/yellow] If you want to predict {0}, add --target {0}".format(_esc(meant)), soft_wrap=True)
	return EXIT_OK


def _error(text: str, code: int) -> int:
	console.print("[red]{}[/red]".format(_esc(text)), soft_wrap=True)
	return code


if __name__ == "__main__":
	sys.exit(main())
