"""
Terminal rendering of a Results object.

This is the only module that prints analysis output. Every renderer reads the
catalogue keys documented in `datalyzer.contracts` and renders defensively:
missing or oddly shaped data never raises, it just shows less.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from rich.table import Table

from datalyzer.contracts import (
	SEVERITY_CRITICAL,
	SEVERITY_INFO,
	SEVERITY_WARNING,
	STATUS_FAILED,
	STATUS_OK,
	STATUS_SKIPPED,
	AnalysisResult,
	Results,
)

__all__ = ["render_summary", "render_console", "MAX_ROWS"]

MAX_ROWS = 20  # rows shown per table before "… N more"

_SEVERITY_STYLE = {
	SEVERITY_CRITICAL: ("red", "Critical"),
	SEVERITY_WARNING: ("yellow", "Warnings"),
	SEVERITY_INFO: ("cyan", "Info"),
}


# ---------------------------------------------------------------------------
# The short answer
# ---------------------------------------------------------------------------

BAR_WIDTH = 18
NAME_WIDTH = 28
MAX_FIXES = 5
MAX_MATTERS = 5


def render_summary(results: Results, console: Any = None) -> None:
	"""Print the short answer: what can be predicted, what to fix, what matters, where the report is."""
	from datalyzer.story import build_story, fixes_for
	if console is None:
		from datalyzer.config import console as default_console
		console = default_console
	story = build_story(results)
	source = _as_dict(getattr(results, "source", None))

	def line(text: str = "") -> None:
		console.print(text, soft_wrap=True, highlight=False)

	size = "{:,} row{}, {:,} column{}".format(
		story["rows"], "" if story["rows"] == 1 else "s", story["cols"], "" if story["cols"] == 1 else "s")
	line("[bold]{}[/bold]  [dim]{}[/dim]".format(_esc(story["file"]), size))
	if source.get("truncated"):
		line("[yellow]Only the first {:,} rows were read (--max-rows).[/yellow]".format(story["rows"]))

	many = len(story["targets"]) > 1
	for t in story["targets"]:
		line()
		_summary_target(line, t)
		if many:
			_summary_fixes(line, [f for f in story["fixes"] if f["target"] == t["name"]])
	if not story["targets"]:
		line()
		line("[bold]{}[/bold]".format(_esc(story["headline"])))
	fixes = [f for f in story["fixes"] if f["target"] is None] if many else (
		fixes_for(story, story["targets"][0]["name"]) if story["targets"] else story["fixes"])
	_summary_fixes(line, fixes, "Fix first in the whole file" if many else "Fix first")
	if story["targets"] and not story["fixes"]:
		line()
		line("Nothing needs fixing first.")
	line()
	if not story["targets"]:
		line("Add [bold]--target COLUMN[/bold] to see what can be predicted.")

	failed = [a for a in _as_list(results.analyses) if getattr(a, "status", None) == STATUS_FAILED]
	if failed:
		line("[yellow]{} could not run. Use --details to see why.[/yellow]".format(
			"1 check" if len(failed) == 1 else "{} checks".format(len(failed))))
	for w in _as_list(source.get("pipeline_warnings")):
		line("[yellow]{}[/yellow]".format(_esc(w)))
	outputs = _as_dict(getattr(results, "outputs", None))
	if outputs.get("html"):
		line("Report saved: [bold]{}[/bold]".format(_esc(outputs["html"])))
	if outputs.get("pdf"):
		line("PDF saved: [bold]{}[/bold]".format(_esc(outputs["pdf"])))
	if source.get("from_cache"):
		line("[dim]This file was checked before, so the saved result was used. --no-cache runs it again.[/dim]")


def _cut(name: Any, width: int = NAME_WIDTH) -> str:
	name = " ".join(str(name).split())
	return name if len(name) <= width else name[:width - 3] + "..."


def _summary_target(line: Callable[..., None], t: Dict[str, Any]) -> None:
	if t["short"]:
		line("[bold]{}: {}[/bold]  [dim]{}[/dim]".format(_esc(t["claim"]), _esc(t["short"]), _esc(t["guess_short"])))
	else:
		line("[bold]{}[/bold]  [dim]{}[/dim]".format(_esc(t["headline"]), _esc(t["detail"])))
	matters = t["matters"]
	if not matters:
		return
	shown = matters[:MAX_MATTERS]
	width = max(len(_cut(m["name"])) for m in shown)
	top = max(m["points"] for m in shown) or 1
	line()
	line("[blue]Depends on[/blue]")
	for m in shown:
		bar = "\u2501" * max(1, int(round(BAR_WIDTH * m["points"] / top)))
		extra = len(m["members"]) - 1
		note = "" if not extra else "  [dim]with {} similar column{}[/dim]".format(extra, "" if extra == 1 else "s")
		line("  {}  [blue]{}[/blue]  {:.1f}{}".format(_esc(_cut(m["name"]).ljust(width)), bar, m["points"], note))
	if len(matters) > len(shown):
		line("  [dim]and {} more in the report[/dim]".format(len(matters) - len(shown)))


def _summary_fixes(line: Callable[..., None], fixes: List[Dict[str, Any]], title: str = "Fix first") -> None:
	if not fixes:
		return
	shown = fixes[:MAX_FIXES]
	line()
	line("[yellow]{}[/yellow]".format(title))
	names = []
	for f in shown:
		cols = f["columns"]
		names.append("" if not cols else _cut(cols[0]) if len(cols) == 1 else "{} columns".format(len(cols)))
	width = max(len(n) for n in names)
	for name, f in zip(names, shown):
		line("  {}{}".format(_esc(name.ljust(width)) + "  " if width else "", _esc(f["short"])))
	if len(fixes) > len(shown):
		line("  [dim]and {} more in the report[/dim]".format(len(fixes) - len(shown)))


# ---------------------------------------------------------------------------
# Everything (--details)
# ---------------------------------------------------------------------------

def render_console(results: Results, console: Any = None) -> None:
	"""Print the full analysis report for `results` to the rich console."""
	if console is None:
		from datalyzer.config import console as default_console
		console = default_console
	r = _Renderer(console, results)
	for section in (r.dataset, r.understanding, r.dataset_analyses, r.targets,
	                r.findings, r.skipped_failed, r.summary):
		try:
			section()
		except Exception as e:  # never let rendering kill the run
			console.print("[red]Could not render section {}: {}: {}[/red]".format(
				getattr(section, "__name__", "?"), type(e).__name__, _esc(e)))


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _esc(v: Any) -> str:
	"""Escape rich markup in arbitrary text."""
	from rich.markup import escape
	return escape(str(v))


def _num(v: Any) -> Optional[float]:
	try:
		if isinstance(v, bool) or v is None:
			return None
		f = float(v)
		return None if math.isnan(f) else f
	except (TypeError, ValueError):
		return None


def _fmt(v: Any, digits: int = 4) -> str:
	if v is None:
		return "-"
	if isinstance(v, bool):
		return "yes" if v else "no"
	if hasattr(v, "item") and callable(v.item):  # numpy scalar
		try:
			v = v.item()
		except Exception:
			pass
	if isinstance(v, int):
		return "{:,}".format(v)
	if isinstance(v, float):
		if math.isnan(v):
			return "-"
		if math.isinf(v):
			return "∞" if v > 0 else "-∞"
		if v == int(v) and abs(v) < 1e15:
			return "{:,}".format(int(v))
		return "{:.{}g}".format(v, digits)
	if isinstance(v, (list, tuple)):
		s = ", ".join(_fmt(x, digits) for x in list(v)[:8])
		return s + (", …" if len(v) > 8 else "")
	if isinstance(v, dict):
		s = ", ".join("{}={}".format(k, _fmt(x, digits)) for k, x in list(v.items())[:6])
		return s + (", …" if len(v) > 6 else "")
	s = str(v)
	return _esc(s if len(s) <= 80 else s[:77] + "...")


def _pct(v: Any) -> str:
	f = _num(v)
	return "-" if f is None else "{:.2f}%".format(f)


def _p(v: Any) -> str:
	"""p-value; a tiny one is never shown as exactly 0."""
	f = _num(v)
	return "-" if f is None else "<0.0001" if f < 0.0001 else _fmt(f)


def _as_dict(v: Any) -> Dict[Any, Any]:
	return v if isinstance(v, dict) else {}


def _as_list(v: Any) -> List[Any]:
	if isinstance(v, (list, tuple)):
		return list(v)
	if isinstance(v, (set, frozenset)):
		return sorted(v, key=str)
	return []


def _role(v: Any) -> str:
	return str(getattr(v, "value", v))


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

class _Renderer:
	def __init__(self, console: Any, results: Results):
		self.c = console
		self.res = results
		self.source = _as_dict(getattr(results, "source", None))
		self.schema = getattr(results, "schema", None)
		self.analyses = [a for a in _as_list(getattr(results, "analyses", None)) if isinstance(a, AnalysisResult)]

	# -- primitives ---------------------------------------------------------

	def rule(self, text: str) -> None:
		self.c.rule(text)

	def table(self, title: str, columns: Sequence[Any], rows: Iterable[Sequence[Any]],
	          style: str = "bold magenta", limit: int = MAX_ROWS, caption: Optional[str] = None) -> None:
		rows = list(rows)
		t = Table(title=title, show_header=True, header_style=style)
		for col in columns:
			if isinstance(col, tuple):
				t.add_column(col[0], justify=col[1], overflow="fold")
			else:
				t.add_column(col, overflow="fold")
		for row in rows[:limit]:
			t.add_row(*[c if isinstance(c, str) else _fmt(c) for c in row])
		self.c.print(t)
		if len(rows) > limit:
			self.c.print("[dim]… {} more[/dim]".format(len(rows) - limit))
		if caption:
			self.c.print("[dim]{}[/dim]".format(_esc(caption)))

	def kv(self, label: str, value: Any, style: str = "magenta") -> None:
		self.c.print("[bold]{}:[/bold] [{}]{}[/{}]".format(label, style, value if isinstance(value, str) else _fmt(value), style))

	# -- sections -----------------------------------------------------------

	def dataset(self) -> None:
		s = self.source
		self.rule("[bold blue]Dataset[/bold blue]")
		if s.get("path"):
			self.c.print("[bold]File:[/bold] [blue]{}[/blue]".format(_esc(s.get("path"))))
		fmt = s.get("file_format")
		parts = []
		if fmt:
			parts.append("format [cyan]{}[/cyan]".format(_esc(fmt)))
		if s.get("encoding"):
			parts.append("encoding [cyan]{}[/cyan]".format(_esc(s.get("encoding"))))
		if s.get("sep") not in (None, ""):
			parts.append("separator [cyan]{!r}[/cyan]".format(s.get("sep")))
		if s.get("sheet") not in (None, ""):
			parts.append("sheet [cyan]{}[/cyan]".format(_esc(s.get("sheet"))))
		if parts:
			self.c.print("[bold]Read as:[/bold] " + ", ".join(parts))
		sheets = _as_list(s.get("sheets_available"))
		if len(sheets) > 1:
			self.c.print("[bold]Sheets available:[/bold] {}".format(_fmt(sheets)))
		n_rows = getattr(self.schema, "n_rows", None)
		n_cols = getattr(self.schema, "n_cols", None)
		if n_rows is not None or n_cols is not None:
			self.c.print("[bold]Shape:[/bold] [magenta]{}[/magenta] rows × [magenta]{}[/magenta] columns".format(
				_fmt(n_rows), _fmt(n_cols)))
		if s.get("truncated"):
			self.c.print("[yellow]The file was truncated by --max_rows; results describe the first rows only.[/yellow]")
		if s.get("from_cache"):
			self.c.print("[green]Loaded cached results (use --no-cache to recompute).[/green]")
		renamed = _as_dict(s.get("renamed_columns"))
		if renamed:
			self.c.print("[cyan]Renamed {} column(s):[/cyan] {}".format(len(renamed), _fmt(renamed)))
		converted = _as_list(s.get("converted_columns"))
		if converted:
			self.c.print("[cyan]Parsed text as numbers:[/cyan] {}".format(_fmt(converted)))
		for w in _as_list(s.get("warnings")):
			self.c.print("[yellow]{}[/yellow]".format(_esc(w)))

	def _schema_rows(self) -> List[Dict[str, Any]]:
		if self.schema is None:
			return []
		try:
			from datalyzer import schema as schema_mod
			rows = schema_mod.schema_table(self.schema)
			if isinstance(rows, list):
				return [r for r in rows if isinstance(r, dict)]
		except Exception:
			pass
		targets = set(getattr(self.schema, "target_names", []) or [])
		rows = []
		for name, info in _as_dict(getattr(self.schema, "columns", None)).items():
			rows.append({
				"column": name, "role": _role(getattr(info, "role", "")), "dtype": getattr(info, "dtype", ""),
				"unique": getattr(info, "n_unique", None), "missing_pct": getattr(info, "missing_pct", None),
				"reason": getattr(info, "reason", ""), "overridden": getattr(info, "overridden", False),
				"is_target": name in targets,
			})
		return rows

	def understanding(self) -> None:
		if self.schema is None:
			return
		self.rule("[bold green]Data Understanding[/bold green]")
		rows = self._schema_rows()
		if rows:
			table_rows = []
			for r in rows:
				name = _esc(r.get("column", ""))
				if r.get("is_target"):
					name = name + " (target)"
				role = _role(r.get("role", ""))
				if r.get("overridden"):
					role += " *"
				table_rows.append([name, role, r.get("unique"), _pct(r.get("missing_pct")), _fmt(r.get("reason", ""))])
			self.table("Column roles", ["Column", "Role", ("Unique", "right"), ("Missing", "right"), "Reason"],
			           table_rows, style="bold green")
			counts: Dict[str, int] = {}
			for r in rows:
				counts[_role(r.get("role", ""))] = counts.get(_role(r.get("role", "")), 0) + 1
			self.c.print("[dim]Roles: {}  (target, * set by override flag)[/dim]".format(
				", ".join("{} {}".format(n, k) for k, n in sorted(counts.items()))))
		ignored = _as_list(getattr(self.schema, "ignored", None))
		if ignored:
			self.c.print("[dim]Ignored columns: {}[/dim]".format(_fmt(ignored)))
		for w in _as_list(getattr(self.schema, "warnings", None)):
			self.c.print("[yellow]{}[/yellow]".format(_esc(w)))

	def dataset_analyses(self) -> None:
		ok = [a for a in self.analyses if a.target is None and a.status == STATUS_OK]
		if not ok:
			return
		self.rule("[bold magenta]Dataset Analysis[/bold magenta]")
		for a in ok:
			self.render_result(a)

	def _target_names(self) -> List[str]:
		names = [t for t in _as_list(getattr(self.schema, "target_names", None))]
		for a in self.analyses:
			if a.target is not None and a.target not in names:
				names.append(a.target)
		return names

	def targets(self) -> None:
		for name in self._target_names():
			self.rule("[bold yellow]Target: {}[/bold yellow]".format(_esc(name)))
			info = None
			try:
				info = self.schema.target(name)
			except Exception:
				pass
			if info is not None:
				self.c.print("[bold cyan]Task:[/bold cyan] [bold]{}[/bold]{} — {}".format(
					_esc(_role(getattr(info, "task", "?"))),
					" (override)" if getattr(info, "overridden", False) else "",
					_esc(getattr(info, "reason", "") or "")))
			for a in self.analyses:
				if a.target == name and a.status == STATUS_OK:
					self.render_result(a)

	def findings(self) -> None:
		findings = _as_list(getattr(self.res, "findings", None))
		if not findings:
			return
		self.rule("[bold cyan]Findings & Recommendations[/bold cyan]")
		order = [SEVERITY_CRITICAL, SEVERITY_WARNING, SEVERITY_INFO]
		groups: Dict[str, List[Any]] = {}
		for f in findings:
			groups.setdefault(str(getattr(f, "severity", SEVERITY_INFO)), []).append(f)
		for sev in order + sorted(k for k in groups if k not in order):
			items = groups.get(sev)
			if not items:
				continue
			color, label = _SEVERITY_STYLE.get(sev, ("white", sev.title()))
			self.c.print("[bold {0}]{1} ({2})[/bold {0}]".format(color, label, len(items)))
			for f in items:
				where = []
				if getattr(f, "target", None):
					where.append("target {}".format(f.target))
				cols = _as_list(getattr(f, "columns", None))
				if cols:
					where.append(_fmt(cols))
				suffix = " [dim]({})[/dim]".format(_esc("; ".join(where))) if where else ""
				self.c.print("  [{}]•[/{}] {}{}".format(color, color, _esc(getattr(f, "message", "")), suffix))
				rec = getattr(f, "recommendation", "")
				if rec:
					self.c.print("    [dim]→ {}[/dim]".format(_esc(rec)))

	def skipped_failed(self) -> None:
		rows = [a for a in self.analyses if a.status != STATUS_OK]
		if not rows:
			return
		self.rule("[bold]Skipped / Failed[/bold]")
		self.table("Analyses not run", ["Analysis", "Target", "Status", "Reason"], [
			[_esc(a.title or a.name), _esc(a.target) if a.target else "-",
			 "[red]failed[/red]" if a.status == STATUS_FAILED else "[yellow]{}[/yellow]".format(_esc(a.status)),
			 _esc(a.reason or "")]
			for a in rows
		], style="bold yellow", limit=50)

	def summary(self) -> None:
		self.rule("[bold blue]SUMMARY[/bold blue]")
		self.c.print("[bold]Rows:[/bold] [magenta]{}[/magenta], [bold]Columns:[/bold] [magenta]{}[/magenta]".format(
			_fmt(getattr(self.schema, "n_rows", None)), _fmt(getattr(self.schema, "n_cols", None))))
		score = getattr(self.res, "readiness_score", None)
		if score is not None:
			f = _num(score)
			color = "green" if f is not None and f >= 75 else ("yellow" if f is not None and f >= 50 else "red")
			self.c.print("[bold]ML Readiness Score:[/bold] [{0}]{1}/100[/{0}]".format(color, _fmt(score)))
		targets = list(_as_list(getattr(self.schema, "targets", None)))
		if targets:
			for t in targets:
				self.c.print("[bold]Task for[/bold] [cyan]{}[/cyan]: [bold]{}[/bold]".format(
					_esc(getattr(t, "name", "?")), _esc(_role(getattr(t, "task", "?")))))
		else:
			self.c.print("[bold]Mode:[/bold] profiling (no target column given)")
		counts = {STATUS_OK: 0, STATUS_SKIPPED: 0, STATUS_FAILED: 0}
		for a in self.analyses:
			counts[a.status] = counts.get(a.status, 0) + 1
		self.c.print("[bold]Analyses:[/bold] [green]{} ok[/green], [yellow]{} skipped[/yellow], [red]{} failed[/red]".format(
			counts[STATUS_OK], counts[STATUS_SKIPPED], counts[STATUS_FAILED]))
		for w in _as_list(self.source.get("pipeline_warnings")):
			self.c.print("[yellow]{}[/yellow]".format(_esc(w)))
		outputs = _as_dict(getattr(self.res, "outputs", None))
		for kind, path in outputs.items():
			self.c.print("[bold]{}:[/bold] [blue]{}[/blue]".format(_esc(str(kind).upper()), _esc(path)))
		self.c.rule("[bold green]Analysis Complete[/bold green]")
		runtime = _num(getattr(self.res, "runtime_seconds", None))
		if runtime is not None:
			self.c.print("[green]Total runtime: [bold]{:.2f}[/bold] seconds[/green]".format(runtime))

	# -- per-analysis -------------------------------------------------------

	def render_result(self, a: AnalysisResult) -> None:
		data = _as_dict(a.data)
		title = _esc(a.title or a.name)  # target sections already name the target in their rule
		fn = _RENDERERS.get(a.name)
		try:
			if fn is not None:
				fn(self, title, data)
			else:
				_generic(self, title, data)
		except Exception:
			try:
				_generic(self, title, data)
			except Exception as e:
				self.c.print("[dim]{}: could not render ({})[/dim]".format(title, _esc(type(e).__name__)))
		for note in _as_list(a.notes):
			self.c.print("[dim]{}[/dim]".format(_esc(note)))
		plots = _as_list(a.plots)
		if plots:
			self.c.print("[dim]{} plot(s) saved, e.g. {}[/dim]".format(len(plots), _esc(plots[0])))


# ---------------------------------------------------------------------------
# Analysis renderers: fn(renderer, title, data)
# ---------------------------------------------------------------------------

def _generic(r: _Renderer, title: str, data: Dict[str, Any]) -> None:
	if not data:
		r.c.print("[bold]{}[/bold]: [dim]no data[/dim]".format(title))
		return
	r.table(title, ["Key", "Value"], [[_esc(k), _fmt(v)] for k, v in data.items()], style="bold cyan")


def _overview(r, title, d):
	r.c.print("[bold]Rows:[/bold] [magenta]{}[/magenta]  [bold]Columns:[/bold] [magenta]{}[/magenta]  "
	          "[bold]Memory:[/bold] [magenta]{}[/magenta] MB".format(
		_fmt(d.get("rows")), _fmt(d.get("cols")), _fmt(_num(d.get("memory_mb")), 3)))
	dup = _num(d.get("duplicate_rows"))
	if dup:
		r.c.print("[yellow]Duplicate rows: [bold]{}[/bold][/yellow]".format(_fmt(d.get("duplicate_rows"))))
	else:
		r.c.print("[green]No duplicate rows.[/green]")
	roles = _as_dict(d.get("role_counts"))
	if roles:
		r.c.print("[bold]Roles:[/bold] " + ", ".join("{} {}".format(_fmt(n), _esc(_role(k))) for k, n in roles.items()))


def _missing(r, title, d):
	cols = _as_dict(d.get("columns"))
	if not cols:
		r.c.print("[green]No missing values.[/green]")
		return
	rows = sorted(cols.items(), key=lambda kv: -(_num(_as_dict(kv[1]).get("pct")) or 0))
	r.table(title, ["Column", ("Missing", "right"), ("Percent", "right"), "Suggested imputation"], [
		[_esc(c), _as_dict(i).get("count"), _pct(_as_dict(i).get("pct")), _fmt(_as_dict(i).get("suggested_imputation"))]
		for c, i in rows], style="bold yellow")


def _mixed_types(r, title, d):
	cols = _as_list(d.get("columns"))
	if cols:
		r.c.print("[yellow]Mixed-type columns ({}):[/yellow] {}".format(len(cols), _fmt(cols)))
	else:
		r.c.print("[green]No mixed-type columns.[/green]")


def _feature_stats(r, title, d):
	rows = [x for x in _as_list(d.get("rows")) if isinstance(x, dict)]
	keys = ["column", "role", "count", "missing_pct", "unique", "mean", "std", "min", "max", "top", "top_freq"]
	heads = ["Column", "Role", ("Count", "right"), ("Missing %", "right"), ("Unique", "right"), ("Mean", "right"),
	         ("Std", "right"), ("Min", "right"), ("Max", "right"), "Top", ("Top freq", "right")]
	r.table(title, heads, [[_fmt(_role(x.get(k)) if k == "role" else x.get(k)) for k in keys] for x in rows])


def _categorical_summary(r, title, d):
	cols = _as_dict(d.get("columns"))
	rows = []
	for c, i in cols.items():
		i = _as_dict(i)
		top = [t for t in _as_list(i.get("top")) if isinstance(t, dict)][:3]
		rows.append([_esc(c), i.get("n_unique"), ", ".join(
			"{} ({})".format(_fmt(t.get("value")), _pct(t.get("pct"))) for t in top) or "-"])
	r.table(title, ["Column", ("Unique", "right"), "Top values"], rows, style="bold blue")


def _datetime_summary(r, title, d):
	cols = _as_dict(d.get("columns"))
	r.table(title, ["Column", "Min", "Max", ("Span (days)", "right"), ("Missing", "right")], [
		[_esc(c), _fmt(_as_dict(i).get("min")), _fmt(_as_dict(i).get("max")), _as_dict(i).get("span_days"),
		 _pct(_as_dict(i).get("missing_pct"))] for c, i in cols.items()], style="bold blue")


def _text_summary(r, title, d):
	rows = []
	for c, i in _as_dict(d.get("columns")).items():
		i = _as_dict(i)
		words = []
		for w in _as_list(i.get("top_words"))[:5]:
			if isinstance(w, (list, tuple)) and len(w) >= 2:
				words.append("{} ({})".format(_fmt(w[0]), _fmt(w[1])))
			else:
				words.append(_fmt(w))
		rows.append([_esc(c), _fmt(_num(i.get("avg_length")), 3), i.get("max_length"), ", ".join(words) or "-"])
	r.table(title, ["Column", ("Avg length", "right"), ("Max length", "right"), "Top words"], rows, style="bold blue")


def _scaling(r, title, d):
	cols = _as_dict(d.get("columns"))
	if not cols:
		r.c.print("[green]No extreme value ranges.[/green]")
		return
	r.table(title, ["Column", ("Min", "right"), ("Max", "right"), ("Range", "right")], [
		[_esc(c), _as_dict(i).get("min"), _as_dict(i).get("max"), _as_dict(i).get("range")] for c, i in cols.items()],
		style="bold yellow")


def _method(d):
	return "1.5 x IQR" if d.get("method") == "iqr" else _fmt(d.get("method") or "-")


def _outliers(r, title, d):
	cols = _as_dict(d.get("columns"))
	if not cols:
		r.c.print("[green]No outliers detected ({}).[/green]".format(_method(d)))
		return
	rows = sorted(cols.items(), key=lambda kv: -(_num(_as_dict(kv[1]).get("count")) or 0))
	r.table(title, ["Feature", ("Count", "right"), ("Percent", "right"), "Examples"], [
		[_esc(c), _as_dict(i).get("count"), _pct(_as_dict(i).get("pct")), _fmt(_as_list(_as_dict(i).get("examples"))[:5])]
		for c, i in rows], caption="method: {}".format(_method(d)))


def _normality(r, title, d):
	cols = _as_dict(d.get("columns"))
	rows = []
	n_normal = 0
	for c, i in cols.items():
		i = _as_dict(i)
		normal = bool(i.get("is_normal"))
		n_normal += normal
		rows.append([_esc(c), i.get("skew"), i.get("kurtosis"), _p(i.get("shapiro_p")), _p(i.get("dagostino_p")),
		             _p(i.get("ks_p")), "yes" if normal else "no"])
	r.table(title, ["Feature", ("Skew", "right"), ("Kurtosis", "right"), ("Shapiro p", "right"),
	                ("D'Agostino p", "right"), ("KS p", "right"), ("Normal?", "center")], rows, style="bold green")
	if cols:
		r.c.print("[yellow]Features with normal distribution:[/yellow] [bold]{}[/bold] of {}".format(n_normal, len(cols)))


def _pairs(r, title, d):
	pairs = [p for p in _as_list(d.get("high_pairs")) if isinstance(p, dict)]
	label = "{} ({}, threshold {})".format(title, _fmt(d.get("method") or ""), _fmt(d.get("threshold")))
	if not pairs:
		r.c.print("[green]{}: no highly associated pairs.[/green]".format(label))
		return
	pairs.sort(key=lambda p: -abs(_num(p.get("value")) or 0))
	r.table(title, ["Feature A", "Feature B", ("Value", "right")],
	        [[_fmt(p.get("a")), _fmt(p.get("b")), p.get("value")] for p in pairs], style="bold cyan",
	        caption="{}, threshold {}".format(_fmt(d.get("method") or ""), _fmt(d.get("threshold"))))


def _vif(r, title, d):
	cols = _as_dict(d.get("columns"))
	rows = sorted(cols.items(), key=lambda kv: -(_num(kv[1]) or 0))
	r.table(title, ["Feature", ("VIF", "right")], [
		[_esc(c), ("[red]{}[/red]".format(_fmt(v)) if (_num(v) or 0) > 10 else _fmt(v))] for c, v in rows],
		style="bold cyan")


def _covariance(r, title, d):
	path = d.get("path")
	if path:
		r.c.print("[cyan]Covariance matrix saved to:[/cyan] [bold]{}[/bold]".format(_esc(path)))
	else:
		r.c.print("[dim]{}: no matrix written.[/dim]".format(title))


def _dimensionality(r, title, d):
	ev = [x for x in (_num(v) for v in _as_list(d.get("explained_variance"))) if x is not None]
	n90 = d.get("n_components_90")
	r.c.print("[bold]{}:[/bold] [magenta]{}[/magenta] component(s) explain 90% of variance".format(title, _fmt(n90)))
	if ev:
		cum = 0.0
		rows = []
		for i, v in enumerate(ev, 1):
			cum += v
			rows.append(["PC{}".format(i), "{:.2%}".format(v), "{:.2%}".format(cum)])
		r.table("Explained variance", ["Component", ("Variance", "right"), ("Cumulative", "right")], rows,
		        style="bold yellow", limit=10)


def _distribution_plots(r, title, d):
	cols = _as_list(d.get("columns"))
	r.c.print("[green]{}: plotted {} column(s).[/green]".format(title, len(cols)))


def _target_summary(r, title, d):
	parts = []
	if d.get("n_missing"):
		parts.append("[yellow]{} missing target values[/yellow]".format(_fmt(d.get("n_missing"))))
	if d.get("n_classes") is not None:
		parts.append("[bold]Classes:[/bold] {}".format(_fmt(d.get("n_classes"))))
	if d.get("imbalance_ratio") is not None:
		parts.append("[bold]Imbalance ratio:[/bold] {}".format(_fmt(d.get("imbalance_ratio"))))
	if parts:
		r.c.print("  ".join(parts))
	counts = _as_dict(d.get("class_counts"))
	if counts:
		total = sum((_num(v) or 0) for v in counts.values()) or 1
		minority = _as_dict(d.get("minority_classes"))
		rows = sorted(counts.items(), key=lambda kv: -(_num(kv[1]) or 0))
		r.table("Class distribution", ["Class", ("Count", "right"), ("Share", "right"), "Minority?"], [
			[_fmt(k), v, "{:.2f}%".format(100.0 * (_num(v) or 0) / total),
			 "[red]yes[/red]" if (k in minority or str(k) in {str(m) for m in minority}) else ""]
			for k, v in rows], style="bold blue")


def _association(r, title, d):
	cols = _as_dict(d.get("columns"))
	rows = sorted(cols.items(), key=lambda kv: (_num(_as_dict(kv[1]).get("p_value")) if _num(_as_dict(kv[1]).get("p_value")) is not None else 2))
	r.table(title, ["Feature", "Test", ("Stat", "right"), ("p-value", "right"), ("Effect size", "right")], [
		[_esc(c), _fmt(_as_dict(i).get("test")), _as_dict(i).get("stat"), _p(_as_dict(i).get("p_value")),
		 _as_dict(i).get("effect_size")] for c, i in rows], style="bold cyan")


def _leakage(r, title, d):
	flagged = _as_list(d.get("flagged"))
	scores = _as_dict(d.get("scores"))
	caption = "{}, cv={}, threshold {}".format(_fmt(d.get("metric") or ""), _fmt(d.get("cv")), _fmt(d.get("threshold")))
	if flagged:
		r.c.print("[red]Possible target leakage: {}[/red]".format(_fmt(flagged)))
	else:
		r.c.print("[green]No target leakage detected.[/green]")
	if scores:
		rows = sorted(scores.items(), key=lambda kv: -(_num(kv[1]) or 0))
		r.table(title, ["Feature", ("Score", "right")], [
			[_esc(c), "[red]{}[/red]".format(_fmt(v)) if c in flagged else _fmt(v)] for c, v in rows],
			style="bold yellow", limit=10, caption=caption)


def _ranking(key, value_label):
	def render(r, title, d):
		vals = _as_dict(d.get(key))
		if not vals:
			r.c.print("[dim]{}: nothing to rank.[/dim]".format(title))
			return
		rows = sorted(vals.items(), key=lambda kv: -(_num(kv[1]) or 0))
		r.table(title, ["Feature", (value_label, "right")], [[_esc(c), v] for c, v in rows],
		        style="bold magenta", limit=10)
	return render


def _prediction(r, title, d):
	mae = d.get("metric") == "mae"
	r.kv("Metric", "average error" if mae else "balanced accuracy")
	r.kv("Score on unseen rows", "{} +/- {}".format(_fmt(d.get("score")), _fmt(d.get("score_std"))))
	r.kv("Guessing", d.get("guess"))
	r.kv("Rows and rounds", "{} rows, {} rounds".format(_fmt(d.get("rows_used")), _fmt(d.get("folds"))))
	if d.get("excluded"):
		r.kv("Left out, gives away the answer", d.get("excluded"))
	labels = {"matters": "matters", "repeats": "repeats another column", "no_link": "no clear link"}
	rows = []
	for c in _as_list(d.get("columns")):
		c = _as_dict(c)
		status = labels.get(c.get("status"), _fmt(c.get("status")))
		if c.get("status") == "repeats" and c.get("repeats"):
			status = "repeats {}".format(_fmt(c.get("repeats")))
		rows.append([_fmt([str(m) for m in _as_list(c.get("members"))] or c.get("name")), c.get("drop"), c.get("drop_std"), status])
	r.table(title, ["Column", ("Loss when scrambled", "right"), ("+/-", "right"), "Result"], rows, style="bold magenta")


def _in_report(r, title, d):
	r.c.print("[dim]{}: {} column(s), drawn in report.html.[/dim]".format(title, len(_as_dict(d.get("columns")))))


_RENDERERS: Dict[str, Callable[[_Renderer, str, Dict[str, Any]], None]] = {
	"overview": _overview,
	"missing": _missing,
	"mixed_types": _mixed_types,
	"feature_stats": _feature_stats,
	"categorical_summary": _categorical_summary,
	"datetime_summary": _datetime_summary,
	"text_summary": _text_summary,
	"scaling": _scaling,
	"outliers": _outliers,
	"normality": _normality,
	"correlation": _pairs,
	"categorical_association": _pairs,
	"vif": _vif,
	"covariance": _covariance,
	"dimensionality": _dimensionality,
	"distribution_plots": _distribution_plots,
	"target_summary": _target_summary,
	"association": _association,
	"leakage": _leakage,
	"feature_importance": _ranking("importances", "Importance"),
	"sensitivity": _ranking("importances", "Permutation importance"),
	"mutual_info": _ranking("scores", "Mutual information"),
	"prediction": _prediction,
	"target_by_column": _in_report,
	"column_charts": _in_report,
}
