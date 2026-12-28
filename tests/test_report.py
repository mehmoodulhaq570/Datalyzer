"""Tests for datalyzer.report and datalyzer.sections (HTML / JSON / PDF writers)."""

import importlib.util
import json
import os
import re
import sys
from html.parser import HTMLParser

import numpy as np
import pytest


def _load_helpers():
	"""Load tests/test_advisor.py by path (works with any pytest import mode)."""
	name = "_datalyzer_test_advisor_helpers"
	if name in sys.modules:
		return sys.modules[name]
	path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_advisor.py")
	spec = importlib.util.spec_from_file_location(name, path)
	mod = importlib.util.module_from_spec(spec)
	sys.modules[name] = mod
	spec.loader.exec_module(mod)
	return mod


helpers = _load_helpers()  # also makes the datalyzer package importable

from datalyzer import report, sections  # noqa: E402
from datalyzer.advisor import advise  # noqa: E402
from datalyzer.contracts import (  # noqa: E402
	AnalysisResult, ColumnInfo, ColumnRole, DatasetSchema, Finding, Results, STATUS_OK,
)
from datalyzer.story import build_story  # noqa: E402
from tests.sample_results import churn_results, plain_results, price_results, species_results  # noqa: E402

SAMPLES = {"churn": churn_results, "price": price_results, "species": species_results, "plain": plain_results}


class Page(HTMLParser):
	"""Tags, attributes, headings and visible text of a report."""

	def __init__(self, html):
		super().__init__()
		self.tags, self.attrs, self.headings, self.text, self._open = [], [], [], "", []
		self.feed(html)
		self.text = re.sub(r"\s+", " ", self.text)

	def _gap(self, tag):
		if tag not in ("wbr", "span", "strong", "code", "a"):
			self.text += " "

	def handle_starttag(self, tag, attrs):
		self._gap(tag)
		self.tags.append(tag)
		self.attrs += [(tag, k, v or "") for k, v in attrs]
		if tag not in ("meta", "link", "br", "wbr", "img", "path"):
			self._open.append(tag)
		if re.match(r"h[1-6]$", tag):
			self.headings.append([int(tag[1]), ""])

	def handle_endtag(self, tag):
		self._gap(tag)
		if self._open and self._open[-1] == tag:
			self._open.pop()

	def handle_data(self, data):
		if "style" in self._open:
			return
		self.text += data
		if self._open and re.match(r"h[1-6]$", self._open[-1]):
			self.headings[-1][1] += data


@pytest.fixture
def full_results():
	res = helpers.make_results()
	res.findings, res.readiness_score = advise(res)
	return res


def _html(results, tmp_path):
	path = report.write_html(results, str(tmp_path))
	assert path == os.path.join(str(tmp_path), "report.html")
	with open(path, encoding="utf-8") as f:
		return f.read()


def test_html_contains_all_sections(full_results, tmp_path):
	html = _html(full_results, tmp_path)
	page = Page(html)
	for heading in ["How this was worked out", "All findings", "Tests that did not run", "All test results",
			"The whole file", "How the file was read", "Renamed columns", "Type of each column", "Made with Smart Datalyzer"]:
		assert heading in page.text, heading
	# Header facts and score
	assert "customers.csv, 500 rows, 17 columns" in page.text
	assert "Readiness score: {} of 100".format(full_results.readiness_score) in page.text
	# One cobalt section and one group of tests per target
	assert html.count('<section class="field">') == 2
	for t in ["price", "churn"]:
		assert "Tests for {}".format(t) in page.text
	# Every catalogue analysis title is rendered
	for r in full_results.analyses:
		assert r.title in html, r.title
	# Image files are linked with forward slashes, never embedded
	hrefs = [v for tag, k, v in page.attrs if tag == "a" and k == "href"]
	for r in full_results.analyses:
		for p in r.plots:
			assert p.replace("\\", "/") in hrefs
	assert "plots/" in hrefs and "img" not in page.tags
	# Skip / fail reasons
	for reason in ["--no-leakage given", "ValueError: too few rows", "needs at least one numeric feature"]:
		assert reason in html
	# Every finding is listed with its advice, grouped by severity
	assert "Critical (" in html and "Warnings (" in html and "Good to know (" in html
	for f in full_results.findings:
		assert f.message.strip().rstrip(".") in page.text and f.recommendation.strip() in page.text
	# Notes, covariance link, flagged leakage row, generic analysis, row cap
	assert "sampled 5000 of 500 rows" in html
	assert "covariance_matrix.csv" in hrefs
	assert '<tr class="bad"><td>spend_x2</td>' in html
	assert "Brand New Analysis" in html and "alpha" in html
	assert "12 more rows not shown" in html  # feature_stats has 62 rows, capped at 50
	# How the file was read
	for text in ["3 malformed lines skipped", "Target 'revenue' not found", "Text turned into numbers: income",
			"Ignored columns: internal_flag", "categorical (set by you)", "price (to predict)", "all values unique"]:
		assert text in page.text, text


def test_small_p_values_are_not_shown_as_zero(full_results, tmp_path):
	html = _html(full_results, tmp_path)
	assert "&lt;0.0001" in html
	assert report.fmt_p(0.0) == "<0.0001" and report.fmt_p(1e-30) == "<0.0001"
	assert report.fmt_p(0.03) == "0.03" and report.fmt_p(None) == "-"
	card = {"kv": [], "tables": []}
	report._r_generic({"p_value": 0.0, "cols": {"a": {"shapiro_p": 0.0, "stat": 0.0}}}, card)
	assert card["kv"] == [("p_value", "<0.0001")]
	assert card["tables"][0]["rows"][0]["cells"] == ["a", "<0.0001", "0"]


def test_html_escapes_column_names(full_results, tmp_path):
	html = _html(full_results, tmp_path)
	assert "<script>alert(1)</script>" not in html
	assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


HOSTILE = ["<script>alert(1)</script>", '"><img src=x onerror=alert(2)>', "' onmouseover='alert(3)", "</style><svg onload=alert(4)>",
	"{{ 7 * 7 }}", "javascript:alert(5)"]


def _replace_text(obj, mapping):
	if isinstance(obj, str):
		return mapping.get(obj, obj)
	if isinstance(obj, dict):
		return {_replace_text(k, mapping): _replace_text(v, mapping) for k, v in obj.items()}
	return [_replace_text(v, mapping) for v in obj] if isinstance(obj, (list, tuple)) else obj


def _renamed(results, mapping):
	"""The same results with other column names, labels and class names everywhere."""
	for a in results.analyses:
		a.data, a.target = _replace_text(a.data, mapping), _replace_text(a.target, mapping)
	columns = {}
	for name, info in results.schema.columns.items():
		info.name = mapping.get(name, name)
		columns[info.name] = info
	results.schema.columns = columns
	for t in results.schema.targets:
		t.name = mapping.get(t.name, t.name)
	for f in results.findings:
		f.columns, f.target = _replace_text(f.columns, mapping), _replace_text(f.target, mapping)
		for old, new in mapping.items():
			f.title = f.title.replace(old, new)
	return results


@pytest.mark.parametrize("bad", HOSTILE)
@pytest.mark.parametrize("sample,names", [
	("churn", ["churn", "contract", "tenure_months", "income", "Monthly", "Yes", "61\u201372"]),
	("species", ["species", "bill_length", "flipper_length", "species_code", "Adelie", "32-39"]),
	("price", ["price", "area", "district", "Centre", "40-80"]),
	("plain", ["contract", "total_charges", "customer_id", "One year"]),
])
def test_text_from_the_data_cannot_become_markup(sample, names, bad, tmp_path):
	clean = Page(_html(SAMPLES[sample](), tmp_path / "clean"))
	res = _renamed(SAMPLES[sample](), {n: "{} {}".format(bad, i) for i, n in enumerate(names)})
	res.source.update(path="data/" + bad.replace("/", ""), warnings=[bad], renamed_columns={bad: bad}, sheet=bad)
	res.schema.warnings.append(bad)
	res.schema.ignored.append(bad)
	res.analyses.append(AnalysisResult(name=bad, title=bad, status="ok", data={bad: {bad: {bad: bad}}}, plots=[bad], notes=[bad]))
	res.analyses.append(AnalysisResult(name=bad, title=bad, status="failed", reason=bad))
	page = Page(_html(res, tmp_path / "bad"))
	assert set(page.tags) - {"a", "ul", "li", "caption", "wbr"} <= set(clean.tags)
	allowed = {"class", "style", "title", "role", "aria-label", "aria-hidden", "href", "scope", "tabindex", "open", "viewbox", "d",
		"lang", "charset", "name", "content", "http-equiv"}
	assert {k for _, k, _ in page.attrs} <= allowed
	assert not [v for _, k, v in page.attrs if k == "href" and ":" in v]
	assert bad in page.text  # shown as it is, not removed


@pytest.mark.parametrize("sample", sorted(SAMPLES))
def test_report_is_one_file_without_scripts(sample, tmp_path):
	html = _html(SAMPLES[sample](), tmp_path)
	page = Page(html)
	assert not {"script", "link", "iframe", "img", "object", "form"} & set(page.tags)
	assert not [k for _, k, _ in page.attrs if k.startswith("on") or k in ("src", "srcset")]
	assert not re.search(r"https?://|@import|url\((?!data:)", html)
	assert "font/woff2;base64," in html
	assert len(html) < 1_500_000
	assert os.listdir(str(tmp_path)) == ["report.html"]


@pytest.mark.parametrize("sample", sorted(SAMPLES) + ["full"])
def test_headings_in_order_and_language(sample, full_results, tmp_path):
	page = Page(_html(full_results if sample == "full" else SAMPLES[sample](), tmp_path))
	levels = [n for n, _ in page.headings]
	assert levels[0] == 1 and levels.count(1) == 1
	assert all(b <= a + 1 for a, b in zip(levels, levels[1:]))
	assert ("html", "lang", "en") in page.attrs


@pytest.mark.parametrize("sample", sorted(SAMPLES))
def test_story_sentences_are_printed_unchanged(sample, tmp_path):
	res = SAMPLES[sample]()
	story, page = build_story(res), Page(_html(res, tmp_path))
	assert page.headings[0][1] == story["headline"]
	for t in story["targets"]:
		assert t["detail"] in page.text and t["unit"] in page.text
		for caveat in t["caveats"]:
			assert caveat in page.text
		if t["meter"]:
			assert t["meter"]["left"] in page.text and t["meter"]["right"] in page.text
	for f in story["fixes"]:
		assert f["title"] in page.text and f["text"] in page.text


def test_copy_has_no_dashes_dots_or_emoji(tmp_path):
	for make in SAMPLES.values():
		text = Page(_html(make(), tmp_path)).text
		assert not re.search("[\u2014\u00b7\u2190-\u21ff\u2600-\u27bf\U0001f300-\U0001faff]", text)


def test_binary_report(tmp_path):
	html = _html(churn_results(), tmp_path)
	page = Page(html)
	assert "churn.csv, 1,500 rows, 10 columns" in page.text
	assert "Each dot is one row, grouped by contract" in page.text
	assert "49% of 790" in page.text and "18% of 391" in page.text and "22% of 319" in page.text
	assert "Share of rows where churn is Yes" in page.text
	assert "total_charges adds nothing beyond tenure_months" in page.text
	assert "signup_date, support_calls, region and income" in page.text
	assert "Fix two columns before you train a model" in page.text
	assert "All ten columns" in page.text
	assert "customer_id is not drawn or used, because it is different in nearly every row." in page.text
	assert "total_charges mostly repeats tenure_months" in page.text
	assert html.count('<article class="c">') == 9


def test_columns_that_matter_come_first():
	res = churn_results()
	grid = sections.columns_section(res, build_story(res))
	assert [re.sub("<wbr>", "", c["name"]) for c in grid["cards"]][:4] == ["churn", "contract", "tenure_months", "monthly_charges"]
	facts = {re.sub("<wbr>", "", c["name"]): (c["type"], c["tag"], c["facts"]) for c in grid["cards"]}
	assert facts["churn"] == ("Yes or no, to predict", "", "65% No, 35% Yes")
	assert facts["income"] == ("Number", "12.2% missing", "2,721 to 852,936, median 35,577, 12.2% missing. 79 outliers. Stretched scale")
	assert facts["total_charges"][1] == "Remove"
	assert facts["region"] == ("Category", "", "5 different values, 3.7% missing")
	assert [c for c, f in facts.items() if f[1]] == ["total_charges", "income"]


def test_number_target(tmp_path):
	html = _html(price_results(), tmp_path)
	page = Page(html)
	assert "price, grouped by area" in page.text and 'class="spread"' in html and "<svg" not in html
	assert "Middle value of the whole file, 265,000" in page.text
	assert "Nothing needs fixing before you train a model." in page.text and 'class="sun"' not in html


def test_several_classes(tmp_path):
	page = Page(_html(species_results(), tmp_path))
	assert "99% Adelie, of 102" in page.text
	assert "Share of each species" in page.text
	assert "and 1 column that measures the same" in page.text
	assert "Left out of the test, gives away the answer" in page.text


def test_several_targets(tmp_path):
	res, other = churn_results(), species_results()
	res.schema.targets += other.schema.targets
	res.schema.columns.update(other.schema.columns)
	res.analyses += [a for a in other.analyses if a.target]
	res.findings += other.findings
	html = _html(res, tmp_path)
	page = Page(html)
	assert html.count('<section class="field">') == 2
	for t in build_story(res)["targets"]:
		assert t["headline"] in [text for _, text in page.headings]
	assert "Fix three columns before you train a model" in page.text and "For species" in page.text


def test_no_target(tmp_path):
	page = Page(_html(plain_results(), tmp_path))
	assert "2 things to fix in churn.csv" in page.headings[0][1]
	assert "smart-datalyzer churn.csv --target column" in page.text
	assert "Tests for" not in page.text and "How this was worked out" not in page.text


@pytest.mark.parametrize("verdict", ["no", "unsure"])
def test_no_grouping_when_nothing_predicts(verdict, tmp_path):
	res = churn_results()
	res.get("prediction", "churn").data.update(verdict=verdict)  # columns still say "matters"
	page = Page(_html(res, tmp_path))
	assert "grouped by its value of churn" in page.text and "35% 529 rows" in page.text
	assert "What the prediction depends on" not in page.text and "Share of rows where" not in page.text


def test_untested_number_shows_its_spread(tmp_path):
	res = price_results()
	r = res.get("prediction", "price")
	r.status, r.reason, r.data = "skipped", "needs at least 30 rows", {}
	page = Page(_html(res, tmp_path))
	assert "price was not tested" in page.text and "Reason: needs at least 30 rows." in page.text
	assert "Bars count rows for each value of price" in page.text


def test_runs_with_only_a_few_analyses(tmp_path):
	"""Older results and limited runs have none of the new keys."""
	for make in SAMPLES.values():
		res = make()
		res.analyses = [a for a in res.analyses if a.name == "overview"]
		html = _html(res, tmp_path)
		assert "Type of each column" in html and "All ten columns" not in html and '<article' not in html
	res = churn_results()
	res.analyses = [a for a in res.analyses if a.name != "target_by_column"]
	assert "What the prediction depends on" in _html(res, tmp_path)


def _fixes(n):
	return [Finding("warning", "missing", "m{}".format(i), "Text {}.".format(i), ["c{}".format(i)], title="Fill c{}".format(i)) for i in range(n)]


@pytest.mark.parametrize("n,title", [(1, "Fix one column before"), (6, "Fix six columns before"), (8, "Fix eight columns before")])
def test_number_of_fixes(n, title, tmp_path):
	res = churn_results()
	res.findings = _fixes(n)
	html = _html(res, tmp_path)
	assert title in html
	assert ("2 more to fix" in html) == (n == 8) and ("more to fix" in html) == (n > 6)
	for i in range(n):
		assert "Text {}.".format(i) in html


def test_same_fix_for_two_targets_is_shown_once():
	res = churn_results()
	res.findings = [Finding("warning", "x", "m", "Same text.", ["income"], t, title="Fix income") for t in ("a", "b")]
	story = build_story(res)
	story["targets"] = story["targets"] * 2
	view = sections.fixes_section(res, story)
	assert len(view["first"]) == 1 and view["first"][0]["for"] == "For a and b"


def test_warnings_without_a_title_are_not_hidden(tmp_path):
	res = churn_results()
	res.findings = [Finding("critical", "x", "Something is wrong.", "Look at it.")]
	html = _html(res, tmp_path)
	assert "Nothing needs fixing" not in html and "1 warning is listed under All findings." in html


def test_more_than_sixty_columns(tmp_path):
	res = churn_results()
	charts = res.get("column_charts").data["columns"]
	for i in range(70):
		name = "extra_{}".format(i)
		res.schema.columns[name] = ColumnInfo(name, ColumnRole.NUMERIC, "int64", 5, 0.0, "x")
		charts[name] = dict(charts["tenure_months"])
	res.schema.n_cols = 80
	html = _html(res, tmp_path)
	assert html.count('<article class="c">') == 60
	assert "All 80 columns" in html and "Only 60 of the 79 charts are shown" in html and "summary.json" in html
	assert "12.2% missing</span>" in html  # columns to fix are always among those shown


def test_every_column_without_a_chart_is_named():
	res = churn_results()
	for name, role in (("note", ColumnRole.TEXT), ("one", ColumnRole.CONSTANT), ("two", ColumnRole.CONSTANT), ("gone", ColumnRole.EMPTY)):
		res.schema.columns[name] = ColumnInfo(name, role, "str", 1, 0.0, "x")
	res.schema.ignored = ["secret"]
	text = " ".join(sections.columns_section(res, build_story(res))["text"])
	assert "note is not drawn or used, because it is free text." in text
	assert "one and two are not drawn or used, because they have the same value in every row." in text
	assert "gone is not drawn or used, because it is almost empty." in text
	assert "secret was ignored, as you asked." in text


@pytest.mark.parametrize("value,title", [
	(0.99, "b repeats a"), (0.85, "b mostly repeats a"), (0.6, "b and a tend to rise together"),
	(0.3, "No two number columns are strongly related"), (-0.6, "b tends to fall as a rises"), (-0.9, "b falls as a rises"),
])
def test_correlation_headline(value, title):
	res = churn_results()
	res.get("correlation").data["matrix"] = {"columns": ["a", "b", "c"], "values": [[1, value, 0.1], [value, 1, None], [0.1, None, 1]]}
	assert sections.correlation_section(res, build_story(res))["title"] == title


def test_correlation_is_left_out_without_numbers():
	res = churn_results()
	for matrix in (None, {}, {"columns": ["a"], "values": [[1.0]]}, {"columns": ["a", "b"], "values": [[1, None], [None, 1]]}):
		res.get("correlation").data["matrix"] = matrix
		assert sections.correlation_section(res, build_story(res)) is None


def test_long_names_can_wrap(tmp_path):
	name = "average_monthly_recurring_revenue_excluding_discounts_and_refunds_in_euros"
	html = _html(_renamed(churn_results(), {"contract": name}), tmp_path)
	assert 'class="h1 long"' in html and "average_<wbr>monthly_<wbr>" in html


def test_ranking_bars_share_one_scale():
	res = _renamed(churn_results(), {"contract": "a_name_of_more_than_twenty_characters"})
	ranks = sections.target_section(res, build_story(res)["targets"][0])["ranks"]
	assert [r["long"] for r in ranks] == [True] * 3
	assert [float(r["width"]) for r in ranks] == pytest.approx([100, 4.2 / 8.9 * 100, 1.7 / 8.9 * 100], abs=0.6)


def test_truncated_file_is_said_at_the_top(tmp_path):
	res = churn_results()
	res.source["truncated"] = True
	assert "churn.csv, first 1,500 rows, 10 columns" in Page(_html(res, tmp_path)).text


def test_odd_unicode_is_written(tmp_path):
	res = _renamed(churn_results(), {"contract": "\u5951\u7d04\u306e\u7a2e\u985e", "income": "bad\udce9"})
	assert "\u5951\u7d04\u306e\u7a2e\u985e" in _html(res, tmp_path)
	report.write_json(res, str(tmp_path))


def test_empty_results_render(tmp_path):
	res = Results(source={}, schema=DatasetSchema(columns={}, targets=[], n_rows=0, n_cols=0))
	html = _html(res, tmp_path)
	assert "Made with Smart Datalyzer" in html
	assert "No issues found." in html
	assert "All test results" not in html and "Tests that did not run" not in html and "Tests for" not in html
	path = report.write_json(res, str(tmp_path))
	with open(path, encoding="utf-8") as f:
		assert json.load(f)["analyses"] == []


def test_profiling_results_render(tmp_path):
	res = helpers.make_results(targets=False)
	res.findings, res.readiness_score = advise(res)
	html = _html(res, tmp_path)
	assert "--target column" in html and "Tests for" not in html
	assert "run with a target column" in html


def test_malformed_data_falls_back(tmp_path, monkeypatch):
	def broken(d, card):
		raise KeyError("columns")
	monkeypatch.setitem(report.RENDERERS, "missing", broken)
	res = Results(source={"path": "a.csv"}, schema=DatasetSchema(columns={}, targets=[], n_rows=1, n_cols=1))
	res.add(AnalysisResult(name="missing", title="Missing Values", status=STATUS_OK, data={"columns": {"a": {"count": 1}}}))
	html = _html(res, tmp_path)
	assert "Missing Values" in html and "Could not format this result" in html


def test_json_roundtrip_numpy_and_nan(full_results, tmp_path):
	full_results.add(AnalysisResult(name="numpy_stuff", title="Numpy", status=STATUS_OK, data={
		"i": np.int64(3), "f": np.float32(1.5), "nan": float("nan"), "npnan": np.float64("nan"),
		"inf": float("inf"), "arr": np.array([1, 2]), "b": np.bool_(True), "tuple": (1, 2),
	}))
	path = report.write_json(full_results, str(tmp_path))
	assert path == os.path.join(str(tmp_path), "summary.json")
	with open(path, encoding="utf-8") as f:
		text = f.read()
	assert "NaN" not in text and "Infinity" not in text
	data = json.loads(text)
	assert data["readiness_score"] == full_results.readiness_score
	assert len(data["findings"]) == len(full_results.findings)
	assert data["schema"]["targets"][0]["task"] == "regression"
	assert "<script>alert(1)</script>" in data["schema"]["columns"]
	vif = next(a for a in data["analyses"] if a["name"] == "vif")
	assert vif["data"]["columns"]["spend"] is None  # inf -> null
	stuff = next(a for a in data["analyses"] if a["name"] == "numpy_stuff")["data"]
	assert stuff["i"] == 3 and stuff["f"] == 1.5 and stuff["nan"] is None and stuff["npnan"] is None
	assert stuff["inf"] is None and stuff["b"] is True and stuff["tuple"] == [1, 2]
	assert len(data["analyses"]) == len(full_results.analyses)


def _no_browser(monkeypatch):
	monkeypatch.delenv(report.BROWSER_ENV, raising=False)
	monkeypatch.setattr(report.shutil, "which", lambda name: None)
	monkeypatch.setattr(report.os.path, "isfile", lambda p: str(p).endswith("report.html"))


def test_write_pdf_without_a_browser(tmp_path, monkeypatch):
	html_path = report.write_html(churn_results(), str(tmp_path))
	_no_browser(monkeypatch)
	assert report.find_browser() is None and report.write_pdf(html_path) is None


def test_find_browser(tmp_path, monkeypatch):
	exe = tmp_path / "my browser"
	exe.write_text("")
	monkeypatch.setenv(report.BROWSER_ENV, str(exe))
	assert report.find_browser() == str(exe)
	monkeypatch.setenv(report.BROWSER_ENV, str(tmp_path / "missing"))
	assert report.find_browser() is None  # an explicit choice is never replaced by another browser
	monkeypatch.delenv(report.BROWSER_ENV)
	monkeypatch.setattr(report.shutil, "which", lambda name: "/bin/" + name if name == "chromium" else None)
	assert report.find_browser() == "/bin/chromium"
	monkeypatch.setattr(report.shutil, "which", lambda name: None)
	for platform, env, expected in (
			("win32", {"PROGRAMFILES(X86)": "C:"}, os.path.join("C:", "Microsoft", "Edge", "Application", "msedge.exe")),
			("darwin", {}, "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")):
		monkeypatch.setattr(report.sys, "platform", platform)
		for k, v in env.items():
			monkeypatch.setenv(k, v)
		monkeypatch.setattr(report.os.path, "isfile", lambda p, want=expected: p == want)
		assert report.find_browser() == expected


def _fake_browser(monkeypatch, tmp_path, run, root=False):
	exe = tmp_path / "browser"
	exe.write_text("")
	monkeypatch.setenv(report.BROWSER_ENV, str(exe))
	monkeypatch.setattr(report.sys, "platform", "linux")
	monkeypatch.setattr(report.os, "geteuid", lambda: 0 if root else 1000, raising=False)
	monkeypatch.setattr(report.subprocess, "run", run)


@pytest.mark.parametrize("root", [True, False])
def test_write_pdf_command(tmp_path, monkeypatch, root):
	out = tmp_path / "out"
	res = churn_results()
	res.get("vif").plots = ["plots/vif.png"]
	html_path = report.write_html(res, str(out))
	seen = {}

	def run(command, **kwargs):
		from urllib.request import url2pathname
		from urllib.parse import urlparse
		seen["command"], seen["kwargs"] = command, kwargs
		with open(url2pathname(urlparse(command[-1]).path), encoding="utf-8") as f:
			seen["html"] = f.read()
		target = next(c for c in command if c.startswith("--print-to-pdf=")).split("=", 1)[1]
		with open(target, "wb") as f:
			f.write(b"%PDF-1.4")
	_fake_browser(monkeypatch, tmp_path, run, root)
	assert report.write_pdf(html_path) == str(out / "report.pdf")
	assert ("--no-sandbox" in seen["command"]) == root
	assert not seen["kwargs"].get("shell") and seen["kwargs"]["timeout"] > 0
	assert seen["html"].count("<details open") == seen["html"].count("<details") > 5
	assert "<a " not in seen["html"] and "vif.png" in seen["html"]  # no paths of this computer in the PDF
	assert sorted(os.listdir(str(out))) == ["report.html", "report.pdf"]


def test_failed_pdf_keeps_the_old_one(tmp_path, monkeypatch):
	out = tmp_path / "out"
	html_path = report.write_html(churn_results(), str(out))
	(out / "report.pdf").write_bytes(b"old")

	def hangs(command, **kwargs):
		raise report.subprocess.TimeoutExpired(command, kwargs["timeout"])
	for run in (hangs, lambda command, **kwargs: None):
		_fake_browser(monkeypatch, tmp_path, run)
		assert report.write_pdf(html_path) is None
		assert (out / "report.pdf").read_bytes() == b"old"
		assert sorted(os.listdir(str(out))) == ["report.html", "report.pdf"]


@pytest.mark.slow
def test_write_pdf_with_a_real_browser(tmp_path, monkeypatch):
	if report.find_browser() is None:
		if not os.path.exists("/opt/pw-browsers/chromium"):
			pytest.skip("no Chrome, Edge or Chromium here")
		monkeypatch.setenv(report.BROWSER_ENV, "/opt/pw-browsers/chromium")
	pdf = report.write_pdf(report.write_html(churn_results(), str(tmp_path / "a folder")))
	assert pdf is not None and pdf.endswith("report.pdf")
	with open(pdf, "rb") as f:
		assert f.read(5) == b"%PDF-"


def test_write_html_creates_output_dir(tmp_path):
	out = os.path.join(str(tmp_path), "nested", "reports")
	path = report.write_html(Results(source={}, schema=DatasetSchema({}, [], 0, 0)), out)
	assert os.path.isfile(path)
