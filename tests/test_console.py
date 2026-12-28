"""The short terminal answer, and output on terminals that are not UTF-8."""

import io
import os
import subprocess
import sys

import pytest
from rich.console import Console

from datalyzer.console_report import render_console, render_summary
from datalyzer.contracts import AnalysisResult
from tests.conftest import REPO_ROOT
from tests.sample_results import churn_results, plain_results, price_results, species_results


def _text(results, render=render_summary, width=90):
	buf = io.StringIO()
	render(results, Console(file=buf, width=width, force_terminal=False, color_system=None))
	return buf.getvalue()


def test_short_answer():
	r = churn_results()
	r.outputs = {"html": "reports/report.html"}
	text = _text(r)
	assert "churn.csv  1,500 rows, 10 columns" in text
	assert "You can predict churn: 69% right  guessing gets 50%" in text
	assert "income         12.2% missing. Fill with the median" in text
	assert "Report saved: reports/report.html" in text
	assert len(text.splitlines()) <= 20 and "\n\n\n" not in text


@pytest.mark.parametrize("make", [churn_results, price_results, species_results, plain_results])
def test_details_render_for_every_kind_of_run(make):
	text = _text(make(), render_console, width=140)
	assert "could not render" not in text.lower() and "SUMMARY" in text


def test_number_target_and_similar_columns():
	assert "off by 31,250 on average" in _text(price_results())
	assert "with 1 similar column" in _text(species_results())


def test_no_target_explains_the_next_step():
	text = _text(plain_results())
	assert "2 things to fix in churn.csv" in text and "--target COLUMN" in text


def test_several_targets_each_get_an_answer():
	r, other = churn_results(), species_results()
	r.schema.targets += other.schema.targets
	r.analyses += [a for a in other.analyses if a.target]
	r.findings += other.findings
	text = _text(r)
	assert "You can predict churn" in text and "You can predict species" in text
	assert text.count("Gives away the answer") == 1 and text.count("12.2% missing") == 1


def test_names_from_the_file_are_shown_as_they_are():
	r = churn_results()
	d = r.ok("prediction", "churn").data
	d["columns"][0]["name"] = "[red]price[/red] " + "x" * 80
	text = _text(r)
	assert "[red]price[/red]" in text and "x" * 40 not in text


def test_failures_are_mentioned():
	r = churn_results()
	r.add(AnalysisResult("vif", "VIF", "failed", reason="boom"))
	assert "1 check could not run" in _text(r)


@pytest.mark.parametrize("encoding", ["cp1252", "ascii", "cp437"])
def test_other_encodings_do_not_crash(encoding, tmp_path):
	path = tmp_path / "caf\u00e9.csv"
	path.write_text("city,n\n" + "\n".join("K\u00f6ln \u6771\u4eac {},{}".format(i % 4, i) for i in range(60)), encoding="utf-8")
	env = dict(os.environ, PYTHONIOENCODING=encoding, PYTHONPATH=REPO_ROOT)
	for extra in ([], ["--details"]):
		proc = subprocess.run([sys.executable, "-m", "datalyzer", str(path), "--target", "n", "--output-dir", str(tmp_path / "o")] + extra,
			env=env, capture_output=True, timeout=300)
		assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
		assert b"UnicodeEncodeError" not in proc.stderr
