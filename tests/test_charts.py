"""Tests for datalyzer.charts: the numbers behind the pictures, not only that something is drawn."""

import re

import pytest

from datalyzer import charts
from tests.sample_results import churn_results


def _heights(html):
	return [float(x) for x in re.findall(r"height:([\d.]+)%", html)]


def _dots(svg_class, html):
	"""Dots per class colour in the svgs of one layout."""
	out = {}
	for svg in re.findall(r'<svg class="{}".*?</svg>'.format(svg_class), html):
		for k, d in re.findall(r'<path class="k(\d)" d="([^"]*)"', svg):
			out[int(k)] = out.get(int(k), 0) + d.count("h0")
	return out


@pytest.mark.parametrize("total,expected", [(0, 1), (1600, 1), (1601, 2), (4500, 3), (20150, 15), (1_000_000, 800)])
def test_rows_per_dot(total, expected):
	per = charts.rows_per_dot(total)
	assert per == expected and total / per <= charts.MAX_DOTS


def test_dot_counts_add_up():
	assert charts.dot_counts([402, 388], 1) == [402, 388]
	for counts in ([5390, 5190], [1, 1, 1], [0, 7], [999, 1], [10, 20, 30, 40, 50]):
		dots = charts.dot_counts(counts, 15)
		assert sum(dots) == max(1, int(sum(counts) / 15 + 0.5))
		assert all(abs(d - c * sum(dots) / sum(counts)) < 1 for d, c in zip(dots, counts))


def test_one_dot_per_row_in_both_layouts():
	groups = [{"label": g, "n": sum(c), "counts": c, "big": "", "of": "", "tip": ""} for g, c in
		(("Monthly", [388, 402]), ("One year", [71, 320]), ("Two year", [70, 249]))]
	html = charts.dots(groups, [0, 1], "label")
	assert _dots("dw", html) == _dots("dn", html) == {0: 529, 1: 971}


def test_dots_stay_inside_and_never_overlap():
	svg = charts._dot_svg([7, 6, 0, 3], [0, 1, 2, 3], 5, True, "dw", 100)
	width, height = map(int, re.search(r'viewBox="0 0 (\d+) (\d+)"', svg).groups())
	seen = []
	for d in re.findall(r' d="([^"]*)"', svg):
		for x, y, rest in re.findall(r"M([\d.]+) ([\d.]+)h0((?:m0 1h0)*)", d):
			seen += [(float(x), float(y) + i) for i in range(rest.count("m") + 1)]
	assert len(seen) == len(set(seen)) == 16
	assert all(0 < x < width and 0 < y < height for x, y in seen)


@pytest.mark.parametrize("sizes", [[790, 391, 319], [100], [5, 5], [700, 420, 150, 90, 60, 40, 12, 3], [1595, 1], [1] * 8, [200] * 8])
def test_dot_layout_fits_and_uses_one_dot_size(sizes):
	lay = charts.dot_layout(sizes)
	assert sum(lay["groups"]) + lay["gap"] * (len(sizes) - 1) <= 100.01
	assert all(c * lay["rows"] >= n for c, n in zip(lay["cols"], sizes))
	pitch = [g * s / 100 / c for g, s, c in zip(lay["groups"], lay["svgs"], lay["cols"])]
	assert max(pitch) - min(pitch) < 1e-6 and all(0 < s <= 100.001 for s in lay["svgs"])


def test_percent_never_hides_a_real_share():
	assert [charts.percent(x) for x in (0, 0.001, 0.4545, 0.499, 0.999, 1)] == ["0%", "<1%", "45%", "50%", ">99%", "100%"]


def test_numbers_that_differ_look_different():
	assert charts.numbers([1000.0, 1000.1, 1000.2]) == ["1,000.0", "1,000.1", "1,000.2"]
	assert charts.numbers([1990, 2005, 2020]) == ["1990", "2005", "2020"]
	assert charts.numbers([2721, 852936]) == ["2,721", "852,936"]
	assert charts.numbers([10000, 100000, 1400000], compact=True) == ["10K", "100K", "1.4M"]


def test_histogram_heights_follow_the_counts():
	c = churn_results().get("column_charts").data["columns"]["tenure_months"]
	html = charts.column_chart("tenure_months", c)
	assert _heights(html) == pytest.approx([n / max(c["counts"]) * 100 for n in c["counts"]], abs=0.01)
	assert 'title="1 to 4.5: 109 rows"' in html


def test_log_axis_puts_powers_of_ten_where_they_belong():
	c = churn_results().get("column_charts").data["columns"]["income"]
	ticks = charts._ticks([float(e) for e in c["edges"]], True)
	assert [t for _, t in ticks] == ["10K", "100K"]
	assert [p for p, _ in ticks] == pytest.approx([22.6, 62.7], abs=0.5)
	# negative or zero edges do not break it
	assert charts._ticks([0.0, 1.0, 5.0], True) == [(0, "0"), (100, "5")]


def test_bars_other_and_empty():
	c = {"kind": "bars", "labels": ["a", "b"], "counts": [10, 5], "other": 20, "n_unique": 9}
	html = charts.column_chart("x", c)
	assert _heights(html) == [50.0, 25.0, 100.0] and "7 more values: 20 rows" in html
	assert charts.column_chart("x", {"kind": "bars", "labels": [], "counts": [], "other": 0, "n_unique": 0}) == ""
	assert charts.column_chart("x", {"kind": "histogram", "edges": [0, 1], "counts": [0]}) == ""
	assert charts.column_chart("x", {"kind": "something new"}) == ""


def test_long_labels_lie_down_and_no_row_is_lost():
	labels = ["Occupation with a long name {}".format(i) for i in range(12)]
	html = charts.column_chart("job", {"kind": "bars", "labels": labels, "counts": list(range(1, 13)), "other": 8, "n_unique": 20})
	assert 'class="hb tight"' in html
	shown = [int(x) for x in re.findall(r'class="hv">(\d+)<', html)]
	assert sum(shown) == sum(range(1, 13)) + 8 and shown[:4] == [12, 11, 10, 9]
	assert "16 more values" in html and "\u202611" in html


def test_value_bars_share_one_scale():
	items = [{"label": "a", "value": 0.2, "text": "20%", "tip": ""}, {"label": "b", "value": 0.4, "text": "40%", "tip": ""}]
	assert _heights(charts.value_bars(items, 0.8, "x")) == [25.0, 50.0]


def test_stacked_bars_use_the_class_colours():
	html = charts.stacked_bars([{"label": "a", "n": 4, "counts": [1, 0, 3]}], ["x", "y", "z"], "l")
	assert re.findall(r'class="k(\d)" style="flex-grow:(\d+)"', html) == [("0", "1"), ("2", "3")]
	assert "a: x 25%, z 75%" in html


def test_spread_positions():
	html = charts.spread([{"label": "g", "n": 10, "q1": 20, "median": 50, "q3": 80}, {"label": "h", "n": 5, "q1": 0, "median": 0, "q3": 100}], 50, "x")
	assert '<i style="left:20.00%;width:60.00%"></i>' in html and '<b style="left:50.00%"></b>' in html
	assert charts.spread([{"label": "g", "n": 1, "q1": 3, "median": 3, "q3": 3}], None, "x")  # no spread at all


@pytest.mark.parametrize("lo,hi", [(0, 1), (-5, 5), (128000, 637500), (0.001, 0.0042), (7, 7), (0, 0), (1e12, 3e12)])
def test_nice_ticks_cover_the_range(lo, hi):
	ticks = charts.nice_ticks(lo, hi)
	assert ticks[0] <= lo and ticks[-1] >= hi and 2 <= len(ticks) <= 8


def test_heatmap_colours():
	for step in range(-100, 101, 5):
		back, ink, dark_back, dark_ink = charts.cell_colours(step / 100)
		assert charts.contrast(back, ink) >= 4.5 and charts.contrast(dark_back, dark_ink) >= 4.5
	assert charts.cell_colours(0)[0] == charts.LIGHT["zero"] and charts.cell_colours(1)[0] == charts.LIGHT["pos"]
	html = charts.heatmap(["a", "b", "c"], [[1, 0.5, -0.004], [0.5, 1, None], [-0.004, None, 1]])
	assert re.findall(r'class="h"[^>]*>([^<]+)<', html) == ["0.50", "0.00"] and "could not be worked out" in html


def test_colours_on_the_blue_field_are_visible():
	css = open(charts.__file__.replace("charts.py", "templates/report.css"), encoding="utf-8").read()
	fields = re.findall(r"--field:(#\w+)", css)
	marks = re.findall(r"--(?:no|yes):(#\w+)", css) + re.findall(r"\.k[234]\{background:(#\w+);stroke", css)
	assert len(fields) == 2 and len(marks) == 5
	for field in fields:
		for mark in marks:
			mark = "#ffffff" if mark == "#fff" else mark
			assert charts.contrast(field, mark) >= 3
		assert charts.contrast(field, "#d3daff") >= 4.5


def test_soft_escapes_and_adds_breaks():
	assert charts.soft("a_b") == "a_<wbr>b" and charts.soft("sea-ice.csv") == "sea-<wbr>ice.csv"
	assert charts.soft('<b>_"x') == '&lt;b&gt;_&#34;x'
