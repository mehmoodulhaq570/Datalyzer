"""Datasets where the truth is known, because the test decides what causes what.

These are the "done when" checks of the plan: noise never matters, a leak is left
out, copies are one group, and a file without signal is not called predictive.
"""

import numpy as np
import pandas as pd
import pytest

from datalyzer import prediction as M
from datalyzer.contracts import RunOptions, TaskType
from datalyzer.pipeline import run_pipeline

SEEDS = (0, 1, 2)


def run(df, target, tmp_path):
	path = tmp_path / "data.csv"
	df.to_csv(path, index=False)
	return run_pipeline(RunOptions(path=str(path), targets=[target], output_dir=str(tmp_path / "out"), plots=False,
		report=False, use_cache=False))


def predict(df, target, tmp_path):
	"""(prediction data, {column: its entry}) of a full pipeline run."""
	r = run(df, target, tmp_path).get("prediction", target)
	assert r.status == "ok", r.reason
	return r.data, {m: c for c in r.data["columns"] for m in c["members"]}


def noise_columns(rng, n):
	"""Columns of every kind that have nothing to do with any target."""
	return pd.DataFrame({
		"noise_number": rng.normal(size=n),
		"noise_skewed": np.exp(rng.normal(10, 1, n)).round(2),
		"noise_group": rng.choice(["north", "south", "east", "west"], n),
		"noise_many": rng.choice(["v%d" % i for i in range(40)], n),
		"noise_flag": rng.choice(["yes", "no"], n),
		"noise_date": (pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 1500, n), unit="D")).strftime("%Y-%m-%d"),
	})


def churn(seed, n=1200):
	"""contract, tenure and monthly cause churn; total is tenure * monthly and adds nothing."""
	rng = np.random.default_rng(seed)
	contract = rng.choice(["Monthly", "One year", "Two year"], n, p=[0.5, 0.3, 0.2])
	tenure = rng.integers(1, 73, n)
	monthly = rng.uniform(20, 130, n).round(2)
	score = -0.8 + 1.9 * (contract == "Monthly") - 0.05 * (tenure - 36) + 0.028 * (monthly - 75)
	df = pd.DataFrame({"contract": contract, "tenure": tenure, "monthly": monthly,
		"total": (tenure * monthly * rng.normal(1, 0.03, n)).round(2)})
	df = pd.concat([df, noise_columns(rng, n)], axis=1)
	df["churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-score)), "Yes", "No")
	return df


@pytest.mark.parametrize("seed", SEEDS)
def test_two_classes_with_a_redundant_product(seed, tmp_path):
	results = run(churn(seed), "churn", tmp_path)
	d = results.ok("prediction", "churn").data
	status = {c["name"]: c["status"] for c in d["columns"]}
	assert d["verdict"] == "yes" and d["guess"] == 0.5
	assert {c for c, s in status.items() if s == "matters"} == {"contract", "tenure", "monthly"}
	assert status["total"] == "repeats"
	assert next(c for c in d["columns"] if c["name"] == "total")["repeats"] in ("tenure", "monthly")
	assert all(s == "no_link" for c, s in status.items() if c.startswith("noise"))
	importances = list(results.ok("feature_importance", "churn").data["importances"])
	assert set(importances[:3]) == {"contract", "tenure", "monthly"}
	fixes = [f for f in results.findings if f.title]
	assert not any(c in ("contract", "tenure", "monthly") for f in fixes for c in f.columns)


def target_without_cause(kind, rng, n):
	if kind == "two":
		return rng.choice(["no", "yes"], n, p=[0.7, 0.3])
	if kind == "many":
		return rng.choice(["a", "b", "c", "d"], n, p=[0.4, 0.3, 0.2, 0.1])
	return np.exp(rng.normal(3, 1, n)).round(2)


@pytest.mark.parametrize("n", [60, 400])
@pytest.mark.parametrize("kind", ["two", "many", "number"])
def test_noise_is_not_called_predictive(kind, n, tmp_path):
	for seed in range(4):
		rng = np.random.default_rng(100 + seed)
		df = noise_columns(rng, n).assign(y=target_without_cause(kind, rng, n))
		d, columns = predict(df, "y", tmp_path)
		assert d["verdict"] in ("no", "unsure"), (seed, d)
		assert all(c["status"] == "no_link" for c in columns.values()), (seed, columns)


def test_no_signal_reaches_the_advice(tmp_path):
	rng = np.random.default_rng(5)
	results = run(noise_columns(rng, 1500).assign(y=rng.choice(["no", "yes"], 1500)), "y", tmp_path)
	assert results.ok("prediction", "y").data["verdict"] == "no"
	assert any(f.category == "no_signal" and f.severity == "critical" for f in results.findings)
	assert results.readiness_score <= 85


@pytest.mark.parametrize("seed", SEEDS)
def test_leak_is_left_out_and_the_real_cause_found(seed, tmp_path):
	rng = np.random.default_rng(seed)
	n = 500
	cause = rng.normal(size=n)
	y = np.where(cause + rng.normal(0, 0.7, n) > 0, 1, 0)
	df = noise_columns(rng, n).assign(cause=cause, same_answer=np.where(y == 1, "survived", "died"), y=y)
	results = run(df, "y", tmp_path)
	d = results.ok("prediction", "y").data
	assert d["excluded"] == ["same_answer"]
	assert [c["name"] for c in d["columns"] if c["status"] == "matters"] == ["cause"]
	assert 0.65 < d["score"] < 0.95
	assert [f.title for f in results.findings if f.title][0] == "Remove same_answer"


@pytest.mark.parametrize("seed", SEEDS)
def test_copies_are_one_group(seed, tmp_path):
	rng = np.random.default_rng(seed)
	n = 400
	size, other = rng.normal(50, 10, n), rng.normal(size=n)
	level = rng.integers(1, 4, n)
	df = noise_columns(rng, n).assign(
		size=size, size_mm=size * 10 + rng.normal(0, 1, n), size_log=np.log(size), other=other, level=level,
		level_name=pd.Series(level).map({1: "First", 2: "Second", 3: "Third"}),
		y=size + 6 * other + 9 * level + rng.normal(0, 3, n))
	d, columns = predict(df, "y", tmp_path)
	assert sorted(columns["size"]["members"]) == ["size", "size_log", "size_mm"]
	assert sorted(columns["level"]["members"]) == ["level", "level_name"]
	assert columns["other"]["members"] == ["other"]
	assert {c["name"] for c in d["columns"] if c["status"] == "matters"} == {
		columns["size"]["name"], columns["level"]["name"], "other"}


@pytest.mark.parametrize("seed", SEEDS)
def test_number_target(seed, tmp_path):
	rng = np.random.default_rng(seed)
	n = 400
	area, district = rng.uniform(40, 200, n), rng.choice(["Centre", "Harbour", "North"], n)
	price = area * 2000 * pd.Series(district).map({"Centre": 1.5, "Harbour": 1.0, "North": 0.7}) + rng.normal(0, 15000, n)
	d, columns = predict(noise_columns(rng, n).assign(area=area, district=district, price=price.round()), "price", tmp_path)
	assert d["metric"] == "mae" and d["verdict"] == "yes" and d["score"] < 0.4 * d["guess"]
	assert d["guess"] == pytest.approx((price - price.median()).abs().mean(), rel=0.03)
	assert d["gain"] == pytest.approx(1 - d["score"] / d["guess"], abs=1e-3)
	assert [c["name"] for c in d["columns"] if c["status"] == "matters"] == ["area", "district"]


@pytest.mark.parametrize("seed", SEEDS)
def test_many_classes_and_a_rare_one(seed, tmp_path):
	rng = np.random.default_rng(seed)
	n = 450
	kind = rng.integers(0, 3, n)
	length, width = kind * 3 + rng.normal(0, 1.2, n), (kind == 1) * 4 + rng.normal(0, 1.2, n)
	names = np.array(["cat", "dog", "fish"], dtype=object)[kind]
	names[:3] = "unicorn"
	r = run(noise_columns(rng, n).assign(length=length, width=width, y=names), "y", tmp_path).get("prediction", "y")
	d = r.data
	assert d["guess"] == pytest.approx(1 / 3, abs=1e-3) and d["verdict"] == "yes" and d["rows_used"] == n - 3
	assert any("unicorn" in note for note in r.notes)
	assert {c["name"] for c in d["columns"] if c["status"] == "matters"} == {"length", "width"}


def test_weak_link_is_weak(tmp_path):
	rng = np.random.default_rng(3)
	n = 3000
	x = rng.normal(size=n)
	d, columns = predict(noise_columns(rng, n).assign(x=x, y=np.where(rng.random(n) < 0.5 + 0.08 * np.sign(x), "Yes", "No")),
		"y", tmp_path)
	assert d["verdict"] == "weak" and columns["x"]["status"] == "matters"


def test_repeated_id_is_not_a_cause(tmp_path):
	rng = np.random.default_rng(1)
	person = np.repeat(np.arange(1, 41), 5)
	kind = np.repeat(rng.choice(["rest", "walk", "run"], 40), 5)
	pulse = pd.Series(kind).map({"rest": 80, "walk": 95, "run": 130}) + rng.normal(0, 5, 200)
	d, columns = predict(pd.DataFrame({"id": person, "kind": kind, "pulse": pulse.round(1)}), "pulse", tmp_path)
	assert list(columns) == ["kind"] and columns["kind"]["status"] == "matters"


def test_same_file_gives_the_same_answer(tmp_path):
	df = churn(0, 300)
	assert predict(df, "churn", tmp_path)[0] == predict(df, "churn", tmp_path)[0]


# --- the decision rules on their own -----------------------------------------

@pytest.mark.parametrize("gain,error,rows,verdict", [
	(0.9, 0.02, 49, "unsure"), (0.9, 0.05, 60, "yes"), (0.1, 0.02, 2000, "weak"), (0.03, 0.005, 9000, "no"),
	(0.0, 0.02, 1000, "no"), (0.1, 0.1, 80, "unsure"), (-0.2, 0.05, 200, "no"),
])
def test_verdict(gain, error, rows, verdict):
	assert M.decide_verdict(gain, error, rows) == verdict


def test_chains_are_not_one_group():
	"""a~b and b~c are near-copies but a and c are not: complete linkage keeps them apart."""
	from datalyzer.schema import infer_schema
	rng = np.random.default_rng(0)
	a = rng.normal(size=2000)
	b = a + rng.normal(0, 0.42, 2000)
	c = b + rng.normal(0, 0.45, 2000)
	df = pd.DataFrame({"a": a, "b": b, "c": c})
	relations = M.Relations(df, infer_schema(df), ["a", "b", "c"])
	assert relations.strength("a", "b") > 0.9 and relations.strength("b", "c") > 0.9 > relations.strength("a", "c")
	assert sorted(len(g.members) for g in M.group_copies(relations, {})) == [1, 2]


def test_two_columns_that_are_almost_always_no_are_not_copies():
	from datalyzer.schema import infer_schema
	rng = np.random.default_rng(0)
	df = pd.DataFrame({c: np.where(rng.random(1000) < 0.02, "yes", "no") for c in "ab"})
	assert not M.Relations(df, infer_schema(df), ["a", "b"]).copies()[0, 1]


def test_task_types_are_as_intended(tmp_path):
	results = run(churn(0, 200), "churn", tmp_path)
	assert results.schema.target("churn").task == TaskType.BINARY


def test_report_shows_the_real_range_not_the_axis(tmp_path):
	"""Chart edges are rounded outwards; the text under a chart must not repeat them as facts."""
	path = tmp_path / "prices.csv"
	rng = np.random.default_rng(3)
	price = np.clip(rng.lognormal(7.5, 0.8, 800), 326, 18823).round()
	price[0], price[1] = 326, 18823
	pd.DataFrame({"price": price}).to_csv(path, index=False)
	from datalyzer.pipeline import run_pipeline
	from datalyzer.contracts import RunOptions
	res = run_pipeline(RunOptions(path=str(path), output_dir=str(tmp_path / "out"), use_cache=False))
	chart = res.ok("column_charts").data["columns"]["price"]
	assert (chart["min"], chart["max"]) == (326, 18823)
	assert "326 to 18,823" in (tmp_path / "out" / "report.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("no,yes", [("No", "Yes"), ("нет", "да"), ("nein", "ja"), ("não", "sim")])
def test_yes_is_the_highlighted_answer_in_other_languages(no, yes):
	from datalyzer.prep import two_way_order
	assert two_way_order([yes, no], {yes: 9, no: 1}) == [no, yes]


def test_a_year_column_counts_as_time():
	from datalyzer.prediction import _is_year
	assert _is_year(pd.Series([1999, 2004, None]), "model_year") and _is_year(pd.Series([2001]), "Year")
	assert not _is_year(pd.Series([1, 2, 3]), "year") and not _is_year(pd.Series([2001]), "yearly_income")
