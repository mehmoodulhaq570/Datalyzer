"""The sentences shared by the terminal and the report."""

from datalyzer.story import build_story, fmt_number, fmt_percent
from tests.sample_results import churn_results, plain_results, price_results, species_results


def test_binary_story():
	s = build_story(churn_results())
	t = s["targets"][0]
	assert s["headline"] == t["headline"] == "You can predict churn, and contract matters most"
	assert t["short"] == "69% right" and t["guess_short"] == "guessing gets 50%"
	assert [m["name"] for m in t["matters"]] == ["contract", "tenure_months", "monthly_charges"]
	assert t["matters"][0]["points"] == 8.9
	assert t["repeats"] == [{"name": "total_charges", "of": "tenure_months"}]
	assert "total_charges" not in t["no_link"] and "signup_date" in t["no_link"]
	assert [f["title"] for f in s["fixes"]] == ["Fill the gaps in income", "Remove total_charges"]


def test_number_target_talks_about_error_not_accuracy():
	t = build_story(price_results())["targets"][0]
	assert t["short"] == "off by 31,250 on average"
	assert t["guess_short"] == "guessing is off by 98,400"
	assert "right" not in t["detail"]
	assert not any("Accuracy" in c for c in t["caveats"])


def test_excluded_column_is_explained():
	t = build_story(species_results())["targets"][0]
	assert t["excluded"] == ["species_code"]
	assert any("species_code" in c and "gives away" in c for c in t["caveats"])


def test_headline_never_oversells():
	r = churn_results()
	p = r.ok("prediction", "churn")
	for verdict, text in (("no", "This file does not predict churn"),
			("unsure", "Too few examples to tell if churn can be predicted"),
			("weak", "You can partly predict churn, and contract matters most")):
		p.data["verdict"] = verdict
		assert build_story(r)["headline"] == text
	p.status, p.reason = "skipped", "no usable feature columns"
	t = build_story(r)["targets"][0]
	assert t["verdict"] == "untested" and "no usable feature columns" in t["detail"]


def test_no_target():
	s = build_story(plain_results())
	assert s["targets"] == [] and s["headline"] == "2 things to fix in churn.csv"


def test_number_formats():
	assert [fmt_number(v) for v in (1234567, 12.345, 0.04217, 0, 250.4)] == ["1,234,567", "12.3", "0.042", "0", "250"]
	assert fmt_percent(0.999) == "over 99%" and fmt_percent(1.0) == "100%" and fmt_percent(0.685) == "69%"


def test_repeated_id_is_a_caveat():
	r = churn_results()
	assert not any("customer_id" in c for c in build_story(r)["targets"][0]["caveats"])
	r.schema.columns["customer_id"].n_unique = 300
	assert any("Several rows share the same customer_id" in c for c in build_story(r)["targets"][0]["caveats"])
