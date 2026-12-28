"""
The plain-language summary of a run: headline, what to fix, what matters.

build_story(results) is the single source for the sentences shown in the
terminal and in report.html, so the two can never disagree. It only reads
`results`, never prints, and copes with missing analyses.

	{"file", "rows", "cols",
	 "headline",                 # for a run without a target; otherwise targets[0]["headline"]
	 "targets": [{
	     "name", "task", "verdict",          # yes | weak | no | unsure | untested
	     "headline", "detail",
	     "claim",                            # the headline without what matters: "You can predict churn"
	     "short",                            # "69% right", "off by 2.1"
	     "guess_short",                      # "guessing gets 50%", "guessing is off by 6.5"
	     "meter": {"value": 0-1, "left", "right"} | None,
	     "matters": [{"name", "members", "drop", "points"}],     # points = drop * 100
	     "repeats": [{"name", "of"}], "no_link": [col], "excluded": [col],
	     "unit",                             # what the points mean
	     "caveats": [str]}],
	 "fixes": [{"title", "text", "short", "columns", "severity", "target"}]}
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional

from datalyzer.contracts import SEVERITY_CRITICAL, SEVERITY_WARNING, ColumnRole, Results, TaskType

FIX_SEVERITIES = (SEVERITY_CRITICAL, SEVERITY_WARNING)


def fmt_number(v: Any) -> str:
	"""Short, readable number: 1,234 / 12.3 / 0.042."""
	try:
		f = float(v)
	except (TypeError, ValueError):
		return str(v)
	if not math.isfinite(f):
		return "-"
	a = abs(f)
	if a >= 1e15 or (0 < a < 1e-4):
		return "{:.2e}".format(f)
	if f == int(f) or a >= 1000:
		return "{:,.0f}".format(f)
	if a >= 100:
		return "{:,.0f}".format(f)
	if a >= 1:
		return "{:.1f}".format(f)
	return "{:.2g}".format(f)


def fmt_percent(share: float) -> str:
	"""0.685 -> 69%. Never rounds a real result to exactly 0% or 100%."""
	p = float(share) * 100
	if 0 < p < 0.5:
		return "under 1%"
	if 99.5 <= p < 100:
		return "over 99%"
	return "{:.0f}%".format(math.floor(p + 0.5))


def build_story(results: Results) -> Dict[str, Any]:
	schema = results.schema
	path = str((results.source or {}).get("path") or "")
	fixes = [
		{"title": f.title, "text": f.recommendation, "short": f.short or f.message, "columns": list(f.columns),
		 "severity": f.severity, "target": f.target}
		for f in results.findings if f.title and f.severity in FIX_SEVERITIES
	]
	targets = [_target_story(results, t) for t in schema.targets]
	name = os.path.basename(path.replace("\\", "/")) or "dataset"
	return {
		"file": name,
		"rows": schema.n_rows,
		"cols": schema.n_cols + len(schema.ignored),
		"headline": targets[0]["headline"] if targets else _plain_headline(name, len(fixes)),
		"targets": targets,
		"fixes": fixes,
	}


def _plain_headline(name: str, n_fixes: int) -> str:
	if not n_fixes:
		return "Nothing in {} needs fixing".format(name)
	return "{} {} to fix in {}".format(n_fixes, "thing" if n_fixes == 1 else "things", name)


def _target_story(results: Results, info: Any) -> Dict[str, Any]:
	name = str(info.name)
	r = results.get("prediction", info.name)
	d = r.data if r is not None and r.status == "ok" else {}
	story: Dict[str, Any] = {
		"name": name, "task": TaskType(info.task).value, "verdict": d.get("verdict") or "untested",
		"headline": "", "claim": "", "detail": "", "short": "", "guess_short": "", "meter": None,
		"matters": [], "repeats": [], "no_link": [], "excluded": [str(c) for c in d.get("excluded") or []],
		"unit": "", "caveats": [],
	}
	if not d:
		story["headline"] = story["claim"] = "{} was not tested".format(name)
		reason = (r.reason if r is not None else None) or "the prediction test was not part of this run"
		story["detail"] = "Reason: {}.".format(str(reason).rstrip("."))
		return story

	for c in d.get("columns") or []:
		members = [str(m) for m in c.get("members") or [c["name"]]]
		if c.get("status") == "matters":
			story["matters"].append({"name": str(c["name"]), "members": members, "drop": c["drop"],
				"points": round(float(c["drop"]) * 100, 1)})
		elif c.get("status") == "repeats":
			story["repeats"].append({"name": str(c["name"]), "of": c.get("repeats")})
		else:
			story["no_link"].extend(members)

	_scores(story, d)
	story["claim"] = _claim(name, story["verdict"])
	story["headline"] = _headline(story["claim"], story["verdict"], story["matters"])
	story["caveats"] = _caveats(story, d) + _repeated_ids(results.schema)
	return story


def _scores(story: Dict[str, Any], d: Dict[str, Any]) -> None:
	score, guess = float(d["score"]), float(d["guess"])
	value = max(0.0, min(1.0, float(d.get("gain") or 0.0)))
	if d.get("metric") == "mae":
		s, g = fmt_number(score), fmt_number(guess)
		story["short"] = "off by {} on average".format(s)
		story["guess_short"] = "guessing is off by {}".format(g)
		story["detail"] = ("Off by {} on average, on rows the test model had not seen. "
			"Always guessing the middle value is off by {}.".format(s, g))
		story["meter"] = {"value": value, "left": "{} off, guessing".format(g), "right": "0 off, perfect"}
		story["unit"] = "Extra error when a column is scrambled, as a percentage of the error from guessing"
	else:
		s, g = fmt_percent(score), fmt_percent(guess)
		story["short"] = "{} right".format(s)
		story["guess_short"] = "guessing gets {}".format(g)
		story["detail"] = "{} right on rows the test model had not seen. Guessing gets {}.".format(s, g)
		story["meter"] = {"value": value, "left": "{} guessing".format(g), "right": "100% perfect"}
		story["unit"] = "Points of accuracy lost when a column is scrambled"


def _claim(name: str, verdict: str) -> str:
	return {
		"no": "This file does not predict {}",
		"unsure": "Too few examples to tell if {} can be predicted",
		"weak": "You can partly predict {}",
	}.get(verdict, "You can predict {}").format(name)


def _headline(claim: str, verdict: str, matters: List[Dict[str, Any]]) -> str:
	if verdict in ("no", "unsure") or not matters:
		return claim
	if len(matters) == 1:
		return "{}, using {}".format(claim, matters[0]["name"])
	return "{}, and {} matters most".format(claim, matters[0]["name"])


def _caveats(story: Dict[str, Any], d: Dict[str, Any]) -> List[str]:
	out = []
	if story["excluded"]:
		out.append("Tested without {}, because {} the answer.".format(
			_join(story["excluded"]), "it gives away" if len(story["excluded"]) == 1 else "they give away"))
	if d.get("time_column"):
		out.append("Test rows were picked at random. Predicting later dates from earlier ones is usually harder.")
	if d.get("metric") != "mae":
		out.append("Accuracy counts every class equally, however many rows it has.")
	return out


def _repeated_ids(schema: Any) -> List[str]:
	"""Several rows per person, machine, ...: some land in the training rows and some in the test rows."""
	for name, info in schema.columns.items():
		if info.role == ColumnRole.ID and 1 < info.n_unique < 0.9 * schema.n_rows * (1 - info.missing_pct / 100):
			return ["Several rows share the same {0}, and the model may recognise them. "
				"Expect a lower score for a new {0}.".format(name)]
	return []


def _join(names: List[str], limit: int = 4) -> str:
	shown = [str(n) for n in names[:limit]]
	if len(names) > limit:
		shown.append("{} more".format(len(names) - limit))
	return shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]


def fixes_for(story: Dict[str, Any], target: Optional[str] = None) -> List[Dict[str, Any]]:
	"""Fixes for the whole file plus those of `target`."""
	return [f for f in story["fixes"] if f["target"] is None or f["target"] == target]
