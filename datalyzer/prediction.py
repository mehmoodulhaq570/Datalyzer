"""
Can the target be predicted, and from which columns?

run_prediction() cross-validates a random forest on held-out rows, compares it
with guessing, and scrambles every group of near-copies in the held-out rows to
see how much each one is worth. The result shape is `prediction` in the
catalogue of contracts.py.

How a decision is made
	verdict   gain = how far the score is from guessing (0) to perfect (1).
	          It counts only when its lower bound is above 0, so that luck on a
	          small file is not reported as a finding.
	matters   scrambling the group makes held-out predictions reliably worse.
	          The test uses every held-out row (change in the probability given
	          to the right class, or in the absolute error) and gets stricter
	          with the number of groups tested.
	repeats   the column is linked to the target, but another column that
	          matters already carries what it says.
	no_link   everything else.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sps

from datalyzer import stats as S
from datalyzer.contracts import ColumnRole, DatasetSchema
from datalyzer.prep import (
	CLASSIFICATION_TASKS, boolean_to_float, encoded_columns, prepare_model_data, to_float, to_labels,
)

R = ColumnRole

# Test model
TREES = 100
TREES_LARGE = 50                 # enough once there are PARALLEL_MIN_ROWS rows
FOLDS = 5
REPEATS = 5                      # times each group is scrambled per fold
MIN_LEAF_SHARE = 0.002           # smallest leaf as a share of the training rows ...
MIN_LEAF, MAX_LEAF = 2, 20       # ... within these limits: tiny leaves only memorise noise
SKEWED_TARGET = 2.0              # a positive target with more skew than this is learned on a log scale
PARALLEL_MIN_ROWS = 2000         # below this, starting threads costs more than it saves
MAX_SCRAMBLED_ROWS = 40000       # per fold, all groups and repeats together
MAX_SCRAMBLED_GROUPS = 60        # the groups most linked to the target; the rest is not scrambled

# Verdict
MIN_ROWS = 10                    # fewer: no test at all
SURE_ROWS = 50                   # fewer: always "unsure"
MIN_GAIN = 0.05                  # below this the model is not useful even when it is real
WEAK_GAIN = 0.2                  # below this the verdict is "weak"
CV_INFLATION = 1.25              # folds share training rows, so results vary more than rows alone suggest
VERDICT_ALPHA = 0.01             # chance of calling luck a finding (one-sided)

# Columns
MIN_DROP = 0.01                  # smallest loss worth reporting (1 point)
COLUMN_ALPHA = 0.01              # chance of calling noise important, divided by the number of groups
LINKED_ALPHA = 0.05              # for a column that is also clearly linked to the target on its own
COPY_SPEARMAN = 0.9
COPY_CRAMERS = 0.95
RELATED = 0.3                    # two columns share information (correlation-like scale)
STRONGLY_RELATED = 0.7           # ... so much that one may stand in for the other
NAME_TOLERANCE = 0.02            # links to the target this close are a tie: the first column names the group
MAX_REFITS = 8                   # models trained without one column to see if it is needed
LINK_ALPHA = 0.01                # divided by the number of columns
MIN_EFFECT = {"Kruskal-Wallis": 0.01}  # share of variance; others are correlation-like
MIN_EFFECT_DEFAULT = 0.1
RELATION_ROWS = 5000
MAX_COPY_LEVELS = 200            # categorical columns with more levels are never compared as copies


class NotTestable(Exception):
	"""The prediction test cannot run; the message is the reason shown to the user."""


class Group(NamedTuple):
	name: str
	members: List[str]


# ---------------------------------------------------------------------------
# Relations between columns
# ---------------------------------------------------------------------------

class Relations:
	"""How strongly pairs of feature columns are related, on a fixed sample of rows."""

	def __init__(self, df: pd.DataFrame, schema: DatasetSchema, columns: Sequence[str], random_state: int = 42):
		frame = df if len(df) <= RELATION_ROWS else df.sample(n=RELATION_ROWS, random_state=random_state)
		self.columns = list(columns)
		self.numeric: Dict[str, pd.Series] = {}
		self.labels: Dict[str, pd.Series] = {}
		for c in self.columns:
			role = schema.role(c)
			if role in (R.CATEGORICAL, R.BOOLEAN):
				self.labels[c] = to_labels(frame[c])
			if role == R.BOOLEAN:
				self.numeric[c] = boolean_to_float(frame[c])
			elif role in (R.NUMERIC, R.DATETIME):
				self.numeric[c] = to_float(frame[c])

	def strength(self, a: str, b: str) -> float:
		"""0 (unrelated) to 1: |Spearman|, Cramer's V, or the rank correlation ratio for mixed pairs."""
		if a in self.numeric and b in self.numeric:
			pair = pd.concat([self.numeric[a], self.numeric[b]], axis=1).dropna()
			if len(pair) < MIN_ROWS or (pair.nunique() < 2).any():
				return 0.0
			value = S.spearman(pair.iloc[:, 0], pair.iloc[:, 1])[0]
		elif a in self.labels and b in self.labels:
			value = self._cramers(a, b)
		else:
			num, cat = (a, b) if a in self.numeric else (b, a)
			value = self._correlation_ratio(num, cat)
		return abs(value) if np.isfinite(value) else 0.0

	def _cramers(self, a: str, b: str) -> float:
		mask = self.labels[a].notna() & self.labels[b].notna()
		if mask.sum() < MIN_ROWS:
			return 0.0
		return S.cramers_v(self.labels[a][mask], self.labels[b][mask], corrected=True)[2]

	def _correlation_ratio(self, num: str, cat: str) -> float:
		mask = self.numeric[num].notna() & self.labels[cat].notna()
		n, k = int(mask.sum()), self.labels[cat][mask].nunique()
		if n < MIN_ROWS or k < 2 or n <= k:
			return 0.0
		h = S.kruskal_epsilon(self.numeric[num][mask], self.labels[cat][mask])[0]
		return math.sqrt(max(0.0, (h - k + 1) / (n - k))) if np.isfinite(h) else 0.0

	def copies(self) -> np.ndarray:
		"""Boolean matrix: which pairs of columns are near-copies of each other."""
		n = len(self.columns)
		out = np.eye(n, dtype=bool)
		index = {c: i for i, c in enumerate(self.columns)}
		nums = list(self.numeric)
		if len(nums) > 1:
			frame = pd.DataFrame(self.numeric)
			corr = frame.corr(method="spearman", min_periods=MIN_ROWS).abs().to_numpy()
			where = [index[c] for c in nums]
			out[np.ix_(where, where)] |= np.nan_to_num(corr) >= COPY_SPEARMAN
		codes = {c: pd.factorize(s)[0] for c, s in self.labels.items()}  # -1 = missing
		levels = {c: int(v.max()) + 1 for c, v in codes.items()}
		cats = [c for c in self.labels if 2 <= levels[c] <= MAX_COPY_LEVELS]
		for i, a in enumerate(cats):
			for b in cats[i + 1:]:
				if min(levels[a], levels[b]) < 0.8 * max(levels[a], levels[b]):
					continue  # copies have (nearly) the same number of levels
				if _same_information(codes[a], codes[b], levels[b]) and self._cramers(a, b) >= COPY_CRAMERS:
					out[index[a], index[b]] = out[index[b], index[a]] = True
		return out


def _same_information(a: np.ndarray, b: np.ndarray, levels_b: int) -> bool:
	"""Each level of one column goes with a single level of the other, both ways (codes, -1 = missing)."""
	mask = (a >= 0) & (b >= 0)
	if mask.sum() < MIN_ROWS:
		return False
	cells = np.bincount(a[mask] * levels_b + b[mask], minlength=(int(a.max()) + 1) * levels_b)
	table = cells.reshape(-1, levels_b)
	return bool(min(table.max(axis=0).sum(), table.max(axis=1).sum()) >= COPY_CRAMERS * mask.sum())


def group_copies(relations: Relations, strength: Dict[str, float]) -> List[Group]:
	"""Groups in which every pair is a near-copy (complete linkage, so no long chains).

	A group is named after its member with the strongest link to the target
	(`strength`); near-ties go to the first in file order.
	"""
	columns = relations.columns
	if len(columns) < 2:
		return [Group(c, [c]) for c in columns]
	from scipy.cluster.hierarchy import fcluster, linkage
	from scipy.spatial.distance import squareform
	distance = np.where(relations.copies(), 0.0, 1.0)
	labels = fcluster(linkage(squareform(distance, checks=False), "complete"), 0.5, "distance")
	groups: Dict[int, List[str]] = {}
	for c, label in zip(columns, labels):
		groups.setdefault(int(label), []).append(c)
	out = []
	for members in groups.values():
		top = max(strength.get(c, 0.0) for c in members)
		best = next(c for c in members if strength.get(c, 0.0) >= top - NAME_TOLERANCE)
		out.append(Group(best, [best] + [c for c in members if c != best]))
	return out


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class _Model:
	"""Random forest with one scale for its answers: p(class) or a number."""

	def __init__(self, classification: bool, n_rows: int, log_target: bool, random_state: int):
		from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
		self.classification, self.log_target = classification, log_target
		leaf = int(min(MAX_LEAF, max(MIN_LEAF, round(MIN_LEAF_SHARE * n_rows))))
		large = n_rows >= PARALLEL_MIN_ROWS
		common = dict(n_estimators=TREES_LARGE if large else TREES, min_samples_leaf=leaf, random_state=random_state,
			n_jobs=-1 if large else None)
		if classification:
			self.forest = RandomForestClassifier(class_weight="balanced", **common)
		else:
			self.forest = RandomForestRegressor(max_features=0.5, **common)

	def fit(self, X: np.ndarray, y: np.ndarray) -> "_Model":
		self.forest.fit(X, np.log1p(y) if self.log_target else y)
		return self

	def losses(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
		"""(loss, fine) per row. Classes: wrong 0/1 and 1 - p(right class). Numbers: absolute error twice."""
		if not self.classification:
			pred = self.forest.predict(X)
			error = np.abs((np.expm1(pred) if self.log_target else pred) - y)
			return error, error
		proba = self.forest.predict_proba(X)
		column = np.searchsorted(self.forest.classes_, y)
		wrong = (proba.argmax(axis=1) != column).astype(float)
		return wrong, 1.0 - proba[np.arange(len(y)), column]


def _row_weights(y: np.ndarray, classification: bool) -> np.ndarray:
	"""Weights that sum to 1; for classes every class counts equally."""
	if not classification:
		return np.full(len(y), 1.0 / len(y))
	counts = np.bincount(y)
	return 1.0 / (np.count_nonzero(counts) * counts[y])


def _weighted_error(values: np.ndarray, weights: np.ndarray, y: np.ndarray, classification: bool) -> float:
	"""Standard error of sum(weights * values), treating the classes as fixed groups."""
	center = np.zeros(len(values))
	if classification:
		counts = np.bincount(y)
		center = (np.bincount(y, values) / np.maximum(counts, 1))[y]
	else:
		center[:] = values.mean()
	return float(math.sqrt(np.sum((weights * (values - center)) ** 2)))


def _folds(y: np.ndarray, classification: bool, n_folds: int, random_state: int):
	from sklearn.model_selection import KFold, StratifiedKFold
	kind = StratifiedKFold if classification else KFold
	return list(kind(n_splits=n_folds, shuffle=True, random_state=random_state).split(np.zeros(len(y)), y))


class _Problem(NamedTuple):
	"""One prediction task: encoded rows, answers and the folds they are tested on."""
	X: np.ndarray
	y: np.ndarray
	folds: List[Tuple[np.ndarray, np.ndarray]]
	classification: bool
	log_target: bool
	random_state: int


class _Test:
	"""Losses of one cross-validation, one value per held-out row."""

	def __init__(self, n_rows: int):
		self.loss = np.zeros(n_rows)
		self.fine = np.zeros(n_rows)
		self.scrambled: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}  # group -> (loss, fine), NaN when not used


def _cross_validate(problem: _Problem, groups: Dict[str, List[int]], keep: Optional[List[int]] = None) -> _Test:
	"""Fit on each fold, then score its held-out rows as they are and with each group scrambled.

	groups  {name: positions of its columns in X}; keep: train on these columns only (then without groups)
	"""
	X = problem.X if keep is None else problem.X[:, keep]
	y = problem.y
	rng = np.random.RandomState(problem.random_state)
	test = _Test(len(y))
	for name in groups:
		test.scrambled[name] = (np.full(len(y), np.nan), np.full(len(y), np.nan))
	for train, held in problem.folds:
		model = _Model(problem.classification, len(train), problem.log_target, problem.random_state).fit(X[train], y[train])
		test.loss[held], test.fine[held] = model.losses(X[held], y[held])
		rows, repeats = _scramble_size(len(held), len(groups))
		part = held if rows == len(held) else np.sort(rng.choice(held, rows, replace=False))
		for name, columns in groups.items():
			copies = np.tile(X[part], (repeats, 1))
			order = np.concatenate([rng.permutation(rows) + r * rows for r in range(repeats)])
			copies[:, columns] = copies[order][:, columns]
			for store, values in zip(test.scrambled[name], model.losses(copies, np.tile(y[part], repeats))):
				store[part] = values.reshape(repeats, rows).mean(axis=0)
	return test


def _scramble_size(n_held: int, n_groups: int) -> Tuple[int, int]:
	"""(held-out rows, repeats) used per group so that wide files stay fast."""
	budget = MAX_SCRAMBLED_ROWS // max(1, n_groups)
	repeats = max(1, min(REPEATS, budget // n_held))
	return min(n_held, max(budget, 200)), repeats


def _extra_loss(problem: _Problem, before: _Test, loss: np.ndarray, fine: np.ndarray, scale: float) -> Dict[str, float]:
	"""How much worse `loss` / `fine` are than `before`: mean and spread over the folds, and how sure (z)."""
	y, classification = problem.y, problem.classification
	used = np.isfinite(loss)
	per_fold = []
	for _, held in problem.folds:
		part = held[used[held]]
		per_fold.append(float(np.sum(_row_weights(y[part], classification) * (loss[part] - before.loss[part]))) / scale)
	change = fine[used] - before.fine[used]
	weights = _row_weights(y[used], classification)
	mean = float(np.sum(weights * change))
	error = CV_INFLATION * _weighted_error(change, weights, y[used], classification)
	return {"drop": float(np.mean(per_fold)), "drop_std": float(np.std(per_fold, ddof=1)),
		"z": mean / error if error > 0 else 0.0}


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------

def beats_guessing(gain: float, error: float) -> bool:
	"""The gain over guessing is above 0 by more than luck explains."""
	return gain - sps.norm.ppf(1 - VERDICT_ALPHA) * error > 0


def decide_verdict(gain: float, error: float, n_rows: int) -> str:
	"""yes | weak | no | unsure from the gain over guessing and its standard error."""
	if n_rows < SURE_ROWS:
		return "unsure"
	if gain >= MIN_GAIN and beats_guessing(gain, error):
		return "weak" if gain < WEAK_GAIN else "yes"
	# a useful gain is still possible: the file is too small to rule it out
	possible = gain + sps.norm.ppf(1 - VERDICT_ALPHA) * error
	return "unsure" if possible >= WEAK_GAIN else "no"


def clearly_linked(link: Optional[Dict[str, Any]], n_columns: int) -> bool:
	"""The column is linked to the target: significant after correction, and not trivially small."""
	link = link or {}
	p, effect = link.get("p_value"), link.get("effect_size")
	if p is None or effect is None or not np.isfinite(p) or not np.isfinite(effect):
		return False
	return p < LINK_ALPHA / max(1, n_columns) and abs(effect) >= MIN_EFFECT.get(link.get("test"), MIN_EFFECT_DEFAULT)


def link_strength(link: Optional[Dict[str, Any]]) -> float:
	"""Effect size on one scale (0-1, correlation-like) so different tests can be compared."""
	effect = (link or {}).get("effect_size")
	if effect is None or not np.isfinite(effect):
		return 0.0
	return math.sqrt(max(0.0, effect)) if link.get("test") == "Kruskal-Wallis" else abs(float(effect))


def _testable_rows(X: pd.DataFrame, y: pd.Series, classification: bool,
		notes: List[str]) -> Tuple[pd.DataFrame, np.ndarray, List[str], int]:
	"""(X, y, class labels, folds): drops classes too rare to be in every fold."""
	if X.shape[1] == 0:
		raise NotTestable("no usable feature columns")
	if len(y) < MIN_ROWS:
		raise NotTestable("too few rows with a target value ({})".format(len(y)))
	if y.nunique() < 2:
		raise NotTestable("the target has a single value")
	if not classification:
		return X, y.to_numpy(dtype=float), [], min(FOLDS, len(y) // 2)
	codes = y.to_numpy()
	counts = np.bincount(codes)
	n_folds = min(FOLDS, int(np.sort(counts)[-2]))
	if n_folds < 2:
		raise NotTestable("almost every row has a different target value")
	kept = np.flatnonzero(counts >= n_folds)
	classes = y.attrs.get("classes") or [str(i) for i in range(len(counts))]
	rare = [classes[i] for i in np.flatnonzero((counts > 0) & (counts < n_folds))]
	if rare:
		notes.append("not part of the test, fewer than {} rows: {}".format(n_folds, ", ".join(rare)))
	mask = np.isin(codes, kept)
	return X[mask], np.searchsorted(kept, codes[mask]), [classes[i] for i in kept], n_folds


def _is_year(s: pd.Series, name: str) -> bool:
	"""A whole-number column called year, model_year, ... with values that can be years."""
	if not re.search(r"(^|[^a-z])(year|yr)$", str(name).strip().lower()):
		return False
	values = pd.to_numeric(s, errors="coerce").dropna()
	return len(values) > 0 and bool(values.between(1500, 2200).all() and (values % 1 == 0).all())


def run_prediction(df: pd.DataFrame, schema: DatasetSchema, target: str, excluded: Sequence[str] = (),
		links: Optional[Dict[str, Dict[str, Any]]] = None, max_rows: Optional[int] = None,
		random_state: int = 42) -> Tuple[Dict[str, Any], List[str]]:
	"""Return (`prediction` data, notes). Raises NotTestable with a reason when there is nothing to test.

	links     {column: {"test", "p_value", "effect_size"}} from the association analysis
	excluded  columns left out because they give away the target
	"""
	links = links or {}
	notes: List[str] = []
	df = df.reset_index(drop=True)
	classification = schema.target(target).task in CLASSIFICATION_TASKS
	features = [c for c in schema.feature_columns(exclude=[target] + list(excluded)) if c in df.columns]
	if not features and excluded:
		raise NotTestable("every usable column gives away the answer ({}). Use --keep if you know {} before {}".format(
			", ".join(excluded), "it" if len(excluded) == 1 else "them", target))
	X, y = prepare_model_data(df, schema, target, max_rows, random_state, exclude=excluded)
	available = int(df[target].notna().sum())
	if max_rows is not None and available > max_rows:
		notes.append("tested on {:,} of {:,} rows".format(len(y), available))
	X, y, classes, n_folds = _testable_rows(X, y, classification, notes)
	log_target = not classification and y.min() >= 0 and float(sps.skew(y)) > SKEWED_TARGET
	problem = _Problem(X.to_numpy(dtype=np.float32), y, _folds(y, classification, n_folds, random_state),
		classification, log_target, random_state)

	relations = Relations(df, schema, features, random_state)
	strength = {c: link_strength(links.get(c)) for c in features}
	groups = sorted(group_copies(relations, strength), key=lambda g: -strength.get(g.name, 0.0))
	if len(groups) > MAX_SCRAMBLED_GROUPS:
		notes.append("only the {} columns most linked to {} were scrambled".format(MAX_SCRAMBLED_GROUPS, target))
	place = {c: i for i, c in enumerate(X.columns)}
	positions = {g.name: [place[e] for m in g.members for e in encoded_columns(m, schema)] for g in groups}
	scrambled = {g.name: positions[g.name] for g in groups[:MAX_SCRAMBLED_GROUPS]}

	test = _cross_validate(problem, scrambled)
	summary = _score(problem, test, len(classes))
	error = summary.pop("gain_error")
	verdict = decide_verdict(summary["gain"], error, len(y))
	proven = verdict != "no" and beats_guessing(summary["gain"], error)  # else no column can be said to matter
	scale = 1.0 if classification else summary["guess"]
	linked = {g.name for g in groups if clearly_linked(links.get(g.name), len(features))}
	columns = [_column_effect(problem, test, g, scale, len(groups), g.name in linked, proven) for g in groups]
	columns.sort(key=lambda c: -c["drop"])
	_drop_stand_ins(problem, test, columns, positions, relations, scale)
	_name_repeats(columns, relations, linked)

	dates = [c for c in features if schema.role(c) == R.DATETIME or _is_year(df[c], c)]
	data = dict(summary, metric="balanced_accuracy" if classification else "mae", verdict=verdict,
		rows_used=int(len(y)), folds=int(n_folds), excluded=list(excluded),
		time_column=dates[0] if dates else None, columns=columns)
	return data, notes


def _score(problem: _Problem, test: _Test, n_classes: int) -> Dict[str, float]:
	"""Score, the same score for guessing, the gain between them and the standard error of the gain."""
	y, folds = problem.y, problem.folds
	weights = _row_weights(y, problem.classification)
	if problem.classification:
		scores = [1.0 - float(np.sum(_row_weights(y[held], True) * test.loss[held])) for _, held in folds]
		score, guess = float(np.mean(scores)), 1.0 / n_classes
		gain = (score - guess) / (1.0 - guess)
		by_luck = math.sqrt(guess * (1.0 - guess) * float(np.sum(weights ** 2)))  # error when only guessing
		error = max(by_luck, _weighted_error(test.loss, weights, y, True)) / (1.0 - guess)
	else:
		scores = [float(test.loss[held].mean()) for _, held in folds]
		dummy = np.zeros(len(y))
		for train, held in folds:
			dummy[held] = np.abs(y[held] - np.median(y[train]))
		score, guess = float(np.mean(scores)), float(np.mean([dummy[held].mean() for _, held in folds]))
		if not guess > 0:
			raise NotTestable("almost every row has the same target value")
		gain = 1.0 - score / guess
		error = _weighted_error(test.loss - (score / guess) * dummy, weights, y, False) / guess
	return {"score": score, "guess": guess, "score_std": float(np.std(scores, ddof=1)), "gain": gain,
		"gain_error": CV_INFLATION * error}


def _column_effect(problem: _Problem, test: _Test, group: Group, scale: float, n_groups: int, linked: bool,
		proven: bool) -> Dict[str, Any]:
	"""One entry of `columns`, with status "matters" or, for now, "no_link"."""
	row = {"name": group.name, "members": group.members, "drop": 0.0, "drop_std": 0.0,
		"status": "no_link", "repeats": None}
	if group.name in test.scrambled:
		effect = _extra_loss(problem, test, *test.scrambled[group.name], scale=scale)
		limit = sps.norm.ppf(1 - (LINKED_ALPHA if linked else COLUMN_ALPHA / n_groups))
		row.update(drop=effect["drop"], drop_std=effect["drop_std"])
		if proven and effect["drop"] >= MIN_DROP and effect["z"] > limit:
			row["status"] = "matters"
	return row


def _drop_stand_ins(problem: _Problem, test: _Test, columns: List[Dict[str, Any]], positions: Dict[str, List[int]],
		relations: Relations, scale: float) -> None:
	"""A forest spreads its trust over related columns, so scrambling a redundant one can hurt too.

	For a column that matters and is strongly related to a stronger one, train again
	without it: when the predictions do not get reliably worse, it was only standing
	in for the other. Starts with the weakest; sets status "repeats".
	"""
	strong = [c for c in columns if c["status"] == "matters"]
	removed: List[int] = []
	for column in [c for c in reversed(strong)][:MAX_REFITS]:
		stronger = [s for s in strong if s is not column and s["status"] == "matters" and s["drop"] >= column["drop"]]
		value, best = max(((relations.strength(column["name"], s["name"]), s["name"]) for s in stronger), default=(0.0, ""))
		if value < STRONGLY_RELATED:
			continue
		without = removed + positions[column["name"]]
		keep = [i for i in range(problem.X.shape[1]) if i not in without]
		again = _cross_validate(problem, {}, keep)
		effect = _extra_loss(problem, test, again.loss, again.fine, scale)
		if effect["z"] > sps.norm.ppf(1 - LINKED_ALPHA) and effect["drop"] >= MIN_DROP / 2:
			continue
		removed = without
		column["status"], column["repeats"] = "repeats", best


def _name_repeats(columns: List[Dict[str, Any]], relations: Relations, linked: Sequence[str]) -> None:
	"""Set status "repeats" on columns whose information a column that matters already carries."""
	# stand-ins point to the column they stand in for
	carriers = {c["name"]: c["repeats"] or c["name"] for c in columns if c["status"] != "no_link"}
	for column in columns:
		if column["status"] != "no_link" or not carriers:
			continue
		value, best = max((relations.strength(column["name"], name), name) for name in carriers)
		if value >= (RELATED if column["name"] in linked else STRONGLY_RELATED):
			column["status"], column["repeats"] = "repeats", carriers[best]
