import numpy as np
import pandas as pd
import pytest

from datalyzer.contracts import ColumnInfo, ColumnRole as R, DatasetSchema, TargetInfo, TaskType
from datalyzer.prep import encoded_feature_origin, prepare_model_data


def make_schema(df, roles, targets):
	columns = {
		c: ColumnInfo(name=c, role=roles[c], dtype=str(df[c].dtype), n_unique=int(df[c].nunique()),
		              missing_pct=float(df[c].isna().mean() * 100), reason="test")
		for c in df.columns
	}
	tinfo = [TargetInfo(name=t, task=task, n_missing=int(df[t].isna().sum()),
	                    n_classes=None if task == TaskType.REGRESSION else int(df[t].nunique()), reason="test")
	         for t, task in targets.items()]
	return DatasetSchema(columns=columns, targets=tinfo, n_rows=len(df), n_cols=df.shape[1])


@pytest.fixture
def data():
	rng = np.random.RandomState(0)
	n = 300
	df = pd.DataFrame({
		"id": np.arange(n),
		"num": rng.normal(size=n),
		"small_int": pd.array(rng.randint(0, 100, n), dtype="int32"),
		"nullable": pd.array([None if i % 7 == 0 else i for i in range(n)], dtype="Int64"),
		"cat": rng.choice(["a", "b", "c", None], n),
		"many": ["lvl%d" % (i % 80) for i in range(n)],
		"flag": rng.rand(n) > 0.5,
		"when": pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.randint(0, 900, n), unit="D"),
		"note": ["free text number %d about things" % i for i in range(n)],
		"y_cls": rng.choice(["yes", "no", "maybe"], n, p=[0.2, 0.5, 0.3]),
		"y_reg": rng.normal(size=n),
	})
	df.loc[::10, "num"] = np.nan
	df.loc[::25, "when"] = pd.NaT
	df.loc[::9, "y_reg"] = np.nan
	df.loc[::11, "y_cls"] = None
	roles = {"id": R.ID, "num": R.NUMERIC, "small_int": R.NUMERIC, "nullable": R.NUMERIC, "cat": R.CATEGORICAL,
	         "many": R.CATEGORICAL, "flag": R.BOOLEAN, "when": R.DATETIME, "note": R.TEXT,
	         "y_cls": R.CATEGORICAL, "y_reg": R.NUMERIC}
	schema = make_schema(df, roles, {"y_cls": TaskType.MULTICLASS, "y_reg": TaskType.REGRESSION})
	return df, schema


def test_classification_prep(data):
	df, schema = data
	before = df.copy()
	X, y = prepare_model_data(df, schema, "y_cls")
	pd.testing.assert_frame_equal(df, before)  # caller's frame untouched
	assert len(y) == df["y_cls"].notna().sum()
	assert y.dtype.kind == "i" and sorted(y.unique()) == [0, 1, 2]
	assert y.attrs["classes"] == ["maybe", "no", "yes"]
	assert not X.isna().any().any()
	assert all(X[c].dtype == np.float64 for c in X.columns)
	for col in ("id", "note", "y_cls", "y_reg"):
		assert col not in X.columns
	assert {"when__year", "when__month", "when__dayofweek", "when__days_since_min"} <= set(X.columns)
	assert X["many"].nunique() <= 51  # top 50 + __other__
	assert X.index.equals(y.index)


def test_regression_prep_and_sampling(data):
	df, schema = data
	X, y = prepare_model_data(df, schema, "y_reg", max_rows=100)
	assert len(X) == len(y) == 100
	assert y.dtype == np.float64 and not y.isna().any()
	assert not X.isna().any().any()


def test_stratified_sampling_keeps_classes(data):
	df, schema = data
	_, y = prepare_model_data(df, schema, "y_cls", max_rows=60)
	assert len(y) == 60 and y.nunique() == 3


def test_encoded_feature_origin():
	assert encoded_feature_origin("date__year") == "date"
	assert encoded_feature_origin("my__date__days_since_min") == "my__date"
	assert encoded_feature_origin("plain") == "plain"
	assert encoded_feature_origin("__year") == "__year"
