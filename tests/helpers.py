"""Small helpers shared by tests."""

import pandas as pd


def is_text_dtype(dtype) -> bool:
	"""Text column: object dtype (pandas < 3) or the string dtype (the default for text in pandas 3)."""
	return pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)
