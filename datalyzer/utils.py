import pandas as pd
import numpy as np
from datalyzer.config import console

def load_dataset(file_path, max_rows=None, sheet=None, encoding=None, sep=None):
	"""Backward-compatible wrapper around datalyzer.loader.load_data.

	Returns the cleaned DataFrame, or None when the file cannot be loaded (the reason is
	printed). Unlike older versions, all rows are read unless max_rows is given.
	"""
	from datalyzer.contracts import LoadOptions
	from datalyzer.loader import DataLoadError, load_data
	try:
		loaded = load_data(file_path, LoadOptions(sheet=sheet, encoding=encoding, sep=sep, max_rows=max_rows))
	except (DataLoadError, Exception) as e:  # DataLoadError carries a user-facing message
		console.print(f"[red]Error loading dataset: {e}[/red]")
		return None
	df = loaded.df
	console.print(f"[bold cyan]Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns[/bold cyan]")
	for warning in loaded.warnings:
		console.print(f"[yellow]Warning: {warning}[/yellow]")
	return df

def detect_duplicates(df):
	dup_count = df.duplicated().sum()
	if dup_count > 0:
		console.print(f"[yellow]⚠ {dup_count} duplicate rows detected.[/yellow]")
	return dup_count

def suggest_imputations(df):
	impute_suggestions = {}
	for col in df.columns:
		if df[col].isna().sum() > 0:
			if df[col].dtype in ['float64', 'int64']:
				method = "median" if abs(df[col].skew()) > 1 else "mean"
			else:
				method = "mode"
			impute_suggestions[col] = method
	return impute_suggestions

def detect_mixed_types(df):
	mixed_cols = []
	for col in df.columns:
		types = df[col].apply(lambda x: type(x)).value_counts()
		if len(types) > 1:
			mixed_cols.append(col)
	if mixed_cols:
		console.print(f"[yellow]⚠ Mixed-type columns detected: {mixed_cols}[/yellow]")
	return mixed_cols

def auto_convert_types(df):
	for col in df.columns:
		if df[col].dtype == 'object':
			try:
				df[col] = pd.to_numeric(df[col])
				console.print(f"[green]Converted {col} to numeric[/green]")
			except Exception:
				continue
	return df

def detect_scaling_issues(df):
	scale_issues = {}
	for col in df.select_dtypes(include=['int64', 'float64']).columns:
		rng = df[col].max() - df[col].min()
		if rng > 1e6:
			scale_issues[col] = rng
	if scale_issues:
		console.print("[yellow]⚠ Features with large value ranges detected:[/yellow]")
		for col, rng in scale_issues.items():
			console.print(f"  {col}: range={rng:.2e}")
	return scale_issues

def flag_high_correlations(df, threshold=0.9):
	corr = df.corr(numeric_only=True).abs()
	upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
	high_corr = [(col, row, val) for col in upper.columns for row, val in upper[col].dropna().items() if val > threshold]
	if high_corr:
		console.print("[yellow]⚠ Highly correlated pairs (>0.9):[/yellow]")
		for a, b, v in high_corr:
			console.print(f"  {a} ↔ {b} ({v:.2f})")
	return high_corr
"""
Helpers, caching, type conversion, imputation, scaling, correlation, etc.
"""

# Functions: load_dataset, detect_duplicates, suggest_imputations, detect_mixed_types, auto_convert_types, detect_scaling_issues, flag_high_correlations
