"""
Older helper functions, kept so existing code that imports them still works.
"""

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
