import argparse
import hashlib
import pickle
import os
import time
import warnings
from datetime import datetime
import jinja2
from rich.table import Table
from rich.progress import Progress

# Import package modules
from datalyzer.utils import load_dataset, detect_duplicates, detect_mixed_types, auto_convert_types, suggest_imputations, detect_scaling_issues, flag_high_correlations
from datalyzer.stats import feature_statistics, detect_outliers, detect_target_leakage, detect_imbalance, feature_target_association, class_imbalance_ratio, sensitivity_analysis, check_normality, compute_vif, compute_mutual_info, compute_covariance_matrix, suggest_model
from datalyzer.plots import plot_distributions, plot_correlation, compute_feature_importance, dimensionality_estimation
from datalyzer.report import generate_interactive_report
from datalyzer.config import console

def main():
	parser = argparse.ArgumentParser(description="Smart Datalyzer - Enhanced Dataset Analyzer")
	parser.add_argument("file", help="Path to dataset (CSV/XLSX)")
	parser.add_argument("target", nargs='+', help="Target column name(s) - space separated for multiple targets")
	parser.add_argument("--stats", action="store_true", help="Run feature statistics")
	parser.add_argument("--outliers", action="store_true", help="Detect outliers")
	parser.add_argument("--leakage", action="store_true", help="Detect target leakage")
	parser.add_argument("--imbalance", action="store_true", help="Check imbalance")
	parser.add_argument("--plots", action="store_true", help="Generate plots")
	parser.add_argument("--report", action="store_true", help="Generate interactive HTML/PDF/JSON report")
	parser.add_argument("--max_rows", type=int, default=100000, help="Max rows to read for large datasets")
	parser.add_argument("--output_dir", default="reports", help="Directory to save reports")
	parser.add_argument("--auto", action="store_true", help="Run full automatic Smart Analysis mode (all analyses)")
	args = parser.parse_args()

	if args.auto or not any([args.stats, args.outliers, args.leakage, args.imbalance, args.plots, args.report]):
		if not args.auto:
			console.print("[bold yellow]⚠ No flags provided. Running all analyses by default...[/bold yellow]")
		args.stats = args.outliers = args.leakage = args.imbalance = args.plots = args.report = True

	cache_dir = os.path.join(args.output_dir, '.cache')
	plots_dir = os.path.join(args.output_dir, "plots")
	os.makedirs(cache_dir, exist_ok=True)
	os.makedirs(plots_dir, exist_ok=True)

	def get_cache_key(file_path, args_dict):
		# File identity from path, size and mtime avoids reading large files into memory
		st = os.stat(file_path)
		hasher = hashlib.sha256()
		hasher.update(f"{os.path.abspath(file_path)}|{st.st_size}|{st.st_mtime_ns}".encode())
		for k, v in sorted(args_dict.items()):
			hasher.update(str(k).encode())
			hasher.update(str(v).encode())
		return hasher.hexdigest()

	def load_cache(key):
		cache_path = os.path.join(cache_dir, f'{key}.pkl')
		if os.path.exists(cache_path):
			with open(cache_path, 'rb') as f:
				return pickle.load(f)
		return None

	def save_cache(key, data):
		cache_path = os.path.join(cache_dir, f'{key}.pkl')
		with open(cache_path, 'wb') as f:
			pickle.dump(data, f)

	# Suppress sklearn regression/classification warning
	warnings.filterwarnings(
		"ignore",
		message="The number of unique classes is greater than 50% of the number of samples. `y` could represent a regression problem, not a classification problem.",
		category=UserWarning
	)

	start_time = time.time()
	console.rule("[bold blue]📦 Dataset Loading[bold blue]")
	df = load_dataset(args.file, args.max_rows)
	if df is None:
		console.print("[red]❌ Dataset could not be loaded. Exiting.[/red]")
		return

	cache_key = get_cache_key(args.file, vars(args))

	# Validate targets
	target_columns = args.target
	valid_targets = [t for t in target_columns if t in df.columns]
	missing_targets = [t for t in target_columns if t not in df.columns]
	if missing_targets:
		console.print(f"[yellow]⚠ Target column(s) not found: {missing_targets}[/yellow]")
	if not valid_targets:
		possible_targets = [c for c in df.columns if df[c].nunique() < 20 and df[c].dtype != 'float64']
		valid_targets = [possible_targets[-1] if possible_targets else df.columns[-1]]
		console.print(f"[yellow]⚠ No valid targets provided. Automatically using: [bold]{valid_targets}[/bold][/yellow]")

	console.print(f"[bold cyan]🎯 Target column(s):[/bold cyan] {', '.join(valid_targets)}")

	cat_cols = df.select_dtypes(include=['object', 'category']).columns
	if len(cat_cols) > 0:
		console.print(f"[yellow]⚠ {len(cat_cols)} categorical columns detected. Consider encoding before modeling.[/yellow]")

	mem_usage = df.memory_usage(deep=True).sum() / (1024 ** 2)
	console.print(f"[cyan]💾 Memory usage:[/cyan] [bold]{mem_usage:.2f} MB[/bold]")

	console.rule("[bold green]🔍 Dataset Overview[bold green]")
	console.print(f"[bold]📂 File:[/bold] [blue]{args.file}[/blue]")
	console.print(f"[bold]📏 Shape:[/bold] [magenta]{df.shape[0]}[/magenta] rows × [magenta]{df.shape[1]}[/magenta] columns")

	# Remove plots from previous runs before any step writes new ones
	if args.stats or args.plots or args.report:
		for f in os.listdir(plots_dir):
			if f.endswith(".png"):
				try:
					os.remove(os.path.join(plots_dir, f))
				except Exception:
					pass

	if args.stats:
		console.rule("[bold magenta]🤖 Smart Auto Analysis[bold magenta]")
		detect_duplicates(df)
		detect_mixed_types(df)
		df = auto_convert_types(df)
		suggest_imputations(df)
		detect_scaling_issues(df)
		high_corr = flag_high_correlations(df)
		if high_corr:
			to_drop = list({b for _, b, _ in high_corr})
			console.print(f"[cyan]💡 Suggested to drop correlated columns: [bold]{to_drop}[/bold][/cyan]")
		console.print("[green]✅ Smart Data Quality Checks completed.[/green]")

	numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

	# Run analysis once (not per-target) for general stats
	cache_data = load_cache(cache_key)

	if cache_data:
		stats_df = cache_data.get('stats_df', None)
		readiness_score = cache_data.get('readiness_score', 0)
		suggestions = cache_data.get('suggestions', [])
		outliers = cache_data.get('outliers', {})
		console.print('[green]Loaded cached general analysis results.[/green]')
	else:
		if args.stats or args.report:
			stats_df, readiness_score, suggestions = feature_statistics(df)
		else:
			stats_df, readiness_score, suggestions = None, 0, []

		outliers = detect_outliers(df, numeric_cols) if args.outliers else {}

		save_cache(cache_key, {
			'stats_df': stats_df,
			'readiness_score': readiness_score,
			'suggestions': suggestions,
			'outliers': outliers
		})

	if outliers:
		outlier_table = Table(title="Outlier Detection", show_header=True, header_style="bold magenta")
		outlier_table.add_column("Feature")
		outlier_table.add_column("Count", justify="right")
		outlier_table.add_column("Percent", justify="right")
		for col, info in outliers.items():
			outlier_table.add_row(col, str(info['count']), f"{info['percent']}%")
		console.print(outlier_table)

	# Loop through each target column for target-specific analyses
	leakage_by_target = {}
	imbalance_by_target = {}
	for target_col in valid_targets:
		console.rule(f"[bold yellow]🎯 Analysis for Target: {target_col}[/bold yellow]")

		leakage = detect_target_leakage(df, target_col) if args.leakage else {}
		imbalance = detect_imbalance(df, target_col) if args.imbalance else {}
		leakage_by_target[target_col] = leakage
		imbalance_by_target[target_col] = imbalance

		if leakage:
			leakage_table = Table(title=f"Feature Leakage Scores (Target: {target_col})", show_header=True, header_style="bold yellow")
			leakage_table.add_column("Feature")
			leakage_table.add_column("CV Score", justify="right")
			for col, score in leakage.items():
				leakage_table.add_row(col, f"{score:.2f}")
			console.print(leakage_table)
		elif args.leakage:
			console.print("[green]✅ No target leakage detected.[/green]")

		if imbalance:
			dist_table = Table(title=f"Minority Classes (Target: {target_col})", show_header=True, header_style="bold blue")
			dist_table.add_column("Class")
			dist_table.add_column("Percentage", justify="right")
			for cls, pct in imbalance.items():
				dist_table.add_row(str(cls), f"{pct*100:.2f}%")
			console.print(dist_table)

	# Use first target for remaining analyses
	primary_target = valid_targets[0]
	pca_path, tsne_path = None, None
	normality_results = None

	if args.stats:
		console.rule("[bold magenta]🧠 Advanced Statistical & Dimensional Analyses[bold magenta]")
		assoc_results = feature_target_association(df, primary_target)
		if assoc_results:
			assoc_table = Table(title="Feature–Target Associations", show_header=True, header_style="bold cyan")
			assoc_table.add_column("Feature")
			assoc_table.add_column("Test")
			assoc_table.add_column("Stat", justify="right")
			assoc_table.add_column("p-value", justify="right")
			for feat, res in assoc_results.items():
				if isinstance(res, dict):
					assoc_table.add_row(
						str(feat), str(res.get('test', '')), str(res.get('stat', '')), str(res.get('p_value', ''))
					)
			console.print(assoc_table)

		pca_path, tsne_path = dimensionality_estimation(df, args.output_dir)
		dim_table = Table(title="Dimensionality Reduction Plots", show_header=True, header_style="bold yellow")
		dim_table.add_column("Method")
		dim_table.add_column("Plot Path")
		dim_table.add_row("PCA Variance", str(pca_path))
		dim_table.add_row("t-SNE Scatter", str(tsne_path))
		console.print(dim_table)

		imbalance_info = class_imbalance_ratio(df, primary_target)
		if imbalance_info:
			cc_table = Table(title=f"Class Counts (Target: {primary_target})", show_header=True, header_style="bold blue")
			cc_table.add_column("Class")
			cc_table.add_column("Count", justify="right")
			for cls, cnt in imbalance_info['counts'].items():
				cc_table.add_row(str(cls), str(cnt))
			console.print(cc_table)
			ir_table = Table(title=f"Imbalance Ratio (Target: {primary_target})", show_header=True, header_style="bold red")
			ir_table.add_column("Imbalance Ratio (IR)", justify="right")
			ir_table.add_row(str(imbalance_info['imbalance_ratio']))
			console.print(ir_table)

		sensitivity = sensitivity_analysis(df, primary_target)
		if sensitivity is not None and not sensitivity.empty:
			sens_table = Table(title="Top 5 Sensitive Features", show_header=True, header_style="bold magenta")
			sens_table.add_column("Feature")
			sens_table.add_column("Sensitivity", justify="right")
			for row in sensitivity.head(5).itertuples(index=False):
				sens_table.add_row(str(row.Feature), f"{row.Importance:.4f}")
			console.print(sens_table)

		console.rule("[bold cyan]📈 Statistical Diagnostics[bold cyan]")
		normality_results = check_normality(df, output_dir=plots_dir)
		if normality_results:
			norm_table = Table(title="Normality Test Results", show_header=True, header_style="bold green")
			norm_table.add_column("Feature")
			norm_table.add_column("Skew", justify="right")
			norm_table.add_column("Kurtosis", justify="right")
			norm_table.add_column("Shapiro p", justify="right")
			norm_table.add_column("DAgostino p", justify="right")
			norm_table.add_column("KS p", justify="right")
			norm_table.add_column("p-value", justify="right")
			norm_table.add_column("Normal?", justify="center")
			for info in normality_results.values():
				if isinstance(info, dict):
					norm_table.add_row(
						str(info.get('feature', '')), str(info.get('skew', '')), str(info.get('kurtosis', '')),
						str(info.get('Shapiro_p', '')), str(info.get('DAgostino_p', '')), str(info.get('KS_p', '')),
						str(info.get('p_value', '')), "✅" if info.get('is_normal', False) else "❌"
					)
			console.print(norm_table)
			num_normal = sum(1 for v in normality_results.values() if v.get("is_normal"))
			console.print(f"[yellow]🟢 Features with normal distribution:[/yellow] [bold]{num_normal}[/bold]")

		vif_df = compute_vif(df)
		if not vif_df.empty:
			vif_table = Table(title="High VIF Features", show_header=True, header_style="bold cyan")
			vif_table.add_column("Feature")
			vif_table.add_column("VIF", justify="right")
			for _, row in vif_df.iterrows():
				vif_table.add_row(str(row['Feature']), str(row['VIF']))
			console.print(vif_table)

		mi_df = compute_mutual_info(df, primary_target)
		if not mi_df.empty:
			mi_table = Table(title=f"Mutual Information (Top 5, Target: {primary_target})", show_header=True, header_style="bold green")
			mi_table.add_column("Feature")
			mi_table.add_column("Mutual_Info", justify="right")
			for _, row in mi_df.head(5).iterrows():
				mi_table.add_row(str(row['Feature']), str(row['Mutual_Info']))
			console.print(mi_table)

		cov_path = compute_covariance_matrix(df, args.output_dir)
		if cov_path:
			console.print(f"[cyan]📊 Covariance matrix saved to:[/cyan] [bold]{cov_path}[/bold]")
		else:
			console.print("[red]❌ No numeric columns found for covariance computation.[/red]")

	plot_paths = {}
	if args.plots:
		console.rule("[bold cyan]📊 Generating Visualizations[bold cyan]")
		with Progress() as progress:
			task = progress.add_task("Generating visualizations...", total=4)
			plot_paths = plot_distributions(df, plots_dir=plots_dir, clean=False)
			progress.update(task, advance=1)
			plot_paths["correlation"] = plot_correlation(df, plots_dir=plots_dir)
			progress.update(task, advance=1)
			importance_path, importance_data = compute_feature_importance(df, primary_target, plots_dir)
			if importance_path:
				plot_paths["feature_importance"] = importance_path
			progress.update(task, advance=1)
			if pca_path is None and tsne_path is None:
				pca_path, tsne_path = dimensionality_estimation(df, args.output_dir)
			if pca_path:
				plot_paths["pca"] = pca_path
			if tsne_path:
				plot_paths["tsne"] = tsne_path
			progress.update(task, advance=1)
		if importance_path:
			console.rule("[bold cyan]🌲 Feature Importance[bold cyan]")
			console.print(f"[green]🌲 Feature importance plot saved to [bold]{importance_path}[/bold][/green]")

	model_type = suggest_model(df, primary_target)

	if args.report:
		console.rule("[bold cyan]🧾 Generating Report[bold cyan]")
		if normality_results is None:
			normality_results = check_normality(df, output_dir=plots_dir)
		template = jinja2.Environment(loader=jinja2.PackageLoader("datalyzer", "templates")).get_template('report.html')
		html_file = os.path.join(args.output_dir, 'report.html')
		json_file = os.path.join(args.output_dir, 'summary.json')
		timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
		with Progress() as progress:
			task = progress.add_task("Generating report...", total=1)
			generate_interactive_report(
				df=df,
				stats_df=stats_df,
				readiness_score=readiness_score,
				suggestions=suggestions,
				outliers=outliers,
				leakage=leakage_by_target,
				imbalance=imbalance_by_target,
				plots_dir=plots_dir,
				output_dir=args.output_dir,
				plot_paths=plot_paths,
				normality=list(normality_results.values()),
				template=template,
				html_file=html_file,
				json_file=json_file,
				timestamp=timestamp,
				targets=valid_targets
			)
			progress.update(task, advance=1)

	console.rule("[bold blue]📘 SUMMARY[bold blue]")
	console.print(f"[bold]📊 Rows:[/bold] [magenta]{df.shape[0]}[/magenta], [bold]Columns:[/bold] [magenta]{df.shape[1]}[/magenta]")
	console.print(f"[bold]🤖 ML Readiness Score:[/bold] [green]{readiness_score}/100[/green]")
	console.print(f"[bold]⚠️ Outliers detected:[/bold] [red]{sum(o['count'] for o in outliers.values()) if outliers else 0}[/red]")
	console.print(f"[bold]💡 Suggested Model Type:[/bold] [cyan]{model_type}[/cyan]")
	console.rule("[bold green]✅ Analysis Complete[bold green]")
	runtime = time.time() - start_time
	console.print(f"[green]⏱ Total runtime: [bold]{runtime:.2f}[/bold] seconds[/green]")

if __name__ == "__main__":
	main()
