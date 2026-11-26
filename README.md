[![Version](https://img.shields.io/badge/version-0.2.0-blue)](https://github.com/mehmoodulhaq570/smart-datalyzer)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/downloads/)
[![Issues](https://img.shields.io/github/issues/mehmoodulhaq570/smart-datalyzer)](https://github.com/mehmoodulhaq570/smart-datalyzer/issues)
[![Size](https://img.shields.io/github/repo-size/mehmoodulhaq570/smart-datalyzer.svg)](https://github.com/mehmoodulhaq570/smart-datalyzer)
[![Downloads](https://img.shields.io/github/downloads/mehmoodulhaq570/smart-datalyzer/total.svg)](https://github.com/mehmoodulhaq570/smart-datalyzer/releases)

# Smart Datalyzer

**Smart Datalyzer** is an intelligent, automated toolkit for comprehensive data analysis, visualization, and reporting. It provides ML readiness scoring, advanced statistical diagnostics, and publication-quality visualizations with minimal effort.

## 🚀 Key Features

### 🧠 Data Understanding

- **Column Roles**: Every column is classified once as numeric, categorical, boolean, datetime, ID, free text, constant or empty — with the reason shown, and override flags when the guess is wrong
- **Task Detection**: One consistent rule decides regression, binary or multiclass for each target; profiling mode when no target is given
- **Adaptive Analysis**: Only analyses that make sense for the data run; the rest are reported as skipped with a reason, and a failing analysis never stops the run

### 📊 Data Quality & Profiling

- **Robust Loading**: CSV/TSV/TXT (delimiter and encoding auto-detected), Excel with sheet selection, Parquet, JSON and JSON Lines; messy headers cleaned and numbers stored as text ("1,234", "$5", "12%") converted
- **Duplicate Detection**: Identify and report duplicate rows
- **Mixed Type Detection**: Find columns with inconsistent data types
- **Auto Type Conversion**: Intelligent conversion of string columns to numeric
- **Missing Value Analysis**: Detection and imputation suggestions
- **Constant Column Detection**: Identify features with zero variance
- **Scaling Issue Detection**: Flag features with extreme value ranges

### 🎯 Target-Aware Analysis (Multiple Targets Support)

- **Target Leakage Detection**: Single-feature cross-validated models flag features that predict the target on their own (R² / balanced accuracy > 0.95)
- **Class Imbalance Analysis**: Compute imbalance ratios and distribution statistics
- **Feature-Target Association**: Test chosen by column roles (Spearman, Kruskal-Wallis, Chi-square + Cramér's V) with effect sizes
- **Sensitivity Analysis**: Permutation importance for feature ranking
- **Mutual Information & Feature Importance**: Categorical, boolean and date features included via encoding

### 📈 Statistical Diagnostics

- **Normality Testing**: Shapiro-Wilk, D'Agostino, Kolmogorov-Smirnov tests with QQ plots
- **Outlier Detection**: Z-score based detection with percentage reporting
- **Correlation Analysis**: Spearman/Pearson heatmaps, plus Cramér's V between categorical columns
- **VIF Computation**: Variance Inflation Factor for multicollinearity detection
- **Mutual Information**: Feature importance via mutual information scores
- **Covariance Matrix**: Full covariance analysis with CSV export
- **High Correlation Flagging**: Automatic detection of correlated pairs (>0.9)

### 📉 Visualization Suite

- **Distribution Plots**: Histograms with KDE overlays
- **Box Plots**: Outlier visualization with quartile analysis
- **Violin Plots**: Distribution density visualization
- **Category Bar Charts**: Top values of categorical and boolean columns
- **QQ Plots**: Quantile-quantile plots for normality assessment
- **Correlation Heatmaps**: Multiple correlation methods with annotations
- **Feature Importance Charts**: RandomForest-based importance ranking
- **PCA Variance Plots**: Principal component analysis visualization
- **t-SNE Scatter Plots**: 2D dimensionality reduction visualization

### 📝 Reporting & Export

- **Interactive HTML Reports**: Comprehensive analysis with embedded visualizations
- **JSON Export**: Machine-readable summary statistics
- **PDF Generation**: Publication-ready reports (optional)
- **Plot Export**: High-resolution PNG plots (300 DPI)
- **Caching System**: Smart caching for faster re-analysis

### 🤖 Findings & Recommendations

- Column-specific findings graded critical / warning / info, each with a concrete recommendation
- ML readiness score (0-100) derived from the findings
- Console, HTML and JSON outputs built from the same results, so they always agree

## 📦 Installation

### From Source (Recommended)

```bash
# Clone the repository
git clone https://github.com/mehmoodulhaq570/smart-datalyzer.git
cd smart-datalyzer

# Install build tools
pip install build

# Build the package
python -m build

# Install
pip install dist/smart_datalyzer-0.2.0-py3-none-any.whl
```

### Development Install

```bash
pip install -e .
```

## 🎮 Usage

### Profile a Dataset (No Target)

```bash
smart-datalyzer data.csv
```

Without a target column Smart Datalyzer profiles the dataset: column roles, missing values,
duplicates, distributions, correlations, outliers and an ML readiness score.

### Single Target

```bash
python -m datalyzer data.xlsx "target_column"
# or, using the installed command
smart-datalyzer data.xlsx "target_column"
```

The task (regression, binary or multiclass classification) is detected from the target and
every target-specific analysis (class balance, associations, leakage, importance) runs for it.

### Multiple Target Columns

```bash
smart-datalyzer data.csv "target1" "target2" "target3"
```

Every target-specific analysis runs once per target.

### Supported Formats

CSV, TSV/TXT (separator and encoding auto-detected), Excel (`.xlsx`, `.xls`), Parquet, JSON and JSON Lines.

```bash
smart-datalyzer book.xlsx --list-sheets             # show the sheets and exit
smart-datalyzer book.xlsx "Revenue" --sheet Sales   # analyse a specific sheet (name or 0-based index)
smart-datalyzer export.txt --sep ";" --encoding latin-1
```

### Command Line Arguments

```bash
smart-datalyzer <file> [target ...] [OPTIONS]
# or
python -m datalyzer <file> [target ...] [OPTIONS]

Arguments:
  file                     Path to the dataset
  target                   Zero or more target columns (space separated).
                           None = profiling only

Analyses (default: all of them, plus reports):
  --stats                  Feature statistics, normality, correlation, VIF, importance
  --outliers               Detect outliers
  --leakage                Detect target leakage
  --imbalance              Check class imbalance
  --plots                  Generate plots
  --report                 Write HTML/JSON (and PDF if pdfkit is installed) reports
  --auto                   Run every analysis and write reports

Schema overrides (correct the automatic column understanding):
  --task {regression,binary,multiclass}   Force the task type for every target
  --id-cols COL [COL ...]                 Identifier columns (excluded from modelling)
  --cat-cols COL [COL ...]                Treat as categorical
  --num-cols COL [COL ...]                Treat as numeric
  --date-cols COL [COL ...]               Treat as dates
  --text-cols COL [COL ...]               Treat as free text
  --ignore COL [COL ...]                  Drop from the analysis entirely

Loading:
  --sheet SHEET            Excel sheet name or 0-based index (default: first sheet)
  --list-sheets            List the sheets of an Excel file and exit
  --encoding ENC           Text encoding (default: auto-detect)
  --sep SEP                Column separator (default: auto-detect)
  --max_rows N, --max-rows N   Read at most N rows (default: all rows)

Output:
  --output_dir DIR, --output-dir DIR   Output directory (default: "reports")
  --no-cache               Recompute instead of reusing cached results
  --version                Show the version and exit
```

With no analysis flags every analysis runs and the reports are written. Passing analysis
flags runs only those (always-on checks such as the overview, missing values and the
target summary run regardless); add `--report` to also write the reports.

Put list options such as `--id-cols` **after** the target columns, otherwise the target
names are read as part of the list.

Exit codes: `0` success, `1` unexpected error, `2` the dataset could not be loaded.

### Examples

**Quick profile of a new dataset:**

```bash
smart-datalyzer customers.csv
```

**Full analysis for one target:**

```bash
python -m datalyzer sales.xlsx "Revenue" --auto
```

**Detailed statistical report:**

```bash
smart-datalyzer customers.csv "Churn" --stats --plots --report
```

**Multiple targets with custom output:**

```bash
smart-datalyzer experiment.xlsx "Outcome1" "Outcome2" --sheet Results --output_dir results
```

**Correcting the column understanding:**

```bash
smart-datalyzer loans.csv "default" --task binary --id-cols loan_id customer_id --cat-cols zip_code --ignore notes
```

**Outlier & leakage detection only:**

```bash
python -m datalyzer medical.csv "Disease" --outliers --leakage
```

**Large file, first 50,000 rows, no cache:**

```bash
smart-datalyzer big.parquet "label" --max-rows 50000 --no-cache
```

## 📊 Output Structure

```
reports/
├── plots/
│   ├── distribution_plots__*.png   # Histograms, box/violin plots, category bar charts
│   ├── normality__*.png            # QQ plots
│   ├── correlation__*.png          # Correlation heatmaps
│   ├── dimensionality__*.png       # PCA variance and t-SNE
│   ├── target_summary__*.png       # Class counts / target distribution
│   └── feature_importance__*.png   # Feature importance per target
├── report.html                     # HTML report (findings, column roles, every analysis)
├── summary.json                    # Full machine-readable results
├── covariance_matrix.csv           # Covariance matrix
└── .cache/                         # Cached results
```

## 🧰 Python API Usage

```python
from datalyzer import run_pipeline, RunOptions
from datalyzer.contracts import SchemaOverrides

results = run_pipeline(RunOptions(
    path="data.csv",
    targets=["Churn"],                    # [] for profiling only
    output_dir="reports",
    overrides=SchemaOverrides(id_cols=["customer_id"]),
))

print(results.readiness_score)
for finding in results.findings:
    print(finding.severity, finding.message, "->", finding.recommendation)

leakage = results.ok("leakage", target="Churn")  # None if skipped or failed
if leakage:
    print(leakage.data["flagged"])
```

The building blocks can also be used on their own: `datalyzer.loader.load_data`,
`datalyzer.schema.infer_schema`, `datalyzer.analyses.get_analyses` and `datalyzer.advisor.advise`.

## 🔧 Dependencies

### Core Requirements

- `pandas` - Data manipulation
- `numpy` - Numerical computing
- `scipy` - Statistical functions
- `statsmodels` - Advanced statistics
- `scikit-learn` - Machine learning utilities
- `matplotlib` - Plotting backend
- `seaborn` - Statistical visualizations
- `rich` - Terminal formatting

- `jinja2` - HTML report
- `openpyxl` - Excel files

Optional extras: `pip install smart-datalyzer[pdf]` (PDF reports, also needs wkhtmltopdf),
`[parquet]`, `[excel]` (legacy `.xls`), or `[all]`.

## 🎨 Features in Detail

### ML Readiness Score

The score starts at 100 and is reduced by each finding: critical −15, warning −5, info 0.
Deductions are capped at 20 per category, so one noisy issue cannot zero the score.

### Caching System

Results are cached per file (path, size and modification time) and options, so re-running
the same command is instant. Use `--no-cache` to recompute.

### Smart Type Inference

The data-understanding step shows, for every column, the role it chose and why — for example
"98% unique integer values named like an identifier" — and any choice can be corrected with
`--id-cols`, `--cat-cols`, `--num-cols`, `--date-cols`, `--text-cols`, `--ignore` or `--task`.

## 👨‍💻 Author

**Mehmood Ul Haq**  
Email: mehmoodulhaq1040@gmail.com  
GitHub: [@mehmoodulhaq570](https://github.com/mehmoodulhaq570)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) first.

## 🔒 Security

For security issues, please see [SECURITY.md](SECURITY.md).

## 📝 Changelog

### Unreleased

- New `datalyzer.analyze_dataframe(df, targets=...)`: analyse a DataFrame that is already in memory. Same checks as `run_pipeline`, without reading a file, writing reports or caching. Plots are off by default.
- Works with pandas 3: text columns that use the new string type are cleaned and converted to numbers again.
- Works with scipy 1.18: the Kolmogorov-Smirnov normality test no longer fails.

### v0.2.0 (Current)

- New data-understanding layer: column roles and task detection decided once, with overrides
- Profiling mode (no target) and full per-target analysis for every target
- Analyses chosen by column roles; categorical, boolean and date features included in modelling
- Loader for CSV/TSV/TXT, Excel sheets, Parquet, JSON/JSONL with encoding and delimiter detection
- Findings-based recommendations and readiness score; HTML/JSON built from one results object
- Skipped and failed analyses reported with reasons instead of stopping the run
- End-to-end test suite covering 15 dataset workcases and 10 file formats

### v0.1.2

- Packaging fixes: report template included in the package, missing dependencies added
- Fixed crashes on text columns, failed loads and `--report` without `--stats`

### v0.1.1

- Fixed swarm plot performance issues with large datasets (added sampling limit of 2000 points)
- Fixed filename sanitization for plots with special characters
- Improved visualization generation speed
- Skip class imbalance check for targets with >10 unique values

### v0.1.0

- Initial release
- Multiple target column support
- Comprehensive statistical analysis
- Advanced visualization suite
- Smart auto-analysis mode
- Caching system
- Interactive HTML reports

## 🙏 Acknowledgments

Built with modern Python data science stack and best practices for automated data analysis.
