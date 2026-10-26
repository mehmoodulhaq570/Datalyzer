[![Version](https://img.shields.io/badge/version-0.1.2-blue)](https://github.com/mehmoodulhaq570/smart-datalyzer)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/downloads/)
[![Issues](https://img.shields.io/github/issues/mehmoodulhaq570/smart-datalyzer)](https://github.com/mehmoodulhaq570/smart-datalyzer/issues)
[![Size](https://img.shields.io/github/repo-size/mehmoodulhaq570/smart-datalyzer.svg)](https://github.com/mehmoodulhaq570/smart-datalyzer)
[![Downloads](https://img.shields.io/github/downloads/mehmoodulhaq570/smart-datalyzer/total.svg)](https://github.com/mehmoodulhaq570/smart-datalyzer/releases)

# Smart Datalyzer

**Smart Datalyzer** is an intelligent, automated toolkit for comprehensive data analysis, visualization, and reporting. It provides ML readiness scoring, advanced statistical diagnostics, and publication-quality visualizations with minimal effort.

## 🚀 Key Features

### 📊 Data Quality & Profiling

- **Smart Dataset Loading**: Automatic detection of CSV/XLSX files with type inference
- **Duplicate Detection**: Identify and report duplicate rows
- **Mixed Type Detection**: Find columns with inconsistent data types
- **Auto Type Conversion**: Intelligent conversion of string columns to numeric
- **Missing Value Analysis**: Detection and imputation suggestions
- **Constant Column Detection**: Identify features with zero variance
- **Scaling Issue Detection**: Flag features with extreme value ranges

### 🎯 Target-Aware Analysis (Multiple Targets Support)

- **Target Leakage Detection**: Identify features that leak target information (>95% accuracy)
- **Class Imbalance Analysis**: Compute imbalance ratios and distribution statistics
- **Feature-Target Association**: Statistical tests (ANOVA, Kruskal-Wallis, Chi-square)
- **Sensitivity Analysis**: Permutation importance for feature ranking
- **Model Suggestion**: Automatic recommendation (Regression vs Classification)

### 📈 Statistical Diagnostics

- **Normality Testing**: Shapiro-Wilk, D'Agostino, Kolmogorov-Smirnov tests with QQ plots
- **Outlier Detection**: Z-score based detection with percentage reporting
- **Correlation Analysis**: Pearson, Spearman, Kendall correlation matrices
- **VIF Computation**: Variance Inflation Factor for multicollinearity detection
- **Mutual Information**: Feature importance via mutual information scores
- **Covariance Matrix**: Full covariance analysis with CSV export
- **High Correlation Flagging**: Automatic detection of correlated pairs (>0.9)

### 📉 Visualization Suite

- **Distribution Plots**: Histograms with KDE overlays
- **Box Plots**: Outlier visualization with quartile analysis
- **Violin Plots**: Distribution density visualization
- **Swarm Plots**: Individual data point overlay on boxplots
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

### 🤖 Smart Auto Mode

- Automatic feature engineering recommendations
- ML readiness scoring (0-100)
- Actionable improvement suggestions
- Complete pipeline execution with single flag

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
pip install dist/smart_datalyzer-0.1.2-py3-none-any.whl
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
│   ├── *_distribution.png      # Distribution histograms
│   ├── *_boxplot.png           # Box plots
│   ├── *_violinplot.png        # Violin plots
│   ├── *_swarmplot.png         # Swarm plots
│   ├── *_qqplot.png            # QQ plots
│   ├── correlation_*.png       # Correlation heatmaps
│   ├── feature_importance.png  # Feature importance chart
│   ├── pca_variance.png        # PCA analysis
│   └── tsne_scatter.png        # t-SNE visualization
├── report.html                 # Interactive HTML report
├── summary.json                # JSON summary statistics
├── covariance_matrix.csv       # Covariance matrix
└── .cache/                     # Analysis cache
```

## 🧰 Python API Usage

```python
from datalyzer.utils import load_dataset
from datalyzer.stats import feature_statistics, detect_outliers
from datalyzer.plots import plot_distributions, plot_correlation

# Load data
df = load_dataset("data.csv")

# Get statistics
stats, readiness, suggestions = feature_statistics(df)
print(f"ML Readiness Score: {readiness}/100")

# Detect outliers
outliers = detect_outliers(df, df.select_dtypes(include=['float64', 'int64']).columns)

# Generate plots
plot_paths = plot_distributions(df, plots_dir="reports/plots")
correlation_paths = plot_correlation(df, plots_dir="reports/plots")
```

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

See `requirements.txt` for complete list.

## 🎨 Features in Detail

### ML Readiness Score

Smart Datalyzer computes an ML readiness score (0-100) based on:

- Missing value percentage
- Constant features
- Numeric vs categorical balance
- Duplicate rows
- Data quality issues

### Caching System

Automatically caches analysis results using SHA256 hashing for:

- Faster re-analysis of same datasets
- Incremental updates
- Reduced computation time

### Smart Type Inference

Automatically detects and suggests:

- Numeric columns stored as strings
- Categorical features with high cardinality
- Date/time columns
- Mixed-type columns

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

### v0.1.1 (Current)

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
