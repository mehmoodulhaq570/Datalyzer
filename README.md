[![Version](https://img.shields.io/badge/version-0.3.0-blue)](https://github.com/mehmoodulhaq570/Datalyzer)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.9+-green.svg)](https://www.python.org/downloads/)
[![Issues](https://img.shields.io/github/issues/mehmoodulhaq570/Datalyzer)](https://github.com/mehmoodulhaq570/Datalyzer/issues)
[![Size](https://img.shields.io/github/repo-size/mehmoodulhaq570/Datalyzer.svg)](https://github.com/mehmoodulhaq570/Datalyzer)
[![Downloads](https://img.shields.io/github/downloads/mehmoodulhaq570/Datalyzer/total.svg)](https://github.com/mehmoodulhaq570/Datalyzer/releases)

# Smart Datalyzer

Check whether a data file is ready for a model. One command tells you if your target can be predicted, what to fix first, and which columns matter.

![The report](docs/report.png)

```bash
smart-datalyzer churn.csv --target churn
```

```
churn.csv  1,500 rows, 10 columns

You can predict churn: 67% right  guessing gets 50%

Depends on
  contract         ━━━━━━━━━━━━━━━━━━  7.7
  tenure_months    ━━━━━━━━━━  4.2
  monthly_charges  ━━━━  1.7

Fix first
  income         12.2% missing. Fill with the median
  total_charges  Repeats tenure_months. Remove it

Report saved: reports/report.html
```

The example uses a made-up file.

## Install

```bash
pip install git+https://github.com/mehmoodulhaq570/Datalyzer.git
```

Python 3.9 or newer. For Parquet and old `.xls` files, install the extra readers as well:

```bash
pip install "smart-datalyzer[all] @ git+https://github.com/mehmoodulhaq570/Datalyzer.git"
```

## Use it

| You want to | Command |
|---|---|
| Check a file and a target | `smart-datalyzer data.csv --target price` |
| Describe a file without a target | `smart-datalyzer data.csv` |
| Check several targets | `smart-datalyzer data.csv --target price --target sold` |
| Correct how a column was read | `smart-datalyzer data.csv --target price --type zip_code=category` |
| Leave a column out | `smart-datalyzer data.csv --target price --type notes=ignore` |
| Read one Excel sheet | `smart-datalyzer book.xlsx --target revenue --sheet Sales` |
| See every result in the terminal | `smart-datalyzer data.csv --target price --details` |
| Save the charts as PNG images | `smart-datalyzer data.csv --target price --plots` |
| Save a PDF | `smart-datalyzer data.csv --target price --pdf` |

It reads CSV, TSV, TXT, Excel, Parquet, JSON and JSON Lines. Separator and text encoding are detected. Numbers written as text, such as `1,234`, `$5`, `12%` or `($300)`, are converted.

Column types are `number`, `category`, `date`, `text`, `id` and `ignore`. `python -m datalyzer` works the same as `smart-datalyzer`.

## What you get

Everything is written to `reports/` (change it with `--output-dir`):

| File | What it is |
|---|---|
| `report.html` | The full report in one file. It works offline and can be emailed |
| `summary.json` | Every result, for scripts |
| `covariance_matrix.csv` | Covariance of the number columns |
| `plots/*.png` | Images at 300 dpi, with `--plots` |
| `report.pdf` | With `--pdf`. Needs Chrome, Edge or Chromium |

## How it decides

**Can the target be predicted?** A random forest is trained and tested on different rows, several times, and compared with guessing. For groups the score is balanced accuracy, which counts every group equally. For numbers it is the average error.

**Which columns matter?** Each column is scrambled in rows the model has not seen. The more the result drops, the more the column matters. Columns that are near-copies of each other are scrambled together, so they do not hide each other.

**Which columns give away the answer?** A column that predicts the target almost perfectly on its own is left out of the test and listed under "Fix first". If you do know it before the answer, put it back with `--keep COLUMN`.

**What this cannot tell you.** The test picks rows at random. If you want to predict the future from the past, expect a lower score. A column that matters is linked to the target, which does not prove that it causes it.

Files with more than 10,000 rows are sampled for the model test. Counts and charts use every row.

## All options

```
smart-datalyzer FILE [--target COLUMN] [options]

  -t, --target COLUMN        Column you want to predict; repeat for several
  --type COLUMN=TYPE         Correct how a column was read; repeat for several
  --keep COLUMN              Keep a column even if it seems to give away the answer
  --details                  Print every result in the terminal
  --version                  Show the version

Output
  --output-dir DIR           Folder for the report (default: reports)
  --plots                    Also save the charts as PNG images
  --pdf                      Also save report.pdf
  --no-cache                 Run again instead of reusing the saved result

Reading the file
  --sheet SHEET              Excel sheet name or number, counted from 0
  --list-sheets              List the sheets of an Excel file
  --encoding ENC             Text encoding
  --sep SEP                  Column separator
  --max-rows N               Read only the first N rows

Run only some checks (default: all)
  --stats  --outliers  --leakage  --imbalance  --report  --auto
```

Commands from older versions keep working, such as `smart-datalyzer data.csv price --id-cols id --task regression`.

Exit codes: `0` finished, `1` unexpected error, `2` the file cannot be read or a column name is wrong.

Results are saved per file, so running the same command again is instant. They are kept in your user cache folder, or in the folder named by `SMART_DATALYZER_CACHE`.

## Use it from Python

```python
from datalyzer import run_pipeline, RunOptions
from datalyzer.contracts import SchemaOverrides
from datalyzer.story import build_story

results = run_pipeline(RunOptions(
    path="data.csv",
    targets=["churn"],                    # [] to only describe the file
    output_dir="reports",
    overrides=SchemaOverrides(id_cols=["customer_id"]),
))

print(build_story(results)["headline"])

for finding in results.findings:
    print(finding.severity, finding.message)

test = results.ok("prediction", target="churn")   # None if it was skipped or failed
if test:
    print(test.data["score"], test.data["guess"])
```

The names and contents of every result are listed in `datalyzer/contracts.py`.

## Work on it

```bash
git clone https://github.com/mehmoodulhaq570/Datalyzer.git
```

```bash
cd Datalyzer
```

```bash
pip install -e ".[dev]"
```

```bash
python -m pytest -q -n auto
```

## Changelog

### v0.3.0 (current)

Results differ from 0.2.0, because several numbers were wrong:

- Column importance no longer favours columns with many different values. Random columns could rank first before.
- Columns that give away the answer are left out of the prediction test.
- One outlier rule (1.5 x IQR) in every table and chart. Before, tables and box plots disagreed.
- Very small p-values are no longer shown as 0.

New:

- A short answer in the terminal instead of about 280 lines. `--details` prints everything.
- A new report in one file, with no scripts and no separate images.
- `--target`, `--type`, `--keep`, `--plots` as an add-on, and `--pdf` through Chrome or Edge.
- A comparison with guessing, so a file that cannot predict the target says so.

Fixed:

- Your own PNG files in the output's `plots` folder are no longer deleted.
- A mistyped column name stops the run and suggests the right one.
- Analysing two files into one folder no longer leaves the wrong report behind.
- A saved result is never reused after the tool itself has changed.
- No crash on terminals that are not UTF-8.
- Saved results moved out of the report folder, so opening someone else's report folder is safe.

Changed:

- PNG images are only written with `--plots` or `--auto`. Violin images are gone, and t-SNE is only drawn for 100 rows or more.
- `sensitivity` was merged into `prediction` in `summary.json`. The PDF needs a browser instead of wkhtmltopdf.
- Python 3.9 or newer.

### v0.2.0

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

## Author, licence and contributing

Mehmood Ul Haq, [@mehmoodulhaq570](https://github.com/mehmoodulhaq570), mehmoodulhaq1040@gmail.com

MIT licence, see [LICENSE](LICENSE). Contributions are welcome, please read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) first. For security issues see [SECURITY.md](SECURITY.md).
