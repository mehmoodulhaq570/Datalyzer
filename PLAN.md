# Plan: correct charts, simpler flow, new frontend

Status: approved, built and merged into `main` on 2026-12-28. Only publishing 0.3.0 to PyPI is left.
The problems and file names below describe version 0.2.0.
Decided: command line only, no browser app.
The mockup is in `docs/mockup.html`. The plan was corrected after a second review on 18 public datasets, see "Second review".

## Summary

The structure of the code is good. The problems are in what users see and in a few of the numbers.

1. **The images are wrong in places, not just ugly.** In my test file the chart named a column of random noise as the top predictor.
2. **The flow asks too much.** There are 25+ command-line options, then about 280 lines of terminal output and a report with 26 images.
3. **Some bugs are serious.** One deletes the user's own image files.

I propose fixing the bugs and numbers first, then cutting the terminal output to a short answer and rebuilding the saved report.

## How I checked

I ran the tool on three datasets: `Test.xlsx` (22 rows), `combined_real_synthetic_pca_noise.csv` (20,150 rows) and a churn file I generated (1,500 rows). In the churn file I know the right answer, because I decided which columns affect churn: contract, tenure and monthly charges. Everything below was reproduced by running the code, except where it says "from reading".

## What is wrong with the images

| Chart | Problem | Fix |
|---|---|---|
| Feature importance | A random date column ranks 1st and the strongest real cause ranks 6th. Same result in 5 out of 5 repeats. The method favours columns with many different values, and a date's four parts are added together | Measure how much accuracy drops on unseen rows when a column is shuffled. This gives the right order: contract, tenure, monthly charges |
| Violin | Shows values that cannot exist: negative income, tenure below 0, −180 million cycles | Remove |
| Correlation heatmap | Zero is drawn in strong magenta, so "no relation" looks like a relation | Two colours with neutral grey at zero, and only half of the mirrored grid |
| Histogram | One extreme income squeezes nearly all rows into a few bars. Columns with 3 values get a meaningless smooth curve | Log scale for very skewed columns, plain bars for few values, no curve |
| Box plot | Shows 79 outliers for income while the table beside it says 18, because they use different rules | One rule everywhere |
| Category bars | Rainbow colours mean nothing. Support calls are ordered 1, 2, 0, 3 | One colour, natural order for numbers |
| t-SNE | Drawn even for 22 rows, where it shows nothing. The step that draws it is the slowest of the run | Remove from the default run |
| Pearson and Spearman, class counts | Nearly the same picture twice | Show one |
| **Missing** | No chart shows how a column relates to the target, which is the main question | Add: target rate or average for each value of a column |

One combined chart per column replaces the histogram, box and violin images. The QQ images are kept with `--plots`.

## Software evaluation

### Good, keep it

- Clear layers: load, understand columns, analyse, advise, display. Each has one job.
- One failing analysis does not stop the run, and skipped ones give a reason.
- 380 passing tests, with many realistic file formats.

### Bugs

| # | Severity | Problem | Where |
|---|---|---|---|
| 1 | Critical | Every PNG in `<output>/plots` is deleted on each run, including files the user put there | `pipeline.py`, `_clear_stale_plots` |
| 2 | High | Wrong importance ranking (above), repeated in the written advice | `analyses.py`, `advisor.py` |
| 3 | High | A mistyped target still gives "90/100" and exit code 0 | `cli.py` |
| 4 | High | The score says 90/100 for 22 rows, and 90/100 for a target that nothing in the file explains. It never checks whether a model beats guessing | `advisor.py` |
| 5 | High | Crash when the terminal does not use UTF-8, likely on Windows when saving output to a file | `cli.py`, `console_report.py` |
| 6 | Medium | `--id-cols a target` silently treats the target as an ID column | `cli.py` |
| 7 | Medium | The advice recommends `--numeric-cols` and `--categorical-cols`, which do not exist | `advisor.py` |
| 8 | Medium | `--imbalance` has no effect: no analysis uses it | `contracts.py`, `analyses.py` |
| 9 | Medium | `report.html` loses its images when sent to someone, because they are separate files (from reading) | `report.html` |
| 10 | Low | Very small p-values are shown as exactly 0 | `stats.py` |
| 11 | Low | `requirements.txt` lacks `openpyxl`, so Excel files fail | `requirements.txt` |

## Engineering evaluation

| Area | Now | Change |
|---|---|---|
| Automatic checks | None on GitHub | Run the tests on every pull request: Linux and Windows, oldest and newest supported Python |
| Chart tests | They cannot tell a right chart from a wrong one | Test the numbers behind each chart, using data where the answer is known |
| Speed | 17 s for 1,500 rows, 51 s for 20,150 rows. The t-SNE and PCA step takes 40-50% of that | Drop t-SNE by default and stop writing 26 large images. Target: under 10 s and 25 s |
| Cache safety | Saved in the report folder in a format that can run code when opened. A report folder from someone else is a risk (from reading) | Move it to the user's own cache folder |
| Display code | Console, HTML and images each build their own version | Work out chart data once and draw it with one set of code |
| Python version | Claims 3.8+, only tested on 3.11 and 3.13 | Claim only what the automatic checks cover |
| Release | PyPI had 0.1.1, the repo is at 0.2.0 | Release 0.3.0 at the end. You publish it, since it needs your PyPI account |

## Second review

I ran 0.2.0 on 18 public datasets (Titanic, penguins, diamonds, taxis, breast cancer and others). Nothing crashed, but several answers were wrong, and the first version of this plan would not have fixed all of them.

### Product view

The vision in the README is "is my data ready for a model, with minimal effort". The report must therefore be right without the user knowing statistics.

| Found | Correction |
|---|---|
| Titanic: `alive` is the answer under another name. With it in the model, all real causes score 0 | Columns that give away the answer are left out of the test model, and removing them is the first fix. `--keep column` puts one back |
| Sea ice: a normal date is flagged as giving away the answer | Dates are never flagged. The report says instead that predicting the future is harder than this test |
| Breast cancer: 30 columns measure similar things, so each looks unimportant alone | Near-copies are tested together as one group |
| "No clear link" was used for columns that are linked but repeat another one | Three groups: matters, repeats another column, no clear link |
| Exercise: a repeated person `id` ranks first | Columns named as an ID are treated as IDs even when values repeat |
| "69% right" means nothing for a price | For numbers: "off by 2.1 on average, guessing is off by 6.5" |
| The README promises images good enough for publications | Keep them, corrected, with the existing `--plots` option |

### Software view

- The report needs no script at all. Charts are plain HTML, CSS and SVG made in Python, so they can be tested in Python, printed, and cannot run code from a data file.
- The terminal and the report take their sentences from one new module, `story.py`, so they cannot disagree.
- The old PDF converter cannot draw the new design. `--pdf` uses Chrome or Edge if installed, and says so if not.
- The Python API and `summary.json` keep their names. New keys are added.

### Engineering view

- The test model uses at most 10,000 rows. This is what makes large files fast (diamonds took 36 s without images).
- Only images the tool wrote itself are ever deleted. It keeps a list of them.
- `requires-python` becomes 3.9, checked on 3.9 and on the newest version.

### Design view

- The report must also work for: no target, several targets, more than two classes, a number target, 60+ columns and very long column names.
- With no target, the top says what to fix and how to add a target.

### Changed while building

- The example now shows 67% instead of the mockup's 69%, because the final test model is slightly different.
- The cache follows the code itself instead of a version number that someone must remember to raise.

## New flow

1. Run one command with the file and what you want to predict.
2. Read a short answer in the terminal, about 15 lines.
3. Open the report for the charts and details.

```
$ smart-datalyzer churn.csv --target churn

churn.csv  1,500 rows, 10 columns

You can predict churn: 69% right  guessing gets 50%

Fix first
  income           12.2% missing. Fill with the median
  total_charges    Repeats tenure_months. Remove it

Depends on
  contract         ━━━━━━━━━━━━━━━━━━  8.9
  tenure_months    ━━━━━━━━━  4.2
  monthly_charges  ━━━  1.7

Report saved: reports/report.html
```

- **Verdict instead of the 0-100 score:** can the target be predicted better than guessing, and what to fix first. The score stays in the JSON file so existing scripts keep working.
- **Spelling mistakes stop the run:** "no column named chrun. Did you mean churn?"
- **One option for column types:** `--type support_calls=number --type region=ignore` replaces the six separate options.
- **Report in one file:** charts are inside `report.html`, so it can be emailed.
- **Report design:** cobalt blue and yellow, with one picture at the top where each dot is a row of the file. Below it: what the prediction depends on, what to fix, and a small chart for every column with no clicking. Files over about 1,600 rows use one dot for several rows, and the report says how many. When the target is a number, the picture shows its spread in each group instead.
- **Terminal colours and bars** fall back to plain text when the terminal cannot show them.
- **Technical results** such as VIF and normality move to a closed "All test results" section.
- **Old commands keep working**, such as `smart-datalyzer churn.csv churn`. `--details` prints everything.

## Build steps

The steps are built at the same time in separate git worktrees on top of shared interfaces, then merged and tested together.

**Step 1. Safety and bugs**
- Fix bugs 1, 3, 5, 6, 7, 8 and 11, each with a test that fails first.
- Add the automatic checks on GitHub.
- Done when: a user's own files survive a run and a mistyped target stops with an error that suggests the right name.

**Step 2. Correct numbers**
- New importance method, one outlier rule, a "better than guessing" check, honest p-values (bugs 2, 4 and 10).
- Move the cache and raise its version.
- Done when: random columns never rank as important in the known-answer datasets.

**Step 3. New charts and report**
- Chart data is worked out once in Python and drawn as HTML and SVG, with no script.
- New single-file report using the approved design (bug 9). PNG files only with `--plots`.
- Done when: the report opens from an email attachment and matches the mockup in light, dark and phone sizes, works without internet, and passes the automatic accessibility check.

**Step 4. Command line, README, release**
- Short output, `--target`, `--type` and `--details`, README with screenshots, version 0.3.0.
- Done when: every command in the current README still works.

## Not included

A browser app, hosting online, training or exporting models, and connecting to databases.

## Risks

- **Changed numbers:** importance and outlier results will differ from 0.2.0. The release notes will say why.
- **Wide files:** shuffling every column is slow with hundreds of columns. I will cap the rows and columns used, and say so on screen.
