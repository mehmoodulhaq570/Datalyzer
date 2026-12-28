# Session notes

Last updated: 2026-12-28. Start here next time.

## Where things stand

- Version 0.3.0 is merged into `main` (pull request 3). See `PLAN.md` for what and why, and the changelog in `README.md`.
- All 627 tests pass on Linux and Windows, with Python 3.9 and 3.13.
- The command was run 36 times on 33 files: 20 public datasets, the two files in this repository, and generated cases.
  Every report was checked in light, dark and phone size.
- `.github/workflows/tests.yml` runs the tests on every pull request, on Linux and Windows.

## How the code is organised

| File | Job |
|---|---|
| `cli.py`, `pipeline.py` | The command and its options, the order of the steps, saved results |
| `loader.py`, `schema.py` | Read the file, decide the type of each column |
| `analyses.py`, `prediction.py`, `prep.py`, `chart_data.py`, `stats.py` | Work out every number |
| `advisor.py`, `story.py` | Turn numbers into sentences, used by both the terminal and the report |
| `console_report.py` | Terminal output |
| `report.py`, `sections.py`, `charts.py`, `templates/` | `report.html`, `summary.json`, PDF |
| `plots.py` | PNG images, only with `--plots` |
| `contracts.py` | The shape of every result. Read this first |
| `config.py` | The terminal, made safe for every text encoding |
| `core.py`, `utils.py` | Kept so older Python code still works |

## Not done

- **PyPI:** it had 0.1.1. Publishing 0.3.0 needs the owner's account.
- **Not tested:** macOS, Firefox and Safari.
- **Known limits:** test rows are picked at random, so a score for predicting the future is too optimistic. The report says so
  when there is a date or year column. The advice "remove a column that repeats another" can be debatable, for example
  weight and displacement of cars.

## Run the tests

```bash
pip install -e ".[dev]"
```

```bash
python -m pytest -q -n auto
```

The full suite takes about a minute.
