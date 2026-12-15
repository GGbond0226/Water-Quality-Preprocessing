# Water Quality Forecasting — Experimental Code

Manuscript: *Generalizability Assessment of Feature Scaling and Data Transformation Strategies in Water Quality Forecasting*

## Setup and input

Use a Python environment with TensorFlow support (Python 3.11 recommended).

```bash
python -m pip install -r requirements.txt
```

Provide the original authorized monitoring workbooks (not distributed here):

- `data/baiyangdian.xlsx`: first worksheet with columns 断面名称, 监测时间, 站点情况, 水温, 溶解氧, 总磷, 藻密度. Preserve the five station names (采蒲台, 光淀张庄, 南刘庄, 圈头, 烧车淀) and original measurement/status strings.
- `data/changtan.xlsx`: worksheet `2012-2018数据统合`, with timestamp, WT, DO and TP columns and original workbook schema (including green algae, cyanobacteria and cryptophyte columns required by the original preprocessing reader). Only WT, DO and TP undergo forecasting and evaluation in E12.

Use the original workbooks, not reconstructed or simulated inputs. Data access is subject to the study's data availability statement and provider permissions.

## Experiments

| ID | Experiment |
|---|---|
| PRE | Quality control, daily aggregation, chronological splitting and causal reconstruction |
| E0 | Training-period data characteristics |
| E1 | Candidate preprocessing comparison on validation data |
| E2 | Leave-one-station-out strategy selection and held-out evaluation |
| E4 | Random-seed sensitivity |
| E5 | Forecast-horizon sensitivity |
| E6 | Model sensitivity (LSTM, GRU, HGBR) |
| E7 | Rolling-origin evaluation with fold-local preprocessing |
| E10 | Paired moving-block bootstrap (7- and 14-day blocks) |
| E11 | Training-target sensitivity (weighted vs observed-only targets) |
| E12 | Independent cross-waterbody evaluation |
| E12B | E12 paired seven-day block bootstrap of seed-averaged predictions |

Original experiment IDs are retained. Exploratory E3, E8 and E9 are excluded because they are not reported in the manuscript. E12B is the uncertainty component of E12, not a new experiment.

## Run

From the extracted directory:

```bash
python run.py paper --raw-bai "/path/to/baiyangdian.xlsx" --raw-changtan "/path/to/changtan.xlsx"
```

Alternatively, place the workbooks at the default paths and run in stages:

```bash
python run.py PRE E0 E1 E2
python run.py E4 E5 E6 E7
python run.py E10 E11
python run.py E12 E12B
```

E2 generates the locked-rule JSON used by the later experiments. E10 and E11 use E2 results; E12B uses E12 seed-averaged predictions. Do not mix outputs from different runs. The default processed-data directory is `data/processed_baiyangdian/` and experiment outputs are written to `results/`. Override them using `--processed-dir` and `--results-dir` consistently across stages.

The original experiment settings and numerical methods for reported indicators are retained. The package contains source code only; it excludes raw data, training outputs, publication artwork and exploratory analyses. Dependency versions from the original training environment were not supplied; the requirements list specifies packages rather than verified historical versions.
