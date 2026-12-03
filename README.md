# Advising Office System — Early Dropout Warning

Machine Learning (Winter 2026), Project 2: a five-phase chained pipeline that predicts which students will drop out, and measures what waiting one more semester buys and costs.

## Layout
```
data/                     train.csv, test.csv, sample_submission.csv (as provided on the CMS)
notebooks/
  project2_pipeline.ipynb the single team notebook (all five phases, run top to bottom)
figures/                  plots saved by the notebook
submission/               filled-in sample_submission.csv (Phase 5)
reports/                  the PDF report (max 6 pages)
```

## Running
```
pip install -r requirements.txt
jupyter notebook notebooks/project2_pipeline.ipynb      # Run All (~10-15 min; SVM grid + RF CV/permutation dominate)
```

## Team seed
Sorted IDs `16002932_16004208_16006616` → **seed = 42648** (the reference example 41698 is asserted in the notebook).

## Pipeline status
| Phase | Hands over (Python variable) | Status |
|---|---|---|
| 1 Fisher LDA (from scratch) | `PHASE1`: preparation, clock column lists, Enrolled decision, `w_clock1`, threshold, cost-of-waiting table | done |
| 2 SVM | `PHASE2`: kernel, C, γ, threshold, validation results to beat | done |
| 3 Tree & Random Forest | `PHASE3`: small tree & advisor rules, RF OOB/val results, 25 column verdicts, `surviving_cols`, `prep_surviving`, `w_surviving` | done |
| 4 AdaBoost (from scratch) | `PHASE4`: rounds, stumps, weight history, hardest students | done (Expectation/Outcome notes to write) |
| 5 Perceptron & MLP | `PHASE5`: final model (Fisher, clock 1), `submission/sample_submission.csv` | done (Expectation/Outcome notes to write) |

### Notes for Phases 3–5
* Build features with `PHASE1["prep_clock1"].transform(df)` (already fitted on `train_df`). For a reduced column list, use `PHASE1["prep_class"](cols).fit(train_df)`.
* Phase 1 already found two exact redundancies: `international` = non-Portuguese `nationality`, and `daytime_attendance` = evening `course` codes 9991/8014.
* The perceptron (Phase 5) starts from `PHASE1["w_clock1"]`, which lives in the 98-feature clock-1 space. If Phase 3 drops columns, keep the entries of `w` that match the surviving features (`PHASE1["prep_clock1"].names_`).
