# Statcast XYZ reconstruction

One configurable experiment pipeline. Every successful run replaces exactly four files in `results/`:

| File | Contents |
|---|---|
| `metrics.csv` | Long-format metrics, populations, sample sizes and applicable paired confidence intervals. Filter `evaluation`, `metric`, `method_id`, `season`, `contact_type`, and `pitch_group`; retain any category, contrast, cohort or stratum fields when comparing rows. |
| `players.parquet` | The existing aggregate batter-comparison cells: one row per batter/season/contact type/pitch group/method ID, with predicted and official rates, coverage, eligibility and league-relative tendencies. |
| `swings.parquet` | Exactly **974,886 unique tracked swings**. Pitch identifiers/characteristics, every existing method's estimates/classifications, historical eligibility flags, and available selected-whiff labels share this one table. |
| `report.md` | Comparisons, data-driven recommendations, limitations, verification status and the configuration used. |

## Reproduce the results

### 1. Set up the software

Install **Git and Python 3.13**. Clone this repository, enter its root directory, then run:

```powershell
git submodule update --init --recursive
python -m pip install uv
uv sync --locked
```

`uv.lock` pins the environment, including pandas, NumPy, PyArrow, pybaseball, requests, scikit-learn, Matplotlib, Seaborn, and Jupyter support. The submodule supplies the original author's reconstruction code.

### 2. Obtain the data

**Large datasets and results are untracked to save repository storage. There is currently no public download bundle, so a clone alone cannot fully reproduce the results.** Request the matching data/results snapshot from the project maintainer and preserve these locations:

| Location | Required contents |
|---|---|
| `data/statcast_2024_2026.parquet` | Statcast pitches and stored features |
| `data/savant_timing_leaderboard_2024_2026_*.csv` | Eight official leaderboard exports: no-split/pitch-group × all/HIP/foul/whiff |
| `data/savant_calibration/`, `data/savant_whiff_tails/` | Calibration inputs, reference/schedule data, and collected/matched whiff labels |
| `results/` | All four saved benchmark files for verification and `evaluate-features`; `swings.parquet` for `pull_data.py` |

Keep the repository's `parameters/` and submodule intact. The verification snapshot also includes `notebooks/scratch.ipynb`; obtain the matching copy without editing or running it. Historical `run` requires the original input snapshot; `evaluate-features` requires the updated source and preserved benchmark. Fresh API downloads are not guaranteed to match frozen regression fingerprints.

### 3. Run the code

Run commands from the repository root, choosing the task for the supplied snapshot:

```powershell
# Rebuild historical experiments using the ORIGINAL input snapshot:
uv run --no-sync python main.py run

# Evaluate the updated stored X/timing features using the preserved benchmark:
uv run --no-sync python main.py evaluate-features

# Verify saved results against their regression benchmarks:
uv run --no-sync python main.py verify

# Assemble the final pitch dataset using existing results/swings.parquet (internet required):
uv run --no-sync python scripts/pull_data.py
```

`run` reads `experiment.json`; `run` and `evaluate-features` replace the four `results/` files after verification. Start with `results/report.md`. `pull_data.py` downloads Statcast, adds transformed features, merges selected saved predictions, and retrieves video links; it writes `data/statcast_2024_2026_reconstructed.parquet` without rerunning the experiments. These are separate workflows, not a from-scratch sequence using one interchangeable data snapshot.

Tests: `uv run --no-sync python -m unittest discover -s tests -v`. Data-dependent regression tests require the supplied inputs; verification prints its result without creating an extra report.

## Reading results

### Corrected stored features

`uv run --no-sync python main.py evaluate-features` replaces the superseded direct-relative experiments using the current `relative_intercept_x` (inches) and `estimated_timing_ms` (milliseconds). It updates all four outputs, including raw/calibrated player rows and the report, while preserving the original validated methods. Filter `metrics.csv` or `players.parquet` by these exact method names; the evaluations are `stored_feature_*`, `paired_stored_features`, and `paired_stored_whiffs`.

Both references use pooled 2024–2026 EV50 mean intercepts. Only calibration is fitted on 2025, separately for in-play, foul and whiff; these are descriptive transfer comparisons, not independent prospective validation. The supplied timing formula uses `y_plate = 17/12` feet for every season. `relative_intercept_y` remains an inch-based intermediate, not the evaluated Y feature.

Raw swing values use the source column names; classifications and calibrated values use method/stage/protocol identifiers. `legacy_relative_intercept_*` retain the inputs to the original `existing` methods solely for verification. The updated source and scratch notebook are fingerprinted at evaluation start; other protected inputs retain their historical fingerprints. Frozen regression fixtures are not rewritten.

This targeted command requires the preserved four-file benchmark. The original `run` command rebuilds the historical benchmark and requires its original source snapshot to reproduce its frozen fingerprints; it should not be used to silently refit original methods on the modified source.

```python
import pandas as pd

metrics = pd.read_csv("results/metrics.csv", low_memory=False)
players = pd.read_parquet("results/players.parquet")
swings = pd.read_parquet("results/swings.parquet")

# Positive improvement means the method has LOWER error than the baseline.
comparisons = metrics[metrics.metric.eq("improvement")]
contrasts = comparisons[
    comparisons.target_metric.eq("within_batter_pitch_group_contrast_mae_pp")
]
```

`method_id` distinguishes axis, method, calibration stage and reference protocol. For example, `y_ev50_calibrated_frozen_2025`. Continuous swing columns end in `__value`; classifications end in `__classification`. X/Z units are inches; **Y is timing in milliseconds**, not a spatial coordinate. Missing inputs remain missing. Not every method produces a finite estimate on every swing.

Original author X/Z contact columns remain unavailable on whiffs. The explicitly named `published_whiff_regression` columns contain the available whiff formulas; all-swing aggregate scoring substitutes these as it did previously. Historical reference predictions are only populated for the originally evaluated route/population. Selected-tail predictions and labels are populated only for their observed benchmark sample; `savant_play_id` identifies that sample. No swing is duplicated for a protocol or selection list.

Player rates are proportions from 0 to 1. `predicted_low_rate`, `predicted_middle_rate`, `predicted_high_rate` and corresponding official columns mean:

| Axis | Low | Middle | High |
|---|---|---|---|
| X | tied up | centered | flail |
| Y | late | on time | early |
| Z | over | lined up | under |

`*_league_delta_pp` is a classification-rate deviation from that method's or official data's swing-weighted mean within the **same eligible batter/season/contact/pitch-group cohort**. Values are percentage points; ineligible player rows remain missing for these tendencies. `eligible` and coverage retain the original rules. Selected-tail and historical-protocol performance metrics retain their distinct populations in `metrics.csv`; their pitch estimates appear in the common swing table. These are not silently treated as full-population player leaderboards.

## Confidence intervals and decisions

For classification-rate MAE and within-batter pitch-group contrast MAE, comparisons use paired bootstrap resampling **clustered by batter**: 1,000 resamples, seed 180, 95% percentile intervals. Each resampled batter retains all of their paired observations. Classification comparisons preserve batter/group-cell weighting. Contrast comparisons average three category-error cells per batter/contrast; `ALL_CONTRASTS` pools cells across FB–BB, FB–CH and BB–CH.

`value` is the improvement when `metric == "improvement"`: **baseline error minus method error**, so positive is better. `baseline_method_id`, `baseline_kind`, `target_metric`, `ci_low`, `ci_high` and `excludes_zero` make the comparison explicit. Null-baseline comparisons are retained. Existing global-reference and calibration-gain intervals retain their original calculations, including the historical 5,000-resample reference intervals. Undefined/uncomputed intervals stay missing. These are descriptive intervals without multiple-comparison adjustment.

Published whiff regressions are labeled as available coefficient baselines, distinct from the original author's unavailable advanced trained models. Whiff accuracy intervals measure classification error on selected extreme-tail pitches, not aggregate contact-rate MAE. Contact validation uses aggregate official rates, not pitch-level contact truth. Raw contact-X MAE must not be compared directly with published multi-axis, all-swing MAE.

Prioritize category-rate agreement, batter rankings and within-batter pitch-group tendencies. The report derives recommendations from the existing scores and paired intervals; it never changes the configured methods or hardcodes a winner. Check the null baseline and coverage. Physical errors remain secondary diagnostics. A confidence interval spanning zero does not support a clear improvement.

## Configuration and preservation

`experiment.json` retains all methods and historical protocols. X includes author/global/batter/EV50 median/EV50 mean/historical-relative references. Y includes author/global/batter/EV50/Tango-time/historical-relative and pooled calibration. Z retains the original contact and published whiff formulas. Whiff proxies, development mean/median/majority baselines, B1/B2 X variants, frozen/same-season/prior-season references, and original author validation rules remain available.

2025 is development, 2024 backward transfer, and 2026 forward transfer. Both transfer seasons have already been examined. `existing` is a historical pooled/leaky sensitivity; same-season references are descriptive. Method selection changes displayed comparisons, never the fixed common-input population. The `xyz` experiment is required for the fixed swing-table contract.

`python main.py run --refit` recomputes the same development-only calibration in memory. It still writes only the four files and does not change frozen artifacts. `--config` and `--output` remain available; no export flags are needed.

Source datasets, `parameters/`, the original submodule and **`notebooks/scratch.ipynb`** remain unchanged. Source filenames used by scratch remain in place. `notebooks/analysis.ipynb` is a viewer of the four outputs. No notebook contains fitting or reconstruction logic.

Parquet metadata stores small schema mappings and configuration, not duplicate datasets. The mappings let verification reconstruct the old views in memory and check the existing frozen fingerprints and metric fixtures. `verify` reads the four files and prints its result; it creates no fifth file. Sample membership and classifications remain exact. NaN representation is canonicalized for in-memory hashing to match Parquet's on-disk representation; finite values are not rounded or changed.

## Data maintenance and archive

### Collect an enriched pitch dataset

Run `uv run python scripts/pull_data.py` to download `statcast('2024-01-01', '2026-12-31')`, retain all regular-season pitches, and add player names, swing/contact types, pitch groups, pooled batter EV50 features, and timing. Edit `FEATURES` in the script to manually choose previously tested methods for each axis/contact type. It copies their values and classifications from the existing `results/swings.parquet` using the unique game/at-bat/pitch key; it does not fit models or evaluate methods.

The script requires internet access, `pybaseball`, `pandas`, `numpy`, `pyarrow`, `requests`, and `results/swings.parquet`. It writes only `data/statcast_2024_2026_reconstructed.parquet`, replacing that output on subsequent runs while preserving the current source and results. All downloaded columns are retained alongside the transformed features, six `{x,y,z}_reconstructed_{value,classification}` columns, and `play_id`/`video_url` from MLB's play-by-play API. X/Z are inches; Y is milliseconds. Takes and unmatched pitches remain present with missing reconstructions; video lookup includes both swings and takes, with unavailable IDs/links left null. Fresh downloads may revise data and pooled features; merged predictions remain those from the saved experiment. `descriptive_ev50` selects contacts at or above each batter's pooled 2024–2026 median exit velocity, including ties.

`PITCH_GROUPS` preserves the supplied collection mapping, including `SC` in `CH`; the current source instead groups its 160 `SC` pitches as `BB`. Existing experiment outputs are not regrouped.

```powershell
python main.py collect --seasons 2024 2025 2026 --workers 12
python main.py match --seasons 2024 2025 2026
```

These explicit data-maintenance commands retain their existing caches and collection/matching audits under `data/savant_whiff_tails/`. They are separate from experiment runs and were not used to alter source data during the output change. Normal runs only read those inputs.

The earlier full repository backup and verified superseded-experiment archive remain outside the repository at `C:\Users\tyism\Projects\capstone-archive\`. `parameters/consolidation.json` records that earlier consolidation. It is preserved unchanged. Normal execution and verification do not depend on those external archives.
