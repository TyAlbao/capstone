# Statcast XYZ reconstruction

## How to access and store the data

Large datasets and results are untracked to save storage, so this repository cannot yet be fully reproduced from a clone alone. Request the matching data/results snapshot from the project maintainer. Place the Statcast Parquet, Savant leaderboard CSVs, calibration inputs, and whiff labels under `data/`, and saved experiment outputs under `results/`, preserving the supplied folder structure. Verification also requires the matching `notebooks/scratch.ipynb`; leave it unchanged.

## Software dependencies

Install Git, Python 3.13, and uv. Dependencies include pandas, NumPy, PyArrow, pybaseball, requests, scikit-learn, Matplotlib, Seaborn, and Jupyter support. After cloning the repository, run from its root:

```bash
python -m pip install uv
git submodule update --init --recursive
uv sync --locked
```

`pyproject.toml` lists dependencies; `uv.lock` pins their versions.

## Commands to reproduce the results

With the **original input snapshot**, rebuild and verify the experiments:

```bash
uv run --no-sync python main.py run
uv run --no-sync python main.py verify
```

This produces `metrics.csv`, `players.parquet`, `swings.parquet`, and `report.md` in `results/`.

To reproduce the added relative-X/timing evaluations using the **updated source and preserved benchmark results** instead:

```bash
uv run --no-sync python main.py evaluate-features
uv run --no-sync python main.py verify
```

To download fresh Statcast data and merge selected saved predictions and video links:

```bash
uv run --no-sync python scripts/pull_data.py
```

This requires internet access and `results/swings.parquet`. It writes `data/statcast_2024_2026_reconstructed.parquet`; it does not rerun the reconstruction experiments. Fresh downloads may differ from the original snapshot.
