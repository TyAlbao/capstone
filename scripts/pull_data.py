"""Collect Statcast, derive pooled EV50 features, and merge selected experiment results.

Run from the repository root: uv run python scripts/pull_data.py
Requires the existing results/swings.parquet; does not fit or evaluate methods.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests


# Configuration: manually choose one tested method per axis and contact type.
ROOT = Path(__file__).resolve().parents[1]
SWINGS_PATH = ROOT / "results/swings.parquet"
OUTPUT_PATH = ROOT / "data/statcast_2024_2026_reconstructed.parquet"
FEATURES = {
    "x": {
        "in_play": "x_ev50_mean_calibrated_frozen_2025__value",
        "foul": "x_relative_intercept_x_calibrated_pooled_2024_2026__value",
        "whiff": "x_published_whiff_regression_calibrated_frozen_2025__value",
    },
    "y": {
        "in_play": "y_estimated_timing_ms_calibrated_pooled_2024_2026__value",
        "foul": "y_estimated_timing_ms_calibrated_pooled_2024_2026__value",
        "whiff": "y_estimated_timing_ms_calibrated_pooled_2024_2026__value",
    },
    "z": {
        "in_play": "z_author_calibrated_frozen_2025__value",
        "foul": "z_author_calibrated_frozen_2025__value",
        "whiff": "z_published_whiff_regression_calibrated_frozen_2025__value",
    },
}

PITCH_KEYS = ["game_pk", "at_bat_number", "pitch_number"]
SWING_DESCRIPTIONS = {
    "foul", "hit_into_play", "swinging_strike", "foul_tip",
    "swinging_strike_blocked", "foul_bunt", "missed_bunt",
    "bunt_foul_tip", "swinging_pitchout",
}
# Match the experiment's convention: foul tips are whiffs.
WHIFF_DESCRIPTIONS = {
    "swinging_strike", "swinging_strike_blocked", "missed_bunt",
    "swinging_pitchout", "foul_tip", "bunt_foul_tip",
}
PITCH_GROUPS = {
    "FB": ["FF", "SI", "FC", "FA"],
    "BB": ["SL", "ST", "CU", "KC", "SV", "CS"],
    "CH": ["CH", "FS", "FO", "EP", "SC"],
}
X_INTERCEPT = "intercept_ball_minus_batter_pos_x_inches"
Y_INTERCEPT = "intercept_ball_minus_batter_pos_y_inches"


def validate_keys(frame, name):
    if frame[PITCH_KEYS].isna().any().any():
        raise ValueError(f"{name} contains missing pitch identifiers")
    if frame.duplicated(PITCH_KEYS).any():
        raise ValueError(f"{name} contains duplicate pitch identifiers")


def selected_columns(features):
    """Require an explicit value/classification pair for all nine choices."""
    if set(features) != {"x", "y", "z"}:
        raise ValueError("FEATURES must specify x, y, and z")
    columns = PITCH_KEYS + ["contact_type"]
    for axis, choices in features.items():
        if set(choices) != {"in_play", "foul", "whiff"}:
            raise ValueError(f"FEATURES[{axis!r}] must specify in_play, foul, and whiff")
        for value in choices.values():
            if not isinstance(value, str) or not value.startswith(axis + "_") or not value.endswith("__value"):
                raise ValueError(f"Expected a {axis.upper()} method column ending in __value: {value!r}")
            columns.extend([value, value.removesuffix("__value") + "__classification"])
    return list(dict.fromkeys(columns))


def load_predictions(path, features):
    columns = selected_columns(features)
    missing = set(columns) - set(pq.read_schema(path).names)
    if missing:
        raise ValueError(f"Selected columns missing from {path}: {sorted(missing)}")
    swings = pd.read_parquet(path, columns=columns)
    validate_keys(swings, "Saved swings")
    return swings


def transform_pitches(raw, players):
    """Keep regular-season pitches and apply the original pooled feature formulas."""
    data = raw.loc[raw["game_type"].eq("R")].copy().reset_index(drop=True)
    validate_keys(data, "Downloaded pitches")
    data["is_swing"] = data["description"].isin(SWING_DESCRIPTIONS)
    data["contact_type"] = pd.Series(pd.NA, index=data.index, dtype="string")
    data.loc[data["is_swing"], "contact_type"] = "foul"
    data.loc[data["description"].eq("hit_into_play"), "contact_type"] = "in_play"
    data.loc[data["description"].isin(WHIFF_DESCRIPTIONS), "contact_type"] = "whiff"
    pitch_map = {pitch: group for group, pitches in PITCH_GROUPS.items() for pitch in pitches}
    data["pitch_group"] = data["pitch_type"].map(pitch_map)

    names = players.set_index("key_mlbam")
    name_map = (names["name_first"] + " " + names["name_last"]).str.title()
    data["batter_name"] = data["batter"].map(name_map)
    data["pitcher_name"] = data["pitcher"].map(name_map)

    # Pool all requested seasons per batter. Include ties at median exit velocity.
    hip = data["description"].eq("hit_into_play") & data["launch_speed"].notna()
    data["descriptive_ev50"] = False
    data.loc[hip, "descriptive_ev50"] = (
        data.loc[hip, "launch_speed"]
        >= data.loc[hip].groupby("batter")["launch_speed"].transform("median")
    ).fillna(False)
    baselines = data.loc[data["descriptive_ev50"]].groupby("batter")[[X_INTERCEPT, Y_INTERCEPT]].mean()
    data["relative_intercept_x"] = data[X_INTERCEPT] - data["batter"].map(baselines[X_INTERCEPT])
    data["relative_intercept_y"] = data[Y_INTERCEPT] - data["batter"].map(baselines[Y_INTERCEPT])

    y_plate = 17 / 12
    disc = data["vy0"] ** 2 - 2 * data["ay"] * (50 - y_plate)
    data["plate_vy_fps"] = np.sqrt(disc.where(disc > 0))
    data["estimated_timing_ms"] = data["relative_intercept_y"] / (12 * data["plate_vy_fps"]) * 1000
    return data


def merge_reconstructions(data, swings, features):
    """Copy tested predictions exactly; keep all pitches and only six result columns."""
    selected_columns(features)
    validate_keys(data, "Pitches")
    validate_keys(swings, "Saved swings")
    selected = swings[PITCH_KEYS].copy()
    result_columns = []
    for axis, choices in features.items():
        value_out = f"{axis}_reconstructed_value"
        class_out = f"{axis}_reconstructed_classification"
        result_columns.extend([value_out, class_out])
        selected[value_out] = np.nan
        selected[class_out] = pd.Series(pd.NA, index=selected.index, dtype="string")
        for contact_type, value in choices.items():
            mask = swings["contact_type"].eq(contact_type)
            classification = value.removesuffix("__value") + "__classification"
            selected.loc[mask, value_out] = swings.loc[mask, value].to_numpy(dtype=float, na_value=np.nan)
            selected.loc[mask, class_out] = swings.loc[mask, classification].astype("string")

    if set(result_columns) & set(data.columns):
        raise ValueError("Input already contains reconstructed output columns")
    merged = data.merge(selected, on=PITCH_KEYS, how="left", validate="one_to_one", sort=False)
    # Takes have no reconstruction, even if an upstream description has changed.
    for column in result_columns:
        merged.loc[~merged["is_swing"], column] = np.nan if column.endswith("_value") else pd.NA
    return merged


def merge_video_links(data):
    """Attach MLB play IDs and Savant video links for swings and takes."""
    validate_keys(data, "Pitches")
    rows = []
    games = data["game_pk"].unique()
    for i, game_pk in enumerate(games, start=1):
        print(f"Fetching video links: game {i}/{len(games)}", end="\r", flush=True)
        try:
            response = requests.get(
                f"https://statsapi.mlb.com/api/v1/game/{int(game_pk)}/playByPlay",
                timeout=30,
            )
            response.raise_for_status()
            rows.extend([
                (int(game_pk), play["about"]["atBatIndex"] + 1, event["pitchNumber"], event["playId"])
                for play in response.json()["allPlays"]
                for event in play["playEvents"]
                if event.get("isPitch") and event.get("playId")
            ])
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            print(f"\nWarning: video lookup failed for game {game_pk}: {exc}", flush=True)
    print()
    lookup = pd.DataFrame(rows, columns=PITCH_KEYS + ["play_id"])
    lookup = lookup.astype({key: data[key].dtype for key in PITCH_KEYS})
    lookup["play_id"] = lookup["play_id"].astype("string")
    validate_keys(lookup, "Video lookup")
    merged = data.merge(lookup, on=PITCH_KEYS, how="left", validate="one_to_one", sort=False)
    merged["video_url"] = "https://baseballsavant.mlb.com/sporty-videos?playId=" + merged["play_id"]
    return merged


def main():
    # Validate the existing experiment output before starting the large download.
    swings = load_predictions(SWINGS_PATH, FEATURES)
    from pybaseball import playerid_reverse_lookup, statcast

    raw = statcast('2024-01-01', '2026-12-31')
    if raw.empty:
        raise ValueError("Statcast returned no pitches; existing output was not replaced")
    player_ids = pd.unique(pd.concat([raw["batter"], raw["pitcher"]]).dropna().astype(int)).tolist()
    players = playerid_reverse_lookup(player_ids, key_type="mlbam")
    data = transform_pitches(raw, players)
    enriched = merge_reconstructions(data, swings, FEATURES)
    enriched = merge_video_links(enriched)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved {len(enriched):,} regular-season pitches ({enriched['is_swing'].sum():,} swings) to {OUTPUT_PATH}")
    for axis in FEATURES:
        print(f"  {axis.upper()}: {enriched[f'{axis}_reconstructed_value'].notna().sum():,} available values")
    matched = enriched["play_id"].notna().sum()
    percent = 100 * matched / len(enriched) if len(enriched) else 0
    print(f"  Play IDs: {matched:,} matched pitches ({percent:.2f}%)")


if __name__ == "__main__":
    main()
