"""Offline checks for feature formulas, exact prediction routing, and collection."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scripts import pull_data as p


class PullDataTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame({
            "game_pk": [1] * 10, "at_bat_number": [1] * 10,
            "pitch_number": list(range(1, 11)), "game_type": ["R"] * 9 + ["S"],
            "game_year": [2024, 2024, 2025, 2026] + [2026] * 6,
            "batter": [10] * 10, "pitcher": [20] * 10,
            "description": ["hit_into_play"] * 4 + ["foul", "swinging_strike", "ball", "foul_tip", "foul", "hit_into_play"],
            "launch_speed": [10., 20., 20., 40.] + [np.nan] * 5 + [100.],
            "pitch_type": ["FF", "SL", "CH", "XX", "SC"] + ["FF"] * 5,
            p.X_INTERCEPT: [0., 2., 4., 12., 6., 8., 10., 11., 13., 100.],
            p.Y_INTERCEPT: [0., 4., 8., 24., 12., 16., 20., 22., 26., 200.],
            "vy0": [-100.] * 10, "ay": [0.] * 10,
            "extra_api_column": list(range(10)),
        })
        self.players = pd.DataFrame({"key_mlbam": [10, 20], "name_first": ["test", "a"], "name_last": ["batter", "pitcher"]})
        self.swings = self.raw.iloc[[0, 4, 5, 7]][p.PITCH_KEYS].copy()
        self.swings["contact_type"] = ["in_play", "foul", "whiff", "whiff"]
        for i, col in enumerate(p.selected_columns(p.FEATURES)[4:]):
            self.swings[col] = float(i) if col.endswith("__value") else f"label_{i}"
        missing = p.FEATURES["z"]["foul"]
        self.swings.loc[self.swings.contact_type.eq("foul"), missing] = np.nan
        self.swings.loc[self.swings.contact_type.eq("foul"), missing.replace("__value", "__classification")] = "unknown"

    def test_pooled_ev50_ties_and_original_formula(self):
        out = p.transform_pitches(self.raw, self.players)
        self.assertEqual(len(out), 9)
        self.assertEqual(out.descriptive_ev50.tolist(), [False, True, True, True] + [False] * 5)
        # The pooled EV50 mean is (2 + 4 + 12) / 3 = 6, not the all-HIP mean.
        np.testing.assert_allclose(out.relative_intercept_x, out[p.X_INTERCEPT] - 6.)
        np.testing.assert_allclose(out.relative_intercept_y, out[p.Y_INTERCEPT] - 12.)
        np.testing.assert_allclose(out.estimated_timing_ms, out.relative_intercept_y / 1200 * 1000)
        self.assertEqual(out.loc[7, "contact_type"], "whiff")
        self.assertTrue(pd.isna(out.loc[6, "contact_type"]))
        self.assertTrue(pd.isna(out.loc[3, "pitch_group"]))
        self.assertEqual(out.loc[4, "pitch_group"], "CH")
        self.assertEqual(out.batter_name.iloc[0], "Test Batter")
        pd.testing.assert_series_equal(out.extra_api_column, self.raw.extra_api_column.iloc[:9])
        changed = self.raw.copy()
        changed.loc[0, "ay"] = 1000.
        self.assertTrue(pd.isna(p.transform_pitches(changed, self.players).estimated_timing_ms.iloc[0]))

    def test_merge_routes_exact_values_keeps_takes_and_unmatched(self):
        transformed = p.transform_pitches(self.raw, self.players)
        out = p.merge_reconstructions(transformed, self.swings.iloc[::-1], p.FEATURES)
        pd.testing.assert_frame_equal(out[transformed.columns], transformed)
        self.assertEqual(len(out.columns), len(transformed.columns) + 6)
        self.assertFalse(any("__value" in col for col in out))
        for _, source in self.swings.iterrows():
            row = out.loc[out.pitch_number.eq(source.pitch_number)].iloc[0]
            for axis in p.FEATURES:
                col = p.FEATURES[axis][source.contact_type]
                np.testing.assert_equal(row[f"{axis}_reconstructed_value"], source[col])
                self.assertEqual(row[f"{axis}_reconstructed_classification"], source[col.replace("__value", "__classification")])
        result_columns = [c for c in out if "_reconstructed_" in c]
        self.assertTrue(out.loc[[1, 2, 3, 6, 8], result_columns].isna().all().all())

    def test_rejects_ambiguous_keys_and_incomplete_selection(self):
        data = p.transform_pitches(self.raw, self.players)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            p.merge_reconstructions(data, pd.concat([self.swings, self.swings]), p.FEATURES)
        data.loc[0, "game_pk"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing pitch"):
            p.merge_reconstructions(data, self.swings, p.FEATURES)
        with self.assertRaisesRegex(ValueError, "x, y, and z"):
            p.selected_columns({"x": p.FEATURES["x"]})

    def test_main_fixed_dates_and_single_overwritten_output(self):
        api = SimpleNamespace(statcast=Mock(return_value=self.raw), playerid_reverse_lookup=Mock(return_value=self.players))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "swings.parquet"
            output = root / "enriched.parquet"
            self.swings.to_parquet(source, index=False)
            before = source.read_bytes()
            response = Mock()
            response.json.return_value = {"allPlays": []}
            with patch.dict(sys.modules, {"pybaseball": api}), patch.object(p, "SWINGS_PATH", source), patch.object(p, "OUTPUT_PATH", output), patch("builtins.print"), patch.object(p.requests, "get", return_value=response):
                p.main()
                first = pd.read_parquet(output)
                p.main()
            api.statcast.assert_called_with('2024-01-01', '2026-12-31')
            api.playerid_reverse_lookup.assert_called_with([10, 20], key_type="mlbam")
            pd.testing.assert_frame_equal(first, pd.read_parquet(output))
            self.assertTrue(first[["play_id", "video_url"]].isna().all().all())
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual({f.name for f in root.iterdir()}, {"swings.parquet", "enriched.parquet"})
            self.swings.drop(columns=[p.FEATURES['x']['foul']]).to_parquet(source, index=False)
            with self.assertRaisesRegex(ValueError, "Selected columns missing"):
                p.load_predictions(source, p.FEATURES)

    def test_video_lookup_includes_takes_and_preserves_unmatched_pitches(self):
        data = self.raw.iloc[:9].copy()
        data.loc[8, "game_pk"] = 2
        response = Mock()
        response.json.return_value = {"allPlays": [{"about": {"atBatIndex": 0}, "playEvents": [
            {"isPitch": True, "pitchNumber": 1, "playId": "swing-id"},
            {"isPitch": True, "pitchNumber": 7, "playId": "take-id"},
            {"isPitch": False, "pitchNumber": 2, "playId": "not-a-pitch"},
            {"isPitch": True, "pitchNumber": 3},
        ]}]}
        with patch.object(p.requests, "get", side_effect=[response, p.requests.Timeout("timed out")]) as get, patch("builtins.print") as output:
            merged = p.merge_video_links(data)
        self.assertEqual(get.call_count, 2)
        get.assert_any_call("https://statsapi.mlb.com/api/v1/game/1/playByPlay", timeout=30)
        get.assert_any_call("https://statsapi.mlb.com/api/v1/game/2/playByPlay", timeout=30)
        self.assertTrue(any("Warning:" in str(call) for call in output.call_args_list))
        pd.testing.assert_frame_equal(merged[data.columns], data)
        self.assertEqual(list(merged.columns), list(data.columns) + ["play_id", "video_url"])
        self.assertEqual(merged.play_id.notna().sum(), 2)
        self.assertEqual(merged.loc[6, "video_url"], "https://baseballsavant.mlb.com/sporty-videos?playId=take-id")
        self.assertTrue(merged.loc[[1, 2, 8], ["play_id", "video_url"]].isna().all().all())

    def test_video_lookup_handles_all_requests_failing_and_rejects_duplicate_keys(self):
        data = self.raw.iloc[:9].copy()
        with patch.object(p.requests, "get", side_effect=p.requests.HTTPError("503")), patch("builtins.print"):
            merged = p.merge_video_links(data)
        pd.testing.assert_frame_equal(merged[data.columns], data)
        self.assertTrue(merged[["play_id", "video_url"]].isna().all().all())
        response = Mock()
        event = {"isPitch": True, "pitchNumber": 1, "playId": "ambiguous"}
        response.json.return_value = {"allPlays": [{"about": {"atBatIndex": 0}, "playEvents": [event, event]}]}
        with patch.object(p.requests, "get", return_value=response), patch("builtins.print"), self.assertRaisesRegex(ValueError, "duplicate"):
            p.merge_video_links(data)


if __name__ == "__main__":
    unittest.main()
