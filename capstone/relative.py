"""Evaluate stored relative X (inches) and Y (user-confirmed milliseconds) as-is.

No reconstruction, unit conversion, reference fitting, or calibration occurs here.
Existing evaluations and output dataframes remain unchanged.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
import pandas as pd
from . import data, evaluation as e, comparisons as c, outputs as o, whiffs as w

METHOD = 'relative_intercept'
PREFIX = 'relative_feature_'
PAIRED = ('paired_relative_features', 'paired_relative_whiffs')


def evaluate(predictions, players, denominators=None, whiffs=None):
    from .pipeline import tendencies
    print('Relative features: direct X inches / Y milliseconds; no fitting', flush=True)
    p = predictions.copy(deep=False)
    for ax in ('x', 'y'):
        p[f'{ax}_{METHOD}_raw'] = p[f'relative_intercept_{ax}']
    official, _ = data.ingest(write=False)
    den = e.denominator_audit(p, official) if denominators is None else denominators
    player, league, coverage = e.aggregate_predictions(
        p, official, den, variants={ax: [(METHOD, 'raw')] for ax in ('x', 'y')})
    keys = e.KEYS + ['axis']
    old = players[players.method.eq('author') & players.stage.eq('raw')].set_index(keys)
    # Retain historical common-tail eligibility and also require this feature's tail.
    for ax in ('x', 'y'):
        mask = player.axis.eq(ax)
        index = pd.MultiIndex.from_frame(player.loc[mask, keys])
        for tail in data.TAILS[ax]:
            valid = player.loc[mask, [tail+'_pred', tail+'_official']].notna().all(axis=1)
            player.loc[mask, tail+'_common'] = valid.to_numpy() & old[tail+'_common'].reindex(index).fillna(False).to_numpy(bool)
    player, overall, categories, tails = e.summarize(player, recompute_common=False)
    contrasts, cells = e.contrasts(player)
    tables = {PREFIX+k: v for k, v in dict(overall=overall, categories=categories,
        tails=tails, contrasts=contrasts, tendencies=tendencies(player, cells),
        coverage=coverage, league=league).items()}
    baselines = players[players.axis.isin(['x','y']) & (
        (players.method.eq('author') & players.stage.eq('raw')) |
        players.method.eq('dev_null'))]
    _, base_cells = e.contrasts(baselines)
    tables[PAIRED[0]] = c.aggregate_comparisons(
        pd.concat([baselines, player], ignore_index=True),
        pd.concat([base_cells, cells], ignore_index=True),
        methods={METHOD}, include_overall_author=True)
    if whiffs is not None:
        tables.update(whiff_scores(p, whiffs))
    return tables


def whiff_scores(predictions, whiffs):
    """Score all existing whiff methods on the identical direct-feature subset."""
    keys = o.PITCH_KEYS
    d = whiffs.merge(predictions[keys+['relative_intercept_x','relative_intercept_y']],
                     on=keys, how='left', validate='one_to_one')
    params = json.loads((data.PARAMETERS/'whiff_baselines.json').read_text())
    for ax in ('x','y'):
        d[f'pred_{ax}_{METHOD}'] = d[f'relative_intercept_{ax}']
        d[f'common_{ax}'] &= np.isfinite(d[f'relative_intercept_{ax}'])
        d[f'category_{ax}_{METHOD}'] = data.discover.label_of(ax, d[f'relative_intercept_{ax}'])
    rows, pairs = [], []
    groups = [(np.nan, 'ALL', d)]
    for season, season_rows in d.groupby('season'):
        groups.append((season, 'ALL', season_rows))
        groups.extend((season, group, g) for group, g in season_rows.groupby('pitch_group'))
    for season, group, g in groups:
        for ax in ('x','y'):
            tags = dict(season=season, group=group, contact_type='whiff',
                        protocol='selected_whiff_tails', cohort='common_relative_inputs')
            for method in [METHOD, *w.methods(ax)]:
                rows.append(dict(**tags, **w.score(g, ax, method, params)))
            use = g[g[f'common_{ax}']]
            for baseline in (w.PRIMARY[ax], 'dev_majority'):
                pair = use[['batter']].copy()
                truth = use[w.CAT[ax]]
                pair['improvement'] = 100*(
                    use[f'category_{ax}_{baseline}'].ne(truth).astype(float) -
                    use[f'category_{ax}_{METHOD}'].ne(truth).astype(float))
                pairs.append(dict(**tags, axis=ax, method=METHOD, stage='raw',
                    baseline=baseline, baseline_stage='baseline' if baseline=='dev_majority' else 'raw',
                    target_metric='selected_whiff_classification_error_pp', swings=len(pair),
                    **c.paired_summary(pair)))
    return {PREFIX+'whiffs': pd.DataFrame(rows), PAIRED[1]: pd.DataFrame(pairs)}


def report_lines(tables):
    overall = tables.get(PREFIX+'overall')
    if overall is None:return []
    lines = ['', '## Stored relative features (direct evaluation)', '',
        '`relative_intercept` uses the stored X directly in inches and Y directly in milliseconds '
        '(Y units confirmed by the data owner). No speed division, reference fitting or calibration is applied. '
        'X uses ±4 inches and Y uses ±7 ms. These are historical pooled-reference sensitivities, '
        'not development-only references. The older `existing` Y method remains a legacy transformed '
        'comparison; it is not a valid direct test of the stored millisecond feature.', '',
        'Aggregate scores use the original common-input masks and eligible populations; missing predictions '
        'remain in the rate denominators. Common-tail scores additionally require the stored feature to '
        'have a usable tail. Selected-whiff scores rescore all listed competitors on the same intersection '
        'with finite relative inputs. Compare these whiff rows within `relative_feature_whiffs`.', '',
        'New results are in the `relative_feature_*` and `paired_relative_features` / '
        '`paired_relative_whiffs` evaluations. `players.parquet` retains the original comparison rows; '
        'both source features already exist in `swings.parquet`.', '',
        '| Season | Contact | Axis | Classification MAE (pp) | Coverage |',
        '|---|---|---|---:|---:|']
    for q in overall[overall.group.eq('ALL')].itertuples():
        lines.append(f'| {q.season} | {q.contact_type} | {q.axis} | {q.mae_pp:.3f} | {q.coverage:.2%} |')
    return lines


def run(out):
    """Refresh only direct-feature scores from saved outputs; preserve prior metrics."""
    from .verification import verify, assert_frame, protected_state
    out = Path(out).resolve()
    protected = protected_state()
    if {p.name for p in out.iterdir()} != o.FILES:
        raise ValueError('Evaluate relative features after producing the four normal outputs')
    tables = o.read_tables(out)
    original = {k:v for k,v in tables.items() if not k.startswith(PREFIX) and k not in PAIRED}
    tables = dict(original)
    print('Reading saved predictions and player cells', flush=True)
    swings = pd.read_parquet(out/'swings.parquet')
    info = o.metadata(out/'swings.parquet')['frames']
    p = o.unpack_swings(swings, info, 'predictions')
    whiffs = o.unpack_swings(swings, info, 'whiffs') if 'whiffs' in info else None
    del swings
    saved_players = pd.read_parquet(out/'players.parquet')
    meta = o.metadata(out/'players.parquet')
    meta['scratch_sha256'] = protected['notebooks/scratch.ipynb']
    players = o.unpack_players(saved_players, meta['players'])
    tables.update(evaluate(p, players, whiffs=whiffs))
    del p, players, whiffs
    long, schemas = o.encode_metrics(tables)
    meta['metric_schemas'] = schemas
    meta['config']['relative_features'] = True
    with tempfile.TemporaryDirectory(prefix='.relative-', dir=out.parent) as tmp:
        staging = Path(tmp).resolve()
        if staging.parent != out.parent:raise ValueError('Invalid staging directory')
        long.to_csv(staging/'metrics.csv', index=False)
        o.write_parquet(saved_players, staging/'players.parquet', meta)
        shutil.copy2(out/'swings.parquet', staging/'swings.parquet')
        decoded = o.read_tables(staging)
        for name, frame in original.items():
            pd.testing.assert_frame_equal(decoded[name], frame, check_exact=True)
        for name, frame in tables.items():assert_frame(decoded[name], frame, name)
        del long, decoded
        evidence = verify(staging, require_report=False)
        if protected_state()!=protected:raise AssertionError('Protected files changed during evaluation')
        o.write_report(staging/'report.md', tables, meta['config'], evidence)
        for name in ('metrics.csv','players.parquet','report.md'):
            target = (out/name).resolve()
            if target.parent != out:raise ValueError('Invalid output path')
            os.replace(staging/name, target)
            if os.name == 'nt':
                subprocess.run(['icacls', str(target), '/inheritance:e'], check=True,
                               stdout=subprocess.DEVNULL)
    print('Added direct-relative evaluations; existing metrics and swing values preserved.', flush=True)
