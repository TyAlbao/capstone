"""Refresh the two user-supplied features against preserved original benchmarks.

python main.py evaluate-features
References pool 2024-2026; quantile calibration alone is fitted on 2025.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import numpy as np
import pandas as pd
from . import data, reconstruction as r, evaluation as e, comparisons as c, outputs as o, whiffs as w

FEATURES={'x':'relative_intercept_x','y':'estimated_timing_ms'}
PROTOCOL='pooled_2024_2026'
PREFIX='stored_feature_'


def superseded(name):
    return name.startswith(('relative_feature_','relative_calibrated_','paired_relative_calibrated')) or name in (
        'paired_relative_features','paired_relative_whiffs')


def source_features(keys):
    """Check the supplied formula, then align source values by exact pitch identity."""
    X,Y=r.X,r.Y
    columns=o.PITCH_KEYS+['batter','game_year','game_type','description','launch_speed',X,Y,
        'vy0','ay','relative_intercept_x','relative_intercept_y','estimated_timing_ms']
    d=pd.read_parquet(data.ROOT/'data/statcast_2024_2026.parquet',columns=columns)
    if d.duplicated(o.PITCH_KEYS).any():raise ValueError('Source pitch identifiers are not unique')
    regular=d[d.game_type.eq('R') & d.game_year.isin([2024,2025,2026])]
    hip=regular[regular.description.eq('hit_into_play') & regular.launch_speed.notna()]
    upper=hip[hip.launch_speed.ge(hip.groupby('batter').launch_speed.transform('median'))]
    reference=upper.groupby('batter')[[X,Y]].mean()
    expected_x=regular[X]-regular.batter.map(reference[X])
    expected_y=regular[Y]-regular.batter.map(reference[Y])
    disc=regular.vy0**2-2*regular.ay*(50-17/12)
    expected_ms=expected_y/(12*np.sqrt(disc.where(disc>0)))*1000
    for name,expected in [('relative_intercept_x',expected_x),('relative_intercept_y',expected_y),('estimated_timing_ms',expected_ms)]:
        np.testing.assert_allclose(regular[name].to_numpy(float,na_value=np.nan),
            expected.to_numpy(float,na_value=np.nan),rtol=1e-10,atol=1e-10,equal_nan=True,err_msg=name)
    source=regular.set_index(o.PITCH_KEYS)
    index=pd.MultiIndex.from_frame(keys[o.PITCH_KEYS])
    if not index.is_unique or (source.index.get_indexer(index)<0).any():raise ValueError('Missing or duplicated evaluation pitches')
    aligned=source.reindex(index).reset_index()
    if 'batter' in keys:np.testing.assert_array_equal(aligned.batter.to_numpy(),keys.batter.to_numpy())
    if 'season' in keys:np.testing.assert_array_equal(aligned.game_year.to_numpy(),keys.season.to_numpy())
    audit=dict(source_rows=len(d),evaluation_swings=len(keys),reference_seasons=[2024,2025,2026],
        ev50_contacts=len(upper),reference_batters=len(reference),y_plate_ft=17/12,
        missing={f:int(aligned[f].isna().sum()) for f in FEATURES.values()},formula_verified=True)
    return aligned,audit


def calibrate(p):
    dev=p[p.season.eq(2025)];r.assert_dev(dev)
    hist=data.development_histograms();r.assert_dev(hist)
    rates=r.target_rates();maps={}
    for ax,method in FEATURES.items():
        p[f'{ax}_{method}_raw']=p[method].to_numpy(float,na_value=np.nan)
        calibrated=np.full(len(p),np.nan)
        for ct in ('in_play','foul','whiff'):
            fit=dev.contact_type.eq(ct)&dev[f'common_{ax}']
            values=dev.loc[fit,method].to_numpy(float,na_value=np.nan)
            target=data.calibrate.per_type_target(data.calibrate._hist_for(hist,ax),ax,rates[(ax,ct)])
            model=data.calibrate.QuantileMap().fit(values,target,axis=ax)
            spec=dict(src=model.src.tolist(),dst=model.dst.tolist(),fit_season=2025,
                      n_fit_finite=int(np.isfinite(values).sum()))
            maps[f'{ax}|{ct}']=spec
            use=p.contact_type.eq(ct)
            calibrated[use]=r.transform(p.loc[use,method],spec)
        np.testing.assert_array_equal(np.isfinite(calibrated),np.isfinite(p[f'{ax}_{method}_raw']))
        p[f'{ax}_{method}_calibrated']=calibrated
    return maps


def evaluate(p,original_players):
    from .pipeline import tendencies
    official,_=data.ingest(write=False)
    den=e.denominator_audit(p,official)
    variants={a:[(m,s) for s in ('raw','calibrated')] for a,m in FEATURES.items()}
    player,league,coverage=e.aggregate_predictions(p,official,den,variants,FEATURES.values())
    player[['fallback_x_ev50','fallback_y_ev50']]=np.nan  # These stored features do not use that fallback.
    keys=e.KEYS+['axis']
    old=original_players[original_players.method.eq('author') & original_players.stage.eq('raw')].set_index(keys)
    for ax in FEATURES:
        sel=player.axis.eq(ax)
        for tail in data.TAILS[ax]:
            valid=player.loc[sel,[tail+'_pred',tail+'_official']].notna().all(axis=1)
            common=player.loc[sel,keys].assign(valid=valid).groupby(keys).valid.transform('all')
            legacy=old[tail+'_common'].reindex(pd.MultiIndex.from_frame(player.loc[sel,keys])).fillna(False)
            player.loc[sel,tail+'_common']=common.to_numpy() & legacy.to_numpy(bool)
    player,overall,categories,tails=e.summarize(player,recompute_common=False)
    contrasts,cells=e.contrasts(player)
    tables={PREFIX+k:v for k,v in dict(overall=overall,categories=categories,tails=tails,
        contrasts=contrasts,tendencies=tendencies(player,cells),coverage=coverage,league=league).items()}
    bases=original_players[original_players.axis.isin(FEATURES)&original_players.method.isin(['author','dev_null'])]
    _,base_cells=e.contrasts(bases)
    tables['paired_stored_features']=c.aggregate_comparisons(pd.concat([bases,player],ignore_index=True),
        pd.concat([base_cells,cells],ignore_index=True),methods=set(FEATURES.values()),include_overall_author=True)
    return tables,player


def whiff_scores(p,whiffs):
    columns=o.PITCH_KEYS+[f'{a}_{m}_{s}' for a,m in FEATURES.items() for s in ('raw','calibrated')]
    d=whiffs.merge(p[columns],on=o.PITCH_KEYS,how='left',validate='one_to_one')
    params=json.loads((data.PARAMETERS/'whiff_baselines.json').read_text())
    for ax,method in FEATURES.items():
        d[f'common_{ax}'] &= np.isfinite(d[f'{ax}_{method}_raw'])
    groups=[(np.nan,'ALL',d)]
    for year,g in d.groupby('season'):
        groups.append((year,'ALL',g))
        groups.extend((year,group,sub) for group,sub in g.groupby('pitch_group'))
    rows=[];pairs=[]
    for year,group,g in groups:
        for ax,method in FEATURES.items():
            tags=dict(season=year,group=group,contact_type='whiff',protocol='selected_whiff_tails',cohort='common_stored_inputs')
            for baseline in w.methods(ax):rows.append(dict(**tags,**w.score(g,ax,baseline,params)))
            use=g[g[f'common_{ax}']]
            for stage in ('raw','calibrated'):
                pred=use[f'{ax}_{method}_{stage}']
                scores=w.numerical_metrics(use['sav_'+ax],pred,use[w.CAT[ax]],ax)
                rows.append(dict(**tags,axis=ax,method=method,stage=stage,units=w.UNITS[ax],
                    n_total=len(g),n_excluded=len(g)-len(use),batters=use.batter.nunique(),pitchers=use.pitcher.nunique(),
                    low_sample=len(use)<100 or use.batter.nunique()<10,**scores))
                labels=data.discover.label_of(ax,pred)
                for baseline in (w.PRIMARY[ax],'dev_majority'):
                    pair=use[['batter']].copy()
                    pair['improvement']=100*(use[f'category_{ax}_{baseline}'].ne(use[w.CAT[ax]]).astype(float)-
                        (labels!=use[w.CAT[ax]].to_numpy()).astype(float))
                    pairs.append(dict(**tags,axis=ax,method=method,stage=stage,baseline=baseline,
                        baseline_stage='baseline' if baseline=='dev_majority' else 'raw',
                        target_metric='selected_whiff_classification_error_pp',swings=len(use),**c.paired_summary(pair)))
    return {PREFIX+'whiffs':pd.DataFrame(rows),'paired_stored_whiffs':pd.DataFrame(pairs)}


def refresh_swings(swings,meta,aligned,p):
    """Retain original-method inputs under legacy names, never as active methods."""
    old_columns=[name for name in swings if re.match(r'^[xy]_relative_intercept_(raw|calibrated)_',name)]
    swings=swings.drop(columns=old_columns)
    for old in ('relative_intercept_x','relative_intercept_y'):
        mapped=meta['frames']['predictions']['columns'][old]
        legacy='legacy_'+old
        if mapped==old:
            swings=swings.rename(columns={old:legacy})
            for spec in meta['frames'].values():
                for original,current in spec.get('columns',{}).items():
                    if current==old:spec['columns'][original]=legacy
        swings[old]=aligned[old].to_numpy(float,na_value=np.nan)
    swings['estimated_timing_ms']=aligned.estimated_timing_ms.to_numpy(float,na_value=np.nan)
    columns={}
    for ax,method in FEATURES.items():
        for stage in ('raw','calibrated'):
            identity=o.method_id(ax,method,stage,PROTOCOL)
            value=method if stage=='raw' else identity+'__value'
            if stage=='calibrated':swings[value]=p[f'{ax}_{method}_{stage}'].to_numpy()
            category=identity+'__classification'
            swings[category]=pd.Categorical(data.discover.label_of(ax,swings[value]))
            columns[identity]=dict(value=value,classification=category,axis=ax,method=method,stage=stage)
    meta.pop('supplemental_metric_schemas',None)
    meta.pop('relative_calibration',None)
    return swings,columns


def report_lines(tables,audit):
    lines=['','## Corrected stored features','',
        '**X:** current `relative_intercept_x` in inches. **Y:** `estimated_timing_ms` in milliseconds. '
        '`relative_intercept_y` is an inch-based intermediate, not a timing method. Superseded direct-relative '
        'scores and calibrated columns have been removed; the original reconstruction methods remain unchanged.','',
        'References are batter-specific mean intercepts among EV50 in-play contacts, selected at or above '
        'each batter\'s median exit velocity over pooled regular-season 2024–2026 data. Timing divides the '
        'relative Y offset by 12 times the estimated plate velocity and multiplies by 1000. The supplied '
        'formula uses y_plate = 17/12 feet in all three seasons; it was verified and not altered.','',
        'Raw and calibrated versions are scored separately. Six quantile maps use 2025 histograms and '
        'contact-type rates only, and are applied unchanged to 2024 and 2026. Because the input references '
        'pool all three seasons, these are descriptive transfer comparisons, not independent prospective validation.','',
        'Original methods retain their prior validated predictions, metrics and populations. New aggregate '
        'scores retain the same common-input masks and eligibility rules; missing predictions remain in '
        'the rate denominator. Common-tail comparisons additionally require usable tails from both new stages. '
        'Selected-whiff competitors are rescored on an identical subset with finite new inputs.','',
        f"Fixed population: {audit['evaluation_swings']:,} swings. Missing X: {audit['missing']['relative_intercept_x']:,}; "
        f"missing timing: {audit['missing']['estimated_timing_ms']:,}. New player rows include both stages, "
        'coverage, official rates and league-relative tendencies. `legacy_relative_intercept_*` retain inputs '
        'needed to reproduce the original `existing` methods; they are not candidate methods.','',
        '| Season | Contact | Axis | Stage | Rate MAE (pp) | Coverage |','|---|---|---|---|---:|---:|']
    for q in tables[PREFIX+'overall'].query("group == 'ALL'").itertuples():
        lines.append(f'| {q.season} | {q.contact_type} | {q.axis} | {q.stage} | {q.mae_pp:.3f} | {q.coverage:.2%} |')
    lines+=['','### Paired pitch-group contrasts, 2026','',
        '| Contact | Axis | Stage | Improvement vs author (pp) | 95% CI | Excludes zero |',
        '|---|---|---|---:|---|---|']
    comparisons=tables['paired_stored_features']
    for q in comparisons[comparisons.season.eq(2026)&comparisons.baseline.eq('author')&comparisons.contrast.eq('ALL_CONTRASTS')].itertuples():
        lines.append(f'| {q.contact_type} | {q.axis} | {q.stage} | {q.improvement:.3f} | [{q.ci_low:.3f}, {q.ci_high:.3f}] | {q.excludes_zero} |')
    lines+=['','### Selected-whiff comparison, 2026','',
        'All rows below use the same finite-input subset within each axis. Coordinate MAE is in inches '
        'for X and milliseconds for Y. This selected tail sample does not represent all whiffs.','',
        '| Axis | Method | Stage | Pitches | Category accuracy | MAE |','|---|---|---|---:|---:|---:|']
    for q in tables[PREFIX+'whiffs'].query("season == 2026 and group == 'ALL'").itertuples():
        lines.append(f'| {q.axis} | {q.method} | {q.stage} | {q.n} | {q.category_accuracy:.2%} | {q.mae:.3f} |')
    lines+=['','Positive improvement favors the new feature. Use contrast error, direction accuracy and '
        'batter rankings alongside category-rate MAE, coverage and null comparisons. A closer histogram '
        'alone does not demonstrate more accurate batter tendencies.','',
        'Refresh these two features without recomputing the original benchmark: '
        '`uv run --no-sync python main.py evaluate-features`.']
    return '\n'.join(lines)+'\n'


def write_report(path,tables,config,evidence,audit):
    o.write_report(path,tables,config,evidence)
    text=path.read_text(encoding='utf-8').replace('## Decision guidance','## Original benchmark decision guidance')
    text=text.replace('# XYZ method comparison\n','# XYZ method comparison\n\n'
        'The original benchmark is retained below. The corrected stored-feature evaluations and their '
        'pooled-reference limitations appear in the final section.\n',1)
    path.write_text(text+report_lines(tables,audit),encoding='utf-8')


def verify_additions(out):
    out=Path(out)
    meta=o.metadata(out/'swings.parquet')
    info=meta['stored_features']
    columns=list(dict.fromkeys(o.PITCH_KEYS+['batter','season','contact_type',*FEATURES.values()]+
        [v[k] for v in info['columns'].values() for k in ('value','classification')]))
    swings=pd.read_parquet(out/'swings.parquet',columns=columns)
    source,audit=source_features(swings)
    if audit!=info['audit']:raise AssertionError('Stored-feature source audit changed')
    for ax,method in FEATURES.items():
        np.testing.assert_allclose(swings[method],source[method].to_numpy(float,na_value=np.nan),rtol=0,atol=0,equal_nan=True)
        for stage in ('raw','calibrated'):
            spec=info['columns'][o.method_id(ax,method,stage,PROTOCOL)]
            expected=swings[method].to_numpy(float).copy()
            if stage=='calibrated':
                for ct in ('in_play','foul','whiff'):
                    model=info['maps'][f'{ax}|{ct}']
                    if model['fit_season']!=2025:raise AssertionError('Calibration is not development-only')
                    use=swings.contact_type.eq(ct)
                    expected[use]=r.transform(swings.loc[use,method],model)
            np.testing.assert_allclose(swings[spec['value']],expected,rtol=0,atol=0,equal_nan=True)
            np.testing.assert_array_equal(swings[spec['classification']].to_numpy(),data.discover.label_of(ax,expected))
    players=pd.read_parquet(out/'players.parquet')
    if 'relative_intercept' in set(players.method):raise AssertionError('Superseded method remains in players')
    keys=['season','batter','contact_type','pitch_group','axis']
    base=players[players.method.eq('author')&players.stage.eq('raw')]
    new=players[players.method.isin(FEATURES.values())]
    if set(new.method)!=set(FEATURES.values()) or set(new.stage)!={'raw','calibrated'}:raise AssertionError('Missing replacement player methods')
    pairs=new.merge(base[keys+['n_swings','n_official_swings','eligible']],on=keys,suffixes=('','_original'),validate='many_to_one')
    if len(pairs)!=len(new):raise AssertionError('Changed player population')
    for name in ('n_swings','n_official_swings','eligible'):
        np.testing.assert_array_equal(pairs[name],pairs[name+'_original'])
    if any(re.match(r'^[xy]_relative_intercept_(raw|calibrated)_',name) for name in data.pq.read_schema(out/'swings.parquet').names):
        raise AssertionError('Superseded calibrated columns remain')


def run(out):
    from .verification import verify,protected_state
    out=Path(out).resolve()
    if {p.name for p in out.iterdir()}!=o.FILES:raise ValueError('The four preserved benchmark outputs are required')
    protected=protected_state()
    parameters={p:data.sha(p) for p in data.PARAMETERS.rglob('*') if p.is_file()}
    all_tables=o.read_tables(out)
    originals={k:v for k,v in all_tables.items() if not superseded(k) and not k.startswith(PREFIX) and k not in ('paired_stored_features','paired_stored_whiffs')}
    swings=pd.read_parquet(out/'swings.parquet');smeta=o.metadata(out/'swings.parquet')
    p=o.unpack_swings(swings,smeta['frames'],'predictions')
    whiffs=o.unpack_swings(swings,smeta['frames'],'whiffs')
    player_export=pd.read_parquet(out/'players.parquet');pmeta=o.metadata(out/'players.parquet')
    original_export=player_export[~player_export.method.isin([*FEATURES.values(),'relative_intercept'])].reset_index(drop=True)
    original_players=o.unpack_players(original_export,pmeta['players'])
    print('Checking new feature formulas and joining the fixed swing population',flush=True)
    aligned,audit=source_features(p)
    for col in FEATURES.values():p[col]=aligned[col].to_numpy(float,na_value=np.nan)
    print('Fitting raw/calibrated X and timing comparisons (2025 calibration only)',flush=True)
    maps=calibrate(p)
    tables,new_players=evaluate(p,original_players)
    tables.update(whiff_scores(p,whiffs));tables={**originals,**tables}
    swings,columns=refresh_swings(swings,smeta,aligned,p)
    new_players=o.cast(new_players,pmeta['players']['types'])
    new_export,_=o.pack_players(new_players)
    new_export=new_export.reindex(columns=original_export.columns)
    players=pd.concat([original_export,new_export],ignore_index=True)
    long,schemas=o.encode_metrics(tables)
    updates={key:protected[key] for key in ('data/statcast_2024_2026.parquet','notebooks/scratch.ipynb')}
    feature_info=dict(features=FEATURES,protocol=PROTOCOL,maps=maps,columns=columns,audit=audit)
    smeta['stored_features']=feature_info;smeta['input_updates']=updates
    pmeta['metric_schemas']=schemas;pmeta['legacy_exclude_methods']=list(FEATURES.values())
    pmeta['input_updates']=updates
    pmeta['config'].pop('relative_features',None)
    pmeta['config']['stored_features']=FEATURES
    smeta['config']=pmeta['config']
    del p,whiffs,original_players,new_players,aligned,all_tables,player_export
    with tempfile.TemporaryDirectory(prefix='.stored-features-',dir=out.parent) as folder:
        staging=Path(folder).resolve()
        if staging.parent!=out.parent:raise ValueError('Invalid staging path')
        print('Verifying replacement outputs before publishing',flush=True)
        long.to_csv(staging/'metrics.csv',index=False)
        o.write_parquet(players,staging/'players.parquet',pmeta)
        o.write_parquet(swings,staging/'swings.parquet',smeta)
        decoded=o.read_tables(staging)
        for name,frame in originals.items():pd.testing.assert_frame_equal(decoded[name],frame,check_exact=True)
        pd.testing.assert_frame_equal(pd.read_parquet(staging/'players.parquet').iloc[:len(original_export)].reset_index(drop=True),original_export,check_exact=True)
        del players,swings,long,decoded,original_export
        evidence=verify(staging,require_report=False)
        write_report(staging/'report.md',tables,pmeta['config'],evidence,audit)
        if protected_state()!=protected:raise AssertionError('A source changed during evaluation')
        for path,digest in parameters.items():
            if data.sha(path)!=digest:raise AssertionError(f'A frozen artifact changed: {path}')
        for name in sorted(o.FILES):
            target=(out/name).resolve()
            if target.parent!=out:raise ValueError('Invalid output path')
            os.replace(staging/name,target)
            if os.name=='nt':subprocess.run(['icacls',str(target),'/inheritance:e'],check=True,stdout=subprocess.DEVNULL)
    print('Replaced superseded features in all four outputs; original methods preserved.',flush=True)
