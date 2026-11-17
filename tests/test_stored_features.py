"""Correct source identity, units, development-only fitting, and preservation."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from capstone import stored_features as s, data, evaluation as e, outputs as o
from capstone.verification import check_input_updates


class StoredFeatureTests(unittest.TestCase):
    def test_source_formula_uses_pooled_ev50_means_and_exact_pitch_join(self):
        d=pd.DataFrame(dict(game_pk=[1,1,2,2,3],at_bat_number=[1]*5,pitch_number=[1,2,1,2,1],
            batter=[10]*5,game_year=[2024,2024,2026,2026,2025],game_type=['R']*5,
            description=['hit_into_play']*4+['foul'],launch_speed=[10.,20.,40.,60.,np.nan],
            vy0=[-100.]*5,ay=[30.]*5))
        d[s.r.X]=[1.,2.,8.,12.,4.];d[s.r.Y]=[5.,6.,20.,40.,10.]
        d['relative_intercept_x']=d[s.r.X]-10.
        d['relative_intercept_y']=d[s.r.Y]-30.
        d['estimated_timing_ms']=d.relative_intercept_y/(12*np.sqrt(d.vy0**2-2*d.ay*(50-17/12)))*1000
        keys=d.iloc[[4,0,2]][o.PITCH_KEYS+['batter']].reset_index(drop=True)
        with patch.object(pd,'read_parquet',return_value=d):aligned,audit=s.source_features(keys)
        np.testing.assert_array_equal(aligned.relative_intercept_x,[-6.,-9.,-2.])
        self.assertEqual(audit['ev50_contacts'],2)
        bad=d.copy();bad.estimated_timing_ms=bad.relative_intercept_y
        with patch.object(pd,'read_parquet',return_value=bad),self.assertRaises(AssertionError):s.source_features(keys)

    def test_calibration_never_fits_holdouts_or_reads_relative_y(self):
        rows=[]
        for year in (2024,2025,2026):
            for ct in ('in_play','foul','whiff'):
                for value in (-10.,0.,10.,np.nan,999.):
                    rows.append(dict(season=year,contact_type=ct,relative_intercept_x=value,
                        estimated_timing_ms=value,common_x=value!=999.,common_y=value!=999.))
        p=pd.DataFrame(rows).astype({'relative_intercept_x':'Float64','estimated_timing_ms':'Float64'})
        hist=pd.DataFrame([dict(season=2025,axis=a,bin=b,n=10) for a in ('x','y') for b in (-20,-8,0,8,20)])
        rates={(a,ct):dict(lo=.2,mid=.6,hi=.2) for a in ('x','y') for ct in ('in_play','foul','whiff')}
        with patch.object(data,'development_histograms',return_value=hist),patch.object(s.r,'target_rates',return_value=rates):
            maps=s.calibrate(p)
            changed=p.copy()
            changed.loc[changed.season.ne(2025),list(s.FEATURES.values())]*=1000
            self.assertEqual(maps,s.calibrate(changed))
        self.assertEqual(len(maps),6)
        self.assertTrue(all(m['fit_season']==2025 and m['n_fit_finite']==3 for m in maps.values()))
        np.testing.assert_allclose(p.y_estimated_timing_ms_raw,p.estimated_timing_ms.to_numpy(float,na_value=np.nan),equal_nan=True)
        self.assertTrue(p.y_estimated_timing_ms_calibrated.isna().equals(p.estimated_timing_ms.isna()))

    def test_direct_whiffs_are_not_replaced_with_author_whiff_formula(self):
        p=pd.DataFrame(dict(season=[2026]*4,batter=[1]*4,contact_type=['whiff']*4,group=['FB']*4,
            common_x=[True,True,True,False],x_relative_intercept_x_raw=[-5.,0.,5.,8.],x_whiff_candidate_raw=[100.]*4))
        records=[]
        for ct in ('all','whiff'):
            for group in ('ALL','FB'):
                row=dict(season=2026,batter=1,contact_type=ct,group=group,n_swings=4)
                for ax in data.AXES:
                    row.update({c:.25 for c in data.RATES[ax]});row.update({c:v for c,v in zip(data.TAILS[ax],(-8.,8.))})
                records.append(row)
        official=pd.DataFrame(records)
        den=official[e.KEYS].assign(eligible=True,absolute_count_gap=0.,minimum_required=50,fallback_x_ev50=0.,fallback_y_ev50=0.)
        players,_,_=e.aggregate_predictions(p,official,den,{'x':[('relative_intercept_x','raw')]},s.FEATURES.values())
        row=players[players.contact_type.eq('whiff')&players.group.eq('ALL')].iloc[0]
        np.testing.assert_allclose([row[c+'_pred'] for c in data.RATES['x']],[.25,.25,.25])
        self.assertEqual(row.known_n,3);self.assertEqual(row.local_n,4)

    def test_replacement_retains_legacy_inputs_and_original_methods(self):
        original=pd.DataFrame({'relative_intercept_x':[1.,2.],'relative_intercept_y':[3.,4.],
            'x_existing_raw_historical_leaky__value':[8.,9.],
            'y_relative_intercept_calibrated_historical_leaky__value':[99.,99.]})
        meta={'frames':{'predictions':{'columns':{k:k for k in ('relative_intercept_x','relative_intercept_y')}}}}
        aligned=pd.DataFrame({'relative_intercept_x':[10.,20.],'relative_intercept_y':[30.,40.],'estimated_timing_ms':[5.,6.]})
        p=aligned.copy()
        for a,m in s.FEATURES.items():p[f'{a}_{m}_calibrated']=[0.,1.]
        out,columns=s.refresh_swings(original,meta,aligned,p)
        np.testing.assert_array_equal(out.legacy_relative_intercept_y,[3.,4.])
        np.testing.assert_array_equal(out.estimated_timing_ms,[5.,6.])
        self.assertNotIn('y_relative_intercept_calibrated_historical_leaky__value',out)
        self.assertIn('x_existing_raw_historical_leaky__value',out)
        self.assertEqual(len(columns),4)
        self.assertFalse(s.superseded('relative_tendencies'));self.assertFalse(s.superseded('paired_relative_accuracy'))
        self.assertTrue(s.superseded('relative_calibrated_overall'))

    def test_only_declared_source_updates_are_accepted(self):
        frozen={'data/statcast_2024_2026.parquet':'old','notebooks/scratch.ipynb':'old','other':'same'}
        current={**frozen,'data/statcast_2024_2026.parquet':'new','notebooks/scratch.ipynb':'new'}
        updates={k:current[k] for k in current if k!='other'}
        check_input_updates(current,frozen,updates)
        with self.assertRaises(AssertionError):check_input_updates({**current,'other':'changed'},frozen,updates)
        with self.assertRaises(AssertionError):check_input_updates(current,frozen,{**updates,'other':'same'})


if __name__=='__main__':unittest.main()
