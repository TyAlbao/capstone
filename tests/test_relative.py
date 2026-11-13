"""Direct features must retain their supplied units, masks and whiff values."""
import unittest
import numpy as np
import pandas as pd
from capstone import data, evaluation as e, outputs as o
from capstone.relative import METHOD, whiff_scores


class DirectRelativeTests(unittest.TestCase):
    def test_notebook_snapshot_does_not_relax_input_protection(self):
        from capstone.verification import check_protected
        original={'notebooks/scratch.ipynb':'old','data/source':'original'}
        current=dict(original,**{'notebooks/scratch.ipynb':'user-edited-before-run'})
        self.assertFalse(check_protected(current,original,'user-edited-before-run'))
        with self.assertRaises(AssertionError):check_protected(current,original,'different-run-start')
        with self.assertRaises(AssertionError):
            check_protected(dict(current,**{'data/source':'changed'}),original,'user-edited-before-run')

    def test_raw_values_and_missing_denominator_survive_whiff_routing(self):
        p = pd.DataFrame(dict(season=[2026]*4, batter=[1]*4, contact_type=['whiff']*4,
            group=['FB']*4, common_x=[True,True,True,False], common_y=[True,True,True,False],
            x_relative_intercept_raw=[-5.,0.,5.,8.], y_relative_intercept_raw=[-8.,0.,8.,12.],
            x_whiff_candidate_raw=[100.]*4, ball_in_per_ms=[2.]*4))
        rows = []
        for ct in ('whiff','all'):
            for group in ('ALL','FB'):
                r = dict(season=2026,batter=1,contact_type=ct,group=group,n_swings=4)
                for ax in data.AXES:
                    r.update({c:.25 for c in data.RATES[ax]})
                    r.update({c:v for c,v in zip(data.TAILS[ax],(-8.,8.))})
                rows.append(r)
        official = pd.DataFrame(rows)
        den = official[e.KEYS].assign(eligible=True,absolute_count_gap=0.,minimum_required=50,
                                     fallback_x_ev50=False,fallback_y_ev50=False)
        player,_,_ = e.aggregate_predictions(p,official,den,
            variants={ax:[(METHOD,'raw')] for ax in ('x','y')})
        for ax in ('x','y'):
            row = player[player.axis.eq(ax)&player.contact_type.eq('whiff')&player.group.eq('ALL')].iloc[0]
            np.testing.assert_allclose([row[c+'_pred'] for c in data.RATES[ax]],[.25,.25,.25])
            self.assertEqual(row.local_n,4)
            self.assertEqual(row.known_n,3)
            self.assertEqual(row[data.TAILS[ax][0]+'_pred'],-5. if ax=='x' else -8.)
            self.assertEqual(row.protocol,'historical_leaky')
        self.assertEqual(o.protocol('y',METHOD),'historical_leaky')

    def test_whiff_competitors_use_same_relative_input_subset(self):
        from capstone import whiffs as w
        p = pd.DataFrame(dict(game_pk=[1,1,1],at_bat_number=[1,1,1],pitch_number=[1,2,3],
                              relative_intercept_x=[-5.,np.nan,5.],relative_intercept_y=[-8.,np.nan,8.]))
        d = p[o.PITCH_KEYS].assign(season=2026,pitch_group='FB',batter=1,pitcher=2)
        for ax,t in [('x',5.),('y',8.)]:
            d['sav_'+ax]=[-t,0,t];d['common_'+ax]=True
            d[w.CAT[ax]]=data.discover.label_of(ax,d['sav_'+ax])
            for method in w.methods(ax):
                d[f'pred_{ax}_{method}']=[-t,0,t]
                d[f'category_{ax}_{method}']=d[w.CAT[ax]]
        result=whiff_scores(p,d)['relative_feature_whiffs']
        self.assertTrue(result.n.eq(2).all())
        self.assertTrue(result.n_total.eq(3).all())
        self.assertTrue(result.n_excluded.eq(1).all())
        self.assertTrue(result[result.method.eq(METHOD)].mae.eq(0).all())


if __name__=='__main__':unittest.main()
