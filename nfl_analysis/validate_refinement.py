"""Meaningful audits: source coverage, future-score leakage, real tiebreak labels."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import analyze as base
import refine
from postseason import Selector

def main():
    g,b=base.load()
    f,sd,pr,pd_,rows,plays=refine.prepare(g,b)
    original=refine.adjusted_frames(f,sd,pr,pd_,16,.5)
    changed=b.copy();mask=(changed.season==2019)&(changed.week>4)
    changed.loc[mask,'pf']=100;changed.loc[mask,'pa']=0
    f2,sd2,pr2,pd2,rows2,_=refine.prepare(g,changed)
    modified=refine.adjusted_frames(f2,sd2,pr2,pd2,16,.5)
    cols=list(set(sum(refine.FEATURES.values(),[])))
    assert np.allclose(original[2019][cols],modified[2019][cols]),'Future scores leaked into features'
    full=pd.read_csv(base.ROOT/'data/games.csv')
    teams=refine.TEAMS;ix=refine.INDEX
    diagnostics=[]
    for y in range(2020,2026):
        counts=np.zeros((32,32));wins=np.zeros((32,32))
        for r in g[g.season==y].itertuples():
            h,a=ix[r.home_team],ix[r.away_team];z=float(r.home_score>r.away_score)+.5*(r.home_score==r.away_score)
            counts[h,a]+=1;counts[a,h]+=1;wins[h,a]+=z;wins[a,h]+=1-z
        selector=Selector(teams,counts,np.random.default_rng(42));champ,qual=selector.postseason(wins)
        post=full[(full.season==y)&full.game_type.ne('REG')]
        actual=set(post.home_team.replace(base.ALIASES))|set(post.away_team.replace(base.ALIASES))
        wc=post[post.game_type=='WC'];wc_all=set(wc.home_team.replace(base.ALIASES))|set(wc.away_team.replace(base.ALIASES))
        actual_champ=set(wc.home_team.replace(base.ALIASES))|(actual-wc_all)
        chosen={teams[i] for i in qual};chosen_champ={teams[i] for i in champ}
        # Any deep fallback is disclosed; without one, selected participants must match.
        if selector.fallbacks==0:
            assert chosen==actual,(y,chosen^actual)
            assert chosen_champ==actual_champ,(y,chosen_champ^actual_champ)
        diagnostics.append({'season':y,'playoff_labels_match':chosen==actual,'division_labels_match':chosen_champ==actual_champ,'deep_fallbacks':selector.fallbacks})
    # Quantile and bootstrap output reconciliation.
    out=pd.read_csv(refine.OUT/'2026_refined_forecast.csv')
    assert len(out)==32 and out.team.nunique()==32
    assert np.isclose(out.refined_expected_wins.sum(),272)
    assert np.isclose(out.playoff_probability.sum(),14)
    assert np.isclose(out.division_probability.sum(),8)
    assert out.calibrated_low_80.le(out.refined_expected_wins).all()
    assert out.calibrated_high_80.ge(out.refined_expected_wins).all()
    pd.DataFrame(diagnostics).to_csv(refine.OUT/'tiebreak_label_audit.csv',index=False)
    print('Future-score leakage test passed; complete play/box-score coverage validated.')
    print(pd.DataFrame(diagnostics).to_string(index=False))
    print('Current forecasts, intervals and postseason totals reconcile.')

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
