"""Validation for Version 4 rankings, model comparisons and report outputs."""
import json
from html.parser import HTMLParser
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import analyze as base
import matchups as m
import model_types as v4

class HTMLAudit(HTMLParser):
    def __init__(self):super().__init__();self.tables=0;self.images=0;self.headings=[]
    def handle_starttag(self,tag,attrs):
        self.tables+=tag=='table';self.images+=tag=='img'

def main():
    g,b=base.load();pg=pd.concat([pd.read_csv(base.ROOT/f'data/checkpoint_game_features_{y}.csv') for y in range(2003,2027)],ignore_index=True)
    rankings=pd.read_csv(v4.OUT/'2026_special_teams_rankings.csv')
    assert len(rankings)==32 and set(rankings.special_teams_rank)==set(range(1,33))
    assert rankings.games.eq(4).all() and rankings.team.nunique()==32
    assert np.isclose(rankings.net_special_teams_epa.sum(),0,atol=1e-10)
    assert rankings.bootstrap_p10.le(rankings.net_special_teams_epa_per_game).all()
    assert rankings.bootstrap_p90.ge(rankings.net_special_teams_epa_per_game).all()
    rerun=v4.special_teams_ranking(pg,np.random.default_rng(42)).sort_values('team').reset_index(drop=True)
    saved=rankings.sort_values('team').reset_index(drop=True)
    pd.testing.assert_frame_equal(saved,rerun,check_exact=False,rtol=1e-12,atol=1e-12)
    comparison=pd.read_csv(v4.OUT/'model_family_comparison.csv')
    forecasts=pd.read_csv(v4.OUT/'chronological_forecasts.csv')
    assert len(comparison)==4*len(v4.FAMILIES)
    assert len(forecasts)==4*len(v4.FAMILIES)*14*32
    assert np.isfinite(comparison.select_dtypes('number')).all().all()
    core=comparison[(comparison.checkpoint==4)&comparison.model.eq('Core logistic')].iloc[0]
    prior=pd.read_csv(m.OUT/'model_comparison.csv')
    prior=prior[(prior.checkpoint==4)&prior.model.eq('Baseline')].iloc[0]
    assert np.isclose(core.MAE,prior.MAE,atol=1e-10)
    assert np.isclose(core.Brier,prior.Brier,atol=1e-10)
    current=pd.read_csv(v4.OUT/'2026_team_forecast.csv')
    evidence=json.loads((v4.OUT/'evidence.json').read_text())
    assert len(current)==32 and current.games.eq(4).all()
    assert current.selected_model_type.nunique()==1
    assert current.selected_model_type.iloc[0]==evidence['current_model']==evidence['selected_by_checkpoint']['4']
    assert np.isclose(current.expected_final_wins.sum(),272)
    assert np.isclose(current.playoff_probability.sum(),14)
    assert np.isclose(current.division_probability.sum(),8)
    assert current.calibrated_low_80.le(current.expected_final_wins).all()
    assert current.calibrated_high_80.ge(current.expected_final_wins).all()
    # Feature construction remains antisymmetric under a neutral-site opponent swap.
    f=m.build_frame(g,b,pg,2026,4);neutral=g.copy();future=(neutral.season==2026)&(neutral.week>4)
    neutral.loc[future,'location']='Neutral';rev=neutral.copy()
    rev.loc[future,['home_team','away_team']]=neutral.loc[future,['away_team','home_team']].to_numpy()
    for spec in [v4.CORE_SPEC,v4.RICH_SPEC]:
        _,x,_,_=m.game_matrix(neutral,f,2026,4,spec);_,rx,_,_=m.game_matrix(rev,f,2026,4,spec)
        assert np.allclose(x,-rx)
    report=(v4.OUT/'NFL_2026_Analysis.html').read_text();audit=HTMLAudit();audit.feed(report)
    assert audit.tables==6 and audit.images==2
    for phrase in ['Version history and measured effect of each change','Complete analytical change ledger','Special-teams rankings','Model-family comparison']:
        assert phrase in report
    receipt={'special_teams_rank_reconciliation':'passed','model_family_row_reconciliation':'passed',
        'phase3_core_baseline_reproduction':'passed','fixture_swap_feature_symmetry':'passed',
        'league_and_interval_reconciliation':'passed','report_structure':'passed',
        'ranked_teams':32,'model_families':len(v4.FAMILIES),'historical_forecasts':len(forecasts)}
    (v4.OUT/'validation_audit.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
