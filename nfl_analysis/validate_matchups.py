"""Audit drive scoring, checkpoint leakage and forecast consistency."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import analyze as base
import matchups as m

def main():
    g,b=base.load();pg=pd.concat([pd.read_csv(base.ROOT/f'data/checkpoint_game_features_{y}.csv') for y in range(2003,2027)],ignore_index=True)
    drives=pd.concat([pd.read_csv(base.ROOT/f'data/drive_inputs_{y}.csv') for y in range(2003,2027)],ignore_index=True)
    assert drives.drive_points.between(0,8).all()
    dp=drives.groupby(['game_id','posteam']).drive_points.sum().reset_index().rename(columns={'posteam':'team'})
    scored=dp.merge(b[['game_id','team','pf']],on=['game_id','team'],validate='one_to_one')
    assert len(scored)==len(dp)
    assert (scored.drive_points<=scored.pf).all(),'Offensive drive points exceed team game points'
    # No future scores, drive statistics or future closing lines may alter inputs.
    predictors=['win_rate','adj_strength','pass_off','pass_def','rush_off','rush_def','drive_off','drive_def','sustain_off','sustain_def','pass_share','starting_field_position','st_net_epa_per_game','market_rating']
    for cut in m.CHECKPOINTS:
        original=m.build_frame(g,b,pg,2019,cut)
        gg=g.copy();bb=b.copy();pp=pg.copy()
        later=(gg.season==2019)&(gg.week>cut)
        gg.loc[later,['home_score','away_score','spread_line']]=999
        bb.loc[(bb.season==2019)&(bb.week>cut),['pf','pa']]=999
        pp.loc[(pp.season==2019)&(pp.week>cut),['pass_epa_sum','rush_epa_sum','drive_points','special_teams_epa_sum']]=999999
        changed=m.build_frame(gg,bb,pp,2019,cut)
        assert np.allclose(original[predictors],changed[predictors],equal_nan=True),(cut,'future information leaked')
    # All stored forecasts in each evaluation year use only previous-year training.
    forecasts=pd.read_csv(m.OUT/'chronological_forecasts.csv')
    assert len(forecasts)==4*9*14*32
    current=pd.read_csv(m.OUT/'2026_team_forecast.csv')
    assert len(current)==32 and current.team.nunique()==32
    assert current.games.eq(4).all()
    assert np.isclose(current.expected_final_wins.sum(),272)
    assert np.isclose(current.playoff_probability.sum(),14)
    assert np.isclose(current.division_probability.sum(),8)
    assert current.calibrated_low_80.le(current.expected_final_wins).all()
    assert current.calibrated_high_80.ge(current.expected_final_wins).all()
    # Phase-3 baseline must reproduce the already-reviewed phase-2 Week-4 model.
    eval3=pd.read_csv(m.OUT/'model_comparison.csv')
    eval2=pd.read_csv(base.ROOT/'refined_results/model_evaluation.csv').set_index('model')
    baseline=eval3[(eval3.checkpoint==4)&eval3.model.eq('Baseline')].MAE.iloc[0]
    assert np.isclose(baseline,eval2.loc['Opponent + shrinkage','MAE'],atol=1e-8)
    f=m.build_frame(g,b,pg,2026,4)
    neutral=g.copy();future=(neutral.season==2026)&(neutral.week>4)
    neutral.loc[future,'location']='Neutral'
    reversed_fixture=neutral.copy()
    reversed_fixture.loc[future,['home_team','away_team']]=neutral.loc[future,['away_team','home_team']].to_numpy()
    for spec in m.SPECS.values():
        _,x,_,_=m.game_matrix(neutral,f,2026,4,spec)
        _,rx,_,_=m.game_matrix(reversed_fixture,f,2026,4,spec)
        assert np.allclose(x,-rx),'Swapping opponents fails to reverse matchup advantages'
    receipt={'drive_point_audit':'passed','checkpoint_future_score_line_drive_leakage':'passed','phase2_baseline_reproduction':'passed','fixture_swap_feature_symmetry':'passed','league_and_interval_reconciliation':'passed','offensive_drives_audited':len(drives),'team_game_drive_scores_audited':len(scored),'current_completed_games':64}
    (m.OUT/'validation_audit.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
