"""Validation for Version 5 game probabilities and record distributions."""
import json
from html.parser import HTMLParser
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import analyze as base
import model_types as v4
import monte_carlo as mc

class HTMLAudit(HTMLParser):
    def __init__(self):super().__init__();self.tables=0;self.images=0
    def handle_starttag(self,tag,attrs):
        self.tables+=tag=='table';self.images+=tag=='img'

def main():
    g,_=base.load();games=pd.read_csv(mc.OUT/'2026_remaining_game_probabilities.csv')
    dist=pd.read_csv(mc.OUT/'2026_record_distribution.csv');summary=pd.read_csv(mc.OUT/'2026_record_summary.csv')
    current=pd.read_csv(mc.OUT/'2026_team_forecast.csv');evidence=json.loads((mc.OUT/'simulation_evidence.json').read_text())
    future=g[(g.season==2026)&(g.week>4)]
    assert len(games)==len(future)==208 and games.game_id.nunique()==208
    assert games.home_win_probability.between(0,1).all() and games.away_win_probability.between(0,1).all()
    assert np.allclose(games.home_win_probability+games.away_win_probability,1)
    assert games.selected_model.eq('Core logistic').all()
    assert games.home_probability_p10_pct.le(games.home_probability_p90_pct).all()
    assert len(dist)==32*14 and dist.team.nunique()==32
    assert np.allclose(dist.groupby('team').probability.sum(),1)
    assert dist.groupby('team').simulations.sum().eq(evidence['season_simulations']).all()
    assert (dist.final_wins+dist.final_losses+dist.final_ties).eq(17).all()
    assert dist.probability.between(0,1).all() and np.allclose(dist.probability_pct,100*dist.probability)
    assert len(summary)==len(current)==32 and summary.team.nunique()==32
    assert np.isclose(summary.simulation_mean_wins.sum(),272)
    assert np.isclose(summary.point_model_expected_wins.sum(),272)
    joined=summary[['team','point_model_expected_wins']].merge(current[['team','expected_final_wins']],on='team',validate='one_to_one')
    assert np.allclose(joined.point_model_expected_wins,joined.expected_final_wins)
    assert summary.wins_p10.le(summary.simulation_mean_wins).all()
    assert summary.wins_p90.ge(summary.simulation_mean_wins).all()
    for r in summary.itertuples():
        z=dist[dist.team.eq(r.team)];mode=z.loc[z.probability.idxmax()]
        assert mode.record==r.most_likely_record and np.isclose(mode.probability_pct,r.most_likely_record_probability_pct)
    assert evidence['season_simulations']==256000 and evidence['probability_bootstraps']==64
    assert evidence['remaining_games']==208 and evidence['future_ties_simulated'] is False
    assert evidence['maximum_record_row_sum_error']<1e-12
    assert evidence['maximum_point_expected_win_change']<1e-12
    report=(mc.OUT/'NFL_2026_Analysis.html').read_text();audit=HTMLAudit();audit.feed(report)
    assert audit.tables==9 and audit.images==3
    for phrase in ['Version 5','Monte Carlo final-record distributions','Probability of every final record','Every remaining-game probability','256,000 simulations']:
        assert phrase in report
    receipt={'remaining_game_probability_reconciliation':'passed','record_probability_reconciliation':'passed',
        'point_forecast_reproduction':'passed','league_win_total_reconciliation':'passed',
        'record_mode_reconciliation':'passed','report_structure':'passed','season_simulations':256000,
        'remaining_games':208,'record_probability_rows':len(dist),'ranked_teams':32}
    (mc.OUT/'validation_audit.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
