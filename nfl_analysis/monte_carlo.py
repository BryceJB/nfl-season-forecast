"""Version 5: remaining-game probabilities and exact final-record distributions.

Uses the development-selected Version 4 model. Sixty-four resampled probability
fits each generate 4,000 complete seasons, for 256,000 total season paths.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import analyze as base
import matchups as m
import model_types as v4

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'version5_results';OUT.mkdir(exist_ok=True)
BOOTSTRAPS=64;DRAWS_PER_BOOTSTRAP=4000;SEED=20261007

def standings(g,teams):
    past=g[(g.season==2026)&(g.week<=4)]
    wins=pd.Series(0,index=teams,dtype=int);losses=wins.copy();ties=wins.copy()
    for r in past.itertuples():
        if r.home_score>r.away_score:wins[r.home_team]+=1;losses[r.away_team]+=1
        elif r.home_score<r.away_score:wins[r.away_team]+=1;losses[r.home_team]+=1
        else:ties[r.home_team]+=1;ties[r.away_team]+=1
    return wins,losses,ties

def main():
    g,b=base.load();pg=pd.concat([pd.read_csv(ROOT/f'data/checkpoint_game_features_{y}.csv') for y in range(2003,2027)],ignore_index=True)
    evidence4=json.loads((v4.OUT/'evidence.json').read_text());selected=evidence4['current_model']
    assert selected=='Core logistic','Monte Carlo must use the development-selected current model'
    family=v4.FAMILIES[selected];rng=np.random.default_rng(SEED)
    frames={y:m.build_frame(g,b,pg,y,4) for y in range(2003,2027)}
    cache={y:m.game_matrix(g,f,y,4,v4.CORE_SPEC) for y,f in frames.items()}
    q,x,_,feature_names=cache[2026];point_model=v4.fit(cache,2026,family);central=v4.probability(point_model,x)
    completed=g[(g.season==2026)&(g.week<=4)].game_id.unique();years=np.arange(2003,2026);probability_vectors=[]
    for k in range(BOOTSTRAPS):
        selected_years=rng.choice(years,len(years),replace=True);season_counts=pd.Series(selected_years).value_counts().to_dict()
        model=v4.fit(cache,2026,family,season_counts)
        selected_games=rng.choice(completed,len(completed),replace=True)
        game_weights=pd.Series(selected_games).value_counts().reindex(completed,fill_value=0).to_dict()
        frame=m.build_frame(g,b,pg,2026,4,bootstrap=game_weights)
        _,bx,_,_=m.game_matrix(g,frame,2026,4,v4.CORE_SPEC)
        probability_vectors.append(v4.probability(model,bx))
    probability_vectors=np.asarray(probability_vectors)
    games=q[['game_id','week','gameday','away_team','home_team']].copy()
    games['away_team_name']=games.away_team.map(base.NAMES);games['home_team_name']=games.home_team.map(base.NAMES)
    games['home_win_probability']=central;games['away_win_probability']=1-central
    games['home_win_probability_pct']=100*central;games['away_win_probability_pct']=100*(1-central)
    games['home_probability_p10_pct']=100*np.quantile(probability_vectors,.1,axis=0)
    games['home_probability_p90_pct']=100*np.quantile(probability_vectors,.9,axis=0)
    games['selected_model']=selected
    games.to_csv(OUT/'2026_remaining_game_probabilities.csv',index=False)
    teams=list(frames[2026].index);index={t:i for i,t in enumerate(teams)}
    current_wins,current_losses,current_ties=standings(g,teams)
    n=BOOTSTRAPS*DRAWS_PER_BOOTSTRAP;win_samples=np.empty((n,len(teams)),dtype=np.int8)
    for k,p in enumerate(probability_vectors):
        outcomes=rng.random((DRAWS_PER_BOOTSTRAP,len(q)))<p
        block=np.tile(current_wins.to_numpy(dtype=np.int8),(DRAWS_PER_BOOTSTRAP,1))
        for j,r in enumerate(q.itertuples()):
            block[:,index[r.home_team]]+=outcomes[:,j]
            block[:,index[r.away_team]]+=~outcomes[:,j]
        win_samples[k*DRAWS_PER_BOOTSTRAP:(k+1)*DRAWS_PER_BOOTSTRAP]=block
    assert np.all(win_samples.sum(axis=1)==272)
    rows=[];summary=[]
    point_expected=base.aggregate(q,central,frames[2026])
    for i,team in enumerate(teams):
        counts=np.bincount(win_samples[:,i],minlength=18);prob=counts/n
        cumulative=np.cumsum(prob);remaining=int((q.home_team.eq(team)|q.away_team.eq(team)).sum())
        possible=range(int(current_wins[team]),int(current_wins[team])+remaining+1)
        for w in possible:
            future_wins=w-int(current_wins[team]);loss=int(current_losses[team])+remaining-future_wins;tie=int(current_ties[team])
            record=f'{w}–{loss}' if tie==0 else f'{w}–{loss}–{tie}'
            rows.append({'team':team,'team_name':base.NAMES[team],'final_wins':w,'final_losses':loss,
                'final_ties':tie,'record':record,'simulations':int(counts[w]),'probability':prob[w],
                'probability_pct':100*prob[w],'cumulative_probability':cumulative[w]})
        mode=int(np.argmax(counts));p10=int(np.searchsorted(cumulative,.1));p90=int(np.searchsorted(cumulative,.9))
        future_losses=17-mode-int(current_ties[team])
        summary.append({'team':team,'team_name':base.NAMES[team],
            'current_record':f'{current_wins[team]}–{current_losses[team]}' if current_ties[team]==0 else f'{current_wins[team]}–{current_losses[team]}–{current_ties[team]}',
            'most_likely_record':f'{mode}–{future_losses}' if current_ties[team]==0 else f'{mode}–{future_losses}–{current_ties[team]}',
            'most_likely_record_probability':prob[mode],'most_likely_record_probability_pct':100*prob[mode],
            'point_model_expected_wins':point_expected[team],'simulation_mean_wins':win_samples[:,i].mean(),
            'wins_p10':p10,'wins_p90':p90,'probability_10_plus_wins':prob[10:].sum(),
            'probability_10_plus_wins_pct':100*prob[10:].sum()})
    dist=pd.DataFrame(rows);record_summary=pd.DataFrame(summary).sort_values('simulation_mean_wins',ascending=False)
    dist.to_csv(OUT/'2026_record_distribution.csv',index=False);record_summary.to_csv(OUT/'2026_record_summary.csv',index=False)
    matrix=dist.pivot(index=['team','team_name'],columns='record',values='probability_pct').fillna(0)
    matrix.to_csv(OUT/'2026_record_probability_matrix.csv')
    current=pd.read_csv(v4.OUT/'2026_team_forecast.csv').merge(record_summary,on=['team','team_name'],validate='one_to_one')
    current.to_csv(OUT/'2026_team_forecast.csv',index=False)
    simulation={'version':5,'selected_model':selected,'feature_names':feature_names,
        'season_simulations':n,'probability_bootstraps':BOOTSTRAPS,'draws_per_bootstrap':DRAWS_PER_BOOTSTRAP,
        'remaining_games':len(q),'completed_games':len(completed),'future_ties_simulated':False,
        'conditional_game_independence':'Game outcomes are conditionally independent within a probability fit; sharing the sampled fit induces parameter correlation.',
        'maximum_record_row_sum_error':float((dist.groupby('team').probability.sum()-1).abs().max()),
        'maximum_monte_carlo_se_percentage_points':float(50/np.sqrt(n)),
        'maximum_point_expected_win_change':float((record_summary.set_index('team').point_model_expected_wins-current.set_index('team').expected_final_wins).abs().max()),
        'seed':SEED}
    (OUT/'simulation_evidence.json').write_text(json.dumps(simulation,indent=2))
    summary4=pd.read_csv(v4.OUT/'model_family_comparison.csv');st=pd.read_csv(v4.OUT/'2026_special_teams_rankings.csv')
    evidence4['selected_by_checkpoint']={int(k):v for k,v in evidence4['selected_by_checkpoint'].items()}
    v4.make_report(current,st,summary4,evidence4,dist,games,simulation,OUT)
    print(record_summary[['team_name','most_likely_record','most_likely_record_probability_pct','simulation_mean_wins','wins_p10','wins_p90']].round(3).to_string(index=False),flush=True)
    print(json.dumps(simulation),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
