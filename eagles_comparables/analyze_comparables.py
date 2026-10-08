"""Outcome-blind Week-4 matching for Philadelphia, using the frozen V5 inputs."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'nfl_analysis'
WEIGHTS={'point_margin':.10,'adj_strength':.10,'off_yards_per_play':.10,
 'def_yards_per_play':.10,'off_pass_epa':.10,'def_pass_epa':.10,
 'net_rush_epa':.10,'turnover_margin':.05,'net_sack_rate':.05,
 'drive_margin':.10,'st_net_epa_per_game':.05,'prior_margin':.05}

def rank(f,z,target,mask,weights):
    w=pd.Series(weights);w=w/w.sum()
    d=np.sqrt(((z.loc[mask,w.index]-z.loc[target,w.index])**2*w).sum(axis=1))
    out=f.loc[mask].copy();out['distance']=d
    return out.sort_values(['distance','season','team'])

def summarize(label,z):
    x=z.equivalent_17.to_numpy()
    return {'cohort':label,'n':len(z),'seasons':int(z.season.nunique()),
      'mean_17':float(x.mean()),'median_17':float(np.median(x)),
      'p10_17':float(np.quantile(x,.1)),'p90_17':float(np.quantile(x,.9)),
      'under_7':float(np.mean(x<7)),'seven_to_under_10':float(np.mean((x>=7)&(x<10))),
      'ten_plus':float(np.mean(x>=10)),'postseason_rate':float(z.postseason.mean())}

def main():
    f=pd.read_csv(DATA/'matchup_results/checkpoint_team_snapshots.csv')
    f=f[f.checkpoint.eq(4)].reset_index(drop=True)
    f['drive_margin']=f.points_per_drive-f.points_allowed_per_drive
    g=pd.read_csv(DATA/'data/games.csv');alias={'OAK':'LV','SD':'LAC','STL':'LA'}
    for c in ['home_team','away_team']:g[c]=g[c].replace(alias)
    rows=[]
    for r in g[g.game_type.eq('REG')&g.home_score.notna()].itertuples():
        for team,pf,pa in [(r.home_team,r.home_score,r.away_score),(r.away_team,r.away_score,r.home_score)]:
            rows.append({'season':r.season,'team':team,'week':r.week,'w':int(pf>pa),'l':int(pf<pa),'t':int(pf==pa)})
    rows=pd.DataFrame(rows)
    early=rows[rows.week<=4].groupby(['season','team']).agg(early_w=('w','sum'),early_l=('l','sum'),early_t=('t','sum'))
    end=rows.groupby(['season','team']).agg(final_w=('w','sum'),final_l=('l','sum'),final_t=('t','sum'))
    f=f.merge(early,on=['season','team'],validate='one_to_one').merge(end,on=['season','team'],validate='one_to_one')
    postseason={(r.season,t) for r in g[g.game_type.ne('REG')].itertuples() for t in [r.home_team,r.away_team]}
    f['postseason']=[(r.season,r.team) in postseason for r in f.itertuples()]
    f['actual_final_record']=[f'{r.final_w}-{r.final_l}'+(f'-{r.final_t}' if r.final_t else '') for r in f.itertuples()]
    f['equivalent_17']=2+13*(f.final_w+.5*f.final_t-2)/(f.final_w+f.final_l+f.final_t-4)
    target=f.index[f.team.eq('PHI')&f.season.eq(2026)][0]
    cols=list(WEIGHTS)
    assert np.isclose(sum(WEIGHTS.values()),1)
    assert f[cols].notna().all().all()
    # Within-season Week-4 league standardization removes differences in scoring eras.
    z=f.groupby('season')[cols].transform(lambda q:(q-q.mean())/q.std(ddof=0))
    mask=f.season.lt(2026)&f.early_w.eq(2)&f.early_l.eq(2)&f.early_t.eq(0)&f.games.eq(4)
    ranked=rank(f,z,target,mask,WEIGHTS)
    ranked['similarity_rank']=np.arange(1,len(ranked)+1)
    ranked.to_csv(ROOT/'ranked_historical_teams.csv',index=False)
    summaries=[summarize(f'Closest {n}',ranked.head(n)) for n in [10,20,30]]
    summaries.append(summarize('All historical 2-2 teams',ranked))
    variants={
      'Recent era 2011 onward':rank(f,z,target,mask&f.season.ge(2011),WEIGHTS).head(20),
      'Without special teams':rank(f,z,target,mask,{k:v for k,v in WEIGHTS.items() if k!='st_net_epa_per_game'}).head(20),
      'Core strength only':rank(f,z,target,mask,{'adj_strength':1}).head(20)}
    for name,v in variants.items():summaries.append(summarize(name,v))
    histall=f.season.lt(2026)&f.games.eq(4)
    allrank=rank(f,z,target,histall,WEIGHTS).head(20)
    # Normalize the all-record sensitivity from its actual starting wins.
    allrank['equivalent_17']=2+13*(allrank.final_w+.5*allrank.final_t-allrank.wins)/(allrank.final_w+allrank.final_l+allrank.final_t-4)
    summaries.append(summarize('All starting records closest 20',allrank))
    pd.DataFrame(summaries).to_csv(ROOT/'cohort_summary.csv',index=False)
    ranked.head(20).to_csv(ROOT/'closest_20.csv',index=False)
    current=f.loc[target];league=f[f.season.eq(2026)]
    metrics=[]
    for c in cols+['pf_per_game','pa_per_game','off_yards_per_game','def_yards_per_game']:
        lower=c in ['def_yards_per_play','def_pass_epa','pa_per_game','def_yards_per_game']
        metrics.append({'metric':c,'eagles':float(current[c]),'league_average':float(league[c].mean()),
           'closest20_mean':float(ranked.head(20)[c].mean()),
           'rank':int(league[c].rank(method='min',ascending=lower).loc[target])})
    pd.DataFrame(metrics).to_csv(ROOT/'metric_comparison.csv',index=False)
    # Nearest teams are selected without final outcomes; perturbing them cannot change order.
    perturbed=f.copy();perturbed['equivalent_17']=999;perturbed['final_w']=99
    assert rank(perturbed,z,target,mask,WEIGHTS).index.equals(ranked.index)
    rng=np.random.default_rng(42);near=ranked.head(20);ys=near.season.unique();boot=[]
    season_values={y:near[near.season.eq(y)].equivalent_17.to_numpy() for y in ys}
    for _ in range(10000):
        pick=rng.choice(ys,len(ys),replace=True)
        vals=np.concatenate([season_values[y] for y in pick])
        boot.append(vals.mean())
    rec=pd.read_csv(DATA/'version5_results/2026_record_distribution.csv').query("team=='PHI'")
    forecast=pd.read_csv(DATA/'version5_results/2026_record_summary.csv').query("team=='PHI'").iloc[0].to_dict()
    forecast.update({'under_7':float(rec[rec.final_wins<7].probability.sum()),
       'seven_to_under_10':float(rec[rec.final_wins.between(7,9)].probability.sum()),
       'ten_plus':float(rec[rec.final_wins>=10].probability.sum())})
    samefranchise=ranked[ranked.team.eq('PHI')]
    samefranchise.to_csv(ROOT/'previous_eagles_2_2.csv',index=False)
    evidence={'cutoff':'2026 Week 4','source_snapshot':'Version 5 as of 2026-10-07',
      'historical_seasons':[2003,2025],'eligible_team_seasons':len(ranked),
      'weights':WEIGHTS,'primary_k':20,'closest20_season_cluster_mean_CI95':np.quantile(boot,[.025,.975]).tolist(),
      'forecast':forecast,'rank_selection_outcome_perturbation':'passed',
      'eagles_2024_similarity_rank':int(ranked[(ranked.team=='PHI')&(ranked.season==2024)].similarity_rank.iloc[0]),
      'source_sha256':hashlib.sha256((DATA/'matchup_results/checkpoint_team_snapshots.csv').read_bytes()).hexdigest()}
    (ROOT/'evidence.json').write_text(json.dumps(evidence,indent=2))
    print(ranked.head(20)[['similarity_rank','season','team','distance','point_margin','off_yards_per_play','def_yards_per_play','actual_final_record','equivalent_17','postseason']].round(3).to_string(index=False))
    print(pd.DataFrame(summaries).round(3).to_string(index=False))
    print(samefranchise[['season','similarity_rank','actual_final_record','point_margin','off_yards_per_play','def_yards_per_play']].to_string(index=False))
    print(json.dumps(evidence,indent=2))

if __name__=='__main__':main()
