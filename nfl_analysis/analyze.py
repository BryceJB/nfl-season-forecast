"""NFL Week-4 team analysis. Run with Python, pandas, numpy, scipy, sklearn, matplotlib.

No future scores, future box scores, betting lines or future player availability
enter any snapshot. Model hyperparameters are fixed before backtesting.
"""
from pathlib import Path
import json, html, shutil, zipfile, argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
WEEK, YEAR, SEED = 4, 2026, 42
DIVISIONS = {
 'AFC East':['BUF','MIA','NE','NYJ'], 'AFC North':['BAL','CIN','CLE','PIT'],
 'AFC South':['HOU','IND','JAX','TEN'], 'AFC West':['DEN','KC','LAC','LV'],
 'NFC East':['DAL','NYG','PHI','WAS'], 'NFC North':['CHI','DET','GB','MIN'],
 'NFC South':['ATL','CAR','NO','TB'], 'NFC West':['ARI','LA','SF','SEA']}
TEAM_DIV = {t:d for d,ts in DIVISIONS.items() for t in ts}
ALIASES = {'OAK':'LV','SD':'LAC','STL':'LA'}
NAMES = {'ARI':'Cardinals','ATL':'Falcons','BAL':'Ravens','BUF':'Bills','CAR':'Panthers',
 'CHI':'Bears','CIN':'Bengals','CLE':'Browns','DAL':'Cowboys','DEN':'Broncos','DET':'Lions',
 'GB':'Packers','HOU':'Texans','IND':'Colts','JAX':'Jaguars','KC':'Chiefs','LA':'Rams',
 'LAC':'Chargers','LV':'Raiders','MIA':'Dolphins','MIN':'Vikings','NE':'Patriots',
 'NO':'Saints','NYG':'Giants','NYJ':'Jets','PHI':'Eagles','PIT':'Steelers','SEA':'Seahawks',
 'SF':'49ers','TB':'Buccaneers','TEN':'Titans','WAS':'Commanders'}
FEATURES = {
 'Record only':['win_rate'],
 'Scoring + history':['win_rate','point_margin','prior_margin','opponent_margin'],
 'Full efficiency':['win_rate','point_margin','prior_margin','opponent_margin',
                    'net_yards_per_play','net_pass_epa','net_rush_epa','turnover_margin',
                    'net_sack_rate']}

def load():
    g=pd.read_csv(ROOT/'data/games.csv')
    g=g[(g.game_type=='REG') & g.season.between(2003,YEAR)].copy()
    # Existing published results after the analysis timestamp are forbidden.
    assert not g[(g.season==YEAR)&g.home_score.notna()].gameday.gt('2026-10-07').any()
    for c in ['home_team','away_team']: g[c]=g[c].replace(ALIASES)
    assert not g.game_id.duplicated().any()
    s=pd.concat([pd.read_csv(ROOT/f'data/stats_team_week_{y}.csv') for y in range(2003,YEAR+1)],ignore_index=True)
    s=s[s.season_type=='REG'].copy()
    for c in ['team','opponent_team']: s[c]=s[c].replace(ALIASES)
    assert not s.duplicated(['game_id','team']).any()
    # box-score totals are joined to scores by original game ID, never by week alone.
    h=g[['game_id','season','week','home_team','away_team','home_score','away_score']].rename(columns={'home_team':'team','away_team':'opponent_team','home_score':'pf','away_score':'pa'})
    a=g[['game_id','season','week','home_team','away_team','home_score','away_score']].rename(columns={'away_team':'team','home_team':'opponent_team','away_score':'pf','home_score':'pa'})
    scores=pd.concat([h,a],ignore_index=True).dropna(subset=['pf','pa'])
    b=s.merge(scores[['game_id','team','pf','pa']],on=['game_id','team'],validate='one_to_one')
    # Incomplete box-score coverage must fail rather than silently change the sample.
    assert len(b)==len(scores), (len(b),len(scores))
    cols=['attempts','carries','sacks_suffered','sack_yards_lost','passing_yards',
          'rushing_yards','passing_epa','rushing_epa','passing_interceptions','fumbles_lost_total']
    assert not b[cols].isna().any().any()
    opp=b[['game_id','team']+cols].rename(columns={'team':'opponent_team',**{c:'opp_'+c for c in cols}})
    b=b.merge(opp,on=['game_id','opponent_team'],validate='one_to_one')
    b['win']=(b.pf>b.pa).astype(float)+0.5*(b.pf==b.pa)
    return g,b

def snapshot(g,b,y):
    p=b[(b.season==y)&(b.week<=WEEK)].copy()
    sums=p.groupby('team').sum(numeric_only=True)
    n=p.groupby('team').size()
    f=pd.DataFrame(index=sorted(TEAM_DIV))
    f['season']=y; f['games']=n; f['wins']=p.groupby('team').win.sum()
    f['win_rate']=f.wins/f.games
    f['pf_per_game']=sums.pf/n; f['pa_per_game']=sums.pa/n
    f['point_margin']=f.pf_per_game-f.pa_per_game
    f['off_yards_per_game']=(sums.passing_yards+sums.sack_yards_lost+sums.rushing_yards)/n
    f['def_yards_per_game']=(sums.opp_passing_yards+sums.opp_sack_yards_lost+sums.opp_rushing_yards)/n
    plays=sums.attempts+sums.sacks_suffered+sums.carries
    opp_plays=sums.opp_attempts+sums.opp_sacks_suffered+sums.opp_carries
    f['off_yards_per_play']=(sums.passing_yards+sums.sack_yards_lost+sums.rushing_yards)/plays
    f['def_yards_per_play']=(sums.opp_passing_yards+sums.opp_sack_yards_lost+sums.opp_rushing_yards)/opp_plays
    f['net_yards_per_play']=f.off_yards_per_play-f.def_yards_per_play
    f['off_pass_epa']=sums.passing_epa/(sums.attempts+sums.sacks_suffered)
    f['def_pass_epa']=sums.opp_passing_epa/(sums.opp_attempts+sums.opp_sacks_suffered)
    f['net_pass_epa']=f.off_pass_epa-f.def_pass_epa
    f['net_rush_epa']=sums.rushing_epa/sums.carries-sums.opp_rushing_epa/sums.opp_carries
    f['turnover_margin']=(sums.opp_passing_interceptions+sums.opp_fumbles_lost_total-sums.passing_interceptions-sums.fumbles_lost_total)/n
    f['net_sack_rate']=sums.opp_sacks_suffered/(sums.opp_attempts+sums.opp_sacks_suffered)-sums.sacks_suffered/(sums.attempts+sums.sacks_suffered)
    prev=b[b.season==y-1].groupby('team').agg(pf=('pf','mean'),pa=('pa','mean'))
    f['prior_margin']=(prev.pf-prev.pa).reindex(f.index).fillna(0)
    p['opp_margin']=p.opponent_team.map(f.point_margin)
    f['opponent_margin']=p.groupby('team').opp_margin.mean()
    p['margin']=p.pf-p.pa
    f['mean_winning_margin']=p[p.margin>0].groupby('team').margin.mean()
    f['mean_losing_margin']=p[p.margin<0].groupby('team').margin.mean()
    close=p[p.margin.abs()<=7].groupby('team').agg(w=('win','sum'),n=('win','size'))
    f['close_game_wins']=close.w.reindex(f.index).fillna(0)
    f['close_game_games']=close.n.reindex(f.index).fillna(0)
    future=g[(g.season==y)&(g.week>WEEK)]
    f['remaining_games']=pd.concat([future.home_team,future.away_team]).value_counts().reindex(f.index)
    allseason=b[b.season==y].groupby('team').win.sum()
    f['final_win_equivalent_actual']=allseason.reindex(f.index) if y<YEAR else np.nan
    f['remaining_win_rate_actual']=(f.final_win_equivalent_actual-f.wins)/f.remaining_games
    f['team']=f.index
    assert len(f)==32 and not f[list(set(sum(FEATURES.values(),[])))].isna().any().any()
    return f

def design(g,f,y,cols):
    q=g[(g.season==y)&(g.week>WEEK)].copy()
    x=np.array([f.loc[r.home_team,cols].values.astype(float)-f.loc[r.away_team,cols].values.astype(float) for r in q.itertuples()])
    venue=np.where(q.location.eq('Neutral'),0.,1.)
    x=np.column_stack([x,venue])
    return q,x

def fit_model(g,frames,until,cols):
    xs=[]; ys=[]; weights=[]
    for y,f in frames.items():
        if y>=until: continue
        q,x=design(g,f,y,cols)
        assert q.home_score.notna().all()
        outcome=np.sign(q.home_score.to_numpy()-q.away_score.to_numpy())
        decisive=outcome!=0
        # Reverse orientation for exact symmetry and a zero neutral-site intercept.
        xs.extend([x[decisive],-x[decisive]])
        ys.extend([(outcome[decisive]>0).astype(int),(outcome[decisive]<0).astype(int)])
        weights.extend([np.ones(decisive.sum()),np.ones(decisive.sum())])
        # Treat ties as half a win for both teams.
        if (~decisive).any():
            xt=x[~decisive]
            xs.extend([xt,xt,-xt,-xt]); ys.extend([np.zeros(len(xt)),np.ones(len(xt)),np.zeros(len(xt)),np.ones(len(xt))]); weights.extend([np.full(len(xt),.5)]*4)
    model=make_pipeline(StandardScaler(with_mean=False),LogisticRegression(C=.1,fit_intercept=False,max_iter=2000))
    model.fit(np.concatenate(xs),np.concatenate(ys),logisticregression__sample_weight=np.concatenate(weights))
    return model

def aggregate(q,p,f):
    v=f.wins.copy()
    for r,prob in zip(q.itertuples(),p):
        v[r.home_team]+=prob; v[r.away_team]+=1-prob
    return v

def backtest(g,frames):
    rows=[]; game_rows=[]
    for y in range(2015,YEAR):
        f=frames[y]
        for name,cols in FEATURES.items():
            model=fit_model(g,frames,y,cols)
            q,x=design(g,f,y,cols); p=model.predict_proba(x)[:,1]
            pred=aggregate(q,p,f)
            for t in f.index: rows.append({'season':y,'team':t,'model':name,'predicted':pred[t],'actual':f.loc[t,'final_win_equivalent_actual']})
            decisive=q.home_score!=q.away_score
            truth=(q.loc[decisive,'home_score']>q.loc[decisive,'away_score']).astype(int)
            game_rows.append({'season':y,'model':name,'game_log_loss':log_loss(truth,p[decisive]),'brier':brier_score_loss(truth,p[decisive]),'games':int(decisive.sum())})
        for t in f.index:
            rows.append({'season':y,'team':t,'model':'Win-rate extrapolation','predicted':f.loc[t,'wins']+f.loc[t,'remaining_games']*f.loc[t,'win_rate'],'actual':f.loc[t,'final_win_equivalent_actual']})
    bt=pd.DataFrame(rows); bt['absolute_error']=(bt.predicted-bt.actual).abs(); bt['squared_error']=(bt.predicted-bt.actual)**2
    summary=bt.groupby('model').agg(MAE=('absolute_error','mean'),RMSE=('squared_error',lambda v:np.sqrt(v.mean())),teams=('team','size'))
    gm=pd.DataFrame(game_rows)
    for name in FEATURES:
        z=gm[gm.model==name]; summary.loc[name,'game_log_loss']=np.average(z.game_log_loss,weights=z.games); summary.loc[name,'game_brier']=np.average(z.brier,weights=z.games)
    # Paired season-block bootstrap keeps each year's 32 dependent teams together.
    yearly=bt.groupby(['season','model']).absolute_error.mean().unstack()
    diff=yearly['Record only']-yearly['Full efficiency']
    rng=np.random.default_rng(SEED)
    boot=np.mean(rng.choice(diff.to_numpy(),size=(10000,len(diff)),replace=True),axis=1)
    ci=np.quantile(boot,[.025,.975])
    bt.to_csv(OUT/'historical_backtest.csv',index=False)
    summary.to_csv(OUT/'model_comparison.csv')
    gm.to_csv(OUT/'game_backtest.csv',index=False)
    return summary,{'full_vs_record_MAE_improvement':float(diff.mean()),'season_bootstrap_95_CI':ci.tolist(),'held_out_seasons':[2015,2025],'team_seasons':352}

def correlations(frames):
    d=pd.concat([f for y,f in frames.items() if y<YEAR],ignore_index=True)
    metrics=['win_rate','point_margin','net_yards_per_play','off_yards_per_play','def_yards_per_play','off_yards_per_game','def_yards_per_game','net_pass_epa','net_rush_epa','turnover_margin','net_sack_rate','prior_margin']
    # Normalize within season to reduce scoring-era effects.
    for c in metrics:
        d[c]=d.groupby('season')[c].transform(lambda s:(s-s.mean())/s.std())
    groups=[v for _,v in d.groupby('season')]
    rng=np.random.default_rng(SEED); indices=rng.integers(0,len(groups),size=(1000,len(groups)))
    vals=np.array([pd.concat([groups[i] for i in ix],ignore_index=True)[metrics+['remaining_win_rate_actual']].corr(method='spearman').iloc[:-1,-1].to_numpy() for ix in indices])
    corr=d[metrics+['remaining_win_rate_actual']].corr(method='spearman').iloc[:-1,-1]
    r=pd.DataFrame({'metric':metrics,'spearman_rho':corr.values,'ci_low':np.quantile(vals,.025,axis=0),'ci_high':np.quantile(vals,.975,axis=0)})
    r.to_csv(OUT/'historical_metric_relationships.csv',index=False)
    return r

def simulate(g,q,p,f,count=30000):
    """Approximate postseason odds: no ties; simplified tiebreaks clearly disclosed."""
    teams=list(f.index); ix={t:i for i,t in enumerate(teams)}
    rng=np.random.default_rng(SEED)
    wins=np.tile(f.wins.to_numpy(),(count,1))
    divwins=np.zeros_like(wins); confwins=np.zeros_like(wins)
    past=g[(g.season==YEAR)&(g.week<=WEEK)&g.home_score.notna()]
    for r in past.itertuples():
        h,a=ix[r.home_team],ix[r.away_team]; z=float(r.home_score>r.away_score)+.5*(r.home_score==r.away_score)
        if TEAM_DIV[r.home_team]==TEAM_DIV[r.away_team]:divwins[:,h]+=z;divwins[:,a]+=1-z
        if TEAM_DIV[r.home_team][:3]==TEAM_DIV[r.away_team][:3]:confwins[:,h]+=z;confwins[:,a]+=1-z
    for r,prob in zip(q.itertuples(),p):
        z=(rng.random(count)<prob).astype(float);h,a=ix[r.home_team],ix[r.away_team]
        wins[:,h]+=z;wins[:,a]+=1-z
        if TEAM_DIV[r.home_team]==TEAM_DIV[r.away_team]:divwins[:,h]+=z;divwins[:,a]+=1-z
        if TEAM_DIV[r.home_team][:3]==TEAM_DIV[r.away_team][:3]:confwins[:,h]+=z;confwins[:,a]+=1-z
    # Division ranking: overall wins, division wins, conference wins, random lot.
    # Wild-card ranking: overall wins, conference wins, random lot.
    noise=rng.random(wins.shape)*.0001
    divscore=wins+divwins*.01+confwins*.0001+noise*.001
    wcscore=wins+confwins*.001+noise
    champions=np.zeros_like(wins,dtype=bool);playoffs=np.zeros_like(champions)
    for div,ts in DIVISIONS.items():
        cols=[ix[t] for t in ts]; chosen=np.array(cols)[np.argmax(divscore[:,cols],axis=1)]
        champions[np.arange(count),chosen]=True
    playoffs|=champions
    for conf in ['AFC','NFC']:
        cols=[ix[t] for t in teams if TEAM_DIV[t].startswith(conf)]
        scores=wcscore[:,cols].copy();scores[champions[:,cols]]=-100
        sel=np.array(cols)[np.argsort(scores,axis=1)[:,-3:]]
        playoffs[np.arange(count)[:,None],sel]=True
    assert np.all(champions.sum(axis=1)==8) and np.all(playoffs.sum(axis=1)==14)
    assert np.allclose(wins.sum(axis=1),272)
    result=pd.DataFrame(index=teams)
    result['wins_p10']=np.quantile(wins,.1,axis=0);result['wins_p90']=np.quantile(wins,.9,axis=0)
    result['approx_playoff_probability']=playoffs.mean(axis=0)
    result['approx_division_probability']=champions.mean(axis=0)
    return result

def make_report(f,summary,evidence,corr,coef):
    leaders=f.sort_values('forecast_win_equivalent',ascending=False)
    def table(df):return df.to_html(index=False,float_format=lambda v:f'{v:.2f}',escape=True,border=0)
    display=leaders[['team_name','division','record','forecast_win_equivalent','wins_p10','wins_p90','approx_playoff_probability','approx_division_probability','point_margin','net_yards_per_play','off_yards_per_game','def_yards_per_game','efficiency_vs_record_forecast']].copy()
    display.iloc[:,6:8]*=100
    display.columns=['Team','Division','Current record','Expected wins*','10th percentile','90th percentile','Playoffs % (approx.)','Division % (approx.)','Points margin/game','Net yards/play','Yards gained/game','Yards allowed/game','Extra projected wins vs record model']
    discrepancy=f.sort_values('efficiency_vs_record_forecast',ascending=False)
    full=float(summary.loc['Full efficiency','MAE']);record=float(summary.loc['Record only','MAE'])
    lo,hi=evidence['season_bootstrap_95_CI']
    confidence='The interval includes zero: this pilot does not establish a reliable improvement over the record-only model.' if lo<=0<=hi else 'The interval excludes zero in this retrospective sample; a prospectively frozen test remains necessary.'
    body=f'''<!doctype html><html><head><meta charset="utf-8"><title>NFL 2026 Team Forecast — Week 4</title><style>body{{font:16px/1.55 system-ui,sans-serif;color:#14263a;background:#f5f7fa;margin:0}}main{{max-width:1500px;margin:auto;padding:32px}}h1,h2{{color:#123453}}.card{{background:white;padding:24px;border-radius:12px;margin:20px 0;box-shadow:0 2px 12px #1232}}table{{border-collapse:collapse;width:100%;font-size:13px}}th{{text-align:left;background:#123453;color:white;position:sticky;top:0}}td,th{{padding:9px;border-bottom:1px solid #dae1e8}}tr:nth-child(even){{background:#f0f4f8}}.scroll{{overflow-x:auto}}.note{{color:#596675}}img{{width:100%;max-width:1100px}}code{{background:#eef1f5;padding:2px 4px}}</style></head><body><main><h1>NFL 2026: Teams beyond their records</h1><p>As of October 7, 2026, after Week 4. All 32 teams; 64 completed games. Historical data: 2003–2025. This is a first statistical forecast, not a final validated production model.</p>
    <section class="card"><h2>What the backtest says</h2><p>Expanding-window evaluation covers 2015–2025: each season is predicted using only earlier seasons and that season's first four weeks. The full efficiency model has a mean final-record error of <strong>{full:.2f} wins</strong>, compared with <strong>{record:.2f}</strong> for the schedule-aware record-only model. Average improvement: <strong>{record-full:.2f} wins</strong>; paired season-bootstrap 95% interval: <strong>{lo:.2f} to {hi:.2f}</strong>. {confidence}</p><div class="scroll">{table(summary.reset_index())}</div><p class="note">MAE and RMSE are in win equivalents; lower is better. Game log loss and Brier score assess remaining-game probabilities on decisive games. Plain win-rate extrapolation is included to separate the value of statistical modeling from the value of richer features.</p></section>
    <section class="card"><h2>Current forecasts</h2><div class="scroll">{table(display)}</div><p class="note">*Expected wins are fractional win equivalents. The simulations ignore future ties. The 10th–90th percentile range captures game-result randomness with fixed team strengths; it does not capture all parameter, injury or roster uncertainty. Playoff and division odds are approximate because the simulator uses simplified tiebreakers, and those odds have not been separately backtested or calibrated.</p></section>
    <section class="card"><h2>Where efficiency changes the outlook</h2><p>Positive differences indicate a better projection than the record-only model predicts; negative differences indicate a weaker projection. This measures model disagreement, not proven luck or a guaranteed rebound.</p>{table(pd.concat([discrepancy.head(5),discrepancy.tail(5)])[['team_name','record','point_margin','net_yards_per_play','efficiency_vs_record_forecast']])}</section>
    <section class="card"><h2>Historical statistical relationships</h2><p>Spearman correlations relate Week-4 metrics to <strong>remaining-season winning percentage</strong>, avoiding the mechanical correlation created by including already-earned wins in the target. Predictors are standardized within season. Intervals use 1,000 resamples of whole seasons, preserving within-season team dependence. These are exploratory associations; correlated features do not establish causal effects.</p>{table(corr)}</section>
    <section class="card"><h2>Method and definitions</h2><ul><li>Fixed Week-4 snapshot for every year; byes can mean fewer than four games. Totals are normalized per game, play, dropback or carry.</li><li>Net offensive yards = passing yards + rushing yards + signed sack yards lost. Yards per play uses pass attempts + sacks + rushing attempts. Opponent box scores provide yards and efficiency allowed.</li><li>Point margin = points scored minus points allowed, divided by games played. Average winning and losing margins and one-score-game records are in the CSV.</li><li>Net pass EPA = offensive passing EPA/dropback minus opponent passing EPA/dropback; net rushing EPA uses carries. EPA means expected points added and accounts for situation more than raw yardage does.</li><li>Turnover margin uses passing interceptions plus all lost fumbles. Net sack rate uses sacks per dropback on each side.</li><li>Past opponent strength = average Week-4 point margin of opponents already faced. Remaining schedule is modeled game by game using each opponent's snapshot and home/neutral venue.</li><li>Prior-season point margin gives an early-season prior. Relocations are normalized (OAK→LV, SD→LAC, STL→LA). The first historical year uses a neutral prior. The 2002 season is excluded because its source lacks eight Jacksonville team-game box scores.</li><li>All three models use regularized logistic regression (C=0.1, no intercept, standardized team-difference features, mirrored game orientation). Features and regularization are fixed, not selected on held-out seasons. This is not an XGBoost comparison.</li><li>Full-model features: {', '.join(FEATURES['Full efficiency'])}. Each remaining game is predicted from the fixed Week-4 snapshot; there are no recursive future-stat updates.</li><li>Final wins = wins already earned + sum of remaining-game win probabilities. Future schedule totals reconcile to 272 wins across the league.</li><li>30,000 joint season simulations, seed 42. Eight division winners plus three wild cards per conference. Division ties use overall wins, division wins, conference wins, random draw; wild cards use overall wins, conference wins, random draw. This omits official head-to-head, common-game, strength-of-victory and other tiebreak steps.</li><li>No betting lines, future quarterback names, final-season box-score totals, or future game scores enter predictors. Future schedule matchups and venue are permissible known inputs.</li></ul></section>
    <section class="card"><h2>Limitations and next analysis</h2><p>Only four weeks are observed. The pilot does not include current quarterback/injury adjustments, drive-level success rates, red-zone efficiency or garbage-time filtering. EPA is supplied by nflverse and historical metric revisions may differ from the precise values available at the original forecast date. Box-score EPA ratios are summaries, not play-level neutral-situation rates. Logistic coefficient magnitudes are not causal feature importance. Simulation intervals can be too narrow because strengths are held fixed. Next steps: bring in play-by-play success rates and explosive plays, test opponent adjustments, add timestamped injuries, and backtest postseason probabilities using official tiebreakers. Freeze this forecast before future 2026 results arrive.</p></section>
    <section class="card"><h2>Data and reproducibility</h2><p>Sources: <a href="https://github.com/nflverse/nfldata/blob/master/data/games.csv">nflverse schedules</a>; <a href="https://nflreadr.nflverse.com/reference/load_team_stats.html">nflverse team statistics</a>; <a href="https://nflreadr.nflverse.com/articles/nflverse_data_schedule.html">update schedule</a>. Public nflverse data attribution: nflverse contributors; see their source repositories for licenses and underlying source terms. Exact source URLs, download date and SHA-256 hashes are in data_manifest.json. Input CSV snapshots, code, tables and plots are included in the accompanying analysis archive.</p><p>To reproduce: unzip, install existing Python requirements (pandas, numpy, scipy, scikit-learn, matplotlib), then run <code>python analyze.py</code> from the extracted project. The saved run uses no network requests.</p></section></main></body></html>'''
    (OUT/'NFL_2026_Analysis.html').write_text(body)
    # Standalone report charts use inline images, so the report works without the archive.
    import base64
    images=''
    for filename in ['backtest_errors.png','record_vs_efficiency.png']:
        b64=base64.b64encode((OUT/filename).read_bytes()).decode()
        images+=f'<img src="data:image/png;base64,{b64}" alt="{filename}">'
    body=body.replace('<h2>Where efficiency changes the outlook</h2>','<h2>Where efficiency changes the outlook</h2>'+images)
    (OUT/'NFL_2026_Analysis.html').write_text(body)

def main():
    g,b=load();frames={y:snapshot(g,b,y) for y in range(2003,YEAR+1)}
    print('Validated 24 seasons of scores and weekly box scores.',flush=True)
    summary,evidence=backtest(g,frames)
    print(summary.round(4).to_string(),flush=True)
    corr=correlations(frames)
    f=frames[YEAR].copy();f['team_name']=[NAMES[t] for t in f.index];f['division']=[TEAM_DIV[t] for t in f.index]
    f['record']=[f'{int(f.loc[t,"wins"])}-{int(f.loc[t,"games"]-f.loc[t,"wins"])}' for t in f.index]
    probabilities={};models={}
    for name,cols in FEATURES.items():
        models[name]=fit_model(g,frames,YEAR,cols);q,x=design(g,f,YEAR,cols)
        probabilities[name]=models[name].predict_proba(x)[:,1]
    f['forecast_win_equivalent']=aggregate(q,probabilities['Full efficiency'],f)
    f['record_only_forecast']=aggregate(q,probabilities['Record only'],f)
    f['efficiency_vs_record_forecast']=f.forecast_win_equivalent-f.record_only_forecast
    f=f.join(simulate(g,q,probabilities['Full efficiency'],f))
    assert np.isclose(f.forecast_win_equivalent.sum(),272)
    assert np.isclose(f.approx_playoff_probability.sum(),14)
    assert np.isclose(f.approx_division_probability.sum(),8)
    assert np.all(f.forecast_win_equivalent>=f.wins) and np.all(f.forecast_win_equivalent<=f.wins+f.remaining_games)
    f.sort_values('forecast_win_equivalent',ascending=False).to_csv(OUT/'2026_team_forecast.csv',index=False)
    q=q[['game_id','week','gameday','home_team','away_team']].copy();q['home_win_probability']=probabilities['Full efficiency'];q.to_csv(OUT/'2026_remaining_games.csv',index=False)
    pd.concat(frames.values(),ignore_index=True).to_csv(OUT/'team_season_snapshots.csv',index=False)
    model=models['Full efficiency'];cols=FEATURES['Full efficiency']+['home_venue']
    coef=pd.DataFrame({'feature':cols,'standardized_log_odds_coefficient':model[-1].coef_[0]})
    coef.to_csv(OUT/'model_coefficients.csv',index=False)
    evidence.update({'as_of':'2026-10-07','cutoff_week':4,'completed_current_games':64,'current_teams':32,'simulation_runs':30000,'features':FEATURES,'seed':SEED})
    (OUT/'validation_summary.json').write_text(json.dumps(evidence,indent=2))
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10,4));z=summary.sort_values('MAE');ax.barh(z.index,z.MAE,color=['#167d9a']*len(z));ax.invert_yaxis();ax.set_xlabel('Mean absolute error in final wins — lower is better');ax.set_title('Historical forecast error: Week-4 predictions, 2015–2025');
    for i,v in enumerate(z.MAE):ax.text(v+.025,i,f'{v:.2f}',va='center')
    ax.set_xlim(0,z.MAE.max()+.5);fig.tight_layout();fig.savefig(OUT/'backtest_errors.png',dpi=160);plt.close(fig)
    plot_record_efficiency(f)
    make_report(f,summary,evidence,corr,coef)
    print('\nTop forecasts:\n'+f.sort_values('forecast_win_equivalent',ascending=False)[['record','forecast_win_equivalent','approx_playoff_probability','point_margin','net_yards_per_play','efficiency_vs_record_forecast']].round(3).to_string(),flush=True)
    print('\nHistorical relationships:\n'+corr.round(3).to_string(index=False),flush=True)
    print('\n'+json.dumps(evidence),flush=True)

def plot_record_efficiency(f):
    fig,ax=plt.subplots(figsize=(12,8))
    dots=ax.scatter(f.win_rate*100,f.point_margin,c=f.net_yards_per_play,cmap='coolwarm',vmin=-2.1,vmax=2.1,s=90,edgecolors='white')
    for rate,group in f.groupby('win_rate'):
        group=group.sort_values('point_margin'); original=group.point_margin.to_numpy(); positions=original.copy()
        for j in range(1,len(positions)):positions[j]=max(positions[j],positions[j-1]+.85)
        positions-=np.mean(positions-original)
        for (t,r),pos in zip(group.iterrows(),positions):
            ax.annotate(t,(rate*100,r.point_margin),xytext=(rate*100+3.1,pos),textcoords='data',fontsize=9,va='center',arrowprops={'arrowstyle':'-','lw':.5,'color':'#888'})
    ax.axhline(0,color='#999',lw=.8);ax.set_xticks([0,25,50,75,100]);ax.set_xlim(-4,109);ax.set_ylim(-16,17)
    ax.set_xlabel('Current winning percentage');ax.set_ylabel('Points scored minus allowed per game');ax.set_title('Same record, different performance — 2026 through Week 4')
    fig.colorbar(dots,ax=ax,label='Net yards per play (offense minus allowed)',shrink=.75)
    fig.tight_layout();fig.savefig(OUT/'record_vs_efficiency.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
