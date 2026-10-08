"""Phase 3: passing/rushing matchups, drives and multiple checkpoints.

Development 2012–2016; calibration 2017–2019; evaluation 2020–2025.
Models fit each checkpoint separately and hold out entire later seasons.
"""
from pathlib import Path
import json,base64
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,log_loss
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
import analyze as base
import refine
from postseason import simulate

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'matchup_results';OUT.mkdir(exist_ok=True)
CHECKPOINTS=[4,6,8,10];TEAMS=refine.TEAMS;IX=refine.INDEX
SPECS={
 'Baseline':{'family':'linear','half_life':None,'groups':[]},
 'Pass/rush matchups':{'family':'linear','half_life':None,'groups':['match']},
 'Drive efficiency':{'family':'linear','half_life':None,'groups':['drive']},
 'Matchups + drives':{'family':'linear','half_life':None,'groups':['match','drive']},
 'Recent matchups + drives':{'family':'linear','half_life':4,'groups':['match','drive']},
 'Plus special teams':{'family':'linear','half_life':None,'groups':['match','drive','st']},
 'Past-line benchmark':{'family':'linear','half_life':None,'groups':['market']},
 'All inputs + past lines':{'family':'linear','half_life':None,'groups':['match','drive','st','market']},
 'Nonlinear boosting':{'family':'boost','half_life':None,'groups':['match','drive','st','market']}}

def snapshot(g,b,y,cut):
    old=base.WEEK
    try:base.WEEK=cut;return base.snapshot(g,b,y)
    finally:base.WEEK=old

def build_frame(g,b,pg,y,cut,half_life=None,bootstrap=None):
    f=snapshot(g,b,y,cut)
    p=pg[(pg.season==y)&(pg.week<=cut)].copy()
    rows=b[(b.season==y)&(b.week<=cut)].merge(g[['game_id','home_team','location']],on='game_id',validate='many_to_one')
    venue=np.where(rows.location.eq('Neutral'),0,np.where(rows.team.eq(rows.home_team),1,-1))
    decay=lambda r:np.ones(len(r)) if half_life is None else 2.**(-(cut-r.week.to_numpy())/half_life)
    weights=decay(rows)
    if bootstrap is not None:weights*=rows.game_id.map(bootstrap).to_numpy()
    prev=b[b.season==y-1].merge(g[['game_id','home_team','location']],on='game_id',validate='many_to_one')
    if len(prev):
        ven=np.where(prev.location.eq('Neutral'),0,np.where(prev.team.eq(prev.home_team),1,-1))
        prior=refine.rating_fit(refine.rating_data(prev,prev.pf,venue=ven),8)*.5
    else:prior=np.zeros(64)
    data=refine.rating_data(rows,rows.pf,weight=weights,venue=venue)
    theta=refine.rating_fit(data,16,prior)
    f['adj_strength']=theta[:32]+theta[32:]
    for key,count,total in [('pass','pass_plays','pass_epa_sum'),('rush','rush_plays','rush_epa_sum'),('drive','drives','drive_points'),('sustain','drives','sustained_drives')]:
        use=p[p[count]>0].copy()
        w=use[count].to_numpy()/use[count].mean()*decay(use)
        if bootstrap is not None:w*=use.game_id.map(bootstrap).to_numpy()
        data=refine.rating_data(use.rename(columns={'posteam':'team','defteam':'opponent_team'}),use[total]/use[count],w)
        if key=='drive':
            # Adjust opponent effects jointly with mean starting field position.
            pos=(100-use.drive_start_yardline_sum/use.drives)/10
            nuisance=pos-np.average(pos,weights=w)
            data=(np.column_stack([data[0],nuisance]),data[1],data[2])
        t=refine.rating_fit(data,16)
        f[key+'_off']=t[:32];f[key+'_def']=t[32:64]
    pw=decay(p)
    if bootstrap is not None:pw*=p.game_id.map(bootstrap).to_numpy()
    totals=p[['posteam','pass_plays','rush_plays','drives','drive_points','drive_start_yardline_sum','sustained_drives']].copy()
    for c in totals.columns[1:]:totals[c]*=pw
    sums=totals.groupby('posteam').sum()
    # Default play mix is league average if a bootstrap omits a team's games.
    f['pass_share']=(sums.pass_plays/(sums.pass_plays+sums.rush_plays)).reindex(TEAMS).fillna(.6)
    f['points_per_drive']=(sums.drive_points/sums.drives).reindex(TEAMS)
    f['starting_field_position']=(100-sums.drive_start_yardline_sum/sums.drives).reindex(TEAMS)
    f['sustained_drive_rate']=(sums.sustained_drives/sums.drives).reindex(TEAMS)
    opp=p.groupby('defteam').sum(numeric_only=True)
    f['points_allowed_per_drive']=opp.drive_points/opp.drives
    st=p[['game_id','posteam','defteam','special_teams_epa_sum']].copy()
    st['weight']=pw;st['weighted_epa']=st.special_teams_epa_sum*st.weight
    own=st.groupby('posteam').weighted_epa.sum();allowed=st.groupby('defteam').weighted_epa.sum()
    st_games=st.groupby('posteam').weight.sum()
    f['st_net_epa_per_game']=((own-allowed)/st_games).reindex(TEAMS).fillna(0)
    # Only closing lines for already-completed games enter the market rating.
    past=g[(g.season==y)&(g.week<=cut)&g.spread_line.notna()].copy()
    x=np.zeros((len(past),32));hi=past.home_team.map(IX).to_numpy();ai=past.away_team.map(IX).to_numpy()
    x[np.arange(len(past)),hi]=1;x[np.arange(len(past)),ai]=-1
    v=past.spread_line.to_numpy()-np.where(past.location.eq('Neutral'),0,2.5)
    w=np.ones(len(past)) if bootstrap is None else past.game_id.map(bootstrap).to_numpy()
    f['market_rating']=Ridge(alpha=8,fit_intercept=False).fit(x,v,sample_weight=w).coef_
    f['team']=f.index
    assert not f[['adj_strength','pass_off','pass_def','rush_off','rush_def','drive_off','drive_def','sustain_off','sustain_def','pass_share','market_rating']].isna().any().any()
    return f

def game_matrix(g,f,y,cut,spec):
    q=g[(g.season==y)&(g.week>cut)].copy()
    h=f.loc[q.home_team].reset_index(drop=True);a=f.loc[q.away_team].reset_index(drop=True)
    names=['win_rate','strength'];values=[h.win_rate.to_numpy()-a.win_rate.to_numpy(),h.adj_strength.to_numpy()-a.adj_strength.to_numpy()]
    if 'match' in spec['groups']:
        values.extend([(h.pass_share*(h.pass_off-a.pass_def)-a.pass_share*(a.pass_off-h.pass_def)).to_numpy(),((1-h.pass_share)*(h.rush_off-a.rush_def)-(1-a.pass_share)*(a.rush_off-h.rush_def)).to_numpy(),(h.pass_share-a.pass_share).to_numpy()])
        names+=['passing_matchup','rushing_matchup','pass_share_difference']
    if 'drive' in spec['groups']:
        values.extend([(h.drive_off+h.drive_def-a.drive_off-a.drive_def).to_numpy(),(h.sustain_off+h.sustain_def-a.sustain_off-a.sustain_def).to_numpy(),(h.starting_field_position-a.starting_field_position).fillna(0).to_numpy()])
        names+=['drive_strength','sustained_drive_strength','field_position_difference']
    if 'st' in spec['groups']:values.append((h.st_net_epa_per_game-a.st_net_epa_per_game).to_numpy());names+=['special_teams_difference']
    if 'market' in spec['groups']:values.append((h.market_rating-a.market_rating).to_numpy());names+=['past_market_strength']
    values.append(np.where(q.location.eq('Neutral'),0.,1.));names+=['home_venue']
    x=np.column_stack(values)
    target=(q.home_score>q.away_score).to_numpy(float)+.5*(q.home_score==q.away_score).to_numpy(float)
    assert np.isfinite(x).all()
    return q,x,target,names

def fit(cache,until,spec,season_counts=None):
    xs=[];ys=[];ws=[]
    for y,(q,x,t,names) in cache.items():
        if y>=until:continue
        assert q.home_score.notna().all()
        xs.extend([x,-x]);ys.extend([t,1-t]);ws.extend([np.full(len(x),1 if season_counts is None else season_counts.get(y,0))]*2)
    x=np.concatenate(xs);t=np.concatenate(ys);w=np.concatenate(ws)
    xx=np.concatenate([x,x]);yy=np.concatenate([np.ones(len(t)),np.zeros(len(t))]);ww=np.concatenate([w*t,w*(1-t)])
    keep=ww>0;xx=xx[keep];yy=yy[keep];ww=ww[keep]
    if spec['family']=='linear':
        model=make_pipeline(StandardScaler(with_mean=False),LogisticRegression(C=.1,fit_intercept=False,max_iter=2000))
        model.fit(xx,yy,standardscaler__sample_weight=ww,logisticregression__sample_weight=ww)
    else:
        # Fixed complexity; random early-stopping splits are explicitly disabled.
        model=HistGradientBoostingClassifier(max_iter=150,learning_rate=.04,max_leaf_nodes=7,min_samples_leaf=120,l2_regularization=5,early_stopping=False,random_state=42)
        model.fit(xx,yy,sample_weight=ww)
    return model

def probability(model,x):
    # Enforce swap symmetry even for the nonlinear model.
    return .5*(model.predict_proba(x)[:,1]+1-model.predict_proba(-x)[:,1])

def forecast(cache,frames,y,spec):
    q,x,target,names=cache[y];model=fit(cache,y,spec);p=probability(model,x)
    f=frames[y];pred=base.aggregate(q,p,f);variance=pd.Series(0.,index=f.index)
    for r,v in zip(q.itertuples(),p):variance[r.home_team]+=v*(1-v);variance[r.away_team]+=v*(1-v)
    e=pd.DataFrame({'season':y,'team':f.index,'predicted':pred.values,'actual':f.final_win_equivalent_actual.values,'sd':np.sqrt(variance.values),'known_wins':f.wins.values,'remaining_games':f.remaining_games.values})
    e['error']=e.actual-e.predicted
    decisive=q.home_score!=q.away_score
    t=target[decisive]
    gm={'Brier':brier_score_loss(t,p[decisive]),'Log_loss':log_loss(t,p[decisive]),'games':int(decisive.sum())} if y<2026 else {}
    return e,q,p,model,gm

def main():
    g,b=base.load()
    pg=pd.concat([pd.read_csv(ROOT/f'data/checkpoint_game_features_{y}.csv') for y in range(2003,2027)],ignore_index=True)
    assert pg.extraction_version.eq(2).all()
    expected=b[b.week<=10][['game_id','team']].rename(columns={'team':'posteam'}).sort_values(['game_id','posteam']).reset_index(drop=True)
    actual=pg[['game_id','posteam']].sort_values(['game_id','posteam']).reset_index(drop=True)
    assert expected.equals(actual),'Checkpoint coverage differs from completed box scores'
    frames={};caches={};errors=[];metrics=[];snapshots=[];detail={}
    for cut in CHECKPOINTS:
        for half_life in [None,4]:
            frames[cut,half_life]={y:build_frame(g,b,pg,y,cut,half_life) for y in range(2003,2027) if y<2026 or cut==4}
        for name,spec in SPECS.items():
            fs=frames[cut,spec['half_life']]
            cache={y:game_matrix(g,f,y,cut,spec) for y,f in fs.items()};caches[cut,name]=cache
            for y in range(2012,2026):
                e,q,p,m,gm=forecast(cache,fs,y,spec);e['checkpoint']=cut;e['model']=name;errors.append(e)
                metrics.append({'season':y,'checkpoint':cut,'model':name,**gm})
                detail[cut,name,y]=(e,q,p)
            print(f'Week {cut}: evaluated {name}',flush=True)
        for y,f in frames[cut,None].items():
            ff=f.copy();ff['checkpoint']=cut;snapshots.append(ff)
    errors=pd.concat(errors,ignore_index=True);gm=pd.DataFrame(metrics)
    dev=errors[errors.season.between(2012,2016)].groupby(['checkpoint','model']).error.agg(MAE=lambda v:v.abs().mean()).reset_index()
    selected={}
    for cut in CHECKPOINTS:
        d=dev[dev.checkpoint==cut].copy();d['feature_count']=[len(caches[cut,n][2012][3]) for n in d.model]
        # A prespecified 0.03-win tolerance favors the simplest near-best model.
        near=d[d.MAE<=d.MAE.min()+.03].sort_values(['feature_count','MAE'])
        selected[cut]=near.iloc[0].model
    ev=errors[errors.season.between(2020,2025)]
    summary=ev.groupby(['checkpoint','model']).error.agg(MAE=lambda v:v.abs().mean(),RMSE=lambda v:np.sqrt((v*v).mean())).reset_index()
    for ix,r in summary.iterrows():
        t=gm[(gm.checkpoint==r.checkpoint)&(gm.model==r.model)&gm.season.between(2020,2025)]
        summary.loc[ix,'Brier']=np.average(t.Brier,weights=t.games);summary.loc[ix,'Log_loss']=np.average(t.Log_loss,weights=t.games)
    # Paired resampling of whole seasons preserves dependence among teams.
    ci_rng=np.random.default_rng(77)
    for cut in CHECKPOINTS:
        yearly=ev[ev.checkpoint.eq(cut)].assign(a=lambda d:d.error.abs()).groupby(['season','model']).a.mean().unstack()
        draws=ci_rng.integers(0,len(yearly),size=(10000,len(yearly)))
        for nm in SPECS:
            delta=(yearly.Baseline-yearly[nm]).to_numpy()
            lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
            ix=summary.index[summary.checkpoint.eq(cut)&summary.model.eq(nm)][0]
            summary.loc[ix,['improvement_vs_baseline','improvement_CI_low','improvement_CI_high']]=[delta.mean(),lo,hi]
    chosen=[];intervals=[]
    for cut in CHECKPOINTS:
        name=selected[cut]
        cal=errors[(errors.checkpoint==cut)&errors.model.eq(name)&errors.season.between(2017,2019)]
        mult=refine.conformal_multiplier(cal)
        for y in range(2020,2026):
            e,q,p=detail[cut,name,y]
            for r in e.itertuples():
                lo=max(r.known_wins,r.predicted-mult*r.sd);hi=min(r.known_wins+r.remaining_games,r.predicted+mult*r.sd)
                intervals.append({'checkpoint':cut,'season':y,'team':r.team,'model':name,'low':lo,'high':hi,'actual':r.actual,'covered':lo<=r.actual<=hi,'width':hi-lo})
        row=summary[(summary.checkpoint==cut)&summary.model.eq(name)].iloc[0].to_dict();row['calibration_multiplier']=mult;chosen.append(row)
    chosen=pd.DataFrame(chosen);intervals=pd.DataFrame(intervals)
    cov=intervals.groupby('checkpoint').agg(coverage=('covered','mean'),mean_width=('width','mean')).reset_index();chosen=chosen.merge(cov,on='checkpoint')
    rng=np.random.default_rng(42);evidence={'selected_by_checkpoint':selected,'development_years':[2012,2016],'calibration_years':[2017,2019],'evaluation_years':[2020,2025],'unique_evaluation_team_seasons':192,'evaluation_snapshots_per_model':768,'candidate_models':len(SPECS),'selection_tolerance_wins':.03}
    name=selected[4];current_spec=SPECS[name];fs=frames[4,current_spec['half_life']];cache=caches[4,name]
    yearly=ev[ev.checkpoint.eq(4)].assign(a=lambda d:d.error.abs()).groupby(['season','model']).a.mean().unstack()
    diff=yearly.Baseline-yearly[name];samples=np.mean(rng.choice(diff.to_numpy(),(10000,len(diff)),replace=True),axis=1)
    evidence.update({'week4_improvement_vs_baseline':float(diff.mean()),'week4_improvement_95_CI':np.quantile(samples,[.025,.975]).tolist(),'current_model':name})
    f=fs[2026].copy();q,x,_,feature_names=cache[2026];model=fit(cache,2026,current_spec);p=probability(model,x)
    f['expected_final_wins']=base.aggregate(q,p,f)
    v2=pd.read_csv(ROOT/'refined_results/2026_refined_forecast.csv').set_index('team');f['phase2_expected_wins']=v2.refined_expected_wins
    selected_errors=errors[(errors.checkpoint==4)&errors.model.eq(name)&errors.season.between(2017,2025)]
    mult=refine.conformal_multiplier(selected_errors);variance=pd.Series(0.,index=f.index)
    for r,v in zip(q.itertuples(),p):variance[r.home_team]+=v*(1-v);variance[r.away_team]+=v*(1-v)
    f['calibrated_low_80']=np.maximum(f.wins,f.expected_final_wins-mult*np.sqrt(variance))
    f['calibrated_high_80']=np.minimum(f.wins+f.remaining_games,f.expected_final_wins+mult*np.sqrt(variance))
    # Variable strengths and coefficient estimates: bootstrap seasons and current games.
    probs=[];ids=g[(g.season==2026)&(g.week<=4)].game_id.unique();years=np.arange(2003,2026)
    for _ in range(64):
        picked=rng.choice(years,len(years),replace=True);counts=pd.Series(picked).value_counts().to_dict();bm=fit(cache,2026,current_spec,counts)
        gamepicked=rng.choice(ids,len(ids),replace=True);weights=pd.Series(gamepicked).value_counts().reindex(ids,fill_value=0).to_dict()
        bf=build_frame(g,b,pg,2026,4,current_spec['half_life'],weights);_,bx,_,_=game_matrix(g,bf,2026,4,current_spec);probs.append(probability(bm,bx))
    sampled,qual,champ,fallbacks=simulate(g,q,np.repeat(np.asarray(probs),200,axis=0),f,2026,rng)
    f['mixture_wins_p10']=np.quantile(sampled,.1,axis=0);f['mixture_wins_p90']=np.quantile(sampled,.9,axis=0)
    f['playoff_probability']=qual.mean(axis=0);f['division_probability']=champ.mean(axis=0)
    f['team_name']=[base.NAMES[t] for t in f.index];f['record']=[f'{int(w)}–{int(n-w)}' for w,n in zip(f.wins,f.games)]
    evidence.update({'current_interval_multiplier':mult,'strength_bootstraps':64,'joint_simulations':len(sampled),'deep_tiebreak_fallbacks':fallbacks,'current_feature_names':feature_names})
    assert np.isclose(f.expected_final_wins.sum(),272) and np.isclose(f.playoff_probability.sum(),14) and np.isclose(f.division_probability.sum(),8)
    dev.to_csv(OUT/'development_comparison.csv',index=False);summary.to_csv(OUT/'model_comparison.csv',index=False);chosen.to_csv(OUT/'selected_checkpoint_evaluation.csv',index=False)
    errors.to_csv(OUT/'chronological_forecasts.csv',index=False);gm.to_csv(OUT/'game_probability_evaluation.csv',index=False);intervals.to_csv(OUT/'interval_evaluation.csv',index=False)
    pd.concat(snapshots,ignore_index=True).to_csv(OUT/'checkpoint_team_snapshots.csv',index=False)
    f.sort_values('expected_final_wins',ascending=False).to_csv(OUT/'2026_team_forecast.csv',index=False)
    # Forecast changes attributable to each tested candidate, not presented as causal effects.
    comparisons=[]
    for nm,sp in SPECS.items():
        cc=caches[4,nm];ff=frames[4,sp['half_life']][2026];qq,xx,_,_=cc[2026];mm=fit(cc,2026,sp);pp=probability(mm,xx);pred=base.aggregate(qq,pp,ff)
        comparisons.extend({'team':t,'model':nm,'expected_wins':pred[t]} for t in ff.index)
    pd.DataFrame(comparisons).to_csv(OUT/'2026_candidate_forecasts.csv',index=False)
    (OUT/'evidence.json').write_text(json.dumps(evidence,indent=2));make_report(f,summary,chosen,evidence)
    print('\nSelected checkpoint results:\n'+chosen.round(4).to_string(index=False),flush=True)
    print('\n'+json.dumps(evidence),flush=True)

def make_report(f,summary,chosen,evidence):
    def table(d):return d.rename(columns=lambda c:c.replace('_',' ').title()).to_html(index=False,float_format=lambda v:f'{v:.3f}',escape=True,border=0)
    fig,ax=plt.subplots(figsize=(10,5))
    for name in ['Baseline','Pass/rush matchups','Drive efficiency','Past-line benchmark','Nonlinear boosting']:
        z=summary[summary.model==name].sort_values('checkpoint');ax.plot(z.checkpoint,z.MAE,marker='o',label=name)
    ax.set_xticks(CHECKPOINTS);ax.set_xlabel('Forecast after NFL week');ax.set_ylabel('Mean absolute error in final wins');ax.set_title('2020–2025 chronological evaluation');ax.legend(fontsize=9);fig.tight_layout();fig.savefig(OUT/'checkpoint_accuracy.png',dpi=160);plt.close(fig)
    image=base64.b64encode((OUT/'checkpoint_accuracy.png').read_bytes()).decode()
    view=f.sort_values('expected_final_wins',ascending=False)[['team_name','record','expected_final_wins','phase2_expected_wins','calibrated_low_80','calibrated_high_80','playoff_probability','division_probability','point_margin','off_yards_per_game','def_yards_per_game','points_per_drive','points_allowed_per_drive','starting_field_position','sustained_drive_rate','pass_share']].copy()
    for c in ['playoff_probability','division_probability','sustained_drive_rate','pass_share']:view[c]*=100
    lo,hi=evidence['week4_improvement_95_CI'];note='The interval includes zero: a dependable gain over the baseline is not established.' if lo<=0<=hi else 'The interval excludes zero in this retrospective sample; prospective confirmation is still needed.'
    if evidence['current_model']=='Baseline':
        finding='The opponent-adjusted baseline is retained at all four checkpoints under the development selection rule. None of the added candidates earns promotion under that rule. Separate season-bootstrap intervals for every candidate appear below; positive improvement means lower final-win error.'
    else:
        finding=f"Week-4 final-win MAE improvement over the opponent-adjusted baseline is <strong>{evidence['week4_improvement_vs_baseline']:.3f} wins</strong>; paired season-bootstrap 95% interval <strong>{lo:.3f} to {hi:.3f}</strong>. {note}"
    market=summary[(summary.checkpoint==4)&summary.model.eq('Past-line benchmark')].iloc[0]
    finding+=f' The Week-4 past-line benchmark improves evaluation MAE by {market.improvement_vs_baseline:.3f} wins (season-bootstrap 95% interval {market.improvement_CI_low:.3f} to {market.improvement_CI_high:.3f}), a small exploratory gain. It remains a separate comparison because the conservative development selection rule retains the simpler model.'
    body=f'''<!doctype html><html><head><meta charset="utf-8"><title>NFL Forecast — Matchups and Drives</title><style>body{{font:16px/1.55 system-ui;background:#f5f7fa;color:#14263a;margin:0}}main{{max-width:1500px;margin:auto;padding:32px}}section{{background:white;padding:24px;margin:20px 0;border-radius:12px}}h1,h2{{color:#123453}}table{{border-collapse:collapse;font-size:13px;width:100%}}td,th{{padding:9px;border-bottom:1px solid #ddd}}th{{background:#123453;color:white;text-align:left}}tr:nth-child(even){{background:#f0f4f8}}.scroll{{overflow:auto}}img{{max-width:100%}}</style></head><body><main><h1>NFL 2026: Matchups, drives and forecast checkpoints</h1><p>Version 3. As of October 7, 2026; the current forecast uses only games through Week 4. Historical comparisons include Weeks 4, 6, 8 and 10.</p>
    <section><h2>What the new tests show</h2><p>The development-selected current model is <strong>{evidence['current_model']}</strong>. {finding}</p><img src="data:image/png;base64,{image}" alt="Historical checkpoint prediction accuracy"><div class="scroll">{table(chosen)}</div><p>Each checkpoint has 192 evaluated team-season forecasts across 2020–2025. Across four checkpoints there are 768 forecasts per model, but only 192 unique team-seasons. Correlated snapshots do not create independent observations. Entire seasons stay on the same side of every training/evaluation split.</p></section>
    <section><h2>Current forecasts and descriptive performance</h2><div class="scroll">{table(view)}</div><p>Expected wins are win equivalents. Playoff/division probabilities, sustained-drive rates and passing shares are shown as percentages. Point margin is average points scored minus points allowed per game; field position is yards from the offense’s own goal. Calibrated bounds are empirical marginal 80% ranges; current calibration uses locked-model historical errors from 2017–2025. Injury assumptions are unchanged and do not automatically shift the baseline. Mixture intervals and postseason odds come from {evidence['joint_simulations']:,} joint draws with {evidence['strength_bootstraps']} resampled strength fits; those mixture probabilities are not separately calibrated.</p></section>
    <section><h2>Passing and rushing matchup features</h2><p>Separate opponent-adjusted offensive and defensive EPA/dropback and EPA/rush ratings are fit with ridge regularization. Expected passing advantage weights a team's passing offense minus the opponent's pass-defense suppression by the team's observed neutral passing share. The opposite team's analogous advantage is subtracted. Rushing is handled similarly. This creates opponent-specific play-style interactions that a single net team rating misses. Dropbacks include sacks and scrambles; designed rushing excludes those dropbacks. Offensive kneels, spikes and no-plays are excluded.</p></section>
    <section><h2>Drive-level efficiency and field position</h2><p>Offensive possessions use nflverse fixed drive identifiers. Kickoff rows and possessions with no legitimate offensive play are excluded. A neutral drive starts with pre-play win probability between 5% and 95%. Points per drive are the offense's score increase during the drive, including attached conversions. Sustained drives have at least two rushing/passing/penalty first downs. Mean starting field position is distance from the offense's own goal line.</p><p>Drive scoring ratings jointly adjust for opponents and starting field position. Sustained-drive ratings adjust for opponents. Raw yardage, scored/allowed points and drive summaries are retained for comparison; raw descriptive measures are not claimed to be causal effects. Drive metadata and scoreboard attribution have been audited against completed-game scores.</p></section>
    <section><h2>Recency, special teams and market benchmark</h2><p>The recency candidate weights current-season game observations with a four-week half-life and re-estimates strength at every checkpoint. It does not simulate future box-score evolution. A separate candidate adds net special-teams EPA from field goals, punts, kickoffs and extra points, using the source's possession-team perspective and subtracting the opponent's corresponding EPA.</p><p>The market benchmark fits team-strength ratings from closing spreads of games already completed at the forecast checkpoint. Positive nflverse spreads indicate a home favorite. Future game closing lines never enter features. This incorporates external market information, potentially including injuries already reflected in past lines, and is labeled separately from statistics-only models. Preseason win totals, future odds, travel/weather and timestamped future availability are not added.</p></section>
    <section><h2>Model selection and nonlinear comparison</h2><p>Development: 2012–2016; interval calibration: 2017–2019; evaluation: 2020–2025. For each checkpoint, the simplest candidate within 0.03 wins of the best development MAE is selected. Shrinkage retains half the previous season's scoring rating with penalty 16, inherited from the previous development-selected model. Logistic regression uses C=0.1. XGBoost is not installed in the existing runtime; the nonlinear comparison uses scikit-learn histogram gradient boosting: 150 iterations, learning rate 0.04, seven leaves, minimum leaf size 120, L2=5. Random early-stopping splits are disabled, and home/away prediction symmetry is enforced.</p><div class="scroll">{table(summary)}</div><p>Historical aggregate results from earlier phases have already been inspected. These are chronological retrospective comparisons, not untouched blind holdouts. Model complexity is not retained solely because it produces attractive current rankings. Improvement intervals resample six entire evaluation seasons, have no multiple-comparison adjustment, and should be treated as exploratory.</p></section>
    <section><h2>Uncertainty, audits and remaining limitations</h2><p>Current simulations resample past training seasons and currently observed games, then draw outcomes. The tiebreak engine includes head-to-head, division/common/conference records and strengths of victory/schedule; only deeper point/TD steps use a random fallback ({evidence['deep_tiebreak_fallbacks']} selections this run). Future ties are ignored. Actual historical final fixture lists are used; postponements/cancellations can differ from schedules known at the original checkpoint, limiting strict real-time reconstruction. Historical EPA/WP models and drive metadata may also have been revised.</p><p>Validation checks cover complete team-game feature coverage, current Week-4 coverage, absence of future score/line/drive leakage, probability symmetry and league totals. Reliable injury probabilities and empirical replacement-player effects remain open. Adding features has not automatically reduced uncertainty.</p></section>
    <section><h2>Sources and reproduction</h2><p>Data attribution: nflverse contributors. See <a href="https://github.com/nflverse/nflverse-data">nflverse data</a>, <a href="https://github.com/nflverse/nfldata">schedules</a>, <a href="https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html">nonlinear model documentation</a>. Source URLs, definitions and hashes are saved in checkpoint_feature_manifest.json. Run <code>python matchups.py</code> for the saved-input analysis and <code>python validate_matchups.py</code> for its audits. The archive preserves both earlier reports and all candidate/current forecasts.</p></section></main></body></html>'''
    (OUT/'NFL_2026_Analysis.html').write_text(body)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
