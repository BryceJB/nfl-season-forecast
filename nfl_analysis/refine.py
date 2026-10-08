"""Phase 2: opponent adjustment, shrinkage, play-level features and uncertainty.

Selection: 2012–2016. Interval calibration: 2017–2019. Evaluation: 2020–2025.
The initial pilot already exposed aggregate historical results, so this is a
chronological retrospective test, not a claim of a blind research holdout.
"""
from pathlib import Path
import json, base64, shutil
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss, log_loss
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
import analyze as base
from postseason import simulate

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'refined_results';OUT.mkdir(exist_ok=True)
TEAMS=sorted(base.TEAM_DIV);INDEX={t:i for i,t in enumerate(TEAMS)}
FEATURES={'Record only':['win_rate'],
 'Prior pilot':base.FEATURES['Full efficiency'],
 'Opponent + shrinkage':['win_rate','adj_strength'],
 'Adjusted + play':['win_rate','adj_strength','adj_epa','adj_success','adj_explosive']}
SELECTION=range(2012,2017);CALIBRATION=range(2017,2020);TEST=range(2020,2026)

def rating_data(rows,value,weight=None,venue=None):
    x=np.zeros((len(rows),64));i=rows.team.map(INDEX).to_numpy();j=rows.opponent_team.map(INDEX).to_numpy()
    x[np.arange(len(rows)),i]=1;x[np.arange(len(rows)),32+j]=-1
    v=np.asarray(value,dtype=float)
    w=np.ones(len(rows)) if weight is None else np.asarray(weight,dtype=float)
    v=v-np.average(v,weights=w)
    if venue is not None:v=v-np.asarray(venue)*1.25
    return x,v,w

def rating_fit(data,alpha,prior=None,bootstrap=None):
    x,v,w=data;prior=np.zeros(x.shape[1]) if prior is None else prior
    if bootstrap is not None:w=w*bootstrap
    model=Ridge(alpha=alpha,fit_intercept=False)
    model.fit(x,v-x@prior,sample_weight=w)
    return prior+model.coef_

def prepare(g,b):
    frames={y:base.snapshot(g,b,y) for y in range(2003,2027)}
    plays=pd.concat([pd.read_csv(ROOT/f'data/play_features_{y}.csv') for y in range(2003,2027)],ignore_index=True)
    plays=plays.rename(columns={'posteam':'team','defteam':'opponent_team'})
    assert not plays.duplicated(['game_id','team']).any()
    expected=b[b.week<=4][['game_id','team']].sort_values(['game_id','team']).reset_index(drop=True)
    actual=plays[['game_id','team']].sort_values(['game_id','team']).reset_index(drop=True)
    assert expected.equals(actual),'Play-by-play and box-score coverage differ'
    scoredata={};priors={};playdata={};rows_by_year={}
    for y,f in frames.items():
        rows=b[(b.season==y)&(b.week<=4)].copy()
        rows=rows.merge(g[['game_id','home_team','location']],on='game_id',validate='many_to_one')
        venue=np.where(rows.location.eq('Neutral'),0,np.where(rows.team.eq(rows.home_team),1,-1))
        scoredata[y]=rating_data(rows,rows.pf,venue=venue);rows_by_year[y]=rows
        prev=b[b.season==y-1].copy()
        if len(prev):
            prev=prev.merge(g[['game_id','home_team','location']],on='game_id',validate='many_to_one')
            ven=np.where(prev.location.eq('Neutral'),0,np.where(prev.team.eq(prev.home_team),1,-1))
            priors[y]=rating_fit(rating_data(prev,prev.pf,venue=ven),8)
        else:priors[y]=np.zeros(64)
        p=plays[plays.season==y].copy()
        assert (p.neutral_plays>0).all()
        playdata[y]={}
        for key,col in [('epa','neutral_epa_sum'),('success','neutral_success_sum'),('explosive','neutral_explosive_sum')]:
            playdata[y][key]=rating_data(p,p[col]/p.neutral_plays,p.neutral_plays/p.neutral_plays.mean())
        agg=p.groupby('team').sum(numeric_only=True)
        opp=p.groupby('opponent_team').sum(numeric_only=True)
        for prefix,t in [('off',agg),('def',opp)]:
            for key,col in [('epa','neutral_epa_sum'),('success','neutral_success_sum'),('explosive','neutral_explosive_sum')]:f[f'neutral_{prefix}_{key}']=t[col]/t.neutral_plays
        f['neutral_play_count']=agg.neutral_plays
        f['redzone_epa_per_play']=agg.redzone_epa_sum/agg.redzone_plays
        f['early_dropbacks_per_game']=rows.groupby('team').apply(lambda z:(z.attempts+z.sacks_suffered).sum()/len(z),include_groups=False)
    return frames,scoredata,priors,playdata,rows_by_year,plays

def adjusted_frames(frames,scoredata,priors,playdata,alpha,rho,current_weights=None,rows=None):
    result={}
    for y,f in frames.items():
        f=f.copy();weights=None
        if y==2026 and current_weights is not None:
            weights=rows[y].game_id.map(current_weights).to_numpy()
        theta=rating_fit(scoredata[y],alpha,priors[y]*rho,weights)
        f['adj_off_points']=theta[:32];f['adj_def_points']=theta[32:]
        f['adj_strength']=theta[:32]+theta[32:]
        for key,data in playdata[y].items():
            # Play rows and score rows use the same source ordering only after mapping IDs.
            pw=None
            if y==2026 and current_weights is not None:
                p=pd.read_csv(ROOT/'data/play_features_2026.csv');pw=p.game_id.map(current_weights).to_numpy()
            t=rating_fit(data,alpha,bootstrap=pw);f['adj_'+key]=t[:32]+t[32:]
        result[y]=f
    return result

def matrices(g,frames,cols):
    result={}
    for y,f in frames.items():
        q=g[(g.season==y)&(g.week>4)].copy()
        v=f[cols].to_numpy(float);hi=f.index.get_indexer(q.home_team);ai=f.index.get_indexer(q.away_team)
        x=np.column_stack([v[hi]-v[ai],np.where(q.location.eq('Neutral'),0.,1.)])
        target=(q.home_score>q.away_score).to_numpy(float)+.5*(q.home_score==q.away_score).to_numpy(float)
        result[y]=(q,x,target)
    return result

def train(cache,until,season_counts=None):
    xs=[];ys=[];ws=[]
    for y,(q,x,target) in cache.items():
        if y>=until:continue
        assert q.home_score.notna().all()
        xs.extend([x,-x]);ys.extend([target,1-target])
        ws.extend([np.full(len(x),1 if season_counts is None else season_counts.get(y,0))]*2)
    x=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(ws)
    model=make_pipeline(StandardScaler(with_mean=False),LogisticRegression(C=.1,fit_intercept=False,max_iter=2000))
    sample_weights=np.concatenate([w*y,w*(1-y)])
    model.fit(np.concatenate([x,x]),np.concatenate([np.ones(len(y)),np.zeros(len(y))]),standardscaler__sample_weight=sample_weights,logisticregression__sample_weight=sample_weights)
    return model

def predict_year(cache,frames,y):
    model=train(cache,y);q,x,target=cache[y];p=model.predict_proba(x)[:,1]
    pred=base.aggregate(q,p,frames[y]);var=pd.Series(0.,index=frames[y].index)
    for r,prob in zip(q.itertuples(),p):var[r.home_team]+=prob*(1-prob);var[r.away_team]+=prob*(1-prob)
    actual=frames[y].final_win_equivalent_actual
    result=pd.DataFrame({'team':frames[y].index,'season':y,'predicted':pred.values,'actual':actual.values,'sd':np.sqrt(var.values),'known_wins':frames[y].wins.values,'remaining_games':frames[y].remaining_games.values})
    result['error']=result.actual-result.predicted
    return result,q,p,model

def poisson_interval(q,p,f):
    result={}
    for t in f.index:
        probs=[v if r.home_team==t else 1-v for r,v in zip(q.itertuples(),p) if t in [r.home_team,r.away_team]]
        pmf=np.array([1.])
        for v in probs:pmf=np.convolve(pmf,[1-v,v])
        cdf=np.cumsum(pmf);result[t]=(f.loc[t,'wins']+np.searchsorted(cdf,.1),f.loc[t,'wins']+np.searchsorted(cdf,.9))
    return result

def conformal_multiplier(errors):
    scores=np.abs(errors.error)/errors.sd
    # Finite-sample quantile; whole seasons are still dependent, so no formal guarantee.
    level=min(1,np.ceil((len(scores)+1)*.8)/len(scores))
    return float(np.quantile(scores,level,method='higher'))

def main():
    g,b=base.load();frames,scoredata,priors,playdata,rows,plays=prepare(g,b)
    print(f'Validated {len(plays)} team-game play summaries and {int(plays.neutral_plays.sum())} neutral plays.',flush=True)
    candidates=[]
    for alpha in [4.,8.,16.]:
        for rho in [0.,.5,.75]:
            fs=adjusted_frames(frames,scoredata,priors,playdata,alpha,rho)
            cache=matrices(g,fs,FEATURES['Opponent + shrinkage'])
            errors=pd.concat([predict_year(cache,fs,y)[0] for y in SELECTION])
            candidates.append({'prior_games':alpha,'prior_retention':rho,'development_MAE':float(errors.error.abs().mean())})
    tuning=pd.DataFrame(candidates).sort_values('development_MAE');best=tuning.iloc[0]
    alpha,rho=float(best.prior_games),float(best.prior_retention)
    fs=adjusted_frames(frames,scoredata,priors,playdata,alpha,rho)
    caches={name:matrices(g,fs,cols) for name,cols in FEATURES.items()}
    dev=[]
    for name,cache in caches.items():
        e=pd.concat([predict_year(cache,fs,y)[0] for y in SELECTION])
        dev.append({'model':name,'development_MAE':float(e.error.abs().mean()),'features':len(FEATURES[name])})
    development=pd.DataFrame(dev).sort_values('development_MAE')
    # Choose only between new models, then compare against existing baselines.
    selected=development[development.model.isin(['Opponent + shrinkage','Adjusted + play'])].iloc[0].model
    print('Development selection:',alpha,rho,selected,flush=True)
    forecasts=[];game_metrics=[];details={}
    for name,cache in caches.items():
        for y in range(2017,2026):
            e,q,p,m=predict_year(cache,fs,y);e['model']=name;forecasts.append(e)
            if name==selected:details[y]=(e,q,p)
            decisive=q.home_score!=q.away_score
            truth=(q.loc[decisive,'home_score']>q.loc[decisive,'away_score']).astype(int)
            game_metrics.append({'model':name,'season':y,'brier':brier_score_loss(truth,p[decisive]),'log_loss':log_loss(truth,p[decisive]),'games':int(decisive.sum())})
    allerrors=pd.concat(forecasts,ignore_index=True);test=allerrors[allerrors.season.isin(TEST)]
    summary=test.groupby('model').error.agg(MAE=lambda v:v.abs().mean(),RMSE=lambda v:np.sqrt((v*v).mean()))
    gm=pd.DataFrame(game_metrics)
    for name in FEATURES:
        z=gm[(gm.model==name)&gm.season.isin(TEST)];summary.loc[name,'Brier']=np.average(z.brier,weights=z.games);summary.loc[name,'Log_loss']=np.average(z.log_loss,weights=z.games)
    selected_errors=allerrors[allerrors.model==selected]
    cal=selected_errors[selected_errors.season.isin(CALIBRATION)];mult=conformal_multiplier(cal)
    intervals=[];calibration_rows=[]
    for y in TEST:
        e,q,p=details[y];f=fs[y];simple=poisson_interval(q,p,f)
        for r in e.itertuples():
            lo=max(r.known_wins,r.predicted-mult*r.sd);hi=min(r.known_wins+r.remaining_games,r.predicted+mult*r.sd)
            flo,fhi=simple[r.team]
            intervals.append({'season':y,'team':r.team,'actual':r.actual,'forecast':r.predicted,'fixed_low':flo,'fixed_high':fhi,'calibrated_low':lo,'calibrated_high':hi,'fixed_covered':flo<=r.actual<=fhi,'calibrated_covered':lo<=r.actual<=hi,'fixed_width':fhi-flo,'calibrated_width':hi-lo})
        # Calibration bins preserve game-level probabilities before aggregation.
        truth=(q.home_score>q.away_score).astype(float)+.5*(q.home_score==q.away_score)
        calibration_rows.extend({'season':y,'p':float(v),'actual':float(t)} for v,t in zip(p,truth))
    intervals=pd.DataFrame(intervals);cp=pd.DataFrame(calibration_rows)
    cp['bin']=pd.cut(cp.p,bins=np.linspace(0,1,6),include_lowest=True)
    reliability=cp.groupby('bin',observed=True).agg(predicted_probability=('p','mean'),observed_win_rate=('actual','mean'),games=('p','size')).reset_index();reliability['bin']=reliability.bin.astype(str)
    # Paired bootstrap uses years, preserving cross-team dependence.
    yearly=test.assign(abs_error=lambda d:d.error.abs()).groupby(['season','model']).abs_error.mean().unstack()
    difference=yearly['Prior pilot']-yearly[selected];rng=np.random.default_rng(42)
    bootstrap=np.mean(rng.choice(difference.to_numpy(),(10000,len(difference)),replace=True),axis=1)
    evidence={'selected_model':selected,'prior_games':alpha,'prior_retention':rho,'selection_years':[2012,2016],'calibration_years':[2017,2019],'evaluation_years':[2020,2025],'evaluated_team_seasons':192,'fixed_interval_coverage':float(intervals.fixed_covered.mean()),'calibrated_interval_coverage':float(intervals.calibrated_covered.mean()),'fixed_interval_mean_width':float(intervals.fixed_width.mean()),'calibrated_interval_mean_width':float(intervals.calibrated_width.mean()),'calibration_multiplier':mult,'MAE_improvement_vs_pilot':float(difference.mean()),'improvement_95_CI':np.quantile(bootstrap,[.025,.975]).tolist(),'neutral_plays':int(plays.neutral_plays.sum())}
    print(summary.round(4).to_string(),flush=True);print(json.dumps(evidence),flush=True)
    f=fs[2026].copy();cache=caches[selected];m=train(cache,2026);q,x,_=cache[2026];p=m.predict_proba(x)[:,1]
    f['refined_expected_wins']=base.aggregate(q,p,f)
    pilot=pd.read_csv(ROOT/'results/2026_team_forecast.csv').set_index('team')
    f['pilot_expected_wins']=pilot.forecast_win_equivalent
    currentmult=conformal_multiplier(selected_errors)
    sd=pd.Series(0.,index=f.index)
    for r,v in zip(q.itertuples(),p):sd[r.home_team]+=v*(1-v);sd[r.away_team]+=v*(1-v)
    f['calibrated_low_80']=np.maximum(f.wins,f.refined_expected_wins-currentmult*np.sqrt(sd))
    f['calibrated_high_80']=np.minimum(f.wins+f.remaining_games,f.refined_expected_wins+currentmult*np.sqrt(sd))
    # Bootstrap prior training years AND the currently observed games.
    probs=[];boot_expected=[];years=np.arange(2003,2026);ids=rows[2026].game_id.unique()
    for k in range(96):
        picked=rng.choice(years,len(years),replace=True);counts=pd.Series(picked).value_counts().to_dict()
        bm=train(cache,2026,counts)
        gamepicked=rng.choice(ids,len(ids),replace=True);weights=pd.Series(gamepicked).value_counts().reindex(ids,fill_value=0).to_dict()
        theta=rating_fit(scoredata[2026],alpha,priors[2026]*rho,rows[2026].game_id.map(weights).to_numpy())
        bf=f.copy();bf['adj_strength']=theta[:32]+theta[32:]
        currentplays=plays[plays.season==2026]
        for key,data in playdata[2026].items():
            t=rating_fit(data,alpha,bootstrap=currentplays.game_id.map(weights).to_numpy());bf['adj_'+key]=t[:32]+t[32:]
        bcache=matrices(g,{2026:bf},FEATURES[selected]);bp=bm.predict_proba(bcache[2026][1])[:,1]
        probs.append(bp);boot_expected.append(base.aggregate(q,bp,bf).values)
    probs=np.asarray(probs);boot_expected=np.asarray(boot_expected)
    f['strength_uncertainty_expected_wins_p10']=np.quantile(boot_expected,.1,axis=0)
    f['strength_uncertainty_expected_wins_p90']=np.quantile(boot_expected,.9,axis=0)
    # 96 strength draws x 200 outcome draws = 19,200 coherent seasons.
    simulated,qual,champ,fallbacks=simulate(g,q,np.repeat(probs,200,axis=0),f,2026,rng)
    f['mixed_wins_p10']=np.quantile(simulated,.1,axis=0);f['mixed_wins_p90']=np.quantile(simulated,.9,axis=0)
    f['playoff_probability']=qual.mean(axis=0);f['division_probability']=champ.mean(axis=0)
    evidence.update({'strength_bootstraps':96,'joint_simulations':len(simulated),'tiebreak_fallbacks':fallbacks,'fallbacks_per_simulation':fallbacks/len(simulated),'current_interval_multiplier':currentmult})
    # Postseason probability backtest uses fixed strengths, explicitly distinct from current mixture.
    fullschedule=pd.read_csv(ROOT/'data/games.csv');post=[]
    for y in TEST:
        ef,qy,py=details[y];sf=fs[y]
        _,pq,dq,fb=simulate(g,qy,np.tile(py,(1000,1)),sf,y,rng)
        postseason=fullschedule[(fullschedule.season==y)&fullschedule.game_type.ne('REG')]
        actual=set(postseason.home_team.replace(base.ALIASES))|set(postseason.away_team.replace(base.ALIASES))
        wc=postseason[postseason.game_type=='WC'];wc_part=set(wc.home_team.replace(base.ALIASES))|set(wc.away_team.replace(base.ALIASES))
        division_actual=set(wc.home_team.replace(base.ALIASES))|(actual-wc_part)
        assert len(actual)==14 and len(division_actual)==8
        for i,t in enumerate(sf.index):post.append({'season':y,'team':t,'playoff_probability':pq[:,i].mean(),'actual_playoff':int(t in actual),'division_probability':dq[:,i].mean(),'actual_division':int(t in division_actual)})
    post=pd.DataFrame(post);evidence['fixed_strength_playoff_Brier']=float(brier_score_loss(post.actual_playoff,post.playoff_probability));evidence['fixed_strength_division_Brier']=float(brier_score_loss(post.actual_division,post.division_probability))
    # Injury input is a retrieval-time snapshot, without historical publication timestamps.
    inj=pd.read_csv(ROOT/'data/injuries_2026.csv');inj.team=inj.team.replace(base.ALIASES)
    qb=pd.read_csv(ROOT/'data/qb_features_2026.csv');qb=qb[qb.passer_player_id.notna()].sort_values('dropbacks',ascending=False).drop_duplicates('posteam').set_index('posteam')
    f['primary_observed_qb']=qb.passer_player_name
    notes=inj[(inj.position=='QB')&(inj.week==5)][['team','full_name','practice_primary_injury','practice_status','report_status']]
    notes.to_csv(OUT/'current_qb_injury_snapshot.csv',index=False)
    scenarios=[]
    for t in f.index:
        relevant=q.index[(q.home_team==t)|(q.away_team==t)].tolist()
        for missed in [1,4]:
            for loss in [.1,.2]:
                sx=x.copy();cols=FEATURES[selected]
                for qi in relevant[:missed]:
                    pos=q.index.get_loc(qi);sign=1 if q.loc[qi,'home_team']==t else -1
                    sx[pos,cols.index('adj_strength')]-=sign*loss*f.loc[t,'early_dropbacks_per_game']
                    if 'adj_epa' in cols:sx[pos,cols.index('adj_epa')]-=sign*loss*.6
                sp=m.predict_proba(sx)[:,1];spred=base.aggregate(q,sp,f)
                scenarios.append({'team':t,'observed_qb':f.loc[t,'primary_observed_qb'],'affected_next_games':missed,'assumed_EPA_loss_per_dropback':loss,'baseline_expected_wins':f.loc[t,'refined_expected_wins'],'scenario_expected_wins':spred[t],'change':spred[t]-f.loc[t,'refined_expected_wins'],'scenario_probability':'Not assigned — illustrative assumption, not an injury forecast'})
    scenarios=pd.DataFrame(scenarios)
    tuning.to_csv(OUT/'shrinkage_selection.csv',index=False);development.to_csv(OUT/'feature_group_selection.csv',index=False)
    summary.to_csv(OUT/'model_evaluation.csv');allerrors.to_csv(OUT/'chronological_forecasts.csv',index=False)
    intervals.to_csv(OUT/'interval_evaluation.csv',index=False);reliability.to_csv(OUT/'probability_reliability.csv',index=False);post.to_csv(OUT/'postseason_evaluation.csv',index=False)
    scenarios.to_csv(OUT/'qb_scenarios.csv',index=False);f['team']=f.index;f['team_name']=[base.NAMES[t] for t in f.index]
    f.sort_values('refined_expected_wins',ascending=False).to_csv(OUT/'2026_refined_forecast.csv',index=False)
    assert np.isclose(f.refined_expected_wins.sum(),272) and np.isclose(f.playoff_probability.sum(),14) and np.isclose(f.division_probability.sum(),8)
    assert np.all(f.calibrated_low_80<=f.refined_expected_wins) and np.all(f.calibrated_high_80>=f.refined_expected_wins)
    (OUT/'evidence.json').write_text(json.dumps(evidence,indent=2))
    make_report(f,summary,evidence,development,notes,scenarios,reliability)
    print('Finished. Current forecast:\n'+f[['refined_expected_wins','calibrated_low_80','calibrated_high_80','playoff_probability']].round(3).to_string(),flush=True)

def make_report(f,summary,evidence,development,notes,scenarios,reliability):
    def table(d):return d.to_html(index=False,float_format=lambda v:f'{v:.3f}',border=0,escape=True)
    ordered=f.sort_values('refined_expected_wins',ascending=False)
    view=ordered[['team_name','wins','games','pilot_expected_wins','refined_expected_wins','calibrated_low_80','calibrated_high_80','playoff_probability','division_probability','point_margin','off_yards_per_game','def_yards_per_game','net_yards_per_play','adj_strength','neutral_off_success','neutral_def_success','neutral_off_explosive','neutral_def_explosive']].copy()
    view['record']=[f'{int(w)}–{int(n-w)}' for w,n in zip(view.wins,view.games)];view=view.drop(columns=['wins','games'])
    for c in ['playoff_probability','division_probability','neutral_off_success','neutral_def_success','neutral_off_explosive','neutral_def_explosive']:view[c]*=100
    fig,axes=plt.subplots(1,2,figsize=(12,4.5));summary.MAE.plot.barh(ax=axes[0],color='#167d9a');axes[0].set_xlabel('Final-win mean absolute error');axes[0].set_title('Same evaluation years: 2020–2025');axes[0].set_xlim(0,2.2)
    for j,v in enumerate(summary.MAE):axes[0].text(v+.025,j,f'{v:.3f}',va='center')
    coverage=[evidence['fixed_interval_coverage']*100,evidence['calibrated_interval_coverage']*100]
    axes[1].bar(['Fixed-strength range','Calibrated range'],coverage,color=['#94a3b8','#167d9a']);axes[1].axhline(80,ls='--',color='#333');axes[1].set_ylim(0,100);axes[1].set_ylabel('Actual outcomes inside range (%)');axes[1].set_title('Nominal 80% interval coverage')
    for j,v in enumerate(coverage):axes[1].text(j,v+1.2,f'{v:.1f}%',ha='center')
    fig.tight_layout();fig.savefig(OUT/'validation.png',dpi=160);plt.close(fig)
    encoded=base64.b64encode((OUT/'validation.png').read_bytes()).decode()
    ev=html_evidence(evidence)
    body=f'''<!doctype html><html><head><meta charset="utf-8"><title>NFL Forecast — Refined Analysis</title><style>body{{font:16px/1.55 system-ui;background:#f5f7fa;color:#14263a;margin:0}}main{{max-width:1500px;margin:auto;padding:32px}}section{{background:white;padding:24px;margin:20px 0;border-radius:12px}}h1,h2{{color:#123453}}table{{border-collapse:collapse;font-size:13px;width:100%}}td,th{{padding:9px;border-bottom:1px solid #ddd}}th{{background:#123453;color:white;text-align:left}}tr:nth-child(even){{background:#f0f4f8}}.scroll{{overflow:auto}}img{{max-width:100%;height:auto}}</style></head><body><main><h1>NFL 2026: Refined team forecasts</h1><p>As of October 7, 2026, through Week 4. Version 2 replaces the original report and preserves the original pilot inside the project archive.</p>
    <section><h2>What changed and what the evidence says</h2>{ev}<img src="data:image/png;base64,{encoded}" alt="Forecast error and interval coverage"><div class="scroll">{table(summary.reset_index())}</div><p>Each model is evaluated over the same 192 team-seasons. Models train only on preceding seasons. Selection used 2012–2016, interval calibration used 2017–2019, and evaluation used 2020–2025. Earlier pilot aggregate results were already visible: this is a chronological retrospective evaluation, not a blind holdout claim.</p></section>
    <section><h2>Current forecasts and team performance</h2><div class="scroll">{table(view)}</div><p>Expected wins are win equivalents. Percentages are displayed in percentage points. Calibrated low/high bounds are empirically calibrated marginal 80% ranges, bounded by known wins and remaining games. They use all locked-model out-of-year errors from 2017–2025 for the current forecast. Team outcomes within a season are dependent; future distribution shifts may change coverage. The mixture simulation ranges are separately available in the CSV and are not claimed to be independently calibrated.</p></section>
    <section><h2>1. Repeatable play-level performance</h2><p>Added success rate (positive EPA), EPA per play, explosive-play rates, and red-zone EPA summaries. Rush/dropback plays exclude kneels, spikes and no-plays. Neutral situations require pre-play win probability between 5% and 95%. Explosive plays are passes gaining at least 20 yards or rushes gaining at least 10 yards. Definitions are fixed in the extraction script; these are choices to validate rather than universal definitions. Both offensive production and defensive allowance are retained. There are {evidence['neutral_plays']:,} neutral plays across the historical/current Week-4 snapshots.</p></section>
    <section><h2>2 and 4. Opponent adjustment and early-season shrinkage</h2><p>Joint ridge models estimate offensive strength and defensive suppression from each team-game observation. Points models adjust home/away venue by a fixed ±1.25 points; neutral games use zero. EPA, success and explosive rates weight observations by neutral play volume. Early scoring ratings shrink toward a retained fraction of the previous full season's opponent-adjusted ratings. Play ratings shrink toward league average, because matching previous full-season play summaries are not included.</p><p>The selection process chose a ridge penalty of {evidence['prior_games']:.0f} and prior retention {evidence['prior_retention']:.2f}. The penalty is a statistical regularization setting, not an exact number of real games or a Bayesian credible prior. Joint ratings correct for opponents more directly than the first pilot's average opponent margin.</p></section>
    <section><h2>3. Quarterback and injury scenarios</h2><p>The Week-5 injury snapshot is captured at retrieval time on October 7. It contains no publication timestamps, so historical injury features are excluded from backtests. A practice absence is not a predicted game absence, and missing injury rows do not prove availability. The primary observed quarterback is the player with the most recorded early-season dropbacks, not a guaranteed future starter.</p>{table(notes)}<p>For all 32 teams, scenario tables test one or four future games with an illustrative loss of 0.10 or 0.20 EPA per dropback. The lost EPA is translated into a conditional strength reduction using current dropback volume. These are editable stress assumptions, not estimated backup-quarterback effects, diagnoses, or assigned event probabilities.</p>{table(scenarios[scenarios.team.eq('TB')])}<p>Current practice reports have not automatically changed baseline forecasts. A timestamped availability feed, empirical replacement effects and validated probabilities are still needed for a probability-weighted injury forecast.</p></section>
    <section><h2>5. Feature selection and probability checks</h2>{table(development)}<p>The shrinkage grid and feature-group comparison used only 2012–2016 development results. The selected model is frozen for evaluation and the 2026 forecast. More features are retained only when development performance supports them. Remaining-game reliability bins over 2020–2025 are below; neither a low Brier score nor a bin plot alone proves perfect calibration.</p>{table(reliability)}</section>
    <section><h2>6. Parameter uncertainty, intervals and postseason selection</h2><p>96 bootstrap fits resample whole prior training seasons and whole observed current games. Each fit produces 200 season outcome draws: 19,200 coherent seasons with variable team strength. This adds training and current-sample uncertainty beyond fixed-strength game randomness. Injuries and unmodeled roster changes are not automatically covered.</p><p>Postseason ties follow head-to-head, division/common/conference records, strength of victory and strength of schedule, including multi-team elimination/restart and same-division wild-card selection. Only deeper point-ranking, net-point, touchdown and coin-toss steps use a random fallback. The current run required {evidence['tiebreak_fallbacks']:,} such selections ({evidence['fallbacks_per_simulation']:.3f} per simulated season). Future ties are ignored. This is substantially closer to official procedures, but not a complete official implementation.</p><p>Fixed-strength postseason probabilities were retrospectively checked over 2020–2025: playoff Brier score {evidence['fixed_strength_playoff_Brier']:.3f}; division Brier score {evidence['fixed_strength_division_Brier']:.3f}. These checks do not separately validate the current bootstrap-mixture postseason probabilities.</p></section>
    <section><h2>Data, limitations and reproduction</h2><p>Sources: <a href="https://github.com/nflverse/nfldata">nflverse schedules</a>, <a href="https://github.com/nflverse/nflverse-data">team stats, play-by-play and injuries</a>, <a href="https://www.nfl.com/standings/tie-breaking-procedures">NFL tiebreak procedures</a>. Attribution: nflverse contributors; see upstream licensing and terms. All saved inputs, feature definitions, source URLs, results and original pilot are in the archive. The play aggregates are reproducible from the extraction script; historical EPA and win-probability models may have been revised after the original seasons.</p><p>Run <code>python refine.py</code> with the project dependencies to reproduce this phase without downloading. To regenerate play summaries, use <code>python fetch_play_features.py</code> after moving the cached aggregates. Current injury probabilities, defensive injury effects, full deep tiebreaks, future ties and prospective validation remain open. An honest reduction in uncertainty must improve historical coverage or error; simply narrowing an interval is not progress.</p></section></main></body></html>'''
    (OUT/'NFL_2026_Analysis.html').write_text(body)

def html_evidence(e):
    lo,hi=e['improvement_95_CI'];certain='The interval includes zero, so a dependable accuracy gain is not established.' if lo<=0<=hi else 'The interval excludes zero in this sample; prospective confirmation is still needed.'
    return f'<p>The development-selected model is <strong>{e["selected_model"]}</strong>. Its mean improvement over the original pilot is <strong>{e["MAE_improvement_vs_pilot"]:.3f} wins</strong>, with a season-bootstrap 95% interval of <strong>{lo:.3f} to {hi:.3f}</strong>. {certain}</p><p>Fixed-strength nominal 80% ranges covered <strong>{e["fixed_interval_coverage"]:.1%}</strong> of evaluated outcomes. The calibrated ranges covered <strong>{e["calibrated_interval_coverage"]:.1%}</strong>. Mean width changed from <strong>{e["fixed_interval_mean_width"]:.2f}</strong> to <strong>{e["calibrated_interval_mean_width"]:.2f}</strong> wins. Better coverage may require wider ranges; compare accuracy and coverage together.</p>'

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
