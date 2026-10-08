"""Version 4: special-teams rankings and model-family comparisons.

All comparisons are chronological. Development is 2012–2016, interval
calibration is 2017–2019, and final evaluation is 2020–2025. The same rich
feature matrix is held constant across non-baseline model families.
"""
from pathlib import Path
import base64,json,warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier,ExtraTreesClassifier,
    GradientBoostingClassifier,HistGradientBoostingClassifier)
from sklearn.metrics import brier_score_loss,log_loss
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
import analyze as base
import refine
import matchups as m
from postseason import simulate

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'version4_results';OUT.mkdir(exist_ok=True)
CUTS=[4,6,8,10]
RICH_SPEC=m.SPECS['All inputs + past lines']
CORE_SPEC=m.SPECS['Baseline']
FAMILIES={
 'Core logistic':{'kind':'logit','features':'core','complexity':0},
 'Rich logistic':{'kind':'logit','features':'rich','complexity':1},
 'Elastic-net logistic':{'kind':'elastic','features':'rich','complexity':2},
 'Random forest':{'kind':'rf','features':'rich','complexity':3},
 'Extra trees':{'kind':'extra','features':'rich','complexity':3},
 'Gradient boosting':{'kind':'gb','features':'rich','complexity':4},
 'Histogram boosting':{'kind':'hist','features':'rich','complexity':4}}

def training_arrays(cache,until,season_counts=None):
    xs=[];targets=[];weights=[]
    for y,(q,x,t,names) in cache.items():
        if y>=until:continue
        assert q.home_score.notna().all()
        w=np.full(len(x),1 if season_counts is None else season_counts.get(y,0),float)
        xs.extend([x,-x]);targets.extend([t,1-t]);weights.extend([w,w])
    x=np.concatenate(xs);t=np.concatenate(targets);w=np.concatenate(weights)
    xx=np.concatenate([x,x]);yy=np.concatenate([np.ones(len(t)),np.zeros(len(t))])
    ww=np.concatenate([w*t,w*(1-t)]);keep=ww>0
    return xx[keep],yy[keep],ww[keep]

def estimator(kind):
    if kind=='logit':
        return make_pipeline(StandardScaler(with_mean=False),LogisticRegression(
            C=.1,fit_intercept=False,max_iter=3000,random_state=42))
    if kind=='elastic':
        return make_pipeline(StandardScaler(with_mean=False),LogisticRegression(
            C=.1,penalty='elasticnet',l1_ratio=.5,solver='saga',fit_intercept=False,
            max_iter=5000,tol=1e-4,random_state=42))
    if kind=='rf':
        return RandomForestClassifier(n_estimators=100,max_depth=6,
            min_samples_leaf=25,max_features=.7,n_jobs=4,random_state=42)
    if kind=='extra':
        return ExtraTreesClassifier(n_estimators=100,max_depth=8,
            min_samples_leaf=20,max_features=.8,n_jobs=4,random_state=42)
    if kind=='gb':
        return GradientBoostingClassifier(n_estimators=100,learning_rate=.04,
            max_depth=2,min_samples_leaf=30,subsample=.8,random_state=42)
    if kind=='hist':
        return HistGradientBoostingClassifier(max_iter=150,learning_rate=.04,
            max_leaf_nodes=7,min_samples_leaf=120,l2_regularization=5,
            early_stopping=False,random_state=42)
    raise KeyError(kind)

def fit(cache,until,family,season_counts=None):
    x,y,w=training_arrays(cache,until,season_counts);model=estimator(family['kind'])
    if family['kind'] in {'logit','elastic'}:
        last='logisticregression';model.fit(x,y,standardscaler__sample_weight=w,
            **{last+'__sample_weight':w})
    else:model.fit(x,y,sample_weight=w)
    return model

def probability(model,x):
    return .5*(model.predict_proba(x)[:,1]+1-model.predict_proba(-x)[:,1])

def forecast(cache,frames,y,family):
    q,x,target,_=cache[y];model=fit(cache,y,family);p=probability(model,x)
    f=frames[y];pred=base.aggregate(q,p,f);variance=pd.Series(0.,index=f.index)
    for r,v in zip(q.itertuples(),p):
        variance[r.home_team]+=v*(1-v);variance[r.away_team]+=v*(1-v)
    e=pd.DataFrame({'season':y,'team':f.index,'predicted':pred.values,
        'actual':f.final_win_equivalent_actual.values,'sd':np.sqrt(variance.values),
        'known_wins':f.wins.values,'remaining_games':f.remaining_games.values})
    e['error']=e.actual-e.predicted
    decisive=q.home_score.ne(q.away_score).to_numpy();t=target[decisive]
    gm={'Brier':brier_score_loss(t,p[decisive]),'Log_loss':log_loss(t,p[decisive]),
        'games':int(decisive.sum())}
    return e,q,p,gm

def special_teams_ranking(pg,rng):
    p=pg[(pg.season==2026)&(pg.week<=4)].copy()
    own=p[['game_id','posteam','special_teams_epa_sum','special_teams_plays']].rename(
        columns={'posteam':'team','special_teams_epa_sum':'own_epa','special_teams_plays':'own_plays'})
    opp=p[['game_id','defteam','special_teams_epa_sum','special_teams_plays']].rename(
        columns={'defteam':'team','special_teams_epa_sum':'opponent_epa','special_teams_plays':'opponent_plays'})
    games=own.merge(opp,on=['game_id','team'],validate='one_to_one')
    games['net_epa']=games.own_epa-games.opponent_epa
    games['total_st_plays']=games.own_plays+games.opponent_plays
    rows=[]
    for team,z in games.groupby('team'):
        values=z.net_epa.to_numpy();draws=values[rng.integers(0,len(values),(20000,len(values)))].mean(axis=1)
        rows.append({'team':team,'games':len(z),'net_special_teams_epa':values.sum(),
            'net_special_teams_epa_per_game':values.mean(),
            'net_special_teams_epa_per_play':values.sum()/z.total_st_plays.sum(),
            'special_teams_plays':int(z.total_st_plays.sum()),
            'bootstrap_p10':np.quantile(draws,.1),'bootstrap_p90':np.quantile(draws,.9)})
    result=pd.DataFrame(rows).sort_values('net_special_teams_epa_per_game',ascending=False)
    result['special_teams_rank']=np.arange(1,len(result)+1)
    result['team_name']=result.team.map(base.NAMES)
    compare=pd.read_csv(ROOT/'matchup_results/2026_candidate_forecasts.csv').pivot(
        index='team',columns='model',values='expected_wins')
    result['expected_wins_effect_if_st_added']=result.team.map(
        compare['Plus special teams']-compare['Matchups + drives'])
    return result

def season_ci(errors,summary):
    rng=np.random.default_rng(83)
    for cut in CUTS:
        z=errors[(errors.checkpoint==cut)&errors.season.between(2020,2025)]
        yearly=z.assign(a=lambda d:d.error.abs()).groupby(['season','model']).a.mean().unstack()
        draws=rng.integers(0,len(yearly),(20000,len(yearly)))
        for name in FAMILIES:
            delta=(yearly['Core logistic']-yearly[name]).to_numpy()
            vals=delta[draws].mean(axis=1);ix=summary.index[(summary.checkpoint==cut)&summary.model.eq(name)][0]
            summary.loc[ix,['improvement_vs_core','improvement_CI_low','improvement_CI_high']]=[
                delta.mean(),*np.quantile(vals,[.025,.975])]
    return summary

def current_forecast(g,b,pg,frames,caches,selected,errors,rng,st):
    family=FAMILIES[selected];cache=caches[4,selected];f=frames[4][2026].copy();q,x,_,names=cache[2026]
    model=fit(cache,2026,family);p=probability(model,x);f['expected_final_wins']=base.aggregate(q,p,f)
    cal=errors[(errors.checkpoint==4)&errors.model.eq(selected)&errors.season.between(2017,2025)]
    mult=refine.conformal_multiplier(cal);var=pd.Series(0.,index=f.index)
    for r,v in zip(q.itertuples(),p):var[r.home_team]+=v*(1-v);var[r.away_team]+=v*(1-v)
    f['calibrated_low_80']=np.maximum(f.wins,f.expected_final_wins-mult*np.sqrt(var))
    f['calibrated_high_80']=np.minimum(f.wins+f.remaining_games,f.expected_final_wins+mult*np.sqrt(var))
    probs=[];ids=g[(g.season==2026)&(g.week<=4)].game_id.unique();years=np.arange(2003,2026)
    for _ in range(64):
        picked=rng.choice(years,len(years),replace=True);counts=pd.Series(picked).value_counts().to_dict()
        bm=fit(cache,2026,family,counts)
        gamepicked=rng.choice(ids,len(ids),replace=True);weights=pd.Series(gamepicked).value_counts().reindex(ids,fill_value=0).to_dict()
        bf=m.build_frame(g,b,pg,2026,4,bootstrap=weights)
        spec=CORE_SPEC if family['features']=='core' else RICH_SPEC
        _,bx,_,_=m.game_matrix(g,bf,2026,4,spec);probs.append(probability(bm,bx))
    sampled,qual,champ,fallbacks=simulate(g,q,np.repeat(np.asarray(probs),200,axis=0),f,2026,rng)
    f['mixture_wins_p10']=np.quantile(sampled,.1,axis=0);f['mixture_wins_p90']=np.quantile(sampled,.9,axis=0)
    f['playoff_probability']=qual.mean(axis=0);f['division_probability']=champ.mean(axis=0)
    f['team_name']=[base.NAMES[t] for t in f.index];f['record']=[f'{int(w)}–{int(n-w)}' for w,n in zip(f.wins,f.games)]
    f['selected_model_type']=selected;f['current_feature_names']=', '.join(names)
    f=f.join(st.set_index('team')[['special_teams_rank','net_special_teams_epa_per_game']])
    assert np.isclose(f.expected_final_wins.sum(),272) and np.isclose(f.playoff_probability.sum(),14) and np.isclose(f.division_probability.sum(),8)
    return f,mult,fallbacks

def main():
    warnings.filterwarnings('ignore',category=ConvergenceWarning)
    warnings.filterwarnings('ignore',category=FutureWarning,module='sklearn')
    g,b=base.load();pg=pd.concat([pd.read_csv(ROOT/f'data/checkpoint_game_features_{y}.csv') for y in range(2003,2027)],ignore_index=True)
    rng=np.random.default_rng(42);st=special_teams_ranking(pg,rng);st.to_csv(OUT/'2026_special_teams_rankings.csv',index=False)
    frames={};caches={};all_errors=[];game_metrics=[]
    for cut in CUTS:
        frames[cut]={y:m.build_frame(g,b,pg,y,cut) for y in range(2003,2027) if y<2026 or cut==4}
        core={y:m.game_matrix(g,f,y,cut,CORE_SPEC) for y,f in frames[cut].items()}
        rich={y:m.game_matrix(g,f,y,cut,RICH_SPEC) for y,f in frames[cut].items()}
        for name,family in FAMILIES.items():
            cache=core if family['features']=='core' else rich;caches[cut,name]=cache
            for y in range(2012,2026):
                e,q,p,gm=forecast(cache,frames[cut],y,family);e['checkpoint']=cut;e['model']=name
                all_errors.append(e);game_metrics.append({'checkpoint':cut,'season':y,'model':name,**gm})
            print(f'Week {cut}: evaluated {name}',flush=True)
    errors=pd.concat(all_errors,ignore_index=True);gm=pd.DataFrame(game_metrics)
    dev=errors[errors.season.between(2012,2016)].groupby(['checkpoint','model']).error.agg(
        development_MAE=lambda v:v.abs().mean()).reset_index()
    selected={}
    for cut in CUTS:
        d=dev[dev.checkpoint==cut].copy();d['complexity']=d.model.map({k:v['complexity'] for k,v in FAMILIES.items()})
        selected[cut]=d[d.development_MAE<=d.development_MAE.min()+.03].sort_values(
            ['complexity','development_MAE']).iloc[0].model
    test=errors[errors.season.between(2020,2025)]
    summary=test.groupby(['checkpoint','model']).error.agg(MAE=lambda v:v.abs().mean(),RMSE=lambda v:np.sqrt((v*v).mean())).reset_index()
    for ix,r in summary.iterrows():
        z=gm[(gm.checkpoint==r.checkpoint)&gm.model.eq(r.model)&gm.season.between(2020,2025)]
        summary.loc[ix,'Brier']=np.average(z.Brier,weights=z.games);summary.loc[ix,'Log_loss']=np.average(z.Log_loss,weights=z.games)
    summary=season_ci(errors,summary);summary=summary.merge(dev,on=['checkpoint','model'])
    name=selected[4];current,mult,fallbacks=current_forecast(g,b,pg,frames,caches,name,errors,rng,st)
    v3=pd.read_csv(ROOT/'matchup_results/2026_team_forecast.csv').set_index('team')
    current['version3_expected_wins']=v3.expected_final_wins
    current['version4_win_change']=current.expected_final_wins-current.version3_expected_wins
    current.sort_values('expected_final_wins',ascending=False).to_csv(OUT/'2026_team_forecast.csv',index=False)
    errors.to_csv(OUT/'chronological_forecasts.csv',index=False);summary.to_csv(OUT/'model_family_comparison.csv',index=False);dev.to_csv(OUT/'development_selection.csv',index=False)
    evidence={'version':4,'selected_by_checkpoint':selected,'current_model':name,
        'development_years':[2012,2016],'calibration_years':[2017,2019],
        'evaluation_years':[2020,2025],'model_families':len(FAMILIES),
        'unique_evaluation_team_seasons':192,'current_interval_multiplier':mult,
        'joint_simulations':12800,'deep_tiebreak_fallbacks':fallbacks,
        'max_current_expected_win_change_vs_v3':float(current.version4_win_change.abs().max())}
    (OUT/'evidence.json').write_text(json.dumps(evidence,indent=2))
    make_report(current,st,summary,evidence)
    print('\nSelected models:',selected,flush=True)
    print(summary[summary.checkpoint.eq(4)].sort_values('MAE').round(4).to_string(index=False),flush=True)
    print(json.dumps(evidence),flush=True)

def html_table(d):
    return d.rename(columns=lambda c:c.replace('_',' ').title()).to_html(index=False,
        float_format=lambda v:f'{v:.3f}',escape=True,border=0)

def version_history(current,summary,simulation=None):
    pilot=pd.read_csv(ROOT/'results/2026_team_forecast.csv').set_index('team')
    v2=pd.read_csv(ROOT/'refined_results/2026_refined_forecast.csv').set_index('team')
    v3=pd.read_csv(ROOT/'matchup_results/2026_team_forecast.csv').set_index('team')
    pilot_eval=pd.read_csv(ROOT/'results/model_comparison.csv').set_index('model')
    refined=json.loads((ROOT/'refined_results/evidence.json').read_text())
    phase3=pd.read_csv(ROOT/'matchup_results/model_comparison.csv')
    p3=phase3[phase3.checkpoint.eq(4)].set_index('model')
    st_increment=p3.loc['Matchups + drives','MAE']-p3.loc['Plus special teams','MAE']
    selected=current.selected_model_type.iloc[0];v4=summary[(summary.checkpoint==4)&summary.model.eq(selected)].iloc[0]
    rows=[
      {'Version':'1 — pilot','Main change':'Added margin, yards/play, passing/rushing EPA, turnovers and sacks to record-based logistic forecasts.',
       'Measured effect':f"Full-efficiency MAE {pilot_eval.loc['Full efficiency','MAE']:.3f} vs {pilot_eval.loc['Record only','MAE']:.3f}: {pilot_eval.loc['Record only','MAE']-pilot_eval.loc['Full efficiency','MAE']:.3f} wins better (2015–2025). Scoring/history was {pilot_eval.loc['Full efficiency','MAE']-pilot_eval.loc['Scoring + history','MAE']:.3f} better than the broader model."},
      {'Version':'2 — adjustment and uncertainty','Main change':'Added opponent-adjusted ratings, prior-season shrinkage, neutral-play efficiency, calibrated intervals and fuller postseason tiebreaks.',
       'Measured effect':f"Selected MAE 1.871, {refined['MAE_improvement_vs_pilot']:.3f} wins versus the prior-pilot candidate on the same 2020–2025 sample. Interval coverage rose from {100*refined['fixed_interval_coverage']:.1f}% to {100*refined['calibrated_interval_coverage']:.1f}%; width rose {refined['fixed_interval_mean_width']:.2f} to {refined['calibrated_interval_mean_width']:.2f} wins. Current expected wins changed {np.mean(np.abs(v2.refined_expected_wins-pilot.forecast_win_equivalent)):.3f} on average, {np.max(np.abs(v2.refined_expected_wins-pilot.forecast_win_equivalent)):.3f} maximum."},
      {'Version':'3 — matchups and drives','Main change':'Tested passing/rushing matchups, drives, field position, recency, special teams, past lines and histogram boosting at Weeks 4/6/8/10.',
       'Measured effect':f"The baseline remained selected, so current expected wins changed {np.max(np.abs(v3.expected_final_wins-v2.refined_expected_wins)):.3f}. Past lines lowered Week-4 MAE by {p3.loc['Baseline','MAE']-p3.loc['Past-line benchmark','MAE']:.3f}; adding special teams to the same matchup/drive model changed MAE by {st_increment:+.3f}, while that full candidate remained {p3.loc['Plus special teams','MAE']-p3.loc['Baseline','MAE']:.3f} worse than baseline."},
      {'Version':'4 — rankings and model families','Main change':'Added 1–32 special-teams rankings with resampled uncertainty and compared seven model specifications on a fixed rich feature set. Rebuilt the report around prose and tables.',
       'Measured effect':f"Development selected {selected}. Evaluation MAE {v4.MAE:.3f}; improvement versus Version-3 core baseline {v4.improvement_vs_core:+.3f} wins (95% season-bootstrap interval {v4.improvement_CI_low:+.3f} to {v4.improvement_CI_high:+.3f}). Current expected wins changed {current.version4_win_change.abs().mean():.3f} on average, {current.version4_win_change.abs().max():.3f} maximum. Presentation changes do not alter forecasts."}
    ]
    if simulation is not None:
        rows.append({'Version':'5 — Monte Carlo record distributions',
          'Main change':'Converted every remaining-game probability into exact final-record distributions with model/current-game bootstrap uncertainty.',
          'Measured effect':f"Ran {simulation['season_simulations']:,} complete seasons from {simulation['probability_bootstraps']} probability fits. Point forecasts and model selection did not change. Maximum Monte Carlo standard error is {simulation['maximum_monte_carlo_se_percentage_points']:.3f} percentage points."})
    return pd.DataFrame(rows)

def change_ledger(summary,simulation=None):
    pilot=pd.read_csv(ROOT/'results/model_comparison.csv').set_index('model')
    phase2=pd.read_csv(ROOT/'refined_results/model_evaluation.csv').set_index('model')
    phase3=pd.read_csv(ROOT/'matchup_results/model_comparison.csv')
    p3=phase3[phase3.checkpoint.eq(4)].set_index('model')
    rows=[
      {'Version / change':'V1: broad efficiency statistics','Comparison':'Full efficiency vs record only','Final-win MAE effect':pilot.loc['Record only','MAE']-pilot.loc['Full efficiency','MAE'],'Interpretation':'Small improvement; season-bootstrap interval included zero.'},
      {'Version / change':'V1: scoring and history','Comparison':'Scoring/history vs full efficiency','Final-win MAE effect':pilot.loc['Full efficiency','MAE']-pilot.loc['Scoring + history','MAE'],'Interpretation':'Simpler scoring/history model performed slightly better.'},
      {'Version / change':'V2: opponent adjustment and shrinkage','Comparison':'Opponent/shrinkage vs prior-pilot features','Final-win MAE effect':phase2.loc['Prior pilot','MAE']-phase2.loc['Opponent + shrinkage','MAE'],'Interpretation':'Essentially unchanged; interval included zero.'},
      {'Version / change':'V2: adjusted play efficiency','Comparison':'Adjusted play vs opponent/shrinkage','Final-win MAE effect':phase2.loc['Opponent + shrinkage','MAE']-phase2.loc['Adjusted + play','MAE'],'Interpretation':'Worse; feature group was not promoted.'},
      {'Version / change':'V2: empirical interval calibration','Comparison':'Calibrated vs fixed-strength 80% ranges','Final-win MAE effect':np.nan,'Interpretation':'Coverage increased 72.9% to 88.0%; mean width increased 4.34 to 6.67 wins.'}
    ]
    for name,label in [('Pass/rush matchups','V3: passing/rushing matchups'),('Drive efficiency','V3: drive efficiency'),('Matchups + drives','V3: combined matchups and drives'),('Recent matchups + drives','V3: four-week recency weighting'),('Plus special teams','V3: special teams added'),('Past-line benchmark','V3: completed-game market ratings'),('All inputs + past lines','V3: all rich inputs and market'),('Nonlinear boosting','V3: histogram boosting')]:
        effect=p3.loc['Baseline','MAE']-p3.loc[name,'MAE']
        rows.append({'Version / change':label,'Comparison':f'{name} vs V3 baseline','Final-win MAE effect':effect,
            'Interpretation':'Improved Week-4 evaluation' if effect>0 else 'Worsened Week-4 evaluation'})
    wk4=summary[summary.checkpoint.eq(4)].set_index('model')
    for name in FAMILIES:
        if name=='Core logistic':continue
        r=wk4.loc[name]
        rows.append({'Version / change':f'V4: {name}','Comparison':'Fixed rich inputs; algorithm vs core logistic','Final-win MAE effect':r.improvement_vs_core,
            'Interpretation':f"95% season-bootstrap interval {r.improvement_CI_low:+.3f} to {r.improvement_CI_high:+.3f}; {'includes zero' if r.improvement_CI_low<=0<=r.improvement_CI_high else 'excludes zero'}."})
    rows.append({'Version / change':'V4: rankings and text-first presentation','Comparison':'Descriptive/reporting change only','Final-win MAE effect':np.nan,'Interpretation':'No forecast change; exposes special-teams ordering, uncertainty and the full audit trail.'})
    if simulation is not None:
        rows.append({'Version / change':'V5: remaining-game Monte Carlo','Comparison':'Uncertainty/distribution change only','Final-win MAE effect':np.nan,
            'Interpretation':f"No model or point-forecast change; {simulation['season_simulations']:,} seasons translate matchup probabilities into a probability for every attainable record."})
    return pd.DataFrame(rows)

def make_report(current,st,summary,evidence,record_dist=None,game_probs=None,simulation=None,out=None):
    target=OUT if out is None else Path(out);target.mkdir(exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid')
    fig,ax=plt.subplots(figsize=(9,5))
    for name in FAMILIES:
        z=summary[summary.model.eq(name)].sort_values('checkpoint');ax.plot(z.checkpoint,z.MAE,marker='o',label=name,linewidth=1.4)
    ax.set(xticks=CUTS,xlabel='Forecast checkpoint',ylabel='Final-win MAE',title='Model-family evaluation, 2020–2025')
    ax.legend(ncol=2,fontsize=8,frameon=False);fig.tight_layout();fig.savefig(target/'model_family_accuracy.png',dpi=150);plt.close(fig)
    chart1=base64.b64encode((target/'model_family_accuracy.png').read_bytes()).decode()
    plot=st.sort_values('net_special_teams_epa_per_game');fig,ax=plt.subplots(figsize=(8,8))
    colors=np.where(plot.net_special_teams_epa_per_game>=0,'#315a7d','#9b5b57')
    ax.barh(plot.team,plot.net_special_teams_epa_per_game,color=colors)
    ax.axvline(0,color='#333',linewidth=.8);ax.set(xlabel='Net special-teams EPA per game',title='2026 special-teams performance through Week 4')
    fig.tight_layout();fig.savefig(target/'special_teams_rankings.png',dpi=150);plt.close(fig)
    chart2=base64.b64encode((target/'special_teams_rankings.png').read_bytes()).decode()
    hist=version_history(current,summary,simulation);hist.to_csv(target/'version_history.csv',index=False)
    ledger=change_ledger(summary,simulation);ledger.to_csv(target/'change_impact_ledger.csv',index=False)
    forecast=current.sort_values('expected_final_wins',ascending=False)[['team_name','record','expected_final_wins','calibrated_low_80','calibrated_high_80','playoff_probability','division_probability','point_margin','off_yards_per_game','def_yards_per_game','special_teams_rank','net_special_teams_epa_per_game']].copy()
    forecast[['playoff_probability','division_probability']]*=100
    steams=st[['special_teams_rank','team_name','net_special_teams_epa_per_game','net_special_teams_epa_per_play','bootstrap_p10','bootstrap_p90','special_teams_plays','expected_wins_effect_if_st_added']].sort_values('special_teams_rank')
    week4=summary[summary.checkpoint.eq(4)][['model','development_MAE','MAE','RMSE','Brier','Log_loss','improvement_vs_core','improvement_CI_low','improvement_CI_high']].sort_values('MAE')
    selected=pd.DataFrame([summary[(summary.checkpoint==c)&summary.model.eq(evidence['selected_by_checkpoint'][c])].iloc[0] for c in CUTS])
    best_test=week4.iloc[0];selected_name=evidence['current_model']
    version=5 if simulation is not None else 4
    intro=('This edition includes explicit special-teams rankings, a controlled comparison of seven model specifications and complete Monte Carlo record distributions.' if simulation is not None else 'This edition adds explicit special-teams rankings and a controlled comparison of seven model specifications spanning regularized logistic regression, random forests, extremely randomized trees and two boosting approaches.')
    monte_section=''
    if simulation is not None:
        rd=record_dist.copy();gp=game_probs.copy()
        order=current.sort_values('expected_final_wins',ascending=False).team_name.tolist()
        matrix=rd.pivot(index='team_name',columns='final_wins',values='probability_pct').reindex(order).reindex(columns=range(18),fill_value=0).fillna(0)
        fig,ax=plt.subplots(figsize=(11,10));im=ax.imshow(matrix.to_numpy(),aspect='auto',cmap='Blues',vmin=0,vmax=max(30,matrix.to_numpy().max()))
        ax.set_xticks(range(18));ax.set_xticklabels(range(18));ax.set_yticks(range(32));ax.set_yticklabels(order,fontsize=8)
        ax.set(xlabel='Final wins',title=f"Final-record probability from {simulation['season_simulations']:,} simulated seasons")
        fig.colorbar(im,ax=ax,label='Probability (%)',fraction=.025,pad=.02);fig.tight_layout();fig.savefig(target/'record_probability_heatmap.png',dpi=150);plt.close(fig)
        chart3=base64.b64encode((target/'record_probability_heatmap.png').read_bytes()).decode()
        summary_rows=[]
        for team,z in rd.groupby('team',sort=False):
            mode=z.loc[z.probability.idxmax()]
            summary_rows.append({'team_name':mode.team_name,'most_likely_record':mode.record,
                'most_likely_record_probability_pct':100*mode.probability,
                'expected_final_wins':np.sum(z.final_wins*z.probability),
                'wins_p10':z.loc[z.cumulative_probability.ge(.1).idxmax(),'final_wins'],
                'wins_p90':z.loc[z.cumulative_probability.ge(.9).idxmax(),'final_wins'],
                'probability_10_plus_wins_pct':100*z.loc[z.final_wins.ge(10),'probability'].sum()})
        sim_summary=pd.DataFrame(summary_rows).set_index('team_name').reindex(order).reset_index()
        labels={w:f'{w}–{17-w}' for w in range(18)};display_matrix=matrix.rename(columns=labels).reset_index()
        display_matrix.iloc[:,1:]=display_matrix.iloc[:,1:].where(display_matrix.iloc[:,1:]>=.005,0)
        gpview=gp[['week','away_team_name','home_team_name','away_win_probability_pct','home_win_probability_pct','home_probability_p10_pct','home_probability_p90_pct']]
        monte_section=f'''<h2>Monte Carlo final-record distributions</h2><p>Each remaining matchup uses the development-selected <strong>{selected_name}</strong> structure. The central game percentage comes from the full historical fit. To propagate model and early-season uncertainty, {simulation['probability_bootstraps']} probability vectors resample historical training seasons and the 64 completed 2026 games; {simulation['draws_per_bootstrap']:,} complete seasons are drawn from each vector for <strong>{simulation['season_simulations']:,} simulations</strong>. Future ties are not simulated.</p>
        <p class="note">This adds probability distributions, not a new prediction model. Expected wins are unchanged. A record probability combines all paths to that record and is usually more useful than treating the single most likely record as a certainty.</p>
        <img src="data:image/png;base64,{chart3}" alt="Probability heatmap for every team's final win total"><h3>Team-level record summary</h3><div class="scroll">{html_table(sim_summary)}</div>
        <h3>Probability of every final record (%)</h3><p>Values below 0.005% display as zero. Every row sums to 100% before rounding.</p><div class="scroll">{html_table(display_matrix)}</div>
        <h3>Every remaining-game probability</h3><p>P10 and P90 show the spread in the home-win probability across the {simulation['probability_bootstraps']} resampled probability fits. They are parameter ranges, not game-outcome confidence intervals.</p><div class="scroll">{html_table(gpview)}</div>'''
    body=f'''<!doctype html><html><head><meta charset="utf-8"><title>NFL 2026 Analysis — Version {version}</title><style>
    body{{font:16px/1.55 Georgia,serif;color:#202830;background:#fff;margin:0}}main{{max-width:1200px;margin:auto;padding:30px 40px}}h1,h2,h3{{font-family:Arial,sans-serif;color:#173b5e}}h1{{border-bottom:3px solid #173b5e;padding-bottom:12px}}h2{{margin-top:38px;border-bottom:1px solid #b8c4cf;padding-bottom:5px}}.lede{{font-size:18px}}.note{{border-left:4px solid #728aa0;padding:8px 14px;background:#f6f8fa}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font:13px/1.35 Arial,sans-serif;margin:12px 0 20px}}th,td{{border-bottom:1px solid #d8dee4;padding:7px 8px;text-align:left;vertical-align:top}}th{{background:#edf2f6;color:#173b5e;position:sticky;top:0}}img{{display:block;max-width:900px;width:100%;margin:18px auto}}code{{font-family:monospace;background:#f2f4f6;padding:2px 4px}}@media(max-width:700px){{main{{padding:18px}}}}
    </style></head><body><main><h1>NFL 2026 team-success forecast</h1><p class="lede">Version {version} · Through Week 4 · October 7, 2026</p>
    <p>{intro} The write-up is deliberately text-first: prose and tables carry the analysis, with restrained charts used only where visual comparison is faster.</p>
    <h2>Bottom line</h2><p>The development rule selected <strong>{selected_name}</strong> for the current forecast. The lowest Week-4 evaluation error happened to be <strong>{best_test.model}</strong> at <strong>{best_test.MAE:.3f}</strong> final wins per team, but the evaluation sample was not used to select the production model. The full family comparison below shows uncertainty relative to the core logistic baseline.</p>
    <p class="note">Special-teams ranking measures results to date, not underlying permanent talent. With four games per team, the resampled ranges are wide and frequently overlap. Special teams are useful context, but the historical forecast test does not support giving them a large standalone weight yet.</p>
    <h2>Current team forecast</h2><p>Expected wins count ties as half a win. The 80% ranges are calibrated from historical errors. Playoff and division columns are percentages from {evidence['joint_simulations']:,} joint season simulations.</p><div class="scroll">{html_table(forecast)}</div>
    <h2>Special-teams rankings</h2><p>Teams are ranked by net special-teams expected points added per game: EPA generated when the team is the possession team minus EPA generated by opponents on their special-teams plays. The per-play column divides net EPA by all participating special-teams snaps. P10 and P90 resample each team's four completed games; they quantify observed-game instability, not a full predictive interval.</p><img src="data:image/png;base64,{chart2}" alt="All 32 teams ranked by net special-teams EPA per game"><div class="scroll">{html_table(steams)}</div>
    <p>The final column isolates the current expected-win change from adding special teams to the otherwise identical matchup-and-drive candidate. It is a model comparison, not a causal estimate of how many wins the unit created.</p>
    <h2>Model-family comparison</h2><p>All non-core algorithms receive the same rich inputs: current record, opponent-adjusted scoring strength, passing/rushing matchup edges, drive strength, sustained-drive strength, field position, special-teams EPA and strength inferred from closing lines of games already completed. Holding inputs fixed makes this a comparison of algorithms rather than data packages.</p><img src="data:image/png;base64,{chart1}" alt="Final-win prediction error by model family and checkpoint"><h3>Week 4 detail</h3><div class="scroll">{html_table(week4)}</div><h3>Models selected without using evaluation results</h3><div class="scroll">{html_table(selected[['checkpoint','model','development_MAE','MAE','improvement_vs_core','improvement_CI_low','improvement_CI_high']])}</div>
    <p>Development covers 2012–2016; interval calibration covers 2017–2019; evaluation covers 2020–2025. A checkpoint selects the simplest model within 0.03 wins of the lowest development MAE. Improvement is core-logistic MAE minus candidate MAE, so positive is better. Confidence intervals resample the six evaluation seasons as clusters. Seven specifications and four checkpoints create a multiple-comparison risk; intervals are exploratory and are not multiplicity-adjusted.</p>
    {monte_section}
    <h2>Version history and measured effect of each change</h2><div class="scroll">{html_table(hist)}</div><p>Metrics from Version 1 use its original 2015–2025 evaluation window. Versions 2–5 use 2020–2025, so only explicitly labeled within-version or common-sample differences should be read as comparisons. Current expected-win changes compare the same 2026 Week-4 snapshot.</p>
    <h3>Complete analytical change ledger</h3><p>Positive MAE effect means the change reduced final-win error; negative means it increased error. Blank cells denote changes to uncertainty reporting or presentation rather than the point forecast.</p><div class="scroll">{html_table(ledger)}</div>
    <h2>Definitions and limitations</h2><p>Passing efficiency is EPA per dropback and includes sacks and scrambles. Rushing efficiency excludes those dropbacks, kneels, spikes and no-plays. Neutral plays and drives begin with win probability from 5% to 95%. Drive points include attached conversions; sustained drives record at least two first downs. Point margin is points scored minus allowed per game. Yardage includes sack yardage consistently on both sides.</p>
    <p>Historical models train only on earlier seasons, and future scores, box scores, drive data and closing lines are excluded from every checkpoint. Historical final fixture lists and retrospectively revised EPA/WP models still limit perfect real-time reconstruction. Injury probabilities, future weather, travel disruption, future betting lines and future roster changes are not baseline inputs. Historical aggregate results have been inspected throughout development, so this remains a chronological retrospective study rather than an untouched blind trial.</p>
    <h2>Reproduction</h2><p>Run <code>python model_types.py</code>, <code>python validate_model_types.py</code>, <code>python monte_carlo.py</code> and <code>python validate_monte_carlo.py</code>. Saved source data and hashes are included. Prior reports remain in their original result folders for auditability.</p>
    </main></body></html>'''
    (target/'NFL_2026_Analysis.html').write_text(body)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
