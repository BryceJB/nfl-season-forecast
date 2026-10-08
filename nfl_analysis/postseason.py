"""Postseason selection with official tiebreakers through strength of schedule.

Point-ranking, net points, touchdowns and coin-toss steps are a random fallback;
its frequency is measured. Does not claim to implement every official step.
"""
import numpy as np
from analyze import TEAM_DIV

class Selector:
    def __init__(self,teams,game_counts,rng):
        self.teams=teams;self.counts=game_counts;self.rng=rng;self.fallbacks=0
        self.divs={t:TEAM_DIV[t] for t in teams}
        self.totals=game_counts.sum(axis=1)
        self.groups={d:[i for i,t in enumerate(teams) if TEAM_DIV[t]==d] for d in set(TEAM_DIV.values())}
    def choose(self,pool,w,division=False):
        wins=w.sum(axis=1); pct=wins/self.totals
        top=max(pct[i] for i in pool); tied=[i for i in pool if np.isclose(pct[i],top)]
        if len(tied)==1:return tied[0]
        return self.break_tie(tied,w,division)
    def break_tie(self,tied,w,division):
        if not division and len({self.divs[self.teams[i]] for i in tied})==1:
            return self.break_tie(tied,w,True)
        if not division and len(tied)>2:
            groups={}
            for i in tied:groups.setdefault(self.divs[self.teams[i]],[]).append(i)
            reduced=[self.choose(g,w,True) if len(g)>1 else g[0] for g in groups.values()]
            if len(reduced)<len(tied):return self.break_tie(reduced,w,False)
        counts=self.counts;wins=w.sum(axis=1);pct=wins/self.totals
        criteria=[]
        if division or len(tied)==2:
            if all(counts[i,tied].sum()>0 for i in tied):criteria.append([w[i,tied].sum()/counts[i,tied].sum() for i in tied])
        else:
            # A multi-division head-to-head sweep requires playing every tied club.
            sweep=[];swept=[]
            for i in tied:
                others=[j for j in tied if j!=i]
                if all(counts[i,j]>0 for j in others):
                    if all(w[i,j]==counts[i,j] for j in others):sweep.append(i)
                    if all(w[i,j]==0 for j in others):swept.append(i)
            if len(sweep)==1:return sweep[0]
            if swept and len(swept)<len(tied):return self.break_tie([i for i in tied if i not in swept],w,False)
        if division:
            div=self.groups[self.divs[self.teams[tied[0]]]]
            criteria.append([w[i,div].sum()/counts[i,div].sum() for i in tied])
        common=set.intersection(*[{j for j in range(len(self.teams)) if counts[i,j]>0} for i in tied])-set(tied)
        common=sorted(common)
        common_ok=common and (division or min(counts[i,common].sum() for i in tied)>=4)
        conf=self.divs[self.teams[tied[0]]][:3]
        confteams=[i for i,t in enumerate(self.teams) if TEAM_DIV[t].startswith(conf)]
        conf_metric=[w[i,confteams].sum()/counts[i,confteams].sum() for i in tied]
        common_metric=[w[i,common].sum()/counts[i,common].sum() for i in tied] if common_ok else None
        if division:
            if common_ok:criteria.append(common_metric)
            criteria.append(conf_metric)
        else:
            criteria.append(conf_metric)
            if common_ok:criteria.append(common_metric)
        # A known tie contributes half a win to standings, but is not a victory.
        victories=[np.floor(w[i]) for i in tied]
        criteria.append([np.dot(v,wins)/np.dot(v,self.totals) if v.sum() else 0 for v in victories])
        criteria.append([np.dot(counts[i],wins)/np.dot(counts[i],self.totals) for i in tied])
        for values in criteria:
            best=max(values);keep=[i for i,v in zip(tied,values) if np.isclose(v,best,rtol=1e-10,atol=1e-10)]
            if len(keep)==1:return keep[0]
            if len(keep)<len(tied):return self.break_tie(keep,w,division)
        self.fallbacks+=1
        return int(self.rng.choice(tied))
    def postseason(self,w):
        champs=[self.choose(v,w,True) for v in self.groups.values()]
        playoffs=champs.copy()
        for conf in ['AFC','NFC']:
            pool=[i for i,t in enumerate(self.teams) if TEAM_DIV[t].startswith(conf) and i not in champs]
            for _ in range(3):
                winner=self.choose(pool,w,False);playoffs.append(winner);pool.remove(winner)
        assert len(set(champs))==8 and len(set(playoffs))==14
        return champs,playoffs

def simulate(g,q,probabilities,f,year,rng):
    """probabilities: simulations x remaining games; strengths vary between draws."""
    teams=list(f.index);ix={t:i for i,t in enumerate(teams)}
    counts=np.zeros((32,32));past=np.zeros((32,32))
    season=g[g.season==year]
    for r in season.itertuples():
        h,a=ix[r.home_team],ix[r.away_team];counts[h,a]+=1;counts[a,h]+=1
        if r.week<=4:
            z=float(r.home_score>r.away_score)+.5*(r.home_score==r.away_score);past[h,a]+=z;past[a,h]+=1-z
    selector=Selector(teams,counts,rng)
    nh=len(probabilities);win_samples=np.zeros((nh,32));playoff=np.zeros((nh,32),bool);division=np.zeros_like(playoff)
    draws=rng.random(probabilities.shape)<probabilities
    indices=[(ix[r.home_team],ix[r.away_team]) for r in q.itertuples()]
    for k in range(nh):
        w=past.copy()
        for (h,a),z in zip(indices,draws[k]):w[h,a]+=z;w[a,h]+=1-z
        win_samples[k]=w.sum(axis=1);champ,qual=selector.postseason(w);division[k,champ]=True;playoff[k,qual]=True
    assert np.allclose(win_samples.sum(axis=1),len(season))
    return win_samples,playoff,division,selector.fallbacks
