"""Extract Week-4 play-level summaries from nflverse public play-by-play.

Reads complete files to avoid assumptions about record ordering. Saves compact,
auditable per-game aggregates rather than the very large source play files.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request, gzip, json, hashlib
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
COLS=['game_id','season','season_type','week','posteam','defteam','play_type',
 'qb_dropback','rush_attempt','qb_kneel','qb_spike','wp','epa',
 'success','yards_gained','pass_attempt','passer_player_id','passer_player_name',
 'yardline_100','touchdown','fumble_lost','interception','sack']
ALIASES={'OAK':'LV','SD':'LAC','STL':'LA'}

def fetch(y):
    dest=ROOT/f'data/play_features_{y}.csv'
    qdest=ROOT/f'data/qb_features_{y}.csv'
    if dest.exists() and qdest.exists():
        return {'season':y,'cached':True,'aggregate_sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
    url=f'https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.csv.gz'
    chunks=[]
    with urllib.request.urlopen(url,timeout=90) as response:
        with gzip.GzipFile(fileobj=response) as stream:
            for part in pd.read_csv(stream,usecols=COLS,chunksize=10000,low_memory=False):
                keep=(part.season_type=='REG')&(part.week<=4)
                if keep.any():chunks.append(part.loc[keep])
    d=pd.concat(chunks,ignore_index=True)
    for c in ['posteam','defteam']:d[c]=d[c].replace(ALIASES)
    d=d[((d.qb_dropback==1)|(d.rush_attempt==1))&(d.qb_kneel!=1)&(d.qb_spike!=1)&(d.play_type!='no_play')&d.epa.notna()&d.posteam.notna()&d.defteam.notna()].copy()
    d['neutral']=d.wp.between(.05,.95)
    d['neutral_plays']=d.neutral.astype(int)
    d['neutral_epa_sum']=np.where(d.neutral,d.epa,0)
    d['neutral_success_sum']=np.where(d.neutral,d.success,0)
    d['neutral_yards_sum']=np.where(d.neutral,d.yards_gained,0)
    d['neutral_explosive_sum']=(d.neutral&(((d.qb_dropback==1)&(d.yards_gained>=20))|((d.rush_attempt==1)&(d.yards_gained>=10)))).astype(int)
    d['pass_plays']=(d.neutral&(d.qb_dropback==1)).astype(int)
    d['pass_epa_sum']=np.where(d.pass_plays==1,d.epa,0)
    d['rush_plays']=(d.neutral&(d.rush_attempt==1)&(d.qb_dropback!=1)).astype(int)
    d['rush_epa_sum']=np.where(d.rush_plays==1,d.epa,0)
    d['plays']=1
    d['redzone_plays']=(d.neutral&(d.yardline_100<=20)).astype(int)
    d['redzone_epa_sum']=np.where(d.redzone_plays==1,d.epa,0)
    cols=['plays','neutral_plays','neutral_epa_sum','neutral_success_sum','neutral_yards_sum','neutral_explosive_sum','pass_plays','pass_epa_sum','rush_plays','rush_epa_sum','redzone_plays','redzone_epa_sum']
    agg=d.groupby(['season','week','game_id','posteam','defteam'])[cols].sum().reset_index()
    agg.to_csv(dest,index=False)
    qb=d[d.qb_dropback==1].copy()
    qb=qb.groupby(['season','posteam','passer_player_id','passer_player_name'],dropna=False).agg(dropbacks=('plays','sum'),epa_sum=('epa','sum'),last_week=('week','max')).reset_index()
    qb.to_csv(qdest,index=False)
    print(f'{y}: {len(agg)} team-game summaries, {int(agg.neutral_plays.sum())} neutral plays',flush=True)
    return {'season':y,'source_url':url,'definition':'REG week <= 4; offensive rush/dropback excluding kneels, spikes and no-plays; neutral pre-play WP 0.05–0.95','aggregate_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'team_games':len(agg),'neutral_plays':int(agg.neutral_plays.sum())}

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:r=list(pool.map(fetch,range(2003,2027)))
    (ROOT/'play_feature_manifest.json').write_text(json.dumps({'extracted_as_of':'2026-10-07','files':r},indent=2))
