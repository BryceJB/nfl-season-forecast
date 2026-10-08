"""Checkpoint-ready game summaries: passing/rushing, drives and special teams.

Extracts only regular-season weeks 1–10. Reads whole gzip files without assuming
row ordering; preserves compact per-drive inputs and per-game aggregates.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request,gzip,json,hashlib
import pandas as pd
import numpy as np
from fetch_play_features import ALIASES

ROOT=Path(__file__).resolve().parent
COLS=['game_id','season','season_type','week','play_id','posteam','defteam','play_type',
 'qb_dropback','rush_attempt','qb_kneel','qb_spike','wp','epa','success','yards_gained',
 'yardline_100','fixed_drive','posteam_score','posteam_score_post','first_down_rush',
 'first_down_pass','first_down_penalty','field_goal_attempt','punt_attempt',
 'kickoff_attempt','extra_point_attempt']

def fetch(y):
    path=ROOT/f'data/checkpoint_game_features_{y}.csv';drpath=ROOT/f'data/drive_inputs_{y}.csv'
    url=f'https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.csv.gz'
    cached=pd.read_csv(path,nrows=1) if path.exists() else pd.DataFrame()
    if drpath.exists() and 'extraction_version' in cached.columns and cached.extraction_version.eq(2).all():
        return {'season':y,'source_url':url,'cached':True,'game_summary_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'drive_summary_sha256':hashlib.sha256(drpath.read_bytes()).hexdigest()}
    parts=[]
    with urllib.request.urlopen(url,timeout=90) as r:
        with gzip.GzipFile(fileobj=r) as s:
            for p in pd.read_csv(s,usecols=COLS,chunksize=10000,low_memory=False):
                keep=(p.season_type=='REG')&(p.week<=10)
                if keep.any():parts.append(p[keep])
    d=pd.concat(parts,ignore_index=True)
    for c in ['posteam','defteam']:d[c]=d[c].replace(ALIASES)
    d=d[d.posteam.notna()&d.defteam.notna()].sort_values(['game_id','play_id']).copy()
    valid=((d.qb_dropback==1)|(d.rush_attempt==1))&(d.qb_kneel!=1)&(d.qb_spike!=1)&d.play_type.ne('no_play')&d.epa.notna()
    neutral=valid&d.wp.between(.05,.95)
    d['valid_offense']=valid.astype(int)
    d['neutral_plays']=neutral.astype(int)
    for name,mask in [('pass',neutral&(d.qb_dropback==1)),('rush',neutral&(d.rush_attempt==1)&(d.qb_dropback!=1))]:
        d[name+'_plays']=mask.astype(int);d[name+'_epa_sum']=np.where(mask,d.epa,0)
        d[name+'_success_sum']=np.where(mask,d.success,0)
        threshold=20 if name=='pass' else 10
        d[name+'_explosive_sum']=(mask&(d.yards_gained>=threshold)).astype(int)
    st=(d.field_goal_attempt.eq(1)|d.punt_attempt.eq(1)|d.kickoff_attempt.eq(1)|d.extra_point_attempt.eq(1))&d.epa.notna()&d.play_type.ne('no_play')
    d['special_teams_epa_sum']=np.where(st,d.epa,0)
    d['special_teams_plays']=st.astype(int)
    keys=['season','week','game_id','posteam','defteam']
    cols=['valid_offense','neutral_plays','pass_plays','pass_epa_sum','pass_success_sum','pass_explosive_sum','rush_plays','rush_epa_sum','rush_success_sum','rush_explosive_sum','special_teams_epa_sum','special_teams_plays']
    agg=d.groupby(keys)[cols].sum().reset_index()
    # Remove kickoff rows before defining the start of an offensive possession.
    poss=d[d.fixed_drive.notna()&d.kickoff_attempt.ne(1)].copy()
    poss['first_downs']=poss[['first_down_rush','first_down_pass','first_down_penalty']].fillna(0).sum(axis=1)
    drives=poss.groupby(keys+['fixed_drive']).agg(start_wp=('wp','first'),start_yardline=('yardline_100','first'),start_points=('posteam_score','first'),max_points=('posteam_score_post','max'),valid_offense=('valid_offense','sum'),first_downs=('first_downs','sum')).reset_index()
    drives=drives[drives.valid_offense>0].copy()
    drives['drive_points']=(drives.max_points-drives.start_points).clip(lower=0)
    drives['neutral_drive']=drives.start_wp.between(.05,.95)
    drives['sustained_drive']=(drives.first_downs>=2).astype(int)
    drives.to_csv(drpath,index=False)
    n=drives[drives.neutral_drive].copy();n['drives']=1
    da=n.groupby(keys).agg(drives=('drives','sum'),drive_points=('drive_points','sum'),drive_start_yardline_sum=('start_yardline','sum'),sustained_drives=('sustained_drive','sum')).reset_index()
    agg=agg.merge(da,on=keys,how='left',validate='one_to_one').fillna({'drives':0,'drive_points':0,'drive_start_yardline_sum':0,'sustained_drives':0})
    agg['extraction_version']=2
    agg.to_csv(path,index=False)
    print(f'{y}: {len(agg)} game rows, {len(drives)} offensive drives',flush=True)
    return {'season':y,'source_url':url,'game_summary_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'drive_summary_sha256':hashlib.sha256(drpath.read_bytes()).hexdigest(),'game_rows':len(agg),'offensive_drives':len(drives)}

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(fetch,range(2003,2027)))
    (ROOT/'checkpoint_feature_manifest.json').write_text(json.dumps({'retrieved_date':'2026-10-07','maximum_historical_week':10,'current_week':4,'definitions':'neutral plays/drives: pre-play/start WP .05–.95; exclude kneels/spikes/no-plays from offensive efficiency; drive scoring includes conversions attached to the drive; sustained: >=2 first downs','files':results},indent=2))
