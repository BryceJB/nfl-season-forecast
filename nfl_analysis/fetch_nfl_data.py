"""Download public nflverse schedules and weekly team statistics."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, urllib.request, hashlib

HERE = Path(__file__).resolve().parent
ROOT = HERE if HERE.name == 'nfl_analysis' else HERE / 'nfl_analysis'
RAW = ROOT / 'data'
RAW.mkdir(parents=True, exist_ok=True)

def fetch(item):
    filename, url = item
    path = RAW / filename
    if not path.exists():
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        path.write_bytes(data)
    data = path.read_bytes()
    return {'file': filename, 'url': url, 'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest()}

items = [('games.csv', 'https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv')]
items += [(f'stats_team_week_{y}.csv',
           f'https://github.com/nflverse/nflverse-data/releases/download/stats_team/stats_team_week_{y}.csv')
          for y in range(2002, 2027)]
with ThreadPoolExecutor(max_workers=6) as pool:
    results = list(pool.map(fetch, items))
(ROOT / 'data_manifest.json').write_text(json.dumps({'retrieved_utc_date': '2026-10-07', 'files': results}, indent=2))
print(json.dumps({'files': len(results), 'bytes': sum(x['bytes'] for x in results)}))
