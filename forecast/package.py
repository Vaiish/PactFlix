import csv,json,zipfile
from pathlib import Path
root=Path(__file__).parent/'dist'
rows=json.loads((root/'weekly.js').read_text().split('=',1)[1][:-1])
with open(root/'predictions.csv','w') as f:
 w=csv.writer(f);w.writerow('week,latest_input,reported_M,ensemble_M,low_M,high_M,latest_M,mean_M,ridge_M,trees_M,huber_M,boost_M,prior_M'.split(','))
 for r in rows:w.writerow([r[k] for k in ('date','asof','actual','forecast','low','high')]+r['models']+[r['prior']])
with zipfile.ZipFile(root/'PactFlix.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in ['README.md','freeze.py','verify.py','weights.json','dist/run.js','requirements.txt','package.py','backtest.py','original.py','audit.py','matched.csv','releases.csv','dist/events.csv','dist/prospective.csv','warmup.csv','dist/titles.csv','dist/netflix.csv','dist/predictions.csv']:z.write(p)
