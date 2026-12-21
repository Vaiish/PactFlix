"""Run after original.py and backtest.py, before package.py."""
from pathlib import Path
import csv,json,datetime as dt,numpy as np
root=Path('dist')
# Load training definitions without invoking the reporting loop.
exec(Path('backtest.py').read_text().split('results=run()')[0])
weeks=json.loads((root/'weekly.js').read_text().split('=',1)[1][:-1])
test=weeks[:-1]
D=dt.date.fromisoformat
# Recompute features after physically removing every later chart.
full=lag_data,titles
for day in list(X)+[D(weeks[-1]['date'])]:
    features_full=features(day)
    lag_data,titles=({k:v for k,v in store.items() if k<=day-2*W} for store in full)
    assert features_full==features(day)
    lag_data,titles=full
matched={r['week']:r for r in csv.DictReader(open('matched.csv'))}
assert set(matched)=={r['date'] for r in weeks}
for r in test:
    assert r['actual']==float(matched[r['date']]['reported_M'])
    r['prior']=float(matched[r['date']]['ensemble_M'])
    assert D(r['last'])<=D(r['asof'])==D(r['date'])-2*W
    assert sum(k<=D(r['asof']) for k in X)==r['size']
(root/'weekly.js').write_text('const weeks='+json.dumps(weeks)+';')
def metrics(y,f):
    e=np.abs(np.array(y)-f)
    return [np.mean(e),np.sqrt(np.mean(e**2)),100*sum(e)/sum(y)]
for key in ['prior','forecast']:
    print(key,metrics([r['actual'] for r in test],np.array([r[key] for r in test])))
# Select blend exponent only on early rolling predictions with known outcomes.
tuning=[]
for day in sorted(X):
    if day>dt.date(2025,12,14):break
    cut=day-2*W
    train=[k for k in X if k<=cut]
    if len(train)<20:continue
    x=[X[k] for k in train];y=[data[k][0] for k in train];v=X[day]
    models=[make_pipeline(StandardScaler(),Ridge(alpha=20)),ExtraTreesRegressor(n_estimators=96,min_samples_leaf=4,random_state=17,max_features=.8),make_pipeline(StandardScaler(),HuberRegressor(alpha=2,max_iter=2000)),GradientBoostingRegressor(loss='absolute_error',n_estimators=70,learning_rate=.04,max_depth=2,min_samples_leaf=5,random_state=17)]
    e=np.array(v[:2]+[m.fit(x,y).predict([v])[0] for m in models])-data[day][0]
    tuning.append((day,e))
loss=[]
for day,e in tuning:
    history=[a for k,a in tuning if k<=day-2*W][-24:]
    if len(history)>=8:
        err=1+np.mean(np.abs(history),axis=0)
        loss.append([abs(np.average(e,weights=err**(-power))) for power in (0,1,2)])
print('Early',len(loss),np.mean(loss,axis=0))
events=[]
for series,release,known,url in csv.reader(open('releases.csv').readlines()[1:]):
    day=D(release)+dt.timedelta(days=6-D(release).weekday())
    cut=day-2*W
    assert D(known)<=cut
    r=next(r for r in test if D(r['date'])==day)
    hours=lambda k:sum(a[3] for a in titles[k] if a[1].startswith(series))/1e6
    peak=max(hours(k) for k in data if k<=cut)
    correction=.5*(peak-hours(cut))
    events.append([series,release,known,url,str(day),r['actual'],r['forecast'],r['forecast']+correction,peak,hours(cut),hours(day)])
    print(events[-1][4:])
with open(root/'events.csv','w') as f:
    writer=csv.writer(f);writer.writerow('title,release,documented_by,source,week,observed_M,base_M,calendar_M,prior_peak_M,cutoff_series_M,actual_series_M'.split(','));writer.writerows(events)
for a in (events,events[2:]):
    print([np.mean([abs(e[5]-e[j]) for e in a]) for j in (6,7)])
(root/'events.js').write_text('const launches='+json.dumps(events)+';')
assert np.argmin(np.mean(loss,axis=0))==0
# Frozen prospective protocol, first origin recorded before results arrive.
with open(root/'prospective.csv','w') as f:
    wri=csv.writer(f)
    wri.writerow(['week','input_cutoff','equal_weight_M','adaptive_M','four_report_M','actual_M'])
    r=weeks[-1]
    for i in range(8):
        day=D(r['date'])+i*W
        wri.writerow([day,day-2*W]+([np.mean(r['models']),r['forecast'],r['models'][1]] if i==0 else ['','',''])+[''])
