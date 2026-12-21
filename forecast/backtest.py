"""Rebuild with Python, numpy and scikit-learn. All forecasts in millions of hours."""
import csv, datetime as dt, json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor,GradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
root=Path(__file__).parent/'dist'
W=dt.timedelta(weeks=1)
with open(root/'netflix.csv') as f:
    rows=list(csv.DictReader(f))
data={dt.date.fromisoformat(r['week_ending']):(int(r['top_10_hours'])/1e6,int(r['largest_title_hours'])/1e6) for r in rows}
assert len(data)==len(rows) and all(d.weekday()==6 and a>=b>0 for d,(a,b) in data.items())
from math import comb
titles={d:[] for d in data}
for row in csv.DictReader(open(root/'titles.csv')):
    titles[dt.date.fromisoformat(row['week'])].append([int(row['rank']),row['title'],int(row['views']),int(row['hours'])])
for day, entries in titles.items():
    assert [r[0] for r in entries]==list(range(1,11))
    assert sum(r[3] for r in entries)/1e6==data[day][0]
(root/'history.js').write_text('const observed='+json.dumps([dict(date=str(d),actual=data[d][0],entries=titles[d]) for d in sorted(data)])+';')
def explain(x,test,models,w):
    # Marginal group Shapley values over all training rows with fixed blend weights.
    groups=[[0,1,2,11,12],[3,4,13],[5,9,10,14,15,16],[6,17],[7,8,18,19]]
    masks=np.zeros((32,len(test)),bool)
    for m in range(32):
        for j,g in enumerate(groups):
            if m&(1<<j):masks[m,g]=True
    z=np.where(masks[:,None,:],test,np.array(x)[None,:,:]).reshape(-1,len(test))
    value=(np.column_stack([z[:,:2],*[model.predict(z) for model in models]])@w).reshape(32,-1).mean(axis=1)
    phi=[sum((value[m+(1<<j)]-value[m])/(5*comb(4,m.bit_count())) for m in range(32) if not m&(1<<j)) for j in range(5)]
    return value[0],phi
# Keep lag-only reports out of targets and the public history.
start=dt.date(2023,8,6)
lag_data=data.copy()
with open('warmup.csv') as f:
    for r in csv.DictReader(f):
        k=dt.date.fromisoformat(r['week'])
        assert k<start and int(r['views'])>0
        titles.setdefault(k,[]).append([int(r['rank']),'',int(r['views']),int(r['hours'])])
for k,e in titles.items():
    if k<start:
        assert [a[0] for a in e]==list(range(1,11))
        lag_data[k]=(sum(a[3] for a in e)/1e6,max(a[3] for a in e)/1e6)
def features(d):
    history=[(j,lag_data[d-j*W]) for j in range(2,14) if d-j*W in lag_data]
    if len(history)<4 or history[0][0]!=2:return
    a=np.array([v for _,(v,b) in history])
    angle=d.timetuple().tm_yday*2*np.pi/365.25
    entries=titles[d-2*W]
    shares=np.array([r[3] for r in entries])/1e6/a[0]
    older=titles[d-history[1][0]*W]
    previous={r[1] for r in older if r[1]}
    retained=sum(v for v,r in zip(shares,entries) if r[1] in previous)
    views=sum(r[2] for r in entries)/1e6
    holiday=lambda day: float((day.month==12 and day.day>=20) or (day.month==1 and day.day<=10))
    extra=[np.median(a[:4]),np.median(a),a[0]-np.median(a),retained,
           a[0]/views,sum(sorted(shares)[-3:]),history[1][0]-2,holiday(d),holiday(d-2*W)]
    return [a[0],a[:4].mean(),a.mean(),a.std(),(a[0]-a[1])/(history[1][0]-2),history[0][1][1]/a[0],len(a),np.sin(angle),np.cos(angle),sum(shares**2),sum(r[2] for r in entries)/1e6]+extra
X={d:features(d) for d in data if d>=start and features(d)}
assert min(X)==start
print('Training examples by year', {yr:sum(k.year==yr for k in X) for yr in range(2023,2027)})
def run():
    past={}
    out=[]
    for d in sorted(X)+[max(data)+2*W]:
        cutoff=d-2*W
        train=[k for k in X if k<=cutoff]
        if len(train)<20:continue
        x=[X[k] for k in train];y=[data[k][0] for k in train]
        test=features(d)
        predictions=list(test[:2])
        models=[make_pipeline(StandardScaler(),Ridge(alpha=20)),ExtraTreesRegressor(n_estimators=96,min_samples_leaf=4,random_state=17,max_features=.8),
                make_pipeline(StandardScaler(),HuberRegressor(alpha=2,max_iter=2000)),
                GradientBoostingRegressor(loss='absolute_error',n_estimators=70,learning_rate=.04,max_depth=2,min_samples_leaf=5,random_state=17)]
        for model in models:
            predictions.append(float(model.fit(x,y).predict([test])[0]))
        prev=[e for k,e in past.items() if k<=cutoff][-24:]
        w=np.ones(6)
        if len(prev)>=8:w=1/(np.abs(prev).mean(axis=0)[:6]+1)**2
        w/=w.sum()
        forecast=float(w@predictions)
        if len(prev)>=19 and d>=dt.date(2025,12,28):
            width=sorted(abs(e[-1]) for e in prev)[int(np.ceil(.9*(len(prev)+1)))-1]
            ref,phi=explain(x,test,models,w)
            assert abs(ref+sum(phi)-forecast)<1e-6
            assert min(train)==start and max(train)<=cutoff
            out.append(dict(first=str(min(train)),last=str(max(train)),ref=ref,phi=phi,date=str(d),asof=str(cutoff),actual=data.get(d,(None,))[0],forecast=forecast,low=max(0,forecast-width),high=forecast+width,models=predictions,weights=list(w),size=len(train)))
        if d in data:past[d]=np.array(predictions+[forecast])-data[d][0]
    return out
results=run()
assert len(results)>27 and results[-1]['actual'] is None
test=results[:-1]
print(len(test),test[0]['date'],results[-1])
print(np.mean([abs(np.array(r['models']+[r['forecast']])-r['actual']) for r in test],axis=0),sum(r['low']<=r['actual']<=r['high'] for r in test))
(root/'weekly.js').write_text('const weeks='+json.dumps(results)+';')
with open(root/'predictions.csv','w') as f:
    a=csv.writer(f);a.writerow('week,latest_input,reported_M,ensemble_M,low_M,high_M,latest_M,mean_M,ridge_M,trees_M,huber_M,boost_M'.split(','))
    for r in results:a.writerow([r[k] for k in ('date','asof','actual','forecast','low','high')]+r['models'])

with open('matched.csv') as f:
    old={r['week']:float(r['ensemble_M']) for r in csv.DictReader(f) if r['reported_M']}
assert set(old)==set(r['date'] for r in test)
for r in results:r['prior']=old.get(r['date'])
for group in (test,test[:23],test[23:]):
    y=np.array([r['actual'] for r in group])
    errors=np.array([r['models']+[r['prior'],r['forecast']] for r in group])-y[:,None]
    print(len(y),np.abs(errors).mean(0).round(2),np.sqrt((errors**2).mean(0)).round(2),(100*np.abs(errors).sum(0)/y.sum()).round(2))
(root/'weekly.js').write_text('const weeks='+json.dumps(results)+';')
