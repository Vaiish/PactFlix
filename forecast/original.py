"""Rebuild with Python, numpy and scikit-learn. All forecasts in millions of hours."""
import csv, datetime as dt, json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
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
def explain(x,test,models,w):
    # Marginal group Shapley values over all training rows with fixed blend weights.
    groups=[[0,1,2],[3,4],[5,9,10],[6],[7,8]]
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
    return [a[0],a[:4].mean(),a.mean(),a.std(),(a[0]-a[1])/(history[1][0]-2),history[0][1][1]/a[0],len(a),np.sin(angle),np.cos(angle),sum(shares**2),sum(r[2] for r in entries)/1e6]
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
        models=[make_pipeline(StandardScaler(),Ridge(alpha=20)),ExtraTreesRegressor(n_estimators=96,min_samples_leaf=4,random_state=17,max_features=.8)]
        for model in models:
            predictions.append(float(model.fit(x,y).predict([test])[0]))
        prev=[e for k,e in past.items() if k<=cutoff][-24:]
        w=np.ones(4)
        if len(prev)>=8:w=1/(np.abs(prev).mean(axis=0)[:4]+1)**2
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
with open('matched.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow(['week','ensemble_M','reported_M'])
    for row in run():writer.writerow([row['date'],row['forecast'],row['actual']])
