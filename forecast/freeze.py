"""Export the Dec 21 snapshot without executable model serialization."""
from pathlib import Path
exec(Path('backtest.py').read_text().split('def run():')[0])
d=dt.date(2026,12,27)
train=sorted(k for k in X if k<=d-2*W)
x=[X[k] for k in train];y=[data[k][0] for k in train]
block=Path('backtest.py').read_text().split('        models=')[1].split('        for model in models:')[0]
exec('models='+block)
for model in models:model.fit(x,y)
r=json.loads((root/'weekly.js').read_text().split('=',1)[1][:-1])[-1]
def tree(m):
 t=m.tree_
 return dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),threshold=t.threshold.tolist(),value=t.value.ravel().tolist())
def linear(m):
 return dict(mean=m[0].mean_.tolist(),scale=m[0].scale_.tolist(),coef=m[1].coef_.tolist(),intercept=float(m[1].intercept_))
g=models[3]
params=dict(week=str(d),cutoff=str(train[-1]),units='million hours',features=features(d),ridge=linear(models[0]),extra=[tree(m) for m in models[1].estimators_],huber=linear(models[2]),boost=dict(base=float(g.init_.constant_.item()),rate=g.learning_rate,trees=[tree(m) for m in g.estimators_.ravel()]),components=r['models'],adaptive=r['weights'],equal=[1/6]*6)
Path('weights.json').write_text(json.dumps(params,allow_nan=False))
