import json,numpy as np
m=json.load(open('weights.json'))
v=np.array(m['features'])
def linear(p):return ((v-p['mean'])/p['scale'])@p['coef']+p['intercept']
def predict(t):
 i=0
 while t['left'][i]!=-1:
  i=t['left' if float(np.float32(v[t['feature'][i]]))<=t['threshold'][i] else 'right'][i]
 return t['value'][i]
g=m['boost']
p=np.array([*v[:2],linear(m['ridge']),np.mean(list(map(predict,m['extra']))),linear(m['huber']),g['base']+g['rate']*sum(map(predict,g['trees']))])
np.testing.assert_allclose(p,m['components'],rtol=1e-9)
print('Adaptive',p@m['adaptive'],'Equal',p@m['equal'])
