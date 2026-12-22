"""Offline scoring. Only propose() can contact an LLM."""
import csv, json, os, statistics, urllib.request
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT/'experiments/state.json'
CHOICE = 'release_intervals'
FACTOR = 1.20

def propose():
    choices = [CHOICE, 'abstain']
    schema = dict(type='object', properties={'choice':dict(type='string',enum=choices)},
                  required=['choice'], additionalProperties=False)
    prompt = ('Choose release_intervals to test widening 90% ranges by 20% around '
              'preannounced launches if launch uncertainty warrants exploration. '
              'Otherwise abstain. A January 4 English TV forecast missed high demand '
              'during the Stranger Things finale. Six selected release weeks are available. '
              'This is retrospective, exploratory and cannot establish causality.')
    body = dict(model='gpt-4.1-mini',messages=[dict(role='user',content=prompt)],
                response_format=dict(type='json_schema',json_schema=dict(name='selection',strict=True,schema=schema)))
    request = urllib.request.Request('https://api.openai.com/v1/chat/completions',
              json.dumps(body).encode(), {'Authorization':'Bearer '+os.environ['OPENAI_API_KEY'],
              'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=45) as response:
        reply = json.load(response)
    result = json.loads(reply['choices'][0]['message']['content'])
    if result not in [{'choice':x} for x in choices]:
        raise ValueError('Unrecognized proposal')
    return result['choice']

def metrics(y,lo,hi):
    width = hi-lo
    return [int(lo <= y <= hi), width, width + 20*max(lo-y,y-hi,0)]

def verdict(n,b,c):
    if n < 10:
        return 'inconclusive'
    return 'pass' if (c[0]>=max(.90,b[0]) and c[1]<=1.25*b[1] and c[2]<b[2]) else 'fail'

def score(events,forecasts):
    weeks=set()
    for event in events:
        release=date.fromisoformat(event['release'])
        sunday=release+timedelta(days=6-release.weekday())
        if date.fromisoformat(event['documented_by']) <= sunday-timedelta(days=14):
            weeks.add(str(sunday))
    rows=[]
    for r in forecasts:
        w=r['week']
        if w not in weeks or not r['reported_M']:
            continue
        if date.fromisoformat(r['latest_input']) > date.fromisoformat(w)-timedelta(days=14):
            raise ValueError('Look-ahead')
        y,p,l,h=[float(r[k]) for k in ('reported_M','ensemble_M','low_M','high_M')]
        if not 0<=l<=p<=h or y<0 or any(x['week']==w for x in rows):
            raise ValueError('Invalid forecast')
        rows.append(dict(week=w,baseline=metrics(y,l,h),
                         candidate=metrics(y,max(0,p-FACTOR*(p-l)),p+FACTOR*(h-p))))
    if not rows:
        raise ValueError('No eligible data')
    def avg(key):
        return [statistics.mean(col) for col in zip(*(r[key] for r in rows))]
    b,c=avg('baseline'),avg('candidate')
    return dict(n=len(rows),baseline=b,candidate=c,verdict=verdict(len(rows),b,c),weeks=rows)

def transition(s,action,reference,run,actor):
    if s['protocol']!='release-v1' or reference!=s.get('run',''):
        raise ValueError('Review the latest state and supply its run ID')
    stage=s['stage']
    if action=='propose' and stage=='ready':
        s['choice']=propose()
        s['stage']='proposed' if s['choice']==CHOICE else 'abstained'
    elif action=='backtest' and stage=='proposed' and s['choice']==CHOICE:
        with open(ROOT/'forecast/releases.csv') as e, open(ROOT/'forecast/dist/predictions.csv') as f:
            s['result']=score(csv.DictReader(e),csv.DictReader(f))
        s['stage']='review'
    elif action in ('accept','reject') and stage=='review':
        if action=='accept':
            version=ROOT/'experiments/versions/release-v1.json'
            version.parent.mkdir(exist_ok=True)
            with version.open('x') as f:
                json.dump(dict(**s,decision_run=run,accepted_by=actor,scope='research only',factor=FACTOR),f,indent=2)
        s['stage']='accepted' if action=='accept' else 'rejected'
    else:
        raise ValueError('Action unavailable at this stage')
    s.setdefault('history',[]).append(dict(action=action,run=run,actor=actor,commit=os.environ.get('GITHUB_SHA')))
    s['run']=run
    return s

if __name__=='__main__':
    state=transition(json.loads(STATE.read_text()),os.environ['ACTION'],os.getenv('REFERENCE',''),
                     os.environ['GITHUB_RUN_ID'],os.environ['GITHUB_ACTOR'])
    STATE.write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(state,indent=2))
