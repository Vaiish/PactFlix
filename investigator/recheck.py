"""Run python investigator/recheck.py investigator-records.zip using the original GitHub artifact. No network calls."""
import datetime, json, re, sys, zipfile

def tokens(text):
    return set(re.findall(r'(?<![\d.])\d+(?:[.,]\d+)*(?:%|[MmKkBb]\b|s\b)?', text))

def audit(a):
    r=a['report']
    fields=['driver','hypothesis','confidence','next_test']
    assert set(r)==set(fields+['citations'])
    assert r['confidence'] in ('low','moderate')
    assert all(isinstance(r[k],str) and r[k].strip() and not re.search('https?://',r[k]) for k in fields)
    assert isinstance(r['citations'],list) and r['citations'] and set(r['citations']) <= {s['url'] for s in a['sources']}
    prose=' '.join(r[k] for k in fields)
    old=not bool(re.search(r'\d',prose))
    assert old==a['checked']
    day=datetime.date.fromisoformat(a['facts']['week'])
    evidence=json.dumps(a['facts'])+' '+day.strftime('%B ') + str(day.day)+day.strftime(', %Y')
    evidence+=' '+' '.join(s['date']+' '+s['snippet'] for s in a['sources'])
    missing=tokens(prose)-tokens(evidence)
    return old,not missing,sorted(missing)

if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1]) as archive:
        for path in sorted(archive.namelist()):
            if path.endswith('/record.json'):
                row=json.loads(archive.read(path))
                print(row['week'],*audit(row))
