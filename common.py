"""Corpus loading and gold-free bridge to the shared state tracker."""
import json
from pathlib import Path
from subprocess import run
from challenge import examples


def rows(split):
    if split=='challenge':
        return list(examples())
    return [json.loads(x) for x in Path('data',split+'.jsonl').read_text().splitlines()]


def save(path,data):
    Path(path).parent.mkdir(exist_ok=True,parents=True)
    Path(path).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def bridge(data, **options):
    inputs=[{k:d[k] for k in ('topics','people','turns')} for d in data]
    payload=json.dumps(dict(rows=inputs,**options),ensure_ascii=False,allow_nan=False)
    res=run(['node','bridge.js'],input=payload,text=True,stdout=-1,check=True)
    return json.loads(res.stdout)


def scores(data,states):
    assert len(data)==len(states)
    out=[]
    for d,p in zip(data,states):
        key=d['focus']
        g=d['gold']
        out.append(dict(id=d['id'],pair=d.get('pair',d['id']),kind=d.get('kind','free'),
                      focus=int(p[key]['value']==g[key]['value']),
                      joint=int(all(p[k]['value']==v['value'] for k,v in g.items())),
                      evidence=int(p[key]==g[key]),state=p))
    return out


def counts(res):
    return {k:sum(r[k] for r in res) for k in ('joint','focus','evidence')}
