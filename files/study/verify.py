"""Recheck STAC against the original DISRPT rows with no model downloads."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from .corpus import fetch, file, load, neighbourhood, SCORER


def main():
    fetch()
    saved=Path('results/v2')
    records=json.loads((saved/'stac_rows.json').read_text())
    with file('test').open(newline='') as f:
        reader=csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)
        rows=list(reader)
    assert len(records)==len(rows)==1128
    for i,(r,p) in enumerate(zip(rows,records,strict=True)):
        assert (i,r['doc'],r['label'])==(p['i'],p['doc'],p['gold'])
    docs,labels=load('test')
    assert labels==[r['gold'] for r in records]
    degree=Counter()
    game=defaultdict(Counter)
    changes=Counter()
    for doc,edges in docs.items():
        neighbors=defaultdict(set)
        for _,i,j in neighbourhood(edges):
            neighbors[i].add(j)
        for i,e in enumerate(edges):
            degree[min(len(neighbors[i]),4)]+=1
            r=records[e.index]
            local=r['gold']==r['local']
            graph=r['gold']==r['predicted']
            stats=game[doc.rsplit('_',1)[0]]
            stats.update(dict(n=1,local=int(local),graph=int(graph)))
            if graph!=local:
                changes['repaired' if graph else 'introduced']+=1
    print('Neighbours per link (last bin includes four or more)',dict(sorted(degree.items())))
    print('Graph update',dict(changes))
    for name,c in sorted(game.items()):
        print(name,dict(c),'net',c['graph']-c['local'])
    scorer=Path('cache/disrpt_eval_2024.py')
    assert hashlib.sha256(scorer.read_bytes()).hexdigest()==SCORER
    target=Path('cache/audit.rels')
    header,*body=file('test').read_text().splitlines()
    with target.open('w') as f:
        print(header,file=f)
        for line,record in zip(body,records,strict=True):
            print(line.rsplit('\t',2)[0],'_',record['predicted'],sep='\t',file=f)
    raw=subprocess.check_output([sys.executable,str(scorer),'-t','R','-g',str(file('test')),
                                 '-p',str(target)],text=True)
    total=sum(r['predicted']==r['gold'] for r in records)
    actual=json.loads(raw)['labels_accuracy']
    assert abs(actual-total/len(records))<1e-10
    assert actual==json.loads((saved/'official.json').read_text())['labels_accuracy']
    print(f'DISRPT · eng.sdrt.stac · {total}/{len(records)} · {actual:.4%}')


if __name__=='__main__':
    main()
