"""DISRPT inputs using only public spans, unlabelled graph structure and text."""
import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path
import urllib.request
from study.corpus import BASE, Edge, fetch, load, file

SETS={'msdc':'eng.sdrt.msdc','scidtb':'eng.dep.scidtb'}
ROOT=Path('cache/extra')


def download():
    fetch()
    ROOT.mkdir(exist_ok=True)
    for line in Path(__file__).with_name('extra.sha256').read_text().splitlines():
        digest,name=line.split()
        path=ROOT/name
        if not path.exists():
            url=BASE+'data/'+name.split('_')[0]+'/'+name
            with urllib.request.urlopen(url,timeout=120) as r:
                body=r.read()
            if hashlib.sha256(body).hexdigest()!=digest:
                raise ValueError(url)
            path.write_bytes(body)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(name)


def path_for(name,split):
    return file(split) if name=='stac' else ROOT/f'{SETS[name]}_{split}.rels'


def positions(span):
    for piece in span.split(','):
        ends=list(map(int,piece.split('-')))
        yield from range(ends[0],ends[-1]+1)


def edge(i,r):
    a,b=[r[f'unit{k}_toks'] for k in (1,2)]
    p,q=map(lambda x:list(positions(x)),(a,b))
    x,y=[r[f'unit{k}_txt'].strip() for k in (1,2)]
    first,second=[r[f's{k}_toks'] for k in (1,2)]
    assert r['dir'] in ('1<2','1>2')
    reverse=r['dir']=='1<2'
    s,t=set(x.lower().split()),set(y.lower().split())
    # No extra syntax or speaker metadata is used for the two new corpora.
    f=(first==second,reverse,p[-1]+1==q[0],',' in a,',' in b,
       p[0]==next(positions(first)),q[0]==next(positions(second)),
       p[-1]==max(positions(first)),q[-1]==max(positions(second)),
       '?' in x,'?' in y,'!' in x,'!' in y,x.lower()==y.lower(),
       len(s&t)/max(1,len(s|t)),math.log1p(max(0,q[0]-p[-1]-1))/3,
       math.log1p(len(p))/3, math.log1p(len(q))/3)
    if reverse:
        a,b,x,y=b,a,y,x
    return Edge(i,a,b,x,y,tuple(map(float,f)))


def read(name,split,labels=False):
    if name=='stac':
        return load(split,labels=labels)
    docs=defaultdict(list)
    gold=[]
    with path_for(name,split).open(newline='') as source:
        for i,row in enumerate(csv.DictReader(source,delimiter='\t',quoting=csv.QUOTE_NONE)):
            if labels:
                gold.append(row['label'])
            for k in ('label','orig_label','rel_type'):
                del row[k]
            docs[row['doc']].append(edge(i,row))
    return dict(docs),gold


if __name__=='__main__':
    download()
    for corpus in SETS:
        seen=set()
        for split in ('train','dev','test'):
            docs,_=read(corpus,split)
            assert not seen.intersection(docs)
            seen.update(docs)
            print(corpus,split,len(docs),sum(map(len,docs.values())))
