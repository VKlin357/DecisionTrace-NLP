"""Read the pinned DISRPT release. Keep relation labels outside model inputs."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import csv
import math
import urllib.request

REV="502127398142a368840d0bde79aa5c6dec0ab642"
BASE=f"https://raw.githubusercontent.com/disrpt/sharedtask2025/{REV}/"
STAC=Path("cache/stac")
SIZES={"train":9912,"dev":1231,"test":1128}
SCORER="94bdd4e4cbbf2a00ec77c4795d0a4eb29765358b64e144bd403548469c208634"


def fetch():
    STAC.mkdir(parents=True,exist_ok=True)
    files=[(STAC/name,"data/eng.sdrt.stac/"+name,digest) for digest,name in
           (s.split() for s in Path(__file__).with_name("stac.sha256").read_text().splitlines())]
    files.append((STAC.parent/'disrpt_eval_2024.py','utils/disrpt_eval_2024.py',SCORER))
    for f,loc,expected in files:
        if not f.exists():
            with urllib.request.urlopen(BASE+loc,timeout=60) as res:
                raw=res.read()
            if sha256(raw).hexdigest()!=expected:
                raise ValueError(f'Upstream checksum changed: {f}')
            f.write_bytes(raw)
        if sha256(f.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Local checksum mismatch: {f}')


@dataclass(frozen=True)
class Edge:
    index: int
    source: str
    target: str
    first: str
    second: str
    meta: tuple


def neighbourhood(edges):
    """Four channels connecting edges in a directed, unlabelled graph."""
    incoming,outgoing=defaultdict(list),defaultdict(list)
    for i,e in enumerate(edges):
        outgoing[e.source].append(i)
        incoming[e.target].append(i)
    for i,e in enumerate(edges):
        for r,indices in enumerate((outgoing[e.source],incoming[e.target],incoming[e.source],outgoing[e.target])):
            for j in indices:
                if i!=j:
                    yield r,i,j


def file(split,ext="rels"):
    return STAC/f"eng.sdrt.stac_{split}.{ext}"


def speaker_index(split):
    tokens={}
    for line in file(split,'conllu').read_text().splitlines():
        if line.startswith('# newdoc id = '):
            key=line.split(' = ',1)[1]
            n=0
        elif line.startswith('# sent_id'):
            start=n+1
            speaker=None
        elif line.startswith('# speaker = '):
            speaker=line.split(' = ',1)[1]
        elif line and line.split('\t',1)[0].isdigit():
            assert speaker is not None
            n+=1
            tokens[key,n]=(start,speaker,line.split('\t')[1])
    return tokens


def bounds(span):
    lo,hi=span.split('-')
    return int(lo),int(hi)


def make_edge(i,r,info):
    doc=r['doc']
    a,b=bounds(r['unit1_toks'])
    c,d=bounds(r['unit2_toks'])
    u,v=bounds(r['s1_toks'])
    w,z=bounds(r['s2_toks'])
    s1,p,_=info[doc,a]
    s2,q,_=info[doc,c]
    assert (u,w)==(s1,s2)
    same=p==q
    rev=r['dir']=='1<2'
    assert r['dir'] in ('1<2','1>2')
    x,y=r['unit1_txt'].strip(),r['unit2_txt'].strip()
    def context(l,h):
        return " ".join(info[doc,j][2] for j in range(l,h+1))
    # Mark the exact two units in the surrounding sentence. No actual user names as features.
    def mark(s,t,l,h,raw):
        return f"{context(s,l-1)} [ {raw} ] {context(h+1,t)}".strip()
    first='A: '+mark(u,v,a,b,x)
    second=('A: ' if same else 'B: ')+mark(w,z,c,d,y)
    if rev:
        first,second='A: '+second[3:],('A: ' if same else 'B: ')+first[3:]
    words1,words2=set(x.lower().split()),set(y.lower().split())
    meta=(same,s1==s2,rev,b+1==c,a==u,b==v,c==w,d==z,'?' in x,'?' in y,
          '!' in x,'!' in y, x.lower()==y.lower(),len(words1 & words2)/max(1,len(words1|words2)),
          math.log1p(max(0,c-b-1))/3, math.log1p(b-a+1)/3, math.log1p(d-c+1)/3)
    src,dst=r['unit1_toks'],r['unit2_toks']
    if rev:
        src,dst=dst,src
    return Edge(i,src,dst,first,second,tuple(map(float,meta)))


def load(split,labels=True):
    info=speaker_index(split)
    docs=defaultdict(list)
    gold=[]
    allowed=('doc','unit1_toks','unit2_toks','s1_toks','s2_toks','dir','unit1_txt','unit2_txt')
    with file(split).open(newline='') as f:
        for i,row in enumerate(csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)):
            only={k:row[k] for k in allowed}
            docs[row['doc']].append(make_edge(i,only,info))
            if labels:
                gold.append(row['label'])
    assert sum(map(len,docs.values()))==SIZES[split]
    return dict(docs),gold


def russian(split):
    from common import rows
    docs={}
    tags=[]
    for row in rows(split):
        edges=[]
        turns=row['turns']
        for j,t in enumerate(turns):
            ref=t['reply'] or j
            src=turns[ref-1] if ref else {'speaker':'','text':''}
            same=src['speaker']==t['speaker']
            x,y=src['text'],t['text']
            features=(same,not ref,bool(t['reply']),ref==j,'?' in x,'?' in y,
                      '!' in x,'!' in y,math.log1p(j-ref)/3,math.log1p(len(y.split()))/3)
            edges.append(Edge(len(tags),str(ref),str(j+1),'A: '+x,('A: ' if same else 'B: ')+y,
                              tuple(map(float,features))))
            tags.append(row['acts'][j] if split=='train' else None)
        docs[row['id']]=edges
    return docs,tags


if __name__=='__main__':
    fetch()
    parts=[]
    for split in SIZES:
        docs,_=load(split,False)
        parts.append({x.rsplit('_',1)[0] for x in docs})
        print(split,len(docs),len(parts[-1]),SIZES[split],max(map(len,docs.values())))
    assert len(set.union(*parts))==sum(map(len,parts))
