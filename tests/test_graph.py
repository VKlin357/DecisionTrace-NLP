"""Structural tests without torch or downloaded encoders."""
import hashlib
from pathlib import Path
import unittest
from study.corpus import Edge,STAC,SIZES,load,neighbourhood,russian,make_edge


class Topology(unittest.TestCase):
    def test_channels(self):
        edges=[Edge(i,a,b,'','',()) for i,(a,b) in enumerate(
            [('b','c'),('b','d'),('e','c'),('a','b'),('c','z'),('x','y')])]
        self.assertEqual([(t,j) for t,i,j in neighbourhood(edges) if i==0],
                         [(0,1),(1,2),(2,3),(3,4)])
        self.assertTrue(all(i!=j and i!=5 and j!=5 for t,i,j in neighbourhood(edges)))

    def test_permutation(self):
        docs,_=russian('dev')
        for d in docs.values():
            def canonical(edges):
                return sorted((t,edges[i].index,edges[j].index) for t,i,j in neighbourhood(edges))
            self.assertEqual(canonical(d),canonical(d[::-1]))

    def test_label_invariance(self):
        sample={'doc':'example','unit1_toks':'1-1','unit2_toks':'2-2',
                's1_toks':'1-1','s2_toks':'2-2','dir':'1>2','unit1_txt':'Tomorrow?','unit2_txt':'OK'}
        info={('example',1):(1,'Ann','Tomorrow?'),('example',2):(2,'Ben','OK')}
        e=make_edge(0,sample,info)
        self.assertEqual(e,make_edge(0,dict(sample,orig_label='bad',label='any'),info))
        other=make_edge(0,dict(sample,dir='1<2'),info)
        self.assertEqual((e.source,e.target),(other.target,other.source))
        self.assertIn('OK',other.first)
        renamed={k:(n,'XX'+speaker,t) for k,(n,speaker,t) in info.items()}
        self.assertEqual(e,make_edge(0,sample,renamed))

    def test_russian(self):
        for split,n in [('train',17534),('dev',2596),('test',5280),('challenge',127)]:
            docs,tags=russian(split)
            self.assertEqual(n,len(tags))
            self.assertEqual(list(range(n)),[e.index for d in docs.values() for e in d])
            self.assertTrue(all(int(e.source)<int(e.target) for d in docs.values() for e in d))
            if split!='train':
                self.assertEqual(set(tags),{None})

    @unittest.skipUnless((STAC/'eng.sdrt.stac_train.rels').exists(),'Run python -m study.corpus for integration test')
    def test_corpus(self):
        for line in Path('study/stac.sha256').read_text().splitlines():
            digest,name=line.split()
            self.assertEqual(hashlib.sha256((STAC/name).read_bytes()).hexdigest(),digest)
        seen=set()
        for split,ndocs,ngames in [('train',887,35),('dev',105,6),('test',109,4)]:
            docs,ignored=load(split,labels=False)
            self.assertEqual(len(docs),ndocs)
            self.assertFalse(ignored)
            games={d.rsplit('_',1)[0] for d in docs}
            self.assertEqual(len(games),ngames)
            self.assertFalse(games & seen)
            seen.update(games)
            self.assertEqual(sorted(e.index for d in docs.values() for e in d),list(range(SIZES[split])))


class Routing(unittest.TestCase):
    def test_intervention(self):
        from common import rows
        from study.routing import routing
        data=rows('routing')
        self.assertEqual(list(routing()),data)
        self.assertEqual(len(data),320)
        self.assertEqual(len({d['id'] for d in data}),320)
        for a,b in zip(data[::2],data[1::2]):
            self.assertEqual(a['pair'],b['pair'])
            self.assertEqual(a['focus'],b['focus'])
            self.assertEqual(a['people'],b['people'])
            self.assertEqual(a['topics'],b['topics'])
            self.assertEqual(a['turns'][:6],b['turns'][:6])
            for i,(l,r) in enumerate(zip(a['turns'],b['turns'])):
                self.assertEqual(l['text'],r['text'])
                self.assertEqual(l['speaker'],r['speaker'])
                if i>=6:
                    self.assertEqual({l['reply'],r['reply']},{5,6})
                    for d,msg in ((a,l),(b,r)):
                        self.assertNotEqual(d['turns'][msg['reply']-1]['speaker'],msg['speaker'])
            self.assertEqual(sum(a['gold'][k]!=b['gold'][k] for k in a['gold']),2)
            self.assertNotEqual(a['gold'][a['focus']]['value'],b['gold'][a['focus']]['value'])
            for d in (a,b):
                self.assertEqual(len([v for v in d['gold'].values() if len(v['support'])==2]),1)
                for v in d['gold'].values():
                    base,*votes=v['support']
                    self.assertIn(v['value'],d['turns'][base-1]['text'])
                    if votes:
                        self.assertEqual(d['turns'][votes[0]-1]['reply'],base)
