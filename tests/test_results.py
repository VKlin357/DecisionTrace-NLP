"""Audit saved predictions without loading any model or requiring a GPU."""
import json
from pathlib import Path
import math
import unittest
from common import rows
from qwen import jobs

ROOT=Path('results')


def read(name):
    return json.loads((ROOT/name).read_text())


@unittest.skipUnless((ROOT/'metrics.json').exists(),'No saved run')
class ResultTest(unittest.TestCase):
    def test_prompts(self):
        for name,reverse in [('qwen',False),('reverse',True),('few',False)]:
            data=[json.loads(s) for s in (ROOT/(name+'.jsonl')).read_text().splitlines()]
            self.assertEqual(len(data),512)
            self.assertEqual(len({r['rev'] for r in data}),1)
            for record,(ident,_,choices,digest) in zip(data,jobs(reverse,name=='few'),strict=True):
                self.assertEqual((record['id'],record['digest'],record['choices']),(ident,digest,choices))
                self.assertEqual(len(choices),len(record['logits']))
                self.assertTrue(all(math.isfinite(x) for x in record['logits']))
                self.assertEqual(record['prediction'],choices[record['logits'].index(max(record['logits']))])

    def test_followup(self):
        diagnostic=read('diagnostics.json')
        llm={r['id']:r['prediction'] for r in map(json.loads,(ROOT/'few.jsonl').read_text().splitlines())}
        for split in ['test','challenge']:
            data=rows(split)
            flat=read(split+'_flat.json')
            followup=diagnostic[split]
            self.assertEqual(followup['few']['focus'],sum(llm[d['id']]==d['gold'][d['focus']]['value'] for d in data))
            for method,items in flat.items():
                correct=sum(p['state'][d['focus']]['value']==d['gold'][d['focus']]['value']
                            for p,d in zip(items,data,strict=True))
                self.assertEqual(correct,followup[method]['flat']['focus'])

    def test_scores(self):
        metrics=read('metrics.json')
        for split in ('test','challenge'):
            data=rows(split)
            all_preds=read(split+'_predictions.json')
            self.assertEqual(set(all_preds),{'last','rule','linear','encoder','hybrid','unlinked','qwen','reverse'})
            for method,preds in all_preds.items():
                m=metrics[split][method]
                self.assertEqual(len(preds),len(data))
                for d,p in zip(data,preds):
                    self.assertEqual(p['id'],d['id'])
                    key=d['focus']
                    if 'state' in p:
                        val=p['state'][key]['value']
                        self.assertEqual(p['evidence'],int(p['state'][key]==d['gold'][key]))
                        self.assertEqual(p['joint'],int(all(p['state'][k]['value']==g['value'] for k,g in d['gold'].items())))
                        for slot in p['state'].values():
                            self.assertTrue(all(0<x<=len(d['turns']) for x in slot['support']))
                    else:
                        val=p['prediction']
                    self.assertEqual(p['focus'],int(val==d['gold'][key]['value']))
                for k in ('focus','joint','evidence'):
                    if k in m:
                        self.assertEqual(m[k],sum(p[k] for p in preds))
                if split=='test':
                    self.assertEqual(m['both'],sum(a['focus']*b['focus'] for a,b in zip(preds[::2],preds[1::2])))
