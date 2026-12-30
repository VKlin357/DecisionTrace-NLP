"""Cross-check published numbers from the exports using only the standard library."""
from collections import Counter
import json
from pathlib import Path
import math
import unittest
from common import rows, scores

ROOT=Path("results/v2")


def read(key):
    return json.loads((ROOT/(key+".json")).read_text())


def softmax(row):
    pivot=max(row)
    probs=[math.exp(x-pivot) for x in row]
    total=sum(probs)
    return [v/total for v in probs]


def predict(probs,labels):
    return [labels[row.index(max(row))] for row in probs]


@unittest.skipUnless((ROOT/'stac.json').is_file(),'No study exports')
class Exports(unittest.TestCase):
    def test_runs(self):
        for name,models in [('stac',['roberta','deberta']),('ru',['ru'])]:
            report=read(name)
            n=11 if name=='stac' else 6
            self.assertEqual(len(report['runs']),4*len(models))
            sizes={'dev':1231,'test':1128} if n==11 else dict(dev=2596,test=5280,routing=2560,challenge=127)
            for tag,meta in report['runs'].items():
                model,mode,seed=tag.split('_')
                self.assertIn(model,models)
                self.assertIn(seed,['17','31','53'] if mode=='graph' else ['17'])
                run=read(tag)
                self.assertEqual((run['seed'],run['graph']),(int(seed),mode=='graph'))
                self.assertEqual(len(set(run['classes'])),n)
                self.assertEqual(len(run['history']),5 if n==11 else 4)
                best=max(run['history'],key=lambda step:step['dev_correct'])
                self.assertEqual(run['selected'],best['epoch'])
                self.assertEqual(meta['epoch'],run['selected'])
                self.assertEqual(best['dev_correct'],report['dev'][tag]['correct' if n==11 else 'joint'])
                for part,count in sizes.items():
                    for field in (['logits','local'] if mode=='graph' else ['logits']):
                        values=run[part][field]
                        self.assertEqual(len(values),count)
                        self.assertTrue(all(len(r)==n and all(map(math.isfinite,r)) for r in values))

    def test_stac(self):
        report=read('stac')
        answers=read('stac_rows')
        self.assertEqual([x['i'] for x in answers],list(range(1128)))
        self.assertEqual(len(set(x['doc'] for x in answers)),109)
        labels=report['labels']
        gold=[x['gold'] for x in answers]
        for field,out in [('logits','predicted'),('local','local')]:
            probs=[]
            for tag in report['runs']:
                run=read(tag)
                self.assertEqual(labels,run['classes'])
                if field=='local' and not run['graph']:
                    continue
                single=list(map(softmax,run['test'][field]))
                if field=='logits':
                    hits=sum(p==g for p,g in zip(predict(single,labels),gold))
                    self.assertEqual(hits,report['test'][tag]['correct'])
                if run['graph']:
                    probs.append(single)
            self.assertEqual(len(probs),6)
            total=[[sum(column) for column in zip(*group)] for group in zip(*probs)]
            self.assertEqual(predict(total,labels),[x[out] for x in answers])
        counts=Counter((r['gold'],r['predicted']) for r in answers)
        self.assertEqual([[counts[a,b] for b in labels] for a in labels],report['confusion'])
        correct=sum(counts[k,k] for k in labels)
        self.assertEqual(correct,report['test']['ensemble']['correct'])
        self.assertAlmostEqual(read('official')['labels_accuracy'],correct/1128,places=10)
        self.assertEqual(len(report['games']),4)
        for game,summary in report['games'].items():
            subset=[r for r in answers if r['doc'].rsplit('_',1)[0]==game]
            self.assertEqual(summary,dict(n=len(subset),correct=sum(r['gold']==r['predicted'] for r in subset)))

    def test_ru(self):
        report=read('ru')
        for part in ('test','challenge','routing'):
            data=rows(part)
            methods={'ensemble':read('ru_'+part)}
            if part=='routing':
                methods.update(read('routing_control'))
            for name,preds in methods.items():
                self.assertEqual(preds,scores(data,[p['state'] for p in preds]))
                summary=report[part][name]
                for key in ('joint','evidence','focus'):
                    if key in summary:
                        self.assertEqual(summary[key],sum(p[key] for p in preds))
                if 'both' in summary:
                    self.assertEqual(summary['both'],sum(a['focus']*b['focus'] for a,b in zip(preds[::2],preds[1::2])))
                if name=='rules_flat':
                    self.assertEqual(summary['both'],0)
                    self.assertTrue(all(a['state']==b['state'] for a,b in zip(preds[::2],preds[1::2])))
