"""Check the frozen report against full-precision predictions, not rounded summaries."""
from collections import Counter
import json
from pathlib import Path
from unittest import TestCase, skipUnless

from study.crosscheck import read, probabilities, decision, BACKBONES, SEEDS

REPORT = Path('report')
RESULTS = Path('results')
FROZEN = (RESULTS/'v2/checksums.txt').is_file() and (RESULTS/'diagnostics.json').is_file()


def lines(name):
    for line in (REPORT/name).read_text().splitlines():
        if ' & ' in line:
            yield line.rstrip('\\%').split(' & ')


def percentage(count,total):
    return f'{100*count/total:.2f}'


@skipUnless(FROZEN,'The original tables apply to the delivered run only')
class Paper(TestCase):
    def test_stac_printed(self):
        data = read('stac')
        gold = [r['gold'] for r in read('stac_rows')]
        labels = data['labels']
        models = {'Always query': ('majority',['query']*len(gold))}
        full,local = [],[]
        for key,name in zip(BACKBONES,['RoBERTa','DeBERTa']):
            for mode,seed in [('pair',17)]+[('graph',s) for s in SEEDS]:
                tag=f'{key}_{mode}_{seed}'
                sample=read(tag)['test']
                values=list(map(probabilities,sample['logits']))
                models[f'{name} {mode} {seed}'] = (tag,decision([values],labels)[0])
                if mode=='graph':
                    full.append(values)
                    local.append(list(map(probabilities,sample['local'])))
            models[name+' graph ensemble']=(key+'_mean',decision(full[-3:],labels)[0])
        models['Six local heads']=('local_mean',decision(local,labels)[0])
        models[r'\textbf{Six graph heads}']=('ensemble',decision(full,labels)[0])
        for row in lines('stacresults.tex'):
            if len(row)!=7 or row[0]=='Approach':
                continue
            name,seed,epoch,*values=row
            tag,pred=models.pop(name if seed=='---' else name+' '+seed)
            if seed!='---':
                self.assertEqual(int(epoch),read(tag)['selected'])
            counts=Counter(zip(gold,pred,strict=True))
            hits=sum(counts[c,c] for c in labels)
            # Round only at the point of display.
            macro=100*sum(2*counts[c,c]/max(1,gold.count(c)+pred.count(c)) for c in labels)/len(labels)
            self.assertEqual(values,[percentage(data['dev'][tag]['correct'],1231),str(hits),
                                     percentage(hits,len(gold)),f'{macro:.2f}'],name)
        self.assertFalse(models)

    def test_game_rows(self):
        records=read('stac_rows')
        games=set(read('stac')['games'])
        for row in lines('stacresults.tex'):
            if len(row)!=6 or row[0]=='Game':
                continue
            key=row[0]
            games.remove(key)
            part=[r for r in records if r['doc'].rsplit('_',1)[0]==key]
            a,b=(sum(r['gold']==r[field] for r in part) for field in ['local','predicted'])
            delta=f'${b-a:+d}$' if b!=a else '0'
            self.assertEqual(row[1:],[str(len(part)),str(a),str(b),delta,percentage(b,len(part))])
        self.assertFalse(games)

    def test_russian_printed(self):
        original=json.loads((RESULTS/'metrics.json').read_text())
        extra=json.loads((RESULTS/'diagnostics.json').read_text())
        graph=read('ru')
        sources=[(original,k) for k in ('last','qwen','reverse')]+[(extra,'few')]
        sources.extend((original,k) for k in ('linear','encoder','hybrid','rule'))
        sources.extend((graph,k) for k in ('ru_pair_17','ru_graph_17','ensemble'))
        paper=[r for r in lines('main.tex') if r[-1].endswith('/32')]+list(lines('rurows.tex'))
        for (src,k),row in zip(sources,paper,strict=True):
            info=src['test'][k]
            values=[percentage(info[col],size) if col in info else '---'
                    for col,size in [('focus',480),('both',240),('joint',480),('evidence',480)]]
            self.assertEqual(row[1:],values+[str(src['challenge'][k]['focus'])+'/32'],k)
