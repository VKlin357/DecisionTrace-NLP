"""Bundle scores and the two controlled views as a standalone offline page."""
from pathlib import Path
import json
from common import rows

V2=Path('results/v2')


def bundle():
    def read(name):
        return json.loads((V2/(name+'.json')).read_text())
    metrics=read('stac')
    route=rows('routing')
    preds=read('ru_routing')
    control=read('routing_control')
    more=Path('results/extension')
    followup=json.loads((more/'summary.json').read_text())
    answers=json.loads((more/'routing.json').read_text())
    modes=[('routing','frozen'),('routing','lora'),('flat','lora')]
    scores=read('ru')['routing']
    for group,method in modes:
        hits=[]
        for item,rec in zip(route,answers[group][method],strict=True):
            assert rec['id']==item['id']
            prediction=rec['choices'][rec['logits'].index(max(rec['logits']))]
            hits.append(int(prediction==item['gold'][item['focus']]['value']))
        scores[group+'_'+method]=dict(focus=sum(hits),both=sum(a*b for a,b in zip(hits[::2],hits[1::2])))
    cards=[]
    for i in range(0,len(route),2):
        a,b=route[i:i+2]
        keys=[key for key,v in a['gold'].items() if v!=b['gold'][key]]
        message=[[r['speaker'],r['text']] for r in a['turns']]
        assert message==[[r['speaker'],r['text']] for r in b['turns']]
        def scenario(k):
            d=route[k]
            assert d['id']==preds[k]['id']==control['rules'][k]['id']==control['rules_flat'][k]['id']
            digits=[]
            for group,method in modes:
                rec=answers[group][method][k]
                guess=rec['choices'][rec['logits'].index(max(rec['logits']))]
                digits.append([guess if key==d['focus'] else None for key in keys])
            return dict(refs=[t['reply'] for t in d['turns'][-2:]],gold=[d['gold'][key]['value'] for key in keys],
                predictions=[[p[k]['state'][key]['value'] for key in keys]
                             for p in (control['rules'],control['rules_flat'],preds)]+digits)
        cards.append(dict(messages=message,keys=keys,focus=a['focus'],variants=[scenario(i),scenario(i+1)]))
    data=dict(stac=metrics,cases=cards,ru=scores,followup=followup)
    body=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    page=Path('web/explorer.html').read_text().replace('/*RECORDS*/',body)
    Path('study.html').write_text(page)


if __name__=='__main__':
    bundle()
