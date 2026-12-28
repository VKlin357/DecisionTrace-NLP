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
    cards=[]
    for i in range(0,len(route),2):
        a,b=route[i:i+2]
        keys=[key for key,v in a['gold'].items() if v!=b['gold'][key]]
        message=[[r['speaker'],r['text']] for r in a['turns']]
        assert message==[[r['speaker'],r['text']] for r in b['turns']]
        def scenario(k):
            d=route[k]
            assert d['id']==preds[k]['id']==control['rules'][k]['id']==control['rules_flat'][k]['id']
            return dict(refs=[t['reply'] for t in d['turns'][-2:]],gold=[d['gold'][key]['value'] for key in keys],
                predictions=[[p[k]['state'][key]['value'] for key in keys]
                             for p in (control['rules'],control['rules_flat'],preds)])
        cards.append(dict(messages=message,keys=keys,focus=a['focus'],variants=[scenario(i),scenario(i+1)]))
    data=dict(stac=metrics,cases=cards,ru=read('ru')['routing'])
    body=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    page=Path('web/explorer.html').read_text().replace('/*RECORDS*/',body)
    Path('study.html').write_text(page)


if __name__=='__main__':
    bundle()
