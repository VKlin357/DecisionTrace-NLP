"""Remote evaluation. Save complete predictions, paired differences and slices."""
import json
from pathlib import Path
import numpy as np
from common import rows,save,bridge,scores,counts
from qwen import jobs

def group(rows_in):
    pairs={}
    for r in rows_in:
        pairs.setdefault(r['pair'],[]).append(r)
    return list(pairs.values())


def summary(pred):
    groups=group(pred)
    out={'n':len(pred),'focus':sum(r['focus'] for r in pred)}
    if 'state' in pred[0]:
        out.update(counts(pred))
    if len(groups)<len(pred):
        assert all(len(g)==2 for g in groups)
        out['both']=sum(all(x['focus'] for x in g) for g in groups)
    else:
        out.pop('joint',None)
    return out


def statistics(preds):
    rng=np.random.default_rng(2026)
    g={name:group(pred) for name,pred in preds.items()}
    n=len(g['hybrid'])
    idx=rng.integers(0,n,(10000,n))
    def arr(name):
        return np.array([np.mean([r['focus'] for r in pair]) for pair in g[name]])
    res={}
    for name in g:
        raw=arr(name) if name=='hybrid' else arr('hybrid')-arr(name)
        boot=100*raw[idx].mean(axis=1)
        res[name]=[round(float(x),2) for x in [100*raw.mean(),*np.percentile(boot,[2.5,97.5])]]
    return res


def read_llm(reverse=False):
    recs=[json.loads(s) for s in Path('results/reverse.jsonl' if reverse else 'results/qwen.jsonl').read_text().splitlines()]
    assert len(recs)==len(set(r['id'] for r in recs))==len(list(jobs()))
    for r,(j,_,choices,digest) in zip(recs,jobs(reverse)):
        assert (r['id'],r['digest'],r['choices'])==(j,digest,choices)
        assert r['prediction']==choices[np.argmax(r['logits'])]
    return {r['id']:r['prediction'] for r in recs}


def run():
    model=json.loads(Path('web/model.json').read_text())
    encoder=json.loads(Path('results/encoder.json').read_text())
    llm=read_llm()
    reverse=read_llm(True)
    report={}
    for split in ['test','challenge']:
        data=rows(split)
        preds={}
        for name in ['last','rule','linear','unlinked','hybrid','encoder']:
            extra={}
            if name=='encoder':
                extra['actions']=[encoder[split][d['id']] for d in data]
            states=bridge(data,model=model,method=name,**extra)
            preds[name]=scores(data,states)
        preds['qwen']=[dict(id=d['id'],pair=d.get('pair',d['id']),kind=d.get('kind','free'),
                            focus=int(llm[d['id']]==d['gold'][d['focus']]['value']),
                            prediction=llm[d['id']]) for d in data]
        preds['reverse']=[dict(id=d['id'],pair=d.get('pair',d['id']),kind=d.get('kind','free'),
                            focus=int(reverse[d['id']]==d['gold'][d['focus']]['value']),
                            prediction=reverse[d['id']]) for d in data]
        report[split+'_order_changes']=sum(llm[d['id']]!=reverse[d['id']] for d in data)
        save(f'results/{split}_predictions.json',preds)
        report[split]={name:summary(p) for name,p in preds.items()}
        print(split,report[split],flush=True)
        report[split+'_ci']=statistics(preds)
        if split=='test':
            report['by_kind']={k:{name:summary([r for r in p if r['kind']==k]) for name,p in preds.items()}
                               for k in sorted({d['kind'] for d in data})}
        report[split+'_by_target']={}
        for tag in ('owner','due','empty'):
            mask=[d['gold'][d['focus']]['value'] is None if tag=='empty'
                  else d['focus'].endswith(tag) for d in data]
            report[split+'_by_target'][tag]={name:summary([r for yes,r in zip(mask,p) if yes])['focus']
                                             for name,p in preds.items()}
            report[split+'_by_target'][tag]['n']=sum(mask)
    save('results/metrics.json',report)


if __name__=='__main__':
    run()
