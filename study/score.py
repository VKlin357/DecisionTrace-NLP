"""Recompute the frozen results from logits. No transformer or GPU required."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from common import rows,save,bridge,scores
from evaluate import summary
from .corpus import fetch,load,file,russian,SCORER

OUT=Path('results/v2')
SEEDS=(17,31,53)
MODELS=('roberta','deberta')
PAPER={'DeDisCo':77.04,'HITS':75.89,'DiscReT':69.50,'CLAC':69.68,'SeCoRel':67.91}


def prob(values):
    x=np.asarray(values,dtype=np.float64)
    assert np.isfinite(x).all()
    z=np.exp(x-x.max(axis=1,keepdims=True))
    return z/z.sum(axis=1,keepdims=True)


def collect(names,split):
    result={}
    metadata={}
    pool=[]
    labels=None
    for m in names:
        for mode,seed in [('graph',s) for s in SEEDS]+[('pair',17)]:
            k=f'{m}_{mode}_{seed}'
            item=json.loads((OUT/(k+'.json')).read_text())
            assert item['seed']==seed and item['graph']==(mode=='graph')
            if labels is None:
                labels=item['classes']
            assert item['classes']==labels
            result[k]=prob(item[split]['logits'])
            if mode=='graph':
                pool.append(result[k])
                result[f'{m}_local_{seed}']=prob(item[split]['local'])
            selected=max(item['history'],key=lambda x:x['dev_correct'])
            assert selected['epoch']==item['selected']
            metadata[k]=dict(epoch=item['selected'],best_dev=selected['dev_correct'],
                             params=item['parameters'],model=item['model'],revision=item['rev'])
        result[m+'_mean']=np.mean(pool[-3:],axis=0)
    result['ensemble']=np.mean(pool,axis=0)
    result['local_mean']=np.mean([p for k,p in result.items() if '_local_' in k],axis=0)
    return labels,result,metadata


def interval(correct,groups,other=None):
    """Samples whole subdocuments (or whole scenario pairs) with replacement."""
    rng=np.random.default_rng(2026)
    d=np.asarray(correct,dtype=float)
    if other is not None:
        d=d-np.asarray(other,dtype=float)
    totals=np.array([d[g].sum() for g in groups])
    n=np.array([len(g) for g in groups])
    draw=rng.integers(len(n),size=(10000,len(n)))
    vals=totals[draw].sum(1)/n[draw].sum(1)
    return [round(100*float(v),3) for v in (d.mean(),*np.percentile(vals,[2.5,97.5]))]


def official(pred):
    target=Path('cache/stac_predictions.rels')
    scorer=Path('cache/disrpt_eval_2024.py')
    assert hashlib.sha256(scorer.read_bytes()).hexdigest()==SCORER
    header,*body=file('test').read_text().splitlines()
    with target.open('w') as f:
        print(header,file=f)
        for line,label in zip(body,pred,strict=True):
            # Remove both the source-specific and the unified gold label.
            print(line.rsplit('\t',2)[0],'_',label,sep='\t',file=f)
    raw=subprocess.check_output([sys.executable,str(scorer),'-t','R','-g',str(file('test')),
                                '-p',str(target)],text=True)
    stats=json.loads(raw)
    save(OUT/'official.json',stats)
    return stats['labels_accuracy']


def stac():
    report={'reference':PAPER}
    _,train_y=load('train')
    major=max(sorted(set(train_y)),key=train_y.count)
    for split in ['dev','test']:
        docs,gold=load(split)
        labels,models,meta=collect(MODELS,split)
        assert labels==sorted(set(train_y))
        ref=np.asarray(gold)
        predicted={k:np.asarray(labels)[p.argmax(axis=1)] for k,p in models.items()}
        predicted['majority']=np.array([major]*len(ref))
        perf={k:dict(correct=int((ref==p).sum()),accuracy=round(100*accuracy_score(ref,p),3),
                     macro_f1=round(100*f1_score(ref,p,labels=labels,average='macro',zero_division=0),3))
              for k,p in predicted.items()}
        if split=='dev':
            for key,run in meta.items():
                assert perf[key]['correct']==run['best_dev']
        report[split]=perf
        report['runs']=meta
        if split!='test':
            continue
        groups=[[e.index for e in members] for members in docs.values()]
        win=predicted['ensemble']
        assert abs(official(win)-accuracy_score(ref,win))<1e-10
        games=sorted({d.rsplit('_',1)[0] for d in docs})
        report['games']={}
        for g in games:
            ids=[e.index for k,edges in docs.items() if k.rsplit('_',1)[0]==g for e in edges]
            report['games'][g]=dict(n=len(ids),correct=int((win[ids]==ref[ids]).sum()))
        report['accuracy_ci']=interval(win==ref,groups)
        report['delta_vs_local']=interval(win==ref,groups,predicted['local_mean']==ref)
        report['ablations']={}
        for k in MODELS:
            full=predicted[k+'_graph_17']
            flat=predicted[k+'_pair_17']
            report['ablations'][k]=interval(full==ref,groups,flat==ref)
        report['labels']=labels
        report['confusion']=confusion_matrix(ref,win,labels=labels).tolist()
        report['per_class_correct']={k:[int(((win==ref)&(ref==k)).sum()),int((ref==k).sum())] for k in labels}
        # Only row number, game, gold and predicted classes. No text or speaker identifiers.
        ids={e.index:d for d,members in docs.items() for e in members}
        save(OUT/'stac_rows.json',[dict(i=i,doc=ids[i],gold=label,predicted=win[i],
            local=predicted['local_mean'][i]) for i,label in enumerate(gold)])
    save(OUT/'stac.json',report)
    print('STAC',report['test']['ensemble'],report['accuracy_ci'],flush=True)


def score_ru():
    result={}
    for split in ['dev','test','challenge','routing']:
        x=rows(split)
        docs,_=russian(split)
        labels,models,meta=collect(['ru'],split)
        assert list(docs)==[r['id'] for r in x]
        pred={}
        for k,p in models.items():
            if k=='ru_mean':
                continue
            acts=[[labels[p[e.index].argmax()] for e in group] for group in docs.values()]
            states=bridge(x,method='encoder',actions=acts)
            pred[k]=scores(x,states)
        if split=='routing':
            flat=[dict(d,turns=[dict(t,reply=0) for t in d['turns']]) for d in x]
            pred['rules']=scores(x,bridge(x,method='rule'))
            pred['rules_flat']=scores(x,bridge(flat,method='rule'))
            save(OUT/'routing_control.json',{k:pred[k] for k in ('rules','rules_flat')})
        result[split]={name:summary(s) for name,s in pred.items()}
        if split=='dev':
            for key,run in meta.items():
                assert result[split][key]['joint']==run['best_dev']
        groups=[list(range(i,i+2)) for i in range(0,len(x),2)] if split!='challenge' else [[i] for i in range(len(x))]
        result[split+'_vs_pair17']=interval([r['focus'] for r in pred['ru_graph_17']],groups,
                                            [r['focus'] for r in pred['ru_pair_17']])
        if split!='dev':
            save(OUT/('ru_'+split+'.json'),pred['ensemble'])
    result['runs']=meta
    save(OUT/'ru.json',result)
    print('Russian',result['test']['ensemble'],result['challenge']['ensemble'],flush=True)


if __name__=='__main__':
    fetch()
    stac()
    score_ru()
