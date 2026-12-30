"""Fit on train only, checkpoint on dev, export logits without reading STAC test labels."""
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from transformers import AutoTokenizer,get_linear_schedule_with_warmup,set_seed
from .network import TraceNet
from .corpus import load,neighbourhood,russian

MODELS={
    'roberta':('FacebookAI/roberta-base','e2da8e2f811d1448a5b465c236feacd80ffbac7b',2e-5),
    'deberta':('microsoft/deberta-v3-base','8ccc9b6f36199bec6961081d44eb72fb3f7353f3',1.5e-5),
    'ru':('cointegrated/rubert-tiny2','e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae',5e-5),
}
OUT=Path('results/v2')
SEEDS=[17,31,53]


class Corpus:
    def __init__(self,split,tok,ru,reader=load):
        docs,labels=russian(split) if ru else reader(split,labels=(split!='test'))
        self.docs=list(docs.values())
        self.keys=list(docs)
        self.labels=labels
        self.sizes=list(map(len,self.docs))
        self.edges=sorted((e for group in self.docs for e in group),key=lambda e:e.index)
        assert [e.index for e in self.edges]==list(range(len(self.edges)))
        self.n=len(self.edges)
        self.meta=torch.tensor([e.meta for e in self.edges],device='cuda')
        self.pairs=[list(neighbourhood(group)) for group in self.docs]
        data=tok([e.first for e in self.edges],[e.second for e in self.edges],
                 truncation=True,max_length=96,padding=False)
        self.width=np.array([len(row) for row in data['input_ids']])
        self.tokens={k:torch.tensor([row+[tok.pad_token_id if k=='input_ids' else 0]*(96-len(row))
                  for row in values],device='cuda') for k,values in data.items()}

    def plan(self,seed,limit):
        rng=random.Random(seed)
        groups=list(range(len(self.docs)))
        rng.shuffle(groups)
        batches=[]
        batch=[]
        size=0
        for d in groups:
            if size+self.sizes[d]>limit and batch:
                batches.append(batch)
                batch=[]
                size=0
            batch.append(d)
            size+=self.sizes[d]
        return batches+([batch] if batch else [])

    def pack(self,group):
        indices=[]
        channels=[]
        for d in group:
            offset=len(indices)
            indices.extend(e.index for e in self.docs[d])
            channels.extend((r,i+offset,j+offset) for r,i,j in self.pairs[d])
        n=len(indices)
        a=np.zeros((4,n,n),np.float32)
        if channels:
            a[tuple(np.array(channels).T)]=1
        limit=int((self.width[indices].max()+7)//8)*8
        ids=torch.tensor(indices,device='cuda')
        return ids,{k:t[ids,:limit] for k,t in self.tokens.items()},self.meta[ids],torch.from_numpy(a).cuda()


@torch.no_grad()
def infer(model,corpus,classes):
    model.eval()
    preds=torch.empty(corpus.n,len(classes),device='cuda')
    local=torch.empty_like(preds)
    for batch in corpus.plan(42,160):
        indices,t,m,a=corpus.pack(batch)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p,l=model(t,m,a)
        preds[indices]=p.float()
        local[indices]=l.float()
    return preds.cpu().numpy(),local.cpu().numpy()


def ru_score(corpus,split,pred,classes):
    from common import rows,bridge,scores
    x=rows(split)
    assert [r['id'] for r in x]==corpus.keys
    acts=[[classes[pred[e.index].argmax()] for e in group] for group in corpus.docs]
    state=bridge(x,method='encoder',actions=acts)
    return sum(r['joint'] for r in scores(x,state))


def train(name,seed,graph,epochs,*, reader=load, destination=OUT, tag=None,
          variant='full', spec=None, checkpoint=False):
    start=time.monotonic()
    ru=name=='ru'
    tag=tag or f'{name}_{"graph" if graph else "pair"}_{seed}'
    path=destination/(tag+'.json')
    if path.exists():
        raise FileExistsError(path)
    set_seed(seed)
    source,rev,rate=spec or MODELS[name]
    print(tag,source,rev,torch.cuda.get_device_name(),flush=True)
    tok=AutoTokenizer.from_pretrained(source,revision=rev,trust_remote_code=False)
    trainset,dev=[Corpus(s,tok,ru,reader) for s in ('train','dev')]
    classes=sorted(set(trainset.labels))
    y=torch.tensor([classes.index(s) for s in trainset.labels],device='cuda')
    model=TraceNet(source,rev,trainset.meta.shape[1],len(classes),graph).cuda()
    model.variant=variant
    if checkpoint:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    plans=[trainset.plan(seed+i,128 if ru else 48) for i in range(epochs)]
    total=sum(map(len,plans))
    head=[p for k,p in model.named_parameters() if not k.startswith('encoder.')]
    opt=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=rate),
                           dict(params=head,lr=5e-4)],weight_decay=.01,fused=True)
    schedule=get_linear_schedule_with_warmup(opt,round(.08*total),total)
    history=[]
    best=-1
    best_state=None
    for epoch,batches in enumerate(plans,1):
        model.train()
        losses=[]
        for batch in batches:
            idx,t,m,a=trainset.pack(batch)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits,local=model(t,m,a)
                loss=cross_entropy(logits,y[idx])
                if graph and variant!='no_aux':
                    loss=loss+.25*cross_entropy(local,y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            schedule.step()
            losses.append(loss.detach())
        pred,_=infer(model,dev,classes)
        score=ru_score(dev,'dev',pred,classes) if ru else sum(
            classes[v.argmax()]==label for v,label in zip(pred,dev.labels))
        history.append(dict(epoch=epoch,loss=round(torch.stack(losses).mean().item(),5),
              dev_correct=score,seconds=round(time.monotonic()-start,1)))
        print(tag,history[-1],flush=True)
        if score>best:
            best=score
            best_state={k:p.detach().cpu().clone() for k,p in model.state_dict().items()}
            selected=epoch
    model.load_state_dict(best_state)
    rec=dict(model=source,rev=rev,seed=seed,graph=graph,classes=classes,history=history,
             selected=selected,parameters=sum(p.numel() for p in model.parameters()))
    for split in (['dev','test','challenge','routing'] if ru else ['dev','test']):
        corpus=dev if split=='dev' else Corpus(split,tok,ru,reader)
        logits,local=infer(model,corpus,classes)
        assert np.isfinite(logits).all()
        rec[split]=dict(logits=logits.tolist(),local=local.tolist() if graph else None)
    path.parent.mkdir(parents=True,exist_ok=True)
    if destination!=OUT:
        rec.update(variant=variant,checkpoint=checkpoint,device=torch.cuda.get_device_name(),
                   peak_bytes=torch.cuda.max_memory_allocated(),seconds=round(time.monotonic()-start,2))
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n')
    temp.replace(path)
    print(tag,'saved',selected,'in',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=MODELS)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=17)
    parser.add_argument('--pair',action='store_true')
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('A CUDA GPU is required')
    train(args.model,args.seed,not args.pair,4 if args.model=='ru' else 5)
