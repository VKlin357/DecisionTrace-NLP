"""Small pretrained Russian encoder fine-tuned on the training speech acts."""
import argparse
import random
import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer,set_seed
from huggingface_hub import model_info
from common import rows,save,bridge

SOURCE='cointegrated/rubert-tiny2'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--revision',default='main')
    args=parser.parse_args()
    assert torch.cuda.is_available()
    set_seed(17)
    train=rows('train')
    x=[m for group in bridge(train,action='mask') for m in group]
    labels=[s for r in train for s in r['acts']]
    classes=sorted(set(labels))
    y=torch.tensor([classes.index(s) for s in labels],device='cuda')
    rev=model_info(SOURCE,revision=args.revision).sha
    tok=AutoTokenizer.from_pretrained(SOURCE,revision=rev)
    model=AutoModelForSequenceClassification.from_pretrained(
        SOURCE,revision=rev,num_labels=len(classes),use_safetensors=True).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.01)

    def inputs(text):
        return tok(text,padding=True,truncation=True,max_length=64,return_tensors='pt').to('cuda')

    model.train()
    order=list(range(len(x)))
    steps=[]
    for epoch in range(3):
        random.shuffle(order)
        for i in range(0,len(order),128):
            idx=order[i:i+128]
            opt.zero_grad(set_to_none=True)
            out=model(**inputs([x[j] for j in idx]),labels=y[idx])
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            steps.append(out.loss.detach().item())
        print(epoch+1,steps[-1],flush=True)

    model.eval()
    result=dict(source=SOURCE,rev=rev,classes=classes,final_loss=steps[-1])
    with torch.inference_mode():
        for split in ('dev','test','challenge'):
            rows_in=rows(split)
            texts=bridge(rows_in,action='mask')
            unique=sorted(set(s for g in texts for s in g))
            lookup={}
            for i in range(0,len(unique),128):
                group=unique[i:i+128]
                pred=model(**inputs(group)).logits.argmax(-1).tolist()
                lookup.update({s:classes[j] for s,j in zip(group,pred)})
            result[split]={row['id']:[lookup[t] for t in group] for row,group in zip(rows_in,texts)}
    save('results/encoder.json',result)


if __name__=='__main__':
    main()
