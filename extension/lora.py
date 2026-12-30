"""Fit Qwen3 to the original digit-choice task. No generation or gold text in prompts."""
from hashlib import sha256
from pathlib import Path
import json
import random
import time
import torch
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup, set_seed
from common import rows
from qwen import prompt
from .plan import QWEN, QREV, OUT


def run():
    target=OUT/'qwen_lora.json'
    if target.exists():
        return
    start=time.monotonic()
    set_seed(17)
    tok=AutoTokenizer.from_pretrained(QWEN,revision=QREV,padding_side='left')
    base=AutoModelForCausalLM.from_pretrained(QWEN,revision=QREV,dtype=torch.bfloat16,
                      device_map={'':'cuda:0'},use_safetensors=True,attn_implementation='sdpa')
    base.config.use_cache=False
    config=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=['q_proj','v_proj'],
                      task_type=TaskType.CAUSAL_LM,bias='none')
    model=get_peft_model(base,config)
    model.print_trainable_parameters()
    digits=[tok.encode(str(i),add_special_tokens=False) for i in range(10)]
    assert all(len(d)==1 for d in digits)
    digit_ids=torch.tensor([d[0] for d in digits],device='cuda')
    def prepare(split,reverse=False):
        items=[]
        for r in rows(split):
            safe={k:r[k] for k in ('id','pair','turns','people','focus') if k in r}
            msg,choices=prompt(safe,reverse)
            text=tok.apply_chat_template([dict(role='user',content=msg)],tokenize=False,
                                       add_generation_prompt=True,enable_thinking=False)
            ids=tok.encode(text,add_special_tokens=False)
            label=None
            if split in ('train','dev'):
                label=choices.index(r['gold'][r['focus']]['value'])
            items.append(dict(id=r['id'],ids=ids,choices=choices,y=label,digest=sha256(msg.encode()).hexdigest()))
        return items

    def batch(items):
        maxlen=((max(len(x['ids']) for x in items)+7)//8)*8
        ids=[([tok.pad_token_id]*(maxlen-len(x['ids']))+x['ids']) for x in items]
        mask=[([0]*(maxlen-len(x['ids']))+[1]*len(x['ids'])) for x in items]
        logits=model(input_ids=torch.tensor(ids,device='cuda'),attention_mask=torch.tensor(mask,device='cuda'),
                     use_cache=False,logits_to_keep=1).logits[:,-1,digit_ids].float()
        allowed=torch.arange(10,device='cuda')[None,:]<torch.tensor([len(x['choices']) for x in items],device='cuda')[:,None]
        return logits.masked_fill(~allowed,-1e9)

    @torch.no_grad()
    def infer(items):
        model.eval()
        result=[]
        for i in range(0,len(items),12):
            group=items[i:i+12]
            vals=batch(group).cpu().tolist()
            for item,row in zip(group,vals,strict=True):
                result.append({k:item[k] for k in ('id','choices','digest')}|
                              dict(logits=row[:len(item['choices'])]))
        return result

    train,dev=prepare('train'),prepare('dev')
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01,fused=True)
    total=2*len(train)//16
    schedule=get_linear_schedule_with_warmup(opt,round(.05*total),total)
    history=[]
    best=-1
    print('QWEN start',len(train),max(len(x['ids']) for x in train),flush=True)
    assert len(train)%16==0
    for epoch in (1,2):
        model.train()
        order=train[:]
        random.Random(16+epoch).shuffle(order)
        losses=[]
        for i in range(0,len(order),16):
            opt.zero_grad(set_to_none=True)
            for k in range(i,i+16,4):
                group=order[k:k+4]
                y=torch.tensor([x['y'] for x in group],device='cuda')
                loss=torch.nn.functional.cross_entropy(batch(group),y)
                (loss/4).backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            schedule.step()
            if i%320==0:
                print('QWEN',epoch,i,round(time.monotonic()-start,1),flush=True)
        predictions=infer(dev)
        correct=sum(r['logits'].index(max(r['logits']))==item['y'] for r,item in zip(predictions,dev,strict=True))
        history.append(dict(epoch=epoch,loss=torch.stack(losses).mean().item(),dev_correct=correct,
                            seconds=round(time.monotonic()-start,2)))
        print('QWEN',history[-1],flush=True)
        if correct>best:
            best=correct
            selected=epoch
            weights={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
            chosen=predictions
    set_peft_model_state_dict(model,weights)
    model.eval()
    adapter=OUT/'adapter'
    model.save_pretrained(adapter,safe_serialization=True,save_embedding_layers=False)
    rec=dict(model=QWEN,revision=QREV,history=history,seed=17,selected=selected,
             trainable=sum(p.numel() for p in params),dev=chosen,device=torch.cuda.get_device_name())
    for name in ('test','challenge'):
        for rev in (False,True):
            rec[name+('_reverse' if rev else '')]=infer(prepare(name,rev))
    rec.update(peak_bytes=torch.cuda.max_memory_allocated(),seconds=round(time.monotonic()-start,2))
    temp=target.with_suffix('.partial')
    temp.write_text(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(target)
    print('QWEN DONE',selected,rec['seconds'],flush=True)


if __name__=='__main__':
    run()
