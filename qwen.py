"""One multiple-choice query per focus field. GPU only, no free generation."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import re
from challenge import examples

DAYS = ['понедельник','вторник','среда','четверг','пятница','суббота','воскресенье']
WEEK = dict(zip(['понедельник','вторник','среду','четверг','пятницу','субботу','воскресенье',
                 'понедельнику','вторнику','среде','четвергу','пятнице','субботе','воскресенью'],DAYS*2))
WEEK.update({x:x for x in DAYS})


def prompt(d,reverse=False):
    topic, kind = d['focus'].split('.')
    text = '\n'.join(f"{i}. {t['speaker']}" + (f" (ответ на {t['reply']})" if t['reply'] else '')
                     + ': '+t['text'] for i,t in enumerate(d['turns'],1))
    if kind=='owner':
        options = d['people'][:]
        question = 'Кто сейчас отвечает за задачу'
    else:
        matches = re.findall(r'\b(?:\d{1,2} (?:декабря|января|марта|апреля|мая|июня)|'+'|'.join(WEEK)+r')\b', text.lower())
        options = sorted({WEEK.get(x,x) for x in matches})
        question = 'Какой сейчас согласован срок задачи'
    options.append(None)
    random.Random(d.get('pair',d['id'])).shuffle(options)
    if reverse:
        options.reverse()
    choices = '\n'.join(f'{i} — {v or "не определено"}' for i,v in enumerate(options))
    msg = ('Прочитай рабочий чат по порядку. Учитывай только действующие решения. '
           'Предложение меняет решение только после согласия. Отказ сохраняет старое решение. '
           'Если назначение снято или договорённости нет, выбери «не определено».\n'
           f'{text}\n{question} «{topic}»?\n{choices}\nОтветь только одной цифрой.')
    return msg, options


def inputs():
    yield from (json.loads(x) for x in Path('data/test.jsonl').read_text().splitlines())
    yield from examples()


def demonstrations():
    # The first matched training pair for each target type, in file order.
    result={}
    for line in Path('data/train.jsonl').read_text().splitlines():
        d=json.loads(line)
        key=d['focus'].split('.')[-1]
        pack=result.setdefault(key,[])
        if len(pack)<2:
            text,options=prompt(d)
            answer=options.index(d['gold'][d['focus']]['value'])
            pack.append(f'{text}\nОтвет: {answer}')
        if len(result)==2 and all(len(v)==2 for v in result.values()):
            return {k:'Два примера.\n'+'\n\n'.join(v)+'\n\nНовый чат.\n' for k,v in result.items()}


def jobs(reverse=False,few=False):
    demo=demonstrations() if few else None
    for d in inputs():
        msg, choices = prompt({k:d[k] for k in ('id','people','turns','focus','pair') if k in d},reverse=reverse)
        if demo:
            msg=demo[d['focus'].split('.')[-1]]+msg
        assert len(choices)<=10
        yield d['id'], msg, choices, hashlib.sha256(msg.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',default='Qwen/Qwen3-8B')
    parser.add_argument('--revision',default='main')
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--out',type=Path,default=Path('results/qwen.jsonl'))
    parser.add_argument('--reverse',action='store_true')
    parser.add_argument('--few',action='store_true')
    args=parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from huggingface_hub import model_info
    assert torch.cuda.is_available(), 'CUDA GPU required'
    rev=model_info(args.model,revision=args.revision).sha
    args.out.parent.mkdir(exist_ok=True,parents=True)
    records=list(jobs(args.reverse,args.few))
    old=[json.loads(s) for s in args.out.read_text().splitlines()] if args.out.exists() else []
    assert len(old)<=len(records)
    for row,(ident,_,choices,digest) in zip(old,records):
        assert (row['id'],row['choices'],row['digest'],row['model'],row['rev'])==(ident,choices,digest,args.model,rev)
    if len(old)==len(records):
        return
    print('GPU:',torch.cuda.get_device_name(),args.model,rev,'start',len(old),flush=True)
    tok=AutoTokenizer.from_pretrained(args.model,revision=rev,padding_side='left')
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=rev,dtype=torch.bfloat16,
                                  device_map={'':'cuda:0'},use_safetensors=True).eval()
    digits=[tok.encode(str(i),add_special_tokens=False) for i in range(10)]
    assert all(len(d)==1 for d in digits)
    with torch.inference_mode(), args.out.open('a') as f:
        for i in range(len(old),len(records),args.batch):
            group=records[i:i+args.batch]
            texts=[tok.apply_chat_template([dict(role='user',content=msg)],tokenize=False,
                        add_generation_prompt=True,enable_thinking=False) for _,msg,_,_ in group]
            batch=tok(texts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
            logits=model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, [d[0] for d in digits]].float().cpu()
            for (ident,_,choices,digest), row in zip(group,logits):
                scores=row[:len(choices)]
                pred=choices[scores.argmax().item()]
                rec=dict(id=ident,prediction=pred,choices=choices,logits=scores.tolist(),
                         digest=digest,model=args.model,rev=rev)
                f.write(json.dumps(rec,ensure_ascii=False)+'\n')
            f.flush()
            if i%64==0 or i+len(group)==len(records):
                print(i+len(group),'/',len(records),flush=True)


if __name__=='__main__':
    main()
