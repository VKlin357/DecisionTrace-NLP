"""Optional Apple Silicon baseline. Score only the first answer digit."""
import argparse
import json
import random
from pathlib import Path
import re
from challenge import examples

DAYS = ['понедельник','вторник','среда','четверг','пятница','суббота','воскресенье']
WEEK = dict(zip(['понедельник','вторник','среду','четверг','пятницу','субботу','воскресенье',
                 'понедельнику','вторнику','среде','четвергу','пятнице','субботе','воскресенью'],DAYS*2))
WEEK.update({x:x for x in DAYS})


def prompt(d):
    topic, kind = d['focus'].split('.')
    text = '\n'.join(f"{i}. {t['speaker']}" + (f" (ответ на {t['reply']})" if t['reply'] else '')
                     + ': '+t['text'] for i,t in enumerate(d['turns'],1))
    if kind=='owner':
        options = d['people'][:]
        question = 'Кто сейчас отвечает за задачу'
    else:
        matches = re.findall(r'\b(?:\d{1,2} (?:декабря|января|марта|апреля|мая)|'+'|'.join(WEEK)+r')\b', text.lower())
        options = sorted({WEEK.get(x,x) for x in matches})
        question = 'Какой сейчас согласован срок задачи'
    options.append(None)
    random.Random(d['id']).shuffle(options)
    choices = '\n'.join(f'{i} — {v or "не определено"}' for i,v in enumerate(options))
    msg = ('Прочитай рабочий чат по порядку. Учитывай только действующие решения. '
           'Предложение меняет решение только после согласия. Отказ сохраняет старое решение. '
           'Если назначение снято или договорённости нет, выбери «не определено».\n'
           f'{text}\n{question} «{topic}»?\n{choices}\nОтветь только одной цифрой.')
    return msg, options


def subset():
    yield from examples()
    data=[json.loads(line) for line in Path('data/test.jsonl').read_text().splitlines()]
    for idx in random.Random(128).sample(range(len(data)//2), 32):
        yield from data[2*idx:2*idx+2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('--out',default='results/qwen.jsonl')
    args=parser.parse_args()
    import mlx.core as mx
    from mlx_lm import load
    model,tok = load(args.model)
    with open(args.out,'w') as f:
        for d in subset():
            msg, choices = prompt(d)
            ids=tok.apply_chat_template([dict(role='user',content=msg)],tokenize=True,
                                        add_generation_prompt=True,enable_thinking=False)
            ids = ids if isinstance(ids,list) else ids['input_ids']
            nums = [tok.encode(str(i),add_special_tokens=False) for i in range(len(choices))]
            assert all(len(n)==1 for n in nums)
            logits = model(mx.array([ids]))[0,-1,[n[0] for n in nums]]
            pred = choices[mx.argmax(logits).item()]
            f.write(json.dumps(dict(id=d['id'],prediction=pred,choices=choices),ensure_ascii=False)+'\n')
            f.flush()


if __name__=='__main__':
    main()
