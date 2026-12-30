"""Export a blank form, check a review against the key, or compare two reviews."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from challenge import examples
from qwen import prompt as qwen_prompt

FIELDS=['id','задача','поле','диалог','ответ','основание','комментарий']


def prompt(d):
    topic,key=d['focus'].split('.')
    lines=[]
    for j,t in enumerate(d['turns'],1):
        link=f" → {t['reply']}" if t['reply'] else ''
        lines.append(f"{j}. {t['speaker']}{link} — {t['text']}")
    return [d['id'],topic,'срок' if key=='due' else 'исполнитель','\n'.join(lines)]


def export(dest):
    with dest.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';',lineterminator='\n')
        writer.writerow(FIELDS)
        for d in examples():
            writer.writerow(prompt(d)+['','',''])


def records(path):
    if path.suffix.lower() != '.xlsx':
        with path.open(encoding='utf-8-sig', newline='') as f:
            yield from csv.DictReader(f,delimiter=';')
        return
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise SystemExit('Для XLSX установите openpyxl==3.1.5 или используйте CSV') from error
    book = load_workbook(path,read_only=True,data_only=False,keep_links=False)
    try:
        sheet = book['Разметка']
        header = [str(x.value).lower().strip() for x in sheet[7][:7]]
        if header != FIELDS:
            raise ValueError(f'{path} — изменены столбцы формы')
        for row in sheet.iter_rows(min_row=8,max_col=7):
            if all(cell.value is None for cell in row):
                continue
            if any(cell.data_type=='f' or cell.is_date for cell in row):
                raise ValueError(f'{path} — даты и номера нужно записать текстом')
            yield dict(zip(FIELDS, ['' if cell.value is None else str(cell.value) for cell in row], strict=True))
    finally:
        book.close()


def normalize(value):
    return value.strip().lower().replace('ё','е')


def review(path):
    out={}
    base={d['id']:d for d in examples()}
    for record in records(path):
        key=record['id']
        if key not in base or key in out:
            raise ValueError(f'{path} — неизвестный или повторный ID {key}')
        if [record[k].replace('\r\n','\n') for k in FIELDS[:4]]!=prompt(base[key]):
            raise ValueError(f'{path}, {key} — изменена задача, поле или диалог')
        value=normalize(record['ответ'])
        raw=record['основание'].strip()
        if not value or not raw:
            raise ValueError(f'{path}, {key} — заполните ответ и основание')
        ids=() if raw=='-' else tuple(map(int,raw.split('+')))
        if not all(1<=n<=len(base[key]['turns']) for n in ids) or sorted(set(ids))!=list(ids) or (value!='-' and not ids):
            raise ValueError(f'{path}, {key} — неверные номера реплик')
        out[key]=(value,ids)
    if set(out)!=set(base):
        raise ValueError(f'{path} — должны быть все {len(base)} строк')
    return out


def compare(a,b):
    if not a or set(a)!=set(b):
        raise ValueError('Нужны два полных набора с одинаковыми ID')
    return dict(n=len(a),values=sum(a[k][0]==b[k][0] for k in a),
                evidence=sum(a[k]==b[k] for k in a),
                presence=sum((a[k][0]=='-')==(b[k][0]=='-') for k in a),
                conflicts=[k for k in sorted(a) if a[k]!=b[k]])


def reference():
    key={}
    for d in examples():
        gold=d['gold'][d['focus']]
        key[d['id']]=(normalize(gold['value'] or '-'),tuple(gold['support']))
    return key


def check_reference(answers):
    return compare(answers,reference())


def scores(answers):
    """Recompute value accuracy from the saved model outputs, ignoring stored hit flags."""
    data={d['id']:d for d in examples()}
    if set(answers)!=set(data):
        raise ValueError('Нужны ответы на все дополнительные вопросы')
    def load(file):
        return json.loads(Path('results',file+'.json').read_text(encoding='utf-8'))
    sources={
        'Правила':load('challenge_predictions')['rule'],
        'RuBERT':load('v2/ru_challenge'),
        'Qwen3-8B':load('extension/routing')['challenge']['frozen'],
        'Qwen3-8B + LoRA':load('extension/qwen_lora')['challenge'],
    }
    results={}
    for model,rows in sources.items():
        if len(rows)!=len(data) or {r['id'] for r in rows}!=set(data):
            raise ValueError(f'{model} — неверные ID прогнозов')
        hits={'owner':0,'due':0}
        for row in rows:
            item=data[row['id']]
            if 'state' in row:
                value=row['state'][item['focus']]['value']
            else:
                message,choices=qwen_prompt({k:v for k,v in item.items() if k!='gold'})
                logits=row['logits']
                if (choices!=row['choices'] or sha256(message.encode()).hexdigest()!=row['digest']
                        or len(logits)!=len(choices) or not all(map(math.isfinite,logits))):
                    raise ValueError(f"{model} — проверьте прогноз {item['id']}")
                value=choices[logits.index(max(logits))]
            if normalize(value or '-')==answers[item['id']][0]:
                hits[item['focus'].split('.')[1]]+=1
        results[model]=(hits['owner'],hits['due'])
    return results


def agreement(a,b):
    """Cohen's kappa only on the common binary decision-present label set."""
    result=compare(a,b)
    n,matches=result['n'],result['presence']
    na,nb=(sum(v[0]=='-' for v in group.values()) for group in (a,b))
    # Integer arithmetic makes the undefined, all-constant case explicit.
    expected=na*nb+(n-na)*(n-nb)
    kappa=(matches*n-expected)/(n*n-expected) if expected<n*n else None
    return dict(result,kappa=kappa)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,metavar='FORM',help='Сравнить одну форму с исходным ключом')
    p.add_argument('--scores',action='store_true',help='Пересчитать результаты моделей по ключу или по форме')
    p.add_argument('reviews',type=Path,nargs='*')
    args=p.parse_args()
    if (args.reference or args.scores) and args.reviews:
        p.error('Для сверки одной формы укажите её после --reference.')
    if args.reference:
        submitted=review(args.reference)
        r=check_reference(submitted)
        print('Сверка с исходным ключом')
    elif args.scores:
        r=None
    elif not args.reviews:
        export(Path('docs/review.csv'))
        raise SystemExit(0)
    elif len(args.reviews)==2:
        a,b=map(review,args.reviews)
        r=agreement(a,b)
    else:
        p.error('Нужно ровно два заполненных файла.')
    if r:
        for key,label in [('presence','Наличие решения'),('values','Ответ'),('evidence','Ответ и основание')]:
            print(label,'—',r[key],'из',r['n'],f"({r[key]/r['n']:.1%})")
        if 'kappa' in r:
            print('Каппа Коэна для наличия решения —',
                  'не определена' if r['kappa'] is None else round(r['kappa'],3))
        print('Расхождения —',', '.join(r['conflicts']) or 'нет')
    if args.scores:
        print('Оценка по форме' if args.reference else 'Оценка по исходному ключу')
        print('Метод | Исполнитель /16 | Срок /16 | Всего /32')
        for name,(owners,dates) in scores(submitted if args.reference else reference()).items():
            print(name,owners,dates,owners+dates,sep=' | ')
