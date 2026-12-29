"""Export a blank evaluation form or compare two completed independent reviews."""
import argparse
import csv
from pathlib import Path
from challenge import examples

FIELDS=['id','задача','поле','диалог','ответ','основание','комментарий']


def export(dest):
    with dest.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';',lineterminator='\n')
        writer.writerow(FIELDS)
        for d in examples():
            topic,key=d['focus'].split('.')
            lines=[]
            for j,t in enumerate(d['turns'],1):
                link=f" → {t['reply']}" if t['reply'] else ''
                lines.append(f"{j}. {t['speaker']}{link} — {t['text']}")
            writer.writerow([d['id'],topic,'срок' if key=='due' else 'исполнитель','\n'.join(lines),'','',''])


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


def review(path):
    out={}
    base={d['id']:len(d['turns']) for d in examples()}
    for record in records(path):
        key=record['id']
        if key not in base or key in out:
            raise ValueError(f'{path} — неизвестный или повторный ID {key}')
        value=record['ответ'].strip().lower().replace('ё','е')
        raw=record['основание'].strip()
        if not value or not raw:
            raise ValueError(f'{path}, {key} — заполните ответ и основание')
        ids=() if raw=='-' else tuple(map(int,raw.split('+')))
        if not all(1<=n<=base[key] for n in ids) or sorted(set(ids))!=list(ids) or (value!='-' and not ids):
            raise ValueError(f'{path}, {key} — неверные номера реплик')
        out[key]=(value,ids)
    if set(out)!=set(base):
        raise ValueError(f'{path} — должны быть все {len(base)} строк')
    return out


def agreement(a,b):
    """Cohen's kappa only on the common binary decision-present label set."""
    if not a or set(a)!=set(b):
        raise ValueError('Нужны два полных набора с одинаковыми ID')
    n=len(a)
    matches=sum((a[k][0]=='-')==(b[k][0]=='-') for k in a)
    na,nb=(sum(v[0]=='-' for v in group.values()) for group in (a,b))
    # Integer arithmetic makes the undefined, all-constant case explicit.
    expected=na*nb+(n-na)*(n-nb)
    kappa=(matches*n-expected)/(n*n-expected) if expected<n*n else None
    return dict(n=n,values=sum(a[k][0]==b[k][0] for k in a),
                evidence=sum(a[k]==b[k] for k in a),presence=matches,kappa=kappa,
                conflicts=[k for k in sorted(a) if a[k]!=b[k]])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reviews',type=Path,nargs='*')
    args=p.parse_args()
    if not args.reviews:
        export(Path('docs/review.csv'))
    elif len(args.reviews)==2:
        a,b=map(review,args.reviews)
        r=agreement(a,b)
        for key,label in [('presence','Наличие решения'),('values','Ответ'),('evidence','Ответ и основание')]:
            print(label,'—',r[key],'из',r['n'],f"({r[key]/r['n']:.1%})")
        print('Каппа Коэна для наличия решения —',
              'не определена' if r['kappa'] is None else round(r['kappa'],3))
        print('Обсудить',', '.join(r['conflicts']) or 'расхождений нет')
    else:
        p.error('Нужно ровно два заполненных файла.')
