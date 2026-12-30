"""Counterfactual reply routing. Both twins have byte-identical speakers and bodies."""
from random import Random
from pathlib import Path
import json


def routing():
    rand=Random('DecisionTrace/route/1')
    roster=['Алиса','Тимур','Борис','Полина']
    tasks=['подкаст','гайд','обзор','опрос','пилот','конкурс','показ','тизер']
    yes=['Согласен','Окей','Хорошо','Утверждаем','Да, так и сделаем','По рукам','Договорились','Давай']
    no=['Отбой','Не надо','Нет, оставим','Против','Не подходит','Не меняем','Не стоит','Оставим как есть']
    for i in range(160):
        topics=rand.sample(tasks,2)
        keys=[t+'.'+f for t in topics for f in ('owner','due')]
        if i%4==0:
            focus,other=keys[0],keys[2]
        elif i%4==1:
            focus,other=keys[1],keys[3]
        elif i%4==2:
            focus,other=keys[0],keys[3]
        else:
            focus,other=keys[1],keys[2]
        people=rand.sample(roster,4)
        dates=rand.sample([f'{d} июня' for d in range(1,29)],4)
        vals={k:(people if k.endswith('owner') else dates)[(j//2)*2:(j//2)*2+2] for j,k in enumerate(keys)}
        speakers=rand.sample(roster,4)
        order=keys.copy()
        rand.shuffle(order)
        turns=[]
        gold={}
        for j,k in enumerate(order):
            t,f=k.split('.')
            msg=(f'{t} делает ' if f=='owner' else f'{t} сдаём ')+vals[k][0]
            turns.append(dict(speaker=people[j],text=msg,reply=0))
            gold[k]=dict(value=vals[k][0],support=[j+1])
        offers=rand.sample([focus,other],2)
        for j,k in enumerate(offers):
            t,f=k.split('.')
            val=vals[k][1]
            msg=(f'Может, {t} возьмёт {val}?' if f=='owner' else f'Может, {t} на {val}?')
            turns.append(dict(speaker=speakers[j],text=msg,reply=0))
        votes=rand.sample([True,False],2)
        for j,v in enumerate(votes):
            turns.append(dict(speaker=speakers[j+2],text=rand.choice(yes if v else no),reply=0))
        pair=f'route-{i:03}'
        for branch in [0,1]:
            x=[t.copy() for t in turns]
            y=dict(gold)
            for j,accept in enumerate(votes):
                target=j^branch
                x[6+j]['reply']=5+target
                k=offers[target]
                if accept:
                    y[k]=dict(value=vals[k][1],support=[5+target,7+j])
            yield dict(id=f'{pair}-{branch}',pair=pair,kind='routing',people=people,topics=topics,
                       focus=focus,turns=x,gold=y)


if __name__=='__main__':
    Path('data/routing.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in routing()))
