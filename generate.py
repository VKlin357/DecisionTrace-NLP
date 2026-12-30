"""Generate counterfactual pairs with a known intervention. No model code here."""
import json
from pathlib import Path
import random

# Each split has independent wording banks, tasks, people, and date ranges.
BANK = {
 'train': {
 'topics':'макет ролик заявка смета сайт сборка план бюджет лендинг встреча',
 'people':'Денис Катя Рома Зоя', 'month':'марта',
 'owner':'{t}: отвечает {v}|фиксируем: {t} — {v}|{t} делает {v}|{t} теперь ведёт {v}|решили, за задачу «{t}» отвечает {v}|{t}: назначаем, в деле {v}|точно {v} займётся задачей «{t}»|{t}: исполнитель {v}',
 'due':'{t} — {v}|{t} сдаём {v}|дедлайн по задаче «{t}» — {v}|{t} переносим на {v}|решено, {t} к сроку {v}|срок для «{t}» теперь {v}|{t}: фиксируем {v}|договорились, {t} на {v}',
 'ask_owner':'может, {t} возьмёт {v}?|предлагаю вариант: {t} — {v}|как насчёт того, что {t} сделает {v}?|а если {t} возьмёт {v}?|{t}: мб {v} вместо меня?|давайте {t} сделает {v}',
 'ask_due':'может, {t} на {v}?|предлагаю перенести «{t}» на {v}|давайте {t} на {v}|как вам {v} для задачи «{t}»?|{t}: го лучше {v}?|а если {t} сдадим {v}?',
 'yes':'да|ок|согласен|окей, договорились|утверждаем|давай|да, меняем|по рукам|хорошо, так и сделаем|фиксируем|берём этот вариант|поддерживаю|принято|подтверждаю',
 'no':'нет|не согласен|оставим как есть|не подходит|нет, не надо|против|не меняем|отклоняем|давайте без изменений|не, оставим старое|отбой, не переносим|я против|не стоит',
 'clear_owner':'{t}: пока без исполнителя|{t}: снимаем ответственного|{t}: больше никто не отвечает',
 'clear_due':'{t}: отменяем срок|{t} теперь без даты|дедлайн снят, задача «{t}»',
 'noise':'скиньте ссылку|ага, посмотрю файл|у кого есть доступ?|доброе утро|я на обеде|звонок закончился|спасибо за помощь|тесты зелёные|включите звук|увидимся в офисе'},
 'dev': {
 'topics':'логотип анкета блокнот витрина модуль', 'people':'Ева Ира Лев Павел','month':'апреля',
 'owner':'{t}: теперь отвечает {v}|за «{t}» отвечает {v}, решили|{t} забирает {v}',
 'due':'{t} теперь на {v}|{t}: сдача {v}|утвердили {v} для «{t}»',
 'ask_owner':'предлагаю, пусть {t} сделает {v}|{t} поручим кому? может, {v}?|а давайте {t} возьмёт {v}?',
 'ask_due':'го сдвинем «{t}» на {v}?|предлагаю дату {v} для «{t}»|{t} лучше {v}?',
 'yes':'ок, подходит|да, согласовано|договорились тогда|давай так|устраивает',
 'no':'нет, спасибо|против этого|не, не пойдёт|пока не меняем|оставляем прежний вариант',
 'clear_owner':'{t}: ответственного сняли|за «{t}» пока никто не отвечает',
 'clear_due':'{t} — срок отменяем|{t} пока без даты',
 'noise':'пинг|буду через час|как дела с доступом?|нужен звонок|отправил в личку'},
 'test': {
 'topics':'каталог релиз буклет договор пост рассылка прототип баннер',
 'people':'Вера Марк Олег Нина','month':'мая',
 'owner':'за «{t}» теперь отвечает {v}|{t}: работу берёт {v}|{v} ведёт «{t}», решено|{t} в итоге готовит {v}|{t} переходит к коллеге, это {v}',
 'due':'{t}: финальная дата {v}|по задаче «{t}» согласовали {v}|{t} отдаём {v}|теперь «{t}» надо сдать {v}|{t}: записал новый срок, {v}',
 'ask_owner':'{t}: как вам кандидатура {v}?|есть предложение, {t} возьмёт {v}|{v} может взять «{t}»?|давайте «{t}» поручим коллеге, как вам {v}?|по задаче «{t}» есть идея — {v}, как вам?',
 'ask_due':'{t} сдвинем на {v}?|есть предложение по задаче «{t}» — {v}|что если {t} будет {v}?|давайте попробуем {v} для задачи «{t}»|{t}: как смотрите на {v}?',
 'yes':'да, принимаем|мне подходит, давайте|утвердили|всё, договорились|ок, записываю|согласна|пусть будет так|да, берём|идёт|подтверждаем',
 'no':'нет уж|абсолютно против|не подходит, увы|нет, давайте по-старому|отказываюсь|не, без изменений|не принимаем|ничего не меняем|не вариант|сохраняем старое',
 'clear_owner':'{t}: никто пока не назначен|{t} остаётся без ответственного|{t}: убираем исполнителя',
 'clear_due':'{t}: больше нет дедлайна|дату для «{t}» отменили|{t} остаётся без срока',
 'noise':'прислали доступ|кофе кто-нибудь хочет?|скоро вернусь|ссылку видел|я из дома|а запись идёт?|обновил файл|запускайте без меня'}
}
SIZES = {'train':800,'dev':120,'test':240}
KINDS = ['change','crossed','vacant','cancelled','delayed','superseded']


def pair(split,i,rng):
    bank=BANK[split]
    topics=rng.sample(bank['topics'].split(),2)
    people=bank['people'].split()
    dates=[str(n)+' '+bank['month'] for n in rng.sample(range(1,29),4)]
    keys=[t+'.'+f for t in topics for f in ('owner','due')]
    focus,other,third,last=rng.sample(keys,4)
    kind=KINDS[i%len(KINDS)]
    values={k:rng.sample(people if k.endswith('owner') else dates,3) for k in keys}
    gold={k:{'value':None,'support':[]} for k in keys}
    turns=[]
    acts=[]

    def add(act,key=None,index=0,reply=0):
        role=act
        if key:
            task,field=key.split('.')
            if act=='set':
                role=field
            if act in ('ask','clear'):
                role=act+'_'+field
        previous = turns[reply-1]['speaker'] if reply else turns[-1]['speaker'] if act in ('yes','no') else None
        speaker=rng.choice([x for x in people if x!=previous])
        body=rng.choice(bank[role].split('|'))
        if key:
            value=values[key][index]
            body=body.format(t=task,v=value)
        turns.append(dict(speaker=speaker,text=body,reply=reply))
        acts.append(act)
        if act in ('set','clear'):
            gold[key]=dict(value=value if act=='set' else None,support=[len(turns)])
        return len(turns)

    start=keys[:]
    rng.shuffle(start)
    for k in start:
        if k==focus and kind=='vacant':
            continue
        if k!=focus and rng.random()<.14:
            continue
        add('set',k)
        if rng.random()<.28:
            add('noise')
    if kind=='cancelled':
        add('clear',focus)
    if kind=='superseded':
        add('set',focus,2)
    if rng.random()<.45:
        add('clear',last)
    if rng.random()<.5:
        add('noise')
    offer=add('ask',focus,1)
    if kind=='delayed':
        for _ in range(rng.randint(2,5)):
            add('noise')
        add('set',third,1)
    if kind=='crossed':
        competing=add('ask',other,1)
    # The twins share all speakers and all turns except the wording of this reply.
    pivot=add('yes',reply=offer if kind in ('crossed','delayed') or rng.random()<.5 else 0)
    if kind=='crossed':
        if rng.random()<.5:
            j=add('yes',reply=competing)
            gold[other]=dict(value=values[other][1],support=[competing,j])
        else:
            add('no',reply=competing)
    else:
        j=add('ask',other,1)
        if rng.random()<.55:
            a=rng.choice(['yes','no'])
            u=add(a,reply=j)
            if a=='yes':
                gold[other]=dict(value=values[other][1],support=[j,u])
    if rng.random()<.4:
        add('noise')
    if rng.random()<.5:
        add('ask',focus,2 if kind!='superseded' else 0)
    pair_id=f'{split}-{i:04}'
    a,b=({**gold,focus:dict(value=values[focus][1],support=[offer,pivot])},gold)
    negative=[dict(t) for t in turns]
    negative[pivot-1]['text']=rng.choice(bank['no'].split('|'))
    negacts=acts.copy()
    negacts[pivot-1]='no'
    variants=[(turns,a,acts),(negative,b,negacts)]
    rng.shuffle(variants)
    for n,(messages,state,labels) in enumerate(variants):
        row=dict(id=f'{pair_id}-{n}',pair=pair_id,kind=kind,topics=topics,people=people,
                 turns=messages,focus=focus,pivot=pivot,gold=state)
        if split=='train':
            row['acts']=labels
        yield row


def generate():
    for split,size in SIZES.items():
        rng=random.Random('DT-v1/'+split)
        with Path('data',split+'.jsonl').open('w',encoding='utf8') as out:
            for i in range(size):
                for record in pair(split,i,rng):
                    out.write(json.dumps(record,ensure_ascii=False)+'\n')


if __name__=='__main__':
    generate()
