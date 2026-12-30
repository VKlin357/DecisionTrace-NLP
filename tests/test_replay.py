"""Decode the synthetic reference states from the text, without calling the tracker."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from common import rows
from generate import BANK
from study.corpus import russian
from qwen import prompt

ROUTE = {
    'owner':'{t} делает {v}',
    'due':'{t} сдаём {v}',
    'ask_owner':'Может, {t} возьмёт {v}?',
    'ask_due':'Может, {t} на {v}?',
    'yes':'Согласен|Окей|Хорошо|Утверждаем|Да, так и сделаем|По рукам|Договорились|Давай',
    'no':'Отбой|Не надо|Нет, оставим|Против|Не подходит|Не меняем|Не стоит|Оставим как есть',
    'month':'июня'
}


def vocabulary(bank,topics,people):
    """Expand only the vocabulary. Do not read the generated states or pivots."""
    answers = {}
    for typ,items in bank.items():
        if typ in ('month','topics','people'):
            continue
        if typ in ('yes','no','noise'):
            for text in items.split('|'):
                answers[text] = (typ,None,None)
            continue
        tag,field = typ.split('_') if '_' in typ else ('set',typ)
        values = people if field == 'owner' else [f"{i} {bank['month']}" for i in range(1,29)]
        for template in items.split('|'):
            for topic in topics:
                for value in values if tag != 'clear' else [None]:
                    example = template.format(t=topic,v=value)
                    parsed = (tag,topic+'.'+field,value)
                    if parsed != answers.setdefault(example,parsed):
                        raise ValueError(f'Ambiguous template {example}')
    return answers


def replay(turns,topics,lexicon):
    state = {topic+'.'+key:dict(value=None,support=[])
             for topic in topics for key in ('owner','due')}
    events = []
    waiting = {}
    for i,turn in enumerate(turns,1):
        tag,key,value = lexicon[turn['text']]
        events.append(tag)
        if tag in ('set','clear'):
            state[key] = dict(value=value,support=[i])
        elif tag == 'ask':
            waiting[i] = (key,value)
        elif tag in ('yes','no'):
            # In the generated data all unlinked votes immediately follow their offer.
            target = turn['reply'] or (i-1)
            key,value = waiting.pop(target)
            if tag == 'yes':
                state[key] = dict(value=value,support=[target,i])
    return state,events


class ReplayTest(unittest.TestCase):
    def test_synthetic_reference(self):
        for split,bank in list(BANK.items())+[('routing',ROUTE)]:
            data = rows(split)
            topics = sorted({t for r in data for t in r['topics']})
            people = sorted({p for r in data for p in r['people']})
            lexicon = vocabulary(bank,topics,people)
            for record in data:
                state,events = replay(record['turns'],record['topics'],lexicon)
                self.assertEqual(state,record['gold'],record['id'])
                if split == 'train':
                    self.assertEqual(events,record['acts'],record['id'])

    def test_blind_inputs(self):
        for split in ('dev','test','routing','challenge'):
            original,_ = russian(split)
            inputs = [{k:r[k] for k in ('id','turns','topics','people')} for r in rows(split)]
            with patch('common.rows',return_value=inputs):
                blind,labels = russian(split)
            self.assertEqual(blind,original)
            self.assertEqual(set(labels),{None})
        for split in ('test','challenge'):
            for r in rows(split):
                blind = {k:v for k,v in r.items() if k not in ('gold','pivot','kind','acts')}
                self.assertEqual(prompt(blind),prompt(r))

    @unittest.skipUnless(Path('results/few.jsonl').is_file(), 'No Qwen exports')
    def test_digit_choices(self):
        examples = rows('test')+rows('challenge')
        for file in ('qwen','reverse','few'):
            exported = Path('results',file+'.jsonl').read_text().splitlines()
            for item,record in zip(map(json.loads,exported),examples,strict=True):
                choices = item['choices']
                self.assertEqual(len(set(choices)),len(choices))
                self.assertEqual(len(choices),len(item['logits']))
                self.assertIn(record['gold'][record['focus']]['value'],choices)
                chosen = max(range(len(choices)),key=item['logits'].__getitem__)
                self.assertEqual(choices[chosen],item['prediction'])
