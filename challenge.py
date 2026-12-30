"""Read the independent, non-template scenarios. Only used for evaluation."""
import re
from pathlib import Path


def examples():
    text = Path('data/challenge.txt').read_text(encoding='utf8')
    for idx, chunk in enumerate(text.split('\n',1)[1].strip().split('\n\n'),1):
        header, *lines = chunk.splitlines()
        task, field, value, support = header.split('|')
        turns = []
        for line in lines:
            sender, reply, body = re.fullmatch(r'([^>:]+)(?:>(\d+))?: (.+)',line).groups()
            turns.append({'speaker': sender, 'text':body, 'reply':int(reply or 0)})
        yield dict(id=f'free-{idx:02}', turns=turns, topics=[task],
                   people=['Аня','Дима','Кирилл','Лена'], focus=task+'.'+field,
                   gold={task+'.'+field: {'value':None if value=='-' else value,
                        'support': [] if support=='-' else list(map(int,support.split(',')))}})
