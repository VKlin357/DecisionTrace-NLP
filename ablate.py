"""Follow-up diagnostics, without changing any fitted model or primary prediction."""
import json
from pathlib import Path
import numpy as np
from common import rows,save,bridge,scores
from evaluate import summary,statistics
from qwen import jobs


def ablate(split):
    data=rows(split)
    old=json.loads(Path(f'results/{split}_predictions.json').read_text())
    model=json.loads(Path('web/model.json').read_text())
    encoder=json.loads(Path('results/encoder.json').read_text())[split]
    erased=[dict(d,turns=[dict(t,reply=0) for t in d['turns']]) for d in data]
    stats={}
    output={}
    for name in ['rule','linear','encoder','hybrid']:
        opts={'actions':[encoder[d['id']] for d in data]} if name=='encoder' else {}
        linked=old[name]
        flat=scores(data,bridge(erased,method=name,model=model,**opts))
        if name=='hybrid':
            assert flat==old['unlinked']
        output[name]=flat
        record={'linked':summary(linked),'flat':summary(flat)}
        pair_stats=statistics({'hybrid':linked,'flat':flat})
        record.update(ci=pair_stats['hybrid'],gain=pair_stats['flat'])
        if split=='test':
            record.update(crossed_linked=summary([r for r in linked if r['kind']=='crossed']),
                          crossed_flat=summary([r for r in flat if r['kind']=='crossed']))
        stats[name]=record
    save(f'results/{split}_flat.json',output)
    return stats


def followup():
    preds={}
    for line,(ident,_,choices,digest) in zip(Path('results/few.jsonl').read_text().splitlines(),jobs(few=True),strict=True):
        row=json.loads(line)
        assert row['digest']==digest and row['id']==ident and row['choices']==choices
        assert row['prediction']==choices[np.argmax(row['logits'])]
        preds[ident]=row['prediction']
    out={}
    for split in ('test','challenge'):
        data=rows(split)
        stats=ablate(split)
        questions=[dict(pair=d.get('pair',d['id']),kind=d.get('kind','free'),
                    focus=int(preds[d['id']]==d['gold'][d['focus']]['value'])) for d in data]
        stats['few']=summary(questions)
        linked=json.loads(Path(f'results/{split}_predictions.json').read_text())
        stats['rule_differences']=statistics({'hybrid':linked['rule'],'few':questions,'qwen':linked['qwen']})
        stats['rule_differences'].pop('hybrid')
        out[split]=stats
    save('results/diagnostics.json',out)


if __name__=='__main__':
    followup()
