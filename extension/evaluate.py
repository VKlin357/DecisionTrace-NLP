"""Score all planned runs from fixed exports. No torch or fitted model required."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from sklearn.metrics import f1_score
from common import rows, save
from qwen import prompt
from study.corpus import SCORER
from study.score import interval, prob
from .data import download, path_for, read
from .plan import ABLATIONS, LARGE, OUT, QWEN, QREV, jobs, tag

MODELS = {
    'roberta': ('FacebookAI/roberta-base', 'e2da8e2f811d1448a5b465c236feacd80ffbac7b'),
    'deberta': ('microsoft/deberta-v3-base', '8ccc9b6f36199bec6961081d44eb72fb3f7353f3'),
    **{k: v[:2] for k, v in LARGE.items()},
}
# Braud et al. (2025), Table 4. Same English rows, specialized models here.
REFERENCE = dict(stac=77.04, scidtb=84.29, msdc=90.00)


def load(path):
    return json.loads(Path(path).read_text())


def best(run, count):
    history = run['history']
    assert [r['epoch'] for r in history] == list(range(1, count+1))
    assert all(np.isfinite(r['loss']) for r in history)
    choice = max(history, key=lambda x: x['dev_correct'])
    assert run['selected'] == choice['epoch']
    return choice['dev_correct']


def official(name, predictions, correct):
    script = Path('cache/disrpt_eval_2024.py')
    assert sha256(script.read_bytes()).hexdigest() == SCORER
    gold = path_for(name, 'test')
    target = Path(f'cache/replication_{name}.rels')
    header, *body = gold.read_text().splitlines()
    assert header.split('\t')[-2:] == ['orig_label', 'label']
    with target.open('w') as stream:
        print(header, file=stream)
        for row, label in zip(body, predictions, strict=True):
            print(row.rsplit('\t', 2)[0], '_', label, sep='\t', file=stream)
    result = json.loads(subprocess.check_output(
        [sys.executable, str(script), '-t', 'R', '-g', str(gold), '-p', str(target)], text=True))
    assert result['labels_gold_count'] == result['labels_pred_count'] == len(predictions)
    assert abs(result['labels_accuracy'] - correct/len(predictions)) < 1e-12
    save(OUT/f'official_{name}.json', result)


def contrast(a, b, groups):
    return dict(gained=int((a & ~b).sum()), lost=int((~a & b).sum()),
                interval=interval(a, groups, b))


def metrics(truth, predicted, labels):
    return dict(correct=int((truth == predicted).sum()),
                accuracy=float(100*(truth == predicted).mean()),
                macro_f1=float(100*f1_score(truth, predicted, labels=labels,
                                            average='macro', zero_division=0)))


def corpus(name):
    result = dict(reference=REFERENCE[name], sizes={}, runs={})
    data = {}
    seen = set()
    for split in ('train', 'dev', 'test'):
        docs, y = read(name, split, labels=True)
        assert not seen.intersection(docs)
        seen.update(docs)
        assert sorted(e.index for edges in docs.values() for e in edges) == list(range(len(y)))
        result['sizes'][split] = [len(docs), len(y)]
        if split == 'train':
            labels = sorted(set(y))
            result['labels'] = labels
        else:
            assert sorted(set(y)) == labels
            data[split] = docs, np.array(y)
    planned = [job for job in jobs() if job[0] == name]
    runs = {tag(*j): load(OUT/(tag(*j)+'.json')) for j in planned}
    for _, model, seed, mode in planned:
        key = tag(name, model, seed, mode)
        run = runs[key]
        assert (run['model'], run['rev']) == MODELS[model]
        assert (run['variant'], run['graph'], run['seed']) == (mode, mode != 'pair', seed)
        assert run['classes'] == labels and run['peak_bytes'] > 0 and run['seconds'] > 0
        result['runs'][key] = {k: run[k] for k in ('selected', 'parameters', 'seconds',
                                                  'peak_bytes', 'device', 'checkpoint')}
    for split, (docs, gold) in data.items():
        scores, local = {}, {}
        base_keys = [tag(*j) for j in planned if j[1] not in LARGE and j[-1] == 'full']
        for key, run in runs.items():
            shape = (len(gold), len(labels))
            scores[key] = prob(run[split]['logits'])
            assert scores[key].shape == shape
            if run['graph']:
                local[key] = prob(run[split]['local'])
                assert local[key].shape == shape
            else:
                assert run[split]['local'] is None
        scores['graph'] = np.mean([scores[k] for k in base_keys], axis=0)
        scores['local'] = np.mean([local[k] for k in base_keys], axis=0)
        if name == 'stac':
            scores['large'] = np.mean([scores[tag(name, model, 17, 'full')] for model in LARGE], axis=0)
        else:
            scores['pair'] = np.mean([scores[tag(name, 'roberta', s, 'pair')] for s in (17, 31)], axis=0)
        pred = {k: np.array(labels)[v.argmax(1)] for k, v in scores.items()}
        result[split] = {k: metrics(gold, v, labels) for k, v in pred.items()}
        if split == 'dev':
            for key, run in runs.items():
                assert result[split][key]['correct'] == best(run, 5), key
            continue
        tests = {k: v == gold for k, v in pred.items()}
        groups = [[e.index for e in members] for members in docs.values()]
        official(name, pred['graph'], result['test']['graph']['correct'])
        result['accuracy_ci'] = interval(tests['graph'], groups)
        result['vs_local'] = contrast(tests['graph'], tests['local'], groups)
        if name == 'stac':
            prior = load('results/v2/stac_rows.json')
            ids = {e.index: k for k, members in docs.items() for e in members}
            assert all((row['i'], row['doc'], row['gold']) == (i, ids[i], gold[i])
                       for i, row in enumerate(prior)) and len(prior) == len(gold)
            previous = np.array([row['predicted'] for row in prior])
            result['vs_original'] = contrast(tests['graph'], previous == gold, groups)
            result['agreement'] = int((pred['graph'] == previous).sum())
            result['games'] = {}
            for game in sorted({d.rsplit('_', 1)[0] for d in docs}):
                idx = [i for i, d in ids.items() if d.rsplit('_', 1)[0] == game]
                result['games'][game] = {k: int(tests[k][idx].sum()) for k in ('local', 'graph')}
            result['components'] = {
                mode: contrast(tests[tag(name, 'roberta', 17, 'full')],
                               tests[tag(name, 'roberta', 17, mode)], groups)
                for mode in ('pair', *ABLATIONS)}
        else:
            result['vs_pair'] = contrast(tests['graph'], tests['pair'], groups)
    return result


def answers(items, records, reverse=False, frozen=False):
    output = []
    for item, rec in zip(items, records, strict=True):
        msg, choices = prompt({k: item[k] for k in ('id', 'pair', 'turns', 'people', 'focus')
                               if k in item}, reverse)
        assert rec['id'] == item['id'] and rec['choices'] == choices
        assert rec['digest'] == sha256(msg.encode()).hexdigest()
        assert len(choices) == len(rec['logits']) and np.isfinite(rec['logits']).all()
        assert item['gold'][item['focus']]['value'] in choices
        selected = choices[int(np.argmax(rec['logits']))]
        if frozen:
            assert rec['prediction'] == selected and (rec['model'], rec['rev']) == (QWEN, QREV)
        output.append(selected)
    return np.array(output, dtype=object)


def routing(control):
    items = rows('routing')
    flat = [dict(x, turns=[dict(t, reply=0) for t in x['turns']]) for x in items]
    groups = [[i, i+1] for i in range(0, len(items), 2)]
    gold = np.array([x['gold'][x['focus']]['value'] for x in items], dtype=object)
    for i, j in groups:
        assert items[i]['pair'] == items[j]['pair'] and gold[i] != gold[j]
        assert prompt(flat[i]) == prompt(flat[j]) and prompt(items[i])[1] == prompt(items[j])[1]
    result = {}
    linked = {}
    for model in ('frozen', 'lora'):
        pred = answers(items, control['routing'][model])
        blind = answers(flat, control['flat'][model])
        assert all(blind[i] == blind[j] for i, j in groups)
        ok, stripped = pred == gold, blind == gold
        linked[model] = ok
        result[model] = dict(correct=int(ok.sum()), both=sum(bool(ok[g].all()) for g in groups),
                             flat_correct=int(stripped.sum()), changes=sum(pred[i] != pred[j] for i, j in groups),
                             with_links=contrast(ok, stripped, groups))
    result['adaptation'] = contrast(linked['lora'], linked['frozen'], groups)
    return result


def qwen():
    control = load(OUT/'routing.json')
    replay = load(OUT/'replay.json')
    assert all((r['model'], r['revision']) == (QWEN, QREV) for r in (control, replay))
    assert replay['adapter_sha256'] == sha256((OUT/'adapter/adapter_model.safetensors').read_bytes()).hexdigest()
    for key, n in [('dev', 240), ('test', 480), ('test_reverse', 480), ('challenge', 32), ('challenge_reverse', 32)]:
        check = replay['results'][key]
        assert check['n'] == n and check['changes'] == 0

    run = load(OUT/'qwen_lora.json')
    assert (run['model'], run['revision'], run['seed']) == (QWEN, QREV, 17)
    dev = rows('dev')
    dev_y = [x['gold'][x['focus']]['value'] for x in dev]
    assert int((answers(dev, run['dev']) == dev_y).sum()) == best(run, 2)
    result = {k: run[k] for k in ('history', 'trainable', 'seconds', 'peak_bytes', 'selected', 'device')}
    result['routing'] = routing(control)
    for split in ('test', 'challenge'):
        items = rows(split)
        gold = np.array([x['gold'][x['focus']]['value'] for x in items], dtype=object)
        ids = {}
        for i, item in enumerate(items):
            ids.setdefault(item.get('pair', item['id']), []).append(i)
        groups = list(ids.values())
        assert all(len(g) == (2 if split == 'test' else 1) for g in groups)
        pred, metrics_by_model = {}, {}
        for rev, path in [(False, 'qwen'), (True, 'reverse')]:
            suffix = '_reverse' if rev else ''
            raw = [json.loads(s) for s in Path(f'results/{path}.jsonl').read_text().splitlines()]
            assert len(raw) == len({r['id'] for r in raw}) == 512
            index = {x['id']: x for x in raw}
            pred['frozen'+suffix] = answers(items, [index[x['id']] for x in items], rev, True)
            pred['lora'+suffix] = answers(items, run[split+suffix], rev)
            pred['matched'+suffix] = answers(items, control[split+suffix]['frozen'], rev)
        tests = {k: v == gold for k, v in pred.items()}
        for key, hit in tests.items():
            detail = dict(correct=int(hit.sum()), n=len(gold), accuracy_ci=interval(hit, groups))
            if split == 'test':
                detail['both'] = sum(bool(hit[g].all()) for g in groups)
            for field in ('owner', 'due'):
                idx = [i for i, x in enumerate(items) if x['focus'].split('.')[-1] == field]
                detail[field] = [int(hit[idx].sum()), len(idx)]
            assert sum(detail[k][1] for k in ('owner', 'due')) == len(gold)
            metrics_by_model[key] = detail
        result[split] = metrics_by_model
        result[split+'_changes'] = {k: int((pred[k] != pred[k+'_reverse']).sum())
                                     for k in ('frozen', 'matched', 'lora')}
        result[split+'_device_changes'] = int((pred['matched'] != pred['frozen']).sum())
        result[split+'_matched_gain'] = contrast(tests['lora'], tests['matched'], groups)
        rule = load(f'results/{split}_predictions.json')['rule']
        assert [x['id'] for x in items] == [x['id'] for x in rule]
        result[split+'_vs_rule'] = contrast(tests['lora'], np.array([bool(t['focus']) for t in rule]), groups)
        result[split+'_gain'] = contrast(tests['lora'], tests['frozen'], groups)
        result[split+'_reverse_gain'] = contrast(tests['lora_reverse'], tests['frozen_reverse'], groups)
    return result


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled for verification')
    download()
    report = {}
    for name in REFERENCE:
        report[name] = corpus(name)
        print(name, report[name]['test']['graph'], report[name]['accuracy_ci'])
    report['qwen'] = qwen()
    print('Qwen', report['qwen']['test_gain'])
    save(OUT/'summary.json', report)


if __name__ == '__main__':
    main()
