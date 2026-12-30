"""Audit the archived run without fitting a model or importing the project scorer."""
import csv
import json
import math
import sys
import subprocess
import tempfile
from itertools import product
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch
from . import corpus

ROOT = Path('results/v2')
SEEDS = (17, 31, 53)
BACKBONES = ('roberta', 'deberta')


def read(name):
    return json.loads((ROOT / (name + '.json')).read_text())


def probabilities(row):
    # Independent scalar implementation. Use full precision for the normalizer.
    assert all(map(math.isfinite, row))
    vals = [math.exp(v - max(row)) for v in row]
    total = math.fsum(vals)
    return [v / total for v in vals]


def decision(tables, classes):
    labels = []
    margins = []
    for group in zip(*tables, strict=True):
        sums = [math.fsum(col) / len(tables) for col in zip(*group, strict=True)]
        assert len(classes) == len(sums)
        first, second = sorted(sums, reverse=True)[:2]
        labels.append(classes[sums.index(first)])
        margins.append(first - second)
    return labels, min(margins)


def measure(gold, pred, labels):
    pairs = Counter(zip(gold, pred, strict=True))
    tp = sum(pairs[label, label] for label in labels)
    actual, guessed = Counter(gold), Counter(pred)
    f1 = [2 * pairs[l, l] / (actual[l] + guessed[l]) if actual[l] + guessed[l] else 0
          for l in labels]
    return dict(correct=tp, accuracy=round(tp*100/len(gold), 3),
                macro_f1=round(100*math.fsum(f1)/len(labels), 3))


def raw(split):
    with corpus.file(split).open(newline='') as source:
        return list(csv.DictReader(source, delimiter='\t', quoting=csv.QUOTE_NONE))


def input_check():
    """Mask labels in copies of the release. Preserve every row and span."""
    result = {}
    seen = set()
    signatures = {}
    full_docs = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for part in ('train', 'dev', 'test'):
            stem = corpus.file(part)
            tree = corpus.file(part, 'conllu')
            header, *body = stem.read_text().splitlines()
            with (folder / stem.name).open('w') as f:
                print(header, file=f)
                for line in body:
                    print(line.rsplit('\t', 3)[0], '_', '_', '_', sep='\t', file=f)
            # Replace every speaker identifier bijectively and drop all parse attributes.
            speakers = {}
            with (folder / tree.name).open('w') as f:
                for line in tree.read_text().splitlines():
                    if line.startswith('# speaker = '):
                        line = '# speaker = id' + str(speakers.setdefault(line, len(speakers)))
                    if line.split('\t', 1)[0].isdigit():
                        line = '\t'.join(line.split('\t')[:2] + ['_'] * 8)
                    print(line, file=f)
            original, gold = corpus.load(part)
            with patch.object(corpus, 'STAC', folder):
                masked, nothing = corpus.load(part, labels=False)
            assert not nothing and original == masked
            assert gold == [row['label'] for row in raw(part)]
            games = {k.rsplit('_', 1)[0] for k in original}
            assert not games.intersection(seen)
            seen.update(games)
            signatures[part] = {e.index: (e.first, e.second, e.meta)
                                for doc in original.values() for e in doc}
            full_docs[part] = {tuple(signatures[part][e.index] for e in doc)
                               for doc in original.values()}
            for doc in original.values():
                # Independent brute-force verification of the graph indexing.
                expected = {(channel, i, j) for i,a in enumerate(doc) for j,b in enumerate(doc)
                            if i != j for channel, keep in enumerate((
                                a.source == b.source, a.target == b.target,
                                a.source == b.target, a.target == b.source)) if keep}
                assert sorted(corpus.neighbourhood(doc)) == sorted(expected)
            result[part] = dict(games=len(games), fragments=len(original), edges=len(gold))
    assert len(seen) == 45
    for a,b in [('train','dev'), ('train','test'), ('dev','test')]:
        assert full_docs[a].isdisjoint(full_docs[b])
    train = set(signatures['train'].values())
    dev = set(signatures['dev'].values())
    in_train = {i for i,sig in signatures['test'].items() if sig in train}
    in_dev = {i for i,sig in signatures['test'].items() if sig in dev}
    return result, in_train, in_dev


def scorer_controls(pred, gold, classes):
    """Call the checksum-verified DISRPT evaluator on four controlled inputs."""
    header, *body = corpus.file('test').read_text().splitlines()
    def score(labels):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'predictions.rels'
            with path.open('w') as f:
                print(header, file=f)
                for row, value in zip(body, labels, strict=True):
                    print(row.rsplit('\t', 2)[0], '_', value, sep='\t', file=f)
            raw = subprocess.check_output([sys.executable, 'cache/disrpt_eval_2024.py',
                '-t', 'R', '-g', str(corpus.file('test')), '-p', str(path)], text=True)
            out = json.loads(raw)
            assert out['labels_gold_count'] == out['labels_pred_count'] == len(gold)
            return out['labels_accuracy']
    opposite = [classes[(classes.index(g)+1) % len(classes)] for g in gold]
    assert score(gold) == 1 and score(opposite) == 0
    assert math.isclose(score(opposite[:1] + gold[1:]), (len(gold)-1)/len(gold))
    exact = score(pred)
    assert exact == read('official')['labels_accuracy']
    return exact


def exclusions(gold, preds, removed):
    keep = set(range(len(gold))) - removed
    n = len(keep)
    hits = sum(preds[i] == gold[i] for i in keep)
    return dict(excluded=len(removed), remaining=n, hits=hits, accuracy=round(100*hits/n, 4))


def qwen_ties():
    from common import rows
    data = rows('test')
    result = {}
    for file in ('qwen','reverse','few'):
        answers = [json.loads(s) for s in Path('results',file+'.jsonl').read_text().splitlines()]
        counts = Counter()
        for d,r in zip(data,answers[:len(data)],strict=True):
            assert d['id']==r['id']
            top = max(r['logits'])
            tied = [v for v,x in zip(r['choices'],r['logits'],strict=True) if x==top]
            assert tied[0]==r['prediction']
            truth = d['gold'][d['focus']]['value']
            counts.update(dict(ties=int(len(tied)>1), first=int(tied[0]==truth), last=int(tied[-1]==truth)))
        result[file] = dict(counts)
    return result


def audit():
    corpus.fetch()
    parts, overlap, dev_overlap = input_check()
    classes = sorted({r['label'] for r in raw('train')})
    majority = Counter(r['label'] for r in raw('train')).most_common(1)[0][0]
    report = read('stac')
    for split in ('dev','test'):
        records = raw(split)
        gold = [r['label'] for r in records]
        predictions = {'majority': [majority] * len(gold)}
        all_graph, all_local = [], []
        for model in BACKBONES:
            current = []
            for mode,seed in [('pair',17)] + [('graph',s) for s in SEEDS]:
                tag = f'{model}_{mode}_{seed}'
                run = read(tag)
                assert (run['graph'], run['seed'], run['classes']) == (mode=='graph', seed, classes)
                scores = [h['dev_correct'] for h in run['history']]
                assert run['selected'] == scores.index(max(scores)) + 1
                probs = list(map(probabilities,run[split]['logits']))
                predictions[tag], _ = decision([probs], classes)
                if split == 'dev':
                    assert measure(gold, predictions[tag], classes)['correct'] == max(scores)
                if mode == 'graph':
                    local = list(map(probabilities,run[split]['local']))
                    predictions[f'{model}_local_{seed}'], _ = decision([local], classes)
                    all_graph.append(probs)
                    all_local.append(local)
                    current.append(probs)
            predictions[model+'_mean'], _ = decision(current,classes)
        pred, margin = decision(all_graph,classes)
        local, _ = decision(all_local,classes)
        predictions.update(ensemble=pred,local_mean=local)
        metrics = {k:measure(gold,p,classes) for k,p in predictions.items()}
        assert metrics == report[split], {k:(v,report[split][k]) for k,v in metrics.items()
                                         if v != report[split][k]}
    # The following checks refer only to the official test rows, in file order.
    saved = read('stac_rows')
    assert len(saved) == len(records) == 1128
    for i,r in enumerate(records):
        assert saved[i] == dict(i=i, doc=r['doc'], gold=gold[i], predicted=pred[i], local=local[i])
    accuracy = scorer_controls(pred, gold, classes)
    assert math.isclose(accuracy, metrics['ensemble']['correct']/len(gold))
    groups = defaultdict(list)
    by_game = defaultdict(set)
    for i,r in enumerate(records):
        groups[r['doc'],r['unit1_toks'],r['unit2_toks'],r['dir']].append(i)
        by_game[r['doc'].rsplit('_',1)[0]].add(i)
    repeated = {i for idx in groups.values() if len(idx)>1 for i in idx}
    leave_one = {}
    for game,indices in by_game.items():
        g = exclusions(gold, pred, indices)
        l = exclusions(gold, local, indices)
        leave_one[game] = dict(n=g['remaining'], graph=g['hits'], local=l['hits'],
                                delta_pp=round(100*(g['hits']-l['hits'])/g['remaining'],4))
    # Post hoc sensitivity checks. The archived six-run prediction stays fixed.
    drop_one = {}
    for j in range(len(all_graph)):
        name = f'{BACKBONES[j//3]}_{SEEDS[j%3]}'
        reduced, _ = decision(all_graph[:j]+all_graph[j+1:], classes)
        drop_one[name] = measure(gold,reduced,classes)['correct']
    # Enumerate 4**4 equally likely ordered bootstrap draws, keeping games intact.
    games = [(len(ix),sum(gold[i]==pred[i] for i in ix),sum(gold[i]==local[i] for i in ix))
             for ix in by_game.values()]
    deltas = []
    for sample in product(games,repeat=len(games)):
        n,graph_hits,local_hits = map(sum,zip(*sample))
        deltas.append(100*(graph_hits-local_hits)/n)
    deltas.sort()
    # Discrete inverse empirical CDF (no interpolation).
    quantiles = [round(deltas[math.ceil(q*len(deltas))-1],4) for q in (.025,.975)]
    return dict(splits=parts, distinct_directed_spans=len(groups),
        repeated_groups_with_multiple_labels=sum(len({gold[i] for i in idx})>1 for idx in groups.values()),
        all_game_resamples=len(deltas), whole_game_delta_quantiles_pp=quantiles,
        drop_one_model_correct=drop_one,
        primary=metrics['ensemble'], official=accuracy, min_probability_gap=round(margin,7),
        without_train_matches=exclusions(gold,pred,overlap),
        without_train_or_dev_matches=exclusions(gold,pred,overlap|dev_overlap),
        without_repeated_spans=exclusions(gold,pred,repeated),
        without_both=exclusions(gold,pred,repeated|overlap|dev_overlap),
        leave_one_game_out=leave_one, qwen_test_ties=qwen_ties())


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Run without -O so validation checks are enabled.')
    print(json.dumps(audit(),indent=2))
