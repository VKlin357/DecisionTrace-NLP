"""Post hoc diagnostics. Keep the primary test set intact."""
from collections import Counter
import json
import numpy as np
from common import save
from study.corpus import neighbourhood
from study.score import interval, prob
from .data import download, read
from .plan import OUT, tag


def signature(e):
    return e.first, e.second, e.meta


def examine(name):
    train, labels = read(name, 'train', labels=True)
    test, gold = read(name, 'test', labels=True)
    labels = sorted(set(labels))
    known = {signature(e) for members in train.values() for e in members}
    sequences = {tuple(map(signature, members)) for members in train.values()}
    repeated_docs = sum(tuple(map(signature, group)) in sequences for group in test.values())
    n = len(gold)
    repeated, linked = np.zeros(n, bool), np.zeros(n, bool)
    directed = Counter()
    groups = []
    for doc, edges in test.items():
        groups.append([e.index for e in edges])
        for e in edges:
            repeated[e.index] = signature(e) in known
            directed[doc,e.source,e.target] += 1
        for _, i, j in neighbourhood(edges):
            linked[edges[i].index] = True
    correct = {}
    for mode in ('full', 'pair'):
        vectors = []
        for seed in (17,31):
            item = json.loads((OUT/(tag(name,'roberta',seed,mode)+'.json')).read_text())
            assert item['classes'] == labels
            vectors.append(prob(item['test']['logits']))
        correct[mode] = np.array(labels)[np.mean(vectors,axis=0).argmax(1)] == gold
    result = dict(identical_documents=repeated_docs, repeated_edges=sum(n-1 for n in directed.values()))
    for key, keep in [('matched',repeated), ('unmatched',~repeated),
                      ('isolated',~linked), ('linked',linked)]:
        idx = np.flatnonzero(keep)
        if not len(idx):
            result[key] = dict(n=0)
            continue
        indices = {j:i for i,j in enumerate(idx)}
        filtered = [[indices[j] for j in g if j in indices] for g in groups]
        left, right = correct['full'][keep], correct['pair'][keep]
        result[key] = dict(n=len(idx), graph=int(left.sum()), pair=int(right.sum()),
                           delta=interval(left, list(filter(bool,filtered)), right))
    return result


if __name__ == '__main__':
    download()
    report = {name:examine(name) for name in ('scidtb', 'msdc')}
    save(OUT/'overlap.json',report)
    print(report)
