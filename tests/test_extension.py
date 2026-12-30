"""Independent checks for the follow-up. Only the standard library is required."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import unittest

from common import rows
from extension.data import SETS, edge, path_for, positions, read
from extension.plan import OUT, jobs, tag
from extension.routing import questions
from study.corpus import neighbourhood
from study.crosscheck import decision, measure, probabilities


def load(key):
    return json.loads((OUT/(key+'.json')).read_text())


CACHED = all(path_for(c, part).exists() for c in ('msdc', 'scidtb', 'stac')
             for part in ('train', 'dev', 'test')) and (Path('cache/stac')/'eng.sdrt.stac_test.conllu').exists()


class Checks(unittest.TestCase):
    def test_schedule(self):
        names = {tag(*item) for item in jobs()}
        self.assertEqual(len(names), 25)
        self.assertEqual(sum(name.startswith('stac_') for name in names), 17)
        self.assertEqual(sum(name.endswith('_pair') for name in names), 5)

    def test_candidate_coverage_and_routing(self):
        for split in ('train', 'dev', 'test', 'challenge', 'routing'):
            for d, q, rev in zip(rows(split), questions(split), questions(split, reverse=True), strict=True):
                self.assertIn(d['gold'][d['focus']]['value'], q['choices'])
                self.assertEqual(q['choices'][::-1], rev['choices'])
                self.assertEqual(len(q['choices']), len(set(q['choices'])))
        flat, linked = list(questions('routing', True)), list(questions('routing'))
        for i in range(0, 320, 2):
            self.assertEqual(flat[i]['text'], flat[i+1]['text'])
            self.assertNotEqual(linked[i]['text'], linked[i+1]['text'])
            self.assertEqual(flat[i]['choices'], linked[i]['choices'])

    def test_discontinuous_span_and_direction(self):
        self.assertEqual(list(positions('2-3,6,9-10')), [2,3,6,9,10])
        r = dict(unit1_toks='2-3,6', unit2_toks='9', unit1_txt='one', unit2_txt='two',
                 s1_toks='2-7', s2_toks='9-13', dir='1<2')
        result = edge(0, r)
        self.assertEqual((result.source,result.target,result.first,result.second), ('9','2-3,6','two','one'))
        self.assertEqual(len(result.meta), 18)
        self.assertEqual(result, edge(0, dict(r, orig_label='yes',label='rogue',rel_type='other')))
        self.assertEqual(result.meta[3:5], (1., 0.))

    @unittest.skipUnless(CACHED, 'Download the benchmark with python -m extension.data')
    def test_corpora_without_labels(self):
        for name in SETS:
            seen = set()
            for split in ('train', 'dev', 'test'):
                docs, hidden = read(name, split, labels=False)
                self.assertEqual(hidden, [])
                self.assertFalse(seen.intersection(docs))
                seen.update(docs)
                with path_for(name, split).open(newline='') as f:
                    source = csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
                    ordered = sorted((e for group in docs.values() for e in group), key=lambda x:x.index)
                    for i,(r,e) in enumerate(zip(source, ordered, strict=True)):
                        only = {k:r[k] for k in ('unit1_txt','unit2_txt','unit1_toks','unit2_toks',
                                                  's1_toks','s2_toks','dir')}
                        self.assertEqual(e, edge(i, only))
                for group in docs.values():
                    incoming = set(neighbourhood(group))
                    self.assertFalse(any(i==j for _,i,j in incoming))
                    expected = {(channel, i, j) for i,a in enumerate(group) for j,b in enumerate(group)
                                if i!=j for channel,match in enumerate((
                                    a.source==b.source,a.target==b.target,
                                    a.source==b.target,a.target==b.source)) if match}
                    self.assertEqual(incoming, expected)


@unittest.skipUnless((OUT/'checksums.txt').exists(), 'Checks for the archived exports')
class Exports(unittest.TestCase):
    def test_receipt(self):
        names = []
        for line in (OUT/'checksums.txt').read_text().splitlines():
            digest, name = line.split()
            self.assertEqual(sha256(Path(name).read_bytes()).hexdigest(), digest)
            names.append(name)
        self.assertEqual(len(names), 30)
        self.assertEqual(len(set(names)), len(names))

    def test_qa(self):
        data = load('summary')['qwen']
        raw, controls = load('qwen_lora'), load('routing')
        replay = load('replay')
        self.assertEqual(sum(r['n'] for r in replay['results'].values()),1264)
        self.assertEqual(sum(r['changes'] for r in replay['results'].values()),0)
        self.assertEqual(replay['adapter_sha256'],sha256((OUT/'adapter/adapter_model.safetensors').read_bytes()).hexdigest())
        def check(split, records, reverse=False, flat=False):
            hits = []
            for item, q, row in zip(rows(split), questions(split, flat, reverse), records, strict=True):
                self.assertEqual((row['id'],row['choices'],row['digest']),(q['id'],q['choices'],q['digest']))
                answer = max(zip(row['choices'],row['logits'],strict=True),key=lambda x:x[1])[0]
                hits.append(answer==item['gold'][item['focus']]['value'])
            return sum(hits), sum(a and b for a,b in zip(hits[::2],hits[1::2]))
        for split in ('test','challenge'):
            for suffix in ('','_reverse'):
                for model, records in [('matched',controls[split+suffix]['frozen']), ('lora',raw[split+suffix])]:
                    count, pairs = check(split, records, bool(suffix))
                    result = data[split][model+suffix]
                    self.assertEqual(count, result['correct'])
                    if split == 'test':
                        self.assertEqual(pairs, result['both'])
        for model in ('frozen','lora'):
            detail = data['routing'][model]
            self.assertEqual(check('routing',controls['routing'][model]),(detail['correct'],detail['both']))
            self.assertEqual(check('routing',controls['flat'][model],flat=True),(detail['flat_correct'],0))

    @unittest.skipUnless(CACHED, 'Download the benchmark with python -m extension.data')
    def test_independent_scoring(self):
        for name in ('stac','scidtb','msdc'):
            report = load('summary')[name]
            with path_for(name,'test').open(newline='') as f:
                gold = [r['label'] for r in csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)]
            labels = sorted(set(gold))
            ensembles = {'graph': [], 'pair': [], 'large': [], 'local': []}
            def verify(key, pred):
                metrics = measure(gold, pred, labels)
                for k,v in metrics.items():
                    self.assertAlmostEqual(v, report['test'][key][k], delta=.000501)
            for job in jobs():
                if job[0] != name:
                    continue
                key = tag(*job)
                r = load(key)
                self.assertEqual(r['selected'], max(r['history'], key=lambda x:x['dev_correct'])['epoch'])
                self.assertEqual(r['classes'], labels)
                scores = [probabilities(row) for row in r['test']['logits']]
                verify(key, decision([scores], labels)[0])
                if job[3]=='full' and job[1].endswith('large'):
                    ensembles['large'].append(scores)
                elif job[3]=='full':
                    ensembles['graph'].append(scores)
                    ensembles['local'].append([probabilities(row) for row in r['test']['local']])
                elif job[3]=='pair' and name!='stac':
                    ensembles['pair'].append(scores)
            for k, tables in ensembles.items():
                if tables:
                    verify(k, decision(tables,labels)[0])
            self.assertAlmostEqual(load('official_'+name)['labels_accuracy'],
                                   report['test']['graph']['correct']/len(gold), places=12)

    def test_followup_paper_tables(self):
        data = load('summary')
        def table(name):
            import re
            return [re.sub(r'\\textbf\{([^}]*)\}', r'\1', r).rstrip('\\').split(' & ') for r in Path('report/'+name+'.tex').read_text().splitlines()
                    if ' & ' in r and r.endswith('\\\\')]
        def digits(item, key):
            t = item['test'][key]
            return [f"{item['dev'][key]['accuracy']:.2f}", f"{t['correct']:,}",
                    f"{t['accuracy']:.2f}", f"{t['macro_f1']:.2f}"]
        cross = [r for r in table('generalization') if len(r)==7 and r[0]!='Corpus']
        order = ('17_pair','31_pair','17_full','31_full','pair','graph')
        wanted = [digits(data[c],c+'_roberta_'+k if '_' in k else k)
                  for c in ('msdc','scidtb') for k in order]
        self.assertEqual([r[-4:] for r in cross], wanted)
        repeat = table('replication')
        keys = ['stac_roberta_17_pair']+[f'stac_{m}_{seed}_full'
                for m in ['roberta','deberta'] for seed in [17,31,53]]+[
                'local','graph','stac_roberta_large_17_full','stac_deberta_large_17_full','large']
        self.assertEqual([r[-4:] for r in repeat if len(r)==7 and r[0]!='Approach'],
                         [digits(data['stac'], k) for k in keys])
        from extension.plan import ABLATIONS
        variants = [r for r in repeat if len(r)==6 and r[0]!='Component removed']
        for r, mode in zip(variants, ('full',*ABLATIONS), strict=True):
            k='stac_roberta_17_'+mode
            self.assertEqual(r[2:5], digits(data['stac'],k)[1:])
            self.assertEqual(int(r[1]),data['stac']['runs'][k]['selected'])
        qwen = [r for r in table('adaptation') if len(r)==6 and r[0]!='System and order']
        for r, k in zip(qwen, ('matched','matched_reverse','lora','lora_reverse'), strict=True):
            q=data['qwen']['test'][k]
            self.assertEqual(list(map(int,r[1:])),
                             [q['correct'], q['both'], q['owner'][0], q['due'][0],data['qwen']['challenge'][k]['correct']])
