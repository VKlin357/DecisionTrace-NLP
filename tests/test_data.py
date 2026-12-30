"""Integrity checks only. These tests run without downloading models."""
import unittest
import json
from pathlib import Path
from common import rows
from generate import BANK, KINDS
from qwen import prompt


class DataTest(unittest.TestCase):
    def test_isolation(self):
        for key in ('people','topics'):
            vocab=[set(b[key].split()) for b in BANK.values()]
            self.assertEqual(len(set.union(*vocab)),sum(map(len,vocab)))
        self.assertEqual(len({b['month'] for b in BANK.values()}),3)
        seen=set()
        for split,n in [('train',1600),('dev',240),('test',480),('challenge',32)]:
            data=rows(split)
            self.assertEqual(len(data),n)
            for d in data:
                self.assertNotIn(d['id'],seen)
                seen.add(d['id'])
                self.assertEqual(split=='train','acts' in d)
                if 'acts' in d:
                    self.assertEqual(len(d['turns']),len(d['acts']))
                for j,t in enumerate(d['turns'],1):
                    self.assertIn(t['speaker'],d['people'])
                    self.assertIn(t['reply'],range(j))
                self.assertIn(d['gold'][d['focus']]['value'],prompt(d)[1])
                for k,v in d['gold'].items():
                    self.assertIn(k.split('.')[0],d['topics'])
                    self.assertTrue(all(1<=x<=len(d['turns']) for x in v['support']))
                    if v['value'] is not None:
                        self.assertTrue(v['support'])

    def test_interventions(self):
        for split in BANK:
            data=rows(split)
            self.assertEqual({d['kind'] for d in data},set(KINDS))
            for a,b in zip(data[::2],data[1::2]):
                for k in ('focus','topics','people','pair','kind','pivot'):
                    self.assertEqual(a[k],b[k])
                self.assertEqual(prompt(a)[1],prompt(b)[1])
                self.assertEqual(len(a['turns']),len(b['turns']))
                self.assertEqual([j for j,(x,y) in enumerate(zip(a['turns'],b['turns']),1) if x!=y],[a['pivot']])
                for x,y in zip(a['turns'],b['turns']):
                    self.assertEqual((x['speaker'],x['reply']),(y['speaker'],y['reply']))
                self.assertEqual([k for k in a['gold'] if a['gold'][k]!=b['gold'][k]],[a['focus']])
                ga,gb=[r['gold'][a['focus']] for r in (a,b)]
                self.assertNotEqual(ga['value'],gb['value'])
                self.assertEqual(sum(a['pivot'] in v['support'] for v in (ga,gb)),1)


if __name__=='__main__':
    unittest.main()
