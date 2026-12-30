import csv
import tempfile
import unittest
from pathlib import Path
from audit import review,export,agreement,check_reference,reference,scores
from challenge import examples


class ReviewForms(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp,'blank.csv')
            export(path)
            self.assertEqual(path.read_bytes(),Path('docs/review.csv').read_bytes())
            with self.assertRaises(ValueError):
                review(path)
            with path.open(encoding='utf-8-sig',newline='') as f:
                rows=list(csv.reader(f,delimiter=';'))
            self.assertEqual(len(rows),33)
            for record in rows[1:]:
                self.assertEqual(record[4:],['','',''])
                record[4:6]=['-','-']
            rows[1][4:6]=['пятница','1+2']
            with path.open('w',encoding='utf-8-sig',newline='') as f:
                csv.writer(f,delimiter=';').writerows(rows)
            self.assertEqual(review(path)['free-01'],('пятница',(1,2)))

    def test_changed_dialogue(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp,'changed.csv')
            export(path)
            path.write_text(path.read_text(encoding='utf-8-sig').replace(
                '25 декабря','26 декабря',1),encoding='utf-8-sig')
            with self.assertRaisesRegex(ValueError,'free-01.*диалог'):
                review(path)

    def test_reference_distinguishes_evidence(self):
        answers={}
        for item in examples():
            label=item['gold'][item['focus']]
            answers[item['id']]=((label['value'] or '-').lower().replace('ё','е'),
                                 tuple(label['support']))
        self.assertEqual(check_reference(answers)['evidence'],32)
        answers['free-01']=('25 декабря',(2,))
        self.assertEqual(check_reference(answers),dict(n=32,values=32,evidence=31,
                         presence=32,conflicts=['free-01']))

    def test_scoring_uses_supplied_labels(self):
        labels=reference()
        self.assertEqual(scores(labels),{
            'Правила':(14,10),'RuBERT':(7,9),'Qwen3-8B':(14,15),'Qwen3-8B + LoRA':(16,15)})
        # A hypothetical label change must affect the score despite the stored gold flags.
        self.assertEqual(labels['free-20'],('-',()))
        labels['free-20']=('пятница',(3,))
        self.assertEqual(scores(labels)['Qwen3-8B + LoRA'],(16,16))

    def test_agreement(self):
        empty,one,two=('-',()),('a',(1,)),('a',(2,))
        a=dict(a=empty,b=one,c=one,d=empty)
        b=dict(a=empty,b=one,c=two,d=one)
        self.assertEqual(agreement(a,b),dict(n=4,values=3,evidence=2,presence=3,
                                             kappa=.5,conflicts=['c','d']))
        self.assertEqual(agreement(a,a)['kappa'],1.)
        self.assertIsNone(agreement({'a':empty},{'a':empty})['kappa'])
        with self.assertRaises(ValueError):
            agreement(a,{'a':one})
