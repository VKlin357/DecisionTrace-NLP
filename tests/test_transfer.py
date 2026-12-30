"""Integrity checks for the follow-up, including an independent offline replay."""
import gzip
from hashlib import sha256
import json
import math
from importlib.util import find_spec
from pathlib import Path
import unittest

from transfer.data import CACHE, FOLDS, HASHES, NAMES, OUT, SEEDS, folds, jobs, modes, read, rows, tag

HAVE_DATA = all((CACHE / f).exists() for f in HASHES)


class Splits(unittest.TestCase):
    def test_pairs_held_out_in_both_roles(self):
        def duo(d):
            _, b, a = d.split("-")
            return frozenset([b[1:], a[1:]])

        seen = set()
        for f in FOLDS:
            docs = f["documents"]
            banned = {duo(d) for d in docs["test"]}
            self.assertTrue(banned.isdisjoint(seen))
            self.assertTrue(banned.isdisjoint(duo(d) for d in docs["train"] + docs["dev"]))
            seen.update(banned)
        self.assertEqual(len(seen), 56)
        self.assertEqual(sum(f["rows"]["test"] for f in FOLDS), 6018)
        self.assertEqual(sum(len(f["documents"]["test"]) for f in FOLDS), 101)

    def test_plan(self):
        self.assertEqual(len(set(jobs())), 38)
        self.assertEqual(len({tag(*job) for job in jobs()}), 38)

    def test_reject_test_labels(self):
        for name in NAMES:
            with self.assertRaises(ValueError):
                read(name, 0, "test", labels=True)

    @unittest.skipUnless(HAVE_DATA, "Requires the pinned DISRPT rows")
    def test_coverage_and_no_shared_documents(self):
        from transfer.pair_splits import make
        self.assertEqual(FOLDS, make(Path("."), CACHE))
        for name in NAMES:
            seen = set()
            for split in ("train", "dev", "test"):
                docs = {r["doc"] for r in rows(name, split)}
                self.assertFalse(docs.intersection(seen))
                seen.update(docs)
        for f in FOLDS:
            d = f["documents"]
            self.assertEqual({x for x in d["test"]},
                             {r["doc"] for r in rows("msdc", "test") if r["doc"] in d["test"]})

    @unittest.skipUnless(HAVE_DATA, "Requires the pinned DISRPT rows")
    def test_labels_do_not_change_edges(self):
        sample = rows("sts", "test")[0]
        before = read("sts", 0, "test")
        original = sample.copy()
        try:
            for field in ("rel_type", "orig_label", "label"):
                sample[field] = "forbidden"
            self.assertEqual(before, read("sts", 0, "test"))
        finally:
            sample.update(original)


@unittest.skipUnless((OUT / "summary.json").exists(), "No archived follow-up in this checkout")
class Archived(unittest.TestCase):
    def test_replay_without_gpu_or_external_corpora(self):
        summary = json.loads((OUT / "summary.json").read_text())
        folder = OUT / "raw"
        sums = {name: h for h, name in (line.split() for line in (folder / "raw.sha256").read_text().splitlines())}
        self.assertEqual(set(sums), {tag(*j) + ".json" for j in jobs()})
        for name, n in {"msdc": 6018, "sts": 328, "rrt": 2815}.items():
            item = summary[name]
            for mode in modes(name):
                labels = None
                scores = {}
                for seed in SEEDS:
                    output = [None] * n
                    for i in folds(name):
                        key = tag(name, i, seed, mode)
                        raw = gzip.decompress((folder / (key + ".json.gz")).read_bytes())
                        self.assertEqual(sha256(raw).hexdigest(), sums[key + ".json"])
                        run = json.loads(raw)
                        if labels is None:
                            labels = run["classes"]
                        self.assertEqual(labels, run["classes"])
                        self.assertEqual(run["selected"], max(run["history"], key=lambda e: e["dev_correct"])["epoch"])
                        self.assertEqual(run["variant"], mode)
                        self.assertEqual(run["seed"], seed)
                        self.assertEqual(run["fold"], i)
                        test = run["test"]
                        for j, v in zip(test["indices"], test["logits"], strict=True):
                            self.assertIsNone(output[j])
                            self.assertEqual(len(v), len(labels))
                            exp = [math.exp(x - max(v)) for x in v]
                            denom = sum(exp)
                            output[j] = [x / denom for x in exp]
                    self.assertNotIn(None, output)
                    scores[seed] = output
                pred = []
                for a, b in zip(scores[17], scores[31], strict=True):
                    idx = max(range(len(labels)), key=lambda j: a[j] + b[j])
                    pred.append(labels[idx])
                digest = sha256(("\n".join(pred) + "\n").encode()).hexdigest()
                self.assertEqual(digest, item["scores"][mode]["pred_sha256"])
                expected = item["scores"][mode]
                self.assertAlmostEqual(expected["official_accuracy"], 100 * expected["correct"] / n, places=4)
                self.assertEqual(sum(s[mode] for s in item["class_counts"].values()), expected["correct"])
                self.assertEqual(sum(s[mode]["correct"] for s in item["folds"].values()), expected["correct"])

    @unittest.skipUnless(HAVE_DATA and find_spec("sklearn") and find_spec("numpy"), "Requires DISRPT, sklearn and numpy")
    def test_against_gold(self):
        from transfer.evaluate import build
        saved = json.loads((OUT / "summary.json").read_text())
        replay = json.loads(json.dumps(build(OUT / "raw", use_scorer=False)))
        for name in NAMES:
            for mode in modes(name):
                saved[name]["scores"][mode].pop("official_accuracy")
        self.assertEqual(replay, saved)

    def test_artifacts_match_archived_scores(self):
        from transfer.build import render, forest, run_table
        self.assertEqual(Path("transfer.html").read_text(), render())
        self.assertEqual(Path("report/transferplot.tex").read_text(), forest())
        self.assertEqual(Path("docs/TRANSFER_RUNS.md").read_text(), run_table())
        summary = json.loads((OUT / "summary.json").read_text())
        self.assertEqual(38, sum(len(item["runs"]) for item in summary.values()))
        tex = Path("report/transfer.tex").read_text().replace(r"\textbf{", "").replace("}", "")
        for i, fold in enumerate(FOLDS):
            result = summary["msdc"]["folds"][str(i)]
            values = [i] + [fold["rows"][s] for s in ("train", "dev", "test")]
            values += [result[s]["correct"] for s in ("pair", "no_links", "full")]
            delta = values[-1] - values[-3]
            self.assertIn(" & ".join(f"{n:,}" for n in values) + f" & ${delta:+d}$", tex)
        for corpus in ("rrt", "sts"):
            sc = summary[corpus]["scores"]
            for model in ("full", "pair"):
                seq = [f'{sc[f"{model}_{seed}"]["accuracy"]:.2f}' for seed in SEEDS]
                seq += [f'{sc[model]["correct"]:,}', f'{sc[model]["accuracy"]:.2f}',
                        f'{sc[model]["macro_f1"]:.2f}']
                self.assertIn(" & ".join(seq), tex)
        sections = summary["msdc"]["by_endpoints"]
        for field in ("rows", "graph", "pair", "fixed", "broken"):
            self.assertEqual(sum(v["pair"][field] for v in sections.values()),
                             summary["msdc"]["contrasts"]["pair"]["target"][field])

    @unittest.skipUnless(HAVE_DATA and find_spec("numpy"), "Requires DISRPT rows and numpy")
    def test_original_split_audit(self):
        from transfer.archive import analyze
        self.assertEqual(json.loads((OUT / "original_msdc.json").read_text()),
                         analyze(Path("."), CACHE))
