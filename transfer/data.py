"""DISRPT split loading. Training never receives test labels."""
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import urllib.request

from extension.data import edge
from study.corpus import BASE, SCORER
from .archive import require

ROOT = Path(__file__).parent
CACHE = Path("cache/extra")
OUT = Path("results/transfer")
NAMES = {"sts": "eng.rst.sts", "rrt": "rus.rst.rrt", "msdc": "eng.sdrt.msdc"}
SEEDS = (17, 31)
MODELS = {
    "rrt": ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089", 2e-5),
    "en": ("FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b", 2e-5),
}
FOLDS = json.loads((ROOT / "folds.json").read_text())
HASHES = {name: h for h, name in (line.split() for line in (ROOT / "data.sha256").read_text().splitlines())}


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, digest in HASHES.items():
        dest = CACHE / name
        if not dest.exists():
            with urllib.request.urlopen(BASE + "data/" + name.split("_")[0] + "/" + name, timeout=100) as response:
                raw = response.read()
            require(hashlib.sha256(raw).hexdigest() == digest, name)
            dest.write_bytes(raw)
        require(hashlib.sha256(dest.read_bytes()).hexdigest() == digest, name)
    script = CACHE.parent / "disrpt_eval_2024.py"
    if not script.exists():
        with urllib.request.urlopen(BASE + "utils/" + script.name, timeout=100) as response:
            raw = response.read()
        require(hashlib.sha256(raw).hexdigest() == SCORER, script.name)
        script.write_bytes(raw)
    require(hashlib.sha256(script.read_bytes()).hexdigest() == SCORER, script.name)


def folds(name):
    return range(5) if name == "msdc" else (0,)


def modes(name):
    return ("full", "pair", "no_links") if name == "msdc" else ("full", "pair")


def jobs():
    for name in NAMES:
        for i in folds(name):
            for seed in SEEDS:
                for mode in modes(name):
                    yield name, i, seed, mode


def tag(name, i, seed, mode):
    return f"{name}_{i}_{seed}_{mode}"


def source(name, split):
    return CACHE / f"{NAMES[name]}_{split}.rels"


@lru_cache(maxsize=3)
def rows(name, split):
    path = source(name, split)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == HASHES[path.name], path.name)
    return list(csv.DictReader(raw.decode().splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))


def indices(name, i, split):
    require(i in folds(name), "Bad fold")
    records = rows(name, split)
    if name != "msdc":
        return list(range(len(records)))
    docs = set(FOLDS[i]["documents"][split])
    keep = [j for j, r in enumerate(records) if r["doc"] in docs]
    require(len(keep) == FOLDS[i]["rows"][split], "Bad subset")
    return keep


def read(name, i, split, labels=False):
    require(not (split == "test" and labels), "Test labels are restricted to the evaluator")
    docs, y = defaultdict(list), []
    for local, j in enumerate(indices(name, i, split)):
        r = rows(name, split)[j]
        if labels:
            y.append(r["label"])
        allowed = {k: r[k] for k in ("unit1_toks", "unit2_toks", "unit1_txt", "unit2_txt", "s1_toks", "s2_toks", "dir")}
        docs[r["doc"]].append(edge(local, allowed))
    return dict(docs), y


if __name__ == "__main__":
    fetch()
    for name in NAMES:
        seen = set()
        for split in ("train", "dev", "test"):
            docs = {r["doc"] for r in rows(name, split)}
            require(not docs.intersection(seen), name + " document overlap")
            seen.update(docs)
            print(name, split, len(docs), len(rows(name, split)))
