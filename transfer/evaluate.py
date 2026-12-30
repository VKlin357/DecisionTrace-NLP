"""Rebuild all transfer results from raw logits and verified DISRPT rows."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from sklearn.metrics import f1_score

from .archive import kind, require, summarize
from .data import CACHE, FOLDS, MODELS, NAMES, OUT, SCORER, SEEDS, fetch, folds, indices, jobs, modes, rows, source, tag
from .pair_splits import make, pair


def softmax(values, shape):
    scores = np.asarray(values, dtype=np.float64)
    require(scores.shape == shape and np.isfinite(scores).all(), "Invalid logits")
    z = np.exp(scores - scores.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def official(name, guesses):
    script = CACHE.parent / "disrpt_eval_2024.py"
    require(sha256(script.read_bytes()).hexdigest() == SCORER, "Scorer changed")
    path = source(name, "test")
    header, *body = path.read_text().splitlines()
    require(header.split("\t")[-2:] == ["orig_label", "label"], "Schema changed")
    with tempfile.TemporaryDirectory() as work:
        predfile = Path(work) / path.name
        with predfile.open("w") as out:
            print(header, file=out)
            for original, label in zip(body, guesses, strict=True):
                print(original.rsplit("\t", 2)[0], "_", label, sep="\t", file=out)
        cmd = [sys.executable, str(script), "-t", "R", "-g", str(path), "-p", str(predfile)]
        result = json.loads(subprocess.check_output(cmd, text=True))
    require(result["labels_gold_count"] == result["labels_pred_count"] == len(guesses),
            "Official count mismatch")
    return result["labels_accuracy"]


def load_runs(folder):
    expected = {tag(*j) for j in jobs()}
    manifest = folder / "raw.sha256"
    if manifest.exists():
        sums = {name: h for h, name in (line.split() for line in manifest.read_text().splitlines())}
        require(set(sums) == {key + ".json" for key in expected}, "Wrong manifest")
    else:
        sums = None
    files = [p for p in folder.iterdir() if p.name.endswith((".json", ".json.gz"))]
    require(len(files) == len(expected), "Need exactly 38 runs")
    records = {}
    for p in files:
        name = p.name.removesuffix(".gz")
        key = name.removesuffix(".json")
        require(key in expected and key not in records, "Unexpected or duplicate run")
        raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        if sums is not None:
            require(sha256(raw).hexdigest() == sums[name], f"Bad checksum for {name}")
        records[key] = json.loads(raw)
    return records


def metrics(truth, predicted, labels):
    return dict(correct=int((truth == predicted).sum()), n=len(truth),
                accuracy=round(100 * float((truth == predicted).mean()), 5),
                macro_f1=round(100 * float(f1_score(truth, predicted, labels=labels, average="macro",
                                                     zero_division=0)), 5))


def check_run(run, name, i, seed, mode, labels):
    model, rev, _ = MODELS["rrt" if name == "rrt" else "en"]
    require((run["model"], run["rev"], run["corpus"], run["fold"], run["seed"], run["variant"],
             run["graph"], run["classes"]) == (model, rev, name, i, seed, mode, mode != "pair", labels),
            "Unexpected training identity or label order")
    require(run["peak_bytes"] > 0 and run["seconds"] > 0 and run["parameters"] > 0,
            "Missing resource measurements")
    history = run["history"]
    require([ep["epoch"] for ep in history] == [1, 2, 3, 4, 5] and
            all(np.isfinite(ep["loss"]) for ep in history), "Incomplete history")
    winner = max(history, key=lambda x: x["dev_correct"])
    require(winner["epoch"] == run["selected"], "Wrong checkpoint selection")
    for split in ("dev", "test"):
        ids = indices(name, i, split)
        require(ids == run[split]["indices"], "Row index mismatch")
        prob = softmax(run[split]["logits"], (len(ids), len(labels)))
        if mode == "pair":
            require(run[split]["local"] is None, "Unexpected local logits")
        else:
            softmax(run[split]["local"], prob.shape)
        if split == "dev":
            gold = np.array([rows(name, split)[j]["label"] for j in ids])
            score = int((np.array(labels)[prob.argmax(1)] == gold).sum())
            require(score == winner["dev_correct"], "Dev replay failed")
    return ids, prob


def evaluate(name, records, use_scorer=True):
    test = rows(name, "test")
    y = np.array([r["label"] for r in test])
    labels = sorted({r["label"] for r in rows(name, "train")})
    all_labels = sorted(set(y) | set(labels))
    docs = np.array([r["doc"] for r in test])
    groups = {"target": np.array([d.split("-")[0] for d in docs]),
              "pair": np.array([pair(d) for d in docs])} if name == "msdc" else {"doc": docs}
    summary = dict(sizes={}, runs={}, scores={}, contrasts={}, folds={}, class_counts={})
    seen_docs = set()
    for split in ("train", "dev", "test"):
        split_docs = {r["doc"] for r in rows(name, split)}
        require(not split_docs & seen_docs, "Documents cross splits")
        seen_docs.update(split_docs)
        summary["sizes"][split] = [len(split_docs), len(rows(name, split))]
    pools, pred = {}, {}
    for mode in modes(name):
        for seed in SEEDS:
            label = f"{mode}_{seed}"
            pooled = np.zeros((len(y), len(labels)))
            covered = np.zeros(len(y), dtype=int)
            for i in folds(name):
                key = tag(name, i, seed, mode)
                run = records[key]
                ids, prob = check_run(run, name, i, seed, mode, labels)
                covered[ids] += 1
                pooled[ids] = prob
                summary["runs"][key] = {k: run[k] for k in ("selected", "peak_bytes", "device",
                                                             "checkpoint", "parameters", "seconds")}
                summary["runs"][key].update(dev_correct=max(e["dev_correct"] for e in run["history"]),
                                            dev_n=len(run["dev"]["indices"]),
                                            **metrics(y[ids], np.array(labels)[prob.argmax(1)], all_labels))
            require((covered == 1).all(), "Missing or repeated test rows")
            pools[label] = pooled
        pools[mode] = np.mean([pools[f"{mode}_{s}"] for s in SEEDS], axis=0)
    for k, pooled in pools.items():
        pred[k] = np.array(labels)[pooled.argmax(axis=1)]
        m = metrics(y, pred[k], all_labels)
        m["pred_sha256"] = sha256(("\n".join(pred[k]) + "\n").encode()).hexdigest()
        if use_scorer and k in modes(name):
            score = official(name, pred[k])
            require(abs(score - m["correct"] / len(test)) < 1e-12, "DISRPT scorer mismatch")
            m["official_accuracy"] = round(100 * score, 5)
        summary["scores"][k] = m
    if name == "msdc":
        for i in folds(name):
            for seed in SEEDS:
                require(records[tag(name, i, seed, "full")]["parameters"] ==
                        records[tag(name, i, seed, "no_links")]["parameters"], "Control capacity")
        # Secondary diagnostic only. Both endpoint texts can be free of
        # action strings while neighbouring nodes still contain actions.
        categories = np.array([kind(r) for r in test])
        summary["by_endpoints"] = {}
        for category in sorted(set(categories)):
            mask = categories == category
            g = pred["full"][mask] == y[mask]
            summary["by_endpoints"][category] = {
                m: summarize(g, pred[m][mask] == y[mask], groups["target"][mask])
                for m in ("pair", "no_links")}
    for m in modes(name)[1:]:
        for suffix in ("", "_17", "_31"):
            g = pred["full" + suffix] == y
            p = pred[m + suffix] == y
            summary["contrasts"][m+suffix] = {k: summarize(g, p, keys) for k, keys in groups.items()}
    for i in folds(name):
        ids = indices(name, i, "test")
        summary["folds"][i] = {k: metrics(y[ids], pred[k][ids], all_labels) for k in modes(name)}
    primary = next(iter(groups.values()))
    summary["groups"] = []
    for group in dict.fromkeys(primary):
        mask = primary == group
        summary["groups"].append(dict(id=len(summary["groups"])+1, n=int(mask.sum()),
            **{k: int((y[mask] == pred[k][mask]).sum()) for k in modes(name)}))
    for label in all_labels:
        mask = y == label
        summary["class_counts"][label] = dict(n=int(mask.sum()),
            **{k: int((y[mask] == pred[k][mask]).sum()) for k in modes(name)})
    summary["confusions"] = [list(k) + [n] for k, n in Counter(
        (a, b) for a, b in zip(y, pred["full"]) if a != b).most_common(8)]
    return summary


def build(folder, use_scorer=True):
    require(make(Path("."), CACHE) == FOLDS, "Split file changed")
    records = load_runs(folder)
    return {name: evaluate(name, records, use_scorer) for name in NAMES}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT / "raw")
    parser.add_argument("--no-scorer", action="store_true", help="Fast diagnostic only")
    args = parser.parse_args()
    fetch()
    print(json.dumps(build(args.folder, not args.no_scorer), indent=2, allow_nan=False))
