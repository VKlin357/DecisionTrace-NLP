"""Exploratory paired audit of the existing DecisionTrace MSDC predictions."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified(file, manifest):
    hashes = {name: h for h, name in (line.split() for line in manifest.read_text().splitlines() if line)}
    data = file.read_bytes()
    key = file.name if file.suffix == ".rels" else f"results/extension/{file.name}"
    require(hashlib.sha256(data).hexdigest() == hashes[key], f"Checksum mismatch: {file}")
    return data.decode("utf-8")


def load_rows(split, repo, cache):
    raw = verified(cache / f"eng.sdrt.msdc_{split}.rels", repo / "extension/extra.sha256")
    return list(csv.DictReader(raw.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))


def load_models(repo, labels, size):
    import numpy as np
    out = repo / "results/extension"
    probabilities = {}
    for mode in ("full", "pair"):
        for seed in (17, 31):
            name = f"msdc_roberta_{seed}_{mode}.json"
            run = json.loads(verified(out / name, out / "checksums.txt"))
            require(run["classes"] == labels and run["seed"] == seed and
                    run["variant"] == mode and run["graph"] == (mode == "full"), name)
            scores = np.asarray(run["test"]["logits"], dtype=float)
            require(scores.shape == (size, len(labels)) and np.isfinite(scores).all(), name)
            z = np.exp(scores - scores.max(axis=1, keepdims=True))
            probabilities[mode, seed] = z / z.sum(axis=1, keepdims=True)
        probabilities[mode, "mean"] = (probabilities[mode, 17] + probabilities[mode, 31]) / 2
    return {key: np.asarray(labels)[p.argmax(axis=1)] for key, p in probabilities.items()}


def summarize(g, p, keys):
    import numpy as np
    # One common draw for both models. Ratios use the total number of rows
    # in the sampled clusters, so the estimate targets relation accuracy.
    # Keep corpus order so the document bootstrap uses the published draws.
    names = dict.fromkeys(keys)
    lookup = {name: i for i, name in enumerate(names)}
    ids = np.array([lookup[name] for name in keys])
    n = np.bincount(ids)
    w = np.bincount(ids, weights=g.astype(int) - p.astype(int)).astype(int)
    require(len(names) > 1, "Need at least two groups")
    draws = np.random.default_rng(2026).integers(len(names), size=(10000, len(names)))
    changes = 100 * w[draws].sum(1) / n[draws].sum(1)
    loo = 100 * (w.sum() - w) / (n.sum() - n)
    return dict(rows=len(g), groups=len(names), graph=int(g.sum()), pair=int(p.sum()),
                fixed=int((g & ~p).sum()), broken=int((~g & p).sum()),
                gain_pp=round(100 * float(w.sum()) / len(g), 4),
                ci95_pp=np.round(np.percentile(changes, [2.5, 97.5]), 4).tolist(),
                wins=int((w > 0).sum()), draws=int((w == 0).sum()), losses=int((w < 0).sum()),
                equal_group_gain_pp=round(100 * float(np.mean(w / n)), 4),
                leave_one_out_pp=np.round([loo.min(), loo.max()], 4).tolist())


ACTION = r"(?:pick|place) [a-z]+ -?\d+ -?\d+ -?\d+"
MOVES = re.compile(ACTION + r"(?:, " + ACTION + r")*")


def kind(row):
    texts = [row[f"unit{i}_txt"].strip() for i in (1, 2)]
    if "Mission has started." in texts:
        return "mission_start"
    for t in texts:
        require(not re.search(ACTION, t) or MOVES.fullmatch(t), "Ambiguous action pattern")
    return ("no_action", "one_action", "two_actions")[sum(bool(MOVES.fullmatch(t)) for t in texts)]


def analyze(repo, cache):
    import numpy as np
    train, dev, test = [load_rows(s, repo, cache) for s in ("train", "dev", "test")]
    labels = sorted({row["label"] for row in train})
    y = np.array([r["label"] for r in test])
    require(len(y) == 6018 and sorted(set(y)) == labels, "Unexpected test labels or size")
    doc = np.array([r["doc"] for r in test])
    require(all(re.fullmatch(r"C\d+-B\d+-A\d+", d) for d in doc), "Unexpected document IDs")
    c, b, a = np.array([d.split("-") for d in doc]).T
    pairs = np.array([d.split("-", 1)[1] for d in doc])
    seen = {r["doc"].split("-", 1)[1] for r in train}
    old_configs = {r["doc"].split("-")[0] for r in train + dev}
    require(not set(c) & old_configs, "Target overlap with train/dev")
    require(len(set(doc)) == 101 and len(set(c)) == 28, "Unexpected grouping")
    pred = load_models(repo, labels, len(test))
    correct = {key: value == y for key, value in pred.items()}
    g, p = correct["full", "mean"], correct["pair", "mean"]
    require((g.sum(), p.sum(), (g & ~p).sum(), (~g & p).sum()) == (5458, 5326, 192, 60),
            "Published counts do not match")
    out = dict(test_configs_seen_in_train_or_dev=len(set(c) & old_configs),
               test_pairs_seen_in_train=len(set(pairs) & seen), test_pairs=len(set(pairs)))
    out["by_group"] = {name: summarize(g, p, key) for name, key in
                       [("C", c), ("B", b), ("A", a), ("B-A", pairs), ("document", doc)]}
    out["by_seed"] = {str(s): summarize(correct["full", s], correct["pair", s], c)
                      for s in (17, 31)}
    out["configurations"] = {}
    for key in sorted(set(c), key=lambda k: int(k[1:])):
        mask = c == key
        out["configurations"][str(key)] = dict(rows=int(mask.sum()), graph=int(g[mask].sum()),
                                               pair=int(p[mask].sum()))
    categories = np.array([kind(row) for row in test])
    out["by_endpoints"] = {}
    for value in sorted(set(categories)):
        mask = categories == value
        out["by_endpoints"][value] = summarize(g[mask], p[mask], c[mask])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--cache", type=Path, help="Directory holding the three MSDC .rels files")
    args = parser.parse_args()
    print(json.dumps(analyze(args.repo, args.cache or args.repo / "cache/extra"), indent=2))
