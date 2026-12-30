"""Prepare five pair-disjoint MSDC evaluations using document IDs only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from .archive import verified, require


def pair(doc):
    _, builder, architect = doc.split("-")
    return "-".join(map(str, sorted((int(builder[1:]), int(architect[1:])))))


def fold(doc):
    return int(hashlib.sha256(pair(doc).encode("ascii")).hexdigest(), 16) % 5


def make(repo, cache):
    docs = {}
    for split in ("train", "dev", "test"):
        raw = verified(cache / f"eng.sdrt.msdc_{split}.rels", repo / "extension/extra.sha256")
        docs[split] = [r["doc"] for r in csv.DictReader(raw.splitlines(), delimiter="\t",
                                                       quoting=csv.QUOTE_NONE)]
    parts = []
    covered = []
    for index in range(5):
        test = [d for d in docs["test"] if fold(d) == index]
        banned = set(map(pair, test))
        keep = {s: [d for d in docs[s] if pair(d) not in banned] for s in ("train", "dev")}
        require(all(keep.values()) and test, "Empty split")
        require(not banned.intersection(map(pair, keep["train"] + keep["dev"])), "Pair overlap")
        keep["test"] = test
        covered.extend(test)
        parts.append({"fold": index, "rows": {s: len(v) for s, v in keep.items()},
                      "documents": {s: sorted(set(v)) for s, v in keep.items()}})
    require(sorted(covered) == sorted(docs["test"]), "Incorrect coverage")
    return parts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(make(args.repo, args.cache or args.repo / "cache/extra"), indent=2))
