"""Reuse the frozen training implementation with a restricted corpus reader."""
from functools import partial
import gc
import json
import sys
import time
import traceback

import torch
from study.run import train
from .data import MODELS, OUT, indices, jobs, read, tag


def fit(name, i, seed, mode):
    key = tag(name, i, seed, mode)
    dest = OUT / (key + ".json")
    if dest.exists():
        return
    spec = MODELS["rrt" if name == "rrt" else "en"]
    scratch = OUT / "scratch" / key
    scratch.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for checkpoint in (False, True):
        try:
            torch.cuda.reset_peak_memory_stats()
            train("xlmr" if name == "rrt" else "roberta", seed, mode != "pair", 5,
                  reader=partial(read, name, i), destination=scratch, variant=mode,
                  tag=key, spec=spec, checkpoint=checkpoint)
            break
        except torch.cuda.OutOfMemoryError:
            if checkpoint:
                raise
            print("Activation checkpoint retry", key, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    raw = scratch / dest.name
    run = json.loads(raw.read_text())
    run.update(corpus=name, fold=i, torch_version=str(torch.__version__), wall_seconds=round(time.monotonic()-start, 2))
    for split in ("dev", "test"):
        run[split]["indices"] = indices(name, i, split)
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(run, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(dest)
    raw.unlink()
    scratch.rmdir()


if __name__ == "__main__":
    worker, count = map(int, sys.argv[1:])
    if not 0 <= worker < count:
        raise ValueError("Invalid worker")
    plan = list(jobs())
    # Stagger the larger multilingual fits across rounds.
    other = [j for j in plan if j[0] != "rrt"]
    for pos, job in enumerate(j for j in plan if j[0] == "rrt"):
        other.insert(pos * 9, job)
    failed = []
    for job in other[worker::count]:
        try:
            fit(*job)
        except Exception:
            failed.append(job)
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
    print("FINISH", worker, failed)
    if failed:
        raise SystemExit(1)
