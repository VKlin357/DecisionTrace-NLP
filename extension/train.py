"""Sequential training. Inference is blind to original and shared test labels."""
import functools
from pathlib import Path
import gc
import sys
import traceback
import torch

from study.run import train
from .data import read
from .plan import LARGE, OUT, jobs, tag


def fit(corpus,model,seed,mode):
    name=tag(corpus,model,seed,mode)
    if (OUT/(name+'.json')).exists():
        return
    torch.cuda.reset_peak_memory_stats()
    options=dict(reader=functools.partial(read,corpus), destination=OUT,
                 variant=mode,tag=name,spec=LARGE.get(model))
    try:
        train(model,seed,mode!='pair',5,**options)
        return
    except torch.cuda.OutOfMemoryError:
        print(name,'retry with activation checkpointing',flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    train(model,seed,mode!='pair',5,checkpoint=True,**options)


if __name__=='__main__':
    failed=[]
    for item in jobs():
        if len(sys.argv)>1 and tag(*item) not in sys.argv[1:]:
            continue
        try:
            fit(*item)
        except Exception:
            failed.append(tag(*item))
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
    print('ENCODERS DONE',failed,flush=True)
    if failed:
        raise SystemExit(1)
