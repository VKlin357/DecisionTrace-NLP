"""Names are shared by the GPU runner, the verifier and the report."""
from pathlib import Path
OUT=Path('results/extension')
LARGE={'roberta_large':('FacebookAI/roberta-large','722cf37b1afa9454edce342e7895e588b6ff1d59',1e-5),
       'deberta_large':('microsoft/deberta-v3-large','64a8c8eab3e352a784c658aef62be1662607476f',1e-5)}
ABLATIONS=('no_role0','no_role1','no_role2','no_role3','no_links','no_meta','no_gate','no_aux')
QWEN='Qwen/Qwen3-8B'
QREV='b968826d9c46dd6066d109eabc6255188de91218'


def jobs():
    for corpus in ('stac','scidtb','msdc'):
        for seed in ((17,31,53) if corpus=='stac' else (17,31)):
            for mode in ('full','pair'):
                if corpus=='stac' and seed!=17 and mode=='pair':
                    continue
                yield corpus,'roberta',seed,mode
    for model in LARGE:
        yield 'stac',model,17,'full'
    for seed in (17,31,53):
        yield 'stac','deberta',seed,'full'
    for mode in ABLATIONS:
        yield 'stac','roberta',17,mode


def tag(corpus,model,seed,mode):
    return f'{corpus}_{model}_{seed}_{mode}'
