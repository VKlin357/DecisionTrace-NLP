"""Compare identical prompts with and without the selected adapter on the same GPU."""
from contextlib import nullcontext
from hashlib import sha256
import json
from common import rows
from qwen import prompt
from .plan import OUT, QWEN, QREV


def questions(split, flat=False, reverse=False):
    for item in rows(split):
        clean = {k: item[k] for k in ('id', 'pair', 'turns', 'people', 'focus') if k in item}
        if flat:
            clean['turns'] = [dict(t, reply=0) for t in clean['turns']]
        text, choices = prompt(clean, reverse)
        assert 1 < len(choices) <= 10
        yield dict(id=item['id'], text=text, choices=choices, digest=sha256(text.encode()).hexdigest())


def run():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    target = OUT/'routing.json'
    if target.exists():
        raise FileExistsError(target)
    tok = AutoTokenizer.from_pretrained(QWEN, revision=QREV, padding_side='left')
    base = AutoModelForCausalLM.from_pretrained(
        QWEN, revision=QREV, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
        use_safetensors=True, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(base, str(OUT/'adapter'), is_trainable=False).eval()
    digits = [tok.encode(str(i), add_special_tokens=False) for i in range(10)]
    assert all(len(d) == 1 for d in digits)
    digit_ids = torch.tensor([x[0] for x in digits], device='cuda')

    @torch.no_grad()
    def infer(items, use_adapter):
        records = []
        with nullcontext() if use_adapter else model.disable_adapter():
            for i in range(0, len(items), 12):
                group = items[i:i+12]
                texts = [tok.apply_chat_template([dict(role='user', content=q['text'])], tokenize=False,
                                                 enable_thinking=False, add_generation_prompt=True) for q in group]
                batch = tok(texts, add_special_tokens=False, padding=True,
                            pad_to_multiple_of=8, return_tensors='pt').to('cuda')
                outputs = model(**batch, use_cache=False, logits_to_keep=1)
                vals = outputs.logits[:, -1, digit_ids].float().cpu().tolist()
                for record, scores in zip(group, vals, strict=True):
                    records.append({k: record[k] for k in ('id', 'digest', 'choices')} |
                                   dict(logits=scores[:len(record['choices'])]))
        return records

    results = dict(model=QWEN, revision=QREV, device=torch.cuda.get_device_name())
    for name in ('routing', 'flat', 'test', 'test_reverse', 'challenge', 'challenge_reverse'):
        split = 'routing' if name == 'flat' else name.split('_')[0]
        queries = list(questions(split, flat=name == 'flat', reverse=name.endswith('_reverse')))
        results[name] = dict(frozen=infer(queries, False))
        if split == 'routing':
            results[name]['lora'] = infer(queries, True)
        print(name, len(queries), flush=True)
    target.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False)+'\n')


if __name__ == '__main__':
    run()
