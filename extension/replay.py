"""Reload the saved adapter on CUDA and compare all evaluation choices with the export."""
import json
from hashlib import sha256
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import rows
from qwen import prompt
from .plan import OUT, QWEN, QREV


@torch.no_grad()
def replay():
    raw = json.loads((OUT/'qwen_lora.json').read_text())
    assert (raw['model'], raw['revision']) == (QWEN, QREV)
    tok = AutoTokenizer.from_pretrained(QWEN, revision=QREV, padding_side='left')
    base = AutoModelForCausalLM.from_pretrained(
        QWEN, revision=QREV, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
        use_safetensors=True, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(base, str(OUT/'adapter'), is_trainable=False).eval()
    digits = [tok.encode(str(i), add_special_tokens=False) for i in range(10)]
    assert all(len(d) == 1 for d in digits)
    digit_ids = torch.tensor([x[0] for x in digits], device='cuda')
    checks = {}
    for split in ('dev', 'test', 'test_reverse', 'challenge', 'challenge_reverse'):
        texts = []
        items = rows(split.split('_')[0])
        for item, rec in zip(items, raw[split], strict=True):
            clean = {k: item[k] for k in ('id', 'pair', 'people', 'focus', 'turns') if k in item}
            msg, options = prompt(clean, reverse=split.endswith('_reverse'))
            assert (item['id'], options, sha256(msg.encode()).hexdigest()) == (
                rec['id'], rec['choices'], rec['digest'])
            texts.append(tok.apply_chat_template([dict(role='user', content=msg)], tokenize=False,
                                                 enable_thinking=False, add_generation_prompt=True))
        changed, max_delta = 0, 0.
        for i in range(0, len(texts), 12):
            batch = tok(texts[i:i+12], add_special_tokens=False, padding=True,
                        pad_to_multiple_of=8, return_tensors='pt').to('cuda')
            outputs = model(**batch, use_cache=False, logits_to_keep=1)
            scores = outputs.logits[:, -1, digit_ids].float().cpu()
            for row, record in zip(scores, raw[split][i:i+12], strict=True):
                previous = torch.tensor(record['logits'])
                current = row[:len(previous)]
                assert torch.isfinite(current).all()
                changed += int(current.argmax() != previous.argmax())
                max_delta = max(max_delta, float((current-previous).abs().max()))
        checks[split] = dict(n=len(items), changes=changed, max_delta=max_delta)
        print(split, checks[split], flush=True)
    return dict(model=QWEN, revision=QREV, device=torch.cuda.get_device_name(),
                adapter_sha256=sha256((OUT/'adapter/adapter_model.safetensors').read_bytes()).hexdigest(),
                results=checks)


if __name__ == '__main__':
    check = replay()
    # Do not overwrite the original server receipt on a new machine.
    target = OUT/'replay.json'
    if target.exists():
        target = OUT/'replay_new.json'
    target.write_text(json.dumps(check, indent=2)+'\n')
    if any(v['changes'] for v in check['results'].values()):
        raise SystemExit('Some predictions differ. Inspect the saved comparison.')
