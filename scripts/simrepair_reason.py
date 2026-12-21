"""Exploratory reasoning-on switch. Retain only structured final decisions and counts."""
import json
from pathlib import Path
import sys

from simrepair_edit import BRANCHES, ROOT, evidence, parse, patch, sha
import numpy as np

EDITORS = ('base', 'self2', 'astra2')


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def setup(src, out):
    out.mkdir(exist_ok=False)
    prompt = evidence(src)[0]
    if prompt != read(src/'design.json')['prompt']:
        raise ValueError('prompt mismatch')
    code=[Path(__file__).resolve(), ROOT/'scripts/simrepair_lift.py',ROOT/'scripts/simrepair_edit.py',
          ROOT/'wsp/model_patches.py']
    design=dict(prompt=prompt, parent_design=sha(src/'design.json'), arms=BRANCHES,
                controls={k:sha(src/(k+'.npz')) for k in BRANCHES}, seeds=[400,431],
                calls=list(EDITORS),max_new_tokens=2048,do_sample=False,enable_thinking=True,
                checkpoints={k:read(src/(k+'.json'))['checkpoint'] for k in EDITORS},
                scope='exploratory after no-thinking results, no promotion, invalid actions excluded and recorded',
                code={str(p.relative_to(ROOT)):sha(p) for p in code})
    save(out/'design.json',design)


def infer(src,out,arm):
    import torch
    import recursive_inference as engine
    from transformers import AutoTokenizer,AutoModelForImageTextToText
    design=read(out/'design.json')
    path=engine.BASE if arm=='base' else ROOT/'artifacts/recursive-001'/(arm+'.weights')
    actual=engine.pilot.checkpoint_manifest(path)['sha256']
    if actual!=design['checkpoints'][arm]:
        raise ValueError('checkpoint drift')
    torch.manual_seed(11)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    m=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
        device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
    text=tok.apply_chat_template([{'role':'user','content':design['prompt']}],tokenize=False,
        add_generation_prompt=True,enable_thinking=True)
    x=tok(text,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        y=m.generate(**x,max_new_tokens=2048,do_sample=False)[0,x.input_ids.shape[1]:]
    end=tok.encode('</think>',add_special_tokens=False)
    if len(end)!=1:
        raise ValueError('unexpected delimiter')
    indices=torch.where(y==end[0])[0]
    program=None
    if len(indices):
        program=parse(tok.decode(y[int(indices[-1])+1:],skip_special_tokens=True).strip())
    name=arm+'_on'
    save(out/(name+'.json'),dict(checkpoint=actual,input_tokens=x.input_ids.shape[1],
              generated_tokens=len(y),final_delimiter=bool(len(indices)),program=program))
    if program is not None:
        weights=patch(dict(np.load(src/'original.npz')),program)
        with (out/(name+'.npz')).open('xb') as f:
            np.savez(f,**weights)


if __name__=='__main__':
    src,out,mode=sys.argv[1:]
    if mode=='setup':
        setup(Path(src),Path(out))
    elif mode in EDITORS:
        infer(Path(src),Path(out),mode)
    else:
        raise ValueError(mode)
