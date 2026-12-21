"""Diagnostic only: one 8192-token base call if all 2048-token trials timed out."""
import sys
from pathlib import Path

from simrepair_edit import evidence, parse, sha
from simrepair_reason import EDITORS, read, save


def run(src, short, out):
    import torch
    from transformers import AutoTokenizer, AutoModelForImageTextToText
    import recursive_inference as engine
    for arm in EDITORS:
        row=read(short/(arm+'_on.json'))
        if row['generated_tokens']!=2048 or row['final_delimiter']:
            raise ValueError('not all trials truncated')
    prompt=evidence(src)[0]
    if prompt!=read(short/'design.json')['prompt']:
        raise ValueError('prompt drift')
    path=engine.BASE
    if engine.pilot.checkpoint_manifest(path)['sha256']!=engine.ANCHOR:
        raise ValueError('checkpoint drift')
    out.mkdir(exist_ok=False)
    save(out/'design.json',dict(parent=sha(short/'design.json'),code=sha(__file__),
                checkpoint=engine.ANCHOR,max_new_tokens=8192,scope='practice only, no test or rollout'))
    torch.manual_seed(11)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    m=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
        device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
    text=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,
        add_generation_prompt=True,enable_thinking=True)
    x=tok(text,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        y=m.generate(**x,max_new_tokens=8192,do_sample=False)[0,x.input_ids.shape[1]:]
    end,=tok.encode('</think>',add_special_tokens=False)
    indices=torch.where(y==end)[0]
    program=None
    if len(indices):
        program=parse(tok.decode(y[int(indices[-1])+1:],skip_special_tokens=True).strip())
    save(out/'base_on.json',dict(checkpoint=engine.ANCHOR,input_tokens=x.input_ids.shape[1],
        generated_tokens=len(y),final_delimiter=bool(len(indices)),program=program))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
