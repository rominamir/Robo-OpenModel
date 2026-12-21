"""One-shot Qwen inference for matched Lift correction interfaces."""
import argparse
import json
import sys
from pathlib import Path

from recursive_inference import BASE, ANCHOR, save
from simrepair_edit import ROOT, parse, sha
from wsp.model_patches import checkpoint_manifest

CASES = ROOT/'artifacts/lift-cases-001/cases.json'
HINT = (' The two sets of initial states are paired. Treat a discrepancy in the initial '
        'observations as a constant sensor bias. Subtract the target initial vector from '
        'the source initial vector component by component to undo that bias. Return JSON only.')
OPS = ('source-target', 'target-source', 'zero')
SYMBOL = (' Return only a JSON object with the single string field op. Select the formula for the '
          'bias correction in metres, one of source-target, target-source, zero. Source and target '
          'refer to their mean initial XYZ displacement vectors. The chosen operation is applied '
          'componentwise. No other output. ')


def read(p):
    return json.loads(p.read_text())


def cases(split):
    if sha(CASES) != 'e02001feac78982cb24b2de18a2f12c1ea10aceef07a8eb3b21208d905b23213':
        raise ValueError('input drift')
    rows = [r for r in read(CASES) if r['split']==split]
    if len(rows)!=4:
        raise ValueError('incomplete panel')
    return {r['id']:r['prompt'] for r in rows}


def symbolic(prompt):
    return prompt.split('Supply only')[0]+SYMBOL+'{'+prompt.split('{',1)[1]


def execute(prompt, op):
    if op not in OPS:
        raise ValueError('unknown formula')
    data = json.loads('{'+prompt.split('{',1)[1])
    sign = {'source-target':1,'target-source':-1,'zero':0}[op]
    a,b = (data[k]['initial_xyz_m'] for k in ('source','target'))
    return parse(json.dumps({k:round(sign*(s-t),6) for k,s,t in zip(('dx','dy','dz'),a,b,strict=True)}))


def load_model():
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    torch.manual_seed(11)
    if checkpoint_manifest(BASE)['sha256']!=ANCHOR:
        raise ValueError('original checkpoint')
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True,padding_side='left')
    model=AutoModelForImageTextToText.from_pretrained(BASE,dtype=torch.bfloat16,local_files_only=True,
                       device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
    return model,tok


def wrap(tok,text):
    return tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,
                                   add_generation_prompt=True,enable_thinking=False)


def generate(m,tok,prompts,mode='raw'):
    import torch
    result={}
    for case,text in prompts.items():
        request={'raw':text,'hint':text+HINT,'symbol':symbolic(text)}[mode]
        inputs=tok(wrap(tok,request),return_tensors='pt').to('cuda')
        with torch.inference_mode():
            y=m.generate(**inputs,max_new_tokens=160,do_sample=False)[0,inputs.input_ids.shape[1]:]
        raw=tok.decode(y,skip_special_tokens=True)
        action=parse(raw)
        op=None
        if mode=='symbol':
            action=None
            try:
                fields=json.loads(raw,object_pairs_hook=list)
                if len(fields)==1 and fields[0][0]=='op' and fields[0][1] in OPS:
                    op=fields[0][1]
                    action=execute(text,op)
            except (ValueError,TypeError,IndexError):
                pass
        result[case]=dict(program=action,op=op,tokens=len(y))
    return result


def apply(m,path):
    import torch
    from safetensors.torch import load_file
    from recursive_inference import tensor
    meta=read(path.with_suffix('.json'))
    if (meta['base']!=ANCHOR or meta['sha256']!=sha(path) or
        meta['layer'] not in (15,23,29,31)):
        raise ValueError('patch mismatch')
    name=tensor(meta['layer'])
    p=m.get_parameter(name)
    data=load_file(str(path),device='cuda:0')
    if (set(data)!={name} or data[name].dtype!=p.dtype or data[name].shape!=p.shape or
            not torch.isfinite(data[name]).all()):
        raise ValueError('invalid tensor')
    delta=data[name].float()-p.float()
    if delta.norm()>12.01 or delta.abs().max()>.25 or int(delta.count_nonzero())!=meta['changed']:
        raise ValueError('invalid displacement')
    original=p.detach().clone()
    with torch.no_grad():
        p.copy_(data[name])
    return p,original


def evaluate(d,freeze):
    import torch
    verified=read(freeze)
    for name,h in verified['inputs'].items():
        if sha(d/name)!=h:
            raise ValueError('changed input '+name)
    m,t=load_model()
    prompts=cases('transfer')
    rows={}
    for mode in ('raw','hint','symbol'):
        rows['base_'+mode]=generate(m,t,prompts,mode)
    for name in verified['edits']:
        p,old=apply(m,d/(name+'.safetensors'))
        try:
            rows[name]=generate(m,t,prompts)
            if name=='joint':
                rows['joint_symbol']=generate(m,t,prompts,'symbol')
        finally:
            with torch.no_grad():
                p.copy_(old)
    save(d/'transfer.json',dict(lock=sha(freeze),driver=sha(Path(__file__)),outputs=rows))
    save(d/'transfer-programs.json',{k:{i:v['program'] for i,v in arm.items()} for k,arm in rows.items()})


if __name__=='__main__':
    d=Path(sys.argv[1])
    if sys.argv[2]=='dev':
        m,t=load_model()
        save(d/'dev-controls.json',{mode:generate(m,t,cases('dev'),mode) for mode in ('raw','hint','symbol')})
    elif sys.argv[2]=='transfer':
        evaluate(d,d/'freeze.json')
    else:
        raise ValueError('unknown stage')
