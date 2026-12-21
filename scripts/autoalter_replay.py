"""Post hoc greedy replay, no new simulator calls and no editing."""
import sys,json
from pathlib import Path
import autoalter_required as req
import os
os.environ["CUDA_VISIBLE_DEVICES"]="0"
import torch
a=req.a


def classify(raw):
    program=req.mandatory(raw)
    if program is not None:
        return 'accepted'
    try:
        x=json.loads(raw)
    except ValueError:
        return 'malformed'
    if not isinstance(x,dict) or set(x)!={'first_op','additional'} or not isinstance(x['additional'],list):
        return 'schema'
    ops=[x['first_op'],*x['additional']]
    if req.ORIGINAL(json.dumps(ops)) is not None:
        return 'zero or negligible gain change'
    if len(ops)>8:
        return 'too many instructions'
    if all(req.ORIGINAL(json.dumps([op])) for op in ops):
        return 'overlap'
    return 'invalid instruction'


@torch.inference_mode()
def collect(d):
    spec=a.read(d/'design.json')
    if spec!=req.design():
        raise ValueError('drift')
    m,t=a.ed.load_model()
    rows={}
    for arm in a.NAMES:
        p=spec['checkpoints'][arm]
        if p:
            weight,old=a.ed.apply(m,a.SOURCE/p)
        try:
            for panel in ('dev','probe'):
                folder=d/panel
                text=a.read(folder/'prompts.json')[arm]
                x=t(a.ed.wrap(t,text),return_tensors='pt').to('cuda')
                y=m.generate(**x,max_new_tokens=256,do_sample=False)[0,x.input_ids.shape[1]:]
                raw=t.decode(y,skip_special_tokens=True)
                replay=dict(program=req.mandatory(raw),input_tokens=int(x.input_ids.shape[1]),generated_tokens=len(y))
                if replay!=a.read(folder/(arm+'.json')):
                    raise ValueError('parsed output mismatch')
                rows[arm+'_'+panel]=classify(raw)
        finally:
            if p:
                weight.copy_(old)
    return dict(design=a.digest(d/'design.json'),code=a.digest(Path(__file__)),reasons=rows)


if __name__=='__main__':
    result=collect(Path(sys.argv[1]))
    print(result)
    a.save(Path(sys.argv[2]),result)
