"""Train on four option orders, freeze the patch, test two withheld orders on new shifts."""
import itertools
import sys
import json
from pathlib import Path
import torch
from safetensors.torch import save_file
from lift_patch import capture, verified, bounded, fit, LAYER, tensor, ANCHOR
from lift_editor import OPS, symbolic, load_model, cases, apply, execute, read, save, sha
from lift_contrast import minus, convert
from lift_verify import predict

ORDERS=list(itertools.permutations(OPS))
TRAIN=[0,2,4,5]
TEST=[1,3]


def question(text,idx,neg):
    original=symbolic(minus(text) if neg else text)
    if original.count(', '.join(OPS))!=1:
        raise ValueError('missing operator list')
    return original.replace(', '.join(OPS),', '.join(ORDERS[idx]))


@torch.inference_mode()
def edit(d,source):
    verified(source)
    save(d/'design-order.json',dict(train=TRAIN,test=TEST,orders=ORDERS,rounds=3,
         base=ANCHOR,layer=LAYER,driver=sha(Path(__file__)),teacher=sha(source/'verified/report.json'),
         code={f.name:sha(f) for f in Path(__file__).parent.glob('lift_*.py')},
         panel=sha(d/'cases.json'),scope='post hoc prompt-order challenge on new shifts'))
    m,t=load_model()
    pairs=[(question(p,i,neg),json.dumps({'op':'target-source' if neg else 'source-target'}))
           for p in cases('dev').values() for i in TRAIN for neg in (False,True)]
    weight=m.get_parameter(tensor(LAYER))
    original=weight.clone()
    history=[]
    for step in range(3):
        records=[capture(m,t,p,a) for p,a in pairs]
        targets=torch.cat([r[1] for r in records])
        history.append(dict(loss=sum(r[2] for r in records)/len(records),
                            max_rank=int(targets.norm(dim=1).count_nonzero())))
        if not targets.count_nonzero():
            break
        update=fit(torch.cat([r[0] for r in records]),targets,ridge=.001)
        new,metrics=bounded(original,weight.float()-original.float()+update)
        weight.copy_(new)
    out=d/'balanced.safetensors'
    if out.exists():
        raise FileExistsError(out)
    save_file({tensor(LAYER):weight.cpu()},str(out))
    save(d/'balanced.json',dict(base=ANCHOR,sha256=sha(out),layer=LAYER,history=history,
                                design=sha(d/'design-order.json'),dual=sha(source/'dual.safetensors'),**metrics))


def test(d,source):
    lock=read(d/'balanced.json')
    spec=read(d/'design-order.json')
    if (lock['design']!=sha(d/'design-order.json') or spec['driver']!=sha(Path(__file__)) or
        spec['panel']!=sha(d/'cases.json') or lock['dual']!=sha(source/'dual.safetensors')):
        raise ValueError('design drift')
    m,t=load_model()
    rows,actions={},{}
    for arm in ('base','dual','balanced'):
        if arm!='base':
            param,prior=apply(m,(source if arm=='dual' else d)/(arm+'.safetensors'))
        try:
            for i in TEST:
                for neg in (False,True):
                    key=f'{arm}_{i}_'+('minus' if neg else 'plus')
                    rows[key]={}
                    actions[key]={}
                    for r in read(d/'cases.json'):
                        prompt=r['prompt']
                        reply=predict(m,t,question(prompt,i,neg))
                        rows[key][r['id']]=reply
                        program=execute(prompt,reply['op']) if reply['op'] else None
                        actions[key][r['id']]=convert(program) if neg else program
        finally:
            if arm!='base':
                with torch.no_grad():
                    param.copy_(prior)
    save(d/'responses.json',rows)
    save(d/'actions.json',actions)


if __name__=='__main__':
    d,source=map(Path,sys.argv[1:3])
    if sys.argv[3]=='edit':
        edit(d,source)
    elif sys.argv[3]=='test':
        test(d,source)
    else:
        raise ValueError('stage')
