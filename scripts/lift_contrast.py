"""Additional development arms. Vary the bias equation to diagnose constant-rule shortcuts."""
from pathlib import Path
import sys
import torch
from safetensors.torch import save_file
from lift_patch import (verified,capture,examples,fit,bounded,LAYER,tensor,ANCHOR,save,
                        generate,load_model,cases,read,sha)


def minus(prompt):
    if prompt.count('b0_new = b0 + W0')!=1:
        raise ValueError('unknown convention')
    return prompt.replace('b0_new = b0 + W0','b0_new = b0 - W0')


def convert(program):
    return None if program is None else {k:-v for k,v in program.items()}


@torch.inference_mode()
def run(d):
    teacher=verified(d)
    prompts=cases('dev')
    neg={k:minus(p) for k,p in prompts.items()}
    tasks={
        'iterated': list(examples(prompts,teacher,'joint')),
        'dual': list(examples(prompts,teacher,'formula'))+list(examples(neg,teacher,'reverse'))
    }
    plan=dict(previous=sha(d/'freeze.json'),driver=sha(Path(__file__)),
              rounds=3,arms=list(tasks),ridge=.001,margin=5,source=sha(Path(__file__).with_name('lift_patch.py')))
    save(d/'contrast-plan.json',plan)
    m,t=load_model()
    name=tensor(LAYER)
    weight=m.get_parameter(name)
    original=weight.clone()
    hashes={}
    for mode,pairs in tasks.items():
        history=[]
        for step in range(plan['rounds']):
            records=[capture(m,t,p,a) for p,a in pairs]
            keys=torch.cat([r[0] for r in records])
            targets=torch.cat([r[1] for r in records])
            history.append(dict(loss=sum(r[2] for r in records)/len(records),
                                max_rank=int(targets.norm(dim=1).count_nonzero())))
            if not targets.count_nonzero():
                break
            update=fit(keys,targets,ridge=plan['ridge'])
            candidate,metrics=bounded(original,weight.float()-original.float()+update)
            weight.copy_(candidate)
        file=d/(mode+'.safetensors')
        if file.exists():
            raise FileExistsError(file)
        save_file({name:weight.cpu()},str(file))
        dev=generate(m,t,prompts,'symbol' if mode=='dual' else 'raw')
        negative=generate(m,t,neg,'symbol') if mode=='dual' else None
        save(file.with_suffix('.json'),dict(base=ANCHOR,sha256=sha(file),layer=LAYER,dev=dev,
                                            negative=negative,history=history,**metrics))
        for p in (file,file.with_suffix('.json')):
            hashes[p.name]=sha(p)
        weight.copy_(original)
        print(mode,history,dev,negative,flush=True)
    save(d/'contrast-lock.json',dict(inputs=hashes,plan=sha(d/'contrast-plan.json')))


if __name__=='__main__':
    run(Path(sys.argv[1]))
