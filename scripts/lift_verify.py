"""Independent strict JSON replay and template sensitivity. No simulator or refitting."""
import json
import sys
from pathlib import Path
import torch
from lift_editor import wrap, symbolic, execute, cases, load_model, apply, read, save, sha, OPS
from lift_transfer import CONFIG
from lift_contrast import minus


def parse_op(text):
    def unique(pairs):
        if len(dict(pairs))!=len(pairs):
            raise ValueError('duplicate key')
        return dict(pairs)
    try:
        obj=json.loads(text,object_pairs_hook=unique)
    except ValueError:
        return None
    if type(obj) is dict and set(obj)=={'op'} and obj['op'] in OPS:
        return obj['op']
    return None


@torch.inference_mode()
def predict(m,t,prompt):
    x=t(wrap(t,prompt),return_tensors='pt').to('cuda')
    y=m.generate(**x,max_new_tokens=160,do_sample=False)[0,x.input_ids.shape[1]:]
    answer=t.decode(y,skip_special_tokens=True)
    return dict(op=parse_op(answer),tokens=len(y))


def variant(text):
    a,b=text.split(' Return only a JSON object',1)
    return a+' Return only a JSON object'+b.replace('source-target, target-source, zero',
                                                     'zero, target-source, source-target')


def run(d):
    prompts=cases('transfer')
    transfer=read(d/'transfer.json')['outputs']
    m,t=load_model()
    checks={}
    for name,modes in CONFIG.items():
        if 'symbol' not in modes:
            continue
        if name!='base':
            param,prior=apply(m,d/(name+'.safetensors'))
        try:
            for mode in modes:
                if mode not in ('symbol','minus'):
                    continue
                arm=name+'_'+mode
                checks[arm]={}
                for k,p in prompts.items():
                    text=symbolic(minus(p) if mode=='minus' else p)
                    actual=predict(m,t,text)
                    orig=transfer[arm][k]
                    if (actual['op']!=orig['op'] or actual['tokens']!=orig['tokens']
                        or (None if actual['op'] is None else execute(p,actual['op']))!=orig['program']):
                        raise ValueError((arm,k,'strict replay mismatch'))
                    checks[arm][k]=dict(replay=actual['op'],reordered=predict(m,t,variant(text))['op'])
        finally:
            if name!='base':
                with torch.no_grad():
                    param.copy_(prior)
    save(d/'recheck.json',dict(driver=sha(Path(__file__)),transfer=sha(d/'transfer.json'),checks=checks))


if __name__=='__main__':
    run(Path(sys.argv[1]))
