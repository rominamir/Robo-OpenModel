"""Evaluate fixed Qwen patches in fresh contexts, including a reversed-sign interface."""
import sys
from pathlib import Path
import torch
from lift_editor import read, cases, load_model, generate, apply, save, sha
from lift_contrast import minus, convert

CONFIG={'base':['raw','hint','symbol','minus'],'joint':['raw','symbol'],'shuffled':['raw'],
        'rank1':['raw'],'formula':['symbol','minus'],'reverse':['symbol','minus'],
        'iterated':['raw'],'dual':['symbol','minus']}


def run(d):
    freeze=read(d/'freeze.json')
    contrast=read(d/'contrast-lock.json')
    if (sha(d/'contrast-plan.json')!=contrast['plan'] or
        sha(d/'freeze.json')!=read(d/'contrast-plan.json')['previous'] or
        sha(Path(__file__).with_name('lift_editor.py'))!=freeze['inference']):
        raise ValueError('protocol drift')
    for name,h in {**freeze['inputs'],**contrast['inputs']}.items():
        if sha(d/name)!=h:
            raise ValueError(name)
    save(d/'transfer-lock.json',dict(driver=sha(Path(__file__)),arms=CONFIG,
         previous=sha(d/'contrast-lock.json'),contrast_driver=sha(Path(__file__).with_name('lift_contrast.py')),
         scope='transfer diagnostic, no retuning'))
    m,t=load_model()
    prompts=cases('transfer')
    flipped={k:minus(p) for k,p in prompts.items()}
    outputs={}
    programs={}
    for name,modes in CONFIG.items():
        if name!='base':
            param,prior=apply(m,d/(name+'.safetensors'))
        try:
            for mode in modes:
                arm=name+'_'+mode
                reverse=mode=='minus'
                rows=generate(m,t,flipped if reverse else prompts,'symbol' if reverse else mode)
                outputs[arm]=rows
                programs[arm]={k:(convert(v['program']) if reverse else v['program']) for k,v in rows.items()}
                save(d/(arm+'-response.json'),rows)
        finally:
            if name!='base':
                with torch.no_grad():
                    param.copy_(prior)
    save(d/'transfer.json',dict(lock=sha(d/'transfer-lock.json'),outputs=outputs))
    save(d/'transfer-programs.json',programs)


if __name__=='__main__':
    run(Path(sys.argv[1]))
