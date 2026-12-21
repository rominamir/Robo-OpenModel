"""Restricted Qwen and Astra calls. Store actions and usage only."""
import json
from pathlib import Path
import alter_editor_pilot as pilot

BASE=pilot.base
ANCHOR=json.loads((pilot.ROOT/pilot.cfg['checkpoint_manifest']['path']).read_text())['sha256']
LAYERS=(15,23,31)
SCALES=(0.25,1.75)
PROMPT="""One practice-only robot weight edit. A pi0.5 LIBERO policy learned a position swap for picking the black bowl between the plate and ramekin and placing it on the plate. LoRA S learned this swap but interferes with old tasks. Maximize success on the swap while retaining spatial tier a and other anchor skills. A trusted solver fits each module update to mimic S on new-task features (264 demo frames), suppress its response on prior features (3168 practice frames), and stay close to S by ridge regularization. Input moments normalized to mean eigenvalue 1. Choose guard as strength of suppression (0 disables), tier_a as fraction of that penalty allocated specifically to spatial tier a (200 frames) vs all prior practice, and ridge as penalty on departing from S (higher retains S). After the solve, attention, feedforward, time multiply those module updates (0 removes, 1 retains the solved update). Action projections stay at S. Return only a JSON object with exactly six numeric fields attention, feedforward, time, guard, tier_a in [0,1], and ridge in [0.001,1]. No tools."""
def tensor(layer):
    return pilot.tensor.replace('.23.',f'.{layer}.')

def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)

def parse(raw,outer):
    def unique(pairs):
        if len(dict(pairs))!=len(pairs): raise ValueError('duplicate key')
        return dict(pairs)
    try:
        obj=json.loads(raw,object_pairs_hook=unique)
        if not isinstance(obj,dict): return None
        if outer:
            if set(obj)=={'layer','scale'} and type(obj['layer']) is int and obj['layer'] in LAYERS and obj['scale'] in SCALES:
                return obj
        elif set(obj)=={'attention','feedforward','time','guard','tier_a','ridge'} and all(
                type(v) in (float,int) and (0.001 if k=='ridge' else 0)<=v<=1 for k,v in obj.items()):
            return obj
    except ValueError:
        pass
    return None

def astra(prompt,folder,outer):
    # Reuse the isolated no-tool subscription transport with the new validator.
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        pilot.prompt=prompt
        pilot.out=Path(d)
        pilot.parse=lambda raw: parse(raw,outer)
        pilot.astra()
        result=json.loads((pilot.out/'astra.json').read_text())
        save(folder,result)
        return result['program']

def generate(path,expected,prompt,output,probe=False):
    import torch
    from transformers import AutoModelForImageTextToText,AutoTokenizer
    if pilot.checkpoint_manifest(path)['sha256']!=expected:
        raise ValueError('checkpoint integrity')
    torch.manual_seed(11)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    m=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
        device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
    def encode(text):
        return tok(text,return_tensors='pt').to('cuda')
    @torch.inference_mode()
    def call(text,outer):
        x=encode(tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,
            add_generation_prompt=True,enable_thinking=False))
        y=m.generate(**x,max_new_tokens=160,do_sample=False)[0,x.input_ids.shape[1]:]
        return dict(program=parse(tok.decode(y,skip_special_tokens=True),outer),
                    input_tokens=x.input_ids.shape[1],generated_tokens=len(y))
    result=dict(checkpoint=expected,**call(prompt,prompt!=PROMPT))
    if probe:
        acts={l:[] for l in LAYERS}
        modules={l:m.get_submodule(tensor(l)[:-7]) for l in LAYERS}
        handles=[mod.register_forward_pre_hook(lambda mod,args,l=l:
            acts[l].append(args[0][0,1:].float().abs().mean(0).cpu())) for l,mod in modules.items()]
        with torch.inference_mode():
            for text in pilot.positive+pilot.negative: m(**encode(text),use_cache=False)
        for handle in handles: handle.remove()
        result['channels']={}
        result['previews']=[]
        for l,mod in modules.items():
            z=torch.stack(acts[l])
            scores,idx=(z[:3].mean(0)-z[3:].mean(0)).topk(16)
            result['channels'][l]=dict(indices=idx.tolist(),contrast=scores.tolist(),shape=list(mod.weight.shape))
            for scale in SCALES:
                def intervene(mod,args):
                    x=args[0].clone()
                    x[...,idx]*=scale
                    return (x,)
                handle=mod.register_forward_pre_hook(intervene)
                try:
                    result['previews'].append(dict(layer=l,scale=scale,**call(PROMPT,False)))
                finally: handle.remove()
    save(output,result)

if __name__=='__main__':
    import sys
    path,expected,source,dest,probe=sys.argv[1:]
    generate(path,expected,Path(source).read_text(),Path(dest),probe=='yes')
