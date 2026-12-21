"""Two generations of bounded, model-authored coefficients on robot-derived Qwen update directions."""
import json
import sys
import random
import time
from pathlib import Path
from unittest.mock import patch
import torch
from safetensors.torch import save_file
import recursive_inference as engine
from lift_editor import read, wrap, load_model, apply, save, sha
from lift_patch import capture, fit, bounded, ANCHOR, LAYER, tensor
import rw_protocol as rp


def call(m, t, text, outer=False):
    x = t(wrap(t,text), return_tensors='pt').to('cuda')
    y = m.generate(**x, max_new_tokens=128 if outer else 16, do_sample=False)[0,x.input_ids.shape[1]:]
    return dict(program=rp.parse(t.decode(y,skip_special_tokens=True),outer),
                input_tokens=x.input_ids.shape[1], output_tokens=len(y))


def ask(d, name, text, m, t):
    save(d/(name+'.request.json'), dict(prompt=text))
    if name == 'teacher':
        with patch.object(engine, 'parse', rp.parse):
            return engine.astra(text,d/(name+'.reply.json'),True)
    result = call(m,t,text,True)
    save(d/(name+'.reply.json'),result)
    return result['program']


def instruction(scores, diagnostics):
    return ('Design a direct additive edit to the Qwen robot policy editor itself. '
            'For each development case set a real gain in [0.25,1.5]. These multiply '
            'four layer 31 MLP residual directions that raise the selected winning action '
            'relative to a failed action before joint ridge regression. Higher gain means '
            'stronger intervention but risks interference. Aim to improve the lesser of '
            'nominal and shifted robot success while retaining healthy behavior. '
            'Scores are [shifted, nominal] successes out of 8 for each candidate policy. '
            'Diagnostics give Qwen decisions as physical correction fractions, null if invalid. '
            'Return only a JSON object mapping d5,d6,d7,d8 to numeric gains. No tools. '
            + json.dumps(dict(scores=scores,current=diagnostics)))


def diagnose(m,t,prompts):
    result = {}
    for k,p in prompts.items():
        result[k] = []
        for i in rp.TRAIN:
            choice = call(m,t,rp.question(p,i))['program']
            value = None if choice is None else rp.ORDERS[i][rp.LETTERS.index(choice)]*(-1 if i%2 else 1)
            result[k].append(value)
    return result


def directions(m,t,prompts):
    # Pairwise update adds a fixed 4-logit contrast under the local frozen RMS approximation.
    # Capture the first answer position only. Use the same causal prefix for both labels.
    norm = 1 + m.model.language_model.norm.weight.float()
    head = m.get_output_embeddings().weight
    keys, targets = [], []
    for k in rp.KEYS:
        for i in rp.TRAIN:
            prompt = rp.question(prompts[k],i)
            win, lose = [rp.letter(i,f) for f in (.5,-1)]
            ids = [t.encode(x,add_special_tokens=False) for x in (win,lose)]
            if any(len(x)!=1 for x in ids):
                raise ValueError('single token labels required')
            buf = []
            hook = m.model.language_model.norm.register_forward_pre_hook(
                lambda mod, args: buf.append(args[0][0,-2].float().square().mean().sqrt()))
            try:
                key,_,_ = capture(m,t,prompt,win)
            finally:
                hook.remove()
            v = (head[ids[0][0]].float()-head[ids[1][0]].float()) * norm
            keys.append(key[0])
            targets.append(4 * buf[0] * v / v.square().sum())
    return torch.stack(keys),torch.stack(targets)


def update(basis, gains):
    keys,targets = basis
    scales = keys.new_tensor([gains[k] for k in rp.KEYS]).repeat_interleave(len(rp.TRAIN))
    return fit(keys,targets*scales[:,None],ridge=.003)


def write(d, arm, orig, parent, proposed, gains):
    step = proposed.float()-parent.float()
    diff = proposed.float()-orig.float()
    def metrics(x):
        if not (0 < x.norm() <= 12 and x.abs().max() <= .25 and torch.isfinite(x).all()):
            raise ValueError('bad displacement')
        return dict(l2=x.norm().item(),max_abs=x.abs().max().item(),changed=int(x.count_nonzero()))
    meta = dict(base=ANCHOR,layer=LAYER,step=metrics(step),gains=gains,**metrics(diff))
    path = d/(arm+'.safetensors')
    if path.exists():
        raise FileExistsError(path)
    save_file({tensor(LAYER):proposed.cpu()},str(path))
    save(path.with_suffix('.json'),dict(**meta,sha256=sha(path)))
    return path.name


def shuffled(parent, candidate):
    # Exchange destinations only between entries with identical parent BF16 bits.
    # This preserves the entire distribution of stored step sizes exactly.
    torch.manual_seed(124)
    old = parent.flatten()
    idx = torch.where(old != candidate.flatten())[0]
    order = idx[torch.randperm(len(idx),device=idx.device)]
    dst = idx[old[idx].view(torch.int16).argsort(stable=True)]
    src = order[old[order].view(torch.int16).argsort(stable=True)]
    if not torch.equal(old[dst],old[src]):
        raise ValueError('permutation drift')
    result = old.clone()
    result[dst] = candidate.flatten()[src]
    return result.view_as(parent)


def train_data(d):
    train = d/'train'
    for name,pin in read(train/'manifest.json').items():
        if sha(train/name)!=pin:
            raise ValueError('case drift')
    report = read(train/'feedback/report.json')
    lock = read(train/'feedback/lock.json')
    if (report['lock']!=sha(train/'feedback/lock.json') or lock['source']!=sha(train/'manifest.json')
            or lock['inputs']!=sha(train/'contrasts.json') or lock['split']!='dev'):
        raise ValueError('feedback drift')
    scores = rp.evidence(report)
    prompts = {r['id']:r['prompt'] for r in read(train/'cases.json') if r['split']=='dev'}
    if set(prompts)!=set(rp.KEYS):
        raise ValueError('wrong cases')
    return scores,prompts


@torch.inference_mode()
def build(d):
    start = time.monotonic()
    scores,prompts = train_data(d)
    files = ['rw_edit','rw_cases','rw_protocol','rw_eval','lift_editor','lift_patch','lift_cases',
             'lift_cases_eval','simrepair_edit','simrepair_lift','recursive_inference','alter_editor_pilot']
    save(d/'design.json',dict(code={k:sha(Path(__file__).with_name(k+'.py')) for k in files},
         panels={k:sha(d/k/'manifest.json') for k in ('train','gate','probe')},
         base=ANCHOR,arms=rp.ARMS,orders=rp.ORDERS,layer=31,ridge=.003,margin=4,
         feedback=sha(d/'train/feedback/report.json'),astra_requests=9,
         status='exploratory, all candidates evaluated regardless of screen, no promotion'))
    m,t = load_model()
    param = m.get_parameter(tensor(LAYER))
    orig = param.clone()
    diag = diagnose(m,t,prompts)
    first = ask(d,'q1',instruction(scores,diag),m,t)
    if first is None:
        raise ValueError('invalid initial author')
    q1,_ = bounded(orig,update(directions(m,t,prompts),first))
    arms = dict(base=None,q1=write(d,'q1',orig,orig,q1,first))
    apply(m,d/arms['q1'])
    if not torch.equal(param,q1):
        raise ValueError('Q1 reload')
    diag = diagnose(m,t,prompts)
    prompt = instruction(scores,diag)
    gains = {'self':ask(d,'self',prompt,m,t),'blind':ask(d,'blind',instruction(None,diag),m,t)}
    basis = directions(m,t,prompts)
    param.copy_(orig)
    gains['parent'] = ask(d,'parent',prompt,m,t)
    gains['teacher'] = ask(d,'teacher',prompt,m,t)
    gains['fixed'] = dict.fromkeys(rp.KEYS,1.)
    rng = random.Random(215)
    gains['random'] = {k:rng.uniform(.25,1.5) for k in rp.KEYS}
    for name,g in gains.items():
        if g is None:
            arms[name] = arms['q1']
            continue
        candidate,_ = bounded(orig,q1.float()-orig.float()+update(basis,g))
        arms[name] = write(d,name,orig,q1,candidate,g)
        if name=='self':
            arms['noise'] = write(d,'noise',orig,q1,shuffled(q1,candidate),None)
    if 'noise' not in arms:
        arms['noise'] = arms['q1']
    save(d/'authors.json',dict(gains=gains,invalid=[k for k,v in gains.items() if v is None]))
    pins = {p.name:sha(p) for p in d.iterdir() if p.is_file() and p.suffix in ('.json','.safetensors')}
    save(d/'freeze.json',dict(arms=arms,hashes=pins,seconds=time.monotonic()-start))
    print(arms)


if __name__=='__main__':
    build(Path(sys.argv[1]))
