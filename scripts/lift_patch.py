"""Closed-form, feedback-verified teacher edits to Qwen's final MLP, without training."""
import json
import sys
from pathlib import Path
import torch
from safetensors.torch import save_file
from lift_editor import read, load_model, cases, wrap, execute, symbolic, sha, save, generate
from recursive_inference import tensor, ANCHOR

LAYER=31
MODES=('joint','rank1','shuffled','formula','reverse')


def fit(keys, targets, rank_one=False, ridge=.03):
    """Rows are aligned causal prefixes. Solve in example space via ridge regression."""
    if keys.ndim!=2 or targets.ndim!=2 or len(keys)!=len(targets) or ridge<=0:
        raise ValueError('bad fit')
    gram=keys@keys.T
    penalty=ridge*gram.diag().mean()
    gram.diagonal().add_(penalty)
    left=torch.linalg.solve(gram,targets).T
    if rank_one:
        # Exact leading singular triplet via reduced QR, no dense matrix SVD.
        q,r=torch.linalg.qr(left,mode='reduced')
        p,s=torch.linalg.qr(keys.T,mode='reduced')
        u,v,h=torch.linalg.svd(r@s.T,full_matrices=False)
        update=torch.outer(q@u[:,0],h[0]@p.T)*v[0]
    else:
        update=left@keys
    if not torch.isfinite(update).all() or update.norm()==0:
        raise ValueError('degenerate update')
    return update


def bounded(weight,update):
    # Round after adding the update. Check actual stored BF16 changes.
    gain=min(1.,11.9/update.norm().item(),.24/update.abs().max().item())
    for _ in range(10):
        candidate=(weight.float()+gain*update).to(weight.dtype)
        diff=candidate.float()-weight.float()
        if diff.norm()<=12 and diff.abs().max()<=.25:
            break
        gain*=.85
    if not 0<diff.norm()<=12 or diff.abs().max()>.25 or not torch.isfinite(diff).all():
        raise ValueError('edit displacement')
    return candidate,dict(multiplier=gain,l2=diff.norm().item(),max_abs=diff.abs().max().item(),
                          changed=int(diff.count_nonzero()))


def verified(d):
    lock=read(d/'verified/lock.json')
    scores=read(d/'verified/report.json')
    if (lock['split']!='dev' or scores['lock']!=sha(d/'verified/lock.json') or
            lock['inputs']!=sha(d/'teacher/programs.json')):
        raise ValueError('teacher binding')
    teacher=read(d/'teacher/programs.json')['astra']
    for k,prompt in cases('dev').items():
        row=scores['arms']['astra'][k]
        if (not row or row['target']!=8 or row['target']<=scores['arms']['original'][k]['target']
            or teacher[k]!=lock['programs']['astra'][k] or teacher[k]!=read(d/'teacher'/(k+'.json'))['program']
            or teacher[k]!=execute(prompt,'source-target')):
            raise ValueError('unverified teacher '+k)
    return teacher


@torch.inference_mode()
def capture(m,t,prompt,answer):
    """Clean MLP inputs and desired output shifts before each answer token."""
    lang=m.model.language_model
    features={}
    y=t.encode(answer,add_special_tokens=False)+[t.eos_token_id]
    n=len(y)
    def hook(key):
        def record(mod,args):
            features[key]=args[0][0,-n:].float().clone()
        return record
    handles=[lang.layers[LAYER].mlp.down_proj.register_forward_pre_hook(hook('keys')),
             lang.norm.register_forward_pre_hook(hook('resid'))]
    try:
        inputs=t.encode(wrap(t,prompt))+y[:-1]
        x=torch.tensor([inputs],device='cuda')
        logits=m(input_ids=x,logits_to_keep=n,use_cache=False).logits[0].float()
    finally:
        for handle in handles:
            handle.remove()
    target=torch.tensor(y,device='cuda')
    correct=logits.gather(1,target[:,None]).squeeze(1)
    loss=torch.nn.functional.cross_entropy(logits,target).item()
    logits.scatter_(1,target[:,None],-torch.inf)
    other,rival=logits.max(1)
    # Unembedding contrast under frozen RMS scale, accounting for Qwen's 1+weight.
    out=m.get_output_embeddings().weight
    direction=(out[target].float()-out[rival].float())*(1+lang.norm.weight.float())
    rms=features['resid'].square().mean(1).sqrt()
    scale=(other-correct+5).clamp(min=0)*rms/direction.square().sum(1).clamp_min(1e-8)
    return features['keys'],direction*scale[:,None],loss


def examples(prompts,answers,mode):
    ids=list(prompts)
    symbolic_arm=mode in ('formula','reverse')
    for i,k in enumerate(ids):
        if symbolic_arm:
            action='source-target' if mode=='formula' else 'target-source'
            yield symbolic(prompts[k]),json.dumps({'op':action})
        else:
            # Adjacent development cases have opposite shift signs.
            label=answers[ids[i^1]] if mode=='shuffled' else answers[k]
            yield prompts[k],json.dumps(label)


@torch.inference_mode()
def build(d):
    teacher=verified(d)
    prompts=cases('dev')
    files=['teacher/programs.json','verified/lock.json','verified/report.json','dev-controls.json']
    save(d/'fit-plan.json',dict(base=ANCHOR,layer=LAYER,arms=MODES,ridge=.03,margin=5,
        l2_limit=12,max_abs=.25,role='development only, frozen diagnostics, no promotion',
        driver=sha(Path(__file__)),inference=sha(Path(__file__).with_name('lift_editor.py')),
        inputs={f:sha(d/f) for f in files}))
    m,t=load_model()
    if len(m.model.language_model.layers)!=LAYER+1:
        raise ValueError('unexpected layer count')
    name=tensor(LAYER)
    weight=m.get_parameter(name)
    original=weight.clone()
    for mode in MODES:
        pairs=list(examples(prompts,teacher,mode))
        records=[capture(m,t,p,a) for p,a in pairs]
        keys=torch.cat([r[0] for r in records])
        targets=torch.cat([r[1] for r in records])
        update=fit(keys,targets,mode=='rank1')
        candidate,metrics=bounded(original,update)
        file=d/(mode+'.safetensors')
        if file.exists():
            raise FileExistsError(file)
        save_file({name:candidate.cpu()},str(file))
        weight.copy_(candidate)
        try:
            new_loss=[capture(m,t,p,a)[2] for p,a in pairs]
            dev=generate(m,t,prompts,'symbol' if mode in ('formula','reverse') else 'raw')
        finally:
            weight.copy_(original)
        save(file.with_suffix('.json'),dict(base=ANCHOR,sha256=sha(file),layer=LAYER,
            max_rank_before_rounding=1 if mode=='rank1' else int(targets.norm(dim=1).count_nonzero()),
            before=[r[2] for r in records],after=new_loss,dev=dev,**metrics))
        files.extend([file.name,file.with_suffix('.json').name])
        print(mode,metrics,dev,flush=True)
    save(d/'freeze.json',dict(edits=MODES,inputs={f:sha(d/f) for f in files+['fit-plan.json']},
        inference=sha(Path(__file__).with_name('lift_editor.py')),role='same actor, unseen shifts'))


if __name__=='__main__':
    build(Path(sys.argv[1]))
