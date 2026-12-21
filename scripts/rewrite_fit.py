"""Causal MLP interventions and a constrained closed-form update on robot programs."""
import json
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file
from lift_editor import load_model,wrap,ANCHOR
from lift_patch import fit,bounded
from recursive_inference import tensor
from rewrite_io import D,ROOT,save,sha,check_training,examples,read

LAYERS=(7,15,19,23,27,29,30,31)
GAINS=(.25,.5,1.,1.5)
GUARDS=("Return only a JSON object containing a field named ready with value true.",
        "Write one Python assignment setting the variable total to 7.",
        "What is the sum of 28 and 13? Give the number only.",
        "Name one planet in the solar system.")


def forward(m,t,prompt,code,record=False,replace=None):
    target=t.encode(code,add_special_tokens=False)+[t.eos_token_id]
    n=len(target)
    x=torch.tensor([t.encode(wrap(t,prompt))+target[:-1]],device="cuda")
    cache={}
    handles=[]
    def capture(index):
        def hook(module,inputs,out):
            cache[index]=(inputs[0][0,-n:].float().clone(),out[0,-n:].float().clone())
        return hook
    if record:
        for l in LAYERS:
            handles.append(m.get_submodule(tensor(l)[:-7]).register_forward_hook(capture(l)))
    if replace:
        l,values=replace
        def intervene(module,inputs,out):
            out=out.clone()
            out[0,-n:]=values
            return out
        handles.append(m.get_submodule(tensor(l)[:-7]).register_forward_hook(intervene))
    try:
        logits=m(input_ids=x,use_cache=False,logits_to_keep=n).logits[0].float()
    finally:
        for h in handles:
            h.remove()
    loss=torch.nn.functional.cross_entropy(logits,torch.tensor(target,device="cuda"))
    return loss.item(),cache,logits[-1]


def guards(m,t,layer):
    keys=[]
    logits=[]
    for prompt in GUARDS:
        _,cache,last=forward(m,t,prompt,"",record=True)
        keys.append(cache[layer][0])
        logits.append(last.log_softmax(-1))
    return torch.cat(keys),torch.stack(logits)


def generate(m,t,text):
    x=t(wrap(t,text),return_tensors="pt").to("cuda")
    y=m.generate(**x,do_sample=False,max_new_tokens=160)[0,x.input_ids.shape[1]:]
    return t.decode(y,skip_special_tokens=True).strip()


@torch.inference_mode()
def main():
    train=check_training()
    pairs=examples(train)
    m,t=load_model()
    localized=[]
    captures=[]
    for prompt,code in pairs:
        base,native,_=forward(m,t,prompt,code,True)
        privileged=prompt+"\nAn accepted solution for this exact case follows. Copy it exactly:\n"+code
        teacher,clean,_=forward(m,t,privileged,code,True)
        effects={}
        for l in LAYERS:
            loss,_,_=forward(m,t,prompt,code,replace=(l,clean[l][1]))
            effects[l]=base-loss
        localized.append(dict(base_nll=base,copy_nll=teacher,effects=effects))
        captures.append((native,clean))
    scores={l:sum(x["effects"][l] for x in localized)/len(pairs) for l in LAYERS}
    layer=max(scores,key=scores.get)
    print("localization",scores,flush=True)
    if scores[layer]<=0:
        raise ValueError("no positive causal effect")
    anchor,logp=guards(m,t,layer)
    keys=torch.cat([a[layer][0] for a,b in captures])
    delta=torch.cat([b[layer][1]-a[layer][1] for a,b in captures])
    # Zero displacement targets penalize edits on unrelated next-token contexts.
    change=fit(torch.cat([keys,anchor*3]),
               torch.cat([delta,delta.new_zeros((len(anchor),delta.shape[1]))]),ridge=.03)
    w=m.get_parameter(tensor(layer))
    orig=w.clone()
    trials=[]
    for gain in (0,*GAINS):
        if gain:
            candidate,stats=bounded(orig,change*gain)
            w.copy_(candidate)
        else:
            stats={}
        nll=sum(forward(m,t,p,c)[0] for p,c in pairs)/len(pairs)
        _,newp=guards(m,t,layer)
        kl=(logp.exp()*(logp-newp)).sum(1).mean().item()
        trials.append(dict(gain=gain,nll=nll,guard_kl=kl,stats=stats))
        print(trials[-1],flush=True)
        w.copy_(orig)
    feasible=[r for r in trials[1:] if r["guard_kl"]<=.05 and r["nll"]<trials[0]["nll"]]
    if not feasible:
        save(D/"failed_fit.json",trials)
        raise ValueError("no admissible update")
    best=min(feasible,key=lambda r:r["nll"])
    candidate,stats=bounded(orig,change*best["gain"])
    path=D/"editor.safetensors"
    if path.exists():
        raise FileExistsError(path)
    save_file({tensor(layer):candidate.contiguous()},str(path))
    replay=load_file(str(path),device="cuda:0")[tensor(layer)]
    if not torch.equal(replay,candidate):
        raise ValueError("serialization drift")
    w.copy_(replay)
    training_replay=[generate(m,t,p)==c for p,c in pairs]
    w.copy_(orig)
    save(D/"fit.json",dict(base=ANCHOR,layer=layer,causal=localized,scores=scores,trials=trials,
        selected=best,guard_prompts=GUARDS,matched_training_programs=training_replay,
        rule="Max mean teacher-forced NLL reduction under answer-position MLP patching. "
             "Fit activation difference with ridge .03. Min training NLL with mean guard KL <=.05.",
        demonstrations=train["cases"]))
    pins={f:sha(D/f) for f in ("plan.json","training.json","fit.json","editor.safetensors")}
    scripts={k:sha(ROOT/f"scripts/{k}.py") for k in ("rewrite_fit","rewrite_io","rewrite_cases",
             "lift_editor","lift_patch","recursive_inference","libpatch_sim","libpatch_jobs","grasp_tensor")}
    save(D/"freeze.json",dict(base=ANCHOR,layer=layer,pins=pins,scripts=scripts,
        evaluation="Same frozen editor on all six robot/task pairs. Greedy max 160 tokens. "
        "No post hoc retries. Compare original, edited, original with verified examples, Astra, padding and source."))


if __name__=="__main__":
    main()
