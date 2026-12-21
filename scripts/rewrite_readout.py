"""Independent confirmation design based solely on free-generation training failure."""
import os
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file
from rewrite_fit import guards,generate,GUARDS
from rewrite_transfer import deploy
from rewrite_io import verify_freeze,examples,check_training
from rewrite_cases import D,ROOT,sha,read,save,TASKS
from lift_editor import load_model,wrap,ANCHOR

B=ROOT/"artifacts"/os.getenv("CONFIRM_RUN","rewrite-002")
FRESH=(("goal",4),("object",3),("spatial",1))
MARGINS=(2.,4.,8.)


def design():
    B.mkdir()
    save(B/"plan.json",dict(transfer=FRESH,training=TASKS,weights=sha(D/"freeze.json"),
        splits={"observe":[7,8],"score":[21,22,23,24,25,26]},
        models=["hf","lerobot"],authors=["base","edited","context","astra"],
        gains=MARGINS,script=sha(Path(__file__)),hashes=read(D/"plan.json")["hashes"],
        rule="Add readout correction to layer 30. Choose most exact free generations on fit cases, "
        "then lowest mean guard KL <=0.05. Require at least one exact fit. No confirmation scores "
        "enter fitting or selection. Evaluate singly, 160 tokens local, no retries."))


def capture(m,t,p,c):
    ids=t.encode(c,add_special_tokens=False)+[t.eos_token_id]
    seq=t.encode(wrap(t,p))+ids[:-1]
    buf=[]
    h=m.get_output_embeddings().register_forward_pre_hook(
        lambda mod,args:buf.append(args[0][0,-len(ids):].float().clone()))
    try:
        logits=m(input_ids=torch.tensor([seq],device="cuda"),use_cache=False,
                 logits_to_keep=len(ids)).logits[0].float()
    finally:
        h.remove()
    y=torch.tensor(ids,device="cuda")
    gold=logits.gather(1,y[:,None]).squeeze(1)
    logits.scatter_(1,y[:,None],-torch.inf)
    gap=logits.max(1).values-gold
    return buf[0],y,gap


def correct(m):
    f=read(B/"freeze.json")
    if sha(D/"freeze.json")!=f["parent"] or sha(B/"head.safetensors")!=f["sha256"]:
        raise ValueError("freeze")
    deploy(m,verify_freeze())
    data=load_file(str(B/"head.safetensors"),device="cuda:0")
    head=m.get_output_embeddings().weight
    if data["rows"].dtype!=head.dtype or not torch.isfinite(data["rows"]).all():
        raise ValueError("row type")
    head.index_copy_(0,data["ids"],data["rows"])
    if not torch.equal(head.index_select(0,data["ids"]),data["rows"]):
        raise ValueError("row load")


@torch.inference_mode()
def main():
    design()
    freeze=verify_freeze()
    pairs=examples(check_training())
    m,t=load_model()
    head=m.get_output_embeddings().weight
    if head.data_ptr()==m.get_input_embeddings().weight.data_ptr():
        raise ValueError("requires untied output")
    _,base_logp=guards(m,t,freeze["layer"])
    deploy(m,freeze)
    keys,y,gaps=map(torch.cat,zip(*(capture(m,t,p,c) for p,c in pairs)))
    anchor=torch.cat([capture(m,t,p,"")[0] for p in GUARDS])
    ids,inverse=torch.unique(y,return_inverse=True)
    orig=head.index_select(0,ids).clone()
    x=torch.cat([keys,anchor*3.])
    gram=x@x.T
    gram.diagonal().add_(.01*gram.diag().mean())
    trials=[]
    for margin in MARGINS:
        target=x.new_zeros((len(x),len(ids)))
        target[torch.arange(len(y)),inverse]=(gaps+margin).clamp(min=0,max=24)
        delta=torch.linalg.solve(gram,target).T@x
        candidate=(orig.float()+delta).to(orig.dtype)
        if not torch.isfinite(candidate).all():
            raise ValueError("nonfinite")
        head.index_copy_(0,ids,candidate)
        _,logp=guards(m,t,freeze["layer"])
        kl=float((base_logp.exp()*(base_logp-logp)).sum(1).mean())
        match=[generate(m,t,p)==c for p,c in pairs]
        step=candidate.float()-orig.float()
        row=dict(margin=margin,guard_kl=kl,match=match,l2=step.norm().item(),
                 max_abs=step.abs().max().item(),changed=int(step.count_nonzero()))
        trials.append((row,candidate))
        print(row,flush=True)
        head.index_copy_(0,ids,orig)
    save(B/"readout.json",dict(base=ANCHOR,targets=len(y),tokens=len(ids),trials=[x for x,_ in trials]))
    feasible=[(x,v) for x,v in trials if any(x["match"]) and x["guard_kl"]<=.05]
    if not feasible:
        raise ValueError("no candidate passed")
    best,weights=max(feasible,key=lambda z:(sum(z[0]["match"]),-z[0]["guard_kl"]))
    save_file(dict(ids=ids.contiguous(),rows=weights.contiguous()),str(B/"head.safetensors"))
    save(B/"freeze.json",dict(parent=sha(D/"freeze.json"),plan=sha(B/"plan.json"),best=best,
        sha256=sha(B/"head.safetensors"),fit=sha(B/"readout.json"),base=ANCHOR))


if __name__=="__main__":
    main()
