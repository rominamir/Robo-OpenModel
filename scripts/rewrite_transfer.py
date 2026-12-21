"""One immutable editor, no proposal selection on new tasks."""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from pathlib import Path
import torch
from safetensors.torch import load_file
from rewrite_cases import D,MODELS,NEW,ROOT,sha,save,read,schedule,split,CONTROL
from rewrite_io import examples,question,verify_freeze,checked
from rewrite_fit import generate
from yellow_editors import parse
from recursive_inference import tensor,ANCHOR
from lift_editor import load_model

QUEUE_LOCK=Lock()


def schedule_one(m,suite,arm,code):
    from unittest.mock import patch
    import rewrite_cases as rc
    with QUEUE_LOCK, patch.object(rc,"NEW",tuple(pair for pair in NEW if pair[0]==suite)):
        return schedule(m,"score",arm,code)


def prompt_map():
    jobs={m:schedule(m,"observe","source",None) for m in MODELS}
    for m in MODELS:
        for arm,code in (("source",None),("padding",CONTROL)):
            schedule(m,"score",arm,code)
    prompts={}
    for m,files in jobs.items():
        row=checked(files)
        for suite,_ in NEW:
            prompts[m,suite]=question(split(row,suite),m)
    return prompts


def deploy(model,freeze):
    name=tensor(freeze["layer"])
    param=model.get_parameter(name)
    data=load_file(str(D/"editor.safetensors"),device="cuda:0")
    if set(data)!={name} or data[name].shape!=param.shape or data[name].dtype!=param.dtype:
        raise ValueError("shape, name, dtype")
    delta=data[name].float()-param.float()
    if not torch.isfinite(delta).all() or delta.norm()>12 or delta.abs().max()>.25:
        raise ValueError("invalid weights")
    stats=read(D/"fit.json")["selected"]["stats"]
    if int(delta.count_nonzero())!=stats["changed"]:
        raise ValueError("displacement")
    param.copy_(data[name])
    if not torch.equal(param,data[name]):
        raise ValueError("load")


def call(m,suite,arm,text,model=None,tok=None):
    path=D/m/f"{arm}-{suite}.call.json"
    prompt=D/m/f"{arm}-{suite}.prompt.json"
    if not prompt.exists():
        save(prompt,text)
    if read(prompt)!=text:
        raise ValueError("prompt drift")
    if not path.exists():
        if arm=="astra":
            import recursive_inference as service
            service.parse=parse
            service.astra(text,path,False)
        else:
            raw=generate(model,tok,text)
            save(path,dict(program=parse(raw),base=ANCHOR,limit=160,
                  weights=sha(D/"editor.safetensors") if arm=="edited" else None))
    code=read(path)["program"]
    if code:
        schedule_one(m,suite,arm,code)


@torch.inference_mode()
def main():
    freeze=verify_freeze()
    if freeze["base"]!=ANCHOR:
        raise ValueError("checkpoint")
    prompts=prompt_map()
    demos=examples(read(D/"training.json"))
    prefix="Prior verified examples from other tasks:\n"+"\n".join(
        prompt+"\n"+code for prompt,code in demos)+"\nNow solve this request:\n"
    def remote():
        for pair,text in prompts.items():
            call(*pair,"astra",text)
    with ThreadPoolExecutor(1) as pool:
        service=pool.submit(remote)
        model,tok=load_model()
        for arm in ("base","context","edited"):
            if arm=="edited":
                deploy(model,freeze)
            for pair,text in prompts.items():
                call(*pair,arm,(prefix if arm=="context" else "")+text,model,tok)
        service.result()


if __name__=="__main__":
    main()
