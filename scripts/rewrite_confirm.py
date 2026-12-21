"""Evaluate the frozen two-tensor update on a separate three-task panel."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import torch
from rewrite_readout import D,B,FRESH,correct,verify_freeze,sha,read,save
from rewrite_cases import MODELS,ARMS,CONTROL,jobs,ROOT,split
from rewrite_io import question,examples,check_training
from rewrite_fit import generate,load_model
from yellow_editors import parse


def validate():
    verify_freeze()
    frozen=read(B/"freeze.json")
    plan=read(B/"plan.json")
    if (sha(B/"plan.json")!=frozen["plan"] or sha(B/"head.safetensors")!=frozen["sha256"]
        or sha(D/"freeze.json")!=frozen["parent"] or plan["transfer"]!=[list(p) for p in FRESH]
        or plan["script"]!=sha(ROOT/"scripts/rewrite_readout.py")):
        raise ValueError("drift")
    return frozen


def submit(arm,m,stage,code,suite=None):
    tasks=tuple(p for p in FRESH if suite is None or suite==p[0])
    with patch.multiple(jobs,D=B,TASKS=tasks,SPLITS=read(B/"plan.json")["splits"]):
        return jobs.submit(m,stage,arm,code)


def setup():
    validate()
    for m in MODELS:
        (B/m).mkdir(exist_ok=True)
        submit("source",m,"observe",None)
        submit("source",m,"score",None)
        submit("padding",m,"score",CONTROL)


def collect(files):
    with patch.object(jobs,"D",B):
        return jobs.collect(files)


def questions():
    prompts={}
    for m in MODELS:
        observed=collect(submit("source",m,"observe",None))
        for suite,_ in FRESH:
            prompts[m,suite]=question(split(observed,suite),m)
    return prompts


def prefix():
    return "Prior verified examples from other tasks:\n"+"\n".join(
        p+"\n"+c for p,c in examples(check_training()))+"\nNow solve this request:\n"


@torch.inference_mode()
def run():
    from threading import Lock
    validate()
    prompts=questions()
    prior=prefix()
    lock=Lock()
    def call(arm,m,suite,prompt,model=None,t=None):
        path=B/m/f"{arm}-{suite}.call.json"
        text=B/m/f"{arm}-{suite}.prompt.json"
        if not text.exists():
            save(text,prompt)
        if read(text)!=prompt:
            raise ValueError("prompt drift")
        if not path.exists():
            if arm=="astra":
                import recursive_inference as service
                service.parse=parse
                service.astra(prompt,path,False)
            else:
                save(path,dict(program=parse(generate(model,t,prompt)),limit=160,
                        freeze=sha(B/"freeze.json") if arm=="edited" else None))
        code=read(path)["program"]
        if code:
            with lock:
                submit(arm,m,"score",code,suite)
    def service():
        for pair,text in prompts.items():
            call("astra",*pair,text)
    with ThreadPoolExecutor(1) as pool:
        remote=pool.submit(service)
        model,t=load_model()
        for arm in ("base","context","edited"):
            if arm=="edited":
                correct(model)
            for pair,text in prompts.items():
                call(arm,*pair,(prior if arm=="context" else "")+text,model,t)
        remote.result()


if __name__=="__main__":
    for step in sys.argv[1:]:
        {"setup":setup,"run":run}[step]()
