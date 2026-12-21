"""Single proposal per editor and case, then feedback sensitivity on the frozen editor."""
from concurrent.futures import ThreadPoolExecutor
import torch
from rewrite_confirm import validate,prefix,correct,load_model,generate,parse,question
from expand_jobs import D,cases,FREEZE,submit,collect,design,read,save


def prompts():
    validate()
    if read(D/"plan.json")!=design():
        raise ValueError("plan drift")
    obs={c:collect(c,"observe","source",None) for c in cases()}
    normal={c:question(obs[c],c[0]) for c in cases()}
    swap={}
    for c in cases():
        sibling,=[s for s in obs if s[:2]==c[:2] and s!=c]
        old,new=[obs[s]["episodes"][0]["instruction"] for s in (sibling,c)]
        if normal[sibling].count(old)!=1 or old==new:
            raise ValueError("instruction mismatch")
        swap[c]=normal[sibling].replace(old,new)
    return obs,normal,swap


def paths(c,arm):
    m,suite,task=c
    stem=D/m/f"{arm}-{suite}-{task}"
    return stem.with_suffix(".prompt.json"),stem.with_suffix(".call.json")


@torch.inference_mode()
def run():
    _,normal,swap=prompts()
    prior=prefix()
    def call(c,arm,text):
        prompt,path=paths(c,arm)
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
                save(path,dict(program=parse(generate(model,t,text)),limit=160,
                        freeze=FREEZE if arm in ("edited","swap") else None))
        code=read(path)["program"]
        if code and arm!="swap":
            submit(c,"score",arm,code)
        print(arm,c,bool(code),flush=True)
    def remote():
        for c,text in normal.items():
            call(c,"astra",text)
    with ThreadPoolExecutor(1) as pool:
        worker=pool.submit(remote)
        model,t=load_model()
        for arm in ("base","context","edited"):
            if arm=="edited":
                correct(model)
            for c,text in normal.items():
                call(c,arm,(prior if arm=="context" else "")+text)
        worker.result()
    for c,text in swap.items():
        call(c,"swap",text)


if __name__=="__main__":
    run()
