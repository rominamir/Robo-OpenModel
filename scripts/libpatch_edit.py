"""Two independent editing rounds per model, using demonstration summaries and robot feedback."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from libpatch_jobs import D,ROOT,MODELS,TASKS,ARMS,submit,collect,read,save,sha
from yellow_editors import propose,PT,FREEZE,LANGUAGE

DEMOS = ROOT/"data/libdemo/summary.json"
PIN = "8b87195ae371e4779075135910519d6ebc612a85c9fa150c41089e0d79e87a5a"
GOAL = """Repair this SmolVLA controller by editing its weights. Use one persistent patch across all three LIBERO tasks. Maximize completed tasks, preserve successes and reduce action jitter. No gradients. The controller receives two RGB views and 8 state channels. It predicts 50 actions with one flow step, executing ten before replanning. Only the first seven channels are physical: delta xyz, rotation xyz, gripper (+1 close, -1 open). Jitter is mean absolute second difference of clipped commands. The public demonstration summaries are references from different starts. first_close_fraction refers to timing of first closure. Simulator close_fraction is the fraction of ticks commanding closure. A failed rollout is not evidence for a specific failure mode without supporting measurements.
"""
OUTPUT = """Return a short executable patch only. Use 1 to 4 tensor assignment statements with exact names, no imports, no Markdown, no loops. First line can be a single # comment stating the expected effect on observed failures. Stop after the last assignment. Patch starts from original weights. Include any previous changes you wish to retain."""


def describe(row):
    if "invalid" in row:
        return row
    keys=["suite","index","success","steps","jitter","travel_m","min_aperture_m","close_fraction","grip_switches"]
    return dict(fields=keys,rows=[[round(e[k],5) if isinstance(e[k],float) else e[k] for k in keys]
                                  for e in row["episodes"]],first_forward=row["probe"])


def context(m):
    if sha(DEMOS)!=PIN:
        raise ValueError("demo manifest")
    data=read(DEMOS)["tasks"]
    row=collect(submit(m,"dev","source",None))
    if not row["wins"]:
        raise ValueError("no baseline successes")
    examples={}
    for ep in row["episodes"]:
        key=ep["suite"]+":"+str(ep["task"])
        if data[key]["task"]!=ep["instruction"]:
            raise ValueError("task mismatch")
        examples[key]=data[key]
    catalog=read(D/m/"dev-source-goal-1.json")["catalog"]
    return (GOAL+LANGUAGE+"\nTensor inventory [shape, example standard deviation]. N denotes layer number.\n"
            +json.dumps(catalog)+"\nDemonstrations\n"+json.dumps(examples)
            +"\nUnchanged robot on paired development starts\n"+json.dumps(describe(row))+"\n")


def ask(model,tok,m,arm,rnd,text):
    key=arm+str(rnd)
    path=D/m/(key+".json")
    prompt=text+OUTPUT
    record=D/m/(key+".prompt.json")
    if not record.exists():
        save(record,prompt)
    if read(record)!=prompt:
        raise ValueError("prompt drift")
    code=read(path)["program"] if path.exists() else propose(model,tok,arm,prompt,path)
    jobs=submit(m,"dev",key,code) if code else None
    return code,jobs


def run():
    from lift_editor import load_model
    if sha(PT/"freeze.json")!=FREEZE:
        raise ValueError("editor lineage")
    if not (D/"editor.json").exists():
        save(D/"editor.json",dict(freeze=FREEZE,demonstrations=PIN,
             scripts={k:sha(ROOT/f"scripts/{k}.py") for k in
                      ("libpatch_edit","yellow_editors","lift_editor","recursive_inference","alter_editor_pilot")}))
    contexts={m:context(m) for m in MODELS}
    def revise(model,tok,m,arm,prev):
        code,jobs=prev
        feedback=describe(collect(jobs)) if jobs else dict(invalid="Output format")
        return ask(model,tok,m,arm,2,contexts[m]+"Your first patch:\n"+str(code)
                   +"\nResults on identical scenes or rejection:\n"+json.dumps(feedback)
                   +"\nNow revise or replace it, preserving earlier successes.\n")
    def service():
        first={m:ask(None,None,m,"astra",1,contexts[m]) for m in MODELS}
        for m in MODELS:
            revise(None,None,m,"astra",first[m])
    with ThreadPoolExecutor(1) as pool:
        external=pool.submit(service)
        model,tok=load_model()
        first={(m,a):ask(model,tok,m,a,1,contexts[m]) for a in ARMS[1:] for m in MODELS}
        for (m,arm),prev in first.items():
            revise(model,tok,m,arm,prev)
        external.result()


if __name__=="__main__":
    run()
