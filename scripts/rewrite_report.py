"""Audit the frozen checkpoint, proposal identities, environment pairing and trajectories."""
from pathlib import Path
from rewrite_cases import D,OLD,ROOT,MODELS,NEW,ARMS,CONTROL,SPLITS,save,read,sha,schedule,split
from rewrite_io import verify_freeze,checked,question,check_training
from libpatch_review import compare


def load_rows(m,stage,arm,code,suite):
    # Read exactly the expected six or two receipts, without scheduling new work.
    task=dict(NEW)[suite]
    specs=[]
    for i in SPLITS[stage]:
        path=D/m/f"{stage}-{arm}-{suite}-{i}.json"
        req=dict(suite=suite,task=task,index=i,seed=6000+i,code=code,probe=False)
        specs.append((path,req))
    return checked(specs)


def summarize(rows,sources,padding):
    original=[]
    observed=[]
    valid=identical=0
    for key,v in rows.items():
        if "invalid" in v:
            continue
        a,b=sources[key]["episodes"],v["episodes"]
        v["vs_source"]=compare(a,b)
        v["matches_padding_actions"]=sum(x["actions_sha256"]==y["actions_sha256"]
                                       for x,y in zip(b,padding[key]["episodes"],strict=True))
        identical+=v["matches_padding_actions"]
        valid+=1
        original.extend(a)
        observed.extend(b)
    if not valid:
        return dict(valid=0)
    return dict(valid=valid,total=len(observed),successes=sum(x["success"] for x in observed),
                source_successes=sum(x["success"] for x in original),
                paired=compare(original,observed),padding_matches=identical,
                jitter=sum(x["jitter"] for x in observed)/len(observed))


def main():
    freeze=verify_freeze()
    train=check_training()
    panel={k:{} for k in ("source","padding",*ARMS)}
    observed={}
    prompts={}
    calls={}
    for m in MODELS:
        for suite,_ in NEW:
            key=m+"-"+suite
            observe=observed[key]=load_rows(m,"observe","source",None,suite)
            text=question(observe,m)
            prompts[key]=text
            codes={"source":None,"padding":CONTROL}
            for arm in ARMS:
                stem=D/m/f"{arm}-{suite}"
                prompt=read(stem.with_suffix(".prompt.json"))
                if (not prompt.endswith(text) or (arm!="context" and prompt!=text)):
                    raise ValueError("different prompts")
                call=read(stem.with_suffix(".call.json"))
                if arm=="edited" and call["weights"]!=freeze["pins"]["editor.safetensors"]:
                    raise ValueError("wrong editor")
                call["prompt_sha256"]=sha(stem.with_suffix(".prompt.json"))
                calls.setdefault(arm,{})[key]=call
                codes[arm]=call["program"]
            for arm,code in codes.items():
                if not code and arm in ARMS:
                    panel[arm][key]=dict(invalid="no submission")
                    continue
                row=load_rows(m,"score",arm,code,suite)
                if "invalid" not in row:
                    if row["model"]!=observe["model"] or row["model"]!=train["rows"][m]["source"]["model"]:
                        raise ValueError("model drift")
                    starts={e["initial_sha256"] for e in observe["episodes"]}
                    if starts.intersection(e["initial_sha256"] for e in row["episodes"]):
                        raise ValueError("scene overlap")
                panel[arm][key]=row
    summary={}
    for arm,rows in panel.items():
        summary[arm]={}
        for m in MODELS:
            result=summarize({k:v for k,v in rows.items() if k.startswith(m+"-")},
                             panel["source"],panel["padding"])
            summary[arm][m]=result
            print(arm,m,result)
    for suite,_ in NEW:
        compare(*(panel["source"][m+"-"+suite]["episodes"] for m in MODELS))
    driver=D/"executed_transfer.py"
    save(D/"report.json",dict(freeze=freeze,freeze_sha256=sha(D/"freeze.json"),
        fit=read(D/"fit.json"),plan=read(D/"plan.json"),diagnosis=read(D/"diagnosis.json"),
        script=sha(Path(__file__)),transfer=sha(driver if driver.exists() else ROOT/"scripts/rewrite_transfer.py"),
        training=train,summary=summary,programs=calls,prompts=prompts,observed=observed,panel=panel))
    (D/"stop").touch()


if __name__=="__main__":
    main()
