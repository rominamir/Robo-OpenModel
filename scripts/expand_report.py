"""Rebuild the expanded panel from matched simulation receipts."""
from hashlib import sha256
from math import comb
from expand_edit import prompts,paths,prefix
from expand_jobs import (D,ROOT,FREEZE,ARMS,MODELS,CONTROL,TASKS,cases,key,
                         collect,read,sha,save)
from rewrite_io import examples,check_training
from libpatch_review import compare


def audit(obs,row,code):
    if "invalid" in row:
        return
    if row["model"]!=obs["model"]:
        raise ValueError("robot identity")
    if code is not None:
        if row["patch"]["code_sha256"]!=sha256(code.encode()).hexdigest():
            raise ValueError("executed code mismatch")
    elif row["patch"]:
        raise ValueError("unexpected patch")
    if {e["initial_sha256"] for e in obs["episodes"]}.intersection(
            e["initial_sha256"] for e in row["episodes"]):
        raise ValueError("overlapping starts")


def paired(panel,arm,ref,subset):
    gains=losses=matches=success=total=valid=0
    jitter=0.
    delta={}
    for c in subset:
        k=key(*c)
        a,b=panel[ref][k],panel[arm][k]
        if "invalid" in a or "invalid" in b:
            continue
        x,y=a["episodes"],b["episodes"]
        dif=compare(x,y)
        gains+=dif["gained"]
        losses+=dif["lost"]
        task=key(*c).split("-",1)[1]
        delta[task]=delta.get(task,0)+dif["gained"]-dif["lost"]
        matches+=sum(i["actions_sha256"]==j["actions_sha256"] for i,j in zip(x,y,strict=True))
        success+=sum(e["success"] for e in y)
        jitter+=sum(e["jitter"] for e in y)
        valid+=1
        total+=len(y)
    wins=sum(d>0 for d in delta.values())
    lost=sum(d<0 for d in delta.values())
    n=wins+lost
    p=min(1,2*sum(comb(n,i) for i in range(min(wins,lost)+1))/2**n) if n else None
    return dict(valid_pairs=valid,total=total,successes=success,reference_successes=success-gains+losses,
                gained=gains,lost=losses,action_matches=matches,jitter=jitter/total if total else None,
                task_delta=delta,task_sign_p=p)


def main():
    obs,normal,swap=prompts()
    demo=prefix()
    training={p for _,p in examples(check_training())}
    calls={arm:{} for arm in (*ARMS,"swap")}
    panel={arm:{} for arm in ("source","padding",*ARMS)}
    for c in cases():
        k=key(*c)
        codes=dict(source=None,padding=CONTROL)
        for arm in calls:
            text,path=paths(c,arm)
            expected=swap[c] if arm=="swap" else (demo if arm=="context" else "")+normal[c]
            if read(text)!=expected:
                raise ValueError("prompt drift")
            record=read(path)
            if arm=="astra":
                if record["model"]!="gpt-6.3-astra":
                    raise ValueError("Astra identity")
            elif record["freeze"]!=(FREEZE if arm in ("edited","swap") else None) or record["limit"]!=160:
                raise ValueError("Qwen identity")
            calls[arm][k]=dict(record,prompt_sha256=sha(text),call_sha256=sha(path),
                               repeats_example=record["program"] in training)
            if arm!="swap":
                codes[arm]=record["program"]
        for arm,code in codes.items():
            row=(dict(invalid="no submission") if arm in ARMS and not code
                 else collect(c,"score",arm,code))
            audit(obs[c],row,code)
            panel[arm][k]=row
    observed={key(*c):v for c,v in obs.items()}
    for suite,task in TASKS:
        for group in (observed,panel["source"]):
            compare(*(group[key(m,suite,task)]["episodes"] for m in MODELS))
    subsets={"all":list(cases())}
    subsets.update({m:[c for c in cases() if c[0]==m] for m in MODELS})
    for s,t in TASKS:
        subsets[s]=[c for c in cases() if c[1]==s]
        subsets[f"{s}-{t}"]=[c for c in cases() if c[1:]==(s,t)]
    summary={label:{a:paired(panel,a,"source",cs) for a in panel} for label,cs in subsets.items()}
    contrasts={a:paired(panel,"edited",a,cases()) for a in ("padding","context","astra")}
    changes=[k for k,v in calls["edited"].items() if v["program"]!=calls["swap"][k]["program"]]
    print(summary["all"],contrasts,changes)
    save(D/"report.json",dict(plan=read(D/"plan.json"),plan_sha256=sha(D/"plan.json"),
        scripts={s:sha(ROOT/f"scripts/{s}.py") for s in ("expand_edit","expand_report","libpatch_review")},
        programs=calls,observed=observed,panel=panel,summary=summary,edited_vs=contrasts,
        changed_after_swap=changes))
    (D/"stop").touch()


if __name__=="__main__":
    main()
