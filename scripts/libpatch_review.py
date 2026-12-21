"""Lock per-editor proposals from development results before reading test outcomes."""
from math import comb
from pathlib import Path
from libpatch_jobs import (MODELS, ARMS, CONTROL, TASKS, D, ROOT, submit, collect, save, read, sha)


def rank(rows):
    candidates = [(r["wins"],-r["jitter"],-i,name) for i,(name,r) in enumerate(rows.items())
                  if "invalid" not in r]
    return max(candidates)[-1] if candidates else None


def compare(source,other):
    def signature(e):
        return [e[k] for k in ("suite","task","index","seed","instruction","initial_sha256")]
    if ([signature(e) for e in source]!=[signature(e) for e in other] or
            len({e["initial_sha256"] for e in source})!=len(source)):
        raise ValueError("unmatched or duplicate scenes")
    diff=[int(b["success"])-int(a["success"]) for a,b in zip(source,other)]
    w,l=diff.count(1),diff.count(-1)
    p=min(1,2*sum(comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    return dict(gained=w,lost=l,unchanged=diff.count(0),p_exact=p)


def verify(source,row):
    if source["model"]!=row["model"]:
        raise ValueError("model drift")
    row["paired"]=compare(source["episodes"],row["episodes"])
    row["tasks"]={s:sum(e["success"] for e in row["episodes"] if e["suite"]=="libero_"+s)
                  for s,_ in TASKS}


def lock(m):
    dev={"source":collect(submit(m,"dev","source",None))}
    calls={}
    chosen={"source":None,"padding":CONTROL}
    for arm in ARMS:
        options={}
        for rnd in (1,2):
            name=arm+str(rnd)
            call=read(D/m/(name+".json"))
            call["prompt_sha256"]=sha(D/m/(name+".prompt.json"))
            calls[name]=call
            code=call["program"]
            row=collect(submit(m,"dev",name,code)) if code else dict(invalid="Output format")
            if "invalid" not in row:
                verify(dev["source"],row)
            options[name]=row
            dev[name]=row
        winner=rank(options)
        if winner:
            chosen[arm]=winner
    result=dict(development=dev,calls=calls,chosen=chosen,first_prompt=read(D/m/"astra1.prompt.json"))
    path=D/m/"selection.json"
    if not path.exists():
        save(path,result)
    if result!=read(path):
        raise ValueError("selection drift")
    return result


def run():
    plan=read(D/"plan.json")
    editor=read(D/"editor.json")
    for file,pin in {**plan["hashes"],**editor["scripts"]}.items():
        if sha(ROOT/f"scripts/{file}.py")!=pin:
            raise ValueError(file)
    selected={m:lock(m) for m in MODELS}
    jobs={}
    for m,group in selected.items():
        jobs[m]={}
        for arm,winner in group["chosen"].items():
            code=group["calls"][winner]["program"] if arm in ARMS else winner
            jobs[m][arm]=submit(m,"test",arm,code)
    for m,group in selected.items():
        test=group["test"]={name:collect(files) for name,files in jobs[m].items()}
        dev=group["development"]
        starts={e["initial_sha256"] for e in dev["source"]["episodes"]}
        if starts.intersection(e["initial_sha256"] for e in test["source"]["episodes"]):
            raise ValueError("leaked scene")
        for arm,row in test.items():
            verify(test["source"],row)
            if arm in ARMS and row["patch"]!=dev[group["chosen"][arm]]["patch"]:
                raise ValueError("mismatched tensor")
            if "astra" in test:
                row["against_astra"]=compare(test["astra"]["episodes"],row["episodes"])
            print(m,arm,row["wins"],row["tasks"],row["paired"],round(row["jitter"],5))
    for stage in ("development","test"):
        compare(*(selected[m][stage]["source"]["episodes"] for m in MODELS))
    save(D/"report.json",dict(plan=plan,editor=editor,review=sha(Path(__file__)),models=selected))
    (D/"stop").touch()


if __name__=="__main__":
    run()
