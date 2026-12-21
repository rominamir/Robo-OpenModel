"""Independent placement checks and reports. No final scores enter selection."""
from pathlib import Path
from yellow_jobs import ARMS, D, PANELS, PADDING, QUEUE, submit, collect, read, save, sha


def paired(source,row):
    if "rejected" in row:
        return dict(rejected=row["rejected"])
    def signature(e):
        if e["success"] != (e["hold_steps"]>=30):
            raise ValueError("predicate")
        return [e[k] for k in ("seed","shadow","xy","image_sha256")]
    a,b = source["episodes"],row["episodes"]
    if list(map(signature,a))!=list(map(signature,b)):
        raise ValueError("different scenes")
    losses = sum(x["success"] and not y["success"] for x,y in zip(a,b))
    wins = sum(not x["success"] and y["success"] for x,y in zip(a,b))
    delta = row["jitter"]-source["jitter"]
    return dict(gained=wins,lost=losses,jitter_delta=delta,confirmed=wins>0 and losses==0 and delta<0)


def check():
    for name,digest in read(D/"design.json")["scripts"].items():
        if sha(Path(__file__).with_name(name+".py"))!=digest:
            raise ValueError(name)
    selected = {"source":[],"padding":[PADDING]}
    dev = {k:collect(submit("dev",k,c)) for k,c in selected.items()}
    calls = {}
    checked = {}
    for arm in ARMS:
        options = []
        for rnd in (1,2):
            name = arm+str(rnd)
            calls[name] = call = read(D/(name+".json"))
            if call["program"] is None:
                dev[name] = dict(rejected="Output format")
                continue
            row = collect(submit("dev",name,[call["program"]]))
            dev[name] = row
            if "rejected" not in row:
                paired(dev["source"],row)
                options.append((row["wins"],-row["jitter"],-rnd,name))
        if options:
            winner = max(options)[-1]
            checked[winner] = submit("check",winner,[calls[winner]["program"]])
    checks = {k:collect(submit("check",k,c)) for k,c in selected.items()}
    for name,paths in checked.items():
        checks[name] = collect(paths)
        if checks[name]["patches"]!=dev[name]["patches"]:
            raise ValueError("patch drift")
        decision = paired(checks["source"],checks[name])
        if decision["confirmed"] and paired(dev["source"],dev[name])["confirmed"]:
            selected[name] = [calls[name]["program"]]
    report = dict(design=read(D/"design.json"),editor=read(D/"editor.json"),
                  reviewer=sha(Path(__file__)),calls=calls,dev=dev,checks=checks,selected=selected,
                  prompts={name:sha(D/(name+".prompt.json")) for name in calls},
                  initial_prompt=read(D/"astra1.prompt.json"))
    if not (D/"lock.json").exists():
        save(D/"lock.json",report)
    if read(D/"lock.json")!=report:
        raise ValueError("selection changed")
    return report


def main():
    report = check()
    jobs = {k:submit("eval",k,c) for k,c in report["selected"].items()}
    report["eval"] = {k:collect(paths) for k,paths in jobs.items()}
    for stage in ("dev","checks","eval"):
        panel = report[stage]
        for name,row in panel.items():
            row["comparison"] = paired(panel["source"],row)
            if "rejected" not in row:
                if row["patches"]!=report["dev"][name]["patches"]:
                    raise ValueError("different patch")
                print(stage,name,row["wins"],round(row["jitter"],4),row["comparison"])
            else:
                print(stage,name,row["rejected"])
    save(D/"report.json",report)
    (QUEUE/"stop").touch()


if __name__=="__main__":
    main()
