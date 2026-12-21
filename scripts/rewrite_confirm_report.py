"""Read-only pairing and provenance audit for the second frozen panel."""
from pathlib import Path
from unittest.mock import patch
import rewrite_report as audit
from rewrite_confirm import B,D,FRESH,validate,ARMS,MODELS,CONTROL,prefix,question,sha,read,save
from rewrite_cases import ROOT,SPLITS
from libpatch_review import compare


def main():
    freeze=validate()
    demo=prefix()
    calls={}
    observed={}
    rows={k:{} for k in ("source","padding",*ARMS)}
    with patch.multiple(audit,D=B,NEW=FRESH):
        for m in MODELS:
            for suite,_ in FRESH:
                key=m+"-"+suite
                obs=observed[key]=audit.load_rows(m,"observe","source",None,suite)
                text=question(obs,m)
                codes=dict(source=None,padding=CONTROL)
                for arm in ARMS:
                    stem=B/m/f"{arm}-{suite}"
                    if read(stem.with_suffix(".prompt.json"))!=(demo if arm=="context" else "")+text:
                        raise ValueError("prompt identity")
                    call=read(stem.with_suffix(".call.json"))
                    if arm=="edited" and call["freeze"]!=sha(B/"freeze.json"):
                        raise ValueError("editor identity")
                    call["prompt_sha256"]=sha(stem.with_suffix(".prompt.json"))
                    calls.setdefault(arm,{})[key]=call
                    codes[arm]=call["program"]
                for arm,code in codes.items():
                    if not code and arm in ARMS:
                        rows[arm][key]=dict(invalid="no submission")
                        continue
                    r=audit.load_rows(m,"score",arm,code,suite)
                    if "invalid" not in r:
                        if r["model"]!=obs["model"]:
                            raise ValueError("robot identity")
                        if {e["initial_sha256"] for e in obs["episodes"]}.intersection(
                                e["initial_sha256"] for e in r["episodes"]):
                            raise ValueError("overlapping states")
                    rows[arm][key]=r
    for suite,_ in FRESH:
        compare(*(rows["source"][m+"-"+suite]["episodes"] for m in MODELS))
    summary={}
    for arm,group in rows.items():
        summary[arm]={}
        for m in MODELS:
            part={k:v for k,v in group.items() if k.startswith(m+"-")}
            r=audit.summarize(part,rows["source"],rows["padding"])
            summary[arm][m]=r
            print(arm,m,r)
    save(B/"report.json",dict(freeze=freeze,freeze_sha256=sha(B/"freeze.json"),
        parent=read(D/"freeze.json"),fit=read(B/"readout.json"),plan=read(B/"plan.json"),
        scripts={k:sha(ROOT/f"scripts/{k}.py") for k in
                 ("rewrite_confirm_report","rewrite_confirm","rewrite_readout","rewrite_report")},
        summary=summary,programs=calls,observed=observed,panel=rows))
    (B/"stop").touch()


if __name__=="__main__":
    main()
