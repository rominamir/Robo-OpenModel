"""Publish compact auditable per-scene GS1 evidence with paired differences."""
import sys
from pathlib import Path
import subprocess
from math import comb
from gs1_transfer import D, ROOT, ARMS, TIERS, read, save, sha, collect, outcomes


def compare(rows, ref):
    if rows.keys() != ref.keys():
        raise ValueError("scene mismatch")
    delta = [r["strict"]-ref[e]["strict"] for e,r in rows.items()]
    w, l = delta.count(1), delta.count(-1)
    # Unadjusted two-sided exact McNemar conditional on discordant pairs.
    p = min(1, 2*sum(comb(w+l, k) for k in range(min(w,l)+1))/2**(w+l))
    return dict(wins=w, losses=l, ties=delta.count(0), exact_p=p)


def main():
    policies = read(D/"policies.json")
    unique = policies["unique"]
    probe = collect("probe", {v:k for k,v in unique.items()})
    inputs = read(D/"prompt.json")
    calls = {k:read(D/(k+".json")) for k in ARMS}
    summary = {}
    for k, digest in policies["hashes"].items():
        rows = probe["arms"][unique[digest]]
        scores = list(map(sum, outcomes(rows)))
        summary[k] = dict(policy=unique[digest], strict=dict(zip(TIERS,scores)), total=sum(scores),
            raw=sum(r["raw"] for r in rows["results"].values()),
            paired={ref:compare(rows["results"],probe["arms"][unique[policies["hashes"][ref]]]["results"])
                    for ref in ("source","base","astra") if ref in policies["hashes"]})
    for section in (inputs["dev"],probe):
        for item in section["arms"].values():
            del item["source"]
    paths = ["gs1_"+n for n in ("blocks","transfer","report","local_sim","run","audit","rollout")]
    paths.extend(["lift_editor","recursive_inference","alter_editor_pilot"])
    report = dict(design=read(D/"design.json"), calls=calls, policies=policies,
        scripts={n:sha(ROOT/"scripts"/(n+".py")) for n in paths},
        upstream=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT/"external/ALTER",text=True).strip(),
        summary=summary, probe=probe, **inputs)
    save(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"docs/gs1-blocks.json",report)
    for arm,row in summary.items():
        print(arm,row)


if __name__ == "__main__":
    main()
