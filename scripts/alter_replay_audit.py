"""Compare released and reconstructed LoRA responses to fixed base-policy inputs."""
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from alter_moments import ADAPTERS, ACTS, sha, ROLES

def audit(run):
    ref=ADAPTERS/'edits/agent/session_s0.5/adapter_model.safetensors'
    first=run/'adapter/adapter_model.safetensors'
    pinned=run/'replay-pinned/adapter_model.safetensors'
    x,y,z=map(lambda f:load_file(str(f)),(ref,first,pinned))
    if x.keys()!=y.keys() or y.keys()!=z.keys():
        raise ValueError('Adapter keys differ')
    totals={r:np.zeros(3) for r in ['identity',*ROLES]}
    flips=nonzero=0
    largest=0.
    for k in sorted(x):
        if 'lora_A' not in k: continue
        bk=k.replace('lora_A','lora_B')
        if not np.array_equal(x[bk],y[bk]) or not np.array_equal(y[bk],z[bk]):
            raise ValueError('B matrices differ')
        mod=k.removeprefix('base_model.model.').removesuffix('.lora_A.weight')
        a=x[k].astype(float)
        b=x[bk].astype(float)
        d=z[k].astype(float)-a
        largest=max(largest,float(np.abs(d).max()))
        flips+=int(np.count_nonzero((x[k]*z[k])<0))
        nonzero+=int(np.count_nonzero((x[k]!=0)&(z[k]!=0)))
        g=b.T@b
        for r,acc in totals.items():
            C=None if r=='identity' else np.load(ACTS/r/f'{mod}.npz')['second']
            def energy(t):return float(np.sum((g@t)*(t if C is None else t@C)))
            acc+=np.asarray([energy(a),energy(a+d),energy(d)])
    result={k:dict(reference_energy=a,rebuilt_energy=b,difference_energy=d,relative_rms_difference=float(np.sqrt(d/a))) for k,(a,b,d) in totals.items()}
    result.update(released_sha256=sha(ref),first_sha256=sha(first),pinned_sha256=sha(pinned),
                  first_vs_pinned_max_abs=max(float(np.max(np.abs(y[k]-z[k]))) for k in y),
                  sign_changes_A=flips,nonzero_pairs_A=nonzero,largest_change_A=largest,
                  equal_B=True,explanation='Sum per-module squared LoRA output energy on fixed v044 input moments. Identity uses unweighted Frobenius norm. Relative RMS sqrt(total difference energy / total reference energy). This measures local linear effects only.')
    print(json.dumps(result,indent=2))
    (run/'pinned-audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':
    import sys
    audit(Path(sys.argv[1]))
