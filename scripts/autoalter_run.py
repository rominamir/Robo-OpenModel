"""Two-tier ALTER runner, preserving original inference and simulator sources."""
import sys,subprocess,json
from pathlib import Path
from unittest.mock import patch
import autoalter_sim as sim
import autoalter_audit as audit


def main(d,mode):
    if mode in ('dev','probe'):
        with patch.object(sim.audit,'main',audit.main):
            sim.main(d/mode,mode)
        return
    import autoalter as a
    if mode not in ('fresh','resume-dev-audit'):
        raise ValueError(mode)
    simpy=sim.ROOT/'.venv-sim/bin/python'
    pins={f.name:a.digest(f) for f in (Path(__file__),Path(audit.__file__))}
    for stage in ('dev','probe'):
        if stage=='dev' and mode=='resume-dev-audit':
            f=d/stage
            names=a.read(f/'plan.json')['adapters']
            subprocess.run([simpy,audit.__file__,f/'audit.json',*(f/k for k in names)],check=True)
        else:
            subprocess.run([sys.executable,a.__file__,d,stage],check=True)
            subprocess.run([simpy,__file__,d,stage],check=True)
        print(a.verify(d,stage),flush=True)
    if (a.design()!=a.read(d/'design.json') or
            any(a.digest(Path(__file__).parent/k)!=v for k,v in pins.items())):
        raise ValueError('drift')
    a.save(d/'summary.json',dict(design=a.design(),audit_runner=pins,mode=mode,panels={
        s:dict(rows=a.verify(d,s),plan=a.read(d/s/'plan.json'),
               audit=a.digest(d/s/'audit.json')) for s in ('dev','probe')}))


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),sys.argv[2])
