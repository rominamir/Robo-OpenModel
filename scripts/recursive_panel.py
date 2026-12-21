"""Fixed ALTER practice development panel. No transfer outcomes."""
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[1]
IDS=['libero_spatial_swap_wide_dev:0:1155:0','libero_spatial_swap_wide_dev:0:1160:0',
     'libero_spatial:0:2:1','libero_spatial:0:5:0','libero_10:1:0:0','libero_10:3:0:0']
S=ROOT/'data/alter/runtime/adapters/ss0/lora_s1000'
def simulate(out,name,adapter):
    args=[ROOT/'.venv-sim/bin/python',ROOT/'scripts/alter_rollout.py','--output',out/name,'--arm',name]
    if adapter: args.extend(['--adapter',adapter])
    for episode in IDS: args.extend(['--episode-id',episode])
    with (out/(name+'.log')).open('x') as f:
        subprocess.run(args,cwd=ROOT,stdout=f,stderr=f,timeout=750,check=True)
if __name__=='__main__':
    import sys
    simulate(Path(sys.argv[1]),sys.argv[2],S if sys.argv[2]=='trained' else None)
