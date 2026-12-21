"""New paired scenes for the plain-text read diagnostic."""
import sys
from pathlib import Path
import al_sim as sim

original = sim.seeds


def seeds(case,split):
    return [s+800 for s in original(case,split)]


if __name__=='__main__':
    sim.seeds = seeds
    d = Path(sys.argv[1])
    if len(sys.argv)==2:
        sim.execute(d)
    elif sys.argv[2:]!=['--audit']:
        raise ValueError('arguments')
    if sim.audit(d)!=sim.load(d/'report.json'):
        raise ValueError('replay')
