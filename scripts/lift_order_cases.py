"""New within-family stress test, disjoint from the three prior panels."""
import sys
from pathlib import Path
import lift_cases as lc
import lift_cases_eval as ev

VALUES={'s1':[37,-24,1],'s2':[-37,24,-1],'s3':[12,39,3],'s4':[-12,-39,-3]}


def seeds(case,test=False):
    first=1000+16*list(VALUES).index(case)+8*int(test)
    return list(range(first,first+8))


if __name__=='__main__':
    lc.SHIFTS=VALUES
    lc.seeds=ev.seeds=seeds
    d=Path(sys.argv[1])
    if sys.argv[2]=='prepare':
        lc.prepare(d)
    elif sys.argv[2]=='evaluate':
        ev.evaluate(d,d/'actions.json',d/'simulation','transfer')
    else:
        raise ValueError('stage')
