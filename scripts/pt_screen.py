"""Run the development-only screen on fresh paired Lift seeds."""
import argparse
from pathlib import Path
from unittest.mock import patch
import pt_sim as pt

base_design = pt.design


def seeds(case,split):
    if split!='test' or case not in ('d1','d2','d3','d4'):
        raise ValueError('development screen only')
    start = 5500+20*list(pt.CASES).index(case)
    return list(range(start,start+6))


def design(d):
    spec = base_design(d)
    spec['files']['pt_screen.py'] = pt.sha(__file__)
    spec['role'] = 'screen'
    return spec


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('name',choices=['screen'])
    parser.add_argument('--audit',action='store_true')
    with patch.multiple(pt,seeds=seeds,design=design):
        pt.main(**vars(parser.parse_args()))
