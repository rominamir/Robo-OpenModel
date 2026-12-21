"""Typed numerical programs over the six tensors of the Lift actor."""
import json
import re
from math import isfinite
import numpy as np

ACCESS = re.compile(r'(W[012]|b[012])(?:\[(:|[0-9]{1,3})(?:,(:|[0-9]{1,3}))?\])?')


def select(weights, name):
    if type(name) is not str or not (match := ACCESS.fullmatch(name)):
        raise ValueError('tensor selector')
    key, first, second = match.groups()
    arr = weights[key]
    if first is None:
        return arr
    indices = [x for x in (first,second) if x is not None]
    if len(indices)!=arr.ndim:
        raise ValueError('rank')
    slices = []
    for dim,x in zip(arr.shape,indices):
        if x==':':
            slices.append(slice(None))
        elif int(x)<dim:
            slices.append(slice(int(x),int(x)+1))
        else:
            raise ValueError('index')
    return arr[tuple(slices)].squeeze()


def inspect(weights, reads):
    if type(reads) is not list or not 1<=len(reads)<=4:
        raise ValueError('read count')
    data = {}
    for name in reads:
        values = select(weights,name)
        if values.size>256:
            raise ValueError('request an individual row or column')
        data[name] = values.astype(float).round(6).tolist()
    return data


def metrics(original, out):
    delta = np.concatenate([(out[k].astype(float)-a).ravel() for k,a in original.items()])
    if not np.isfinite(delta).all() or np.linalg.norm(delta)>20 or abs(delta).max()>2:
        raise ValueError('displacement')
    return dict(l2=float(np.linalg.norm(delta)),changed=int(np.count_nonzero(delta)),
                max_abs=float(abs(delta).max()))


def compile_patch(weights, program):
    if type(program) is not list or len(program)>12:
        raise ValueError('instruction count')
    out = {k:v.copy() for k,v in weights.items()}
    for op in program:
        if type(op) is not list or len(op) not in (3,4):
            raise ValueError('instruction')
        kind, name, *args = op
        a = args[-1]
        if type(a) not in (int,float) or not -10<=a<=10 or not isfinite(a):
            raise ValueError('coefficient')
        dest = select(out,name)
        if kind=='axpy' and len(args)==2:
            src = select(out,args[0])
            if dest.shape!=src.shape:
                raise ValueError('shape')
            value = dest.astype(float)+a*src.astype(float)
        elif len(args)==1 and kind in ('add','set','scale'):
            value = {'add':dest.astype(float)+a,'set':a,'scale':dest.astype(float)*a}[kind]
        else:
            raise ValueError('operation')
        if not np.isfinite(value).all() or np.max(np.abs(value))>4:
            raise ValueError('value bound')
        dest[...] = value
    return out,metrics(weights,out)


def parse(raw, reading):
    if len(raw)>8000:
        return None
    try:
        obj = json.loads(raw)
        json.dumps(obj,allow_nan=False)
        if type(obj) is list and len(raw)<=8000:
            return obj
    except (ValueError,RecursionError):
        pass
    return None


def randomize(weights, edited, seed):
    rng = np.random.default_rng(seed)
    result = {}
    for k,v in weights.items():
        diff = (edited[k].astype(float)-v).ravel()
        perturb = rng.permutation(diff)*rng.choice([-1.,1.],len(diff))
        result[k] = (v+perturb.reshape(v.shape)).astype(v.dtype)
    return result,metrics(weights,result)
