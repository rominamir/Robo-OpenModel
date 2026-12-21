"""Compile and score restricted robot-layer operations using ALTER practice inputs only."""
import sys
import json
import io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import recursive_robot as rr

GROUPS = ('attention', 'feedforward', 'time')
OPERATIONS = ('keep', 'remove', 'balance', 'spatial', 'preserve')
CONTROL = {k: 'balance' for k in GROUPS}
# Equal-cost prior and new-task fit. Two alternatives change the practice distribution or penalty.
SOLVES = {'balance': (1., 0.), 'spatial': (1., .75), 'preserve': (.25, 0.)}


def validate(program):
    if type(program) is not dict or set(program) != set(GROUPS) or any(
            type(v) is not str or v not in OPERATIONS for v in program.values()):
        raise ValueError('Expected one allowed operation per editable group')


def response(x, b, moment):
    # E ||B X u||^2 via rank-sized matrices, no sampled outcomes.
    return float(np.sum((b.T @ b) * (x @ moment @ x.T)))


def run(output, program=None):
    if program is not None:
        validate(program)
    if output.exists():
        raise FileExistsError(output)
    sys.path.insert(0, str(rr.ROOT / 'external/ALTER'))
    from wsp_cl.lora import load_adapter, save_adapter
    for name, pin in rr.SOURCE_PINS.items():
        rr.checked(rr.SOURCE / name, pin)
    _, factors = load_adapter(rr.SOURCE)
    meta = {key: json.loads(rr.checked(rr.MOMENTS / key / 'meta.json', pin))['modules']
            for key, pin in rr.PINS.items()}
    if len(factors) != 130:
        raise ValueError('unexpected architecture')

    def process(name):
        a, b, scale = factors[name]
        if scale != 1:
            raise ValueError(name)
        group = rr.group(name)
        if group == 'fixed':
            return (a, b) if program else {}
        moments = []
        for role, index in meta.items():
            raw = rr.checked(rr.MOMENTS / role / (name + '.npz'), index[name]['sha256'])
            with np.load(io.BytesIO(raw), allow_pickle=False) as f:
                moments.append(f['second'])
        def apply(op):
            if op == 'keep':
                return a
            if op == 'remove':
                return np.zeros_like(a)
            guard, tier = SOLVES[op]
            return rr.solve(a, *moments, dict(guard=guard, tier_a=tier, ridge=.01)).astype('float32')
        if program:
            return apply(program[group]), b
        a, b = a.astype('float64'), b.astype('float64')
        denom = [response(a, b, m) for m in moments]
        if min(denom) <= 0:
            raise ValueError('zero reference response')
        result = {}
        for op in OPERATIONS:
            x = apply(op)
            result[op] = [response(x-a if i == 0 else x, b, m)/denom[i] for i, m in enumerate(moments)]
        return result

    with ThreadPoolExecutor(6) as pool:
        results = dict(zip(factors, pool.map(process, factors), strict=True))
    if program:
        save_adapter(results, output, rr.SOURCE, dict(operator='practice_operators', params=program,
                     moment_manifest_sha256=rr.PINS, source_sha256=rr.SOURCE_PINS,
                     compiler_sha256=rr.hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        _, stored = load_adapter(output)
        for key, (a, b) in results.items():
            x, y, scale = stored[key]
            if scale != 1 or not np.array_equal(x, a) or not np.array_equal(y, b):
                raise ValueError(key)
    else:
        summary = {k: {op: np.median([row[op] for n, row in results.items() if rr.group(n)==k],
                                     axis=0).round(5).tolist() for op in OPERATIONS} for k in GROUPS}
        with output.open('x') as f:
            json.dump(summary, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    run(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv)>2 else None)
