"""Paired GS1 practice runs on disjoint scenes with one warmed pi0.5 per GPU worker."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import gs1_audit
import gs1_rollout as driver
import gs1_run
from gs1_run import IDS as old, PLAN


def panel(stage):
    """Use the first noise seed for each fresh scene in upstream practice order."""
    episodes = json.loads(PLAN.read_text())['episodes']
    seen = {eid.rsplit(':', 1)[0] for eid in old}
    tiers = {t: [] for t in ('new', 'a', 'anchor')}
    for ep in episodes:
        eid = ep['episode_id']
        scene = eid.rsplit(':', 1)[0]
        if scene not in seen:
            tiers[ep['tier']].append(eid)
            seen.add(scene)
    if any(len(v) < 8 for v in tiers.values()):
        raise ValueError('Insufficient fresh GS1 scenes')
    subset = {'dev': slice(2), 'probe': slice(2, 8)}[stage]
    return [eid for tier in tiers.values() for eid in tier[subset]]


def warm_loader(original):
    import torch
    from safetensors.torch import load_file
    cache = []

    def policy(base, adapter, **kw):
        cfg = json.loads((Path(adapter) / 'adapter_config.json').read_text())
        if not cache:
            cache.extend([original(base, adapter, **kw), cfg, base])
        p = cache[0]
        if cfg != cache[1] or base != cache[2]:
            raise ValueError('PEFT configuration or base drift')
        named = {k.replace('.default.weight', '.weight'): w
                 for k, w in p.policy.named_parameters() if '.lora_' in k}
        state = load_file(str(Path(adapter) / 'adapter_model.safetensors'))
        if set(named) != set(state) or len(state) != 260:
            raise ValueError('Incomplete GS1 PEFT factors')
        with torch.no_grad():
            for k, w in named.items():
                w.copy_(state[k])
                if not torch.equal(w.cpu(), state[k]):
                    raise ValueError(f'PEFT reload mismatch for {k}')
        return p

    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('gpu', type=int)
    parser.add_argument('stage', choices=['dev', 'probe'])
    parser.add_argument('arms', nargs='+')
    args = parser.parse_args()
    ids = panel(args.stage)
    gpu = str(args.gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu,
                      OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='8',
                      LIBERO_CONFIG_PATH=str(driver.SIM / 'libero/config'),
                      WSP_DATA_ROOT=str(driver.SIM), WSP_BASE_POLICY=str(driver.BASE),
                      WSP_ARTIFACTS=str(driver.RELEASE), HF_HUB_OFFLINE='1',
                      HF_HUB_CACHE=str(driver.DATA / 'tokenizer-cache'),
                      MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
    from wsp_eval import evalrun as ev
    arms = {}
    for spec in args.arms:
        name, path = spec.split('=', 1)
        ev.check_name(name)
        if name in arms or not Path(path).is_absolute() or not Path(path).is_dir():
            raise ValueError(spec)
        arms[name] = path

    update = os.environ.update

    def select(*a, **kw):
        if 'CUDA_VISIBLE_DEVICES' in kw:
            kw.update(CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu)
        update(*a, **kw)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (patch.object(ev, 'make_policy', warm_loader(ev.make_policy)),
          patch.object(os.environ, 'update', select),
          patch.object(driver, 'IDS', ids), patch.object(gs1_run, 'IDS', ids)):
        for name, path in arms.items():
            argv = ['worker', '--output', str(out / name), '--arm', name, '--adapter', path]
            with patch.object(sys, 'argv', argv):
                driver.main()
        argv = ['audit', str(out / 'audit.json'), *(str(out / n) for n in arms)]
        with patch.object(sys, 'argv', argv):
            gs1_audit.main()


if __name__ == '__main__':
    main()
