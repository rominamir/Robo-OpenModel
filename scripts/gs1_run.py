"""Frozen ALTER gs1 exploratory transfer commands. See docs/gs1-transfer.md."""
from pathlib import Path
import os
import sys
import subprocess
import json
import hashlib
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/alter'
STAGE = DATA / 'gs1'
PROBES = STAGE / 'moment-probes'
S = STAGE / 'runtime/adapters/gs1/lora_s1000'
PLAN = STAGE / 'release/plans/t2gs1_practice.json'
IDS = ['libero_goal_swap_wide_dev:1:1150:0','libero_goal_swap_wide_dev:1:1153:0',
       'libero_goal:1:0:0','libero_goal:1:1:0','libero_object:0:0:0','libero_object:1:0:0']
SAMPLES = {'newtask':288, 'guard_practice':1944, 'guard_practice_a':208}
INPUTS = '4e52610b5d13a75be4275add487c287151d609e6bad7938eea903c112f08040f'
PROMPT = """One practice-only robot weight edit. A pi0.5 LIBERO policy learned a position swap for putting the bowl on the stove. LoRA S learned this swap but may interfere with old tasks. Maximize success on the swap while retaining goal tier a and other anchor skills. A trusted solver fits each module update to mimic S on new-task features (288 demo frames), suppress its response on prior features (1944 practice frames), and stay close to S by ridge regularization. Input moments normalized to mean eigenvalue 1. Choose guard as strength of suppression (0 disables), tier_a as fraction of that penalty allocated specifically to goal tier a (208 frames) vs all prior practice, and ridge as penalty on departing from S (higher retains S). After the solve, attention, feedforward, time multiply those module updates (0 removes, 1 retains the solved update). Action projections stay at S. Return only a JSON object with exactly six numeric fields attention, feedforward, time, guard, tier_a in [0,1], and ridge in [0.001,1]. No tools."""


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def moment_pins():
    pins = {}
    manifest = json.loads((PROBES/'manifest.json').read_text())
    for role, count in SAMPLES.items():
        path = PROBES/'acts'/role/'meta.json'
        m = json.loads(path.read_text())
        key = 'newtask' if role == 'newtask' else 'guard'
        if (m['role'] != role or m['probe_fingerprint'] != manifest[key]['sha256']
            or m['samples'] != count or len(m['modules']) != 130 or not m['reference_checked']
            or m['policy']['adapter'] is not None or Path(m['policy']['base']) != DATA/'base'
            or m['split'] != ('newtask' if key == 'newtask' else 'practice')
            or (role == 'guard_practice_a' and m['tasks'] != ['libero_goal:1'])):
            raise ValueError(role)
        for name, info in m['modules'].items():
            if sha(path.parent/(name+'.npz')) != info['sha256']:
                raise ValueError(name)
        pins[role] = sha(path)
    return pins


def moments(gpu):
    subprocess.run([sys.executable,'scripts/gs1_check.py'],cwd=ROOT,check=True)
    shutil.copytree(STAGE/'release/probes/gs1', PROBES)
    repo = ROOT/'external/ALTER'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(repo),
               WSP_ARTIFACTS=str(STAGE/'runtime'), WSP_BASE_POLICY=str(DATA/'base'),
               WSP_DATA_ROOT=str(DATA), WSP_S_ADAPTER=str(S), WSP_PROBES=str(PROBES),
               HF_HUB_CACHE=str(DATA/'tokenizer-cache'), HF_HUB_OFFLINE='1',
               OPENBLAS_NUM_THREADS='8', OMP_NUM_THREADS='8', PYTHONUNBUFFERED='1')
    cmd = [sys.executable, 'scripts/moments/record_task2_acts.py','--probes',str(PROBES)]
    subprocess.run(cmd,cwd=repo,env=env,check=True)
    receipt = dict(pins=moment_pins(), inputs=INPUTS, driver=sha(Path(__file__)), gpu=gpu,
                   command=cmd, episodes=0, base=sha(DATA/'base/model.safetensors'))
    with (STAGE/'moment-pins.json').open('x') as f:
        json.dump(receipt, f, indent=2)


def compile_robot(dest, program, inputs):
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    import recursive_robot as robot
    record = json.loads((STAGE/'moment-pins.json').read_text())
    if record['inputs'] != INPUTS or set(record['pins']) != set(SAMPLES):
        raise ValueError('moment receipt')
    robot.SOURCE = S
    robot.SOURCE_PINS = {k:inputs['localized']['adapters/gs1/lora_s1000/'+k] for k in robot.SOURCE_PINS}
    robot.MOMENTS = PROBES/'acts'
    robot.PINS = {role:record['pins'][role] for role in SAMPLES}
    obj = json.loads(Path(program).read_text())
    robot.compile_adapter(Path(dest).resolve(), obj.get('program', obj))


def main(command, *args):
    if sha(STAGE/'inputs.json') != INPUTS:
        raise ValueError('inputs changed')
    inputs = json.loads((STAGE/'inputs.json').read_text())
    if sha(PLAN) != next(r['sha256'] for r in inputs['files'] if ROOT/r['path'] == PLAN):
        raise ValueError('plan changed')
    if command == 'moments':
        moments(*args)
    elif command == 'compile':
        compile_robot(*args,inputs)
    elif command == 'rollout':
        output, arm, *adapter = args
        if adapter == ['S']:
            adapter = [str(S)]
        subprocess.run([sys.executable,ROOT/'scripts/gs1_rollout.py','--output',output,'--arm',arm,
                        *(['--adapter',*adapter] if adapter else [])],check=True)
    elif command == 'audit':
        subprocess.run([sys.executable,ROOT/'scripts/gs1_audit.py',*args],check=True)
    elif command in ('astra','qwen'):
        import recursive_inference as inference
        inference.PROMPT = PROMPT
        if command == 'astra':
            inference.astra(PROMPT,Path(args[0]),False)
        else:
            path,digest,out = args
            inference.generate(Path(path),digest,PROMPT,Path(out))
    else:
        raise ValueError(command)


if __name__ == '__main__':
    main(*sys.argv[1:])
