"""Independent Lift perception-shift replication using a behavior-cloned OSC actor."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MUJOCO_GL="egl", CUDA_VISIBLE_DEVICES="")
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHIFT = np.array([.034, -.021, 0.])
SIGMA = .001
HORIZON = 100
SPLITS = dict(demos=(100, 48), practice=(200, 20), test=(300, 32))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def forward(p, x):
    for layer in range(3):
        x = p[f"W{layer}"] @ x + p[f"b{layer}"]
        if layer < 2:
            x = np.tanh(x)
    return np.clip(x, -1, 1)


def run_episode(args):
    import robosuite as suite
    seed, shifted, actor = args
    np.random.seed(seed)
    noise = np.random.default_rng(seed + 5000)
    env = suite.make("Lift", robots="Panda", has_renderer=False, has_offscreen_renderer=False,
                     use_camera_obs=False, horizon=HORIZON, reward_shaping=True, hard_reset=False,
                     seed=seed)
    try:
        obs = env.reset()
        initial = env.sim.get_state().flatten()
        xs, actions, z = [], [], []
        for t in range(HORIZON):
            d = obs['cube_pos'] - obs['robot0_eef_pos']
            if shifted:
                d = d + SHIFT + noise.normal(0., SIGMA, size=3)
            x = np.r_[d / .05, float(t >= 40), float(t >= 60)]
            if actor is None:
                move = x[:3] if t < 60 else [0., 0., .4]
                action = np.clip(np.r_[move, 0., 0., 0., 1 if t >= 40 else -1], -1, 1)
            else:
                action = forward(actor, x)
            xs.append(x)
            actions.append(action.copy())
            obs, _, _, _ = env.step(action)
            z.append(float(obs["cube_pos"][2]))
        return initial, xs, actions, z
    finally:
        env.close()


def rollout(out, split, shifted, label, path=None):
    start, n = SPLITS[split]
    seeds = np.arange(start, start + n).tolist()
    actor = dict(np.load(path, allow_pickle=False)) if path else None
    name = f"{split}_{label}_{'shift' if shifted else 'source'}"
    with ProcessPoolExecutor(8) as pool:
        episodes = list(pool.map(run_episode, [(s, shifted, actor) for s in seeds]))
    initial, x, actions, z = map(np.asarray, zip(*episodes))
    success = z[:, -1] > .84
    dest = out / (name + ".npz")
    with dest.open("xb") as f:
        np.savez(f, initial=initial, x=x, actions=actions, z=z, success=success, seeds=seeds)
    row = dict(actor=sha(path) if path else None, data=sha(dest), successes=int(success.sum()), n=n,
               code=sha(__file__), initial=hashlib.sha256(initial.tobytes()).hexdigest())
    with (out / (name + ".json")).open("x") as f:
        json.dump(row, f, indent=2)
    print(name, row, flush=True)
    return row


def train(out):
    import torch
    torch.manual_seed(11)
    torch.set_num_threads(4)
    data = np.load(out/'demos_expert_source.npz')
    x, y = [torch.tensor(data[k], dtype=torch.float32).flatten(0, 1) for k in ('x','actions')]
    model = torch.nn.Sequential(torch.nn.Linear(5,256),torch.nn.Tanh(),torch.nn.Linear(256,256),
                                torch.nn.Tanh(),torch.nn.Linear(256,7))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    for epoch in range(60):
        for idx in torch.randperm(len(x)).split(256):
            loss = (model(x[idx])-y[idx]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    values = {f'{prefix}{i}':getattr(model[2*i],attr).detach().numpy()
              for i in range(3) for prefix,attr in [('W','weight'),('b','bias')]}
    with (out/'original.npz').open('xb') as f:
        np.savez(f, **values)


if __name__ == '__main__':
    mode, work, *labels = sys.argv[1:]
    dest = Path(work)
    if mode == 'demos':
        dest.mkdir(exist_ok=False)
        rollout(dest, mode, False, 'expert')
    elif mode == 'train':
        train(dest)
    elif mode in ('practice', 'test'):
        for label in labels:
            for shifted in (False, True):
                rollout(dest, mode, shifted, label, dest/(label+'.npz'))
    else:
        raise ValueError(mode)
