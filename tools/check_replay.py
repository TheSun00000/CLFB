#!/usr/bin/env python3
"""Decisive action-alignment check for cheetah (2026-12-16): its observation is the full state except root x, which does not affect the
dynamics. Set the physics to obs[t], step with action[t] or action[t+1], compare with obs[t+1]. Usage (cluster): python tools/check_replay.py"""
import numpy as np
from dm_control import suite

D = '../fre_experiments/datasets/'
ds = np.load(D + 'cheetah_rnd.npy', allow_pickle=True).item()
obs = np.asarray(ds['observations']).reshape(-1, 1000, 17)
act = np.asarray(ds['actions']).reshape(-1, 1000, 6)
env = suite.load('cheetah', 'run')
rng = np.random.default_rng(0)
err = {0: [], 1: [], 'none': []}
for _ in range(200):
    n, t = rng.integers(obs.shape[0]), rng.integers(1, 998)
    for lag in (0, 1, 'none'):
        env.reset()
        with env.physics.reset_context():
            env.physics.data.qpos[0] = 0.0
            env.physics.data.qpos[1:] = obs[n, t, :8]
            env.physics.data.qvel[:] = obs[n, t, 8:]
        a = np.zeros(6) if lag == 'none' else act[n, t + lag]
        ts = env.step(a)
        pred = np.concatenate([ts.observation['position'], ts.observation['velocity']])
        err[lag].append(np.abs(pred - obs[n, t + 1]).max())
for k, v in err.items():
    v = np.array(v)
    print(f'step with action[t{"+" + str(k) if k == 1 else ""}]' if k != 'none' else 'step with zero action', f': max|pred - obs[t+1]| median {np.median(v):.3g}, '
          f'fraction < 1e-3: {np.mean(v < 1e-3):.2f}')
