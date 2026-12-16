#!/usr/bin/env python3
"""Checks the state alignment of fb_onetask.load_dataset (2026-12-16): after the fix aux[i] must describe obs[i] in every env.
walker: aux height (col 2) = obs[14]; quadruped: aux torso velocity (cols 0:3) = obs[44:47]; cheetah: physics.speed() computed from obs[i]
(full state except root x) = aux[i, 0]. Also checks the quadruped action shift. Usage (cluster): python tools/check_loader.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from dm_control import suite
import fb_onetask as m

for env in ('walker', 'cheetah', 'quadruped'):
    obs, act, aux, T, S, A = m.load_dataset(env)
    o, x = obs.reshape(-1, T, S), aux.reshape(-1, T, aux.shape[-1])
    rng = np.random.default_rng(0)
    n = rng.choice(o.shape[0], 200, replace=False)
    if env == 'walker':
        d = np.abs(x[n, 1:, 2] - o[n, 1:, 14]).max()
        print(f'walker: max |aux height - obs height| (t >= 1) = {d:.3g}')
    elif env == 'quadruped':
        d = np.abs(x[n, :, 0:3] - o[n, :, 44:47]).max()
        a = act.reshape(-1, T, A)
        print(f'quadruped: max |aux velocity - obs velocity| = {d:.3g}; last action of each trajectory zero: {bool(np.all(a[:, -1] == 0))}')
    else:
        e = suite.load('cheetah', 'run')
        errs, errs_next = [], []
        for _ in range(200):
            k, t = rng.integers(o.shape[0]), rng.integers(1, T - 1)
            with e.physics.reset_context():
                e.physics.data.qpos[0] = 0.0
                e.physics.data.qpos[1:] = o[k, t, :8]
                e.physics.data.qvel[:] = o[k, t, 8:]
            sp = e.physics.speed()
            errs.append(abs(sp - x[k, t, 0])); errs_next.append(abs(sp - x[k, t + 1, 0]))
        print(f'cheetah: median |speed(obs[t]) - aux[t]| = {np.median(errs):.3g}, vs aux[t+1] = {np.median(errs_next):.3g}')
print('ok')
