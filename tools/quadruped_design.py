#!/usr/bin/env python3
"""Quadruped task design (2026-12-16): candidate rewards on the offline rnd dataset, their density and |correlation|, to choose a study list
like walker's and cheetah's (low correlation, distinct skills). No model involved. Run on the cluster (the dataset is not local).
aux_quadruped = [torso_velocity(3), torso_upright, com_height]; the flat observation is 78-d (layout printed from dm_control).
Usage: python tools/quadruped_design.py [--traj 2000]
"""
import argparse, math
import numpy as np
INF = float('inf')
D = '../fre_experiments/datasets/'


def tol(x, lo, hi, m, v=0.0):
    inb = (lo <= x) & (x <= hi)
    d = np.where(x < lo, lo - x, x - hi) / m
    return np.where(inb, 1.0, np.clip(1 - d * (1 - v), 0, 1))


def upright(u):                       # dm_control quadruped: tolerance(upright, cos(0), inf, 1 + cos(0), linear, 0)
    return tol(u, 1.0, INF, 2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traj', type=int, default=2000)
    a = ap.parse_args()
    from dm_control import suite
    env = suite.load('quadruped', 'run', environment_kwargs=dict(flat_observation=False))
    ts = env.reset()
    i = 0
    print('observation layout (flat order):')
    for k, v in ts.observation.items():
        n = int(np.prod(np.shape(v))) or 1
        print(f'  {k:16s} [{i}:{i + n}]')
        i += n
    print('sensors:', list(env.physics.named.data.sensordata.axes.row.names))

    ds = np.load(D + 'quadruped_rnd_without_physics.npy', allow_pickle=True).item()
    obs_all = np.asarray(ds['observations'])
    aux_all = np.asarray(np.load(D + 'aux_quadruped.npy', allow_pickle=True))
    print('dataset shapes: obs', obs_all.shape, 'aux', aux_all.shape)
    obs = obs_all.reshape(-1, 78)
    aux = aux_all.reshape(obs.shape[0], -1)
    sel = np.random.default_rng(0).choice(obs.shape[0], a.traj * 1000, replace=False)
    obs, aux = obs[sel].astype(np.float64), aux[sel].astype(np.float64)
    vx, vy, vz, up, h = aux[:, 0], aux[:, 1], aux[:, 2], aux[:, 3], aux[:, 4]
    for name, x in (('vx', vx), ('vy', vy), ('vz', vz), ('upright', up), ('com_h', h)):
        print(f'{name:8s} percentiles 1/10/50/90/99: ' + ' '.join('%.3f' % p for p in np.percentile(x, [1, 10, 50, 90, 99])))
    for j in range(44, 78):
        print(f'obs[{j}] p1/p50/p99: ' + ' '.join('%.3f' % p for p in np.percentile(obs[:, j], [1, 50, 99])))

    U = upright(up)
    C = {
        'stand':     U,
        'walk':      U * tol(vx, 0.5, INF, 0.5, 0.5),
        'run':       U * tol(vx, 5.0, INF, 5.0, 0.5),
        'jump':      U * tol(h, 1.0, INF, 1.0, 0.5),
        'walk_back': U * tol(-vx, 0.5, INF, 0.5, 0.5),
        'side_l':    U * tol(vy, 0.5, INF, 0.5, 0.5),
        'side_r':    U * tol(-vy, 0.5, INF, 0.5, 0.5),
        'upside':    tol(up, -INF, -0.5, 1.0),                      # lying on the back
        'on_side':   tol(np.abs(up), -INF, 0.2, 0.4),               # torso sideways (upright near 0)
        'low':       tol(h, -INF, float(np.percentile(h, 10)), float(np.percentile(h, 50) - np.percentile(h, 10)) + 1e-6),
        'high':      tol(h, float(np.percentile(h, 90)), INF, float(np.percentile(h, 90) - np.percentile(h, 50)) + 1e-6),
        'up_vel':    tol(vz, 1.0, INF, 1.0),
    }
    names = list(C)
    M = np.array([C[k] for k in names])
    print('\ndensity (mean reward, fraction > 0.5):')
    for k in names:
        print(f'  {k:10s} {C[k].mean():.3f} {np.mean(C[k] > 0.5):.3f}')
    R = np.abs(np.corrcoef(M))
    print('\n|corr|' + ''.join(f'{k[:7]:>8s}' for k in names))
    for k, r in zip(names, R):
        print(f'{k:10s}' + ''.join(f'{x:8.2f}' for x in r))


if __name__ == '__main__':
    main()
