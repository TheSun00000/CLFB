#!/usr/bin/env python3
"""Index alignment of the offline datasets (2026-12-16). For each env, compare an aux quantity with the same quantity read from the
observation at index i and at index i+1, and check which action drives obs[i] -> obs[i+1] (correlation of the action with the change of joint velocities).
walker: aux[:, 2] = torso height, obs[14] = height.  cheetah: aux = speed, obs[8] = root x velocity.  quadruped: aux[:, 0:3] = torso
velocity, obs[44:47] = torso_velocity. Usage (cluster): python tools/check_alignment.py
"""
import numpy as np

D = '../fre_experiments/datasets/'


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def main():
    rng = np.random.default_rng(0)
    for env in ('walker', 'cheetah', 'quadruped'):
        if env == 'walker':
            ds = np.load(D + 'walker_rnd.npy', allow_pickle=True).item(); T, S, A = 1000, 24, 6
            obs = np.asarray(ds['observations']).reshape(-1, T, S); act = np.asarray(ds['actions']).reshape(-1, T, A)
            aux = np.load(D + 'aux_walker.npy').reshape(-1, T, 3)[..., 2]; o = obs[..., 14]; jv = obs[..., 17:24][..., 1:]   # 6 joint velocities
        elif env == 'cheetah':
            ds = np.load(D + 'cheetah_rnd.npy', allow_pickle=True).item(); T, S, A = 1000, 17, 6
            obs = np.asarray(ds['observations']).reshape(-1, T, S); act = np.asarray(ds['actions']).reshape(-1, T, A)
            aux = np.load(D + 'aux_cheetah.npy').reshape(-1, T); o = obs[..., 8]; jv = obs[..., 11:17]
        else:
            ds = np.load(D + 'quadruped_rnd_without_physics.npy', allow_pickle=True).item(); T, S, A = 1001, 78, 12
            obs = np.asarray(ds['observations']).reshape(-1, T, S); act = np.asarray(ds['actions']).reshape(-1, T, A)
            aux = np.asarray(np.load(D + 'aux_quadruped.npy', allow_pickle=True)).reshape(-1, T, 5)[..., 0]; o = obs[..., 44]; jv = None
        n = rng.choice(obs.shape[0], 300, replace=False)
        a_, o_ = aux[n], o[n]
        print(f'== {env}: obs {obs.shape}, actions {act.shape}')
        print(f'  aux[i] vs obs[i]   : corr {corr(a_[:, :-1], o_[:, :-1]):.4f}  max|diff| {np.abs(a_[:, :-1] - o_[:, :-1]).max():.4g}')
        print(f'  aux[i] vs obs[i+1] : corr {corr(a_[:, :-1], o_[:, 1:]):.4f}  max|diff| {np.abs(a_[:, :-1] - o_[:, 1:]).max():.4g}')
        print(f'  |action[:, 0]| max {np.abs(act[n, 0]).max():.4g}  (0 = ExORL layout: action[i] led to obs[i])')
        if jv is not None:
            dv = np.diff(jv[n], axis=1)                     # dv[t] = jv[t+1] - jv[t]
            for lag, name in ((0, 'action[i] drives i->i+1'), (1, 'action[i+1] drives i->i+1')):
                c = np.mean([corr(act[n][:, lag:lag + T - 2, k], dv[:, :T - 2, k]) for k in range(dv.shape[-1])])
                print(f'  mean corr(action, joint velocity change), {name}: {c:.3f}')
        else:
            # quadruped: actuated joint velocities are in egocentric_state (positions 0:12? not documented here): use the whole obs change
            dob = np.diff(obs[n][..., :44], axis=1)
            for lag, name in ((0, 'action[i] drives i->i+1'), (1, 'action[i+1] drives i->i+1')):
                a2 = act[n][:, lag:lag + T - 2]
                X = a2.reshape(-1, A); Y = dob[:, :T - 2].reshape(-1, 44)
                W, *_ = np.linalg.lstsq(np.c_[X, np.ones(len(X))], Y, rcond=None)
                r2 = 1 - ((Y - np.c_[X, np.ones(len(X))] @ W) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
                print(f'  R^2 of a linear fit of the egocentric-state change on the action, {name}: {r2:.3f}')


if __name__ == '__main__':
    main()
