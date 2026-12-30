#!/usr/bin/env python3
"""Do the latents of earlier tasks stay valid along the chain of 4 new tasks? (cluster only: evaluates B). Chains of tools/queue_chain_tdj.py: B_0 pretrained, B_1 .. B_4.
Each task's z is computed once with labels, z = E[r B_i] with the B_i of its own stage (never-added tasks: B_0), then for the final B_4 three versions are compared:
  raw      the saved z, unchanged
  carried  z <- T z at every later stage, T = E[B_new B_prev^T] Sigma_prev^-1 (docs/method.md): unlabelled states and the previous B only, no reward
  labels   z recomputed with the reward labels and B_4 (the best possible)
err = 1 - E[r r_hat]^2 / (E[r^2] E[r_hat^2]) on held-out states, r_hat = B_4^T Sigma_4^-1 z: scale-free, as the policy only sees the direction of z. cos = cosine with the 'labels' z.
Usage: python tools/saved_latents.py ENV[,ENV]"""
import os, pickle, statistics as st, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, R)
import jax, jax.numpy as jnp, numpy as np
import fb_onetask_tdj as m
N = 200_000
for env in sys.argv[1].split(','):
    obs, act, aux, T, _, _ = m.load_dataset(env)
    idx = np.random.default_rng(0).choice(5000 * T, 2 * N, replace=False)
    O, A = np.asarray(obs[idx], np.float32), jnp.asarray(aux[idx], jnp.float32); del obs, act, aux
    f = jax.jit(m.B)
    def enc(path):
        bp = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(path, 'rb'))['params']['b'])
        return np.concatenate([np.asarray(f(bp, jnp.asarray(O[i:i + 20000]))) for i in range(0, 2 * N, 20000)]).astype(np.float64)
    rew = {l: np.asarray(g(A, p), np.float64) for l in m.STUDY_LISTS[env] for g, l2, p in m.BENCHMARKS[env] if l2 == l}
    for order in ('fwd', 'rev'):
        C = m.NEW_TASKS_V1[env] if order == 'fwd' else m.NEW_TASKS_V1[env][::-1]
        for arm in ('noret', 'ours1ken'):
            acc = {}
            for k in (1, 2, 3):
                P = [f'saved_models/tdj/{env}_s{k}.pickle', f'models/rt/{env}_o1/{arm}_{C[0]}_s{k}/fb_stage_1_{C[0]}.pickle'] + [f'models/ch/{env}/{arm}_{order}_s{k}/stage{i}_{C[i-1]}/fb_stage_1_{C[i-1]}.pickle' for i in (2, 3, 4)]
                Bs = [enc(p) for p in P]; F = [b[:N] for b in Bs]; S = [b.T @ b / N for b in F]
                Ts = [None] + [(F[j].T @ F[j-1] / N) @ np.linalg.inv(S[j-1] + 1e-6 * np.eye(S[j-1].shape[0])) for j in range(1, 5)]
                H, Si = Bs[4][N:], np.linalg.inv(S[4])
                for l, r in rew.items():
                    i = C.index(l) + 1 if l in C else 0
                    z = F[i].T @ r[:N] / N; c = z
                    for j in range(i + 1, 5): c = Ts[j] @ c
                    ref = F[4].T @ r[:N] / N; row = []
                    for v in (z, c, ref):
                        h = H @ (Si @ v); rh = r[N:]
                        row += [1 - (rh @ h) ** 2 / ((rh @ rh) * (h @ h)), v @ ref / np.linalg.norm(v) / np.linalg.norm(ref)]
                    e0 = F[0].T @ r[:N] / N; h0 = Bs[0][N:] @ (np.linalg.inv(S[0]) @ e0); row.append(1 - (r[N:] @ h0) ** 2 / ((r[N:] @ r[N:]) * (h0 @ h0)))
                    acc.setdefault(l, []).append(row)
            grp = {'earlier added': C[:3], 'last added': C[3:], 'never added (B_0 err < .7)': [l for l in rew if l not in C and np.mean([x[6] for x in acc[l]]) < .7]}
            for g, ls in grp.items():
                M = np.array([[acc[l][s] for l in ls] for s in range(3)]).mean(1)
                print(f'{env} {order} {arm:9} {g:27} err raw {M[:,0].mean():.3f} carried {M[:,2].mean():.3f} labels {M[:,4].mean():.3f} | cos raw {M[:,1].mean():.3f} carried {M[:,3].mean():.3f} | per seed carried '
                      + '/'.join('%.2f' % x for x in M[:, 2]) + ' labels ' + '/'.join('%.2f' % x for x in M[:, 4]) + f' | err with B_0 {M[:,6].mean():.3f}', flush=True)
            for l in C[:3]: print('    ', l, 'err raw/carried/labels', np.round(np.mean([x[:5:2] for x in acc[l]], 0), 3).tolist(), 'cos raw/carried', np.round(np.mean([[x[1], x[3]] for x in acc[l]], 0), 3).tolist(), flush=True)
