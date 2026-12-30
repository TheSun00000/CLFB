#!/usr/bin/env python3
"""Diagnostic (no training): how visible is the NEW part of a new task to the stage-2 networks? Cluster only (evaluates B).

Stage 2 (fb_onetask_tdj.py, s2_ridge=auto) feeds the pretrained F and actor the old latent u = W z, W = E[B0 B1^T] (Sigma1 + rho I)^-1,
rho = lambda_min(Sigma0). The old networks read u as the reward r_old(u) = B0^T Sigma0^-1 u, and by construction of W
    r_old(W z) = least-squares projection of r_new(z) = B1^T (Sigma1 + rho I)^-1 z onto the span of B0.
So the new-space task latent z1 = E[r_k B1] is seen at step 0 as the projection of the task onto the OLD span (~ the zero-shot task). The part of
the task that B1 adds (outside the old span) reaches F and the actor only through u1 - u1p, where u1p = W z1p and z1p = E[proj_B0(r_new(z1)) B1]
is the new-space latent of that projection. Per stage-1 B (new task k), on N dataset states:
  e1       = 1 - eps of the task in B1 (explained energy, ridge rho)
  e0       = 1 - eps of the task in B0 (the pretrained B)
  out      = share of r_new(z1)'s energy outside span(B0) (what only B1 adds)
  cos0     = cos(u1, z0), z0 = E[r_k B0] the zero-shot latent: since r_new(z1) ~ r_k, u1 = E[B0 r_new] ~ z0 for EVERY arm (reviewer, 2026-12-17)
  g_new    = |W (z1 - z1p)| / |z1 - z1p|: gain of W along the task's new direction (in units of the median singular value of W)
  margin   = angle(u1, u1p) / median over z ~ sphere (4096) of angle(u1, W z), the angle that separates the task from its old-span
             projection at the actor input, against a reference scale
  W sv     = min / median / max singular values of W
(A first version measured |sphere(u1) - sphere(u1p)|; reviewer: u1 - u1p = E[B0 (rp - P_B1 rp)] is a retention score, not the new part.)
Hypothesis: within the retention rows, the gain over prer on the new task grows with g_new / margin. Correlate within rows, not across arms.
Usage: python tools/s2_diag.py env_name=cheetah seed=1 [ortho=1] [arms=noret,ours1k,ours1ken] [n=200000]. Writes logs/s2_diag_<env>_s<k>.txt."""
import os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import jax, jax.numpy as jnp
from flax import serialization
import fb_onetask_tdj as t
import fb_onetask as ot

kw = dict(a.split('=', 1) for a in sys.argv[1:])
ENV, K, O, N = kw['env_name'], int(kw['seed']), kw.get('ortho', '1'), int(kw.get('n', 200_000))
ARMS = kw.get('arms', 'noret,ours1k,ours1ken').split(',')
obs, _, aux, tl, sd, _ = ot.load_dataset(ENV)
idx = np.random.default_rng(0).choice(len(obs), N, replace=False)   # uniform over the dataset, as stage 2
S, A = jnp.asarray(obs[idx], jnp.float32), jnp.asarray(aux[idx], jnp.float32)
del obs, aux
tmpl = t.b_net.init(jax.random.PRNGKey(0), jnp.zeros((1, sd)))['params']
Bf = jax.jit(t.B)
D = t.Z_DIM


def feats(path):
    p = serialization.from_state_dict(tmpl, pickle.load(open(path, 'rb'))['params']['b'])
    return np.concatenate([np.asarray(Bf(p, S[i:i + 10_000])) for i in range(0, N, 10_000)]).astype(np.float64)


bench = {lab: (fn, prm) for fn, lab, prm in t.BENCHMARKS[ENV]}
B0 = feats(f'saved_models/tdj/{ENV}_s{K}.pickle')
S0 = B0.T @ B0 / N
ev0 = np.linalg.eigvalsh(S0)
rho = float(ev0[0])
S0i = np.linalg.inv(S0)
out = [f'{ENV} seed {K} ortho {O}, N={N}, rho = lambda_min(Sigma0) = {rho:.4f}', '',
       'run | e0 (pretrained B) | e1 (B1) | out (share outside old span) | cos0 | g_new / median sv | margin | W sv min/med/max']
ZR = np.random.default_rng(2).standard_normal((4096, D))


def ang(a, b):
    return np.arccos(np.clip((b @ a) / (np.linalg.norm(a) * np.linalg.norm(b, axis=-1)), -1, 1))
for task in t.NEW_TASKS_V1[ENV]:
    r = np.asarray(bench[task][0](A, bench[task][1]), np.float64)
    r = r / np.sqrt((r ** 2).mean())
    z0 = B0.T @ r / N
    e0 = float(z0 @ S0i @ z0)
    for arm in ARMS:
        path = f'models/rt/{ENV}_o{O}/{arm}_{task}_s{K}/fb_stage_1_{task}.pickle'
        if not os.path.exists(path):
            out.append(f'{arm}_{task}: missing {path}')
            continue
        B1 = feats(path)
        S1r = B1.T @ B1 / N + rho * np.eye(D)
        S1ri = np.linalg.inv(S1r)
        W = (B0.T @ B1 / N) @ S1ri
        z1 = B1.T @ r / N
        e1 = float(z1 @ S1ri @ z1)
        rn = B1 @ S1ri @ z1                                  # r_new(z1)
        rp = B0 @ (S0i @ (B0.T @ rn / N))                    # its projection on span(B0) = r_old(W z1)
        outs = 1 - float((rp ** 2).mean() / (rn ** 2).mean())
        z1p = B1.T @ rp / N
        u1, u1p = W @ z1, W @ z1p
        sv = np.linalg.svd(W, compute_uv=False)
        cos0 = float(u1 @ z0 / (np.linalg.norm(u1) * np.linalg.norm(z0)))
        g = float(np.linalg.norm(W @ (z1 - z1p)) / np.linalg.norm(z1 - z1p)) / float(np.median(sv))
        margin = float(ang(u1, u1p[None])[0]) / float(np.median(ang(u1, ZR @ W.T)))
        out.append(f'{arm}_{task} | {e0:.3f} | {e1:.3f} | {outs:.3f} | {cos0:.3f} | {g:.3f} | {margin:.4f} | '
                   f'{sv.min():.3f}/{np.median(sv):.3f}/{sv.max():.3f}')
txt = '\n'.join(out)
print(txt)
os.makedirs('logs', exist_ok=True)
open(f'logs/s2_diag_{ENV}_s{K}.txt', 'w').write(txt + '\n')
