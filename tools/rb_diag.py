#!/usr/bin/env python3
"""Diagnostic (no training): why does R^B stay small while the protected tasks lose eps? Cluster only (evaluates B).

For the pretrained B_old (checkpoint) and every stage-1 B_new found under models/rt/<env>_o<o>/*/fb_stage_1_*.pickle, on N dataset states
(first 5000 episodes, as fb_onetask_tdj.py):
  - spectrum of Sigma_old = E[B_old B_old^T] (min, median, max eigenvalue);
  - M = Sigma_old^-1 - T^T Sigma_new^-1 T (fb_onetask.old_family_matrices, ridge 0, same states);
  - R^B as trained: mean over z ~ sphere of z^T M z / z^T Sigma_old^-1 z;
  - R^B with w ~ N(0, I) (reward r = B_old^T w, i.e. z = Sigma_old w): the same family, weighted by reward energy instead of Sigma^-1;
  - per task k of the study list: z_k = E[r_k B_old] (r_k scaled to unit second moment), explained energy e_k = z_k^T Sigma_old^-1 z_k
    (= 1 - eps_0 on these states), and the fraction of it lost by B_new, rho_k = z_k^T M z_k / z_k^T Sigma_old^-1 z_k
    (predicted d eps = e_k rho_k, the part of r_k that only B_old explained), plus the share of e_k carried by the 10 smallest
    eigen-directions of Sigma_old.
Usage: python tools/rb_diag.py env_name=cheetah ortho=1 seed=1 [n=50000]. Writes logs/rb_diag_<env>_o<o>_s<k>.txt."""
import glob, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import scipy.linalg
import jax, jax.numpy as jnp
from flax import serialization
import fb_onetask_tdj as t
import fb_onetask as ot

kw = dict(a.split('=', 1) for a in sys.argv[1:])
ENV, O, K, N = kw['env_name'], kw['ortho'], int(kw['seed']), int(kw.get('n', 50_000))
obs, _, aux, tl, sd, _ = ot.load_dataset(ENV)
n_keep = 5000 * tl
idx = np.random.default_rng(0).choice(n_keep, N, replace=False)
S, A = jnp.asarray(obs[idx], jnp.float32), jnp.asarray(aux[idx], jnp.float32)
del obs, aux
tmpl = t.b_net.init(jax.random.PRNGKey(0), jnp.zeros((1, sd)))['params']


def b_of(path):
    ck = pickle.load(open(path, 'rb'))
    return serialization.from_state_dict(tmpl, ck['params']['b'])


Bf = jax.jit(t.B)
def feats(p):
    return np.concatenate([np.asarray(Bf(p, S[i:i + 10_000])) for i in range(0, N, 10_000)]).astype(np.float64)


labels = t.STUDY_LISTS[ENV]
bench = {lab: (fn, prm) for fn, lab, prm in t.BENCHMARKS[ENV]}
R = np.stack([np.asarray(bench[l][0](A, bench[l][1]), np.float64) for l in labels])
R = R / np.sqrt((R ** 2).mean(1, keepdims=True) + 1e-12)
B0 = feats(b_of(f'saved_models/tdj/{ENV}_s{K}.pickle'))
S0 = B0.T @ B0 / N
ev, U = np.linalg.eigh(S0)
S0i = np.linalg.inv(S0)
Z = R @ B0 / N                                               # z_k = E[r_k B_old]
E = np.einsum('ki,ij,kj->k', Z, S0i, Z)                      # explained energy (1 - eps_0)
Wk = Z @ U                                                   # coordinates of z_k in the eigenbasis: energy per direction = Wk^2 / ev
small = ((Wk[:, :10] ** 2) / ev[:10]).sum(1) / E
rng = np.random.default_rng(1)
zs = rng.standard_normal((4096, t.Z_DIM))
ws = rng.standard_normal((4096, t.Z_DIM)) @ S0               # z = Sigma_old w, w ~ N(0, I)
zb = B0[rng.choice(N, 4096, replace=False)]                  # z = B_old(s): the goal latents of FB's own z mix
out = [f'{ENV} ortho {O} seed {K}, N={N}', f'Sigma_old eigenvalues: min {ev[0]:.4f} median {np.median(ev):.4f} max {ev[-1]:.4f} '
       f'(cond {ev[-1] / ev[0]:.1f}); 10 smallest {np.round(ev[:10], 4).tolist()}', '',
       'task: e_k = 1 - eps_0 here | share of e_k in the 10 smallest directions of Sigma_old',
       *[f'  {l:14s} e {E[i]:.3f}  small10 {small[i]:.3f}' for i, l in enumerate(labels)], '']


def rb(zz, M):
    return float(np.mean(np.einsum('bi,ij,bj->b', zz, M, zz) / np.einsum('bi,ij,bj->b', zz, S0i, zz)))


paths = sorted(p for o in O.split(',') for p in glob.glob(f'models/rt/{ENV}_o{o}/*_s{K}/fb_stage_1_*.pickle'))
for p in paths:
    B1 = feats(b_of(p))
    S1 = B1.T @ B1 / N
    T = (B1.T @ B0 / N) @ S0i
    M = S0i - T.T @ np.linalg.solve(S1, T)
    M = 0.5 * (M + M.T)
    rho = np.einsum('ki,ij,kj->k', Z, M, Z) / np.einsum('ki,ij,kj->k', Z, S0i, Z)
    ev1 = np.linalg.eigvalsh(S1)
    run = os.path.basename(os.path.dirname(os.path.dirname(p))) + '/' + os.path.basename(os.path.dirname(p))
    prot = [i for i, l in enumerate(labels) if E[i] > 0.3 and f'_{l}_s' not in run]
    out += [f'== {run}: R^B(z~sphere, as trained) {rb(zs, M):.4f} | R^B(w~N(0,I), energy-weighted) {rb(ws, M):.4f} | '
            f'R^B(z=B_old(s)) {rb(zb, M):.4f} | mean rho over tasks with e>0.3 {np.mean(rho[prot]):.4f} | '
            f'Sigma_new eig {ev1[0]:.3f}..{ev1[-1]:.3f}',
            '   ' + '  '.join(f'{l}:{rho[i]:.2f}/{E[i] * rho[i]:+.2f}' for i, l in enumerate(labels)) + '   (rho_k / predicted d eps)']
    # Which directions are lost? Generalized eigenvectors M v = mu Sigma_old^-1 v (v^T Sigma_old^-1 v = 1): mu = fraction of the energy along v
    # that B_new loses. c = V^T Sigma_old^-1 z gives the energy of z per direction. Is the new task's own z inside the lost directions?
    mu, V = scipy.linalg.eigh(M, S0i)
    mu, V = mu[::-1], V[:, ::-1]
    C = (Z @ S0i @ V) ** 2 / E[:, None]                          # share of task k's energy on lost direction j
    nt = [i for i, l in enumerate(labels) if f'_{l}_s' in run]
    if nt:
        a_k = (Z @ S0i @ Z[nt[0]]) ** 2 / (E * E[nt[0]])           # alignment of task k with the new task (in the old span)
        out.append(f'   lost directions mu top5 {np.round(mu[:5], 3).tolist()} (sum mu {mu.sum():.2f}); new task {labels[nt[0]]}: share of its z in the '
                   f'top-3 lost {C[nt[0], :3].sum():.2f}; protected: share in top-3 {np.mean(C[prot, :3].sum(1)):.2f}, '
                   f'corr(rho_k, alignment with new task) {np.corrcoef(rho[prot], a_k[prot])[0, 1]:+.2f}')
txt = '\n'.join(out)
print(txt)
os.makedirs('logs', exist_ok=True)
open(f'logs/rb_diag_{ENV}_o{O}_s{K}.txt', 'w').write(txt + '\n')
