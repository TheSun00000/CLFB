#!/usr/bin/env python3
"""How close do the z sampled in stage 2 come to the z of real tasks? (cluster only: evaluates B). For each sampling distribution, without any task
information: quantiles over 100k samples of cos(z, z_task) for every study task. Usage: python tools/z_overlap.py ENV B_PICKLE
soft(t): z = sphere(sum_j softmax_j(t cos(B(s0), B(s_j))) B(s_j)), s0 a random state, s_j a batch of 1024 random states: the latent of the smooth reward
'be in the neighbourhood of s0' (t -> inf: B(s0); t -> 0: the mean of B). comb: sphere(z1 + g z2) of two soft(20) z, g ~ N(0,1)."""
import os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import jax, jax.numpy as jnp, numpy as np
import fb_onetask_tdj as m
env, path = sys.argv[1:3]
bp = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(path, 'rb'))['params']['b'])
obs, act, aux, T, _, _ = m.load_dataset(env)
rng = np.random.default_rng(0); idx = rng.choice(5000 * T, 200_000, replace=False)
Bs = jnp.concatenate([m.B(bp, jnp.asarray(obs[idx[i:i + 20000]], jnp.float32)) for i in range(0, len(idx), 20000)])
ax = jnp.asarray(aux[idx], jnp.float32)
unit = lambda x: x / jnp.linalg.norm(x, axis=-1, keepdims=True)
tasks = {l: unit((f(ax, p)[:, None] * Bs).mean(0)) for l in m.STUDY_LISTS[env] for f, l2, p in m.BENCHMARKS[env] if l2 == l}
key = jax.random.PRNGKey(0); N = 100_000
def soft(key, t):
    def one(k):
        i = jax.random.randint(k, (1024,), 0, Bs.shape[0]); U = unit(Bs[i])
        return unit(jax.nn.softmax(t * U @ U.T, axis=-1) @ Bs[i])
    return jnp.concatenate([one(k) for k in jax.random.split(key, N // 1024)])
ks = jax.random.split(key, 12)
D = {'uniform': unit(jax.random.normal(ks[0], (N, m.Z_DIM))), 'B(s)': unit(Bs[:N])}
for n, t in enumerate((5, 10, 20, 40)): D[f'soft({t})'] = soft(ks[n + 1], t)
a, b = soft(ks[6], 20), soft(ks[7], 20)
D['comb'] = unit(a + jax.random.normal(ks[8], (a.shape[0], 1)) * b)
print('mean pairwise cos inside each distribution (1 = all the same):', {d: round(float((unit(Z[:2000]) @ unit(Z[2000:4000]).T).mean()), 3) for d, Z in D.items()})
print(f"{'task':16s}" + ''.join(f'{d:>24s}' for d in D) + '     (each: 99th percentile, 99.9th, share of cos > 0.5)')
for l, z in tasks.items():
    out = ''
    for Z in D.values():
        c = np.asarray(Z @ z); out += f'{np.quantile(c, .99):8.2f}{np.quantile(c, .999):7.2f}{100 * (c > .5).mean():8.2f}%'
    print(f'{l:16s}{out}')
