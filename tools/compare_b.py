#!/usr/bin/env python3
"""Why is F / the policy not better with a better B? Compares the pretrained B with the 4-task Bs (cluster only: evaluates B; no training). Mean over seeds 1-3.
B:     eigenvalues of Sigma = E[B B^T] (min, max, condition number), effective rank (sum e)^2 / sum e^2; var = share of |B|^2 that is not the constant mean of B;
       ac(k) = autocorrelation over k steps of the centred B along the dataset episodes (1 = slow, easy to predict; 0 = jumps); sens = |B(s + 1% noise) - B(s)| / |B|.
task:  r_hat = B^T Sigma^-1 E[r B]. err = 1 - E[r r_hat]^2 / (E r^2 E r_hat^2); ac10 of r_hat and of r; w = |Sigma^-1 z| / |z| (how much weak directions are amplified);
       top = on the 0.1% held-out states with the highest r_hat: mean r_hat / mean r (what a policy that maximises r_hat is promised / gets); best = mean r of the 0.1% states with the highest r.
Usage: python tools/compare_b.py ENV [original,ours,...]"""
import os, pickle, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, R)
import jax, jax.numpy as jnp, numpy as np
import fb_onetask_tdj as m
env = sys.argv[1]; C = m.NEW_TASKS_V1[env]; rng = np.random.default_rng(0)
obs, act, aux, T, _, _ = m.load_dataset(env); del act
N = 400_000; ix = rng.choice(5000 * T, 2 * N, replace=False)
ep = rng.choice(5000, 300, replace=False); seq = (ep[:, None] * T + np.arange(T - 1)).reshape(-1)      # 300 whole episodes
O, A = np.asarray(obs[ix], np.float32), np.asarray(aux[ix], np.float32); OS, AS = np.asarray(obs[seq], np.float32), np.asarray(aux[seq], np.float32)
sd = O.std(0) + 1e-6; ON = O[:50_000] + (0.01 * sd * rng.standard_normal((50_000, O.shape[1]))).astype(np.float32); del obs, aux
f = jax.jit(m.B)
fn = {l: (g, p) for l in m.STUDY_LISTS[env] for g, l2, p in m.BENCHMARKS[env] if l2 == l}
rew = lambda l, a: np.concatenate([np.asarray(fn[l][0](jnp.asarray(a[i:i + 100_000]), fn[l][1]), np.float64) for i in range(0, len(a), 100_000)])
def ac(x, k):   # x (episodes, time, dims)
    x = x - x.mean((0, 1)); return float((x[:, :-k] * x[:, k:]).sum() / np.sqrt((x[:, :-k] ** 2).sum() * (x[:, k:] ** 2).sum()))
def paths(k):
    ch = lambda a: f'models/ch/{env}/{a}_fwd_s{k}/stage4_{C[3]}/fb_stage_1_{C[3]}.pickle'
    return {'original': f'saved_models/tdj/{env}_s{k}.pickle', 'ours': ch('ours1ken'), 'no retention': ch('noret'), 'at once': f'models/ch/{env}/joint_s{k}/fb_stage_1_{C[0]}.pickle'}
GB, GT = {}, {}
rs, rq = {l: rew(l, A) for l in fn}, {l: rew(l, AS).reshape(300, -1, 1) for l in fn}
for k in (1, 2, 3):
    for name, p in paths(k).items():
        if len(sys.argv) > 2 and name not in sys.argv[2].split(','): continue
        bp = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(p, 'rb'))['params']['b'])
        enc = lambda x: np.concatenate([np.asarray(f(bp, jnp.asarray(x[i:i + 50_000]))) for i in range(0, len(x), 50_000)]).astype(np.float64)
        B, Q = enc(O), enc(OS).reshape(300, -1, m.Z_DIM); F, H = B[:N], B[N:]
        S = F.T @ F / N; e = np.linalg.eigvalsh(S); mu = F.mean(0)
        GB.setdefault(name, []).append([e[0], e[-1], e[-1] / e[0], e.sum() ** 2 / (e ** 2).sum(), 1 - mu @ mu / m.Z_DIM, ac(Q, 1), ac(Q, 10), ac(Q, 50),
                                        np.linalg.norm(enc(ON) - B[:50_000], axis=1).mean() / np.sqrt(m.Z_DIM)])
        for l in fn:
            z = F.T @ rs[l][:N] / N; w = np.linalg.solve(S, z); h, r = H @ w, rs[l][N:]; t = np.argsort(-h)[:N // 1000]
            GT.setdefault(l, {}).setdefault(name, []).append([1 - (r @ h) ** 2 / ((r @ r) * (h @ h)), ac((Q @ w)[..., None], 10), np.linalg.norm(w) / np.linalg.norm(z), h[t].mean(), r[t].mean()])
print(f'## {env}'); print(f"{'B':14}" + ''.join(f'{c:>9}' for c in ('eig min', 'eig max', 'cond', 'eff rank', 'var', 'ac1', 'ac10', 'ac50', 'sens')))
for n, v in GB.items(): print(f'{n:14}' + ''.join(f'{x:9.3f}' for x in np.mean(v, 0)))
for l in C + [l for l in fn if l not in C]:
    print(f"{'NEW ' if l in C else ''}{l}: mean r {rs[l].mean():.2f}, best {np.sort(rs[l][N:])[-N // 1000:].mean():.2f}, ac10 of r {ac(rq[l], 10):.2f}")
    for n, v in GT[l].items():
        x = np.mean(v, 0); print(f'    {n:14} err {x[0]:.3f}  ac10 r_hat {x[1]:.2f}  w {x[2]:.2f}  top: promised {x[3]:.2f} real {x[4]:.2f}')
