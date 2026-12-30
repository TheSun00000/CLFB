#!/usr/bin/env python3
"""The three results in the order of the paper (user, 2026-12-30), old task sets. Reads hpc/nt/ only.
1: reconstruction error (eps) of the pretrained B vs the B trained on ONE new task (rt_ runs, 3 seeds); 2: returns after stage 2 with ONE new task (nt_ runs f25wfr / f25wfrpre, 3 seeds);
3 (reconstruction part): eps after the chain of 4 (chain_eps.txt); its returns are in tools/scratch_report_tdj.py. Usage: python tools/story_tables.py"""
import csv, os, re, statistics as st
D_ = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(D_, 'seq_aggregate_tdj.py')).read(); os.chdir(os.path.join(D_, '..')); exec(s[:s.index('for env in(')])
T = {'walker': ['run', 'one_leg_balance', 'crawl', 'kick_l'], 'cheetah': ['vel10', 'kick_b', 'jump', 'crawl'], 'quadruped': ['high', 'up_vel', 'walk', 'side_l']}
def eps(b): return [{k[:-4]: float(v) for k, v in r.items() if k.endswith('_eps') and not k.endswith('_fit_eps')} for r in csv.DictReader(b.splitlines())]
B, C = {}, {}
for c in open('hpc/nt/rt_eps.txt').read().split('@@@ ')[1:]:
    h, b = c.split('\n', 1); m = re.match(r'rt_(\w+?)_o1_(ours1ken|noret)_(\w+)_s(\d)\.sh', h); r = eps(b)
    if m: B[m[1], m[2], m[3], int(m[4])] = (r[0], r[-1])
for c in open('hpc/nt/chain_eps.txt').read().split('@@@ ')[1:]:
    h, b = c.split('\n', 1); m = re.match(r'ch_(\w+?)_(ours1ken|noret)_fwd_s(\d)\.sh\S* 4 ', h)
    if m: C[m[1], m[2], int(m[3])] = eps(b)[-1]
mean = lambda d, ts: st.mean(d[t] for t in ts); S = (1, 2, 3)
print('stage-2 variants:', sorted({k[1] for k in R}))
for env, ts in T.items():
    print('##', env); z = [B[env, 'ours1ken', ts[0], k][0] for k in S]; oth = [t for t in z[0] if t not in ts]
    a = {'z': [], 'n': [], 'o': []}; w = {'z': [], 'n': [], 'o': []}
    for t in ts:
        x = {'z': [q[t] for q in z], 'n': [B[env, 'noret', t, k][1][t] for k in S], 'o': [B[env, 'ours1ken', t, k][1][t] for k in S]}
        rest = [u for u in z[0] if u != t]; y = {'z': [mean(q, rest) for q in z], 'n': [mean(B[env, 'noret', t, k][1], rest) for k in S], 'o': [mean(B[env, 'ours1ken', t, k][1], rest) for k in S]}
        print(f'1 {t:16} new z/noret/ours ' + ' '.join('%.3f' % st.mean(x[i]) for i in 'zno') + '  every other task ' + ' '.join('%.3f' % st.mean(y[i]) for i in 'zno'))
        for i in 'zno': a[i] += x[i]; w[i] += y[i]
    print('1 MEAN             ' + ' '.join('%.3f' % st.mean(a[i]) for i in 'zno') + '  others ' + ' '.join('%.3f' % st.mean(w[i]) for i in 'zno'), '| pairs improved by ours', sum(p > q for p, q in zip(a['z'], a['o'])), 'of', len(a['z']))
    Z = {k: avg([r[0] for (e, v, q, s2), r in R.items() if e == env and s2 == k and '-' not in q and 'wf' not in v]) for k in S}; g = {'z': [], 'p': [], 'o': []}; G = {'z': [], 'p': [], 'o': []}
    for t in ts:
        x = {'z': [Z[k][t] for k in S], 'p': [E[env, 'f25wfrpre', t, k][t] for k in S], 'o': [E[env, 'f25wfr', t, k][t] for k in S]}; rest = [u for u in Z[1] if u != t]
        y = {'z': [mean(Z[k], rest) for k in S], 'p': [mean(E[env, 'f25wfrpre', t, k], rest) for k in S], 'o': [mean(E[env, 'f25wfr', t, k], rest) for k in S]}
        print(f'2 {t:16} z/pre/ours ' + ' '.join('%.0f+-%.0f' % (st.mean(x[i]), st.stdev(x[i])) for i in 'zpo') + '  others ' + ' '.join('%.0f' % st.mean(y[i]) for i in 'zpo'))
        for i in 'zpo': g[i] += x[i]; G[i] += y[i]
    print('2 MEAN             ' + ' '.join('%.0f' % st.mean(g[i]) for i in 'zpo') + '  others ' + ' '.join('%.0f' % st.mean(G[i]) for i in 'zpo'), '| ours > pre', sum(p < q for p, q in zip(g['p'], g['o'])), 'ours > z', sum(p < q for p, q in zip(g['z'], g['o'])), 'of', len(g['z']))
    f = lambda d, l: '%.3f' % st.mean(mean(q, l) for q in d)
    n, o = [C[env, 'noret', k] for k in S], [C[env, 'ours1ken', k] for k in S]
    for nm, l in (('4 new', ts), ('first 3', ts[:3]), ('last', ts[3:]), ('never added', oth)): print(f'3 {nm:12} z/noret/ours', f(z, l), f(n, l), f(o, l))
