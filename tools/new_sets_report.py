#!/usr/bin/env python3
"""Result 1 on the task sets of 2026-12-30, seed 1: eps of the pretrained B vs the B trained on ONE new task. Reads hpc/nt/{ch2,one2,rt}_eps.txt (first task of each chain = its stage 1; quadruped high = rt_ runs)."""
import csv, os, re, statistics as st
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
T = {'walker': ['crawl', 'walk_backward', 'splits', 'lf_jump', 'lie_down'], 'cheetah': ['crawl', 'lf_jump', 'stand_back', 'lie_on_back'], 'quadruped': ['spin', 'sidestep', 'walk_backward', 'high']}
R = {}
for f in ('ch2', 'one2', 'rt'):
    for c in open(f'hpc/nt/{f}_eps.txt').read().split('@@@ ')[1:]:
        h, b = c.split('\n', 1); m = re.match(r'(ch2|one2|rt)_(walker|cheetah|quadruped)_', h); t = re.search(r'TDJonetask-\w+?-(\w+)-s1', h)
        if not m or not t or '_s1.sh' not in h or (f == 'ch2' and ' 1 ' not in h) or (f == 'rt' and (m[1] != 'rt' or t[1] != 'high')): continue
        r = [{k[:-4]: float(v) for k, v in x.items() if k.endswith('_eps') and not k.endswith('_fit_eps')} for x in csv.DictReader(b.splitlines())]
        R[m[2], 'noret' if 'noret' in h else 'ours', t[1]] = (r[0], r[-1])
for e, ts in T.items():
    print('##', e, ' new task: old noret ours | every other task: old noret ours'); A = []
    for t in ts:
        z, n, o = R[e, 'noret', t][0], R[e, 'noret', t][1], R[e, 'ours', t][1]; g = lambda d: st.mean(d[u] for u in d if u != t)
        A.append([z[t], n[t], o[t], g(z), g(n), g(o)]); print(f'{t:15}', *['%.3f' % x for x in A[-1]])
    print('MEAN           ', *['%.3f' % st.mean(x) for x in zip(*A)])
