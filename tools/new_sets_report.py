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

# ── docs/results/reconstruction_new_sets.md: both tables, per task, with the run folders ──
C, F = {}, []
for f in ('ch2', 'one2', 'rt'):
    for c in open(f'hpc/nt/{f}_eps.txt').read().split('@@@ ')[1:]:
        h, b = c.split('\n', 1)
        if f == 'rt' and not re.match(r'rt_quadruped_o1_(noret|ours1ken)_high_s1\.sh', h): continue
        if h.startswith('END') or (f == 'rt' and 'TDJonetask' not in h): continue
        F.append((h.split()[0].split('.sh_')[0], h.split()[0].split('_')[-1][:-4], os.path.basename(h.split()[-1])))
        m = re.match(r'ch2_(\w+?)_(noret|ours1ken)_fwd_s1\.sh\S* (\d)', h)
        if m: C[m[1], m[2], int(m[3])] = [{k[:-4]: float(v) for k, v in x.items() if k.endswith('_eps') and not k.endswith('_fit_eps')} for x in csv.DictReader(b.splitlines())]
o = ['# Reward reconstruction on the task sets of 2026-12-30 (written by tools/new_sets_report.py)', '',
     'Error = share of the reward energy that B does not explain, on held-out data (0 = perfect). **One seed (seed 1).** B only: 30k updates per task, lam 100; ours = mu_b 1000 with the energy-weighted z; no retention = mu_b 0.', '',
     'Task names: walker / cheetah `lf_jump` = the jump of LLM-FB.', '', '## Table A: ONE new task (result 1)', '', 'A separate B for each task, trained from the pretrained B on that task only and measured right after. "Other tasks" = every other evaluated task.', '',
     '| Env | New task | New task: old B | no retention | ours | Other tasks: old B | no retention | ours |', '|---|---|---|---|---|---|---|---|']
line = lambda a, b, v: f'| {a} | {b} | ' + ' | '.join('%.3f' % x for x in v) + ' |'
for e, ts in T.items():
    A = []
    for t in ts:
        z, n, w = R[e, 'noret', t][0], R[e, 'noret', t][1], R[e, 'ours', t][1]; g = lambda d: st.mean(d[u] for u in d if u != t)
        A.append([z[t], n[t], w[t], g(z), g(n), g(w)]); o.append(line(e, t, A[-1]))
    o.append(line(e, '**mean**', [st.mean(x) for x in zip(*A)]))
o += ['', '## Table B: SEQUENCE of new tasks (result 3, B part)', '', 'One B learns the tasks one after the other, in the order of the rows, and is measured once at the end. "Just after learning" = the error on the task right after its own stage.', '',
      '| Env | Task | Old B | No retention, end | Ours, end | No retention, just after learning | Ours, just after learning |', '|---|---|---|---|---|---|---|']
for e, ts in T.items():
    n = len(ts); z, a, w = C[e, 'noret', 1][0], C[e, 'noret', n][-1], C[e, 'ours1ken', n][-1]
    for i, t in enumerate(ts, 1): o.append(line(e, t, [z[t], a[t], w[t], C[e, 'noret', i][-1][t], C[e, 'ours1ken', i][-1][t]]))
    for nm, l in (('all new tasks', ts), ('tasks before the last one', ts[:-1]), ('tasks never added', [t for t in z if t not in ts])):
        o.append(f'| {e} | **{nm}** | ' + ' | '.join('%.3f' % st.mean(d[t] for t in l) for d in (z, a, w)) + ' | | |')
o += ['', '## Runs', '', '| Run | Slurm job | Folder in logs/ |', '|---|---|---|'] + [f'| {a} | {b} | {c} |' for a, b, c in F]
open('docs/results/reconstruction_new_sets.md', 'w').write('\n'.join(o) + '\n')
