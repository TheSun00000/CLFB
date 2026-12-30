#!/usr/bin/env python3
"""Reconstruction error (eps) on the task sets of 2026-12-30, seeds 1-3 -> docs/results/reconstruction_new_sets.md. Reads hpc/nt/{ch2,one2,rt}_eps.txt.
Table A = one new task (first task of a chain = its stage 1; quadruped high = the rt_ runs); table B = the sequence."""
import csv, os, re, statistics as st
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); S = (1, 2, 3)
T = {'walker': ['crawl', 'walk_backward', 'splits', 'lf_jump', 'lie_down'], 'cheetah': ['crawl', 'lf_jump', 'stand_back', 'lie_on_back'], 'quadruped': ['spin', 'sidestep', 'walk_backward', 'high']}
ONE, C, F = {}, {}, []
for f in ('ch2', 'one2', 'rt'):
    for c in open(f'hpc/nt/{f}_eps.txt').read().split('@@@ ')[1:]:
        h, b = c.split('\n', 1); t = re.search(r'TDJonetask-\w+?-(\w+)-s1', h)
        m = re.match(r'(ch2|one2)_(\w+?)_(noret|ours1ken)_(?:fwd_)?s(\d)\.sh_(\d+)\S* (\d)', h) if f != 'rt' else re.match(r'(rt)_(quadruped)_o1_(noret|ours1ken)_high_s(\d)\.sh_(\d+)()', h)
        if not m or not t: continue
        r = [{k[:-4]: float(v) for k, v in x.items() if k.endswith('_eps') and not k.endswith('_fit_eps')} for x in csv.DictReader(b.splitlines())]
        a, k = m[3][:4], int(m[4]); F.append((h.split('.sh')[0], m[5], os.path.basename(h.split()[-1])))
        if f == 'ch2': C[m[2], a, k, int(m[6])] = (r[0], r[-1])
        if f != 'ch2' or m[6] == '1': ONE[m[2], a, t[1], k] = (r[0], r[-1])
mean = lambda d, l: st.mean(d[t] for t in l); cell = lambda v: f'{st.mean(v):.3f} ± {st.stdev(v):.3f}'
o = ['# Reward reconstruction on the task sets of 2026-12-30 (written by tools/new_sets_report.py)', '',
     'Error = share of the reward energy that B does not explain, on held-out data (0 = perfect). **Mean ± std over seeds 1-3** (each seed starts from its own pretrained model). B only: 30k updates per task, lam 100; ours = mu_b 1000 with the energy-weighted z; no retention = mu_b 0.', '',
     'Task names: walker / cheetah `lf_jump` = the jump of LLM-FB.', '', '## Table A: ONE new task (result 1)', '', 'A separate B for each task, trained from the pretrained B on that task only and measured right after. "Other tasks" = every other evaluated task.', '',
     '| Env | New task | New task: old B | no retention | ours | Other tasks: old B | no retention | ours |', '|---|---|---|---|---|---|---|---|']
line = lambda a, b, v: f'| {a} | {b} | ' + ' | '.join(cell(x) for x in v) + ' |'
for e, ts in T.items():
    A = []
    for t in ts:
        d = [[ONE[e, 'nore', t, k][0] for k in S], [ONE[e, 'nore', t, k][1] for k in S], [ONE[e, 'ours', t, k][1] for k in S]]; rest = [u for u in d[0][0] if u != t]
        A.append([[x[t] for x in y] for y in d] + [[mean(x, rest) for x in y] for y in d]); o.append(line(e, t, A[-1]))
    o.append(line(e, '**mean**', [[st.mean(r[i][k] for r in A) for k in range(3)] for i in range(6)]))
o += ['', '## Table B: SEQUENCE of new tasks (result 3, B part)', '', 'One B learns the tasks one after the other, in the order of the rows, and is measured once at the end. "Just after learning" = the error on the task right after its own stage.', '',
      '| Env | Task | Old B | No retention, end | Ours, end | No retention, just after learning | Ours, just after learning |', '|---|---|---|---|---|---|---|']
for e, ts in T.items():
    n = len(ts); d = [[C[e, 'nore', k, 1][0] for k in S], [C[e, 'nore', k, n][1] for k in S], [C[e, 'ours', k, n][1] for k in S]]
    for i, t in enumerate(ts, 1): o.append(line(e, t, [[x[t] for x in y] for y in d] + [[C[e, a, k, i][1][t] for k in S] for a in ('nore', 'ours')]))
    for nm, l in (('all new tasks', ts), ('tasks before the last one', ts[:-1]), ('tasks never added', [t for t in d[0][0] if t not in ts])):
        v = [[mean(x, l) for x in y] for y in d]; o.append(line(e, f'**{nm}**', v) + ' | |'); print(e, nm, 'ours < noret in', sum(p < q for p, q in zip(v[2], v[1])), 'of 3 seeds')
o += ['', '## Runs', '', '| Run | Slurm job | Folder in logs/ |', '|---|---|---|'] + [f'| {a} | {b} | {c} |' for a, b, c in F]
open('docs/results/reconstruction_new_sets.md', 'w').write('\n'.join(o) + '\n')
pairs = [(ONE[e, 'ours', t, k][0][t], ONE[e, 'ours', t, k][1][t]) for e, ts in T.items() for t in ts for k in S]; print('one task: ours below the old B in', sum(b < a for a, b in pairs), 'of', len(pairs), '| by more than .1:', sum(b < a - .1 for a, b in pairs))
