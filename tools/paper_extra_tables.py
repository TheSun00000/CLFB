#!/usr/bin/env python3
"""Two more tables for the paper, from the saved evaluation logs in hpc/nt/ft5 (run from the repo root):
docs/results/adapter_ablation.md (fixed / trained adapter W, floor) and docs/results/finetuning_curve.md (return against the number of fine-tuning updates).
Old B, pretrained and trained W come from tools/one_task_policy_report.py (importing it also rewrites docs/results/policy_one_task.md, same content)."""
import contextlib, csv, io, re, statistics as st
with contextlib.redirect_stdout(io.StringIO()):
    from one_task_policy_report import D, N, end, zs, oth

X, R = {}, []
for f in ('fixw', 'fixw_all', 'fixw_s23'):
    k = None
    for l in open(f'hpc/nt/ft5/{f}.txt'):
        if l.startswith('@@@'):
            p = l.split()
            if f == 'fixw':
                k, job, folder = ('cheetah', p[2], 'fixw', '1'), p[4], p[5]
            else:
                m = re.search(r'ft5/(\w+)/one_(\w+)_ours1kenfix(nf|w)_s(\d)', l)
                k, job, folder = (m[1], m[2], 'fix' + m[3], m[4]), p[1], p[2]
            assert k not in X, k
            X[k] = []
            R.append(f"| {k[0]} {k[1]} fixed {'no floor' if k[2] == 'fixnf' else '+ floor'} s{k[3]} | {job} | {folder.replace('./logs/', '')} |")
        elif l[0] != '#' and l.strip() and k:
            X[k].append(l)
D.update({k: list(csv.DictReader(b)) for k, b in X.items()})
assert len(X) == 72 and all(D[k][-1]['step'] == '500000' for k in X)
K = lambda e, t, a, s: (e, N[e][0], 'pre', s) if a == 'pre' else (e, t, a, s)
fmt = lambda v: f'{st.mean(v):.0f} ± {st.stdev(v):.0f}'

A = ('pre', 'fixnf', 'fixw', 'ours1ken')
o = ['# Adapter ablation: fixed or trained W, with or without the floor (one new task, 500k updates)', '',
     'Setup of Result 2 (docs/results/policy_one_task.md: frozen B of ours; fine-tuned L, F, actor; 0% focus on the new task); only the adapter changes. Mean ± std over 3 seeds, last 5 evaluations.',
     'Floor = singular values of the initial W raised to at least 0.5. Not run: trained W without the floor. Seeds 2-3 were launched after seeing part of the seed-1 results.', '',
     '| env | new task | old B | fixed W, no floor | fixed W + floor | trained W + floor (paper) |', '|---|---|---|---|---|---|']
for e, T in N.items():
    for t in T:
        o.append(f'| {e} | {t} | ' + ' | '.join(fmt([end(K(e, t, a, s), t) for s in '123']) for a in A) + ' |')
    o.append(f'| **{e}** | **mean of the 4** | ' + ' | '.join(fmt([st.mean(end(K(e, t, a, s), t) for t in T) for s in '123']) for a in A) + ' |')
    o.append(f'| **{e}** | every other task | ' + ' | '.join(fmt([st.mean(oth(K(e, t, a, s), t, end) for t in T) for s in '123']) for a in A) + ' |')
o += ['', '## Run folders', '', 'Old B and trained W: see policy_one_task.md.', '', '| run | job | folder |', '|---|---|---|'] + R
open('docs/results/adapter_ablation.md', 'w').write('\n'.join(o) + '\n')

S = (20000, 60000, 100000, 140000, 200000, 240000, 300000, 400000, 500000)


def at(k, t, s):   # mean of the last (at most) 3 evaluations up to step s, without step 0
    return st.mean([float(r[t + '_mean']) for r in D[k][1:] if int(r['step']) <= s][-3:])


o = ['# Return against the number of fine-tuning updates (one new task, Result 2 runs)', '',
     'Mean ± std over 3 seeds. Each value averages the last 3 evaluations up to that step (every 20k updates, step 0 left out), so the 500k column differs slightly from policy_one_task.md (last 5).',
     'Pretrained = one evaluation at step 0. Same runs as Result 2, no new folders. Not available for the sequences: each stage starts from the 500k model of the previous one.', '',
     '| env | tasks | B | pretrained | ' + ' | '.join(f'{s // 1000}k' for s in S) + ' |', '|---' * (len(S) + 4) + '|']
for e, T in N.items():
    for nm in ('mean of the 4 new', 'every other task'):
        for a, lab in (('ours1ken', 'ours'), ('pre', 'old B')):
            new = nm[0] == 'm'
            v = lambda s, fn: st.mean(fn(K(e, t, a, s), t) if new else oth(K(e, t, a, s), t, fn) for t in T)
            z = [st.mean(zs(K(e, t, 'pre', s), t) if new else oth(K(e, t, 'pre', s), t, zs) for t in T) for s in '123']
            o.append(f'| {e} | {nm} | {lab} | {fmt(z)} | ' + ' | '.join(fmt([v(s, lambda k, t, q=q: at(k, t, q)) for s in '123']) for q in S) + ' |')
o += ['', '## Ours, per new task', '', '| env | new task | ' + ' | '.join(f'{s // 1000}k' for s in S) + ' |', '|---' * (len(S) + 2) + '|']
for e, T in N.items():
    for t in T:
        o.append(f'| {e} | {t} | ' + ' | '.join(fmt([at((e, t, 'ours1ken', s), t, q) for s in '123']) for q in S) + ' |')
open('docs/results/finetuning_curve.md', 'w').write('\n'.join(o) + '\n')
