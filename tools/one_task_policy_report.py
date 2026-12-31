#!/usr/bin/env python3
"""Result 2 of the paper: policy fine-tuned (500k updates, ft5_ runs) after ONE new task, 3 envs, 4 tasks, 3 seeds. Reads hpc/nt/ft5/*.txt (blocks '@@@ run job folder' + eval_log.csv),
writes docs/results/policy_one_task.md. Old B: one run per env and seed (its training does not use the new task). Return = mean of the last 5 evals; pretrained = the evaluation at step 0 of the old-B run."""
import csv, re, statistics as st
N = {'walker': ['crawl', 'walk_backward', 'splits', 'lf_jump'], 'cheetah': ['crawl', 'lf_jump', 'stand_back', 'lie_on_back'], 'quadruped': ['spin', 'sidestep', 'walk_backward', 'high']}
D, F = {}, {}
for f in ('wh_ft5', 'ft5b', 'ft5s2', 'ft5s3'):
    key = None
    for l in open(f'hpc/nt/ft5/{f}.txt'):
        if l.startswith('#'):
            continue
        if l.startswith('@@@'):
            p = l.split()[1:]
            m = re.match(r'(\w+)/one_(\w+)_(pre|ours1ken)_s(\d)', p[0])
            if m:
                key, job, folder = (m[1], m[2], m[3], m[4]), p[1], p[2]
            elif p[2].endswith('ft'):
                key, job, folder = (p[0], p[1], {'preft': 'pre', 'oursft': 'ours1ken'}[p[2]], '1'), p[3], p[4]
            else:
                key = None      # whitening runs
                continue
            D[key], F[key] = [], (job, folder.replace('./logs/', ''))
        elif l.strip() and key:
            D[key].append(l)
D = {k: list(csv.DictReader(b)) for k, b in D.items()}
assert len(D) == 45 and all(r[-1]['step'] == '500000' for r in D.values()), len(D)
tasks = lambda k: [c[:-5] for c in D[k][0] if c.endswith('_mean')]
end = lambda k, t: st.mean(float(r[t + '_mean']) for r in D[k][-5:])
zs = lambda k, t: float(D[k][0][t + '_mean'])
oth = lambda k, t, f: st.mean(f(k, u) for u in tasks(k) if u != t)
fmt = lambda v: f'{st.mean(v):.0f} ± {st.stdev(v):.0f}'
out = ['# Result 2: policy after ONE new task, fine-tuned (500k updates)', '', '',
       'Return on the new task and mean return on every other task of the environment; mean ± std over 3 seeds, mean of the last 5 evaluations (420k-500k).',
       'Pretrained = no training, one evaluation of 5 episodes per seed (noisy). Old B = same fine-tuning on the pretrained B. Not run: walker lie_down (B hardly learns it).', '',
       '| env | new task | pretrained | old B | ours | seeds won vs old B | others: pretrained | others: old B | others: ours |', '|---|---|---|---|---|---|---|---|---|']
for e, T in N.items():
    rows = {t: [(zs(p, t), end(p, t), end(k, t), oth(p, t, zs), oth(p, t, end), oth(k, t, end)) for s in '123' for p, k in [((e, T[0], 'pre', s), (e, t, 'ours1ken', s))]] for t in T}
    for t, R in rows.items():
        c = [fmt(x) for x in zip(*R)]
        out.append(f'| {e} | {t} | {c[0]} | {c[1]} | {c[2]} | {sum(r[2] > r[1] for r in R)}/3 | {c[3]} | {c[4]} | {c[5]} |')
    M = [[st.mean(x) for x in zip(*[rows[t][s] for t in T])] for s in range(3)]
    c = [fmt(x) for x in zip(*M)]
    out.append(f'| **{e}** | **mean of the 4** | {c[0]} | {c[1]} | {c[2]} | {sum(m[2] > m[1] for m in M)}/3 | {c[3]} | {c[4]} | {c[5]} |')
out += ['', '## Run folders', '', '| run | job | folder |', '|---|---|---|'] + [f'| {k[0]} {k[1]} {k[2]} s{k[3]} | {F[k][0]} | {F[k][1]} |' for k in sorted(F)]
open('docs/results/policy_one_task.md', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out[:24]))
