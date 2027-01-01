#!/usr/bin/env python3
"""docs/results/policy_new_task_only.md: fine-tuning on the new task only (multi_task_frac=1), pretrained B, against the pretrained model and the 'old B' arm.
Reads hpc/nt/naive/<run folder>/{eval_log.csv, info.txt} (copied from the cluster). Mean of the last 5 evaluations; pretrained = step 0 of the old B run."""
import csv, glob, os, re, statistics as st
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R, D = {}, []
for d in sorted(glob.glob(f'{ROOT}/hpc/nt/naive/*TDJonetask*')):
    info, rows = open(d + '/info.txt').read(), list(csv.DictReader(open(d + '/eval_log.csv')))
    assert rows[-1]['step'] == '500000', d
    env, task = re.search(r'TDJonetask-(\w+?)-(\w+)-s2', d).groups()
    seed, p = int(re.search(r"'seed': '?(\d+)", info)[1]), float(re.search(r"'multi_task_frac': '?([\d.]+)", info)[1])
    labs = [k[:-5] for k in rows[0] if k.endswith('_mean') and k != 'mean_all']
    v = lambda rs: {l: st.mean(float(r[l + '_mean']) for r in rs) for l in labs}
    R[env, seed, task if p == 1 else 'PRE'] = v(rows[:1]), v(rows[-5:])
    D.append(f'| {env} {task if p == 1 else "old B"} s{seed} | {os.path.basename(d)} |')
assert len(R) == 45
TASKS = {'walker': ['crawl', 'walk_backward', 'splits', 'lf_jump'], 'cheetah': ['crawl', 'lf_jump', 'stand_back', 'lie_on_back'],
         'quadruped': ['spin', 'sidestep', 'walk_backward', 'high']}
oth = lambda x, t: sum(v for l, v in x.items() if l != t) / (len(x) - 1)
f = lambda xs: f'{st.mean(xs):.0f} ± {st.stdev(xs):.0f}'
L, allm = [], []
for env, T in TASKS.items():
    c = {(t, s): [R[env, s, 'PRE'][0][t], R[env, s, 'PRE'][1][t], R[env, s, t][1][t], oth(R[env, s, 'PRE'][0], t), oth(R[env, s, 'PRE'][1], t), oth(R[env, s, t][1], t)]
         for t in T for s in (1, 2, 3)}
    for t in T:
        L.append(f'| {env} | {t} | ' + ' | '.join(f([c[t, s][k] for s in (1, 2, 3)]) for k in range(6)) + ' |')
    m = [[st.mean(c[t, s][k] for t in T) for s in (1, 2, 3)] for k in range(6)]; allm.append(m)
    L.append(f'| **{env}** | **mean of the 4** | ' + ' | '.join(map(f, m)) + ' |')
L.append('| **3 envs** | **mean** | ' + ' | '.join(f([st.mean(m[k][s] for m in allm) for s in range(3)]) for k in range(6)) + ' |')
open(f'{ROOT}/docs/results/policy_new_task_only.md', 'w').write(
    '# Motivation: fine-tuning the policy on the new task only (500k updates, pretrained B)\n\nSame runs as the "old B" arm of Result 2 (policy_one_task.md) except that every z of the training is the latent of the new task '
    '(`multi_task_frac=1`). Mean ± std over 3 seeds, mean of the last 5 evaluations; pretrained = one evaluation of 5 episodes per seed. A100 dev; written by tools/new_task_only_report.py.\n\n'
    '| env | new task | new: pretrained | new: old B, all tasks | new: new task only | others: pretrained | others: old B, all tasks | others: new task only |\n|---|---|---|---|---|---|---|---|\n'
    + '\n'.join(L) + '\n\nOurs after one new task (policy_one_task.md): new task 587 / 616 / 289 (mean 497), others 562 / 508 / 485 (mean 518).\n\n## Run folders\n\n| run | folder |\n|---|---|\n' + '\n'.join(D) + '\n')
print('\n'.join(L))
