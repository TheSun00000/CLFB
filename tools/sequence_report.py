#!/usr/bin/env python3
"""Result 3: policies along a sequence of 4 new tasks (sq_ runs, tools/queue_sequence_tdj.py). Reads hpc/nt/sq/*.txt (blocks '@@@ <env>/<arm>_<order>_s<k>/pi<i>_<task> job folder' + eval_log.csv)
and hpc/nt/ft5 (old B fine-tuned; first stage of ours). Return = mean of the last 5 evals of the last stage."""
import csv, glob, re, statistics as st, sys
N = {'walker': ['crawl', 'walk_backward', 'splits', 'lf_jump'], 'cheetah': ['crawl', 'lf_jump', 'stand_back', 'lie_on_back'], 'quadruped': ['spin', 'sidestep', 'walk_backward', 'high']}
O = {'o1': (0, 1, 2, 3), 'o2': (3, 2, 1, 0), 'o3': (2, 0, 3, 1)}
D, F = {}, {}
def load(path, keyf):
    key = None
    for l in open(path):
        if l[0] == '#': continue
        if l.startswith('@@@'):
            p = l.split()[1:]; key = keyf(p)
            if key: D[key] = []; F[key] = (p[-2], p[-1])
        elif l.strip() and key: D[key].append(l)
def ksq(p):
    m = re.match(r'(\w+)/(\w+)_(o\d)_s(\d)/pi(\d)_(\w+)', p[0]); return ('sq', m[1], m[2], m[3], m[4], int(m[5])) if m else None
def kft(p):
    m = re.match(r'(\w+)/one_(\w+)_(pre|ours1ken)_s(\d)', p[0])
    if m: return ('ft', m[1], m[2], m[3], m[4])
    return ('ft', p[0], p[1], {'preft': 'pre', 'oursft': 'ours1ken'}[p[2]], '1') if p[2].endswith('ft') else None
for f in sorted(glob.glob('hpc/nt/sq/*.txt')): load(f, ksq)
for f in ('wh_ft5', 'ft5b', 'ft5s2', 'ft5s3'): load(f'hpc/nt/ft5/{f}.txt', kft)
D = {k: list(csv.DictReader(b)) for k, b in D.items() if b}
def stage(e, arm, o, s, i):
    if i == 1 and arm == 'ours1ken': return ('ft', e, N[e][O[o][0]], arm, s)
    return ('sq', e, arm, o, s, i)
end = lambda k, t: st.mean(float(r[t + '_mean']) for r in D[k][-5:])
zs = lambda k, t: float(D[k][0][t + '_mean'])
names = lambda k: [c[:-5] for c in D[k][0] if c.endswith('_mean')]
full = lambda k: k in D and D[k][-1]['step'] == '500000'
def summary(get, e, o):
    T = [N[e][i] for i in O[o]]; nv = [t for t in names(('ft', e, N[e][0], 'pre', '1')) if t not in T]
    return [st.mean(get(t) for t in T), st.mean(get(t) for t in T[:3]), get(T[3]), st.mean(get(t) for t in nv)]
if __name__ == '__main__':
    seeds = sys.argv[1] if len(sys.argv) > 1 else '1'
    f = lambda v: ' '.join('%5.0f' % x for x in v)
    print('columns: 4 new | 3 earlier | last | never added')
    for e in N:
        acc = {}
        for s in seeds:
            for o in O:
                p = ('ft', e, N[e][0], 'pre', s); rows = {'pretrained': summary(lambda t: zs(p, t), e, o), 'old B': summary(lambda t: end(p, t), e, o)}
                for arm in ('noret', 'ours1ken'):
                    k = stage(e, arm, o, s, 4)
                    if full(k): rows[arm] = summary(lambda t: end(k, t), e, o)
                for a, v in rows.items(): acc.setdefault(a, []).append(v); print(e, o, 's' + s, '%-10s' % a, f(v))
        for a, L in acc.items(): print('  ==', e, '%-10s' % a, f([st.mean(c) for c in zip(*L)]), 'n', len(L))
        for t in N[e]:
            r = {'pretrained': [zs(('ft', e, N[e][0], 'pre', s), t) for s in seeds], 'old B': [end(('ft', e, N[e][0], 'pre', s), t) for s in seeds]}
            for arm in ('noret', 'ours1ken'): r[arm] = [end(stage(e, arm, o, s, 4), t) for s in seeds for o in O if full(stage(e, arm, o, s, 4))]
            print('    %-14s' % t, ' | '.join(a + ' ' + (' '.join('%.0f' % x for x in v) if len(v) > 1 else '') + ' m%.0f' % st.mean(v) for a, v in r.items() if v))
    if seeds == '123':   # the paper table: ours over 3 seeds (mean of the 3 orders per seed), no retention on seed 1 only
        ms = lambda v: f'{st.mean(v):.0f} ± {st.stdev(v):.0f}' if len(v) > 1 else f'{v[0]:.0f}'
        out = ['# Result 3: policy at the end of a sequence of 4 new tasks', '',
               'For each task: B learns it, then L, F, the actor and the adapter are fine-tuned for 500k updates on the frozen B. 3 orders: o1 = A B C D, o2 = D C B A, o3 = C A D B (order of the tasks in the per-task table).',
               'Return = mean of the last 5 evaluations of the 4th stage. Each value: mean over the 3 orders, then mean ± std over seeds 1-3; **no retention has seed 1 only** (ours on seed 1 is given next to it).',
               'Pretrained = one evaluation of 5 episodes per seed. Old B = pretrained B, fine-tuned 500k updates in all (the sequences: 2M). Walker lie_down is not in the sequences (B hardly learns it).', '',
               '| env | tasks | pretrained | old B | ours, 3 seeds | no retention, seed 1 | ours, seed 1 |', '|---|---|---|---|---|---|---|']
        S = {}
        for e in N:
            g = {'pre': lambda s, o: (lambda t: zs(('ft', e, N[e][0], 'pre', s), t)), 'old': lambda s, o: (lambda t: end(('ft', e, N[e][0], 'pre', s), t)),
                 'noret': lambda s, o: (lambda t: end(stage(e, 'noret', o, s, 4), t)), 'ours': lambda s, o: (lambda t: end(stage(e, 'ours1ken', o, s, 4), t))}
            q = lambda a, s: [st.mean(c) for c in zip(*[summary(g[a](s, o), e, o) for o in O])]
            R = {a: [q(a, s) for s in ('1' if a == 'noret' else '123')] for a in g}
            for i, n in enumerate(('4 new', '3 earlier', 'last', 'never added')):
                out.append(f'| {e} | {n} | ' + ' | '.join(ms([r[i] for r in R[a]]) for a in ('pre', 'old', 'ours', 'noret')) + f' | {R["ours"][0][i]:.0f} |')
            S[e] = [(t, *[ms([st.mean(g[a](s, o)(t) for o in O) for s in ('1' if a == 'noret' else '123')]) for a in ('pre', 'old', 'ours', 'noret')], f'{st.mean(g["ours"]("1", o)(t) for o in O):.0f}') for t in N[e]]
        out += ['', '## Per task, at the end of the sequence', '', '| env | task | pretrained | old B | ours, 3 seeds | no retention, seed 1 | ours, seed 1 |', '|---|---|---|---|---|---|---|']
        out += [f'| {e} | ' + ' | '.join(r) + ' |' for e in N for r in S[e]]
        out += ['', '## Run folders (every fine-tuning stage; the first stage of ours is the one-task run, docs/results/policy_one_task.md)', '', '| run | job | folder |', '|---|---|---|']
        out += [f'| {k[1]} {k[2]} {k[3]} s{k[4]} stage {k[5]} | {F[k][0]} | {F[k][1].replace("./logs/", "")} |' for k in sorted(k for k in D if k[0] == 'sq')]
        open('docs/results/policy_sequence.md', 'w').write('\n'.join(out) + '\n')
