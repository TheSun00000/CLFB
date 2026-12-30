"""Retention over a chain of 4 new tasks (tools/queue_chain_tdj.py). Reads hpc/nt/chain_eps.txt. eps = share of reward energy B does not explain (lower = better).
new = the task just added; earlier = tasks added in the previous stages; protected = never-added tasks with pretrained eps < 0.7."""
import csv, os, re, statistics as st
T = {'walker': ['run', 'one_leg_balance', 'crawl', 'kick_l'], 'cheetah': ['vel10', 'kick_b', 'jump', 'crawl'], 'quadruped': ['high', 'up_vel', 'walk', 'side_l']}
R = {}
for c in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'hpc', 'nt', 'chain_eps.txt')).read().split('@@@ ')[1:]:
    h, b = c.split('\n', 1); n, i, _ = h.split(); rows = [{k[:-4]: float(v) for k, v in r.items() if k.endswith('_eps') and not k.endswith('_fit_eps')} for r in csv.DictReader(b.splitlines())]
    m = re.match(r'(?:ch|rt)_(walker|cheetah|quadruped)_(?:o1_)?(noret|ours1ken)_.*_s(\d)\.sh', n)
    if m and rows: R[m[1], m[2], int(m[3]), int(i)] = (rows[0], rows[-1])
f = lambda v: '%.3f+-%.3f (%s)' % (st.mean(v), st.stdev(v), '/'.join('%.2f' % x for x in v))
for env, t in T.items():
    seeds = (1, 2, 3)
    for i in (1, 2, 3, 4):
        for arm in ('noret', 'ours1ken'):
            new, ear, pro, all_ = [], [], [], []
            for s in seeds:
                z, e = R[env, arm, s, 1][0], R[env, arm, s, i][1]; P = [k for k in z if k not in t and z[k] < .7]
                new.append(e[t[i-1]]); ear.append(st.mean(e[k] for k in t[:i-1]) if i > 1 else float('nan')); pro.append(st.mean(e[k] for k in P)); all_.append(st.mean(e[k] for k in P + t))
            if i == 1 and arm == 'noret': print(f'## {env}: pretrained protected {st.mean(st.mean(R[env,arm,s,1][0][k] for k in P) for s in seeds):.3f}, 4 new tasks {st.mean(R[env,arm,s,1][0][k] for s in seeds for k in t):.3f}')
            print(f'{i} {t[i-1]:16}{arm:9} new {f(new)}  earlier {f(ear) if i > 1 else "-":32} protected {f(pro)}  all {st.mean(all_):.3f}')
    for arm in ('noret', 'ours1ken'): print('  after 4,', arm, {k: round(st.mean(R[env, arm, s, 4][1][k] for s in seeds), 2) for k in t})
