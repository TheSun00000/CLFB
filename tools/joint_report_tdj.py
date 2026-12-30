"""B on the 4 new tasks at once vs one after the other (ours1ken, noret; both orders). Reads hpc/nt/{joint_eps,chain_eps}.txt and hpc/nt/live.txt (reverse order). eps, mean over seeds."""
import csv, os, re, statistics as st
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'hpc', 'nt')
T = {'walker': ['run', 'one_leg_balance', 'crawl', 'kick_l'], 'cheetah': ['vel10', 'kick_b', 'jump', 'crawl'], 'quadruped': ['high', 'up_vel', 'walk', 'side_l']}
R = {}
def add(path, pat, arm, stage=None):
    for c in open(os.path.join(D, path)).read().split('@@@ ')[1:]:
        h, b = c.split('\n', 1); m = re.match(pat, h)
        if not m or (stage and h.split()[1] != stage): continue
        rows = [{k[:-4]: float(v) for k, v in r.items() if k.endswith('_eps') and not k.endswith('_fit_eps')} for r in csv.DictReader(b.splitlines())]
        if len(rows) > 1: R[m[1], arm, int(m[2])] = (rows[0], rows[-1])
for a in ('noret', 'ours1ken'):
    add('chain_eps.txt', rf'ch_(\w+?)_{a}_fwd_s(\d)', a + ' fwd', '4'); add('live.txt', rf'ch_(\w+?)_{a}_rev_s(\d)', a + ' rev', '3')
add('joint_eps.txt', r'(?:ch|sc)_(\w+?)_(?:4tasks)?joint_s(\d)', 'at once')
for e, t in T.items():
    z = [R[e, 'at once', s][0] for s in (1, 2, 3) if (e, 'at once', s) in R]; P = [k for k in z[0] if k not in t and st.mean(x[k] for x in z) < .7]
    f = lambda xs, l: st.mean(x[k] for x in xs for k in l)
    print(f'{e}: pretrained     new {f(z, t):.3f} never added {f(z, P):.3f}')
    for a in ('noret fwd', 'noret rev', 'ours1ken fwd', 'ours1ken rev', 'at once'):
        x = [R[e, a, s][1] for s in (1, 2, 3) if (e, a, s) in R]
        if x: print(f'   {a:13} n={len(x)} new {f(x, t):.3f} never added {f(x, P):.3f} | ' + ', '.join(f'{k} {f(x, [k]):.2f}' for k in t))
