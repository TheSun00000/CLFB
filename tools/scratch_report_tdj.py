#!/usr/bin/env python3
"""Report of the sc_ runs (stage 2 from scratch on the frozen 4-task B): mean of the last 5 evals vs the pretrained FB at zero-shot, same seed. Usage: python tools/scratch_report_tdj.py"""
import csv, os, re, statistics as st, subprocess
D_ = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(D_, 'seq_aggregate_tdj.py')).read(); os.chdir(os.path.join(D_, '..')); exec(s[:s.index('for env in(')])
T = {'walker': ['run', 'one_leg_balance', 'crawl', 'kick_l'], 'cheetah': ['vel10', 'kick_b', 'jump', 'crawl'], 'quadruped': ['high', 'up_vel', 'walk', 'side_l']}
o = subprocess.run(['ssh', 'jz', 'bash -l -s'], input='''cd /lustre/fswork/projects/rech/vcj/uyo96iu/CLFB
for f in .slurm_logs/sc_*.out; do d=$(grep LOGS_FOLDER $f | tail -1 | sed 's/.*: *//'); echo "@@@ $(basename $f) $(basename $d)"; grep QCAL $f | tail -1; echo "%%%"; cat $d/eval_log.csv; done''', capture_output=True, text=True).stdout
for c in o.split('@@@ ')[1:]:
    h, b = c.split('\n', 1); q, e = b.split('%%%\n'); m = re.match(r'sc_(\w+?)_(\w+)_s(\d)\.sh', h); env, k = m[1], int(m[3])
    rows = list(csv.DictReader(e.splitlines())); X = [{a[:-5]: float(v) for a, v in r.items() if a.endswith('_mean')} for r in rows]; X = [{a: v for a, v in x.items()} for x in X]
    z = avg([r[0] for (a, v, qq, s2), r in R.items() if a == env and s2 == k and '-' not in qq and 'wf' not in v])
    n = avg(X[1:][-5:]); oth = [t for t in z if t not in T[env]]; g = lambda d, l: st.mean(d[t] for t in l)
    print(f"== {h.split()[0]} {h.split()[1]} step {rows[-1]['step']} {rows[-1]['tag']} | {q.strip()}")
    print(f'   4 added: {g(z, T[env]):.0f} -> {g(n, T[env]):.0f} | never added: {g(z, oth):.0f} -> {g(n, oth):.0f} ({100 * (g(n, oth) / g(z, oth) - 1):+.1f}%)')
    print('   added: ' + ', '.join(f'{t} {z[t]:.0f}->{n[t]:.0f}' for t in T[env])); print('   others: ' + ', '.join(f'{t} {z[t]:.0f}->{n[t]:.0f}' for t in oth))
    print('   curve added mean: ' + ' '.join(f'{g(x, T[env]):.0f}' for x in X) + ' | others: ' + ' '.join(f'{g(x, oth):.0f}' for x in X))
