#!/usr/bin/env python3
"""Report of the nt_ runs (tools/queue_seq_tdj.py). Fetches their eval logs from the cluster into hpc/nt/ and prints one line per run:
start of the stage (step 0) and mean of the last 5 evals, for the new task, each earlier added task, and all the other tasks.
'others' excludes every task of the sequence. The zero-shot reference (z0) = the pretrained model's returns, averaged over all step-0
evaluations with the pretrained F / actor and the pretrained B or a one-task B. Usage: python tools/seq_report_tdj.py [--no-fetch]"""
import csv, glob, os, re, statistics as st, subprocess, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); OUT = os.path.join(ROOT, 'hpc', 'nt'); os.makedirs(OUT, exist_ok=True)
if '--no-fetch' not in sys.argv:
    r = subprocess.run(['ssh', 'jz', 'bash -l -s'], input='''cd /lustre/fswork/projects/rech/vcj/uyo96iu/CLFB
for f in .slurm_logs/nt_walker_*.out .slurm_logs/nt_cheetah_*.out .slurm_logs/nt_quadruped_*.out; do [ -f "$f" ] || continue
d=$(grep -m1 LOGS_FOLDER "$f" | sed 's/.*: *//'); [ -f "$d/eval_log.csv" ] || continue; n=$(basename "$f" .out); n=${n/.sh_/@}
echo "@@@ $n $(basename $d)"; cat "$d/eval_log.csv"; echo "%%%"; head -1 "$d/training_log.csv"; tail -1 "$d/training_log.csv"; done''', capture_output=True, text=True, check=True).stdout
    for chunk in r.split('@@@ ')[1:]:
        head, body = chunk.split('\n', 1); ev, tr = body.split('%%%\n')
        n, folder = head.split(); open(f'{OUT}/{n}.eval.csv', 'w').write(ev); open(f'{OUT}/{n}.train.csv', 'w').write(tr); open(f'{OUT}/{n}.folder', 'w').write(folder)
runs = {}
for f in sorted(glob.glob(f'{OUT}/nt_*.eval.csv')):
    m = re.match(r'nt_(walker|cheetah|quadruped)_([a-z0-9]+)_(.+)_s(\d+)@(\d+)\.eval\.csv', os.path.basename(f))
    rows = list(csv.DictReader(open(f)))
    if not m or not rows: continue
    runs[(m[1], m[2], m[3], int(m[4]))] = (rows, list(csv.DictReader(open(f.replace('.eval.', '.train.')))), m[5], open(f.replace('.eval.csv', '.folder')).read())
def ret(row): return {k[:-5]: float(v) for k, v in row.items() if k.endswith('_mean')}
def avg(ds): return {t: st.mean(d[t] for d in ds) for t in ds[0]}
lines = ['| env | variant | sequence | seed | steps | new task: start -> end | earlier task: start -> end | others: zero-shot -> end | all tasks: z0 -> end | keep_f / keep_pi / W change | job |', '|' + '---|' * 11]
for (env, var, seq, s), (rows, tr, job, folder) in sorted(runs.items(), key=lambda x: (x[0][0], x[0][2].count('-'), x[0][2], x[0][3], x[0][1])):
    parts = seq.split('-'); a, b = ret(rows[0]), avg([ret(r) for r in rows[1:][-5:]] or [ret(rows[0])])
    o = [t for t in a if t not in parts]; g = lambda d: st.mean(d[t] for t in o)
    zz = [ret(r[0][0]) for (e, v, q, s2), r in runs.items() if e == env and s2 == s and '-' not in q and 'wf' not in v]   # floor changes the step-0 model
    z = st.mean(avg(zz).values()) if zz else float('nan'); zo = g(avg(zz)) if zz else float('nan')
    x = lambda k: f"{float(tr[-1].get(k) or 'nan'):.3g}" if tr else '-'
    lines.append(f"| {env} | {var} | {seq} | {s} | {int(rows[-1]['step'])//1000}k{'' if rows[-1]['tag']=='end' else ' (running)'} | {a[parts[-1]]:.0f} -> {b[parts[-1]]:.0f} | "
                 + (', '.join(f'{t}: {a[t]:.0f} -> {b[t]:.0f}' for t in parts[:-1]) or '-')
                 + f" | {zo:.0f} -> {g(b):.0f} ({100*(g(b)/zo-1):+.1f}%) | {z:.0f} -> {st.mean(b.values()):.0f} | {x('keep_f')} / {x('keep_pi')} / {x('W_rel_change')} | {job} {folder[:19]} |")
open(f'{OUT}/report.md', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
