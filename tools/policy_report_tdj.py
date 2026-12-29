#!/usr/bin/env python3
"""Report of the pt_ policy runs (tools/queue_policy_tdj.py, fb_onetask_tdj.py stage 2). Fetches the slurm outputs and eval_log.csv / info.txt
(read-only rsync), then per env, new task and row (pre, noret, ours1k, ours1kfren, ...):
  - the adapter line (singular values, relative residual);
  - return of the new task: zero-shot of the pretrained model (row 'pre', step 0), step 0 of the row (new B through W, before training),
    and the end = mean of the last 5 evals;
  - mean return over the OTHER study tasks: same three columns, and the change end - zero-shot;
  - a per-task table (end, mean of the last 5 evals) for every row.
Readout rules fixed before the results (docs/journal.md 2026-12-17): retention on the mean over the other tasks; per-task gaps < ~150 = noise.
Writes hpc/policy/report_pt.md. Usage: python tools/policy_report_tdj.py [--no-fetch]"""
import argparse, csv, glob, os, re, statistics as st, subprocess
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
REMOTE = 'jz:/lustre/fswork/projects/rech/vcj/uyo96iu/CLFB/'
SSH = 'ssh -o BatchMode=yes -o ConnectTimeout=15'
OUT = os.path.join(ROOT, 'hpc', 'policy')
PAT = re.compile(r'pt_(walker|cheetah|quadruped)_([a-z0-9]+)_(.+)_s(\d+)\.sh_(\d+)\.out$')
ROWS = ['pre', 'prer', 'noret', 'noretr', 'ours1kr', 'ours1k', 'ours1ken', 'ours1kenr', 'ours1kenr0', 'ours1kfren', 'ours1kfrenr', 'preru', 'noretru', 'ours1kru', 'ours1kenru', 'ours1kenrm0p1', 'ours1kenrm0p5',
        'prerufb', 'ours1kenrufb', 'ours1kenrufbw', 'ours1kenrufbx3',
        'prerug', 'ours1kenrug', 'prerugx10', 'ours1kenrugx10', 'prerufbx10', 'ours1kenrufbx10', 'ours1kenrufbwx10', 'ours1kenrufbgx10', 'ours1kenrufbwgx10']
LF = re.compile(r'LOGS_FOLDER\s*:\s*\./logs/(\S+)')


def fetch():
    os.makedirs(os.path.join(ROOT, 'hpc', '.slurm_logs'), exist_ok=True)
    subprocess.run(['rsync', '-a', '-e', SSH, '--include=pt_*.out', '--exclude=*', REMOTE + '.slurm_logs/', os.path.join(ROOT, 'hpc', '.slurm_logs/')], check=True)
    folders = set()
    for f in glob.glob(os.path.join(ROOT, 'hpc', '.slurm_logs', 'pt_*.out')):
        folders |= set(LF.findall(open(f, errors='ignore').read()))
    os.makedirs(OUT, exist_ok=True)
    lst = os.path.join(OUT, 'folders_pt.txt')
    open(lst, 'w').write(''.join(f'{d}/eval_log.csv\n{d}/info.txt\n' for d in sorted(folders)))
    subprocess.run(['rsync', '-a', '-e', SSH, '--files-from=' + lst, REMOTE + 'logs/', os.path.join(ROOT, 'hpc', 'logs/')], check=False)


def runs():
    out = {}
    for f in glob.glob(os.path.join(ROOT, 'hpc', '.slurm_logs', 'pt_*.out')):
        m = PAT.search(os.path.basename(f))
        if not m:
            continue
        env, row, task, seed, job = m.groups()
        txt = open(f, errors='ignore').read()
        lf = LF.findall(txt)
        if not lf:
            continue
        p = os.path.join(ROOT, 'hpc', 'logs', lf[-1], 'eval_log.csv')
        if not os.path.exists(p):
            continue
        rows = list(csv.DictReader(open(p)))
        if len(rows) < 2 or rows[-1]['tag'] != 'end':
            continue
        ad = re.findall(r'singular values (min \S+ median \S+ max \S+); relative residual (\S+)', txt)
        key = (env, task, row, int(seed))
        if key not in out or int(job) > out[key][0]:
            out[key] = (int(job), rows, ad[-1] if ad else ('?', '?'))
    return {k: v[1:] for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--no-fetch', action='store_true'); a = ap.parse_args()
    if not a.no_fetch:
        fetch()
    R = runs()
    lines = ['# Policy (stage 2) on the tdj checkpoints (pt_)', '',
             'zs = zero-shot return of the pretrained model (row pre, step 0); s0 = step 0 of the row (its B through the adapter, before training); '
             'end = mean of the last 5 evals. "others" = mean over the other study tasks. Means over seeds (n).', '']
    for env in ('walker', 'cheetah', 'quadruped'):
        sub = {k: v for k, v in R.items() if k[0] == env}
        if not sub:
            continue
        labels = [c[:-5] for c in next(iter(sub.values()))[0][0] if c.endswith('_mean') and c != 'mean_all']
        lines += [f'## {env}', '', '| new task | row | n | new: zs -> s0 -> end | others: zs -> s0 -> end | others end - zs | adapter sv / residual |',
                  '|---|---|---|---|---|---|---|']
        per_task = {}
        for task in sorted({k[1] for k in sub}):
            for row in sorted({k[2] for k in sub if k[1] == task and k[2] not in ('zs', 'zs5')}, key=lambda r: ROWS.index(r) if r in ROWS else 99):
                ks = [k for k in sub if k[1] == task and k[2] == row]
                vals = {'new': [], 'oth': [], 'd': []}
                for k in ks:
                    rows, ad = sub[k]
                    pre = sub.get((env, task, 'pre', k[3])) or next((v for kk, v in sub.items() if kk[2] == 'zs5' and kk[3] == k[3]), None)
                    zs_row = (pre[0] if pre else rows)[0]
                    last = rows[-5:]
                    endv = {l: st.mean(float(r[l + '_mean']) for r in last) for l in labels}
                    oth = [l for l in labels if l != task]
                    vals['new'].append((float(zs_row[task + '_mean']), float(rows[0][task + '_mean']), endv[task]))
                    o = (st.mean(float(zs_row[l + '_mean']) for l in oth), st.mean(float(rows[0][l + '_mean']) for l in oth), st.mean(endv[l] for l in oth))
                    vals['oth'].append(o)
                    vals['d'].append(o[2] - o[0])
                    for l in labels:
                        per_task.setdefault((task, row), {}).setdefault(l, []).append(endv[l])
                f3 = lambda v: ' -> '.join(f'{st.mean(x[i] for x in v):.0f}' for i in range(3))
                ad = sub[ks[0]][1]
                lines.append(f"| {task} | {row} | {len(ks)} | {f3(vals['new'])} | {f3(vals['oth'])} | {st.mean(vals['d']):+.0f} | {ad[0]} / {ad[1]} |")
        # Row summary over the paired runs (task, seed) where every row of the comparison exists (rule: docs/journal.md 2026-12-17)
        per_run = {}
        for (e, task, row, seed), (rows, _) in sub.items():
            pre = sub.get((env, task, 'pre', seed)) or next((v for kk, v in sub.items() if kk[2] == 'zs5' and kk[3] == seed), None)
            if pre is None or row in ('zs', 'zs5'):
                continue
            zs = pre[0][0]
            last = rows[-5:]
            endv = {l: st.mean(float(r[l + '_mean']) for r in last) for l in labels}
            oth = [l for l in labels if l != task]
            per_run[(task, seed, row)] = (endv[task], st.mean(endv[l] for l in oth) - st.mean(float(zs[l + '_mean']) for l in oth))
        rws = sorted({k[2] for k in per_run}, key=lambda r: ROWS.index(r) if r in ROWS else 99)
        ref = 'ours1kenr' if 'ours1kenr' in rws else None
        for group in (['prer', 'noretr', 'ours1kenr'], ['prer', 'noretr', 'ours1kr', 'ours1kenr'], ['preru', 'noretru', 'ours1kru', 'ours1kenru', 'ours1kenrm0p1', 'ours1kenrm0p5'],
                      ['preru', 'prerufb', 'ours1kenrufbw', 'ours1kenrufbx3', 'ours1kenrufb', 'ours1kenru'],
                      ['preru', 'ours1kenru', 'prerug', 'ours1kenrug'], ['prerug', 'ours1kenrug', 'prerugx10', 'ours1kenrugx10'],
                      ['preru', 'ours1kenru', 'prerufbx10', 'ours1kenrufbwx10', 'ours1kenrufbx10'],
                      ['pre', 'noret', 'ours1k', 'ours1ken']):
            g = [r for r in group if r in rws]
            keys = [(t, sd) for (t, sd, r) in per_run if r == g[0]] if g else []
            keys = [k for k in dict.fromkeys(keys) if all((k[0], k[1], r) in per_run for r in g)]
            if len(g) < 2 or not keys:
                continue
            lines += ['', f'Summary over {len(keys)} paired runs (task, seed) with all of {g}: mean new-task return, mean change of the others vs '
                      f'zero-shot, paired wins vs {g[-1]} (others / new).', '', '| row | new task | others change | wins vs ' + g[-1] + ' (others / new) |', '|---|---|---|---|']
            for r in g:
                nw = [per_run[(t, sd, r)][0] for t, sd in keys]
                ot = [per_run[(t, sd, r)][1] for t, sd in keys]
                wo = sum(per_run[(t, sd, r)][1] > per_run[(t, sd, g[-1])][1] for t, sd in keys)
                wn = sum(per_run[(t, sd, r)][0] > per_run[(t, sd, g[-1])][0] for t, sd in keys)
                lines.append(f'| {r} | {st.mean(nw):.0f} | {st.mean(ot):+.0f} | {"—" if r == g[-1] else f"{wo}/{len(keys)} / {wn}/{len(keys)}"} |')
        pairs = [(r, r + x) for x in ('u', 'm0p1', 'm0p5') for r in ('prer', 'noretr', 'ours1kr', 'ours1kenr') if r in rws and r + x in rws]
        pairs += [(r, r + x) for r in ('preru', 'ours1kenru') for x in ('fb', 'fbw', 'fbx3', 'g', 'gx10', 'fbx10', 'fbwx10', 'fbgx10', 'fbwgx10') if r in rws and r + x in rws]   # Q loss -> FB loss
        pairs += [(a, b) for a, b in [('ours1kenrufbgx10', 'ours1kenrufbwgx10')] if a in rws and b in rws]   # fixed -> trained adapter
        if pairs:   # multi_task_frac 0.25 (r) vs uniform z only (ru), paired by (task, seed)
            lines += ['', 'Row vs a variant (suffix u = multi_task_frac 0, m0p1 = 0.1, m0p5 = 0.5; fb = FB loss in stage 2, w = trained adapter, x3 / x10 = 600k / 2M updates, g = half of the uniform z replaced by B(next_obs)), paired (task, seed): mean of each, paired '
                      'difference other - row, other wins out of n.', '', '| row -> other | n | new: row -> other (diff, wins) | others change: row -> other (diff, wins) |',
                      '|---|---|---|---|']
            for r, ru in pairs:
                ks = [(t, sd) for (t, sd, x) in per_run if x == r and (t, sd, ru) in per_run]
                if not ks:
                    continue
                a = [per_run[(t, sd, r)] for t, sd in ks]
                b = [per_run[(t, sd, ru)] for t, sd in ks]
                cell = lambda i: (f'{st.mean(x[i] for x in a):.0f} -> {st.mean(x[i] for x in b):.0f} '
                                  f'({st.mean(y[i] - x[i] for x, y in zip(a, b)):+.0f}, {sum(y[i] > x[i] for x, y in zip(a, b))}/{len(ks)})')
                lines.append(f'| {r} -> {ru} | {len(ks)} | {cell(0)} | {cell(1)} |')
        lines += ['', 'Per task, end (mean of the last 5 evals; mean over seeds). Columns = new task / row.', '']
        cols = list(per_task)
        lines.append('| task | ' + ' | '.join(f'{t} {r}' for t, r in cols) + ' |')
        lines.append('|---' * (len(cols) + 1) + '|')
        for l in labels:
            lines.append(f'| {l} | ' + ' | '.join(f"{st.mean(per_task[c][l]):.0f}" + ('*' if l == c[0] else '') for c in cols) + ' |')
        lines += ['', '(* = the new task of that run)', '']
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, 'report_pt.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
