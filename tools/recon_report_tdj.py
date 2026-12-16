#!/usr/bin/env python3
"""Report of the rt_ reconstruction runs (tools/queue_recon_tdj.py, fb_onetask_tdj.py stage 1). Fetches the slurm outputs and eval_log.csv
(read-only rsync), then per env and ortho_coef:
  - per new task and arm (noret, ours) and the controls (drift, retain): eps of the new task before -> after, and on the PROTECTED tasks
    (every other task with baseline eps < 0.7, fixed before the results, docs/journal.md 2026-12-16) the mean change of eps, the mean share
    lost (eps_end - eps_0) / (1 - eps_0), the worst change, and the mean change of rew_corr;
  - per task table of the eps change for every run.
Means over the seeds available (pairs: same seed = same checkpoint). Writes hpc/recon/report_rt.md.
Usage: python tools/recon_report_tdj.py [--no-fetch]"""
import argparse, csv, glob, os, re, statistics as st, subprocess, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
REMOTE = 'jz:/lustre/fswork/projects/rech/vcj/uyo96iu/CLFB/'
SSH = 'ssh -o BatchMode=yes -o ConnectTimeout=15'
OUT = os.path.join(ROOT, 'hpc', 'recon')
PAT = re.compile(r'rt_(walker|cheetah|quadruped)_o(\d+)_([a-z0-9]+)_(.+)_s(\d+)\.sh_(\d+)\.out$')
ARMS = ['drift', 'retain', 'noret', 'ours', 'ours1k', 'ours3k', 'ours10k']


def arm_key(a):
    return ARMS.index(a) if a in ARMS else len(ARMS)


def fetch():
    os.makedirs(os.path.join(ROOT, 'hpc', '.slurm_logs'), exist_ok=True)
    subprocess.run(['rsync', '-a', '-e', SSH, '--include=rt_*.out', '--exclude=*', REMOTE + '.slurm_logs/', os.path.join(ROOT, 'hpc', '.slurm_logs/')], check=True)
    folders = set()
    for f in glob.glob(os.path.join(ROOT, 'hpc', '.slurm_logs', 'rt_*.out')):
        folders |= set(re.findall(r'LOGS_FOLDER\s*:\s*\./logs/(\S+)', open(f, errors='ignore').read()))
    os.makedirs(OUT, exist_ok=True)
    lst = os.path.join(OUT, 'folders_rt.txt')
    open(lst, 'w').write(''.join(f'{d}/eval_log.csv\n{d}/training_log.csv\n{d}/info.txt\n' for d in sorted(folders)))
    subprocess.run(['rsync', '-a', '-e', SSH, '--files-from=' + lst, REMOTE + 'logs/', os.path.join(ROOT, 'hpc', 'logs/')], check=False)


def runs():
    out = {}
    for f in glob.glob(os.path.join(ROOT, 'hpc', '.slurm_logs', 'rt_*.out')):
        m = PAT.search(os.path.basename(f))
        if not m:
            continue
        env, o, arm, task, seed, job = m.groups()
        lf = re.findall(r'LOGS_FOLDER\s*:\s*\./logs/(\S+)', open(f, errors='ignore').read())
        if not lf:
            continue
        p = os.path.join(ROOT, 'hpc', 'logs', lf[-1], 'eval_log.csv')
        if not os.path.exists(p):
            continue
        rows = list(csv.DictReader(open(p)))
        if len(rows) < 2 or rows[-1]['tag'] != 'end':
            continue
        key = (env, int(o), arm, task, int(seed))
        if key not in out or int(job) > out[key][0]:
            out[key] = (int(job), rows[0], rows[-1])
    return {k: v[1:] for k, v in out.items()}


def ms(v):
    return f'{st.mean(v):+.3f}' + (f' ± {st.stdev(v):.3f}' if len(v) > 1 else '') if v else 'n/a'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--no-fetch', action='store_true'); a = ap.parse_args()
    if not a.no_fetch:
        fetch()
    R = runs()
    if not R:
        sys.exit('no finished rt_ runs')
    lines = ['# Reconstruction on the tdj checkpoints (rt_)', '',
             'eps = fraction of reward energy not explained by B (held-out states, z re-inferred with the current B). '
             'Protected = other tasks with baseline eps < 0.7. share = (eps_end - eps_0) / (1 - eps_0). Means over seeds (n in brackets).', '']
    for env in ('walker', 'cheetah', 'quadruped'):
        for o in sorted({k[1] for k in R if k[0] == env}):
            sub = {k: v for k, v in R.items() if k[0] == env and k[1] == o}
            if not sub:
                continue
            labels = [c[:-4] for c in next(iter(sub.values()))[0] if c.endswith('_eps') and not c.endswith('_fit_eps')]
            lines += [f'## {env}, ortho {o}', '', '| new task | arm | n | new-task eps 0 -> end | protected d eps | share lost | worst d eps (task) | d rew_corr |',
                      '|---|---|---|---|---|---|---|---|']
            groups = {}
            for (e, _, arm, task, seed), (r0, r1) in sub.items():
                groups.setdefault((task, arm), []).append((seed, r0, r1))
            for (task, arm) in sorted(groups, key=lambda x: (x[0], arm_key(x[1]))):
                g = groups[(task, arm)]
                ctrl = arm.startswith(('drift', 'retain'))
                prot = [l for l in labels if (ctrl or l != task) and float(g[0][1][l + '_eps']) < 0.7]
                d, sh, dc, worst = [], [], [], []
                for _, r0, r1 in g:
                    dd = {l: float(r1[l + '_eps']) - float(r0[l + '_eps']) for l in prot}
                    d.append(st.mean(dd.values()))
                    sh.append(st.mean(dd[l] / (1 - float(r0[l + '_eps'])) for l in prot))
                    dc.append(st.mean(float(r1[l + '_rew_corr']) - float(r0[l + '_rew_corr']) for l in prot))
                    worst.append(max(dd.items(), key=lambda x: x[1]))
                w = max(worst, key=lambda x: x[1])
                newt = '—' if ctrl else f"{st.mean(float(r0[task + '_eps']) for _, r0, _ in g):.3f} -> {st.mean(float(r1[task + '_eps']) for _, _, r1 in g):.3f}"
                lines.append(f"| {'(control)' if ctrl else task} | {arm} | {len(g)} | {newt} | {ms(d)} | {ms(sh)} | {w[1]:+.3f} ({w[0]}) | {ms(dc)} |")
            lines += ['', f'Per task, change of eps (end - start), mean over seeds; baseline eps in the header. Columns = runs.', '']
            cols = sorted(groups, key=lambda x: (x[0], arm_key(x[1])))
            lines.append('| task (eps 0) | ' + ' | '.join(('ctrl ' if a.startswith(('drift', 'retain')) else t + ' ') + a for t, a in cols) + ' |')
            lines.append('|---' * (len(cols) + 1) + '|')
            any_r0 = next(iter(sub.values()))[0]
            for l in labels:
                cells = []
                for c in cols:
                    v = [float(r1[l + '_eps']) - float(r0[l + '_eps']) for _, r0, r1 in groups[c]]
                    cells.append(f'{st.mean(v):+.2f}' + ('*' if l == c[0] and not c[1].startswith(('drift', 'retain')) else ''))
                lines.append(f"| {l} ({float(any_r0[l + '_eps']):.2f}) | " + ' | '.join(cells) + ' |')
            lines += ['', '(* = the new task of that run)', '']
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, 'report_rt.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
