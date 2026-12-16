#!/usr/bin/env python3
"""Reward reconstruction only (2026-12-16, user: no policy training for now). Plan: docs/onetask_plan.md, part "Reconstruction".

One job = the B stage of fb_onetask.py (stage=1, 30k updates, eval_rollouts=0: no episodes, only the reconstruction columns
<label>_fresh_eps / _rew_corr of every study task, at step 0 = the pretrained B and at the end). New task = each study task in turn.
Arms: noret (mu_b 0), ours (mu_b 300), drift (lam 0, mu_b 0: control, one run per seed); lam 100, mu_q 0, ortho 100, lr_coef 3 (defaults of the agreed method).
Runs need the data-alignment fixes of 2026-12-16 (aux describes obs[i]; quadruped actions shifted).

Usage: python tools/queue_recon.py ENV [--only TASK,...] [--seeds 1] [--arms noret,ours]
"""
import argparse, json, os, subprocess, sys
Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'queue.py')
QF = os.path.join(os.path.dirname(Q), '..', 'queue', 'experiments.json')
PRE = {'walker': 'models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle',
       'cheetah': 'saved_models/fb_agent_cheetah_pre2.pickle',
       'quadruped': None}            # set when the aligned quadruped pretraining is done
TASKS = {'walker': ['stand', 'run', 'flip', 'supine', 'jump_any', 'kick_l', 'split', 'flamingo_r'],
         'cheetah': ['vel10Back', 'vel10', 'flip', 'jump', 'kick_b', 'spread'],
         'quadruped': ['stand', 'walk', 'side_l', 'on_side', 'high', 'up_vel']}
MU_B = {'noret': 0, 'ours': 300, 'drift': 0}
LAM = {'noret': 100, 'ours': 100, 'drift': 0}   # drift: the B stage without the new task and without retention (control: what the stage does to B by itself)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('env', choices=list(TASKS))
    ap.add_argument('--only', default='')
    ap.add_argument('--seeds', default='1')
    ap.add_argument('--arms', default='noret,ours')
    a = ap.parse_args()
    assert PRE[a.env], f'no pretrained model for {a.env} yet'
    names = {e['name'] for e in json.load(open(QF))['entries']} if os.path.exists(QF) else set()
    for k in [int(s) for s in a.seeds.split(',')]:
        for task in (a.only.split(',') if a.only else TASKS[a.env]):
            for arm in a.arms.split(','):
                name = f'rc_{a.env[0]}_{arm}_{task}_s{k}'
                if name in names:
                    continue
                if arm == 'drift' and task != TASKS[a.env][0]:
                    continue                          # does not depend on the task (lam 0): one run per seed
                cmd = (f'python fb_onetask.py stage=1 env_name={a.env} checkpoint={PRE[a.env]} tasks={task} lam={LAM[arm]} mu_b={MU_B[arm]} mu_q=0 lr_coef=3 '
                       f'eval_rollouts=0 model_dir=models/rc/{a.env}/{arm}_{task}_s{k}')
                subprocess.run([sys.executable, Q, 'add', name, '--time', '0:45:00', '--title',
                                f'Reconstruction, {a.env}, new task {task}, {arm} (mu_b {MU_B[arm]}), seed {k}', '--cmd', cmd], check=True)
