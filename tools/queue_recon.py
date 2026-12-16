#!/usr/bin/env python3
"""Reward reconstruction only (2026-12-16, user: no policy training for now). Plan: docs/onetask_plan.md, part "Status".

One job = the B stage of fb_onetask.py (stage=1, 30k updates, eval_rollouts=0: no episodes, only the reconstruction columns
<label>_fresh_eps / _rew_corr of every study task, at step 0 = the pretrained B and at the end). New task = each study task in turn.
Arms (lam 100 unless said, mu_q 0, ortho 100, lr_coef 3 = the agreed method):
  noret   mu_b 0                       B re-fit to the new task, no retention
  ours    mu_b 300                     B re-fit to the new task, with retention
  drift   lam 0, mu_b 0  (control)     the stage without the new task and without retention: what the stage does to B by itself
  retain  lam 0, mu_b 300 (control)    the stage with retention but no new task (separates drift from interference of the new task)
  drift1  lam 0, mu_b 0, ortho 1      drift at the pretraining's orthonormality weight (is the drift the change of ortho weight?)
The controls do not depend on the task (lam 0): one run per seed.
Seeds are explicit (seed=k): within a seed every arm has the same labelled set and evaluation draws, so the arms are paired
(reviewed 2026-12-16; the first round, prefix rc_, had random seeds).

Usage: python tools/queue_recon.py ENV [--seeds 1,2,3] [--arms noret,ours,drift,retain] [--only TASK,...] [--pre PICKLE --tag TAG]
--tag names the pretrained model in the run names (rp_<env>[<tag>]_...), so that runs from different pretrained models are not pooled.
"""
import argparse, json, os, subprocess, sys
Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'queue.py')
QF = os.path.join(os.path.dirname(Q), '..', 'queue', 'experiments.json')
PRE = {'walker': 'models/2026-10-29_14-44-51_FBpretrain-walker/fb_agent_latest.pickle',
       'cheetah': 'saved_models/fb_agent_cheetah_pre2.pickle',
       'quadruped': 'models/2026-12-16_03-30-12_FBpretrain-quadruped/fb_agent_latest.pickle'}   # job 1996541, aligned actions, ortho 1
TASKS = {'walker': ['stand', 'run', 'flip', 'supine', 'jump_any', 'kick_l', 'split', 'flamingo_r'],
         'cheetah': ['vel10Back', 'vel10', 'flip', 'jump', 'kick_b', 'spread'],
         'quadruped': ['stand', 'walk', 'side_l', 'on_side', 'high', 'up_vel']}
LAM = {'noret': 100, 'ours': 100, 'drift': 0, 'retain': 0, 'drift1': 0}
MU_B = {'noret': 0, 'ours': 300, 'drift': 0, 'retain': 300, 'drift1': 0}
EXTRA = {'drift1': 'ortho_coef=1 '}           # drift1: drift with the orthonormality weight of the pretraining (1 instead of 100)
CONTROLS = ('drift', 'retain', 'drift1')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('env', choices=list(TASKS))
    ap.add_argument('--only', default='')
    ap.add_argument('--seeds', default='1,2,3')
    ap.add_argument('--arms', default='noret,ours,drift,retain,drift1')
    ap.add_argument('--pre', default='')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    pre = a.pre or PRE[a.env]
    assert pre, f'no pretrained model for {a.env} yet'
    assert not a.pre or a.tag, '--pre needs a --tag'
    names = {e['name'] for e in json.load(open(QF))['entries']} if os.path.exists(QF) else set()
    envtag = a.env + a.tag
    for k in [int(s) for s in a.seeds.split(',')]:
        for task in (a.only.split(',') if a.only else TASKS[a.env]):
            for arm in a.arms.split(','):
                if arm in CONTROLS and task != TASKS[a.env][0]:
                    continue
                name = f'rp_{envtag}_{arm}_{task}_s{k}'
                if name in names:
                    continue
                cmd = (f'python fb_onetask.py stage=1 env_name={a.env} checkpoint={pre} tasks={task} lam={LAM[arm]} mu_b={MU_B[arm]} mu_q=0 '
                       f'lr_coef=3 eval_rollouts=0 {EXTRA.get(arm, "")}seed={k} model_dir=models/rp/{envtag}/{arm}_{task}_s{k}')
                subprocess.run([sys.executable, Q, 'add', name, '--time', '0:45:00', '--title',
                                f'Reconstruction (paired seeds), {envtag}, new task {task}, {arm} (lam {LAM[arm]}, mu_b {MU_B[arm]}), seed {k}',
                                '--cmd', cmd], check=True)
